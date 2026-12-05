//! Neutral GB10 Unified Memory (UMA) hygiene helpers.
//!
//! Extracted from `dsv41::tp::mem` so every model family shares one implementation for returning
//! freed CUDA default-pool pages (`cuMemPoolTrimTo`) and glibc heap pages (`malloc_trim(0)`)
//! back to the 128 GiB unified pool after boot, prefix eviction, or high-water transients.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static TRIMS: AtomicU64 = AtomicU64::new(0);

/// Cumulative calls to [`trim`] or [`trim_host`] across the process.
pub fn trims() -> u64 {
    TRIMS.load(Relaxed)
}

/// `/proc/meminfo` `MemAvailable` in bytes.
pub fn avail() -> Option<u64> {
    crate::memwatch::mem_available_bytes()
}

/// Read one `/proc/meminfo` field (e.g. `"SwapFree"`, `"AnonPages"`) in bytes.
pub fn meminfo(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s
        .lines()
        .find(|l| l.starts_with(key) && l[key.len()..].starts_with(':'))?;
    l.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .map(|kb| kb * 1024)
}

/// Configured memwatch floor in bytes (`--mem-watchdog-gb`, default 5.0 GB; 0 disables floor).
pub fn floor() -> u64 {
    let gb: f64 = crate::opts::var(crate::opt!("mem-watchdog-gb"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0);
    (gb.max(0.0) * 1e9) as u64
}

/// Estimate swap-reclaimable host memory besides `MemAvailable`.
pub fn swap_reclaimable() -> u64 {
    let (sf, an, sh) = (
        meminfo("SwapFree").unwrap_or(0),
        meminfo("AnonPages").unwrap_or(0),
        meminfo("Shmem").unwrap_or(0),
    );
    sf.min((an + sh) / 2)
}

/// This process's resident host memory `(RssAnon, RssShmem)` in bytes from `/proc/self/status`.
pub fn rss() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let f = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            * 1024
    };
    (f("RssAnon:"), f("RssShmem:"))
}

/// CUDA default memory pool `(reserved, used)` bytes via `cuMemPoolGetAttribute`.
pub fn pool_mem(dev: &cudarc::driver::CudaDevice) -> (u64, u64) {
    use cudarc::driver::sys;
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    unsafe {
        if sys::cuDeviceGetDefaultMemPool(&mut pool, *dev.cu_device()) != sys::CUresult::CUDA_SUCCESS {
            return (0, 0);
        }
        let (mut r, mut u) = (0u64, 0u64);
        sys::cuMemPoolGetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            &mut r as *mut u64 as *mut std::ffi::c_void,
        );
        sys::cuMemPoolGetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut u as *mut u64 as *mut std::ffi::c_void,
        );
        (r, u)
    }
}

/// Return freed host heap pages back to the OS via `malloc_trim(0)`.
pub fn trim_host() {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::malloc_trim(0);
    }
    TRIMS.fetch_add(1, Relaxed);
}

/// Synchronize the CUDA context, trim the default CUDA memory pool (`cuMemPoolTrimTo(pool, 0)`),
/// and release freed host heap pages (`malloc_trim(0)`). Never fails the caller.
pub fn trim(dev: &cudarc::driver::CudaDevice) {
    use cudarc::driver::sys;
    if dev.bind_to_thread().is_err() {
        return;
    }
    unsafe {
        sys::cuCtxSynchronize();
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        if sys::cuDeviceGetDefaultMemPool(&mut pool, *dev.cu_device()) == sys::CUresult::CUDA_SUCCESS {
            sys::cuMemPoolTrimTo(pool, 0);
        }
        #[cfg(target_os = "linux")]
        libc::malloc_trim(0);
    }
    TRIMS.fetch_add(1, Relaxed);
}
