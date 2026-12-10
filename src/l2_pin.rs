//! Frontier 7 #1 — GB10 24 MiB L2 Cache Persistence Pinning (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE` +
//! `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
//!
//! Hardware verified on NVIDIA GB10 (`sm_121a`):
//!   - Total L2 cache: 24 MiB / GPU (**192 MiB aggregate across 8 boxes**, >2 TB/s/GPU = ~8× LPDDR5x)
//!   - Max persisting L2 partition: **18 MiB / GPU** (**144 MiB aggregate across 8 boxes**)
//!   - Max access policy window: **128 MiB**
//!
//! Controlled via `--l2-pin-mib <N>` (default `0` = disabled so GB10 keeps all 24 MiB normal L2 unless
//! explicitly enabled for a stream with an active persisting window; max 18 MiB hw limit).

use cudarc::driver::{sys, CudaDevice};
use std::sync::atomic::{AtomicUsize, Ordering};

static ARMED_BYTES: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_PHASE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Phase-switched persisting L2 partition (GB10 persisting-L2 GEMM-cliff defense):
///   - `is_decode == false` (prefill): sets `CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0` so GB10
///     keeps all 24 MiB of normal L2 during wide GEMMs (avoids GB10's -50.2% persisting-L2 GEMM cliff).
///   - `is_decode == true` (decode/verify): restores the armed `--l2-pin-mib` persisting partition.
/// No-op when `--l2-pin-mib == 0` or when already in the requested phase.
pub fn set_persisting_l2_phase(dev: &CudaDevice, is_decode: bool) {
    let armed = ARMED_BYTES.load(Ordering::Relaxed);
    if armed == 0 {
        return;
    }
    let want = if is_decode { armed } else { 0 };
    if ACTIVE_PHASE_BYTES.load(Ordering::Relaxed) == want {
        return;
    }
    let _ = dev.bind_to_thread();
    unsafe {
        if sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want)
            == sys::CUresult::CUDA_SUCCESS
        {
            ACTIVE_PHASE_BYTES.store(want, Ordering::Relaxed);
        }
    }
}

/// Resolved persisting L2 partition target in bytes (`--l2-pin-mib`, default 0 = disabled).
pub fn target_bytes() -> usize {
    let mib = crate::opts::get(crate::opt!("l2-pin-mib"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    mib * 1024 * 1024
}

/// Arm the CUDA context's persisting L2 cache partition once (safe & idempotent; clamps to hardware max).
/// Returns the armed persisting L2 bytes (0 if disabled or unsupported).
pub fn init_persisting_l2(dev: &CudaDevice) -> usize {
    let want = target_bytes();
    if want == 0 {
        return 0;
    }
    let prev = ARMED_BYTES.load(Ordering::Relaxed);
    if prev > 0 {
        return prev;
    }
    let _ = dev.bind_to_thread();
    unsafe {
        let mut cu_dev: sys::CUdevice = 0;
        if sys::cuCtxGetDevice(&mut cu_dev) != sys::CUresult::CUDA_SUCCESS {
            return 0;
        }
        let mut max_persist: i32 = 0;
        let mut l2_total: i32 = 0;
        let r1 = sys::cuDeviceGetAttribute(
            &mut max_persist,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            cu_dev,
        );
        let _ = sys::cuDeviceGetAttribute(
            &mut l2_total,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
            cu_dev,
        );
        if r1 != sys::CUresult::CUDA_SUCCESS || max_persist <= 0 {
            return 0;
        }
        let bytes = want.min(max_persist as usize);
        if sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes)
            == sys::CUresult::CUDA_SUCCESS
        {
            if ARMED_BYTES
                .compare_exchange(0, bytes, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                ACTIVE_PHASE_BYTES.store(bytes, Ordering::Relaxed);
                crate::reprintln!(
                    "[l2-pin] persisting L2 partition armed: {} MiB / {} MiB hw max ({} MiB L2; --l2-pin-mib)",
                    bytes >> 20,
                    (max_persist as usize) >> 20,
                    (l2_total as usize) >> 20
                );
            }
            return bytes;
        }
    }
    0
}

/// Bind a persisting L2 access policy window on `stream` covering `[base_ptr, base_ptr + num_bytes)`.
/// Hot accesses inside the window prefer L2 residency (`PERSISTING`); streaming accesses outside evict normally.
pub fn pin_stream_window(stream: sys::CUstream, base_ptr: u64, num_bytes: usize, hit_ratio: f32) -> bool {
    let armed = ARMED_BYTES.load(Ordering::Relaxed);
    if armed == 0 || base_ptr == 0 || num_bytes == 0 || stream.is_null() {
        return false;
    }
    unsafe {
        let mut cu_dev: sys::CUdevice = 0;
        if sys::cuCtxGetDevice(&mut cu_dev) != sys::CUresult::CUDA_SUCCESS {
            return false;
        }
        let mut max_win: i32 = 0;
        if sys::cuDeviceGetAttribute(
            &mut max_win,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
            cu_dev,
        ) != sys::CUresult::CUDA_SUCCESS
            || max_win <= 0
        {
            return false;
        }
        let win_bytes = num_bytes.min(max_win as usize);
        let mut val: sys::CUstreamAttrValue = std::mem::zeroed();
        val.accessPolicyWindow = sys::CUaccessPolicyWindow {
            base_ptr: base_ptr as *mut std::ffi::c_void,
            num_bytes: win_bytes,
            hitRatio: hit_ratio.clamp(0.0, 1.0),
            hitProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
            missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
        };
        sys::cuStreamSetAttribute(
            stream,
            sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &val,
        ) == sys::CUresult::CUDA_SUCCESS
    }
}

/// Reset a stream's L2 access policy window back to default (NORMAL).
pub fn reset_stream_window(stream: sys::CUstream) {
    if stream.is_null() {
        return;
    }
    unsafe {
        let mut val: sys::CUstreamAttrValue = std::mem::zeroed();
        val.accessPolicyWindow.num_bytes = 0;
        let _ = sys::cuStreamSetAttribute(
            stream,
            sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &val,
        );
    }
}

/// Wave 1 (C38): Isolate memory synchronization domain on `stream` (`CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE` = 1 for
/// RDMA/transport streams vs `CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT` = 0 for compute streams) so Blackwell's coherence
/// fences do not needlessly serialize unrelated traffic across domains. Uses raw CUDA 12+ ABI attribute ID 10
/// (`CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN`) since `cudarc::driver::sys` predates CUDA 12.x enum variants; safe no-op
/// if unsupported by the driver.
pub fn set_stream_mem_sync_domain(stream: sys::CUstream, remote: bool) -> bool {
    if stream.is_null() {
        return false;
    }
    extern "C" {
        #[link_name = "cuStreamSetAttribute"]
        fn cu_stream_set_attribute_raw(h_stream: sys::CUstream, attr: u32, value: *const [u8; 64]) -> sys::CUresult;
    }
    const CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN: u32 = 10;
    let domain: u32 = if remote { 1 } else { 0 };
    let mut raw = [0u8; 64];
    raw[0..4].copy_from_slice(&domain.to_ne_bytes());
    unsafe {
        cu_stream_set_attribute_raw(stream, CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN, &raw)
            == sys::CUresult::CUDA_SUCCESS
    }
}
