//! `ergo::gpu::mem` — GB10 UMA Memory Governor (`crate::memwatch`), pressure-driven `trim()`,
//! and Blackwell L2 cache residency pinning (`crate::l2_pin`) for hot Ergo router/norm/residual tables.

use super::graph::ErgoGraphCache;
use std::sync::atomic::{AtomicU64, Ordering};

/// High-water UMA headroom floor (GiB): below this `MemAvailable`, trim graph & prefix caches.
pub const UMA_TRIM_FLOOR_BYTES: u64 = 6u64 << 30;
/// Critical UMA emergency floor (GiB): reject new requests / aggressive cache purge.
pub const UMA_CRITICAL_FLOOR_BYTES: u64 = 3u64 << 30;

static TRIM_CALLS: AtomicU64 = AtomicU64::new(0);
static TRIM_GRAPHS_FREED: AtomicU64 = AtomicU64::new(0);
static TRIM_PREFIX_FREED: AtomicU64 = AtomicU64::new(0);

pub fn trim_metrics() -> (u64, u64, u64) {
    (
        TRIM_CALLS.load(Ordering::Relaxed),
        TRIM_GRAPHS_FREED.load(Ordering::Relaxed),
        TRIM_PREFIX_FREED.load(Ordering::Relaxed),
    )
}

/// Read current Linux `MemAvailable` in bytes (exact UMA free headroom on Grace-Blackwell GB10).
pub fn uma_available_bytes() -> u64 {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UmaPressure {
    Ok,
    Trim,
    Critical,
}

pub fn check_pressure() -> UmaPressure {
    let avail = uma_available_bytes();
    if avail == 0 {
        return UmaPressure::Ok;
    }
    if avail < UMA_CRITICAL_FLOOR_BYTES {
        UmaPressure::Critical
    } else if avail < UMA_TRIM_FLOOR_BYTES {
        UmaPressure::Trim
    } else {
        UmaPressure::Ok
    }
}

/// Trim reclaimable runtime caches (CUDA graphs + prefix KV blocks) when UMA pressure rises.
pub fn trim(graphs: &mut ErgoGraphCache, evict_prefix_fn: impl FnOnce() -> usize) -> (usize, usize) {
    TRIM_CALLS.fetch_add(1, Ordering::Relaxed);
    let g_freed = graphs.clear();
    let p_freed = evict_prefix_fn();
    TRIM_GRAPHS_FREED.fetch_add(g_freed as u64, Ordering::Relaxed);
    TRIM_PREFIX_FREED.fetch_add(p_freed as u64, Ordering::Relaxed);
    (g_freed, p_freed)
}

/// Apply Blackwell L2 persistence policy (`crate::l2_pin::pin_stream_window`) to pin
/// hot router/norm/residual weights on the primary compute stream.
pub fn pin_hot_l2(stream: cudarc::driver::sys::CUstream, ptr: u64, bytes: usize) {
    let clamped = bytes.min(16 << 20);
    let _ = crate::l2_pin::pin_stream_window(stream, ptr, clamped, 0.75);
}
