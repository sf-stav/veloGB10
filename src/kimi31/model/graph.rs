//! `kimi31::model::graph` — Bounded LRU CUDA Graph cache (`GRAPH_CAP = 64`) for `M = 1` decode steps
//! (matches `CROSS_FAMILY_PARITY_CATALOGUE` Tier-0 requirement: bounded `CUgraphExec` pool with LRU eviction).

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::sys;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Maximum live `CUgraphExec` handles retained per rank (LRU-evicted above this cap).
/// W7b: Capped at 48 (~2.8 GiB max vs ~5.5 GiB at 128) paired with `min_warmup_hits` filtering
/// so steady-state solo + concurrent graphs stay pinned while UMA hosts retain >=16 GiB free.
pub const GRAPH_CAP: usize = 56;

static GRAPHS_LIVE: AtomicU64 = AtomicU64::new(0);
static GRAPHS_CAPTURED: AtomicU64 = AtomicU64::new(0);
static GRAPHS_REPLAYED: AtomicU64 = AtomicU64::new(0);

pub fn graphs_live() -> u64 {
    GRAPHS_LIVE.load(Relaxed)
}
pub fn graphs_captured() -> u64 {
    GRAPHS_CAPTURED.load(Relaxed)
}
pub fn graphs_replayed() -> u64 {
    GRAPHS_REPLAYED.load(Relaxed)
}

/// Power-of-two DSA indexer score-width bucket (`256, 512, 1024, 2048, ..., 131072`) so one captured
/// decode graph serves hundreds/thousands of consecutive decode steps without recapture.
pub fn score_bucket(kv_len: usize, max_stride: usize) -> usize {
    let want = kv_len.max(1).min(max_stride);
    let mut b = 256usize;
    while b < want && b < max_stride {
        b = b.saturating_mul(2);
    }
    b.min(max_stride).max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeGraphKey {
    pub state_id: u64,
    pub score_bucket: usize,
    pub topk_k: usize,
    pub m: usize,
    pub verify: bool,
    pub has_post_mask: bool,
}

struct GraphEntry {
    exec: sys::CUgraphExec,
    last_used: u64,
}

/// Bounded LRU cache of captured `M = 1` decode CUDA graphs.
pub struct DecodeGraphCache {
    enabled: bool,
    seen: HashMap<DecodeGraphKey, u32>,
    entries: HashMap<DecodeGraphKey, GraphEntry>,
    clock: u64,
    failed: Option<String>,
}

unsafe impl Send for DecodeGraphCache {}

impl DecodeGraphCache {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            seen: HashMap::new(),
            entries: HashMap::new(),
            clock: 0,
            failed: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled && self.failed.is_none()
    }

    /// Execute `body` via captured CUDA graph if available; warms up eagerly on first sight of `key`,
    /// captures on second sight, and replays via `cuGraphLaunch` on all subsequent steps.
    /// Returns `Ok(true)` if executed via graph, `Ok(false)` if caller should run eagerly.
    pub fn try_run(
        &mut self,
        stream: sys::CUstream,
        key: DecodeGraphKey,
        sync_fn: impl FnOnce() -> Result<()>,
        body: impl FnMut() -> Result<()>,
    ) -> Result<bool> {
        self.try_run_after(stream, key, 1, sync_fn, body)
    }

    /// W7b: Same as `try_run`, but requires `min_warmup_hits` eager sightings before capturing a graph
    /// so transient concurrent ramp-down / branching shapes never thrash or evict hot steady-state graphs!
    pub fn try_run_after(
        &mut self,
        stream: sys::CUstream,
        key: DecodeGraphKey,
        min_warmup_hits: u32,
        sync_fn: impl FnOnce() -> Result<()>,
        mut body: impl FnMut() -> Result<()>,
    ) -> Result<bool> {
        if !self.is_enabled() {
            return Ok(false);
        }

        if !self.entries.contains_key(&key) {
            // Warmup eagerly until `key` proves hot enough to justify capturing a graph slot.
            let hits = self.seen.entry(key).or_insert(0);
            *hits = hits.saturating_add(1);
            if *hits <= min_warmup_hits {
                return Ok(false);
            }

            sync_fn()?;
            let mut graph: sys::CUgraph = std::ptr::null_mut();
            let r0 = unsafe {
                sys::cuStreamBeginCapture_v2(
                    stream,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                )
            };
            let body_res = if r0 != sys::CUresult::CUDA_SUCCESS {
                Err(anyhow!("cuStreamBeginCapture_v2: {r0:?}"))
            } else {
                body()
            };
            let r1 = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
            if let Err(e) = body_res.and_then(|_| {
                ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture: {r1:?}");
                Ok(())
            }) {
                if !graph.is_null() {
                    unsafe {
                        let _ = sys::cuGraphDestroy(graph);
                    }
                }
                let msg = format!("{e:#}");
                crate::boot_report::warn(&format!("kimi31 decode CUDA graph capture disabled: {msg}"));
                self.failed = Some(msg);
                return Ok(false);
            }

            self.evict_if_full();
            let mut exec: sys::CUgraphExec = std::ptr::null_mut();
            let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
            if ri != sys::CUresult::CUDA_SUCCESS {
                let msg = format!("cuGraphInstantiateWithFlags: {ri:?}");
                crate::boot_report::warn(&format!("kimi31 decode CUDA graph instantiate disabled: {msg}"));
                self.failed = Some(msg);
                return Ok(false);
            }

            self.clock += 1;
            self.entries.insert(
                key,
                GraphEntry {
                    exec,
                    last_used: self.clock,
                },
            );
            GRAPHS_LIVE.fetch_add(1, Relaxed);
            GRAPHS_CAPTURED.fetch_add(1, Relaxed);
        }

        self.clock += 1;
        let clk = self.clock;
        let ent = self.entries.get_mut(&key).unwrap();
        ent.last_used = clk;
        let rl = unsafe { sys::cuGraphLaunch(ent.exec, stream) };
        ensure!(rl == sys::CUresult::CUDA_SUCCESS, "cuGraphLaunch: {rl:?}");
        GRAPHS_REPLAYED.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= GRAPH_CAP {
            if let Some((&oldest_k, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) {
                if let Some(old) = self.entries.remove(&oldest_k) {
                    // W7c: Reset sighting counter on eviction so evicted transient shapes must
                    // prove themselves hot again instead of ping-ponging evictions.
                    self.seen.remove(&oldest_k);
                    unsafe {
                        let _ = sys::cuGraphExecDestroy(old.exec);
                    }
                    GRAPHS_LIVE.fetch_sub(1, Relaxed);
                }
            } else {
                break;
            }
        }
    }
}

impl Drop for DecodeGraphCache {
    fn drop(&mut self) {
        for (_, e) in self.entries.drain() {
            unsafe {
                let _ = sys::cuGraphExecDestroy(e.exec);
            }
            GRAPHS_LIVE.fetch_sub(1, Relaxed);
        }
    }
}
