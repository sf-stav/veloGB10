//! `minicpm5::gpu::graph` — Bounded LRU CUDA Graph cache (`GRAPH_CAP = 64`) for
//! `MiniCPM5` decode/verify (`M = 1..64`) and `DWarp-v1` draft/commit rounds.

use anyhow::{ensure, Result};
use cudarc::driver::sys;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub const GRAPH_CAP: usize = 192;

static GRAPHS_LIVE: AtomicU64 = AtomicU64::new(0);
static GRAPH_HITS: AtomicU64 = AtomicU64::new(0);
static GRAPH_MISSES: AtomicU64 = AtomicU64::new(0);
static GRAPH_EVICTS: AtomicU64 = AtomicU64::new(0);

pub fn metrics() -> (u64, u64, u64, u64) {
    (
        GRAPHS_LIVE.load(Ordering::Relaxed),
        GRAPH_HITS.load(Ordering::Relaxed),
        GRAPH_MISSES.load(Ordering::Relaxed),
        GRAPH_EVICTS.load(Ordering::Relaxed),
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MiniCpm5GraphKey {
    pub kind: u8,         // 0 = target decode/verify, 1 = dwarp draft, 2 = dwarp ctx commit
    pub rows: usize,
    pub n_splits: usize,
    pub capture_taps: bool,
    pub tree_mode: bool,
    pub vp_top_s: bool,
    pub num_lanes: usize,
}

struct GraphEntry {
    exec: sys::CUgraphExec,
    last_used: u64,
}

impl Drop for GraphEntry {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe { let _ = sys::cuGraphExecDestroy(self.exec); }
            GRAPHS_LIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

pub struct MiniCpm5GraphCache {
    cap: usize,
    clock: u64,
    entries: HashMap<MiniCpm5GraphKey, GraphEntry>,
}

unsafe impl Send for MiniCpm5GraphCache {}

impl MiniCpm5GraphCache {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.clamp(1, GRAPH_CAP), clock: 0, entries: HashMap::new() }
    }

    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }

    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        if n > 0 { GRAPH_EVICTS.fetch_add(n as u64, Ordering::Relaxed); }
        n
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= self.cap {
            if let Some(k) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone()) {
                self.entries.remove(&k);
                GRAPH_EVICTS.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }

    pub fn replay_or_capture<F>(
        &mut self,
        stream: sys::CUstream,
        key: MiniCpm5GraphKey,
        capture_fn: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = self.clock;
            let r = unsafe { sys::cuGraphLaunch(entry.exec, stream) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 cuGraphLaunch: {r:?}");
            GRAPH_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }

        self.evict_if_full();
        let rb = unsafe {
            sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        };
        ensure!(rb == sys::CUresult::CUDA_SUCCESS, "mc5 cuStreamBeginCapture_v2: {rb:?}");
        let body_res = capture_fn();
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let re = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() { unsafe { let _ = sys::cuGraphDestroy(graph); } }
            return Err(e);
        }
        ensure!(re == sys::CUresult::CUDA_SUCCESS && !graph.is_null(), "mc5 cuStreamEndCapture: {re:?}");

        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe { let _ = sys::cuGraphDestroy(graph); }
        ensure!(ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null(), "mc5 cuGraphInstantiate: {ri:?}");

        let rl = unsafe { sys::cuGraphLaunch(exec, stream) };
        if rl != sys::CUresult::CUDA_SUCCESS {
            unsafe { let _ = sys::cuGraphExecDestroy(exec); }
            anyhow::bail!("mc5 cuGraphLaunch (initial): {rl:?}");
        }
        GRAPHS_LIVE.fetch_add(1, Ordering::Relaxed);
        GRAPH_MISSES.fetch_add(1, Ordering::Relaxed);
        self.entries.insert(key, GraphEntry { exec, last_used: self.clock });
        Ok(false)
    }
}
