//! `ergo::gpu::graph` — Bounded LRU CUDA Graph cache (`GRAPH_CAP = 64`) for Ergo decode,
//! DSpark verify, and DSpark draft rounds.
//!
//! Enforces Wave A cross-family parity: every captured `CUgraphExec` is bounded by `GRAPH_CAP`,
//! evicting the least-recently-used graph (calling `cuGraphExecDestroy`) before capturing new
//! shapes so unified-memory footprint never drifts upward under mixed batch sizes!

use anyhow::{ensure, Result};
use cudarc::driver::sys;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum simultaneously retained `CUgraphExec` handles (Wave A governance cap).
pub const GRAPH_CAP: usize = 64;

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

/// Graph capture key: independent of token positions / lane contents (which live in device
/// buffers updated via `htod_async` before replay).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ErgoGraphKey {
    pub kind: u8,       // 0 = target decode/verify, 1 = dspark draft block, 2 = dspark commit
    pub rows: usize,
    pub n_splits: usize,
    pub capture_taps: bool,
}

struct GraphEntry {
    exec: sys::CUgraphExec,
    last_used: u64,
    replays: u64,
}

impl Drop for GraphEntry {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            GRAPHS_LIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Bounded LRU CUDA Graph cache (`GRAPH_CAP = 64`).
pub struct ErgoGraphCache {
    cap: usize,
    clock: u64,
    entries: HashMap<ErgoGraphKey, GraphEntry>,
}

unsafe impl Send for ErgoGraphCache {}

impl ErgoGraphCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.clamp(1, GRAPH_CAP),
            clock: 0,
            entries: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clear every captured graph immediately (called by `ergo::gpu::mem::trim()` under UMA pressure).
    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        if n > 0 {
            GRAPH_EVICTS.fetch_add(n as u64, Ordering::Relaxed);
        }
        n
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= self.cap {
            if let Some(oldest_k) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_k);
                GRAPH_EVICTS.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }

    /// Replay a cached graph for `key`, or capture+instantiate+launch via `capture_fn` on miss.
    pub fn replay_or_capture<F>(
        &mut self,
        stream: sys::CUstream,
        key: ErgoGraphKey,
        capture_fn: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = self.clock;
            entry.replays += 1;
            GRAPH_HITS.fetch_add(1, Ordering::Relaxed);
            let r = unsafe { sys::cuGraphLaunch(entry.exec, stream) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "ergo cuGraphLaunch: {r:?}");
            return Ok(());
        }

        GRAPH_MISSES.fetch_add(1, Ordering::Relaxed);
        self.evict_if_full();

        let r0 = unsafe {
            sys::cuStreamBeginCapture_v2(
                stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "ergo cuStreamBeginCapture: {r0:?}");

        let body_res = capture_fn();

        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r1 = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe { let _ = sys::cuGraphDestroy(graph); }
            }
            return Err(e);
        }
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null(), "ergo cuStreamEndCapture: {r1:?}");

        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r2 = unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
        };
        unsafe { let _ = sys::cuGraphDestroy(graph); }
        ensure!(r2 == sys::CUresult::CUDA_SUCCESS && !exec.is_null(), "ergo cuGraphInstantiate: {r2:?}");

        GRAPHS_LIVE.fetch_add(1, Ordering::Relaxed);
        let r3 = unsafe { sys::cuGraphLaunch(exec, stream) };
        ensure!(r3 == sys::CUresult::CUDA_SUCCESS, "ergo cuGraphLaunch(first): {r3:?}");

        self.entries.insert(
            key,
            GraphEntry {
                exec,
                last_used: self.clock,
                replays: 1,
            },
        );
        Ok(())
    }
}
