//! `flint::tp` — Velo-Fabric `TP = 1, 2, 3, 4, 6, 8` tensor + expert parallelism, per-rank shard
//! shipping (`ShardFormat::Flint`), multi-rail RDMA collective transport, and head/node orchestration
//! for `RecursiveSI/flint-v1.1-nvfp4` and `RecursiveSI/flint-v1.1`.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use anyhow::Result;
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;
use std::sync::Arc;
use xport::Xport;

fn default_one_f32() -> f32 {
    1.0
}

/// Head -> Node lockstep RPC operations over the retained cluster TCP control stream.
#[derive(Serialize, Deserialize, Debug)]
pub enum Op {
    /// Prefill / single-lane decode forward pass for `ids` starting at position `p0`.
    Forward {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        need_logits: bool,
    },
    /// Multi-lane continuous-batching decode step across `B` active lanes in one forward pass (`T == 0` and `T > 0`).
    ForwardBatched {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
        ids: Vec<u32>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        #[serde(default)]
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        seeds: Vec<u64>,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_mask: Option<(Vec<u32>, usize, Vec<i32>)>,
    },
    /// Fused speculative `VerifyAndCommit` (`Flint-DFlash2` / `copy_span` / `suffix_draft` / `copy_record`) with exact
    /// lossless Real-Q / Deterministic Leviathan rejection sampling at `T >= 0`, incremental penalties, and `<think>`-aware JSON schema masks.
    VerifyAndCommit {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        #[serde(default)]
        q_cands: Option<Vec<Vec<(u32, f32)>>>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_mask: Option<(Vec<u32>, usize, Vec<i32>)>,
    },
    /// Lockstep DFlash2 context KV ring commit from `ws.df2_taps`.
    Df2CommitCtx {
        lane: usize,
        rows: usize,
        p0: usize,
    },
    /// Lockstep DFlash2 context KV ring commit across batched decode rows.
    Df2CommitCtxBatched {
        lanes: Vec<usize>,
        p0s: Vec<usize>,
    },
    /// Lockstep DFlash2 block-diffusion draft round (for vocab-sharded `TP > 1`).
    Df2Draft {
        lane: usize,
        anchor: u32,
        p0: usize,
        cap: usize,
        temperature: f32,
        #[serde(default = "default_one_f32")]
        top_p: f32,
        seed: u64,
    },
    /// Reset DFlash2 lane cursor to 0.
    Df2Reset {
        lane: usize,
    },
    /// Copy-Span Tier 2 (`COPYPF`, 64–256 tokens) chunked verify + exact Leviathan commit.
    CopyPfVerifyAndCommit {
        lane: usize,
        p0: usize,
        ids: Vec<u32>,
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        #[serde(default)]
        pen: Option<crate::sampler::SparsePenalties>,
    },
    /// Sparse in-place OpenAI penalties on `ws.logits` before `Op::Sample`.
    ApplyPenalties(crate::sampler::SparsePenalties),
    /// `<think>`-aware JSON-schema constrained decoding bitsets on `ws.logits` before `Op::Sample`.
    ApplySchemaMask {
        rows: usize,
        words: Vec<u32>,
        nw: usize,
        flags: Vec<i32>,
    },
    /// Vocab-parallel sampling across all ranks with lockstep check against previous token.
    Sample {
        temperature: f32,
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        prev_check: Vec<u32>,
    },
    /// Save prefix-cache snapshot into cost-weighted `slot` for `lane`.
    SnapSave { lane: usize, slot: usize, pos: usize },
    /// Restore prefix-cache snapshot from `slot` into `lane` at `pos`.
    SnapRestore { lane: usize, slot: usize, pos: usize },
    /// Evict prefix-cache `slots` under UMA memory pressure and trim allocator.
    SnapEvict { slots: Vec<usize> },
    /// Compute final RMSNorm + vocab-parallel LM head from `lane.last_hidden` (exact-prompt prefix hit, 0 layers!).
    LogitsFromLastHidden { lane: usize },
    Shutdown,
}

/// Active TP state attached to a `GpuModel`.
pub struct TpRank {
    pub x: Xport,
    pub nodes: Option<Vec<TcpStream>>,
}

impl TpRank {
    pub fn new(_dev: &Arc<CudaDevice>, x: Xport, nodes: Option<Vec<TcpStream>>) -> Result<Self> {
        Ok(Self { x, nodes })
    }

    pub fn broadcast(&mut self, op: &Op) -> Result<()> {
        if let Some(streams) = self.nodes.as_mut() {
            for s in streams.iter_mut() {
                crate::cluster::send_json(s, op)?;
            }
        }
        Ok(())
    }
}
