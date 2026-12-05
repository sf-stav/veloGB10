//! `gemma4::tp` — Full-topology (`TP1 / TP2 / TP3 / TP4 / TP6 / TP8`) Velo-Fabric tensor &
//! sequence parallelism for Gemma 4.
//!
//! Process model (matching `inkling2::tp` and `dsv41::tp`):
//! - Head (`--server --model-dir <pack> --tp 2|3|4|6|8`): ships pack (+ optional DFlash draft dir)
//!   via the content-addressed RoCEv2 blob cache, preloads `GPU_GEMMA4` + `GPU_DSV41` PTX before
//!   the RDMA handshake, brings up Velo-Fabric (`G4Xport` / `TpBranch::Gemma4`), loads its shard,
//!   waits for every node's `Ready`, and binds HTTP.
//! - Nodes (`--node --port 29500`): zero-config — receive options, argv, and pack from the head,
//!   load their `Rank` shard, and replay the head's lockstep `Op`s over TCP_NODELAY while exchanging
//!   activations over Velo-Fabric dual-rail RoCEv2 (CUDA-Graph-native PDL decode/verify + SP/Ulysses prefill).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use anyhow::{Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::Arc;

/// Per-row sampling parameters for vocab-parallel GPU sampling & coupled Gumbel-Max DFlash.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub min_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl SampleParams {
    #[inline]
    pub const fn greedy() -> Self {
        Self { temperature: 0.0, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 0 }
    }
}

/// Maximum per-rank candidate count for vocab-parallel top-K / top-P GPU sampling (`world * 64 <= 512`).
pub const SAMPLE_TOPK_CAP: usize = 64;

/// Lockstep model operation announced by rank 0 to every peer node before execution.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum Op {
    /// Prefill / chunked forward: segments `(lane, p0, len)`, token ids, optional vision span ids,
    /// output row indices, and head-encoded vision feature rows `(chunk_row, [n_vis][H] f32)`.
    Forward {
        segs: Vec<(usize, usize, usize)>,
        ids: Vec<u32>,
        spans: Vec<u32>,
        out: Vec<usize>,
        img: Vec<(usize, Vec<f32>)>,
        taps: bool,
    },
    /// Decode / speculative verify (`1..=32` rows, CUDA-Graph capturable on Velo-Fabric).
    Verify {
        segs: Vec<(usize, Vec<u32>, usize)>,
        graph: bool,
        taps: bool,
    },
    /// Vocab-parallel GPU sampling (greedy OR exact top_k/top_p + coupled Gumbel-Max) with
    /// 1-step-lagging lockstep verification (`check` = previous step tokens).
    Sample {
        params: Vec<SampleParams>,
        check: Vec<u32>,
    },
    /// Sparse in-place OpenAI repetition / frequency / presence penalties on local shard logits [rows, vn].
    ApplyPenalties {
        rows: usize,
        entries: Vec<(u16, u32, u32)>,
        rep: Vec<f32>,
        freq: Vec<f32>,
        pres: Vec<f32>,
    },
    /// JSON-schema constrained decoding bitsets on `ws.logits` before `Op::Sample`.
    ApplySchemaMask {
        rows: usize,
        words: Vec<u32>,
        nw: usize,
        flags: Vec<i32>,
    },
    /// Gather full-vocabulary logits to host (for CPU `top_p`/`top_k`/logprobs lanes).
    Logits { n: usize },
    /// DFlash / DFlash2: ingest newly captured target hidden taps into the drafter's KV ring.
    DFlashIngest {
        lane: usize,
        n_rows: usize,
        pos0: usize,
    },
    /// DFlash / DFlash2 parallel block draft on a lane (coupled Gumbel-Max with `samp` for lossless
    /// speculative decoding at BOTH `temperature == 0.0` AND `temperature > 0.0`!).
    DFlashDraft {
        lane: usize,
        anchor: u32,
        pos: usize,
        block_size: usize,
        samp: SampleParams,
    },
    /// COPYPF1: prefill-width copy stretch (`2..=2048` rows) verified in 32-row lm_head+sample strips
    /// with early-exit on first disagreement and zero-copy KV rollback (`kv.pos[lane] = pos0 + n_acc + 1`).
    CopyPrefillVerify {
        lane: usize,
        pos0: usize,
        ids: Vec<u32>,
        samp0: SampleParams,
        taps: bool,
        check: Vec<u32>,
    },
    /// Fused 1-RPC Verify + Sample (+ optional tap ingest on a single lane) — eliminates 1–2 TCP
    /// round-trips per round on plain decode, Copy-Span Tier 1, and suffix drafting!
    VerifyAndSample {
        segs: Vec<(usize, Vec<u32>, usize)>,
        graph: bool,
        taps: bool,
        params: Vec<SampleParams>,
        /// When `Some((lane, pos0))` and `taps == true`, accepts `segs[0]` tokens `[1..]` against
        /// sampled draws in lockstep, rolls back `kv.pos[lane]`, and ingests `n_acc + 1` taps!
        ingest_copy: Option<(usize, usize)>,
        check: Vec<u32>,
    },
    /// Fused 1-RPC DFlash / DFlash2 round across `1..=8` concurrent lanes (`lanes.len() * block_size <= 32`):
    /// replaces 4 sequential TCP RPCs (`DFlashDraft` -> `Verify` -> `Sample` -> `DFlashIngest`) with
    /// ONE lockstep RPC executing CUDA-Graphed batched draft -> CUDA-Graphed batched verify -> 1-RTT
    /// all_gather_bytes sample -> exact rollback -> sharded batched tap ingest!
    DFlashRound {
        lanes: Vec<(usize, u32, usize, SampleParams)>,
        block_size: usize,
        check: Vec<u32>,
    },
    /// Prefix-cache snapshot save / restore / evict on every rank (keyed by prompt+VL prefix hash).
    SnapSave { lane: usize, key: u64 },
    SnapRestore { lane: usize, key: u64 },
    SnapEvict { keys: Vec<u64> },
    Shutdown,
}

/// Per-rank Velo-Fabric TP runtime state held by `GpuModel`.
pub struct TpRank {
    pub x: xport::G4Xport,
    /// Head-only TCP control streams to peer ranks `1..world`.
    pub ctl: Option<RefCell<Vec<std::net::TcpStream>>>,
    /// Previous sampled tokens for 1-step-lagging lockstep check.
    pub last: RefCell<Vec<u32>>,
    /// GPU scratch `[32][world][SAMPLE_TOPK_CAP][2]` f32 for vocab-parallel top-K/top-P & greedy exchanges.
    pub rec: CudaSlice<f32>,
}

static OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn ops_sent() -> u64 { OPS.load(std::sync::atomic::Ordering::Relaxed) }

impl TpRank {
    pub fn new(dev: &Arc<CudaDevice>, x: xport::G4Xport, ctl: Option<Vec<std::net::TcpStream>>) -> Result<Self> {
        let w = x.world;
        let mut rec = dev.alloc_zeros::<f32>(32 * w * SAMPLE_TOPK_CAP * 2)?;
        dev.memset_zeros(&mut rec)?;
        if let Some(v) = &ctl {
            for s in v { let _ = s.set_nodelay(true); }
        }
        Ok(Self {
            x,
            ctl: ctl.map(RefCell::new),
            last: RefCell::new(Vec::new()),
            rec,
        })
    }

    pub fn announce(&self, op: Op) -> Result<()> {
        if let Some(c) = &self.ctl {
            OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for (i, s) in c.borrow_mut().iter_mut().enumerate() {
                crate::cluster::send_json(s, &op)
                    .with_context(|| format!("gemma4 TP: control stream to node rank {} lost", i + 1))?;
            }
        }
        Ok(())
    }
}
