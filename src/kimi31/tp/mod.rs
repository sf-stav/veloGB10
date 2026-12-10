//! `kimi31::tp` — Velo-Fabric TP=1/2/4/8 support for `moonshotai/Kimi-K3.1-Pro`.

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use self::xport::Xport;
use anyhow::{bail, ensure, Result};
use cudarc::driver::CudaDevice;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

/// Control-plane op broadcast by rank 0 (head, e.g. `.18`) to peer workers (`.11`–`.17`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Op {
    Reset,
    ForwardChunk {
        tokens: Vec<u32>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
        /// Local chunk row indices `[0..tokens.len())` carrying Rank-0 spliced vision embeddings
        /// (non-zero ranks zero these rows before Layer-0 embed AllReduce).
        #[serde(default)]
        vis_positions: Vec<i32>,
    },
    /// Speculative multi-token verify (`M = 1..=16`): runs full forward saving per-step KDA
    /// snapshots and returns greedy argmax (`topk_k=1`) or top-K candidates (`topk_k=64`) for all `M` rows.
    Verify {
        tokens: Vec<u32>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    },
    /// Commit `kept` (`1..=total`) verified tokens; if `kept < total`, rolls back KDA state to
    /// snapshot `kept - 1` and rewinds `state.seq_len` in ~0.25 ms (zero replay!).
    CommitVerify {
        kept: usize,
        total: usize,
    },
    /// Run one DSpark block-parallel + sequential Markov draft step from `anchor`.
    /// When `sample` is `Some`, uses probabilistic top-64 drafting synchronized via `sample.seed`.
    DsparkPropose {
        anchor: u32,
        #[serde(default)]
        sample: Option<crate::kimi31::serve::sample::DsparkSampleCfg>,
    },
    /// K10: Fused `CommitVerify` + next `DsparkPropose` in ONE compact binary TCP frame
    /// (cuts 1 of 3 per-round TCP control RTTs and runs commit+draft back-to-back on GPU!).
    CommitAndPropose {
        kept: usize,
        total: usize,
        anchor: u32,
        #[serde(default)]
        sample: Option<crate::kimi31::serve::sample::DsparkSampleCfg>,
    },
    /// Lockstep multi-turn prefix cache snapshot save into `slot`.
    SavePrefix {
        slot: usize,
    },
    /// Lockstep multi-turn prefix cache snapshot restore from `slot`.
    RestorePrefix {
        slot: usize,
    },
    /// Lockstep UMA-pressure eviction of prefix cache `slots` + GPU/host pool trim.
    EvictPrefix {
        slots: Vec<usize>,
    },
    /// Toggle K12 FreeLong working-set assembly on all TP ranks (`--dspark-freelong on|off`).
    SetFreeLong(bool),
    /// K21: Reset `lane` and bind its contiguous KV slab `[kv_base .. kv_base + max_seq_len)` inside shared arena.
    ResetLane {
        lane: usize,
        kv_base: usize,
        max_seq_len: usize,
    },
    /// K21: Run a prefill/decode chunk on `lane`.
    ForwardChunkLane {
        lane: usize,
        tokens: Vec<u32>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
        /// Local chunk row indices `[0..tokens.len())` carrying Rank-0 spliced vision embeddings.
        #[serde(default)]
        vis_positions: Vec<i32>,
    },
    /// K21: Packed multi-lane verify (`1..=4` lanes, total `M <= 16`) in ONE forward pass + ONE top-K AllReduce.
    VerifyPacked {
        lanes: Vec<(usize, Vec<u32>)>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    },
    /// K21: Fused multi-lane commit (`total > 0`) and optional DSpark propose in ONE binary TCP frame.
    CommitAndProposePacked {
        ops: Vec<(usize, usize, usize, Option<(u32, Option<crate::kimi31::serve::sample::DsparkSampleCfg>)>)>,
    },
    /// K21: Lockstep prefix cache save from `lane` into `slot`.
    SavePrefixLane {
        lane: usize,
        slot: usize,
    },
    /// K21: Lockstep prefix cache restore from `slot` into `lane`.
    RestorePrefixLane {
        lane: usize,
        slot: usize,
    },
    /// K21: Standalone DSpark propose on `lane`.
    DsparkProposeLane {
        lane: usize,
        anchor: u32,
        #[serde(default)]
        sample: Option<crate::kimi31::serve::sample::DsparkSampleCfg>,
    },
    /// W7: Branching SpecTree forward verify on `lane` (`1 <= m <= 16`).
    TreeVerifyLane {
        lane: usize,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<u8>,
        anc_masks: Vec<u16>,
        #[serde(default = "default_topk_k")]
        topk_k: usize,
        #[serde(default)]
        penalties: Option<crate::sampler::SparsePenalties>,
        #[serde(default)]
        schema_bits: Option<(Vec<u32>, Vec<i32>, usize)>,
    },
    /// W7: Fused SpecTree path commit + optional DSpark propose on `lane`.
    CommitTreeAndProposeLane {
        lane: usize,
        base_pos: usize,
        accepted_path: Vec<usize>,
        #[serde(default)]
        prop: Option<(u32, Option<crate::kimi31::serve::sample::DsparkSampleCfg>)>,
    },
    Shutdown,
}

fn default_topk_k() -> usize {
    1
}

/// Active TP rank handle attached to `GpuModel`.
pub struct TpRank {
    pub xport: Xport,
    streams: Option<Vec<TcpStream>>,
    argmax_buf: std::sync::Mutex<cudarc::driver::CudaSlice<f32>>,
}

impl TpRank {
    pub fn new(dev: &Arc<CudaDevice>, xport: Xport, streams: Option<Vec<TcpStream>>) -> Result<Self> {
        let cap = xport.world * crate::kimi31::model::state::MAX_VERIFY * 64 * 2;
        let argmax_buf = std::sync::Mutex::new(dev.alloc_zeros::<f32>(cap)?);
        Ok(Self { xport, streams, argmax_buf })
    }

    /// Non-blocking liveness probe across all worker TCP control streams AND RDMA transport health (used by `/health`).
    pub fn workers_alive(&self) -> bool {
        if self.xport.abort_status() != 0 {
            return false;
        }
        let Some(ref streams) = self.streams else {
            return true;
        };
        for s in streams {
            let _ = s.set_nonblocking(true);
            let mut b = [0u8; 1];
            let alive = match s.peek(&mut b) {
                Ok(0) => false, // EOF: worker disconnected
                Ok(_) => true,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => true,
                Err(_) => false,
            };
            let _ = s.set_nonblocking(false);
            if !alive {
                return false;
            }
        }
        true
    }

    /// Broadcast one lockstep op from head (rank 0) to all worker ranks using compact LE binary framing
    /// in ONE single `write_all` per worker (zero JSON overhead, single TCP segment!).
    pub fn broadcast_op(&mut self, op: &Op) -> Result<()> {
        if !matches!(op, Op::Shutdown) {
            self.xport.check_healthy()?;
        }
        let Some(ref mut streams) = self.streams else {
            return Ok(());
        };
        let mut frame = Vec::with_capacity(256);
        frame.extend_from_slice(&0u32.to_le_bytes());
        encode_op_bin(op, &mut frame);
        let payload_len = (frame.len() - 4) as u32;
        frame[0..4].copy_from_slice(&payload_len.to_le_bytes());
        for s in streams.iter_mut() {
            s.write_all(&frame)?;
        }
        Ok(())
    }

    /// Receive one lockstep op on a worker rank.
    pub fn recv_op(stream: &mut TcpStream) -> Result<Op> {
        let mut lb = [0u8; 4];
        stream.read_exact(&mut lb)?;
        let len = u32::from_le_bytes(lb) as usize;
        ensure!(len < 64 * 1024 * 1024, "kimi31 tp op frame too large: {len}");
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf)?;
        decode_op_bin(&buf)
    }

    /// Global vocab-parallel argmax across all TP ranks via Velo-Fabric AllReduce on a tiny `2 * world` F32 slot.
    pub fn reduce_argmax(&self, local_val: f32, local_idx: u32) -> Result<u32> {
        let cands = self.reduce_topk(&[local_val], &[local_idx as i32])?;
        Ok(cands[0].0)
    }

    /// Global vocab-parallel top-K gather across all TP ranks (`k` in `1..=64`):
    /// packs each rank's `(val, bits(id))` into a `world * k * 2` F32 buffer, reduces via Velo-Fabric
    /// RDMA (4 KiB max at TP=8, K=64!), and returns all `world * k` `(token_id, logit)` pairs sorted descending.
    pub fn reduce_topk(&self, local_vals: &[f32], local_idxs: &[i32]) -> Result<Vec<(u32, f32)>> {
        let k = local_vals.len().min(local_idxs.len()).min(64);
        ensure!(k >= 1, "reduce_topk requires k >= 1");
        let w = self.xport.world;
        if w <= 1 {
            let mut out: Vec<(u32, f32)> = (0..k).map(|i| (local_idxs[i] as u32, local_vals[i])).collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return Ok(out);
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let total_f32 = w * k * 2;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * k * 2;
        for i in 0..k {
            host[base + i * 2] = local_vals[i];
            host[base + i * 2 + 1] = f32::from_bits(local_idxs[i] as u32);
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        self.xport.check_healthy()?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let reduced = &reduced_all[..total_f32];
        let mut out = Vec::with_capacity(w * k);
        for r in 0..w {
            let rb = r * k * 2;
            for i in 0..k {
                let v = reduced[rb + i * 2];
                let id = reduced[rb + i * 2 + 1].to_bits();
                if v.is_finite() && v > -1e29 {
                    out.push((id, v));
                }
            }
        }
        if out.is_empty() {
            bail!("kimi31 reduce_topk: all ranks returned non-finite logits");
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Global vocab-parallel greedy argmax across `M` rows (`1..=64`) in ONE RDMA AllReduce!
    /// Used by speculative verification (`suffix_draft` / future drafters) to verify up to 16 rows
    /// in a single 1 KiB RDMA exchange.
    pub fn reduce_argmax_batch(&self, local_vals: &[f32], local_idxs: &[i32]) -> Result<Vec<u32>> {
        let m = local_vals.len();
        ensure!(m >= 1 && m <= 64 && local_idxs.len() == m, "reduce_argmax_batch invalid m={m}");
        let w = self.xport.world;
        if w <= 1 {
            return Ok(local_idxs.iter().map(|&i| i as u32).collect());
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let total_f32 = w * m * 2;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * m * 2;
        for row in 0..m {
            host[base + row * 2] = local_vals[row];
            host[base + row * 2 + 1] = f32::from_bits(local_idxs[row] as u32);
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        self.xport.check_healthy()?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let mut winners = Vec::with_capacity(m);
        for row in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for r in 0..w {
                let off = (r * m + row) * 2;
                let v = reduced_all[off];
                let id = reduced_all[off + 1].to_bits();
                if v > best_v || (v == best_v && id < best_id) {
                    best_v = v;
                    best_id = id;
                }
            }
            winners.push(best_id);
        }
        Ok(winners)
    }

    /// Global vocab-parallel top-K gather across `M` verify rows (`1..=MAX_VERIFY`, `k <= 64`) in ONE RDMA AllReduce!
    /// At TP=8, M=16, K=64 this is a single 64 KiB exchange (~20 us) returning `M` descending candidate lists.
    pub fn reduce_topk_batch(
        &self,
        local_vals: &[f32],
        local_idxs: &[i32],
        m: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let k = k.clamp(1, 64);
        ensure!(
            m >= 1 && m <= crate::kimi31::model::state::MAX_VERIFY
                && local_vals.len() >= m * k
                && local_idxs.len() >= m * k,
            "reduce_topk_batch invalid m={m} k={k}"
        );
        let w = self.xport.world;
        if w <= 1 {
            let mut rows = Vec::with_capacity(m);
            for row in 0..m {
                let off = row * k;
                let mut out: Vec<(u32, f32)> = (0..k)
                    .map(|i| (local_idxs[off + i] as u32, local_vals[off + i]))
                    .filter(|&(_, v)| v.is_finite() && v > -1e29)
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rows.push(out);
            }
            return Ok(rows);
        }
        let mut d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();
        let stride = m * k * 2;
        let total_f32 = w * stride;
        let mut host = vec![0.0f32; total_f32];
        let base = self.xport.rank * stride;
        for row in 0..m {
            let src = row * k;
            let dst = base + row * k * 2;
            for i in 0..k {
                host[dst + i * 2] = local_vals[src + i];
                host[dst + i * 2 + 1] = f32::from_bits(local_idxs[src + i] as u32);
            }
        }
        dev.htod_sync_copy_into(&host, &mut d_buf.slice_mut(0..total_f32))?;
        self.xport.all_reduce_f32_sync(&mut d_buf, total_f32)?;
        self.xport.check_healthy()?;
        let reduced_all = dev.dtoh_sync_copy(&*d_buf)?;
        let mut rows = Vec::with_capacity(m);
        for row in 0..m {
            let mut out = Vec::with_capacity(w * k);
            for r in 0..w {
                let rb = r * stride + row * k * 2;
                for i in 0..k {
                    let v = reduced_all[rb + i * 2];
                    let id = reduced_all[rb + i * 2 + 1].to_bits();
                    if v.is_finite() && v > -1e29 {
                        out.push((id, v));
                    }
                }
            }
            if out.is_empty() {
                bail!("kimi31 reduce_topk_batch: row {row} all ranks non-finite");
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows.push(out);
        }
        Ok(rows)
    }

    /// K10: Zero-host-bounce GPU-packed vocab-parallel top-K gather across `M` rows (`1..=MAX_VERIFY`, `k <= 64`)
    /// directly on `k_gpu.stream`!
    /// - Launches 1-CTA `k31_pack_topk_ar` -> `all_reduce_f32_wire(stream, ..., bf16_wire=false)` on GPU.
    /// - When `need_host_result == false` (all 7 worker ranks!), returns immediately with **ZERO `dtoh` and ZERO CPU sync**!
    /// - When `need_host_result == true` (Rank 0), performs ONE single sync + `dtoh_sync_copy_into` of `total_f32`.
    pub fn reduce_topk_batch_gpu(
        &self,
        k_gpu: &crate::kimi31::gpu::Kimi31Kernels,
        vals_ptr: u64,
        idxs_ptr: u64,
        m: usize,
        k: usize,
        need_host_result: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let k = k.clamp(1, 64);
        ensure!(m >= 1 && m <= crate::kimi31::model::state::MAX_VERIFY, "reduce_topk_batch_gpu invalid m={m}");
        let w = self.xport.world;
        let mk = m * k;
        let stride = mk * 2;
        let total_f32 = w * stride;
        let d_buf = self.argmax_buf.lock().unwrap();
        let dev = d_buf.device();

        use crate::kimi31::gpu::{dp, KArgs};
        let total_pairs = w * mk;
        k_gpu.launch(
            "k31_pack_topk_ar",
            (((total_pairs + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(vals_ptr)
                .v(idxs_ptr)
                .v(dp(&*d_buf))
                .v(self.xport.rank as i32)
                .v(w as i32)
                .v(mk as i32),
        )?;
        if w > 1 {
            self.xport.all_reduce_f32_wire(k_gpu.stream, &*d_buf, total_f32, false)?;
        }
        if !need_host_result {
            self.xport.check_healthy()?;
            return Ok(Vec::new());
        }
        k_gpu.sync()?;
        self.xport.check_healthy()?;
        let mut reduced = vec![0.0f32; total_f32];
        dev.dtoh_sync_copy_into(&d_buf.slice(0..total_f32), &mut reduced)?;
        drop(d_buf);

        let mut rows = Vec::with_capacity(m);
        for row in 0..m {
            let mut out = Vec::with_capacity(w * k);
            for r in 0..w {
                let rb = r * stride + row * k * 2;
                for i in 0..k {
                    let v = reduced[rb + i * 2];
                    let id = reduced[rb + i * 2 + 1].to_bits();
                    if v.is_finite() && v > -1e29 {
                        out.push((id, v));
                    }
                }
            }
            if out.is_empty() {
                bail!("kimi31 reduce_topk_batch_gpu: row {row} all ranks non-finite");
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows.push(out);
        }
        Ok(rows)
    }
}

// ---- K10: Zero-dep compact LE binary codec for lockstep `Op` control frames ----

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_sample(out: &mut Vec<u8>, s: &Option<crate::kimi31::serve::sample::DsparkSampleCfg>) {
    match s {
        None => out.push(0),
        Some(c) => {
            out.push(1);
            put_f32(out, c.temperature);
            put_f32(out, c.top_p);
            put_u32(out, c.top_k as u32);
            put_f32(out, c.min_p);
            put_f32(out, c.repetition_penalty);
            put_f32(out, c.frequency_penalty);
            put_f32(out, c.presence_penalty);
            put_u64(out, c.seed);
        }
    }
}
fn put_penalties(out: &mut Vec<u8>, p: &Option<crate::sampler::SparsePenalties>) {
    match p {
        None => out.push(0),
        Some(sp) => {
            out.push(1);
            put_u32(out, sp.rows as u32);
            put_u32(out, sp.entries.len() as u32);
            for &(r, t, c) in &sp.entries {
                out.extend_from_slice(&r.to_le_bytes());
                put_u32(out, t);
                put_u32(out, c);
            }
            put_u32(out, sp.rep.len() as u32);
            for &v in &sp.rep { put_f32(out, v); }
            put_u32(out, sp.freq.len() as u32);
            for &v in &sp.freq { put_f32(out, v); }
            put_u32(out, sp.pres.len() as u32);
            for &v in &sp.pres { put_f32(out, v); }
        }
    }
}
fn put_schema(out: &mut Vec<u8>, s: &Option<(Vec<u32>, Vec<i32>, usize)>) {
    match s {
        None => out.push(0),
        Some((w, f, nw)) => {
            out.push(1);
            put_u32(out, *nw as u32);
            put_u32(out, w.len() as u32);
            for &v in w { put_u32(out, v); }
            put_u32(out, f.len() as u32);
            for &v in f { out.extend_from_slice(&v.to_le_bytes()); }
        }
    }
}

fn encode_op_bin(op: &Op, out: &mut Vec<u8>) {
    match op {
        Op::Reset => out.push(0),
        Op::ForwardChunk { tokens, topk_k, penalties, schema_bits, vis_positions } => {
            out.push(1);
            put_u32(out, tokens.len() as u32);
            for &t in tokens { put_u32(out, t); }
            put_u32(out, *topk_k as u32);
            put_penalties(out, penalties);
            put_schema(out, schema_bits);
            put_u32(out, vis_positions.len() as u32);
            for &p in vis_positions { out.extend_from_slice(&p.to_le_bytes()); }
        }
        Op::Verify { tokens, topk_k, penalties, schema_bits } => {
            out.push(2);
            put_u32(out, tokens.len() as u32);
            for &t in tokens { put_u32(out, t); }
            put_u32(out, *topk_k as u32);
            put_penalties(out, penalties);
            put_schema(out, schema_bits);
        }
        Op::CommitVerify { kept, total } => {
            out.push(3);
            put_u32(out, *kept as u32);
            put_u32(out, *total as u32);
        }
        Op::DsparkPropose { anchor, sample } => {
            out.push(4);
            put_u32(out, *anchor);
            put_sample(out, sample);
        }
        Op::CommitAndPropose { kept, total, anchor, sample } => {
            out.push(5);
            put_u32(out, *kept as u32);
            put_u32(out, *total as u32);
            put_u32(out, *anchor);
            put_sample(out, sample);
        }
        Op::SavePrefix { slot } => {
            out.push(6);
            put_u32(out, *slot as u32);
        }
        Op::RestorePrefix { slot } => {
            out.push(7);
            put_u32(out, *slot as u32);
        }
        Op::EvictPrefix { slots } => {
            out.push(8);
            put_u32(out, slots.len() as u32);
            for &s in slots { put_u32(out, s as u32); }
        }
        Op::SetFreeLong(on) => {
            out.push(10);
            out.push(if *on { 1 } else { 0 });
        }
        Op::ResetLane { lane, kv_base, max_seq_len } => {
            out.push(11);
            put_u32(out, *lane as u32);
            put_u32(out, *kv_base as u32);
            put_u32(out, *max_seq_len as u32);
        }
        Op::ForwardChunkLane { lane, tokens, topk_k, penalties, schema_bits, vis_positions } => {
            out.push(12);
            put_u32(out, *lane as u32);
            put_u32(out, tokens.len() as u32);
            for &t in tokens { put_u32(out, t); }
            put_u32(out, *topk_k as u32);
            put_penalties(out, penalties);
            put_schema(out, schema_bits);
            put_u32(out, vis_positions.len() as u32);
            for &p in vis_positions { out.extend_from_slice(&p.to_le_bytes()); }
        }
        Op::VerifyPacked { lanes, topk_k, penalties, schema_bits } => {
            out.push(13);
            put_u32(out, lanes.len() as u32);
            for (l, toks) in lanes {
                put_u32(out, *l as u32);
                put_u32(out, toks.len() as u32);
                for &t in toks { put_u32(out, t); }
            }
            put_u32(out, *topk_k as u32);
            put_penalties(out, penalties);
            put_schema(out, schema_bits);
        }
        Op::CommitAndProposePacked { ops } => {
            out.push(14);
            put_u32(out, ops.len() as u32);
            for (l, kept, total, prop) in ops {
                put_u32(out, *l as u32);
                put_u32(out, *kept as u32);
                put_u32(out, *total as u32);
                match prop {
                    None => out.push(0),
                    Some((anchor, samp)) => {
                        out.push(1);
                        put_u32(out, *anchor);
                        put_sample(out, samp);
                    }
                }
            }
        }
        Op::SavePrefixLane { lane, slot } => {
            out.push(15);
            put_u32(out, *lane as u32);
            put_u32(out, *slot as u32);
        }
        Op::RestorePrefixLane { lane, slot } => {
            out.push(16);
            put_u32(out, *lane as u32);
            put_u32(out, *slot as u32);
        }
        Op::DsparkProposeLane { lane, anchor, sample } => {
            out.push(17);
            put_u32(out, *lane as u32);
            put_u32(out, *anchor);
            put_sample(out, sample);
        }
        Op::TreeVerifyLane { lane, tokens, parents, depths, anc_masks, topk_k, penalties, schema_bits } => {
            out.push(18);
            put_u32(out, *lane as u32);
            put_u32(out, tokens.len() as u32);
            for &t in tokens { put_u32(out, t); }
            for &p in parents { out.extend_from_slice(&p.to_le_bytes()); }
            for &d in depths { out.push(d); }
            for &a in anc_masks { out.extend_from_slice(&a.to_le_bytes()); }
            put_u32(out, *topk_k as u32);
            put_penalties(out, penalties);
            put_schema(out, schema_bits);
        }
        Op::CommitTreeAndProposeLane { lane, base_pos, accepted_path, prop } => {
            out.push(19);
            put_u32(out, *lane as u32);
            put_u32(out, *base_pos as u32);
            put_u32(out, accepted_path.len() as u32);
            for &p in accepted_path { put_u32(out, p as u32); }
            match prop {
                None => out.push(0),
                Some((anchor, samp)) => {
                    out.push(1);
                    put_u32(out, *anchor);
                    put_sample(out, samp);
                }
            }
        }
        Op::Shutdown => out.push(9),
    }
}

struct BinCur<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> BinCur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.buf.len(), "kimi31 tp op truncated");
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap())) }

    fn sample(&mut self) -> Result<Option<crate::kimi31::serve::sample::DsparkSampleCfg>> {
        if self.u8()? == 0 {
            return Ok(None);
        }
        Ok(Some(crate::kimi31::serve::sample::DsparkSampleCfg {
            temperature: self.f32()?,
            top_p: self.f32()?,
            top_k: self.u32()? as usize,
            min_p: self.f32()?,
            repetition_penalty: self.f32()?,
            frequency_penalty: self.f32()?,
            presence_penalty: self.f32()?,
            seed: self.u64()?,
        }))
    }
    fn penalties(&mut self) -> Result<Option<crate::sampler::SparsePenalties>> {
        if self.u8()? == 0 {
            return Ok(None);
        }
        let rows = self.u32()? as usize;
        let ne = self.u32()? as usize;
        let mut entries = Vec::with_capacity(ne);
        for _ in 0..ne {
            entries.push((self.u16()?, self.u32()?, self.u32()?));
        }
        let nr = self.u32()? as usize;
        let mut rep = Vec::with_capacity(nr);
        for _ in 0..nr { rep.push(self.f32()?); }
        let nf = self.u32()? as usize;
        let mut freq = Vec::with_capacity(nf);
        for _ in 0..nf { freq.push(self.f32()?); }
        let np = self.u32()? as usize;
        let mut pres = Vec::with_capacity(np);
        for _ in 0..np { pres.push(self.f32()?); }
        Ok(Some(crate::sampler::SparsePenalties { rows, entries, rep, freq, pres }))
    }
    fn schema(&mut self) -> Result<Option<(Vec<u32>, Vec<i32>, usize)>> {
        if self.u8()? == 0 {
            return Ok(None);
        }
        let nw = self.u32()? as usize;
        let wl = self.u32()? as usize;
        let mut w = Vec::with_capacity(wl);
        for _ in 0..wl { w.push(self.u32()?); }
        let fl = self.u32()? as usize;
        let mut f = Vec::with_capacity(fl);
        for _ in 0..fl { f.push(self.i32()?); }
        Ok(Some((w, f, nw)))
    }
}

fn decode_op_bin(buf: &[u8]) -> Result<Op> {
    let mut c = BinCur { buf, pos: 0 };
    match c.u8()? {
        0 => Ok(Op::Reset),
        1 => {
            let n = c.u32()? as usize;
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n { tokens.push(c.u32()?); }
            let topk_k = c.u32()? as usize;
            let penalties = c.penalties()?;
            let schema_bits = c.schema()?;
            let nv = c.u32()? as usize;
            let mut vis_positions = Vec::with_capacity(nv);
            for _ in 0..nv { vis_positions.push(c.i32()?); }
            Ok(Op::ForwardChunk { tokens, topk_k, penalties, schema_bits, vis_positions })
        }
        2 => {
            let n = c.u32()? as usize;
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n { tokens.push(c.u32()?); }
            let topk_k = c.u32()? as usize;
            let penalties = c.penalties()?;
            let schema_bits = c.schema()?;
            Ok(Op::Verify { tokens, topk_k, penalties, schema_bits })
        }
        3 => Ok(Op::CommitVerify { kept: c.u32()? as usize, total: c.u32()? as usize }),
        4 => Ok(Op::DsparkPropose { anchor: c.u32()?, sample: c.sample()? }),
        5 => Ok(Op::CommitAndPropose {
            kept: c.u32()? as usize,
            total: c.u32()? as usize,
            anchor: c.u32()?,
            sample: c.sample()?,
        }),
        6 => Ok(Op::SavePrefix { slot: c.u32()? as usize }),
        7 => Ok(Op::RestorePrefix { slot: c.u32()? as usize }),
        8 => {
            let n = c.u32()? as usize;
            let mut slots = Vec::with_capacity(n);
            for _ in 0..n { slots.push(c.u32()? as usize); }
            Ok(Op::EvictPrefix { slots })
        }
        9 => Ok(Op::Shutdown),
        10 => Ok(Op::SetFreeLong(c.u8()? != 0)),
        11 => Ok(Op::ResetLane {
            lane: c.u32()? as usize,
            kv_base: c.u32()? as usize,
            max_seq_len: c.u32()? as usize,
        }),
        12 => {
            let lane = c.u32()? as usize;
            let n = c.u32()? as usize;
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n { tokens.push(c.u32()?); }
            let topk_k = c.u32()? as usize;
            let penalties = c.penalties()?;
            let schema_bits = c.schema()?;
            let nv = c.u32()? as usize;
            let mut vis_positions = Vec::with_capacity(nv);
            for _ in 0..nv { vis_positions.push(c.i32()?); }
            Ok(Op::ForwardChunkLane { lane, tokens, topk_k, penalties, schema_bits, vis_positions })
        }
        13 => {
            let nl = c.u32()? as usize;
            let mut lanes = Vec::with_capacity(nl);
            for _ in 0..nl {
                let l = c.u32()? as usize;
                let n = c.u32()? as usize;
                let mut toks = Vec::with_capacity(n);
                for _ in 0..n { toks.push(c.u32()?); }
                lanes.push((l, toks));
            }
            let topk_k = c.u32()? as usize;
            let penalties = c.penalties()?;
            let schema_bits = c.schema()?;
            Ok(Op::VerifyPacked { lanes, topk_k, penalties, schema_bits })
        }
        14 => {
            let n = c.u32()? as usize;
            let mut ops = Vec::with_capacity(n);
            for _ in 0..n {
                let l = c.u32()? as usize;
                let kept = c.u32()? as usize;
                let total = c.u32()? as usize;
                let prop = if c.u8()? == 0 {
                    None
                } else {
                    let anchor = c.u32()?;
                    let samp = c.sample()?;
                    Some((anchor, samp))
                };
                ops.push((l, kept, total, prop));
            }
            Ok(Op::CommitAndProposePacked { ops })
        }
        15 => Ok(Op::SavePrefixLane { lane: c.u32()? as usize, slot: c.u32()? as usize }),
        16 => Ok(Op::RestorePrefixLane { lane: c.u32()? as usize, slot: c.u32()? as usize }),
        17 => Ok(Op::DsparkProposeLane {
            lane: c.u32()? as usize,
            anchor: c.u32()?,
            sample: c.sample()?,
        }),
        18 => {
            let lane = c.u32()? as usize;
            let n = c.u32()? as usize;
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n { tokens.push(c.u32()?); }
            let mut parents = Vec::with_capacity(n);
            for _ in 0..n { parents.push(c.i32()?); }
            let mut depths = Vec::with_capacity(n);
            for _ in 0..n { depths.push(c.u8()?); }
            let mut anc_masks = Vec::with_capacity(n);
            for _ in 0..n { anc_masks.push(c.u16()?); }
            let topk_k = c.u32()? as usize;
            let penalties = c.penalties()?;
            let schema_bits = c.schema()?;
            Ok(Op::TreeVerifyLane { lane, tokens, parents, depths, anc_masks, topk_k, penalties, schema_bits })
        }
        19 => {
            let lane = c.u32()? as usize;
            let base_pos = c.u32()? as usize;
            let n = c.u32()? as usize;
            let mut accepted_path = Vec::with_capacity(n);
            for _ in 0..n { accepted_path.push(c.u32()? as usize); }
            let prop = if c.u8()? == 0 {
                None
            } else {
                let anchor = c.u32()?;
                let samp = c.sample()?;
                Some((anchor, samp))
            };
            Ok(Op::CommitTreeAndProposeLane { lane, base_pos, accepted_path, prop })
        }
        tag => bail!("kimi31 tp unknown op tag {tag}"),
    }
}

#[cfg(test)]
mod vis_wire_tests {
    use super::*;

    #[test]
    fn forward_chunk_vis_positions_binary_roundtrip() {
        let op1 = Op::ForwardChunk {
            tokens: vec![10, 163605, 163605, 20],
            topk_k: 1,
            penalties: None,
            schema_bits: None,
            vis_positions: vec![1, 2],
        };
        let mut buf = Vec::new();
        encode_op_bin(&op1, &mut buf);
        match decode_op_bin(&buf).unwrap() {
            Op::ForwardChunk { tokens, vis_positions, .. } => {
                assert_eq!(tokens, vec![10, 163605, 163605, 20]);
                assert_eq!(vis_positions, vec![1, 2]);
            }
            other => panic!("unexpected op: {other:?}"),
        }

        let op2 = Op::ForwardChunkLane {
            lane: 3,
            tokens: vec![1, 2, 3],
            topk_k: 64,
            penalties: None,
            schema_bits: None,
            vis_positions: vec![0, 2],
        };
        buf.clear();
        encode_op_bin(&op2, &mut buf);
        match decode_op_bin(&buf).unwrap() {
            Op::ForwardChunkLane { lane, tokens, topk_k, vis_positions, .. } => {
                assert_eq!(lane, 3);
                assert_eq!(tokens, vec![1, 2, 3]);
                assert_eq!(topk_k, 64);
                assert_eq!(vis_positions, vec![0, 2]);
            }
            other => panic!("unexpected op: {other:?}"),
        }
    }
}
