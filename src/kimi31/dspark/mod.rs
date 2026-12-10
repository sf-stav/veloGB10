//! `kimi31::dspark` — Lossless DSpark block-parallel + sequential Markov drafter
//! for `moonshotai/Kimi-K3.1-Pro` (`Inferact/Kimi-K3.1-Pro-DSpark` BF16 and
//! `darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6` MUL1).

pub mod config;
pub mod skeleton_sam;
pub mod tree;
pub mod weights;

pub use config::DsparkConfig;
pub use skeleton_sam::{SkeletonHit, SkeletonSam};
pub use tree::{SpecTree, TreeVerifyMode, TreeVerifyOutcome};
pub use weights::DsparkWeights;

use crate::kimi31::gpu::{dp, KArgs, Kimi31Kernels};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct DsparkProposal {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
    /// Per-slot normalized draft distributions `q_i(v)` when probabilistic drafting (`temp > 0`) was used;
    /// empty when pure greedy drafting (`q_i = one_hot(tokens[i])`).
    pub draft_dists: Vec<Vec<(u32, f32)>>,
}

/// Per-sequence GPU state & scratch buffers for the DSpark drafter (~12 MB/rank + ~173 MB/rank FP8 FreeLong archive @ 256K).
pub struct DsparkState {
    pub ctx_len: usize,
    pub max_seq_len: usize,
    pub window: usize,
    pub block_size: usize,
    pub n_taps: usize,
    pub kv_heads_local: usize,
    pub head_dim: usize,
    pub taps_bf16: CudaSlice<u16>,    // [MAX_M, n_taps * H]
    pub fc_in_slice: CudaSlice<u16>,  // [MAX_M, fc_in_local]
    pub th_bf16: CudaSlice<u16>,      // [MAX_M, H]
    pub k_ring: Vec<CudaSlice<u16>>,  // [n_layers][window * kv_heads_local * 64]
    pub v_ring: Vec<CudaSlice<u16>>,  // [n_layers][window * kv_heads_local * 64]
    // K12 FreeLong FP8 E4M3FN pre-RoPE archive + working-set selection buffer
    pub k_arch_fp8: Vec<CudaSlice<u8>>,  // [n_layers][max_seq_len * kv_heads_local * head_dim]
    pub k_arch_sc: Vec<CudaSlice<u16>>,  // [n_layers][max_seq_len * kv_heads_local] (FP16)
    pub v_arch_fp8: Vec<CudaSlice<u8>>,  // [n_layers][max_seq_len * kv_heads_local * head_dim]
    pub v_arch_sc: Vec<CudaSlice<u16>>,  // [n_layers][max_seq_len * kv_heads_local] (FP16)
    pub freelong_pos: CudaSlice<i32>,    // [window]
    pub k_tmp: CudaSlice<u16>,        // [MAX_M, kv_heads_local * 64]
    pub v_tmp: CudaSlice<u16>,        // [MAX_M, kv_heads_local * 64]
    pub hidden: CudaSlice<u16>,       // [block_size, H]
    pub norm_out: CudaSlice<u16>,     // [block_size, H]
    pub q: CudaSlice<u16>,            // [block_size, q_heads_local * 64]
    pub attn_out: CudaSlice<u16>,     // [block_size, q_heads_local * 64]
    pub mlp_gate: CudaSlice<u16>,     // [block_size, inter_local]
    pub mlp_up: CudaSlice<u16>,       // [block_size, inter_local]
    pub base_logits: CudaSlice<u16>,  // [block_size, v_local]
    pub markov_bias: CudaSlice<u16>,  // [v_local]
    pub prev_ids: CudaSlice<i32>,     // [block_size]
    pub conf_probs: CudaSlice<f32>,   // [block_size]
    pub argmax_val: CudaSlice<f32>,   // [64]
    pub argmax_idx: CudaSlice<i32>,   // [64]
    // CUDA-graph-safe ctx_len/ingest_pos + batched 7-row top-64 + 1-kernel Rank-0 Markov chain buffers
    pub ctx_len_dev: CudaSlice<i32>,       // [1]
    pub ingest_pos_dev: CudaSlice<i32>,    // [1]
    pub topk_val: CudaSlice<f32>,          // [block_size * 64]
    pub topk_idx: CudaSlice<i32>,          // [block_size * 64]
    pub short_ids: CudaSlice<i32>,         // [256]
    pub short_base: CudaSlice<f32>,        // [256]
    pub short_out: CudaSlice<f32>,         // [256]
    pub markov_ids: CudaSlice<i32>,        // [block_size * 256]
    pub markov_base: CudaSlice<f32>,       // [block_size * 256]
    pub markov_counts: CudaSlice<i32>,     // [block_size * 256]
    pub markov_k_lens: CudaSlice<i32>,     // [block_size]
    pub markov_u_rand: CudaSlice<f32>,     // [block_size]
    pub markov_out_tok: CudaSlice<i32>,    // [block_size]
    pub markov_out_prev: CudaSlice<i32>,   // [block_size]
    pub markov_out_q_ids: CudaSlice<i32>,  // [block_size * 64]
    pub markov_out_q_probs: CudaSlice<f32>,// [block_size * 64]
    pub markov_out_q_len: CudaSlice<i32>,  // [block_size]
}

impl DsparkState {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        w: &DsparkWeights,
        v_local: usize,
        max_m: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let cfg = &w.cfg;
        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let win = cfg.sliding_window;
        let kv_dim = w.kv_heads_local * cfg.head_dim;
        let q_dim = w.q_heads_local * cfg.head_dim;
        let cap_m = max_m.max(b);
        let arch_cap = max_seq_len.max(1);

        let mut k_ring = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ring = Vec::with_capacity(cfg.num_hidden_layers);
        let mut k_arch_fp8 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut k_arch_sc = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_arch_fp8 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_arch_sc = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ring.push(dev.alloc_zeros::<u16>(win * kv_dim)?);
            v_ring.push(dev.alloc_zeros::<u16>(win * kv_dim)?);
            k_arch_fp8.push(dev.alloc_zeros::<u8>(arch_cap * kv_dim)?);
            k_arch_sc.push(dev.alloc_zeros::<u16>(arch_cap * w.kv_heads_local)?);
            v_arch_fp8.push(dev.alloc_zeros::<u8>(arch_cap * kv_dim)?);
            v_arch_sc.push(dev.alloc_zeros::<u16>(arch_cap * w.kv_heads_local)?);
        }

        Ok(Self {
            ctx_len: 0,
            max_seq_len: arch_cap,
            window: win,
            block_size: b,
            n_taps: cfg.n_taps(),
            kv_heads_local: w.kv_heads_local,
            head_dim: cfg.head_dim,
            // W2/W3/W8-3b: Direct-slice tap capture writes straight into `fc_in_slice` (`cap_m`, up to 8192);
            // `th_bf16`, `k_tmp`, `v_tmp` stay capped at `4096` (chunked ingest saves ~960 MiB across 8 lanes!).
            taps_bf16: dev.alloc_zeros::<u16>(b * cfg.n_taps() * h)?,
            fc_in_slice: dev.alloc_zeros::<u16>(cap_m * w.fc_in_local)?,
            th_bf16: dev.alloc_zeros::<u16>(cap_m.min(4096) * h)?,
            k_ring,
            v_ring,
            k_arch_fp8,
            k_arch_sc,
            v_arch_fp8,
            v_arch_sc,
            freelong_pos: dev.alloc_zeros::<i32>(win.max(1))?,
            k_tmp: dev.alloc_zeros::<u16>(cap_m.min(4096) * kv_dim)?,
            v_tmp: dev.alloc_zeros::<u16>(cap_m.min(4096) * kv_dim)?,
            hidden: dev.alloc_zeros::<u16>(b * h)?,
            norm_out: dev.alloc_zeros::<u16>(b * h)?,
            q: dev.alloc_zeros::<u16>(b * q_dim)?,
            attn_out: dev.alloc_zeros::<u16>(b * q_dim)?,
            mlp_gate: dev.alloc_zeros::<u16>(b * w.inter_local)?,
            mlp_up: dev.alloc_zeros::<u16>(b * w.inter_local)?,
            base_logits: dev.alloc_zeros::<u16>(b * v_local)?,
            markov_bias: dev.alloc_zeros::<u16>(v_local)?,
            prev_ids: dev.alloc_zeros::<i32>(b)?,
            conf_probs: dev.alloc_zeros::<f32>(b)?,
            argmax_val: dev.alloc_zeros::<f32>(64)?,
            argmax_idx: dev.alloc_zeros::<i32>(64)?,
            ctx_len_dev: dev.alloc_zeros::<i32>(1)?,
            ingest_pos_dev: dev.alloc_zeros::<i32>(1)?,
            topk_val: dev.alloc_zeros::<f32>(b * 64)?,
            topk_idx: dev.alloc_zeros::<i32>(b * 64)?,
            short_ids: dev.alloc_zeros::<i32>(256)?,
            short_base: dev.alloc_zeros::<f32>(256)?,
            short_out: dev.alloc_zeros::<f32>(256)?,
            markov_ids: dev.alloc_zeros::<i32>(b * 256)?,
            markov_base: dev.alloc_zeros::<f32>(b * 256)?,
            markov_counts: dev.alloc_zeros::<i32>(b * 256)?,
            markov_k_lens: dev.alloc_zeros::<i32>(b)?,
            markov_u_rand: dev.alloc_zeros::<f32>(b)?,
            markov_out_tok: dev.alloc_zeros::<i32>(b)?,
            markov_out_prev: dev.alloc_zeros::<i32>(b)?,
            markov_out_q_ids: dev.alloc_zeros::<i32>(b * 64)?,
            markov_out_q_probs: dev.alloc_zeros::<f32>(b * 64)?,
            markov_out_q_len: dev.alloc_zeros::<i32>(b)?,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// W2a: Directly record ONLY the rank-local column slice intersecting `[fc_in_start, fc_in_start + fc_in_local)`
    /// straight into `fc_in_slice` (8x less tap DRAM, skips 3-4 of 5 tap layers on TP=8, deletes slice_cols!).
    pub fn record_tap_slice(
        &self,
        k: &Kimi31Kernels,
        partial_block_ptr: u64,
        delta_ptr: u64,
        m: usize,
        h: usize,
        tap_idx: usize,
        fc_in_start: usize,
        fc_in_local: usize,
    ) -> Result<()> {
        self.record_tap_slice_at(k, partial_block_ptr, delta_ptr, m, h, tap_idx, fc_in_start, fc_in_local, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_tap_slice_at(
        &self,
        k: &Kimi31Kernels,
        partial_block_ptr: u64,
        delta_ptr: u64,
        m: usize,
        h: usize,
        tap_idx: usize,
        fc_in_start: usize,
        fc_in_local: usize,
        dst_row_off: usize,
    ) -> Result<()> {
        let tap_lo = tap_idx * h;
        let tap_hi = tap_lo + h;
        let fc_hi = fc_in_start + fc_in_local;
        let ov_lo = tap_lo.max(fc_in_start);
        let ov_hi = tap_hi.min(fc_hi);
        if ov_lo >= ov_hi {
            return Ok(());
        }
        let src_col0 = ov_lo - tap_lo;
        let dst_col0 = ov_lo - fc_in_start;
        let seg_len = ov_hi - ov_lo;
        let total = m * seg_len;
        let dst_ptr = dp(&self.fc_in_slice) + ((dst_row_off * fc_in_local * 2) as u64);
        k.launch(
            "k31_dspark_tap_add_slice_bf16",
            (((total + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_block_ptr)
                .v(delta_ptr)
                .v(dst_ptr)
                .v(m as i32)
                .v(h as i32)
                .v(fc_in_local as i32)
                .v(src_col0 as i32)
                .v(dst_col0 as i32)
                .v(seg_len as i32),
        )
    }

    /// Record one target layer's `partial_block + delta_bf16` into `taps_bf16` (100% CUDA-graph safe!).
    pub fn record_tap(
        &self,
        k: &Kimi31Kernels,
        partial_block_ptr: u64,
        delta_ptr: u64,
        m: usize,
        h: usize,
        tap_idx: usize,
    ) -> Result<()> {
        let total = m * h;
        k.launch(
            "k31_dspark_tap_add_bf16",
            (((total + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(partial_block_ptr)
                .v(delta_ptr)
                .v(dp(&self.taps_bf16))
                .v(m as i32)
                .v(h as i32)
                .v(tap_idx as i32)
                .v(self.n_taps as i32),
        )
    }
}

/// Shared scratch arena for W2b `BatchDSpark` (`total_b <= 32`, ~4 MiB total on TP=8).
pub struct BatchDsparkScratch {
    pub cap_rows: usize,
    pub fc_in_pack: CudaSlice<u16>,      // [cap_rows, fc_in_local]
    pub th_pack: CudaSlice<u16>,         // [cap_rows, H]
    pub hidden: CudaSlice<u16>,          // [cap_rows, H]
    pub norm_out: CudaSlice<u16>,        // [cap_rows, H]
    pub q: CudaSlice<u16>,               // [cap_rows, q_dim]
    pub k_tmp: CudaSlice<u16>,           // [cap_rows, kv_dim]
    pub v_tmp: CudaSlice<u16>,           // [cap_rows, kv_dim]
    pub attn_out: CudaSlice<u16>,        // [cap_rows, q_dim]
    pub mlp_gate: CudaSlice<u16>,        // [cap_rows, inter_local]
    pub mlp_up: CudaSlice<u16>,          // [cap_rows, inter_local]
    pub base_logits: CudaSlice<u16>,     // [cap_rows, v_local]
    pub topk_val: CudaSlice<f32>,        // [cap_rows * 64]
    pub topk_idx: CudaSlice<i32>,        // [cap_rows * 64]
    // Compact packed lane metadata (MAX_LANES = 8)
    pub row_lane: CudaSlice<i32>,        // [cap_rows]
    pub row_off: CudaSlice<i32>,         // [cap_rows]
    pub lane_row_start: CudaSlice<i32>,  // [8]
    pub lane_row_len: CudaSlice<i32>,    // [8]
    pub lane_ctx_len: CudaSlice<i32>,    // [8]
    pub lane_arch_cap: CudaSlice<i32>,   // [8]
    pub lane_fc_ptrs: CudaSlice<u64>,    // [8]
    pub k_ring_ptrs: CudaSlice<u64>,     // [n_layers * 8]
    pub v_ring_ptrs: CudaSlice<u64>,     // [n_layers * 8]
    pub k_arch_ptrs: CudaSlice<u64>,     // [n_layers * 8]
    pub k_arch_sc_ptrs: CudaSlice<u64>,  // [n_layers * 8]
    pub v_arch_ptrs: CudaSlice<u64>,     // [n_layers * 8]
    pub v_arch_sc_ptrs: CudaSlice<u64>,  // [n_layers * 8]
    // W7: Packed parallel multi-lane Markov & confidence buffers (~200 KB total -> 1 launch + 1 packed DtoH!)
    pub markov_ids: CudaSlice<i32>,        // [cap_rows * 256]
    pub markov_base: CudaSlice<f32>,       // [cap_rows * 256]
    pub markov_counts: CudaSlice<i32>,     // [cap_rows * 256]
    pub markov_k_lens: CudaSlice<i32>,     // [cap_rows]
    pub markov_u_rand: CudaSlice<f32>,     // [cap_rows]
    pub markov_lane_anchor: CudaSlice<i32>,     // [8]
    pub markov_lane_is_sampled: CudaSlice<i32>, // [8]
    pub markov_lane_temp: CudaSlice<f32>,       // [8]
    pub markov_lane_top_p: CudaSlice<f32>,      // [8]
    pub markov_lane_top_k: CudaSlice<i32>,      // [8]
    pub markov_lane_min_p: CudaSlice<f32>,      // [8]
    pub markov_lane_rep: CudaSlice<f32>,        // [8]
    pub markov_lane_freq: CudaSlice<f32>,       // [8]
    pub markov_lane_pres: CudaSlice<f32>,       // [8]
    pub markov_out_tok: CudaSlice<i32>,    // [cap_rows]
    pub markov_out_prev: CudaSlice<i32>,   // [cap_rows]
    pub markov_out_q_ids: CudaSlice<i32>,  // [cap_rows * 64]
    pub markov_out_q_probs: CudaSlice<f32>,// [cap_rows * 64]
    pub markov_out_q_len: CudaSlice<i32>,  // [cap_rows]
    pub conf_probs: CudaSlice<f32>,        // [cap_rows]
}

impl BatchDsparkScratch {
    pub fn alloc(dev: &Arc<CudaDevice>, w: &DsparkWeights, v_local: usize, cap_rows: usize) -> Result<Self> {
        let h = w.cfg.hidden_size;
        let q_dim = w.q_heads_local * w.cfg.head_dim;
        let kv_dim = w.kv_heads_local * w.cfg.head_dim;
        let nl = w.layers.len();
        let max_lanes = crate::kimi31::model::state::MAX_LANES;
        Ok(Self {
            cap_rows,
            fc_in_pack: dev.alloc_zeros::<u16>(cap_rows * w.fc_in_local)?,
            th_pack: dev.alloc_zeros::<u16>(cap_rows * h)?,
            hidden: dev.alloc_zeros::<u16>(cap_rows * h)?,
            norm_out: dev.alloc_zeros::<u16>(cap_rows * h)?,
            q: dev.alloc_zeros::<u16>(cap_rows * q_dim)?,
            k_tmp: dev.alloc_zeros::<u16>(cap_rows * kv_dim)?,
            v_tmp: dev.alloc_zeros::<u16>(cap_rows * kv_dim)?,
            attn_out: dev.alloc_zeros::<u16>(cap_rows * q_dim)?,
            mlp_gate: dev.alloc_zeros::<u16>(cap_rows * w.inter_local)?,
            mlp_up: dev.alloc_zeros::<u16>(cap_rows * w.inter_local)?,
            base_logits: dev.alloc_zeros::<u16>(cap_rows * v_local)?,
            topk_val: dev.alloc_zeros::<f32>(cap_rows * 64)?,
            topk_idx: dev.alloc_zeros::<i32>(cap_rows * 64)?,
            row_lane: dev.alloc_zeros::<i32>(cap_rows)?,
            row_off: dev.alloc_zeros::<i32>(cap_rows)?,
            lane_row_start: dev.alloc_zeros::<i32>(max_lanes)?,
            lane_row_len: dev.alloc_zeros::<i32>(max_lanes)?,
            lane_ctx_len: dev.alloc_zeros::<i32>(max_lanes)?,
            lane_arch_cap: dev.alloc_zeros::<i32>(max_lanes)?,
            lane_fc_ptrs: dev.alloc_zeros::<u64>(max_lanes)?,
            k_ring_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            v_ring_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            k_arch_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            k_arch_sc_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            v_arch_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            v_arch_sc_ptrs: dev.alloc_zeros::<u64>(nl * max_lanes)?,
            markov_ids: dev.alloc_zeros::<i32>(cap_rows * 256)?,
            markov_base: dev.alloc_zeros::<f32>(cap_rows * 256)?,
            markov_counts: dev.alloc_zeros::<i32>(cap_rows * 256)?,
            markov_k_lens: dev.alloc_zeros::<i32>(cap_rows)?,
            markov_u_rand: dev.alloc_zeros::<f32>(cap_rows)?,
            markov_lane_anchor: dev.alloc_zeros::<i32>(max_lanes)?,
            markov_lane_is_sampled: dev.alloc_zeros::<i32>(max_lanes)?,
            markov_lane_temp: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_lane_top_p: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_lane_top_k: dev.alloc_zeros::<i32>(max_lanes)?,
            markov_lane_min_p: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_lane_rep: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_lane_freq: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_lane_pres: dev.alloc_zeros::<f32>(max_lanes)?,
            markov_out_tok: dev.alloc_zeros::<i32>(cap_rows)?,
            markov_out_prev: dev.alloc_zeros::<i32>(cap_rows)?,
            markov_out_q_ids: dev.alloc_zeros::<i32>(cap_rows * 64)?,
            markov_out_q_probs: dev.alloc_zeros::<f32>(cap_rows * 64)?,
            markov_out_q_len: dev.alloc_zeros::<i32>(cap_rows)?,
            conf_probs: dev.alloc_zeros::<f32>(cap_rows)?,
        })
    }
}

/// W2b+W7c: Deterministic per-lane `BatchDSpark` block length so `n_prop * draft_len <= 16`
/// (strictly ONE `BM=16` MMA tile across TFQ5 MoE + NVFP4 `ks8` + BF12 + `BatchDSpark`,
/// empirically +20% faster than M=24 on 896-expert RTAQ-1.86!).
#[inline]
pub fn batch_dspark_draft_len(n_prop: usize, block_size: usize) -> usize {
    let target = match n_prop {
        0 | 1 => block_size,
        2 => 7, // 2 * 7 = 14 <= 16
        3 => 5, // 3 * 5 = 15 <= 16
        4 => 4, // 4 * 4 = 16 <= 16
        5 => 3, // 5 * 3 = 15 <= 16
        _ => 2, // 6..=8 * 2 = 12..=16 <= 16
    };
    target.min(block_size).max(1)
}

/// W2c: Marginal-expected-hit waterfill draft allocator keeping `c = 1..=8` strictly inside
/// `total_m_cap` (default `16`, ONE MMA tile, ~200 experts instead of ~400 at `M=32`!).
///
/// Each lane starts with its mandatory root token (`1` row). The remaining `total_m_cap - n_lanes`
/// draft slots are greedily awarded one-by-one to whichever lane has the highest next marginal
/// survival probability `S_{l,k} = prod_{j=0..=k} p_{l,j}` (respecting each lane's `max_rems[l]`
/// and `lane_probs[l].len()`). Ties break deterministically by lowest lane index.
pub fn waterfill_draft_alloc(
    total_m_cap: usize,
    lane_probs: &[&[f32]],
    max_rems: &[usize],
    min_marginal_p: f32,
) -> Vec<usize> {
    let n = lane_probs.len().min(max_rems.len());
    let mut alloc = vec![0usize; n];
    if n == 0 || total_m_cap <= n {
        return alloc;
    }
    let mut rem_budget = total_m_cap - n;
    let mut surv = vec![1.0f32; n];

    while rem_budget > 0 {
        let mut best_lane: Option<usize> = None;
        let mut best_gain = -1.0f32;
        for i in 0..n {
            let k = alloc[i];
            if k >= max_rems[i] || k >= lane_probs[i].len() {
                continue;
            }
            let p = lane_probs[i][k].clamp(0.0, 1.0);
            let gain = surv[i] * p;
            if gain >= min_marginal_p && gain > best_gain {
                best_gain = gain;
                best_lane = Some(i);
            }
        }
        let Some(li) = best_lane else {
            break;
        };
        surv[li] *= lane_probs[li][alloc[li]].clamp(0.0, 1.0);
        alloc[li] += 1;
        rem_budget -= 1;
    }
    alloc
}

/// Adaptive verify draft length from DSpark's per-slot confidence probabilities `p[0..B]`.
/// Uses cumulative survival `S_k = prod_{j <= k} p_j` against `survival_thresh`:
/// stops adding draft tokens once the expected marginal hit probability drops below threshold,
/// preventing wasted MoE expert activation on our 896-expert GB10 cluster.
pub fn choose_draft_len(probs: &[f32], max_k: usize, survival_thresh: f32) -> usize {
    if probs.is_empty() || max_k == 0 {
        return 0;
    }
    let lim = probs.len().min(max_k);
    if survival_thresh <= 0.0 {
        return lim;
    }
    let mut surv = 1.0f32;
    let mut k = 0usize;
    for &p in &probs[..lim] {
        surv *= p.clamp(0.0, 1.0);
        if surv >= survival_thresh {
            k += 1;
        } else {
            break;
        }
    }
    // Always verify at least 1 draft token if slot 0 is non-trivial (>= 0.15)
    if k == 0 && probs[0] >= 0.15 {
        k = 1;
    }
    k
}

/// Snap an adaptive draft length `k` into compact buckets `{2, 4, 7}` (clamped to `max_k`) so
/// `DecodeGraphCache` only needs 3 verify CUDA graphs (`m = 3, 5, 8`) per score bucket instead of 7!
pub fn bucket_draft_len(k: usize, max_k: usize) -> usize {
    if k == 0 || max_k == 0 {
        return 0;
    }
    let snapped = if k <= 2 {
        2
    } else if k <= 4 {
        4
    } else {
        7
    };
    snapped.min(max_k)
}

/// K8: `CurveK` (`2612.05252`) online per-depth empirical acceptance calibrator
/// + cost-aware `CopySpan` vs `DSpark` arbitrator (`2612.00644`).
///
/// Tracks per-slot empirical calibration `cal[j] ≈ obs_hit / p_inst[j]` updated strictly
/// on **observed** slots `0..=accepted.min(k - 1)` (never penalizing unobserved suffix slots!),
/// plus per-bucket verify latency `ema_verify_ms` across CUDA-graph buckets `{m<=3, m<=5, m<=8, m>8}`.
#[derive(Clone, Debug)]
pub struct CurveK {
    cal: [f64; 7],
    pub ema_dspark_draft_ms: f64,
    pub ema_verify_ms: [f64; 4],
    pub ema_dspark_yield: f64,
    pub ema_copy_rate: f64,
    last_bucket: usize,
    dspark_rounds: usize,
    copy_rounds: usize,
}

impl Default for CurveK {
    fn default() -> Self {
        Self::new()
    }
}

impl CurveK {
    const BUCKETS: [usize; 3] = [2, 4, 7];

    pub fn new() -> Self {
        Self {
            cal: [1.0; 7],
            ema_dspark_draft_ms: 10.0,
            // W1-W5 TP-sharded BM=16 single-tile priors: m=3/5/8 differ by only ~1.5-2.0 ms/bucket.
            ema_verify_ms: [112.0, 113.5, 115.5, 130.0],
            ema_dspark_yield: 4.5,
            ema_copy_rate: 0.80,
            last_bucket: 2,
            dspark_rounds: 0,
            copy_rounds: 0,
        }
    }

    #[inline]
    pub fn verify_bucket(m: usize) -> usize {
        if m <= 3 {
            0
        } else if m <= 5 {
            1
        } else if m <= 8 {
            2
        } else {
            3
        }
    }

    #[inline]
    fn est_verify_ms(&self, m: usize) -> f64 {
        self.ema_verify_ms[Self::verify_bucket(m)].max(1.0)
    }

    /// Cost-aware `CopySpan` vs `DSpark` arbitration (`2612.00644`):
    /// skips the `~11-14 ms` DSpark pass whenever CopySpan's expected throughput
    /// `E[tok_copy] / T_verify(1 + k_copy)` beats DSpark's `E[tok_dspark] / (T_draft + T_verify)`.
    pub fn prefer_copy_span(&self, prop: &crate::copy_span::Proposal) -> bool {
        let len = prop.tokens.len();
        if len >= 6 {
            return true;
        }
        if len < 3 {
            return false;
        }
        let is_cursor = matches!(prop.source, crate::copy_span::Source::Cursor);
        let p_copy = if is_cursor {
            self.ema_copy_rate.max(0.88)
        } else {
            self.ema_copy_rate.clamp(0.40, 0.90)
        };
        let mut e_copy = 1.0f64;
        let mut surv = 1.0f64;
        for _ in 0..len {
            surv *= p_copy;
            e_copy += surv;
        }
        let copy_tps = e_copy / self.est_verify_ms(1 + len);
        let dspark_k = Self::BUCKETS[self.last_bucket];
        let dspark_tps =
            self.ema_dspark_yield / (self.ema_dspark_draft_ms + self.est_verify_ms(1 + dspark_k));
        copy_tps >= dspark_tps
    }

    /// Choose the CUDA-graph bucket `k ∈ {2, 4, 7}` (clamped to `max_k`) maximizing
    /// calibrated expected throughput `(1 + sum_{j<k} S_hat_j) / (T_draft + T_verify(1 + k))`,
    /// capping upward bucket jumps to at most `+1` step per round.
    pub fn choose_dspark_k(&mut self, probs: &[f32], max_k: usize, survival_thresh: f32) -> usize {
        if probs.is_empty() || max_k == 0 {
            return 0;
        }
        let lim = probs.len().min(max_k);
        if survival_thresh <= 0.0 {
            return lim;
        }
        if (probs[0] as f64) * self.cal[0] < 0.12 && probs[0] < 0.15 {
            return 0;
        }

        let mut surv = [0.0f64; 7];
        let mut s = 1.0f64;
        let mut eff_cal = 1.25f64;
        for j in 0..lim.min(7) {
            // Read-time monotonic envelope: deeper unobserved slots cannot assume better
            // calibration than an earlier failing slot, while `self.cal[j]` itself stays untouched
            // so recovery is instant once earlier slots succeed!
            eff_cal = eff_cal.min(self.cal[j]);
            let p_hat = ((probs[j] as f64) * eff_cal).clamp(0.0, 0.995);
            s *= p_hat;
            surv[j] = s;
        }

        // Enforce gentle monotonic cost floor across verify buckets so clock jitter cannot
        // invert the verify latency curve on unmeasured buckets, while matching W1-W5 BM=16 flatness.
        let mut t_ver = [0.0f64; 3];
        t_ver[0] = self.ema_verify_ms[0].max(1.0);
        t_ver[1] = self.ema_verify_ms[1].max(t_ver[0] + 0.5);
        t_ver[2] = self.ema_verify_ms[2].max(t_ver[1] + 0.5);

        let mut best_bi = 0usize;
        let mut best_tps = -1.0f64;
        for (bi, &bk) in Self::BUCKETS.iter().enumerate() {
            let k = bk.min(lim);
            if bi > 0 && k == Self::BUCKETS[bi - 1].min(lim) {
                continue;
            }
            let e_tok: f64 = 1.0 + surv[..k].iter().sum::<f64>();
            let t_ms = self.ema_dspark_draft_ms + t_ver[bi];
            let tps = e_tok / t_ms.max(1.0);
            if tps > best_tps {
                best_tps = tps;
                best_bi = bi;
            }
        }
        // Cap upward bucket jump to +1 step per round
        let chosen_bi = best_bi.min(self.last_bucket + 1);
        self.last_bucket = chosen_bi;
        Self::BUCKETS[chosen_bi].min(lim)
    }

    /// Update empirical per-slot calibration and latency EWMAs after one DSpark verify round.
    /// Strictly updates ONLY observed slots `0..=accepted.min(k_offered - 1)`!
    pub fn observe_dspark(
        &mut self,
        offered_probs: &[f32],
        k_offered: usize,
        accepted: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        self.dspark_rounds += 1;
        let a = if self.dspark_rounds <= 2 { 0.50 } else { 0.25 };
        if draft_ms > 0.1 && draft_ms < 500.0 {
            self.ema_dspark_draft_ms = (1.0 - a) * self.ema_dspark_draft_ms + a * draft_ms;
        }
        if verify_ms > 1.0 && verify_ms < 2000.0 {
            let bi = Self::verify_bucket(1 + k_offered);
            self.ema_verify_ms[bi] = (1.0 - a) * self.ema_verify_ms[bi] + a * verify_ms;
            // Keep unmeasured higher buckets anchored near the observed lower bucket so a stale
            // high prior can never permanently starve k=4 / k=7 on TP-sharded single-tile verify.
            for hi in (bi + 1)..3 {
                let cap = self.ema_verify_ms[bi] + 3.5 * ((hi - bi) as f64);
                if self.ema_verify_ms[hi] > cap {
                    self.ema_verify_ms[hi] = cap;
                }
            }
        }
        let y = (1 + accepted) as f64;
        self.ema_dspark_yield = (1.0 - 0.20) * self.ema_dspark_yield + 0.20 * y;

        // Strictly observed slots only: 0..accepted were accepted (1.0), slot `accepted` (if < k) rejected (0.0).
        let obs_end = (accepted + 1).min(k_offered).min(offered_probs.len()).min(7);
        for j in 0..obs_end {
            let hit = if j < accepted { 1.0f64 } else { 0.0f64 };
            let p = (offered_probs[j] as f64).max(0.08);
            let ratio = (hit / p).clamp(0.0, 1.35);
            self.cal[j] = (0.75 * self.cal[j] + 0.25 * ratio).clamp(0.02, 1.25);
        }
    }

    /// Update CopySpan empirical acceptance rate and verify latency EWMA.
    pub fn observe_copy(&mut self, k_offered: usize, accepted: usize, verify_ms: f64) {
        self.copy_rounds += 1;
        let a = if self.copy_rounds <= 2 { 0.50 } else { 0.25 };
        if verify_ms > 1.0 && verify_ms < 2000.0 {
            let bi = Self::verify_bucket(1 + k_offered);
            self.ema_verify_ms[bi] = (1.0 - a) * self.ema_verify_ms[bi] + a * verify_ms;
            // Keep unmeasured higher buckets anchored near the observed lower bucket so a stale
            // high prior can never permanently starve k=4 / k=7 on TP-sharded single-tile verify.
            for hi in (bi + 1)..3 {
                let cap = self.ema_verify_ms[bi] + 3.5 * ((hi - bi) as f64);
                if self.ema_verify_ms[hi] > cap {
                    self.ema_verify_ms[hi] = cap;
                }
            }
        }
        if k_offered > 0 {
            let r = (accepted as f64 / k_offered as f64).clamp(0.0, 1.0);
            self.ema_copy_rate = (0.75 * self.ema_copy_rate + 0.25 * r).clamp(0.20, 0.98);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::ensure;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn choose_draft_len_respects_survival_threshold() {
        let p = [0.9, 0.85, 0.8, 0.7, 0.5, 0.4, 0.3];
        // surv: 0.9, 0.765, 0.612, 0.4284, 0.2142, 0.08568, 0.0257
        assert_eq!(choose_draft_len(&p, 7, 0.20), 5);
        assert_eq!(choose_draft_len(&p, 7, 0.50), 3);
        assert_eq!(choose_draft_len(&p, 7, 0.0), 7);
        assert_eq!(choose_draft_len(&[0.05, 0.05], 7, 0.20), 0);
        assert_eq!(choose_draft_len(&[0.18, 0.10], 7, 0.20), 1);
    }

    #[test]
    fn curve_k_calibrates_observed_slots_only_and_arbitrates_copyspan() {
        let mut ck = CurveK::new();
        // High-confidence stream locks onto k=7
        let hi = [0.95f32; 7];
        assert_eq!(ck.choose_dspark_k(&hi, 7, 0.20), 7);

        // Overconfident low-accept stream: reject at slot 1 repeatedly -> slots 2..7 stay untouched!
        let over = [0.90f32; 7];
        let cal2_before = ck.cal[2];
        for _ in 0..8 {
            ck.observe_dspark(&over, 7, 1, 12.0, 145.0);
        }
        assert!((ck.cal[2] - cal2_before).abs() < 1e-12, "unobserved slot 2 must not decay");
        assert!(ck.cal[1] < 0.50, "rejected slot 1 should calibrate downward");
        assert_eq!(ck.choose_dspark_k(&over, 7, 0.20), 2, "should step down to k=2 when slot 1 fails");

        // When DSpark yield is ~2.0, a 4-token CopySpan cursor beats DSpark (skips ~12 ms draft)
        let prop4 = crate::copy_span::Proposal {
            tokens: vec![1, 2, 3, 4],
            src: 0,
            source: crate::copy_span::Source::Cursor,
            max_w: 4,
            ctx_len: 100,
            ramp: usize::MAX,
            ext: false,
        };
        assert!(ck.prefer_copy_span(&prop4));
        // When DSpark yield is very high (~6.5), a 3-token non-cursor search yields to DSpark
        ck.ema_dspark_yield = 6.5;
        let prop3 = crate::copy_span::Proposal {
            tokens: vec![1, 2, 3],
            src: 0,
            source: crate::copy_span::Source::Search { match_len: 3 },
            max_w: 3,
            ctx_len: 100,
            ramp: usize::MAX,
            ext: false,
        };
        assert!(!ck.prefer_copy_span(&prop3));
    }

    #[test]
    fn dspark_gpu_kernels_match_cpu_fp32_reference() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;

        // 1. Test k31_dspark_qknorm_rope_bf16 + k31_dspark_swa_attn_bf16 (causal + sliding window)
        let ctx_len = 5usize;
        let block_len = 3usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let hd = 64usize;
        let window = 4usize; // Forces sliding-window truncation for ctx_len=5!
        let theta = 10000.0f32;
        let eps = 1e-5f32;

        let make_vec = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| (((i as f32 * 0.37 + seed).sin()) * 0.5)).collect()
        };
        let q_raw = make_vec(block_len * q_heads * hd, 1.0);
        let k_ctx_raw = make_vec(ctx_len * kv_heads * hd, 2.0);
        let v_ctx_raw = make_vec(ctx_len * kv_heads * hd, 3.0);
        let k_blk_raw = make_vec(block_len * kv_heads * hd, 4.0);
        let v_blk_raw = make_vec(block_len * kv_heads * hd, 5.0);
        let qn_w: Vec<f32> = (0..hd).map(|i| 0.8 + 0.01 * i as f32).collect();
        let kn_w: Vec<f32> = (0..hd).map(|i| 1.1 + 0.005 * i as f32).collect();

        // Quantize inputs to BF16 so CPU & GPU start from exact same BF16 inputs
        let to_bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f32_to_bf16(x)).collect() };
        let q_in_bf = to_bf16(&q_raw);
        let kc_in_bf = to_bf16(&k_ctx_raw);
        let vc_in_bf = to_bf16(&v_ctx_raw);
        let kb_in_bf = to_bf16(&k_blk_raw);
        let vb_in_bf = to_bf16(&v_blk_raw);
        let qnw_bf = to_bf16(&qn_w);
        let knw_bf = to_bf16(&kn_w);

        let d_q = dev.htod_sync_copy(&q_in_bf)?;
        let d_kc_src = dev.htod_sync_copy(&kc_in_bf)?;
        let d_vc_src = dev.htod_sync_copy(&vc_in_bf)?;
        let d_kb = dev.htod_sync_copy(&kb_in_bf)?;
        let d_vb = dev.htod_sync_copy(&vb_in_bf)?;
        let d_qnw = dev.htod_sync_copy(&qnw_bf)?;
        let d_knw = dev.htod_sync_copy(&knw_bf)?;
        let d_k_ring = dev.alloc_zeros::<u16>(window * kv_heads * hd)?;
        let d_v_ring = dev.alloc_zeros::<u16>(window * kv_heads * hd)?;
        let d_out = dev.alloc_zeros::<u16>(block_len * q_heads * hd)?;

        // Store context KV into ring in 2 sequential chunks (0..4 then 4..5) to exercise ring wrap-around cleanly
        for (c0, cnt) in [(0usize, window), (window, ctx_len - window)] {
            let elem_off = (c0 * kv_heads * hd * 2) as u64;
            k.launch(
                "k31_dspark_qknorm_rope_bf16",
                ((cnt * kv_heads) as u32, 1, 1),
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kc_src) + elem_off).v(dp(&d_knw)).v(dp(&d_k_ring))
                    .v(cnt as i32).v(kv_heads as i32).v(hd as i32)
                    .v(c0 as i32).v(window as i32).v(theta).v(eps),
            )?;
            let v_tot = cnt * kv_heads * hd;
            k.launch(
                "k31_dspark_ring_store_v_bf16",
                (((v_tot + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_vc_src) + elem_off).v(dp(&d_v_ring))
                    .v(cnt as i32).v(kv_heads as i32).v(hd as i32)
                    .v(c0 as i32).v(window as i32),
            )?;
        }
        // Block Q, K norm + rope in-place at pos_start = ctx_len
        k.launch(
            "k31_dspark_qknorm_rope_bf16",
            ((block_len * q_heads) as u32, 1, 1),
            (64, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_qnw)).v(dp(&d_q))
                .v(block_len as i32).v(q_heads as i32).v(hd as i32)
                .v(ctx_len as i32).v(0i32).v(theta).v(eps),
        )?;
        k.launch(
            "k31_dspark_qknorm_rope_bf16",
            ((block_len * kv_heads) as u32, 1, 1),
            (64, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_kb)).v(dp(&d_knw)).v(dp(&d_kb))
                .v(block_len as i32).v(kv_heads as i32).v(hd as i32)
                .v(ctx_len as i32).v(0i32).v(theta).v(eps),
        )?;
        k.launch(
            "k31_dspark_swa_attn_bf16",
            ((block_len * q_heads) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_k_ring)).v(dp(&d_v_ring))
                .v(dp(&d_kb)).v(dp(&d_vb)).v(dp(&d_out))
                .v(block_len as i32).v(q_heads as i32).v(kv_heads as i32).v(hd as i32)
                .v(ctx_len as i32).v(window as i32).v(window as i32).v(1i32),
        )?;
        k.sync()?;
        let gpu_out: Vec<f32> = dev.dtoh_sync_copy(&d_out)?.into_iter().map(bf16_to_f32).collect();

        // Exact CPU FP32 reference
        let norm_rope = |inp: &[u16], nw: &[u16], rows: usize, heads: usize, pos0: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * heads * hd];
            for r in 0..rows {
                let pos = (pos0 + r) as f32;
                for h in 0..heads {
                    let base = (r * heads + h) * hd;
                    let mut sq = 0.0f32;
                    for d in 0..hd {
                        let v = bf16_to_f32(inp[base + d]);
                        sq += v * v;
                    }
                    let inv = 1.0f32 / (sq / hd as f32 + eps).sqrt();
                    let mut tmp = vec![0.0f32; hd];
                    for d in 0..hd {
                        tmp[d] = bf16_to_f32(inp[base + d]) * inv * bf16_to_f32(nw[d]);
                    }
                    let half = hd / 2;
                    for j in 0..half {
                        let inv_f = theta.powf(-2.0 * j as f32 / hd as f32);
                        let (s, c) = (pos * inv_f).sin_cos();
                        out[base + j] = tmp[j] * c - tmp[j + half] * s;
                        out[base + j + half] = tmp[j + half] * c + tmp[j] * s;
                    }
                }
            }
            out
        };
        let q_ref = norm_rope(&q_in_bf, &qnw_bf, block_len, q_heads, ctx_len);
        let kc_ref = norm_rope(&kc_in_bf, &knw_bf, ctx_len, kv_heads, 0);
        let kb_ref = norm_rope(&kb_in_bf, &knw_bf, block_len, kv_heads, ctx_len);

        let mut max_err = 0.0f32;
        for b in 0..block_len {
            let q_pos = ctx_len + b;
            let c_start = (q_pos + 1).saturating_sub(window);
            for qh in 0..q_heads {
                let kvh = qh / (q_heads / kv_heads);
                let qb = (b * q_heads + qh) * hd;
                let mut scores = Vec::new();
                let mut v_ptrs: Vec<Vec<f32>> = Vec::new();
                for c in c_start..ctx_len {
                    let kb_idx = (c * kv_heads + kvh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += q_ref[qb + d] * kc_ref[kb_idx + d]; }
                    scores.push(dot / (hd as f32).sqrt());
                    v_ptrs.push((0..hd).map(|d| bf16_to_f32(vc_in_bf[kb_idx + d])).collect());
                }
                for j in 0..=b {
                    let kb_idx = (j * kv_heads + kvh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += q_ref[qb + d] * kb_ref[kb_idx + d]; }
                    scores.push(dot / (hd as f32).sqrt());
                    v_ptrs.push((0..hd).map(|d| bf16_to_f32(vb_in_bf[kb_idx + d])).collect());
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (t, &e) in exps.iter().enumerate() { acc += (e / sum) * v_ptrs[t][d]; }
                    let err = (acc - gpu_out[qb + d]).abs();
                    if err > max_err { max_err = err; }
                }
            }
        }
        ensure!(max_err < 1e-2, "dspark SWA attention max_err={max_err} too high");

        // 2. Test k31_dspark_add_argmax_bf16 + k31_dspark_confidence_bf16
        let v_local = 512usize;
        let mut base = vec![f32_to_bf16(0.0); v_local];
        let mut bias = vec![f32_to_bf16(0.0); v_local];
        base[77] = f32_to_bf16(2.5);
        bias[77] = f32_to_bf16(1.25);
        base[200] = f32_to_bf16(3.5);
        bias[200] = f32_to_bf16(-0.5);
        let d_base = dev.htod_sync_copy(&base)?;
        let d_bias = dev.htod_sync_copy(&bias)?;
        let d_av = dev.alloc_zeros::<f32>(1)?;
        let d_ai = dev.alloc_zeros::<i32>(1)?;
        k.launch(
            "k31_dspark_add_argmax_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_base)).v(dp(&d_bias))
                .v(dp(&d_av)).v(dp(&d_ai))
                .v(v_local as i32).v(1000i32),
        )?;
        k.sync()?;
        assert_eq!(dev.dtoh_sync_copy(&d_ai)?[0], 1077);
        assert!((dev.dtoh_sync_copy(&d_av)?[0] - 3.75).abs() < 1e-3);

        // Confidence head test
        let h_dim = 16usize;
        let r_dim = 8usize;
        let h_fin = vec![f32_to_bf16(0.5); h_dim];
        let w1_tbl = vec![f32_to_bf16(0.25); 4 * r_dim];
        let conf_w = vec![f32_to_bf16(0.1); h_dim + r_dim];
        let d_hf = dev.htod_sync_copy(&h_fin)?;
        let d_w1 = dev.htod_sync_copy(&w1_tbl)?;
        let d_pid = dev.htod_sync_copy(&[2i32])?;
        let d_cw = dev.htod_sync_copy(&conf_w)?;
        let d_cp = dev.alloc_zeros::<f32>(1)?;
        k.launch(
            "k31_dspark_confidence_bf16",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_hf)).v(dp(&d_w1)).v(dp(&d_pid))
                .v(dp(&d_cw)).v(0.2f32).v(dp(&d_cp))
                .v(1i32).v(h_dim as i32).v(r_dim as i32).v(1i32),
        )?;
        k.sync()?;
        let got_p = dev.dtoh_sync_copy(&d_cp)?[0];
        let expected_logit = (h_dim as f32) * 0.5 * 0.1 + (r_dim as f32) * 0.25 * 0.1 + 0.2;
        let expected_p = 1.0f32 / (1.0f32 + (-expected_logit).exp());
        ensure!((got_p - expected_p).abs() < 1e-2, "conf prob mismatch: got={got_p} expected={expected_p}");

        Ok(())
    }

    #[test]
    fn w2_cpu_waterfill_and_batch_dspark_draft_len() {
        // Every n_prop in 1..=8 stays strictly inside ONE M <= 16 MMA tile!
        for n in 1..=8 {
            let dl = batch_dspark_draft_len(n, 7);
            assert!(dl >= 1 && dl <= 7);
            assert!(n * dl <= 16, "n={n} dl={dl} exceeds M=16 tile");
        }
        assert_eq!(batch_dspark_draft_len(2, 7), 7);
        assert_eq!(batch_dspark_draft_len(4, 7), 4);
        assert_eq!(batch_dspark_draft_len(5, 7), 3);
        assert_eq!(batch_dspark_draft_len(8, 7), 2);

        // c=8 waterfill at cap=16: 8 roots + 8 drafts = 16 total, favoring high-confidence lanes!
        let p_hi = [0.95f32, 0.90, 0.85, 0.80];
        let p_lo = [0.25f32, 0.20, 0.15, 0.10];
        let slices: Vec<&[f32]> = vec![&p_hi, &p_hi, &p_lo, &p_lo, &p_hi, &p_lo, &p_hi, &p_lo];
        let max_rems = [2usize; 8];
        let alloc = waterfill_draft_alloc(16, &slices, &max_rems, 0.10);
        assert_eq!(alloc.len(), 8);
        assert_eq!(alloc.iter().sum::<usize>() + 8, 16);
        assert_eq!(alloc, vec![2, 2, 0, 0, 2, 0, 2, 0]);

        // c=4 waterfill at cap=16: respects per-lane max_rems & min_marginal_p
        let p4a = [0.9f32, 0.9, 0.9, 0.9];
        let p4b = [0.05f32, 0.05, 0.05, 0.05];
        let alloc4 = waterfill_draft_alloc(16, &[&p4a, &p4b, &p4a, &p4a], &[4, 4, 4, 4], 0.10);
        assert_eq!(alloc4, vec![4, 0, 4, 4]);
        assert_eq!(alloc4.iter().sum::<usize>() + 4, 16);
    }
}
