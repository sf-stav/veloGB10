//! `ergo::model::forward` — Complete GPU forward engine for `Amazon-FMR/Ergo`:
//!   - CUDA-graphed decode & verify (`M <= 32`) via bounded LRU `ErgoGraphCache` (`GRAPH_CAP=64`)
//!   - 8:1 Flash-GQA Tensor Core decode/verify (direct BF16 on all 48 L2-pinned SWA-512 layers)
//!     + FlashAttention-2 Tensor Core wide prefill (`BF12`/`BF16`/`FP8` KV)
//!   - Native Blackwell OCP MXFP4 MoE in BOTH `InnerTp` (default, 0 straggler skew) and `Ep`
//!     (fused `[routed; shared]` 1-shot AllReduce, hoisted L2-resident `ErgoMxPlan`, 2-stage prefetch)
//!   - Fused `post_norm + ErgoResidual + pre_norm + tap + act_quant` & fused `ReLU²` dense epilogues
//!   - Lever 1 exact lossless `temperature > 0` GPU prefix-delta penalties + `VP-TopS` 1-RTT AllGather
//!     (eliminating `9.44 MiB` `GatherLogitsBatch` & 9 sequential RDMA syncs!)

use super::kv::{ErgoKvPool, LayerKvPtrs};
use crate::ergo::config::{ErgoMoeLayout, ErgoOptions, ErgoTfq5Prefill};
use crate::ergo::gpu::graph::{ErgoGraphCache, ErgoGraphKey, GRAPH_CAP};
use crate::ergo::gpu::mem::pin_hot_l2;
use crate::ergo::gpu::weights::{
    ErgoDenseDev, ErgoFfnDev, ErgoLayerDev, ErgoModelDev, ErgoMoeWeightsDev,
};
use crate::ergo::gpu::{
    dp, ErgoKernels, ErgoMxDownArgs, ErgoMxPlanWArgs, ErgoMxUpArgs, ErgoMxWideArgs,
    ErgoTfq5DownArgs, ErgoTfq5PrepUpXArgs, ErgoTfq5UpArgs, ErgoTfq5WideArgs, KArgs,
};
use crate::ergo::tp::xport::ErgoXport;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

pub const MAX_DECODE_ROWS: usize = 32;
pub const MAX_PREFILL_CHUNK: usize = 512;
pub const MAX_ATTN_SPLITS: usize = 16;
/// Max output tiles (`16` rows/tile) and splits for cross-CTA Split-K dense GEMMs (`1.0 MiB` scratch).
pub const DENSE_SK_MAX_NTILES: usize = 256;
pub const DENSE_SK_MAX_SPLITS: usize = 4;
pub const DENSE_SK_PARTIAL_FLOATS: usize = DENSE_SK_MAX_NTILES * DENSE_SK_MAX_SPLITS * 256;
/// Includes `+ DENSE_SK_MAX_NTILES` zero-initialized `u32` atomic completion counters at the tail
/// so `ergo_bf12_dec_sk` / `ergo_nvfp4_b32_dec_sk` reduce deterministically in the last finishing CTA!
pub const DENSE_SK_SCRATCH_FLOATS: usize = DENSE_SK_PARTIAL_FLOATS + DENSE_SK_MAX_NTILES;
/// Local candidate capacity per rank per row in `ergo_vp_top_s_extract_batch` (`63` -> `504` @ TP=8;
/// `stride = 6 + 2*63 = 132` floats = `528` bytes -> strictly 16-byte aligned for every `rows >= 1`!).
pub const VP_TOP_K_LOC: usize = 63;
/// Floats per row per rank packed by `ergo_vp_top_s_extract_batch`: 6 header floats + `2 * VP_TOP_K_LOC`.
pub const VP_TOP_STRIDE: usize = 6 + 2 * VP_TOP_K_LOC;

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ErgoDecodePenalties {
    pub rep: f32,
    pub freq: f32,
    pub pres: f32,
}

impl ErgoDecodePenalties {
    pub const NEUTRAL: Self = Self { rep: 1.0, freq: 0.0, pres: 0.0 };
    #[inline]
    pub fn is_active(&self) -> bool {
        self.rep != 1.0 || self.freq != 0.0 || self.pres != 0.0
    }
}

/// Provably exact per-row global candidate summary merged across all TP ranks from ONE 1-RTT AllGather.
/// Every token in the entire 262,144 vocab with `logit > cut_logit` is guaranteed present in `cands`,
/// and `sum_exp` is exact FP64 `sum_{v=0..V-1} exp((logit[v] - max_l) * inv_temp)`.
#[derive(Clone, Debug)]
pub struct ErgoVpTopRow {
    pub max_l: f32,
    pub best_id: u32,
    pub sum_exp: f64,
    pub cut_logit: f32,
    pub cands: Vec<(u32, f32)>,
}

/// Persistent zero-allocation scratch arena (fixed GPU addresses -> 100% CUDA-Graph safe!).
pub struct ErgoScratch {
    pub max_rows: usize,
    pub tok_ids: CudaSlice<i32>,          // [max_rows]
    pub row_pos: CudaSlice<i32>,          // [max_rows] logical RoPE / causal position
    pub row_kv_pos: CudaSlice<i32>,       // [MAX_DECODE_ROWS] physical KV write pos for SpecTr tree verify
    pub tree_mask: CudaSlice<u16>,        // [MAX_DECODE_ROWS] 16-bit ancestor bitmask for SpecTr tree verify
    pub row_lane: CudaSlice<i32>,         // [max_rows]
    pub residual: CudaSlice<f32>,         // [max_rows * H] F32
    pub x_norm_bf16: CudaSlice<u16>,      // [max_rows * H] BF16
    pub x_mx_q: CudaSlice<u8>,            // [max_rows * max_k] E4M3
    pub x_mx_s: CudaSlice<u8>,            // [max_rows * lds_k] UE8M0
    pub qkv_f32: CudaSlice<f32>,          // [max_rows * qkv_dim]
    pub q_f32: CudaSlice<f32>,            // [max_rows * q_dim]
    pub attn_part_o: CudaSlice<f32>,      // [MAX_ATTN_SPLITS * MAX_DECODE_ROWS * q_dim]
    pub attn_part_lse: CudaSlice<f32>,    // [MAX_ATTN_SPLITS * MAX_DECODE_ROWS * q_nh * 2]
    pub attn_out_bf16: CudaSlice<u16>,    // [max_rows * q_dim]
    /// Contiguous `[2 * max_rows * H]` F32: `[0..rows*H)` is routed/attn `branch_f32`,
    /// `[rows*H..2*rows*H)` is `shared_f32` -> enables ONE 1-RTT AllReduce in `Ep` mode!
    pub branch_f32: CudaSlice<f32>,
    pub ffn_mid_f32: CudaSlice<f32>,      // [max_rows * max(dense_cn, shared_cn)]
    pub ffn_mid_bf16: CudaSlice<u16>,     // [max_rows * max(dense_cn, shared_cn)]
    pub router_logits: CudaSlice<f32>,    // [max_rows * E]
    pub route_ids: CudaSlice<i32>,        // [max_rows * top_k]
    pub route_local_slot: CudaSlice<i32>, // [max_rows * top_k] Buddy-Mirrored EP resolved local slot or -1
    pub route_w: CudaSlice<f32>,          // [max_rows * top_k]
    pub mx_plan_g: CudaSlice<u8>,         // [4096] L2-resident hoisted ErgoMxPlan (0 CTA rebuilds!)
    pub moe_hq: CudaSlice<u8>,            // [max_rows * top_k * moe_ns * 2] (E4M3 for MXFP4/FP8 or FP16 for TFQ5)
    pub moe_hs: CudaSlice<u8>,            // [max_rows * top_k * max(lds_m, (moe_ns/128)*4)] (UE8M0 or F32 act_scale)
    pub route_out_f32: CudaSlice<f32>,    // [MAX_DECODE_ROWS * top_k * H] (or chunked wide)
    pub route_norm_bf16: CudaSlice<u16>,  // [MAX_DECODE_ROWS * top_k * H]
    pub route_sq_f32: CudaSlice<f32>,     // [max_rows * top_k]
    // Wide MXFP4 plan scratch
    pub plan_cnt: CudaSlice<i32>,
    pub plan_off: CudaSlice<i32>,
    pub plan_list: CudaSlice<i32>,
    pub plan_tile_e: CudaSlice<i32>,
    pub plan_tile_s: CudaSlice<i32>,
    pub plan_n_tiles: CudaSlice<i32>,
    // DSpark taps ([max_rows * 5 * H] BF16)
    pub dspark_taps: CudaSlice<u16>,
    // Vocab-parallel logits ([MAX_DECODE_ROWS * vn] F32) + per-row argmax/LSE ([MAX_DECODE_ROWS * 4])
    pub logits_vp: CudaSlice<f32>,
    pub vp_out4: CudaSlice<f32>,
    // Multi-rank AllGather buffer for VP argmax/LSE ([world * MAX_DECODE_ROWS * 4] F32)
    pub vp_all: CudaSlice<f32>,
    // Lever 1: Persistent per-lane local-shard history counts (`[max_lanes * vn] i32`, 128 KiB/lane @ TP=8)
    pub lane_hist: CudaSlice<i32>,
    // Lever 1+2: Persistent full-vocab history counts on Rank 0 (`[max_lanes * V] i32`, 1 MiB/lane) for penalty-aligned DSpark
    pub full_hist: Option<CudaSlice<i32>>,
    pub hist_tmp: CudaSlice<i32>, // [MAX_PREFILL_CHUNK] staging buffer for hist_bump
    // Lever 1: VP-TopS compact candidate buffers (`[MAX_DECODE_ROWS * VP_TOP_STRIDE]` local, `[world * ...]` AllGather)
    pub vp_top_local: CudaSlice<f32>,
    pub vp_top_all: CudaSlice<f32>,
    // Multi-rank AllGather buffer for rare lossless full-vocab fallback ([vocab_size] F32 when world > 1, else 1)
    pub logits_gather: CudaSlice<f32>,
    // Cross-CTA Split-K dense partial buffer (`1.0 MiB` fixed address -> 100% CUDA-Graph safe!)
    pub dense_sk_f32: CudaSlice<f32>,
    // Dedicated decode side-stream scratch for concurrent `shared` expert overlap (`1.33 MiB` total):
    pub shared_mid_bf16: CudaSlice<u16>,
    pub shared_mx_q: CudaSlice<u8>,
    pub shared_mx_s: CudaSlice<u8>,
    pub shared_sk_f32: CudaSlice<f32>,
}

/// Deterministic cross-rank merge of vocab-parallel `[max_v, bitcast(best_gid), lse, 0]` records.
pub fn merge_vp_records(parts: &[[f32; 4]]) -> [f32; 4] {
    if parts.is_empty() {
        return [f32::NEG_INFINITY, f32::from_bits(0), 0.0, 0.0];
    }
    let mut best_v = parts[0][0];
    let mut best_id = parts[0][1].to_bits();
    let mut any_lse = parts[0][2] != 0.0;
    let mut max_lse = parts[0][2];
    for p in &parts[1..] {
        let v = p[0];
        let id = p[1].to_bits();
        if v > best_v || (v == best_v && id < best_id) {
            best_v = v;
            best_id = id;
        }
        if p[2] != 0.0 {
            any_lse = true;
        }
        if p[2] > max_lse {
            max_lse = p[2];
        }
    }
    let merged_lse = if any_lse && max_lse.is_finite() {
        let mut s = 0.0f64;
        for p in parts {
            if p[2].is_finite() {
                s += ((p[2] - max_lse) as f64).exp();
            }
        }
        if s > 0.0 {
            max_lse + (s.ln() as f32)
        } else {
            max_lse
        }
    } else {
        0.0
    };
    [best_v, f32::from_bits(best_id), merged_lse, 0.0]
}

/// Merge per-rank `ergo_vp_top_s_extract_batch` payloads into exact global `ErgoVpTopRow` summaries.
pub fn merge_vp_top_rows(flat: &[f32], world: usize, rows: usize, inv_temp: f32) -> Vec<ErgoVpTopRow> {
    let it = if inv_temp > 0.0 { inv_temp as f64 } else { 1.0 };
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut max_g = f32::NEG_INFINITY;
        let mut best_id = u32::MAX;
        let mut cut_g = f32::NEG_INFINITY;
        for r in 0..world {
            let base = (r * rows + row) * VP_TOP_STRIDE;
            let mv = flat[base];
            let mid = flat[base + 1].to_bits();
            let cut = flat[base + 4];
            if mv > max_g || (mv == max_g && mid < best_id) {
                max_g = mv;
                best_id = mid;
            }
            if cut > cut_g {
                cut_g = cut;
            }
        }
        let mut sum_exp = 0.0f64;
        let mut cands = Vec::with_capacity(world * 32);
        for r in 0..world {
            let base = (r * rows + row) * VP_TOP_STRIDE;
            let mv = flat[base];
            let lo = flat[base + 2].to_bits() as u64;
            let hi = flat[base + 3].to_bits() as u64;
            let se_r = f64::from_bits((hi << 32) | lo);
            if mv.is_finite() && max_g.is_finite() {
                sum_exp += se_r * (((mv - max_g) as f64) * it).exp();
            }
            let cnt = (flat[base + 5].to_bits() as usize).min(VP_TOP_K_LOC);
            for i in 0..cnt {
                let gid = flat[base + 6 + 2 * i].to_bits();
                let val = flat[base + 6 + 2 * i + 1];
                cands.push((gid, val));
            }
        }
        out.push(ErgoVpTopRow {
            max_l: max_g,
            best_id,
            sum_exp,
            cut_logit: cut_g,
            cands,
        });
    }
    out
}

impl ErgoScratch {
    pub fn alloc(dev: &Arc<CudaDevice>, model: &ErgoModelDev, max_rows: usize, max_lanes: usize) -> Result<Self> {
        let cfg = &model.cfg;
        let rk = &model.rank;
        let h = cfg.hidden_size;
        let e = cfg.num_experts.max(1);
        let top_k = cfg.num_experts_per_tok.max(1);
        let max_k = h.max(rk.dense_cn).max(rk.shared_cn).max(rk.q_dim());
        let lds_k = (max_k / 32).next_multiple_of(4);
        let lds_m = (rk.moe_ns / 32).next_multiple_of(4);
        let hs_stride = lds_m.max((rk.moe_ns / 128).max(1) * 4);
        let mid_max = rk.dense_cn.max(rk.shared_cn).max(32);
        let route_cap = max_rows * top_k;
        let n_tot_exp = model.moe_n_total_local().max(1);
        let max_tiles = (max_rows * top_k / 64) + n_tot_exp + 16;
        let lanes = max_lanes.max(1);

        Ok(Self {
            max_rows,
            tok_ids: dev.alloc_zeros::<i32>(max_rows)?,
            row_pos: dev.alloc_zeros::<i32>(max_rows)?,
            row_kv_pos: dev.alloc_zeros::<i32>(MAX_DECODE_ROWS)?,
            tree_mask: dev.alloc_zeros::<u16>(MAX_DECODE_ROWS)?,
            row_lane: dev.alloc_zeros::<i32>(max_rows)?,
            residual: dev.alloc_zeros::<f32>(max_rows * h)?,
            x_norm_bf16: dev.alloc_zeros::<u16>(max_rows * h)?,
            x_mx_q: dev.alloc_zeros::<u8>(max_rows * max_k)?,
            x_mx_s: dev.alloc_zeros::<u8>(max_rows * lds_k)?,
            qkv_f32: dev.alloc_zeros::<f32>(max_rows * rk.qkv_dim())?,
            q_f32: dev.alloc_zeros::<f32>(max_rows * rk.q_dim())?,
            attn_part_o: dev.alloc_zeros::<f32>(MAX_ATTN_SPLITS * MAX_DECODE_ROWS * rk.q_dim())?,
            attn_part_lse: dev.alloc_zeros::<f32>(MAX_ATTN_SPLITS * MAX_DECODE_ROWS * rk.q_nh * 2)?,
            attn_out_bf16: dev.alloc_zeros::<u16>(max_rows * rk.q_dim())?,
            branch_f32: dev.alloc_zeros::<f32>(2 * max_rows * h)?,
            ffn_mid_f32: dev.alloc_zeros::<f32>(max_rows * mid_max)?,
            ffn_mid_bf16: dev.alloc_zeros::<u16>(max_rows * mid_max)?,
            router_logits: dev.alloc_zeros::<f32>(max_rows * e)?,
            route_ids: dev.alloc_zeros::<i32>(max_rows * top_k)?,
            route_local_slot: dev.alloc_zeros::<i32>(max_rows * top_k)?,
            route_w: dev.alloc_zeros::<f32>(max_rows * top_k)?,
            mx_plan_g: dev.alloc_zeros::<u8>(4096)?,
            moe_hq: dev.alloc_zeros::<u8>((max_rows * top_k * rk.moe_ns * 2).max(1))?,
            moe_hs: dev.alloc_zeros::<u8>((max_rows * top_k * hs_stride).max(1))?,
            route_out_f32: dev.alloc_zeros::<f32>(route_cap * h)?,
            route_norm_bf16: dev.alloc_zeros::<u16>(MAX_DECODE_ROWS * top_k * h)?,
            route_sq_f32: dev.alloc_zeros::<f32>(max_rows * top_k)?,
            plan_cnt: dev.alloc_zeros::<i32>(n_tot_exp)?,
            plan_off: dev.alloc_zeros::<i32>(n_tot_exp + 1)?,
            plan_list: dev.alloc_zeros::<i32>(max_rows * top_k)?,
            plan_tile_e: dev.alloc_zeros::<i32>(max_tiles)?,
            plan_tile_s: dev.alloc_zeros::<i32>(max_tiles)?,
            plan_n_tiles: dev.alloc_zeros::<i32>(1)?,
            dspark_taps: dev.alloc_zeros::<u16>(max_rows * 5 * h)?,
            logits_vp: dev.alloc_zeros::<f32>(MAX_DECODE_ROWS * rk.vn)?,
            vp_out4: dev.alloc_zeros::<f32>(MAX_DECODE_ROWS * 4)?,
            vp_all: dev.alloc_zeros::<f32>(rk.world.max(1) * MAX_DECODE_ROWS * 4)?,
            lane_hist: dev.alloc_zeros::<i32>(lanes * rk.vn)?,
            full_hist: if rk.rank == 0 {
                Some(dev.alloc_zeros::<i32>(lanes * cfg.vocab_size)?)
            } else {
                None
            },
            hist_tmp: dev.alloc_zeros::<i32>(max_rows)?,
            vp_top_local: dev.alloc_zeros::<f32>(MAX_DECODE_ROWS * VP_TOP_STRIDE)?,
            vp_top_all: dev.alloc_zeros::<f32>(rk.world.max(1) * MAX_DECODE_ROWS * VP_TOP_STRIDE)?,
            logits_gather: dev.alloc_zeros::<f32>(if rk.world > 1 { cfg.vocab_size } else { 1 })?,
            dense_sk_f32: dev.alloc_zeros::<f32>(DENSE_SK_SCRATCH_FLOATS)?,
            shared_mid_bf16: dev.alloc_zeros::<u16>(MAX_DECODE_ROWS * rk.shared_cn.max(32))?,
            shared_mx_q: dev.alloc_zeros::<u8>(MAX_DECODE_ROWS * max_k)?,
            shared_mx_s: dev.alloc_zeros::<u8>(MAX_DECODE_ROWS * lds_k)?,
            shared_sk_f32: dev.alloc_zeros::<f32>(DENSE_SK_SCRATCH_FLOATS)?,
        })
    }

    #[inline]
    pub fn full_hist_lane_ptr(&self, lane_id: usize, vocab_size: usize) -> u64 {
        match &self.full_hist {
            Some(buf) => dp(buf) + ((lane_id * vocab_size) * 4) as u64,
            None => 0u64,
        }
    }
}

/// Complete GPU runtime engine for `Amazon-FMR/Ergo`.
pub struct ErgoGpuEngine {
    pub k: &'static ErgoKernels,
    pub model: ErgoModelDev,
    pub kv: ErgoKvPool,
    pub scratch: ErgoScratch,
    pub xport: ErgoXport,
    pub opts: ErgoOptions,
    pub graphs: ErgoGraphCache,
    pub tap_layers: Vec<usize>,
}

impl ErgoGpuEngine {
    pub fn new(
        dev: &Arc<CudaDevice>,
        model: ErgoModelDev,
        xport: ErgoXport,
        opts: ErgoOptions,
        tap_layers: Vec<usize>,
    ) -> Result<Self> {
        ensure!(
            model.cfg.head_dim == 128,
            "ErgoGpuEngine Blackwell attention kernels require head_dim == 128 (got {})",
            model.cfg.head_dim
        );
        let k = ErgoKernels::global(dev)?;
        let kv = ErgoKvPool::alloc(
            dev,
            &model.cfg,
            &model.rank,
            opts.kv_dtype,
            opts.max_lanes,
            opts.max_seq_len,
        )?;
        let max_prefill_rows = if model.cfg.hidden_size <= 1024 {
            MAX_PREFILL_CHUNK
        } else if model.rank.world >= 6 || model.rank.world <= 3 {
            2048
        } else if model.rank.layout == ErgoMoeLayout::Ep {
            1024
        } else {
            2048
        };
        let scratch = ErgoScratch::alloc(dev, &model, max_prefill_rows, opts.max_lanes)?;
        // Pin ALL 48 SWA-512 layers' lane-0 KV slab (~9.8 MB in BF12 / ~6.5 MB in FP8) inside GB10's 24 MB L2!
        if let Some((ptr, bytes)) = kv.swa_pin_ptr_bytes() {
            pin_hot_l2(k.stream.get(), ptr, bytes);
        } else if let Some((ptr, bytes)) = model.hot_router_ptr_bytes() {
            pin_hot_l2(k.stream.get(), ptr, bytes);
        }
        Ok(Self {
            k,
            model,
            kv,
            scratch,
            xport,
            opts,
            graphs: ErgoGraphCache::new(GRAPH_CAP),
            tap_layers,
        })
    }

    /// Clear GPU token-history counts for `lane_id` (both local shard & Rank-0 full table).
    pub fn hist_reset_lane(&self, lane_id: usize) -> Result<()> {
        let vn = self.model.rank.vn;
        let ptr = dp(&self.scratch.lane_hist) + ((lane_id * vn) * 4) as u64;
        self.k.launch(
            "ergo_hist_clear",
            (vn.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(ptr).v(vn as i32),
        )?;
        if let Some(ref fh) = self.scratch.full_hist {
            let v_full = self.model.cfg.vocab_size;
            let fptr = dp(fh) + ((lane_id * v_full) * 4) as u64;
            self.k.launch(
                "ergo_hist_clear",
                (v_full.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(fptr).v(v_full as i32),
            )?;
        }
        Ok(())
    }

    /// Increment GPU token-history counts for `lane_id` with `tokens` (zero host table transfer on decode!).
    pub fn hist_bump_lane(&self, lane_id: usize, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let rk = &self.model.rank;
        let ptr = dp(&self.scratch.lane_hist) + ((lane_id * rk.vn) * 4) as u64;
        let fptr = self.scratch.full_hist_lane_ptr(lane_id, self.model.cfg.vocab_size);
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.scratch.max_rows);
            let sub: Vec<i32> = tokens[off..off + chunk].iter().map(|&t| t as i32).collect();
            self.k.htod_async(&sub, dp(&self.scratch.hist_tmp))?;
            self.k.launch(
                "ergo_hist_bump",
                (chunk.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(ptr)
                    .v(dp(&self.scratch.hist_tmp))
                    .v(chunk as i32)
                    .v(rk.v0 as i32)
                    .v(rk.vn as i32),
            )?;
            if fptr != 0 {
                self.k.launch(
                    "ergo_hist_bump",
                    (chunk.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(fptr)
                        .v(dp(&self.scratch.hist_tmp))
                        .v(chunk as i32)
                        .v(0i32)
                        .v(self.model.cfg.vocab_size as i32),
                )?;
            }
            off += chunk;
        }
        Ok(())
    }

    /// Launch dense projection `Y[m, ldy] = X[m, K] @ W^T` in any of the 4 supported dtypes.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dense(
        &self,
        w: &ErgoDenseDev,
        x_bf16: u64,
        y_f32: u64,
        ldy: usize,
        m: usize,
        wide: bool,
    ) -> Result<()> {
        let st = self.k.stream.get();
        launch_dense_on(
            self.k, st, w, x_bf16, y_f32, ldy, m, wide,
            dp(&self.scratch.x_mx_q), dp(&self.scratch.x_mx_s), dp(&self.scratch.dense_sk_f32),
        )
    }

    /// Core CUDA-graphed decode/verify body up through `lm_head` -> `scratch.logits_vp` + `vp_out4`.
    /// When `tree` is `Some((kv_positions, tree_mask))`, executes a 100%-CUDA-Graphed SpecTr tree verify!
    #[allow(clippy::too_many_arguments)]
    fn run_decode_graph(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        tree: Option<(&[i32], &[u16])>,
        capture_taps: bool,
        inv_temp: f32,
    ) -> Result<()> {
        let rows = tokens.len();
        ensure!(rows >= 1 && rows <= MAX_DECODE_ROWS, "forward_decode rows={rows} > {MAX_DECODE_ROWS}");
        ensure!(positions.len() == rows && lanes.len() == rows);
        let use_tree = tree.is_some();
        if let Some((kv_pos, tmask)) = tree {
            ensure!(rows <= 16, "SpecTr tree verify requires rows <= 16 (got {rows})");
            ensure!(kv_pos.len() == rows && tmask.len() == rows);
            ensure!(self.model.cfg.gqa_group() == 8 && self.model.rank.q_nh == self.model.rank.kv_nh * 8);
            self.k.htod_async(kv_pos, dp(&self.scratch.row_kv_pos))?;
            self.k.htod_async(tmask, dp(&self.scratch.tree_mask))?;
        }

        if capture_taps && self.opts.dspark_overlap {
            self.k.await_side_done()?;
        }
        self.k.htod_async(tokens, dp(&self.scratch.tok_ids))?;
        self.k.htod_async(positions, dp(&self.scratch.row_pos))?;
        self.k.htod_async(lanes, dp(&self.scratch.row_lane))?;

        let max_pos = positions.iter().copied().max().unwrap_or(0) as usize;
        let n_splits = choose_attn_splits(max_pos, rows);
        let single_lane = lanes.iter().all(|&l| l == lanes[0]);
        let gqa_tc_r2 = self.model.cfg.gqa_group() == 8 && single_lane;

        if self.kv.dtype.is_sealkv() {
            if single_lane {
                let min_pos = positions.iter().copied().min().unwrap_or(0).max(0) as usize;
                self.kv.sync_seal_for_len(self.k, lanes[0] as usize, min_pos)?;
            } else {
                for l_idx in 0..self.kv.max_lanes {
                    if let Some(min_pos) = lanes
                        .iter()
                        .zip(positions.iter())
                        .filter(|(&lid, _)| lid as usize == l_idx)
                        .map(|(_, &p)| p.max(0) as usize)
                        .min()
                    {
                        self.kv.sync_seal_for_len(self.k, l_idx, min_pos)?;
                    }
                }
            }
        }

        let key = ErgoGraphKey {
            kind: if use_tree { 2 } else if gqa_tc_r2 { 0 } else { 3 },
            rows,
            n_splits,
            capture_taps,
        };

        if self.opts.cuda_graphs {
            let st = self.k.stream.get();
            let k = self.k;
            let model = &self.model;
            let kv = &self.kv;
            let scratch = &self.scratch;
            let xport = &self.xport;
            let opts = &self.opts;
            let tap_layers = &self.tap_layers;
            self.graphs.replay_or_capture(st, key, || {
                record_decode_step(k, model, kv, scratch, xport, opts, tap_layers, rows, n_splits, capture_taps, inv_temp, gqa_tc_r2, use_tree)
            })?;
        } else {
            record_decode_step(
                self.k,
                &self.model,
                &self.kv,
                &self.scratch,
                &self.xport,
                &self.opts,
                &self.tap_layers,
                rows,
                n_splits,
                capture_taps,
                inv_temp,
                gqa_tc_r2,
                use_tree,
            )?;
        }

        if capture_taps && self.opts.dspark_overlap {
            self.k.signal_tap_ready()?;
        }
        Ok(())
    }

    /// Relocate `count` accepted SpecTr Branch-B KV slots (`[cur_pos + b_start .. +count)` ->
    /// `[cur_pos + 1 .. +count)`) across all 64 layers, AND (when `relocate_taps` is true) compact
    /// `dspark_taps[b_start..+count]` and `row_pos[b_start..+count]` down to index `1` so the next
    /// round's piggybacked `commit_taps_async` commits the exact accepted Branch-B path!
    pub fn relocate_branch_b(
        &self,
        lane_id: usize,
        cur_pos: usize,
        b_start: usize,
        count: usize,
        relocate_taps: bool,
    ) -> Result<()> {
        if count == 0 || b_start <= 1 {
            return Ok(());
        }
        self.relocate_kv_slots(lane_id, cur_pos + 1, cur_pos + b_start, count)?;
        if relocate_taps {
            let tap_row_bytes = self.tap_layers.len() * self.model.cfg.hidden_size * 2;
            let tap_base = dp(&self.scratch.dspark_taps);
            // Copy one row at a time in ascending order (dst < src => guaranteed zero overlap for any b_start > 1!)
            for i in 0..count {
                let src_tap = tap_base + ((b_start + i) * tap_row_bytes) as u64;
                let dst_tap = tap_base + ((1 + i) * tap_row_bytes) as u64;
                self.k.dtod_async(dst_tap, src_tap, tap_row_bytes)?;
            }
            let pos_reloc: Vec<i32> = (0..count).map(|i| (cur_pos + 1 + i) as i32).collect();
            self.k.htod_async(&pos_reloc, dp(&self.scratch.row_pos) + 4u64)?;
            // Re-record `tap_ready` AFTER Branch-B tap relocation so async side-stream commit never races!
            if self.opts.dspark_overlap {
                self.k.signal_tap_ready()?;
            }
        }
        Ok(())
    }

    /// Relocate `count` accepted SpecTr Branch-B KV slots from `[src_pos0..+count)` -> `[dst_pos0..+count)`
    /// across all 64 layers (supports BF16/BF12/FP8 and both L2-pinned SWA-512 slab & Global layers).
    pub fn relocate_kv_slots(
        &self,
        lane_id: usize,
        dst_pos0: usize,
        src_pos0: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 || dst_pos0 == src_pos0 {
            return Ok(());
        }
        let nkv = self.model.rank.kv_nh as i32;
        for lkv in &self.kv.layers {
            let (ptrs, lane_stride) = lkv.ptrs_and_stride();
            let (kv_fmt, k0, k1, k2, v0, v1, v2) = match ptrs {
                LayerKvPtrs::Bf16 { k, v } => (0i32, k, 0u64, 0u64, v, 0u64, 0u64),
                LayerKvPtrs::Bf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => {
                    (1i32, k_sm, k_en, k_eb, v_sm, v_en, v_eb)
                }
                LayerKvPtrs::Fp8 { k_q, k_s, v_q, v_s } => (2i32, k_q, k_s, 0u64, v_q, v_s, 0u64),
                LayerKvPtrs::SealKv { k_sink, v_sink, k_tail, v_tail, .. } => {
                    (3i32, k_sink, k_tail, 0u64, v_sink, v_tail, 0u64)
                }
            };
            self.k.launch(
                "ergo_kv_copy_slots",
                (nkv as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(k0).v(k1).v(k2)
                    .v(v0).v(v1).v(v2)
                    .v(kv_fmt)
                    .v(lane_id as i32)
                    .v(nkv)
                    .v(lkv.kv_cap as i32)
                    .v(lkv.sliding_window as i32)
                    .v(dst_pos0 as i32)
                    .v(src_pos0 as i32)
                    .v(count as i32)
                    .v(lane_stride),
            )?;
        }
        Ok(())
    }

    /// Execute one greedy decode / speculative-verify step (`rows <= MAX_DECODE_ROWS`).
    /// Returns per-row merged `[max_v, bitcast(best_id), lse, 0]` records (`16 B/row` AllGather).
    pub fn forward_decode(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        capture_taps: bool,
        inv_temp: f32,
    ) -> Result<Vec<[f32; 4]>> {
        self.forward_decode_maybe_tree(tokens, positions, lanes, None, capture_taps, inv_temp)
    }

    /// Execute one greedy SpecTr 2-branch tree verify step (`rows <= 16`).
    pub fn forward_decode_tree(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        kv_positions: &[i32],
        lanes: &[i32],
        tree_mask: &[u16],
        capture_taps: bool,
        inv_temp: f32,
    ) -> Result<Vec<[f32; 4]>> {
        self.forward_decode_maybe_tree(
            tokens,
            positions,
            lanes,
            Some((kv_positions, tree_mask)),
            capture_taps,
            inv_temp,
        )
    }

    fn forward_decode_maybe_tree(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        tree: Option<(&[i32], &[u16])>,
        capture_taps: bool,
        inv_temp: f32,
    ) -> Result<Vec<[f32; 4]>> {
        let rows = tokens.len();
        self.run_decode_graph(tokens, positions, lanes, tree, capture_taps, inv_temp)?;
        let rk = &self.model.rank;
        self.k.launch(
            "ergo_vp_argmax_row",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.logits_vp))
                .v(dp(&self.scratch.vp_out4))
                .v(rows as i32)
                .v(rk.vn as i32)
                .v(rk.v0 as i32)
                .v(rk.vn as i32)
                .v(inv_temp),
        )?;

        if self.xport.world > 1 {
            let st = self.k.stream.get();
            let row_bytes = rows * 16;
            let my_off = self.xport.rank * row_bytes;
            self.k.dtod_async(
                dp(&self.scratch.vp_all) + my_off as u64,
                dp(&self.scratch.vp_out4),
                row_bytes,
            )?;
            let spans: Vec<(usize, usize)> = (0..self.xport.world)
                .map(|r| (r * row_bytes, row_bytes))
                .collect();
            self.xport.all_gather_bytes(&self.k.dev, st, dp(&self.scratch.vp_all), &spans)?;
            let flat = self.k.dtoh_sync::<f32>(dp(&self.scratch.vp_all), self.xport.world * rows * 4)?;
            let mut out = Vec::with_capacity(rows);
            let mut parts = vec![[0.0f32; 4]; self.xport.world];
            for row in 0..rows {
                for r in 0..self.xport.world {
                    let base = (r * rows + row) * 4;
                    parts[r] = [flat[base], flat[base + 1], flat[base + 2], flat[base + 3]];
                }
                out.push(merge_vp_records(&parts));
            }
            Ok(out)
        } else {
            let flat = self.k.dtoh_sync::<f32>(dp(&self.scratch.vp_out4), rows * 4)?;
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                out.push([flat[r * 4], flat[r * 4 + 1], flat[r * 4 + 2], flat[r * 4 + 3]]);
            }
            Ok(out)
        }
    }

    /// Lever 1: Execute one sampled (`temperature > 0` / penalties) decode or verify step with
    /// **ZERO `GatherLogitsBatch`**:
    ///   1. Replays the exact same 64-layer CUDA Graph (100% graph hit across any T / penalties!)
    ///   2. Applies exact prefix-delta GPU penalties (`ergo_apply_penalties_batch`) in-place on `logits_vp`
    ///   3. Extracts exact shard `(max_l, best_id, sum_exp_f64, cut_logit, top <= 64 (gid, logit))`
    ///   4. Performs ONE single 1-RTT AllGather (`~38.6 KiB` @ M=9 TP=8 vs `9.44 MiB` + 9 syncs!)
    /// Returns merged `ErgoVpTopRow` per row on Rank 0 (empty Vec on peers).
    pub fn forward_decode_vp_top_s(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        capture_taps: bool,
        inv_temp: f32,
        penalties: ErgoDecodePenalties,
    ) -> Result<Vec<ErgoVpTopRow>> {
        self.forward_decode_vp_top_s_maybe_tree(
            tokens,
            positions,
            lanes,
            None,
            capture_taps,
            inv_temp,
            penalties,
        )
    }

    /// Execute one sampled (`temperature > 0` / full OpenAI penalties) SpecTr `M <= 16` 2-branch tree
    /// verify step with exact ancestor-scoped GPU penalties and 1-RTT `VP-TopS` AllGather!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_tree_vp_top_s(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        kv_positions: &[i32],
        lanes: &[i32],
        tree_mask: &[u16],
        capture_taps: bool,
        inv_temp: f32,
        penalties: ErgoDecodePenalties,
    ) -> Result<Vec<ErgoVpTopRow>> {
        self.forward_decode_vp_top_s_maybe_tree(
            tokens,
            positions,
            lanes,
            Some((kv_positions, tree_mask)),
            capture_taps,
            inv_temp,
            penalties,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_decode_vp_top_s_maybe_tree(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        tree: Option<(&[i32], &[u16])>,
        capture_taps: bool,
        inv_temp: f32,
        penalties: ErgoDecodePenalties,
    ) -> Result<Vec<ErgoVpTopRow>> {
        let rows = tokens.len();
        let tree_mask_ptr = if tree.is_some() { dp(&self.scratch.tree_mask) } else { 0u64 };
        self.run_decode_graph(tokens, positions, lanes, tree, capture_taps, 0.0)?;

        let rk = &self.model.rank;
        let (lh_ptr, rtok_ptr, rlane_ptr) = if penalties.is_active() {
            (
                dp(&self.scratch.lane_hist),
                dp(&self.scratch.tok_ids),
                dp(&self.scratch.row_lane),
            )
        } else {
            (0u64, 0u64, 0u64)
        };

        self.k.launch(
            "ergo_vp_top_s_extract_batch",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.scratch.logits_vp))
                .v(dp(&self.scratch.vp_top_local))
                .v(rows as i32)
                .v(rk.vn as i32)
                .v(rk.v0 as i32)
                .v(rk.vn as i32)
                .v(inv_temp)
                .v(VP_TOP_K_LOC as i32)
                .v(lh_ptr)
                .v(rtok_ptr)
                .v(rlane_ptr)
                .v(rk.vn as i32)
                .v(penalties.rep)
                .v(penalties.freq)
                .v(penalties.pres)
                .v(tree_mask_ptr),
        )?;

        let row_floats = rows * VP_TOP_STRIDE;
        if self.xport.world > 1 {
            let st = self.k.stream.get();
            let slice_bytes = row_floats * 4;
            let my_off = self.xport.rank * slice_bytes;
            self.k.dtod_async(
                dp(&self.scratch.vp_top_all) + my_off as u64,
                dp(&self.scratch.vp_top_local),
                slice_bytes,
            )?;
            let spans: Vec<(usize, usize)> = (0..self.xport.world)
                .map(|r| (r * slice_bytes, slice_bytes))
                .collect();
            self.xport.all_gather_bytes(&self.k.dev, st, dp(&self.scratch.vp_top_all), &spans)?;
            if self.xport.rank == 0 {
                let flat = self.k.dtoh_sync::<f32>(dp(&self.scratch.vp_top_all), self.xport.world * row_floats)?;
                Ok(merge_vp_top_rows(&flat, self.xport.world, rows, inv_temp))
            } else {
                self.k.sync()?;
                Ok(Vec::new())
            }
        } else {
            let flat = self.k.dtoh_sync::<f32>(dp(&self.scratch.vp_top_local), row_floats)?;
            Ok(merge_vp_top_rows(&flat, 1, rows, inv_temp))
        }
    }

    /// Gather the complete FP32 vocabulary logits `[vocab_size]` for `row` across all TP ranks
    /// (rare exact lossless fallback when `VP-TopS` cannot cover `top_p == 1.0` without `top_k`/`min_p`).
    pub fn gather_full_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        ensure!(row < MAX_DECODE_ROWS, "gather_full_logits_row: row {row} >= {MAX_DECODE_ROWS}");
        let rk = &self.model.rank;
        let src_ptr = dp(&self.scratch.logits_vp) + (row * rk.vn * 4) as u64;
        if self.xport.world <= 1 {
            return self.k.dtoh_sync::<f32>(src_ptr, rk.vn);
        }
        let st = self.k.stream.get();
        let dst_ptr = dp(&self.scratch.logits_gather) + (rk.v0 * 4) as u64;
        self.k.dtod_async(dst_ptr, src_ptr, rk.vn * 4)?;
        let spans = rk.vocab_byte_spans(&self.model.cfg);
        self.xport.all_gather_bytes(&self.k.dev, st, dp(&self.scratch.logits_gather), &spans)?;
        if self.xport.rank == 0 {
            self.k.dtoh_sync::<f32>(dp(&self.scratch.logits_gather), self.model.cfg.vocab_size)
        } else {
            self.k.sync()?;
            Ok(Vec::new())
        }
    }

    /// Gather `[0..rows)` complete FP32 vocabulary logit rows (`[rows][vocab_size]` on rank 0).
    pub fn gather_full_logits_rows(&self, rows: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(rows >= 1 && rows <= MAX_DECODE_ROWS, "gather_full_logits_rows: rows {rows} invalid");
        let mut out = Vec::with_capacity(if self.xport.rank == 0 { rows } else { 0 });
        for r in 0..rows {
            let v = self.gather_full_logits_row(r)?;
            if self.xport.rank == 0 {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// Execute chunked prefill over `tokens` starting at `start_pos` for `lane_id` (wide GEMMs +
    /// FA2 Tensor Core attention + 2-stage pipelined wide MXFP4 MoE + Sequence-Parallel collectives),
    /// optionally capturing & committing target hidden taps into `ErgoDsparkGpu`'s context KV!
    pub fn forward_prefill_chunk_with_dspark(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        lane_id: usize,
        dspark: Option<&super::spec::ErgoDsparkGpu>,
    ) -> Result<()> {
        let capture_taps = dspark.is_some();
        if capture_taps && self.opts.dspark_overlap {
            self.k.await_side_done()?;
        }
        if self.kv.dtype.is_sealkv() {
            self.kv.sync_seal_for_len(self.k, lane_id, start_pos)?;
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.scratch.max_rows);
            let sub = &tokens[off..off + chunk];
            let pos: Vec<i32> = (0..chunk).map(|i| (start_pos + off + i) as i32).collect();
            let lanes = vec![lane_id as i32; chunk];

            self.k.htod_async(sub, dp(&self.scratch.tok_ids))?;
            self.k.htod_async(&pos, dp(&self.scratch.row_pos))?;
            self.k.htod_async(&lanes, dp(&self.scratch.row_lane))?;

            record_prefill_chunk(
                self.k,
                &self.model,
                &self.kv,
                &self.scratch,
                &self.xport,
                &self.opts,
                &self.tap_layers,
                capture_taps,
                chunk,
            )?;
            if self.kv.dtype.is_sealkv() {
                self.kv.sync_seal_for_len(self.k, lane_id, start_pos + off + chunk)?;
            }
            if let Some(ds) = dspark {
                ds.commit_taps_async(
                    self.k,
                    &self.xport,
                    dp(&self.scratch.dspark_taps),
                    dp(&self.scratch.row_pos),
                    dp(&self.scratch.row_lane),
                    chunk,
                    false,
                )?;
            }
            off += chunk;
        }
        self.k.sync()?;
        Ok(())
    }

    /// Execute chunked prefill without DSpark tap capture.
    pub fn forward_prefill_chunk(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        lane_id: usize,
    ) -> Result<()> {
        self.forward_prefill_chunk_with_dspark(tokens, start_pos, lane_id, None)
    }
}

#[inline]
fn choose_attn_splits(max_pos: usize, rows: usize) -> usize {
    if max_pos < 2048 || rows >= 16 {
        1
    } else if max_pos < 16_384 {
        4
    } else {
        8
    }
}

/// Pick optimal cross-CTA Split-K (`sk in 2..=4`) or intra-CTA `ks in {1,2,4,8}` for Blackwell GB10 (48 SMs).
/// Strictly a function of `(ntiles, g_cnt)` -> 0-ULP batch-invariant across all `M in 1..=16`!
#[inline]
fn choose_dense_b32_plan(ntiles: usize, g_cnt: usize, has_sk_scratch: bool, prefer_ks2_large: bool) -> (usize, usize) {
    if has_sk_scratch && ntiles <= 192 && g_cnt >= 64 {
        let max_sk = (g_cnt / 16).min(DENSE_SK_MAX_SPLITS);
        let sk = if ntiles <= 48 && max_sk >= 4 {
            4
        } else if ntiles <= 96 && max_sk >= 3 {
            3
        } else if max_sk >= 2 {
            2
        } else {
            1
        };
        if sk >= 2 {
            return (8, sk);
        }
    }
    let ks = if ntiles <= 256 && g_cnt >= 32 {
        8
    } else if ntiles <= 640 && g_cnt >= 16 {
        4
    } else if (ntiles <= 1280 || prefer_ks2_large) && g_cnt >= 8 {
        2
    } else {
        1
    };
    (ks, 1)
}

/// Shared dense GEMM launcher for both Ergo target and Ergo-DSpark on an explicit stream.
/// When `relu2_bf16` is true, writes fused `bf16(relu2(Y))` directly (eliminating 64 `ergo_relu2_f32_to_bf16` launches!).
#[allow(clippy::too_many_arguments)]
pub fn launch_dense_on_epilogue(
    k: &ErgoKernels,
    st: cudarc::driver::sys::CUstream,
    w: &ErgoDenseDev,
    x_bf16: u64,
    y_out: u64,
    ldy: usize,
    m: usize,
    wide: bool,
    scratch_xq: u64,
    scratch_xs: u64,
    scratch_sk: u64,
    relu2_bf16: bool,
) -> Result<()> {
    let r2 = i32::from(relu2_bf16);
    match w {
        ErgoDenseDev::Bf12 { buf, esc_off, esc_kv, e_base, ntiles, k: kin, n_valid } => {
            if wide || m > 16 {
                let gx = (*ntiles).div_ceil(8) as u32;
                let gy = m.div_ceil(64) as u32;
                k.launch_on(
                    st,
                    "ergo_bf12_wide",
                    (gx, gy, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(buf))
                        .v(dp(esc_off))
                        .v(dp(esc_kv))
                        .v(*e_base)
                        .v(x_bf16)
                        .v(y_out)
                        .v(ldy as i32)
                        .v(m as i32)
                        .v(*kin as i32)
                        .v(*ntiles as i32)
                        .v(*n_valid as i32)
                        .v(r2),
                )
            } else {
                let g_cnt = *kin / 32;
                let (ks, sk) = choose_dense_b32_plan(*ntiles, g_cnt, scratch_sk != 0 && *ntiles <= DENSE_SK_MAX_NTILES, true);
                if sk > 1 {
                    let sk_done_ptr = scratch_sk + (DENSE_SK_PARTIAL_FLOATS * 4) as u64;
                    k.launch_on(
                        st,
                        "ergo_bf12_dec_sk",
                        (*ntiles as u32, sk as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(buf))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*e_base)
                            .v(x_bf16)
                            .v(scratch_sk)
                            .v(sk_done_ptr)
                            .v(y_out)
                            .v(ldy as i32)
                            .v(m as i32)
                            .v(*kin as i32)
                            .v(*ntiles as i32)
                            .v(*n_valid as i32)
                            .v(sk as i32)
                            .v(r2),
                    )
                } else {
                    let kname = match ks {
                        8 => "ergo_bf12_dec_ks8",
                        4 => "ergo_bf12_dec_ks4",
                        2 => "ergo_bf12_dec_ks2",
                        _ => "ergo_bf12_dec_ks1",
                    };
                    let tpb = 8 / ks;
                    let gx = (*ntiles).div_ceil(tpb) as u32;
                    k.launch_on(
                        st,
                        kname,
                        (gx, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(buf))
                            .v(dp(esc_off))
                            .v(dp(esc_kv))
                            .v(*e_base)
                            .v(x_bf16)
                            .v(y_out)
                            .v(ldy as i32)
                            .v(m as i32)
                            .v(*kin as i32)
                            .v(*ntiles as i32)
                            .v(*n_valid as i32)
                            .v(r2),
                    )
                }
            }
        }
        ErgoDenseDev::Bf16 { buf, ntiles, k: kin, n_valid } => {
            if wide || m > 16 {
                let gx = (*ntiles).div_ceil(8) as u32;
                let gy = m.div_ceil(64) as u32;
                k.launch_on(
                    st,
                    "ergo_bf16_wide",
                    (gx, gy, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(buf))
                        .v(x_bf16)
                        .v(y_out)
                        .v(ldy as i32)
                        .v(m as i32)
                        .v(*kin as i32)
                        .v(*ntiles as i32)
                        .v(*n_valid as i32)
                        .v(r2),
                )
            } else {
                let g_cnt = *kin / 32;
                let (ks, _) = choose_dense_b32_plan(*ntiles, g_cnt, false, true);
                let kname = match ks {
                    8 => "ergo_bf16_dec_ks8",
                    4 => "ergo_bf16_dec_ks4",
                    2 => "ergo_bf16_dec_ks2",
                    _ => "ergo_bf16_dec_ks1",
                };
                let tpb = 8 / ks;
                let gx = (*ntiles).div_ceil(tpb) as u32;
                k.launch_on(
                    st,
                    kname,
                    (gx, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(buf))
                        .v(x_bf16)
                        .v(y_out)
                        .v(ldy as i32)
                        .v(m as i32)
                        .v(*kin as i32)
                        .v(*ntiles as i32)
                        .v(*n_valid as i32)
                        .v(r2),
                )
            }
        }
        ErgoDenseDev::Mxfp8 { buf, ntiles, n, k: kin } => {
            let lds = *kin / 32;
            let warps = m * lds;
            k.launch_on(
                st,
                "ergo_mx_act_quant",
                (warps.div_ceil(8) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(x_bf16)
                    .v(*kin as i32)
                    .v(m as i32)
                    .v(*kin as i32)
                    .v(scratch_xq)
                    .v(*kin as i32)
                    .v(scratch_xs)
                    .v(lds as i32),
            )?;
            k.launch_on(
                st,
                "ergo_mxfp8_gemm",
                ((*ntiles).div_ceil(2) as u32, m.div_ceil(16) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(buf))
                    .v(scratch_xq)
                    .v(scratch_xs)
                    .v(y_out)
                    .v(ldy as i32)
                    .v(*ntiles as i32)
                    .v(*n as i32)
                    .v(m as i32)
                    .v(*kin as i32)
                    .v(r2),
            )
        }
        ErgoDenseDev::Nvfp4 { buf, gs_row, ntiles, n, k: kin } => {
            if wide || m > 16 {
                let gx = (*ntiles).div_ceil(8) as u32;
                let gy = m.div_ceil(64) as u32;
                k.launch_on(
                    st,
                    "ergo_nvfp4_b32_wide",
                    (gx, gy, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(buf))
                        .v(dp(gs_row))
                        .v(x_bf16)
                        .v(y_out)
                        .v(ldy as i32)
                        .v(m as i32)
                        .v(*kin as i32)
                        .v(*ntiles as i32)
                        .v(*n as i32)
                        .v(r2),
                )
            } else {
                let g_cnt = *kin / 32;
                let (ks, sk) = choose_dense_b32_plan(*ntiles, g_cnt, scratch_sk != 0 && *ntiles <= DENSE_SK_MAX_NTILES, true);
                if sk > 1 {
                    let sk_done_ptr = scratch_sk + (DENSE_SK_PARTIAL_FLOATS * 4) as u64;
                    k.launch_on(
                        st,
                        "ergo_nvfp4_b32_dec_sk",
                        (*ntiles as u32, sk as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(buf))
                            .v(dp(gs_row))
                            .v(x_bf16)
                            .v(scratch_sk)
                            .v(sk_done_ptr)
                            .v(y_out)
                            .v(ldy as i32)
                            .v(m as i32)
                            .v(*kin as i32)
                            .v(*ntiles as i32)
                            .v(*n as i32)
                            .v(sk as i32)
                            .v(r2),
                    )
                } else {
                    let kname = match ks {
                        8 => "ergo_nvfp4_b32_dec_ks8",
                        4 => "ergo_nvfp4_b32_dec_ks4",
                        2 => "ergo_nvfp4_b32_dec_ks2",
                        _ => "ergo_nvfp4_b32_dec_ks1",
                    };
                    let tpb = 8 / ks;
                    let gx = (*ntiles).div_ceil(tpb) as u32;
                    k.launch_on(
                        st,
                        kname,
                        (gx, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(buf))
                            .v(dp(gs_row))
                            .v(x_bf16)
                            .v(y_out)
                            .v(ldy as i32)
                            .v(m as i32)
                            .v(*kin as i32)
                            .v(*ntiles as i32)
                            .v(*n as i32)
                            .v(r2),
                    )
                }
            }
        }
    }
}

/// Standard F32-output dense GEMM launcher.
#[allow(clippy::too_many_arguments)]
pub fn launch_dense_on(
    k: &ErgoKernels,
    st: cudarc::driver::sys::CUstream,
    w: &ErgoDenseDev,
    x_bf16: u64,
    y_f32: u64,
    ldy: usize,
    m: usize,
    wide: bool,
    scratch_xq: u64,
    scratch_xs: u64,
    scratch_sk: u64,
) -> Result<()> {
    launch_dense_on_epilogue(k, st, w, x_bf16, y_f32, ldy, m, wide, scratch_xq, scratch_xs, scratch_sk, false)
}

#[allow(clippy::too_many_arguments)]
fn record_decode_step(
    k: &ErgoKernels,
    model: &ErgoModelDev,
    kv: &ErgoKvPool,
    s: &ErgoScratch,
    xport: &ErgoXport,
    opts: &ErgoOptions,
    tap_layers: &[usize],
    rows: usize,
    n_splits: usize,
    capture_taps: bool,
    inv_temp: f32,
    gqa_tc_r2: bool,
    use_tree: bool,
) -> Result<()> {
    let cfg = &model.cfg;
    let rk = &model.rank;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let st = k.stream.get();
    let lds_h = (h / 32).next_multiple_of(4);
    let shared_ptr = dp(&s.branch_f32) + (rows * h * 4) as u64;
    let n_tot_local = model.moe_n_total_local();

    // 1. Vocab-sharded token embedding -> FP32 residual + all-reduce + first layer pre-attention norm
    k.launch(
        "ergo_embed_f32",
        (rows as u32, h.div_ceil(256) as u32, 1),
        (256, 1, 1),
        0,
        KArgs::new()
            .v(dp(&model.tok_embeddings))
            .v(dp(&s.tok_ids))
            .v(dp(&s.residual))
            .v(0u64)
            .v(rows as i32)
            .v(h as i32)
            .v(rk.v0 as i32)
            .v(rk.vn as i32),
    )?;
    if xport.world > 1 {
        xport.all_reduce(&k.dev, st, dp(&s.residual), rows * h)?;
    }
    k.launch(
        "ergo_rmsnorm_f32_to_bf16",
        (rows as u32, 1, 1),
        (256, 1, 1),
        0,
        KArgs::new()
            .v(dp(&s.residual))
            .v(dp(&model.layers[0].attention_norm))
            .v(dp(&s.x_norm_bf16))
            .v(rows as i32)
            .v(h as i32)
            .v(eps),
    )?;

    let nt_idx = rows.div_ceil(8).clamp(1, 4);
    let up_kname = match nt_idx {
        1 => "ergo_mx_up_g1",
        2 => "ergo_mx_up_g2",
        3 => "ergo_mx_up_g3",
        _ => "ergo_mx_up_g4",
    };
    let dn_kname = match nt_idx {
        1 => "ergo_mx_down_g1",
        2 => "ergo_mx_down_g2",
        3 => "ergo_mx_down_g3",
        _ => "ergo_mx_down_g4",
    };

    for (l, layer) in model.layers.iter().enumerate() {
        record_attention_decode(k, model, layer, &kv.layers[l], s, xport, rows, n_splits, gqa_tc_r2, use_tree)?;

        // Fused post_attention_norm + ErgoResidual + pre-FFN norm (+ fused block-32 act_quant ONLY for MXFP4 MoE!)
        let is_mx_moe = matches!(
            layer.ffn,
            ErgoFfnDev::Moe { experts: ErgoMoeWeightsDev::Mxfp4 { .. }, .. }
        );
        let (mxq_ptr, mxs_ptr, mx_lds) = if is_mx_moe {
            (dp(&s.x_mx_q), dp(&s.x_mx_s), lds_h as i32)
        } else {
            (0u64, 0u64, 0i32)
        };
        k.launch(
            "ergo_post_norm_res_pre_norm",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&s.branch_f32))
                .v(dp(&s.residual))
                .v(dp(&layer.post_attention_norm))
                .v(dp(&layer.post_attn_b))
                .v(dp(&layer.post_attn_r))
                .v(dp(&layer.ffn_norm))
                .v(dp(&s.x_norm_bf16))
                .v(0u64)
                .v(0i32)
                .v(0i32)
                .v(rows as i32)
                .v(h as i32)
                .v(eps)
                .v(mxq_ptr)
                .v(mxs_ptr)
                .v(mx_lds)
                .v(0i32)
                .v(0u64)
                .v(0u64),
        )?;

        let mut ffn_shared_ptr = 0u64;
        let mut ffn_shared_norm_ptr = 0u64;

        match &layer.ffn {
            ErgoFfnDev::Dense { up, down } => {
                // Fused ReLU^2 -> BF16 directly into ffn_mid_bf16 (0 separate relu2 launch!)
                launch_dense_on_epilogue(k, st, up, dp(&s.x_norm_bf16), dp(&s.ffn_mid_bf16), rk.dense_cn, rows, false, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32), true)?;
                launch_dense_on(k, st, down, dp(&s.ffn_mid_bf16), dp(&s.branch_f32), h, rows, false, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
                if xport.world > 1 {
                    xport.all_reduce(&k.dev, st, dp(&s.branch_f32), rows * h)?;
                }
            }
            ErgoFfnDev::Moe {
                gate_t,
                router_bias,
                experts,
                expert_norm,
                shared_up,
                shared_down,
                shared_norm,
            } => {
                let e_cnt = cfg.num_experts;
                let top_k = cfg.num_experts_per_tok;
                let n_routes = rows * top_k;

                // OOB-4: Fork `shared_up` + `shared_down` onto `k.side_stream` inside the CUDA Graph
                // so shared expert runs concurrently with `router_proj` + `topk_and_plan` + `MoE`!
                k.fork_side_on(st)?;
                launch_dense_on_epilogue(
                    k,
                    k.side_stream,
                    shared_up,
                    dp(&s.x_norm_bf16),
                    dp(&s.shared_mid_bf16),
                    rk.shared_cn,
                    rows,
                    false,
                    dp(&s.shared_mx_q),
                    dp(&s.shared_mx_s),
                    dp(&s.shared_sk_f32),
                    true,
                )?;
                launch_dense_on(
                    k,
                    k.side_stream,
                    shared_down,
                    dp(&s.shared_mid_bf16),
                    shared_ptr,
                    h,
                    rows,
                    false,
                    dp(&s.shared_mx_q),
                    dp(&s.shared_mx_s),
                    dp(&s.shared_sk_f32),
                )?;

                // Multi-row tiled FP32 router projection + single-CTA fused `sigmoid_topk + ErgoMxPlan`!
                k.launch(
                    "ergo_router_proj_f32",
                    (e_cnt.div_ceil(8) as u32, rows.div_ceil(8) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.x_norm_bf16))
                        .v(dp(gate_t))
                        .v(dp(&s.router_logits))
                        .v(rows as i32)
                        .v(e_cnt as i32)
                        .v(h as i32),
                )?;

                let (slot_p, own_p, mir_p, rls_p, norm_ids, norm_e0, norm_nloc) = match &model.ep_mirror {
                    Some(ep) => (
                        dp(&ep.slot_of_e),
                        dp(&ep.owner_of_e),
                        dp(&ep.mirror_of_e),
                        dp(&s.route_local_slot),
                        dp(&s.route_local_slot),
                        0i32,
                        ep.n_total_local as i32,
                    ),
                    None => (
                        0u64,
                        0u64,
                        0u64,
                        0u64,
                        dp(&s.route_ids),
                        rk.e_first as i32,
                        rk.n_local_experts as i32,
                    ),
                };
                k.launch(
                    "ergo_router_topk_and_plan_global",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.router_logits))
                        .v(dp(router_bias))
                        .v(dp(&s.route_ids))
                        .v(dp(&s.route_w))
                        .v(rows as i32)
                        .v(e_cnt as i32)
                        .v(top_k as i32)
                        .v(cfg.moe_routed_scaling_factor)
                        .v(opts.tail_skip_ratio)
                        .v(dp(&s.mx_plan_g))
                        .v(rk.e_first as i32)
                        .v(rk.n_local_experts as i32)
                        .v(slot_p)
                        .v(own_p)
                        .v(mir_p)
                        .v(rls_p)
                        .v(rk.rank as i32)
                        .v(rk.world as i32),
                )?;

                match experts {
                    ErgoMoeWeightsDev::Mxfp4 { up_mx1, down_mx1, geom } => {
                        let lds_m = (geom.ns / 32).next_multiple_of(4);
                        let up_args = ErgoMxUpArgs {
                            w: dp(up_mx1),
                            e_stride: geom.up_bytes() as u64,
                            mt_stride: geom.up_mtile() as u64,
                            xq: dp(&s.x_mx_q),
                            xs: dp(&s.x_mx_s),
                            ids: dp(&s.mx_plan_g),
                            hq: dp(&s.moe_hq),
                            hs: dp(&s.moe_hs),
                            rows: rows as i32,
                            top_k: top_k as i32,
                            e_first: norm_e0,
                            n_local: norm_nloc,
                            nkb: geom.nkb_up() as i32,
                            slice: geom.ns as i32,
                            ldx: h as i32,
                            ldxs: lds_h as i32,
                            ldh: geom.ns as i32,
                            ldhs: lds_m as i32,
                            pad0: 0,
                            pad1: 0,
                        };
                        k.launch(up_kname, (128, 1, 1), (64, 1, 1), 0, KArgs::new().v(up_args))?;

                        let dn_args = ErgoMxDownArgs {
                            w: dp(down_mx1),
                            e_stride: geom.down_bytes() as u64,
                            mt_stride: geom.down_mtile() as u64,
                            hq: dp(&s.moe_hq),
                            hs: dp(&s.moe_hs),
                            ids: dp(&s.mx_plan_g),
                            route_out: dp(&s.route_out_f32),
                            rows: rows as i32,
                            top_k: top_k as i32,
                            e_first: norm_e0,
                            n_local: norm_nloc,
                            nkb: geom.nkb_down() as i32,
                            dim: h as i32,
                            ldh: geom.ns as i32,
                            ldhs: lds_m as i32,
                        };
                        k.launch(dn_kname, (h.div_ceil(64) as u32, 1, 1), (128, 1, 1), 0, KArgs::new().v(dn_args))?;
                    }
                    ErgoMoeWeightsDev::Tfq5 {
                        up_w,
                        down_w,
                        up_scales,
                        down_scales,
                        up_su,
                        up_sv,
                        down_su,
                        down_sv,
                        up_w_stride,
                        dn_w_stride,
                        up_rate_x2,
                        down_rate_x2,
                        moe_ns,
                    } => {
                        let tables = model
                            .tfq5_tables
                            .as_ref()
                            .expect("ErgoMoeWeightsDev::Tfq5 requires model.tfq5_tables");
                        let max_dist = n_routes.min(n_tot_local).max(1) as u32;
                        let up_nbr = *moe_ns / 128;
                        let dn_nbr = h / 128;
                        let h_nbc = h / 128;
                        // Alias dead-during-up buffers (0 extra VRAM, 100% L2-resident into up!):
                        //   x_rot   = route_norm_bf16 ([n_routes, H] FP16)
                        //   x_scale = route_out_f32   ([n_routes, H/128] F32)
                        let x_rot_ptr = dp(&s.route_norm_bf16);
                        let x_scale_ptr = dp(&s.route_out_f32);
                        let prep_args = ErgoTfq5PrepUpXArgs {
                            up_su: dp(up_su),
                            x_bf16: dp(&s.x_norm_bf16),
                            plan: dp(&s.mx_plan_g),
                            x_rot: x_rot_ptr,
                            x_scale: x_scale_ptr,
                            top_k: top_k as i32,
                            hidden: h as i32,
                        };
                        k.launch(
                            "ergo_tfq5_prep_up_x",
                            (max_dist, h_nbc as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(prep_args),
                        )?;

                        // Keep strict 0-ULP batch invariance (`M=1 == M=9 == M=16`) by using identical bc order!
                        let x_scale_floats = (n_routes * h_nbc).next_multiple_of(64);
                        let _ = x_scale_floats;
                        let use_up_sk2 = false;

                        if use_up_sk2 {
                            let part_ptr = x_scale_ptr + (x_scale_floats * 4) as u64;
                            let up_sk2_args = ErgoTfq5UpArgs {
                                up_w: dp(up_w),
                                up_scales: dp(up_scales),
                                up_sv: dp(up_sv),
                                down_su: dp(down_su),
                                lut_fp16: dp(&tables.lut_fp16),
                                x_rot: x_rot_ptr,
                                x_scale: x_scale_ptr,
                                plan: dp(&s.mx_plan_g),
                                act_rot: part_ptr,
                                act_scale: dp(&s.moe_hs),
                                up_w_stride: *up_w_stride,
                                top_k: top_k as i32,
                                hidden: h as i32,
                                moe_ns: *moe_ns as i32,
                                rate_x2: *up_rate_x2 as i32,
                            };
                            k.launch(
                                "ergo_tfq5_up_g1_sk2",
                                (max_dist, up_nbr as u32, 2),
                                (256, 1, 1),
                                0,
                                KArgs::new().v(up_sk2_args),
                            )?;
                            let mut epi_args = up_sk2_args;
                            epi_args.act_rot = dp(&s.moe_hq);
                            k.launch(
                                "ergo_tfq5_up_sk2_epilogue",
                                (max_dist, up_nbr as u32, 1),
                                (32, 1, 1),
                                0,
                                KArgs::new().v(part_ptr).v(epi_args),
                            )?;
                        } else {
                            // `ergo_tfq5_up_g1` (79 regs, 3 CTAs/SM, double-buffered sm.buf.a + prep_up_x)
                            // beats `up_g2` (126 regs, 2 CTAs/SM) by 18-24% on n_dist >= 8 straggler ranks!
                            let up_args = ErgoTfq5UpArgs {
                                up_w: dp(up_w),
                                up_scales: dp(up_scales),
                                up_sv: dp(up_sv),
                                down_su: dp(down_su),
                                lut_fp16: dp(&tables.lut_fp16),
                                x_rot: x_rot_ptr,
                                x_scale: x_scale_ptr,
                                plan: dp(&s.mx_plan_g),
                                act_rot: dp(&s.moe_hq),
                                act_scale: dp(&s.moe_hs),
                                up_w_stride: *up_w_stride,
                                top_k: top_k as i32,
                                hidden: h as i32,
                                moe_ns: *moe_ns as i32,
                                rate_x2: *up_rate_x2 as i32,
                            };
                            k.launch(
                                "ergo_tfq5_up_g1",
                                (max_dist, up_nbr as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new().v(up_args),
                            )?;
                        }

                        // `ergo_tfq5_down_g1` (80 regs, 3 CTAs/SM) beats `down_g2` by up to 12% on stragglers!
                        let dn_args = ErgoTfq5DownArgs {
                            down_w: dp(down_w),
                            down_scales: dp(down_scales),
                            down_sv: dp(down_sv),
                            lut_fp16: dp(&tables.lut_fp16),
                            act_rot: dp(&s.moe_hq),
                            act_scale: dp(&s.moe_hs),
                            plan: dp(&s.mx_plan_g),
                            route_out: dp(&s.route_out_f32),
                            dn_w_stride: *dn_w_stride,
                            top_k: top_k as i32,
                            hidden: h as i32,
                            moe_ns: *moe_ns as i32,
                            rate_x2: *down_rate_x2 as i32,
                        };
                        k.launch(
                            "ergo_tfq5_down_g1",
                            (max_dist, dn_nbr as u32, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(dn_args),
                        )?;
                    }
                }

                // Inner-TP: all-reduce per-route partials BEFORE per-expert RMSNorm!
                if rk.layout == ErgoMoeLayout::InnerTp && xport.world > 1 {
                    xport.all_reduce(&k.dev, st, dp(&s.route_out_f32), n_routes * h)?;
                }

                // Fused active-route-only per-expert output RMSNorm + BF16 round + weighted combine!
                k.launch(
                    "ergo_expert_norm_combine_fused",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.route_out_f32))
                        .v(dp(expert_norm))
                        .v(norm_ids)
                        .v(dp(&s.route_w))
                        .v(dp(&s.branch_f32))
                        .v(rows as i32)
                        .v(top_k as i32)
                        .v(h as i32)
                        .v(norm_e0)
                        .v(norm_nloc)
                        .v(eps),
                )?;

                // Rejoin `k.side_stream` (`shared_up` + `shared_down`) BEFORE collective AllReduce!
                k.join_side_on(st)?;

                // Lever 3A-1: In `Ep` mode, fuse `[branch_f32 ; shared_f32]` into ONE single 1-RTT AllReduce!
                if xport.world > 1 {
                    if rk.layout == ErgoMoeLayout::Ep {
                        xport.all_reduce(&k.dev, st, dp(&s.branch_f32), 2 * rows * h)?;
                    } else {
                        xport.all_reduce(&k.dev, st, shared_ptr, rows * h)?;
                    }
                }
                ffn_shared_ptr = shared_ptr;
                ffn_shared_norm_ptr = dp(shared_norm);
            }
        }

        // Fused shared_norm_add + post_ffn_norm + ErgoResidual + next-layer pre-norm (or final norm) + DSpark tap!
        let next_norm_ptr = if l + 1 < model.layers.len() {
            dp(&model.layers[l + 1].attention_norm)
        } else {
            dp(&model.norm)
        };
        let tap_slot = if capture_taps {
            tap_layers.iter().position(|&tl| tl == l)
        } else {
            None
        };
        let (tap_ptr, tap_off, tap_ld) = match tap_slot {
            Some(slot) => (dp(&s.dspark_taps), (slot * h) as i32, (tap_layers.len() * h) as i32),
            None => (0u64, 0i32, 0i32),
        };
        k.launch(
            "ergo_post_norm_res_pre_norm",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&s.branch_f32))
                .v(dp(&s.residual))
                .v(dp(&layer.post_ffn_norm))
                .v(dp(&layer.post_ffn_b))
                .v(dp(&layer.post_ffn_r))
                .v(next_norm_ptr)
                .v(dp(&s.x_norm_bf16))
                .v(tap_ptr)
                .v(tap_off)
                .v(tap_ld)
                .v(rows as i32)
                .v(h as i32)
                .v(eps)
                .v(0u64)
                .v(0u64)
                .v(0i32)
                .v(0i32)
                .v(ffn_shared_ptr)
                .v(ffn_shared_norm_ptr),
        )?;
    }

    // Final vocab-parallel LM head (`ergo_vp_argmax_row` runs only on greedy path, skipping it on VP-TopS!)
    let _ = inv_temp;
    launch_dense_on(k, st, &model.output, dp(&s.x_norm_bf16), dp(&s.logits_vp), rk.vn, rows, false, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_attention_decode(
    k: &ErgoKernels,
    model: &ErgoModelDev,
    layer: &ErgoLayerDev,
    lkv: &crate::ergo::model::kv::ErgoLayerKv,
    s: &ErgoScratch,
    xport: &ErgoXport,
    rows: usize,
    global_n_splits: usize,
    gqa_tc_r2: bool,
    use_tree: bool,
) -> Result<()> {
    let cfg = &model.cfg;
    let rk = &model.rank;
    let st = k.stream.get();
    let apply_rope = i32::from(!layer.is_global);
    let sw = lkv.sliding_window as i32;
    let cap = lkv.kv_cap as i32;
    let scale = cfg.attn_scale(layer.layer_idx);
    // Lever 6: All 48 SWA-512 layers have <= 512 keys (16 tiles of 32) -> force n_splits = 1 (0 combine launch!)
    let n_splits = if !layer.is_global { 1 } else { global_n_splits };
    let (ptrs, lane_stride) = lkv.ptrs_and_stride();
    let kv_pos_ptr = if use_tree { dp(&s.row_kv_pos) } else { 0u64 };
    let tmask_ptr = if use_tree { dp(&s.tree_mask) } else { 0u64 };

    launch_dense_on(k, st, &layer.wqkv, dp(&s.x_norm_bf16), dp(&s.qkv_f32), rk.qkv_dim(), rows, false, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;

    let qkv_grid = ((rk.q_nh + 2 * rk.kv_nh) as u32, rows as u32, 1);
    let use_gqa8_tc = cfg.gqa_group() == 8 && rk.q_nh == rk.kv_nh * 8;
    let rows_per_cta = if n_splits == 1 && gqa_tc_r2 && rows > 1 { 2usize } else { 1usize };

    let mut did_direct_out = false;
    match ptrs {
        LayerKvPtrs::Bf16 { k: kk, v: kvp } => {
            k.launch(
                "ergo_qk_norm_rope_kv_bf16",
                qkv_grid,
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.qkv_f32))
                    .v(dp(&layer.q_norm))
                    .v(dp(&layer.k_norm))
                    .v(dp(&model.inv_freq))
                    .v(dp(&s.row_pos))
                    .v(dp(&s.row_lane))
                    .v(dp(&s.q_f32))
                    .v(kk)
                    .v(kvp)
                    .v(rows as i32)
                    .v(rk.q_nh as i32)
                    .v(rk.kv_nh as i32)
                    .v(cap)
                    .v(sw)
                    .v(apply_rope)
                    .v(cfg.rms_norm_eps)
                    .v(lane_stride)
                    .v(kv_pos_ptr),
            )?;
            if use_gqa8_tc {
                let tc_grid = (rk.kv_nh as u32, rows.div_ceil(rows_per_cta) as u32, n_splits as u32);
                let out_ptr = if n_splits == 1 { did_direct_out = true; dp(&s.attn_out_bf16) } else { 0u64 };
                k.launch(
                    "ergo_attn_gqa8_tc_bf16",
                    tc_grid,
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(kk).v(0u64).v(0u64)
                        .v(kvp).v(0u64).v(0u64)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(out_ptr)
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(rows_per_cta as i32)
                        .v(scale)
                        .v(lane_stride)
                        .v(tmask_ptr),
                )?;
            } else {
                let dec_grid = (rk.q_nh as u32, rows as u32, n_splits as u32);
                k.launch(
                    "ergo_attn_dec_bf16",
                    dec_grid,
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(kk)
                        .v(kvp)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&model.q_to_kvh))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(scale)
                        .v(lane_stride),
                )?;
            }
        }
        LayerKvPtrs::Bf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => {
            k.launch(
                "ergo_qk_norm_rope_kv_bf12",
                qkv_grid,
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.qkv_f32))
                    .v(dp(&layer.q_norm))
                    .v(dp(&layer.k_norm))
                    .v(dp(&model.inv_freq))
                    .v(dp(&s.row_pos))
                    .v(dp(&s.row_lane))
                    .v(dp(&s.q_f32))
                    .v(k_sm)
                    .v(k_en)
                    .v(k_eb)
                    .v(v_sm)
                    .v(v_en)
                    .v(v_eb)
                    .v(rows as i32)
                    .v(rk.q_nh as i32)
                    .v(rk.kv_nh as i32)
                    .v(cap)
                    .v(sw)
                    .v(apply_rope)
                    .v(cfg.rms_norm_eps)
                    .v(lane_stride)
                    .v(kv_pos_ptr),
            )?;
            if use_gqa8_tc {
                let tc_grid = (rk.kv_nh as u32, rows.div_ceil(rows_per_cta) as u32, n_splits as u32);
                let out_ptr = if n_splits == 1 { did_direct_out = true; dp(&s.attn_out_bf16) } else { 0u64 };
                k.launch(
                    "ergo_attn_gqa8_tc_bf12",
                    tc_grid,
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(k_sm).v(k_en).v(k_eb)
                        .v(v_sm).v(v_en).v(v_eb)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(out_ptr)
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(rows_per_cta as i32)
                        .v(scale)
                        .v(lane_stride)
                        .v(tmask_ptr),
                )?;
            } else {
                let dec_grid = (rk.q_nh as u32, rows as u32, n_splits as u32);
                k.launch(
                    "ergo_attn_dec_bf12",
                    dec_grid,
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(k_sm)
                        .v(k_en)
                        .v(k_eb)
                        .v(v_sm)
                        .v(v_en)
                        .v(v_eb)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&model.q_to_kvh))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(scale)
                        .v(lane_stride),
                )?;
            }
        }
        LayerKvPtrs::Fp8 { k_q, k_s, v_q, v_s } => {
            k.launch(
                "ergo_qk_norm_rope_kv_fp8",
                qkv_grid,
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.qkv_f32))
                    .v(dp(&layer.q_norm))
                    .v(dp(&layer.k_norm))
                    .v(dp(&model.inv_freq))
                    .v(dp(&s.row_pos))
                    .v(dp(&s.row_lane))
                    .v(dp(&s.q_f32))
                    .v(k_q)
                    .v(k_s)
                    .v(v_q)
                    .v(v_s)
                    .v(rows as i32)
                    .v(rk.q_nh as i32)
                    .v(rk.kv_nh as i32)
                    .v(cap)
                    .v(sw)
                    .v(apply_rope)
                    .v(cfg.rms_norm_eps)
                    .v(lane_stride)
                    .v(kv_pos_ptr),
            )?;
            if use_gqa8_tc {
                let tc_grid = (rk.kv_nh as u32, rows.div_ceil(rows_per_cta) as u32, n_splits as u32);
                let out_ptr = if n_splits == 1 { did_direct_out = true; dp(&s.attn_out_bf16) } else { 0u64 };
                k.launch(
                    "ergo_attn_gqa8_tc_fp8",
                    tc_grid,
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(k_q).v(k_s).v(0u64)
                        .v(v_q).v(v_s).v(0u64)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(out_ptr)
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(rows_per_cta as i32)
                        .v(scale)
                        .v(lane_stride)
                        .v(tmask_ptr),
                )?;
            } else {
                let dec_grid = (rk.q_nh as u32, rows as u32, n_splits as u32);
                k.launch(
                    "ergo_attn_dec_fp8",
                    dec_grid,
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.q_f32))
                        .v(k_q)
                        .v(k_s)
                        .v(v_q)
                        .v(v_s)
                        .v(dp(&s.row_pos))
                        .v(dp(&s.row_lane))
                        .v(dp(&model.q_to_kvh))
                        .v(dp(&s.attn_part_o))
                        .v(dp(&s.attn_part_lse))
                        .v(rows as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(cap)
                        .v(sw)
                        .v(n_splits as i32)
                        .v(scale)
                        .v(lane_stride),
                )?;
            }
        }
        LayerKvPtrs::SealKv {
            is_k2v2,
            k_sink,
            v_sink,
            k_tail,
            v_tail,
            sealed_buf,
            seal_end_dev,
            seal_lut_f16,
            max_blocks,
        } => {
            ensure!(
                use_gqa8_tc,
                "SealKV decode/verify requires 8:1 GQA Tensor Core layout (q_nh={} kv_nh={})",
                rk.q_nh,
                rk.kv_nh
            );
            k.launch(
                "ergo_qk_norm_rope_kv_sealkv",
                qkv_grid,
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.qkv_f32))
                    .v(dp(&layer.q_norm))
                    .v(dp(&layer.k_norm))
                    .v(dp(&model.inv_freq))
                    .v(dp(&s.row_pos))
                    .v(dp(&s.row_lane))
                    .v(dp(&s.q_f32))
                    .v(k_sink)
                    .v(v_sink)
                    .v(k_tail)
                    .v(v_tail)
                    .v(rows as i32)
                    .v(rk.q_nh as i32)
                    .v(rk.kv_nh as i32)
                    .v(apply_rope)
                    .v(cfg.rms_norm_eps)
                    .v(kv_pos_ptr),
            )?;
            let tc_grid = (rk.kv_nh as u32, rows.div_ceil(rows_per_cta) as u32, n_splits as u32);
            let out_ptr = if n_splits == 1 {
                did_direct_out = true;
                dp(&s.attn_out_bf16)
            } else {
                0u64
            };
            let kname = if is_k2v2 {
                "ergo_attn_gqa8_tc_sealkv_k2v2"
            } else {
                "ergo_attn_gqa8_tc_sealkv_k4v2"
            };
            k.launch(
                kname,
                tc_grid,
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.q_f32))
                    .v(k_sink)
                    .v(v_sink)
                    .v(k_tail)
                    .v(v_tail)
                    .v(sealed_buf)
                    .v(seal_end_dev)
                    .v(seal_lut_f16)
                    .v(dp(&s.row_pos))
                    .v(dp(&s.row_lane))
                    .v(dp(&s.attn_part_o))
                    .v(dp(&s.attn_part_lse))
                    .v(out_ptr)
                    .v(rows as i32)
                    .v(rk.q_nh as i32)
                    .v(rk.kv_nh as i32)
                    .v(max_blocks as i32)
                    .v(n_splits as i32)
                    .v(rows_per_cta as i32)
                    .v(scale)
                    .v(tmask_ptr),
            )?;
        }
    }

    if !did_direct_out {
        let combine_kname = if matches!(ptrs, LayerKvPtrs::SealKv { .. }) {
            "ergo_attn_combine_sealkv"
        } else {
            "ergo_attn_combine"
        };
        k.launch(
            combine_kname,
            (rk.q_nh as u32, rows as u32, 1),
            (32, 1, 1),
            0,
            KArgs::new()
                .v(dp(&s.attn_part_o))
                .v(dp(&s.attn_part_lse))
                .v(dp(&s.attn_out_bf16))
                .v(rows as i32)
                .v(rk.q_nh as i32)
                .v(n_splits as i32),
        )?;
    }

    launch_dense_on(k, st, &layer.wo, dp(&s.attn_out_bf16), dp(&s.branch_f32), cfg.hidden_size, rows, false, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
    if xport.world > 1 {
        xport.all_reduce(&k.dev, st, dp(&s.branch_f32), rows * cfg.hidden_size)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_prefill_chunk(
    k: &ErgoKernels,
    model: &ErgoModelDev,
    kv: &ErgoKvPool,
    s: &ErgoScratch,
    xport: &ErgoXport,
    opts: &ErgoOptions,
    tap_layers: &[usize],
    capture_taps: bool,
    rows: usize,
) -> Result<()> {
    let cfg = &model.cfg;
    let rk = &model.rank;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let st = k.stream.get();
    let use_sp = rk.ulysses_on && xport.sp_ready() && rows >= opts.ulysses_min_tokens && xport.world > 1;
    let shared_ptr = dp(&s.branch_f32) + (rows * h * 4) as u64;
    let sp_blocks: Vec<(usize, usize)> = if use_sp {
        rk.sp_seq_blocks(rows)
            .into_iter()
            .map(|(r0, m)| (r0, r0 + m))
            .collect()
    } else {
        Vec::new()
    };
    let bf16_spans: Vec<(usize, usize)> = if use_sp {
        sp_blocks
            .iter()
            .map(|&(a, b)| (a * h * 2, (b - a) * h * 2))
            .collect()
    } else {
        Vec::new()
    };
    let (sp_r0, sp_r1) = if use_sp { sp_blocks[rk.rank] } else { (0, rows) };
    let sp_m = sp_r1 - sp_r0;

    k.launch(
        "ergo_embed_f32",
        (rows as u32, h.div_ceil(256) as u32, 1),
        (256, 1, 1),
        0,
        KArgs::new()
            .v(dp(&model.tok_embeddings))
            .v(dp(&s.tok_ids))
            .v(dp(&s.residual))
            .v(0u64)
            .v(rows as i32)
            .v(h as i32)
            .v(rk.v0 as i32)
            .v(rk.vn as i32),
    )?;
    if use_sp {
        // OOB-1 Stage 2: ReduceScatter embeddings into sequence-sharded `s.residual[sp_r0..sp_r1]`
        // and keep `s.residual` sequence-sharded across all 64 layers!
        xport.reduce_scatter_f32(&k.dev, st, dp(&s.residual), h, &sp_blocks)?;
        if sp_m > 0 {
            k.launch(
                "ergo_rmsnorm_f32_to_bf16",
                (sp_m as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.residual) + (sp_r0 * h * 4) as u64)
                    .v(dp(&model.layers[0].attention_norm))
                    .v(dp(&s.x_norm_bf16) + (sp_r0 * h * 2) as u64)
                    .v(sp_m as i32)
                    .v(h as i32)
                    .v(eps),
            )?;
        }
        xport.all_gather_bytes(&k.dev, st, dp(&s.x_norm_bf16), &bf16_spans)?;
    } else {
        if xport.world > 1 {
            xport.all_reduce(&k.dev, st, dp(&s.residual), rows * h)?;
        }
        k.launch(
            "ergo_rmsnorm_f32_to_bf16",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&s.residual))
                .v(dp(&model.layers[0].attention_norm))
                .v(dp(&s.x_norm_bf16))
                .v(rows as i32)
                .v(h as i32)
                .v(eps),
        )?;
    }

    for (l, layer) in model.layers.iter().enumerate() {
        let lkv = &kv.layers[l];
        let apply_rope = i32::from(!layer.is_global);
        let sw = lkv.sliding_window as i32;
        let cap = lkv.kv_cap as i32;
        let scale = cfg.attn_scale(l);
        let (ptrs, lane_stride) = lkv.ptrs_and_stride();

        launch_dense_on(k, st, &layer.wqkv, dp(&s.x_norm_bf16), dp(&s.qkv_f32), rk.qkv_dim(), rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
        let attn_step = if !layer.is_global && sw > 0 { (sw as usize).max(1) } else { rows.max(1) };
        let mut a_off = 0usize;
        while a_off < rows {
            let a_sub = (rows - a_off).min(attn_step);
            let qkv_sub = dp(&s.qkv_f32) + (a_off * rk.qkv_dim() * 4) as u64;
            let pos_sub = dp(&s.row_pos) + (a_off * 4) as u64;
            let lane_sub = dp(&s.row_lane) + (a_off * 4) as u64;
            let q_sub = dp(&s.q_f32) + (a_off * rk.q_dim() * 4) as u64;
            let out_sub = dp(&s.attn_out_bf16) + (a_off * rk.q_dim() * 2) as u64;
            let qkv_grid = ((rk.q_nh + 2 * rk.kv_nh) as u32, a_sub as u32, 1);
            let fa2_grid = (rk.q_nh as u32, a_sub.div_ceil(16) as u32, 1);
            let use_fa2_tc = a_sub >= 8 && rk.kv_nh > 0 && rk.q_nh % rk.kv_nh == 0;
            let pf_grid = (rk.q_nh as u32, a_sub as u32, 1);
            match ptrs {
                LayerKvPtrs::Bf16 { k: kk, v: kvv } => {
                    k.launch(
                        "ergo_qk_norm_rope_kv_bf16", qkv_grid, (64, 1, 1), 0,
                        KArgs::new()
                            .v(qkv_sub).v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&model.inv_freq))
                            .v(pos_sub).v(lane_sub).v(q_sub).v(kk).v(kvv)
                            .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(apply_rope).v(eps).v(lane_stride).v(0u64),
                    )?;
                    if use_fa2_tc {
                        k.launch(
                            "ergo_attn_fa2_tc_bf16", fa2_grid, (128, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(kk).v(0u64).v(0u64).v(kvv).v(0u64).v(0u64)
                                .v(pos_sub).v(lane_sub).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    } else {
                        k.launch(
                            "ergo_attn_prefill_bf16", pf_grid, (32, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(kk).v(kvv).v(pos_sub).v(lane_sub)
                                .v(dp(&model.q_to_kvh)).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    }
                }
                LayerKvPtrs::Bf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => {
                    k.launch(
                        "ergo_qk_norm_rope_kv_bf12", qkv_grid, (64, 1, 1), 0,
                        KArgs::new()
                            .v(qkv_sub).v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&model.inv_freq))
                            .v(pos_sub).v(lane_sub).v(q_sub)
                            .v(k_sm).v(k_en).v(k_eb).v(v_sm).v(v_en).v(v_eb)
                            .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(apply_rope).v(eps).v(lane_stride).v(0u64),
                    )?;
                    if use_fa2_tc {
                        k.launch(
                            "ergo_attn_fa2_tc_bf12", fa2_grid, (128, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(k_sm).v(k_en).v(k_eb).v(v_sm).v(v_en).v(v_eb)
                                .v(pos_sub).v(lane_sub).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    } else {
                        k.launch(
                            "ergo_attn_prefill_bf12", pf_grid, (32, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(k_sm).v(k_en).v(k_eb).v(v_sm).v(v_en).v(v_eb)
                                .v(pos_sub).v(lane_sub).v(dp(&model.q_to_kvh)).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    }
                }
                LayerKvPtrs::Fp8 { k_q, k_s, v_q, v_s } => {
                    k.launch(
                        "ergo_qk_norm_rope_kv_fp8", qkv_grid, (64, 1, 1), 0,
                        KArgs::new()
                            .v(qkv_sub).v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&model.inv_freq))
                            .v(pos_sub).v(lane_sub).v(q_sub)
                            .v(k_q).v(k_s).v(v_q).v(v_s)
                            .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(apply_rope).v(eps).v(lane_stride).v(0u64),
                    )?;
                    if use_fa2_tc {
                        k.launch(
                            "ergo_attn_fa2_tc_fp8", fa2_grid, (128, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(k_q).v(k_s).v(0u64).v(v_q).v(v_s).v(0u64)
                                .v(pos_sub).v(lane_sub).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    } else {
                        k.launch(
                            "ergo_attn_prefill_fp8", pf_grid, (32, 1, 1), 0,
                            KArgs::new()
                                .v(q_sub).v(k_q).v(k_s).v(v_q).v(v_s)
                                .v(pos_sub).v(lane_sub).v(dp(&model.q_to_kvh)).v(out_sub)
                                .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(cap).v(sw).v(scale).v(lane_stride),
                        )?;
                    }
                }
                LayerKvPtrs::SealKv {
                    is_k2v2,
                    k_sink,
                    v_sink,
                    k_tail,
                    v_tail,
                    sealed_buf,
                    seal_end_dev,
                    seal_lut_f16,
                    max_blocks,
                } => {
                    ensure!(
                        rk.kv_nh > 0 && rk.q_nh % rk.kv_nh == 0,
                        "SealKV prefill requires GQA head divisibility (q_nh={} kv_nh={})",
                        rk.q_nh,
                        rk.kv_nh
                    );
                    k.launch(
                        "ergo_qk_norm_rope_kv_sealkv", qkv_grid, (64, 1, 1), 0,
                        KArgs::new()
                            .v(qkv_sub).v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&model.inv_freq))
                            .v(pos_sub).v(lane_sub).v(q_sub)
                            .v(k_sink).v(v_sink).v(k_tail).v(v_tail)
                            .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(apply_rope).v(eps).v(0u64),
                    )?;
                    let kname = if is_k2v2 {
                        "ergo_attn_fa2_tc_sealkv_k2v2"
                    } else {
                        "ergo_attn_fa2_tc_sealkv_k4v2"
                    };
                    k.launch(
                        kname, fa2_grid, (128, 1, 1), 0,
                        KArgs::new()
                            .v(q_sub).v(k_sink).v(v_sink).v(k_tail).v(v_tail)
                            .v(sealed_buf).v(seal_end_dev).v(seal_lut_f16)
                            .v(pos_sub).v(lane_sub).v(out_sub)
                            .v(a_sub as i32).v(rk.q_nh as i32).v(rk.kv_nh as i32).v(max_blocks as i32).v(scale),
                    )?;
                }
            }
            a_off += a_sub;
        }

        launch_dense_on(k, st, &layer.wo, dp(&s.attn_out_bf16), dp(&s.branch_f32), h, rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
        if xport.world > 1 {
            if use_sp {
                xport.reduce_scatter_f32(&k.dev, st, dp(&s.branch_f32), h, &sp_blocks)?;
                if sp_m > 0 {
                    k.launch(
                        "ergo_post_norm_res_pre_norm",
                        (sp_m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&s.branch_f32) + (sp_r0 * h * 4) as u64)
                            .v(dp(&s.residual) + (sp_r0 * h * 4) as u64)
                            .v(dp(&layer.post_attention_norm))
                            .v(dp(&layer.post_attn_b))
                            .v(dp(&layer.post_attn_r))
                            .v(dp(&layer.ffn_norm))
                            .v(dp(&s.x_norm_bf16) + (sp_r0 * h * 2) as u64)
                            .v(0u64).v(0i32).v(0i32)
                            .v(sp_m as i32).v(h as i32).v(eps)
                            .v(0u64).v(0u64).v(0i32).v(0i32)
                            .v(0u64).v(0u64),
                    )?;
                }
                // `s.residual` stays sequence-sharded across all 64 layers (eliminating 64 FP32 AllGathers!)
                xport.all_gather_bytes(&k.dev, st, dp(&s.x_norm_bf16), &bf16_spans)?;
            } else {
                xport.all_reduce(&k.dev, st, dp(&s.branch_f32), rows * h)?;
                k.launch(
                    "ergo_post_norm_res_pre_norm",
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.branch_f32))
                        .v(dp(&s.residual))
                        .v(dp(&layer.post_attention_norm))
                        .v(dp(&layer.post_attn_b))
                        .v(dp(&layer.post_attn_r))
                        .v(dp(&layer.ffn_norm))
                        .v(dp(&s.x_norm_bf16))
                        .v(0u64).v(0i32).v(0i32)
                        .v(rows as i32).v(h as i32).v(eps)
                        .v(0u64).v(0u64).v(0i32).v(0i32)
                        .v(0u64).v(0u64),
                )?;
            }
        } else {
            k.launch(
                "ergo_post_norm_res_pre_norm",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.branch_f32))
                    .v(dp(&s.residual))
                    .v(dp(&layer.post_attention_norm))
                    .v(dp(&layer.post_attn_b))
                    .v(dp(&layer.post_attn_r))
                    .v(dp(&layer.ffn_norm))
                    .v(dp(&s.x_norm_bf16))
                    .v(0u64).v(0i32).v(0i32)
                    .v(rows as i32).v(h as i32).v(eps)
                    .v(0u64).v(0u64).v(0i32).v(0i32)
                    .v(0u64).v(0u64),
            )?;
        }

        let mut pf_shared_ptr = 0u64;
        let mut pf_shared_norm_ptr = 0u64;

        match &layer.ffn {
            ErgoFfnDev::Dense { up, down } => {
                launch_dense_on_epilogue(k, st, up, dp(&s.x_norm_bf16), dp(&s.ffn_mid_bf16), rk.dense_cn, rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32), true)?;
                launch_dense_on(k, st, down, dp(&s.ffn_mid_bf16), dp(&s.branch_f32), h, rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
                if xport.world > 1 {
                    if use_sp {
                        xport.reduce_scatter_f32(&k.dev, st, dp(&s.branch_f32), h, &sp_blocks)?;
                    } else {
                        xport.all_reduce(&k.dev, st, dp(&s.branch_f32), rows * h)?;
                    }
                }
            }
            ErgoFfnDev::Moe {
                gate_t,
                router_bias,
                experts,
                expert_norm,
                shared_up,
                shared_down,
                shared_norm,
            } => {
                let e_cnt = cfg.num_experts;
                let top_k = cfg.num_experts_per_tok;
                let lds_h = (h / 32).next_multiple_of(4);
                let n_tot_local = model.moe_n_total_local();
                let (slot_p, own_p, mir_p, rls_p, norm_ids_base, norm_e0, norm_nloc) = match &model.ep_mirror {
                    Some(ep) => (
                        dp(&ep.slot_of_e),
                        dp(&ep.owner_of_e),
                        dp(&ep.mirror_of_e),
                        dp(&s.route_local_slot),
                        dp(&s.route_local_slot),
                        0i32,
                        ep.n_total_local as i32,
                    ),
                    None => (
                        0u64,
                        0u64,
                        0u64,
                        0u64,
                        dp(&s.route_ids),
                        rk.e_first as i32,
                        rk.n_local_experts as i32,
                    ),
                };

                let mut r_off = 0usize;
                while r_off < rows {
                    // Single full-chunk wide MoE pass (`sub = rows`, abolishing the 8x `sub = 64` sweep!)
                    let sub = rows - r_off;
                    let n_routes = sub * top_k;
                    let x_sub = dp(&s.x_norm_bf16) + (r_off * h * 2) as u64;
                    let out_sub = dp(&s.branch_f32) + (r_off * h * 4) as u64;

                    k.launch(
                        "ergo_router_proj_f32",
                        (e_cnt.div_ceil(8) as u32, sub.div_ceil(8) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new().v(x_sub).v(dp(gate_t)).v(dp(&s.router_logits)).v(sub as i32).v(e_cnt as i32).v(h as i32),
                    )?;
                    k.launch(
                        "ergo_router_sigmoid_topk",
                        (sub as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&s.router_logits)).v(dp(router_bias)).v(dp(&s.route_ids)).v(dp(&s.route_w))
                            .v(sub as i32).v(e_cnt as i32).v(top_k as i32).v(cfg.moe_routed_scaling_factor).v(opts.tail_skip_ratio),
                    )?;

                    let max_tiles = (n_routes / 64 + n_tot_local + 8) as i32;
                    let plan_args = ErgoMxPlanWArgs {
                        ids: dp(&s.route_ids),
                        cnt: dp(&s.plan_cnt),
                        off: dp(&s.plan_off),
                        list: dp(&s.plan_list),
                        tile_e: dp(&s.plan_tile_e),
                        tile_s: dp(&s.plan_tile_s),
                        n_tiles: dp(&s.plan_n_tiles),
                        slot_of_e: slot_p,
                        owner_of_e: own_p,
                        mirror_of_e: mir_p,
                        route_local_slot: rls_p,
                        rows: sub as i32,
                        top_k: top_k as i32,
                        e_first: rk.e_first as i32,
                        n_local: norm_nloc,
                        max_tiles,
                        tt: 64,
                        my_rank: rk.rank as i32,
                        world: rk.world as i32,
                    };
                    k.launch("ergo_mx_plan_w", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(plan_args))?;

                    match experts {
                        ErgoMoeWeightsDev::Mxfp4 { up_mx1, down_mx1, geom } => {
                            let lds_m = (geom.ns / 32).next_multiple_of(4);
                            k.launch(
                                "ergo_mx_act_quant_p",
                                ((sub * (h / 32)).div_ceil(8) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(x_sub).v(h as i32).v(sub as i32).v(h as i32)
                                    .v(dp(&s.x_mx_q)).v(h as i32).v(dp(&s.x_mx_s)).v(lds_h as i32),
                            )?;
                            let up_w = ErgoMxWideArgs {
                                w: dp(up_mx1),
                                e_stride: geom.up_bytes() as u64,
                                mt_stride: geom.up_mtile() as u64,
                                aq: dp(&s.x_mx_q),
                                as_: dp(&s.x_mx_s),
                                list: dp(&s.plan_list),
                                off: dp(&s.plan_off),
                                tile_e: dp(&s.plan_tile_e),
                                tile_s: dp(&s.plan_tile_s),
                                n_tiles: dp(&s.plan_n_tiles),
                                hq: dp(&s.moe_hq),
                                hs: dp(&s.moe_hs),
                                route_out: dp(&s.route_out_f32),
                                top_k: top_k as i32,
                                nkb: geom.nkb_up() as i32,
                                slice: geom.ns as i32,
                                dim: h as i32,
                                lda: h as i32,
                                ldas: lds_h as i32,
                                ldh: geom.ns as i32,
                                ldhs: lds_m as i32,
                            };
                            k.launch("ergo_mx_up_w", (max_tiles as u32, (geom.ns / 32) as u32, 1), (64, 1, 1), 0, KArgs::new().v(up_w))?;

                            let dn_w = ErgoMxWideArgs {
                                w: dp(down_mx1),
                                e_stride: geom.down_bytes() as u64,
                                mt_stride: geom.down_mtile() as u64,
                                aq: dp(&s.moe_hq),
                                as_: dp(&s.moe_hs),
                                list: dp(&s.plan_list),
                                off: dp(&s.plan_off),
                                tile_e: dp(&s.plan_tile_e),
                                tile_s: dp(&s.plan_tile_s),
                                n_tiles: dp(&s.plan_n_tiles),
                                hq: dp(&s.moe_hq),
                                hs: dp(&s.moe_hs),
                                route_out: dp(&s.route_out_f32),
                                top_k: top_k as i32,
                                nkb: geom.nkb_down() as i32,
                                slice: geom.ns as i32,
                                dim: h as i32,
                                lda: geom.ns as i32,
                                ldas: lds_m as i32,
                                ldh: geom.ns as i32,
                                ldhs: lds_m as i32,
                            };
                            k.launch("ergo_mx_down_w", (max_tiles as u32, h.div_ceil(64) as u32, 1), (128, 1, 1), 0, KArgs::new().v(dn_w))?;
                        }
                        ErgoMoeWeightsDev::Tfq5 {
                            up_w,
                            down_w,
                            up_scales,
                            down_scales,
                            up_su,
                            up_sv,
                            down_su,
                            down_sv,
                            up_w_stride,
                            dn_w_stride,
                            up_rate_x2,
                            down_rate_x2,
                            moe_ns,
                        } => {
                            let tables = model
                                .tfq5_tables
                                .as_ref()
                                .expect("ErgoMoeWeightsDev::Tfq5 requires model.tfq5_tables");
                            let use_fp8 = opts.tfq5_prefill == ErgoTfq5Prefill::Fp8;
                            let lut_ptr = if use_fp8 { dp(&tables.lut_e4m3) } else { dp(&tables.lut_fp16) };
                            let up_args = ErgoTfq5WideArgs {
                                w: dp(up_w),
                                scales: dp(up_scales),
                                su: dp(up_su),
                                sv: dp(up_sv),
                                next_su: dp(down_su),
                                lut: lut_ptr,
                                inp: x_sub,
                                inp_scale: 0u64,
                                list: dp(&s.plan_list),
                                off: dp(&s.plan_off),
                                tile_e: dp(&s.plan_tile_e),
                                tile_s: dp(&s.plan_tile_s),
                                n_tiles: dp(&s.plan_n_tiles),
                                out: dp(&s.moe_hq),
                                out_scale: dp(&s.moe_hs),
                                w_stride: *up_w_stride,
                                top_k: top_k as i32,
                                n_out: *moe_ns as i32,
                                k_in: h as i32,
                                rate_x2: *up_rate_x2 as i32,
                            };
                            k.launch(
                                if use_fp8 { "ergo_tfq5_up_w_fp8" } else { "ergo_tfq5_up_w_fp16" },
                                (max_tiles as u32, (*moe_ns / 128) as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new().v(up_args),
                            )?;

                            let dn_args = ErgoTfq5WideArgs {
                                w: dp(down_w),
                                scales: dp(down_scales),
                                su: 0u64,
                                sv: dp(down_sv),
                                next_su: 0u64,
                                lut: lut_ptr,
                                inp: dp(&s.moe_hq),
                                inp_scale: dp(&s.moe_hs),
                                list: dp(&s.plan_list),
                                off: dp(&s.plan_off),
                                tile_e: dp(&s.plan_tile_e),
                                tile_s: dp(&s.plan_tile_s),
                                n_tiles: dp(&s.plan_n_tiles),
                                out: dp(&s.route_out_f32),
                                out_scale: 0u64,
                                w_stride: *dn_w_stride,
                                top_k: top_k as i32,
                                n_out: h as i32,
                                k_in: *moe_ns as i32,
                                rate_x2: *down_rate_x2 as i32,
                            };
                            k.launch(
                                if use_fp8 { "ergo_tfq5_down_w_fp8" } else { "ergo_tfq5_down_w_fp16" },
                                (max_tiles as u32, (h / 128) as u32, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new().v(dn_args),
                            )?;
                        }
                    }

                    // Lever 3B: In InnerTp prefill with SP ready & sub >= world, ReduceScatter token-aligned
                    // routes -> Wx-sharded local expert norm & combine -> 8x smaller AllGather (3.2x less RDMA!).
                    if rk.layout == ErgoMoeLayout::InnerTp
                        && xport.world > 1
                        && xport.sp_ready()
                        && sub >= xport.world
                    {
                        let tok_blocks = rk.sp_seq_blocks(sub);
                        let rt_blocks: Vec<(usize, usize)> = tok_blocks
                            .iter()
                            .map(|&(t0, m)| (t0 * top_k, (t0 + m) * top_k))
                            .collect();
                        xport.reduce_scatter_f32(&k.dev, st, dp(&s.route_out_f32), h, &rt_blocks)?;
                        let (my_t0, my_m) = tok_blocks[rk.rank];
                        let my_r0 = my_t0 * top_k;
                        let my_nr = my_m * top_k;
                        if my_nr > 0 {
                            k.launch(
                                "ergo_expert_norm_combine_fused",
                                (my_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                KArgs::new()
                                    .v(dp(&s.route_out_f32) + (my_r0 * h * 4) as u64)
                                    .v(dp(expert_norm))
                                    .v(dp(&s.route_ids) + (my_r0 * 4) as u64)
                                    .v(dp(&s.route_w) + (my_r0 * 4) as u64)
                                    .v(out_sub + (my_t0 * h * 4) as u64)
                                    .v(my_m as i32)
                                    .v(top_k as i32)
                                    .v(h as i32)
                                    .v(rk.e_first as i32)
                                    .v(rk.n_local_experts as i32)
                                    .v(eps),
                            )?;
                        }
                        if !use_sp || r_off != 0 || sub != rows {
                            let ag_spans: Vec<(usize, usize)> = tok_blocks
                                .iter()
                                .map(|&(t0, m)| (t0 * h * 4, m * h * 4))
                                .collect();
                            xport.all_gather_bytes(&k.dev, st, out_sub, &ag_spans)?;
                        }
                    } else {
                        if rk.layout == ErgoMoeLayout::InnerTp && xport.world > 1 {
                            xport.all_reduce(&k.dev, st, dp(&s.route_out_f32), n_routes * h)?;
                        }
                        k.launch(
                            "ergo_expert_norm_combine_fused",
                            (sub as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new()
                                .v(dp(&s.route_out_f32))
                                .v(dp(expert_norm))
                                .v(norm_ids_base)
                                .v(dp(&s.route_w))
                                .v(out_sub)
                                .v(sub as i32)
                                .v(top_k as i32)
                                .v(h as i32)
                                .v(norm_e0)
                                .v(norm_nloc)
                                .v(eps),
                        )?;
                    }
                    r_off += sub;
                }

                launch_dense_on_epilogue(k, st, shared_up, dp(&s.x_norm_bf16), dp(&s.ffn_mid_bf16), rk.shared_cn, rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32), true)?;
                launch_dense_on(k, st, shared_down, dp(&s.ffn_mid_bf16), shared_ptr, h, rows, true, dp(&s.x_mx_q), dp(&s.x_mx_s), dp(&s.dense_sk_f32))?;
                if xport.world > 1 {
                    if use_sp {
                        if rk.layout == ErgoMoeLayout::Ep {
                            xport.reduce_scatter_f32(&k.dev, st, dp(&s.branch_f32), h, &sp_blocks)?;
                        }
                        xport.reduce_scatter_f32(&k.dev, st, shared_ptr, h, &sp_blocks)?;
                    } else if rk.layout == ErgoMoeLayout::Ep {
                        xport.all_reduce(&k.dev, st, dp(&s.branch_f32), 2 * rows * h)?;
                    } else {
                        xport.all_reduce(&k.dev, st, shared_ptr, rows * h)?;
                    }
                }
                pf_shared_ptr = shared_ptr;
                pf_shared_norm_ptr = dp(shared_norm);
            }
        }

        let next_norm_ptr = if l + 1 < model.layers.len() {
            dp(&model.layers[l + 1].attention_norm)
        } else {
            dp(&model.norm)
        };
        let tap_slot = if capture_taps {
            tap_layers.iter().position(|&tl| tl == l)
        } else {
            None
        };
        let (tap_ptr, tap_off, tap_ld) = match tap_slot {
            Some(slot) => (dp(&s.dspark_taps), (slot * h) as i32, (tap_layers.len() * h) as i32),
            None => (0u64, 0i32, 0i32),
        };
        if use_sp {
            if sp_m > 0 {
                let tap_loc = if tap_ptr != 0 {
                    tap_ptr + (sp_r0 * (tap_ld as usize) * 2) as u64
                } else {
                    0u64
                };
                let sh_loc = if pf_shared_ptr != 0 {
                    pf_shared_ptr + (sp_r0 * h * 4) as u64
                } else {
                    0u64
                };
                k.launch(
                    "ergo_post_norm_res_pre_norm",
                    (sp_m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&s.branch_f32) + (sp_r0 * h * 4) as u64)
                        .v(dp(&s.residual) + (sp_r0 * h * 4) as u64)
                        .v(dp(&layer.post_ffn_norm))
                        .v(dp(&layer.post_ffn_b))
                        .v(dp(&layer.post_ffn_r))
                        .v(next_norm_ptr)
                        .v(dp(&s.x_norm_bf16) + (sp_r0 * h * 2) as u64)
                        .v(tap_loc).v(tap_off).v(tap_ld)
                        .v(sp_m as i32).v(h as i32).v(eps)
                        .v(0u64).v(0u64).v(0i32).v(0i32)
                        .v(sh_loc).v(pf_shared_norm_ptr),
                )?;
            }
            xport.all_gather_bytes(&k.dev, st, dp(&s.x_norm_bf16), &bf16_spans)?;
        } else {
            k.launch(
                "ergo_post_norm_res_pre_norm",
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&s.branch_f32))
                    .v(dp(&s.residual))
                    .v(dp(&layer.post_ffn_norm))
                    .v(dp(&layer.post_ffn_b))
                    .v(dp(&layer.post_ffn_r))
                    .v(next_norm_ptr)
                    .v(dp(&s.x_norm_bf16))
                    .v(tap_ptr).v(tap_off).v(tap_ld)
                    .v(rows as i32).v(h as i32).v(eps)
                    .v(0u64).v(0u64).v(0i32).v(0i32)
                    .v(pf_shared_ptr).v(pf_shared_norm_ptr),
            )?;
        }
    }
    if use_sp && capture_taps && !tap_layers.is_empty() {
        let tap_row_b = tap_layers.len() * h * 2;
        let tap_spans: Vec<(usize, usize)> = sp_blocks
            .iter()
            .map(|&(a, b)| (a * tap_row_b, (b - a) * tap_row_b))
            .collect();
        xport.all_gather_bytes(&k.dev, st, dp(&s.dspark_taps), &tap_spans)?;
    }
    Ok(())
}
