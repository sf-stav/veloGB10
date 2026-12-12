//! `minicpm5::model::dwarp` — CUDA-graphed `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` GPU Drafter
//! supporting:
//!   - Single-lane `B=8` / `B=16` adaptive dual-block drafting + Carry-Over Draft Editing
//!   - Batched Multi-Lane `DWarp-v1` (`c = 1..32` parallel lanes, `c * B_lane <= 64`) in ONE pass!
//!   - Pass-2 Dual-Branch Pivot-Tree (`--minicpm5-draft-tree on`)
//!   - First-class `T > 0` (`temp`, `top_p`, `top_k`, `min_p`, OpenAI penalties) & `T == 0`
//!   - `4/6-MSE NVFP4` drafter backbone + `NVFP4` draft `lm_head` + 1-RTT Top-64 shortlist gather
//!   - Online SPMD confidence bias calibration + `suffix_draft` fallback when no drafter loaded!

use super::forward::launch_dense_gemm;
use crate::minicpm5::config::{MiniCpm5Options, MINICPM5_DWARP_MASK_ID, MINICPM5_MAX_LANES};
use crate::minicpm5::gpu::graph::{MiniCpm5GraphCache, MiniCpm5GraphKey, GRAPH_CAP};
use crate::minicpm5::gpu::weights::MiniCpm5DwarpDev;
use crate::minicpm5::gpu::{KArgs, MiniCpm5Kernels};
use crate::minicpm5::tp::xport::MiniCpm5Xport;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const DWARP_RING_CAP: usize = 4096;
pub const DWARP_MAX_BATCH_ROWS: usize = 64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DwarpLaneReq {
    pub lane_id: usize,
    pub anchor_tok: u32,
    pub anchor_pos: usize,
    pub block_len: usize,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub rep_pen: f32,
    pub freq_pen: f32,
    pub pres_pen: f32,
    pub rng_seed: u64,
    /// Optional Carry-Over Edit tokens (len == block_len, `u32::MAX` for unedited slots).
    #[serde(default)]
    pub edit_toks: Vec<u32>,
    /// Optional Pass-2 Pivot-Tree committed prefix tokens (`u32::MAX` for un-committed slots).
    #[serde(default)]
    pub commit_toks: Vec<u32>,
    /// Optional intra-block attention bitmask (`0xFFFF` for chain).
    #[serde(default)]
    pub intra_mask: Vec<u16>,
    /// Optional custom logical positions (defaults to `anchor_pos + 0..block_len`).
    #[serde(default)]
    pub custom_pos: Vec<i32>,
    /// Optional custom depth indices (defaults to `0..block_len`).
    #[serde(default)]
    pub custom_depths: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct DwarpLaneOut {
    pub lane_id: usize,
    pub drafts: Vec<u32>,
    pub confs: Vec<f32>,
    /// Exact `T > 0` sparse proposal distributions `Vec<(gid, prob)>` for exact Leviathan verify!
    pub sparse_dists: Vec<Vec<(u32, f64)>>,
}

/// Optimal per-lane DWarp draft block width for `c` active parallel lanes (`c * B_lane <= 64`).
#[inline]
pub fn batched_dwarp_block_width(active_lanes: usize, user_override: usize, default_b: usize) -> usize {
    if active_lanes <= 1 {
        return if user_override > 0 { user_override.clamp(1, 16) } else { default_b.clamp(1, 16) };
    }
    let cap = (DWARP_MAX_BATCH_ROWS / active_lanes).clamp(1, 16);
    if user_override > 0 {
        user_override.min(cap)
    } else {
        cap.min(default_b)
    }
}

pub struct MiniCpm5DwarpGpu {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static MiniCpm5Kernels,
    pub weights: MiniCpm5DwarpDev,
    pub max_lanes: usize,
    pub top_s_loc: usize,
    pub graphs: MiniCpm5GraphCache,

    // Per-lane context KV rings: `[5 layers][max_lanes * DWARP_RING_CAP * nkv * 128]`
    ctx_k: Vec<CudaSlice<u16>>,
    ctx_v: Vec<CudaSlice<u16>>,
    pub lane_ctx_len_host: Vec<i32>,
    d_lane_ctx_len: CudaSlice<i32>,

    // Commit scratch (up to 512 taps per commit call)
    d_commit_pos: CudaSlice<i32>,
    d_commit_lane: CudaSlice<i32>,
    d_commit_taps_packed: CudaSlice<u16>,
    d_ctx_proj_f32: CudaSlice<f32>,
    d_ctx_proj_bf16: CudaSlice<u16>,
    d_ctx_kv_f32: CudaSlice<f32>,

    // Batched draft scratch (`total_rows <= 64`, `num_lanes <= 32`)
    d_row_tok: CudaSlice<i32>,
    d_row_depth: CudaSlice<i32>,
    d_row_pos: CudaSlice<i32>,
    d_row_lane: CudaSlice<i32>,
    d_intra_mask: CudaSlice<u16>,
    d_edit_tok: CudaSlice<i32>,
    d_edit_emb_bf16: CudaSlice<u16>,
    d_edit_proj_f32: CudaSlice<f32>,
    d_edit_mask: CudaSlice<f32>,
    d_commit_tok: CudaSlice<i32>,
    d_commit_mask: CudaSlice<f32>,

    d_phys_blk_r0: CudaSlice<i32>,
    d_phys_blk_len: CudaSlice<i32>,
    d_phys_temp: CudaSlice<f32>,
    d_phys_top_p: CudaSlice<f32>,
    d_lane_blk_r0: CudaSlice<i32>,
    d_lane_blk_len: CudaSlice<i32>,
    d_lane_anchor: CudaSlice<i32>,
    d_lane_inv_temp: CudaSlice<f32>,
    d_lane_top_k: CudaSlice<i32>,
    d_lane_top_p: CudaSlice<f32>,
    d_lane_min_p: CudaSlice<f32>,
    d_lane_rep: CudaSlice<f32>,
    d_lane_freq: CudaSlice<f32>,
    d_lane_pres: CudaSlice<f32>,
    d_lane_seed: CudaSlice<u64>,
    d_samp_h: CudaSlice<f32>,

    d_h_bf16: CudaSlice<u16>,
    d_xn_bf16: CudaSlice<u16>,
    d_qkv_f32: CudaSlice<f32>,
    d_q_f32: CudaSlice<f32>,
    d_blk_k: CudaSlice<u16>,
    d_blk_v: CudaSlice<u16>,
    d_attn_bf16: CudaSlice<u16>,
    d_delta_f32: CudaSlice<f32>,
    d_delta_bf16: CudaSlice<u16>,
    d_mlp_gu_f32: CudaSlice<f32>,
    d_mlp_act_bf16: CudaSlice<u16>,
    d_sk_partial: CudaSlice<f32>,
    d_sk_done: CudaSlice<u32>,

    // Draft lm_head + Top-S gather + CP Trilinear Markov + outputs
    d_logits: CudaSlice<f32>,
    d_cand_gather: CudaSlice<u64>, // [world][DWARP_MAX_BATCH_ROWS][top_s_loc] uint2
    d_dd: CudaSlice<f32>,
    d_pg: CudaSlice<f32>,
    d_conf_h: CudaSlice<f32>,
    d_out_drafts: CudaSlice<i32>,
    d_out_lens: CudaSlice<i32>,
    d_out_confs: CudaSlice<f32>,
    d_out_sparse: CudaSlice<u64>,
    d_out_sparse_cnt: CudaSlice<i32>,
    /// Full-vocab per-lane penalty histograms `[max_lanes, vocab_size]` so DWarp-v1 respects
    /// OpenAI `repetition_penalty` / `frequency_penalty` / `presence_penalty` on ALL TP=1..8!
    d_full_hist: CudaSlice<i32>,
    d_hist_toks: CudaSlice<i32>,
    vn_pad: usize,
    /// Online SPMD confidence calibration offset (updated identically on all ranks!).
    pub conf_bias_offset: f32,
}

impl MiniCpm5DwarpGpu {
    pub fn new(
        dev: &Arc<CudaDevice>,
        weights: MiniCpm5DwarpDev,
        max_lanes: usize,
        top_s_loc: usize,
        world: usize,
    ) -> Result<Self> {
        let kernels = MiniCpm5Kernels::get(dev)?;
        let h = weights.cfg.hidden_size;
        let hd = weights.cfg.head_dim;
        let nq = weights.rank.q_hn;
        let nkv = weights.rank.kv_hn;
        let inter = weights.rank.inter_n;
        let rank_m = weights.cfg.markov_rank;
        let vocab_size = weights.cfg.vocab_size;
        let max_commit = 512usize;
        let vn_pad = (weights.rank.vn + 3) & !3;
        let world = world.max(1);

        let mut ctx_k = Vec::with_capacity(weights.cfg.num_hidden_layers);
        let mut ctx_v = Vec::with_capacity(weights.cfg.num_hidden_layers);
        let ring_elems = max_lanes * DWARP_RING_CAP * nkv * hd;
        for _ in 0..weights.cfg.num_hidden_layers {
            ctx_k.push(dev.alloc_zeros(ring_elems)?);
            ctx_v.push(dev.alloc_zeros(ring_elems)?);
        }

        Ok(Self {
            dev: dev.clone(),
            kernels,
            weights,
            max_lanes,
            top_s_loc,
            graphs: MiniCpm5GraphCache::new(GRAPH_CAP),
            ctx_k,
            ctx_v,
            lane_ctx_len_host: vec![0i32; max_lanes],
            d_lane_ctx_len: dev.alloc_zeros(max_lanes)?,
            d_commit_pos: dev.alloc_zeros(max_commit)?,
            d_commit_lane: dev.alloc_zeros(max_commit)?,
            d_commit_taps_packed: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * 5 * h)?,
            d_ctx_proj_f32: dev.alloc_zeros(max_commit * h)?,
            d_ctx_proj_bf16: dev.alloc_zeros(max_commit * h)?,
            d_ctx_kv_f32: dev.alloc_zeros(max_commit * 2 * nkv * hd)?,
            d_row_tok: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_row_depth: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_row_pos: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_row_lane: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_intra_mask: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_edit_tok: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_edit_emb_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_edit_proj_f32: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_edit_mask: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_commit_tok: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_commit_mask: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_phys_blk_r0: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_phys_blk_len: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_phys_temp: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_phys_top_p: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_blk_r0: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_blk_len: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_anchor: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_inv_temp: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_top_k: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_top_p: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_min_p: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_rep: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_freq: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_pres: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_seed: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_samp_h: dev.alloc_zeros(MINICPM5_MAX_LANES * h)?,
            d_h_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_xn_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_qkv_f32: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * (nq + 2 * nkv) * hd)?,
            d_q_f32: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * nq * hd)?,
            d_blk_k: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * nkv * hd)?,
            d_blk_v: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * nkv * hd)?,
            d_attn_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * nq * hd)?,
            d_delta_f32: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_delta_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * h)?,
            d_mlp_gu_f32: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * 2 * inter)?,
            d_mlp_act_bf16: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * inter)?,
            d_sk_partial: dev.alloc_zeros(128 * 8 * 256)?,
            d_sk_done: dev.alloc_zeros(128)?,
            d_logits: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * vn_pad)?,
            d_cand_gather: dev.alloc_zeros(world * DWARP_MAX_BATCH_ROWS * top_s_loc)?,
            d_dd: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS * rank_m)?,
            d_pg: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_conf_h: dev.alloc_zeros(DWARP_MAX_BATCH_ROWS)?,
            d_out_drafts: dev.alloc_zeros(MINICPM5_MAX_LANES * 16)?,
            d_out_lens: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_out_confs: dev.alloc_zeros(MINICPM5_MAX_LANES * 16)?,
            d_out_sparse: dev.alloc_zeros(MINICPM5_MAX_LANES * 16 * 64)?,
            d_out_sparse_cnt: dev.alloc_zeros(MINICPM5_MAX_LANES * 16)?,
            d_full_hist: dev.alloc_zeros(max_lanes * vocab_size)?,
            d_hist_toks: dev.alloc_zeros(2048)?,
            vn_pad,
            conf_bias_offset: 0.0,
        })
    }

    pub fn reset_lane(&mut self, lane_id: usize) -> Result<()> {
        if lane_id < self.max_lanes {
            self.lane_ctx_len_host[lane_id] = 0;
            self.kernels.htod_async(&self.lane_ctx_len_host, *self.d_lane_ctx_len.device_ptr())?;
        }
        Ok(())
    }

    /// Expose `(nkv, ctx_len, Vec<(k_lane_ptr, v_lane_ptr)>)` for GPU DtoD prefix snapshots.
    pub fn lane_ring_ptrs(&self, lane_id: usize) -> (usize, i32, Vec<(u64, u64)>) {
        let nkv = self.weights.rank.kv_hn;
        let hd = self.weights.cfg.head_dim;
        let lane_bytes = (DWARP_RING_CAP * nkv * hd * 2) as u64;
        let off = (lane_id as u64) * lane_bytes;
        let ctx_len = self.lane_ctx_len_host.get(lane_id).copied().unwrap_or(0);
        let ptrs = self.ctx_k.iter().zip(self.ctx_v.iter())
            .map(|(k, v)| (*k.device_ptr() + off, *v.device_ptr() + off))
            .collect();
        (nkv, ctx_len, ptrs)
    }

    /// Update a lane's DWarp context ring length after restoring a GPU prefix snapshot.
    pub fn set_lane_ctx_len(&mut self, lane_id: usize, ctx_len: i32) -> Result<()> {
        if lane_id < self.max_lanes {
            self.lane_ctx_len_host[lane_id] = ctx_len;
            self.kernels.htod_async(&self.lane_ctx_len_host, *self.d_lane_ctx_len.device_ptr())?;
        }
        Ok(())
    }

    /// Commit `count` new target 5-layer taps (`taps5_bf16[count, 5, H]`) into per-lane DWarp KV rings!
    /// Automatically sub-chunks `count > 512` (e.g. `PREFILL_CHUNK = 2048`) with zero extra VRAM.
    pub fn commit_taps(
        &mut self,
        taps5_bf16_ptr: u64,
        positions: &[i32],
        lanes: &[i32],
    ) -> Result<()> {
        let total = positions.len();
        if total == 0 { return Ok(()); }
        ensure!(lanes.len() == total, "bad commit_taps lanes={} != positions={total}", lanes.len());
        let h = self.weights.cfg.hidden_size;
        let row_bytes = (5 * h * 2) as u64;
        if total > 512 {
            let mut off = 0usize;
            while off < total {
                let n = (total - off).min(512);
                self.commit_taps(
                    taps5_bf16_ptr + (off as u64) * row_bytes,
                    &positions[off..off + n],
                    &lanes[off..off + n],
                )?;
                off += n;
            }
            return Ok(());
        }
        let count = total;
        let hd = self.weights.cfg.head_dim;
        let nkv = self.weights.rank.kv_hn;
        let eps = self.weights.cfg.rms_norm_eps;
        let st = self.kernels.stream;

        self.kernels.htod_async(positions, *self.d_commit_pos.device_ptr())?;
        self.kernels.htod_async(lanes, *self.d_commit_lane.device_ptr())?;

        // 1. fc(taps5) -> hidden_norm
        launch_dense_gemm(
            self.kernels, st, &self.weights.fc,
            taps5_bf16_ptr, *self.d_ctx_proj_f32.device_ptr(),
            *self.d_sk_partial.device_ptr(), *self.d_sk_done.device_ptr(),
            h, count, 0,
        )?;
        {
            let mut ka = KArgs::new();
            ka.ptr(*self.d_ctx_proj_f32.device_ptr())
                .ptr(*self.weights.hidden_norm.device_ptr())
                .ptr(*self.d_ctx_proj_bf16.device_ptr())
                .ptr(0).i32(count as i32).i32(h as i32).f32(eps);
            self.kernels.launch_on(st, "mc5_rmsnorm_f32_to_bf16", (count as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
        }

        // 2. Project K/V into each of the 5 DWarp layer context rings
        for (l, layer) in self.weights.layers.iter().enumerate() {
            launch_dense_gemm(
                self.kernels, st, &layer.wkv_ctx,
                *self.d_ctx_proj_bf16.device_ptr(), *self.d_ctx_kv_f32.device_ptr(),
                *self.d_sk_partial.device_ptr(), *self.d_sk_done.device_ptr(),
                2 * nkv * hd, count, 0,
            )?;
            let mut ka = KArgs::new();
            ka.ptr(*self.d_ctx_kv_f32.device_ptr())
                .ptr(*layer.k_norm.device_ptr())
                .ptr(*self.weights.inv_freq.device_ptr())
                .ptr(*self.d_commit_pos.device_ptr())
                .ptr(*self.d_commit_lane.device_ptr())
                .ptr(*self.ctx_k[l].device_ptr())
                .ptr(*self.ctx_v[l].device_ptr())
                .i32(count as i32).i32(nkv as i32).i32(DWARP_RING_CAP as i32).f32(eps);
            self.kernels.launch_on(st, "mc5_dwarp_ctx_kv_write", ((2 * nkv) as u32, count as u32, 1), (64, 1, 1), 0, &mut ka)?;
        }

        for (&p, &ln) in positions.iter().zip(lanes.iter()) {
            let lidx = ln as usize;
            if lidx < self.max_lanes {
                self.lane_ctx_len_host[lidx] = self.lane_ctx_len_host[lidx].max(p + 1);
            }
        }
        self.kernels.htod_async(&self.lane_ctx_len_host, *self.d_lane_ctx_len.device_ptr())?;
        Ok(())
    }

    /// Batched multi-lane tap commit (`c = 1..32`): packs non-contiguous accepted rows via GPU DtoD
    /// into `d_commit_taps_packed` and executes ONE single `fc + 5x wkv_ctx` pass across all lanes!
    pub fn commit_taps_multi(
        &mut self,
        base_taps_ptr: u64,
        commits: &[(usize, Vec<i32>, Vec<i32>)],
    ) -> Result<()> {
        if commits.is_empty() {
            return Ok(());
        }
        let h = self.weights.cfg.hidden_size;
        let row_bytes = 5 * h * 2;
        if commits.len() == 1 {
            let (r0, ref pos, ref lns) = commits[0];
            return self.commit_taps(base_taps_ptr + (r0 * row_bytes) as u64, pos, lns);
        }
        let total_rows: usize = commits.iter().map(|(_, p, _)| p.len()).sum();
        if total_rows == 0 || total_rows > DWARP_MAX_BATCH_ROWS {
            for (r0, pos, lns) in commits {
                self.commit_taps(base_taps_ptr + (*r0 * row_bytes) as u64, pos, lns)?;
            }
            return Ok(());
        }
        let dst_base = *self.d_commit_taps_packed.device_ptr();
        let st = self.kernels.stream;
        let mut all_pos = Vec::with_capacity(total_rows);
        let mut all_lns = Vec::with_capacity(total_rows);
        let mut dst_off = 0usize;
        for (r0, pos, lns) in commits {
            let n = pos.len();
            if n == 0 { continue; }
            let src = base_taps_ptr + (*r0 * row_bytes) as u64;
            let dst = dst_base + (dst_off * row_bytes) as u64;
            let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, n * row_bytes, st) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "mc5 commit_taps_multi DtoD: {r:?}");
            all_pos.extend_from_slice(pos);
            all_lns.extend_from_slice(lns);
            dst_off += n;
        }
        self.commit_taps(dst_base, &all_pos, &all_lns)
    }

    /// Batched Multi-Lane `DWarp-v1` draft step (`reqs.len() in 1..=32`, `sum(B_lane) <= 64`)!
    /// Executes ALL active lanes in ONE single CUDA-graphed forward + 1-RTT Top-64 gather +
    /// single batched CP Trilinear Markov kernel!
    pub fn draft_batch(
        &mut self,
        embed_ptr: u64,
        xport: &MiniCpm5Xport,
        opts: &MiniCpm5Options,
        reqs: &[DwarpLaneReq],
    ) -> Result<Vec<DwarpLaneOut>> {
        let num_lanes = reqs.len();
        ensure!(num_lanes >= 1 && num_lanes <= MINICPM5_MAX_LANES, "bad num_lanes={num_lanes}");

        let mut row_tok: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut row_depth: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut row_pos: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut row_lane: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut intra_mask: Vec<u16> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut edit_tok: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut edit_mask: Vec<f32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut commit_tok: Vec<i32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);
        let mut commit_mask: Vec<f32> = Vec::with_capacity(DWARP_MAX_BATCH_ROWS);

        let mut phys_blk_r0 = vec![0i32; self.max_lanes];
        let mut phys_blk_len = vec![0i32; self.max_lanes];
        let mut phys_temp = vec![-1.0f32; self.max_lanes];
        let mut phys_top_p = vec![1.0f32; self.max_lanes];
        let mut blk_r0 = vec![0i32; num_lanes];
        let mut blk_len = vec![0i32; num_lanes];
        let mut anchors = vec![0i32; num_lanes];
        let mut inv_temps = vec![0.0f32; num_lanes];
        let mut top_ks = vec![0i32; num_lanes];
        let mut top_ps = vec![1.0f32; num_lanes];
        let mut min_ps = vec![0.0f32; num_lanes];
        let mut reps = vec![1.0f32; num_lanes];
        let mut freqs = vec![0.0f32; num_lanes];
        let mut press = vec![0.0f32; num_lanes];
        let mut seeds = vec![0u64; num_lanes];

        let mut any_edit = false;
        let mut any_commit = false;
        for (li, req) in reqs.iter().enumerate() {
            let b = req.block_len.clamp(1, 16);
            let r0 = row_tok.len() as i32;
            blk_r0[li] = r0;
            blk_len[li] = b as i32;
            anchors[li] = req.anchor_tok as i32;
            inv_temps[li] = if req.temp > 1e-6 { 1.0 / req.temp } else { 0.0 };
            top_ks[li] = req.top_k;
            top_ps[li] = req.top_p;
            min_ps[li] = req.min_p;
            reps[li] = req.rep_pen;
            freqs[li] = req.freq_pen;
            press[li] = req.pres_pen;
            seeds[li] = req.rng_seed;
            // Physical-lane arrays indexed by `row_lane[row] == req.lane_id` (used by `encode_sampling`, `block_in`, `attn`!)
            if req.lane_id < self.max_lanes {
                self.lane_ctx_len_host[req.lane_id] = req.anchor_pos as i32;
                phys_blk_r0[req.lane_id] = r0;
                phys_blk_len[req.lane_id] = b as i32;
                phys_temp[req.lane_id] = req.temp;
                phys_top_p[req.lane_id] = req.top_p;
            }
            for s in 0..b {
                row_tok.push(if s == 0 { req.anchor_tok as i32 } else { MINICPM5_DWARP_MASK_ID as i32 });
                row_depth.push(req.custom_depths.get(s).copied().unwrap_or(s as i32));
                row_pos.push(req.custom_pos.get(s).copied().unwrap_or((req.anchor_pos + s) as i32));
                row_lane.push(req.lane_id as i32);
                intra_mask.push(req.intra_mask.get(s).copied().unwrap_or(0xFFFF));

                let et = req.edit_toks.get(s).copied().unwrap_or(u32::MAX);
                if opts.draft_edit && et != u32::MAX {
                    any_edit = true;
                    edit_tok.push(et as i32);
                    edit_mask.push(1.0);
                } else {
                    edit_tok.push(0);
                    edit_mask.push(0.0);
                }

                let ct = req.commit_toks.get(s).copied().unwrap_or(u32::MAX);
                if ct != u32::MAX {
                    any_commit = true;
                    commit_tok.push(ct as i32);
                    commit_mask.push(1.0);
                } else {
                    commit_tok.push(0);
                    commit_mask.push(0.0);
                }
            }
        }

        let total_rows = row_tok.len();
        ensure!(total_rows <= DWARP_MAX_BATCH_ROWS, "DWarp total_rows={total_rows} > {DWARP_MAX_BATCH_ROWS}");

        self.kernels.htod_async(&self.lane_ctx_len_host, *self.d_lane_ctx_len.device_ptr())?;
        self.kernels.htod_async(&phys_blk_r0, *self.d_phys_blk_r0.device_ptr())?;
        self.kernels.htod_async(&phys_blk_len, *self.d_phys_blk_len.device_ptr())?;
        self.kernels.htod_async(&phys_temp, *self.d_phys_temp.device_ptr())?;
        self.kernels.htod_async(&phys_top_p, *self.d_phys_top_p.device_ptr())?;
        self.kernels.htod_async(&row_tok, *self.d_row_tok.device_ptr())?;
        self.kernels.htod_async(&row_depth, *self.d_row_depth.device_ptr())?;
        self.kernels.htod_async(&row_pos, *self.d_row_pos.device_ptr())?;
        self.kernels.htod_async(&row_lane, *self.d_row_lane.device_ptr())?;
        self.kernels.htod_async(&intra_mask, *self.d_intra_mask.device_ptr())?;
        self.kernels.htod_async(&blk_r0, *self.d_lane_blk_r0.device_ptr())?;
        self.kernels.htod_async(&blk_len, *self.d_lane_blk_len.device_ptr())?;
        self.kernels.htod_async(&anchors, *self.d_lane_anchor.device_ptr())?;
        self.kernels.htod_async(&inv_temps, *self.d_lane_inv_temp.device_ptr())?;
        self.kernels.htod_async(&top_ks, *self.d_lane_top_k.device_ptr())?;
        self.kernels.htod_async(&top_ps, *self.d_lane_top_p.device_ptr())?;
        self.kernels.htod_async(&min_ps, *self.d_lane_min_p.device_ptr())?;
        self.kernels.htod_async(&reps, *self.d_lane_rep.device_ptr())?;
        self.kernels.htod_async(&freqs, *self.d_lane_freq.device_ptr())?;
        self.kernels.htod_async(&press, *self.d_lane_pres.device_ptr())?;
        self.kernels.htod_async(&seeds, *self.d_lane_seed.device_ptr())?;
        if any_edit {
            self.kernels.htod_async(&edit_tok, *self.d_edit_tok.device_ptr())?;
            self.kernels.htod_async(&edit_mask, *self.d_edit_mask.device_ptr())?;
        }
        if any_commit {
            self.kernels.htod_async(&commit_tok, *self.d_commit_tok.device_ptr())?;
            self.kernels.htod_async(&commit_mask, *self.d_commit_mask.device_ptr())?;
        }

        let st = self.kernels.stream;
        let h = self.weights.cfg.hidden_size;
        let hd = self.weights.cfg.head_dim;
        let nq = self.weights.rank.q_hn;
        let nkv = self.weights.rank.kv_hn;
        let inter = self.weights.rank.inter_n;
        let eps = self.weights.cfg.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let vocab = self.weights.cfg.vocab_size;

        let same_blk_len = blk_len.iter().all(|&b| b == blk_len[0]);
        let gqa_tc_rpc = if let Some(gs) = self.weights.rank.uniform_gqa_shift {
            let max_r = 16usize >> gs;
            let bl0 = blk_len[0] as usize;
            if same_blk_len && bl0 % max_r == 0 {
                Some((gs, max_r))
            } else if same_blk_len && bl0 >= 1 {
                // Choose largest divisor of bl0 <= max_r (always >= 1!)
                let mut d = max_r.min(bl0);
                while d > 1 && bl0 % d != 0 { d -= 1; }
                Some((gs, d))
            } else {
                None
            }
        } else {
            None
        };

        let do_draft_body = |me: &Self| -> Result<()> {
            // 1. Sampling conditioner MLP (`samp_h[phys_lane, H]` for all physical lanes!)
            {
                let mut ka = KArgs::new();
                ka.ptr(*me.d_phys_temp.device_ptr())
                    .ptr(*me.d_phys_top_p.device_ptr())
                    .ptr(*me.weights.samp_fc1_w.device_ptr())
                    .ptr(*me.weights.samp_fc1_b.device_ptr())
                    .ptr(*me.weights.samp_fc2_w.device_ptr())
                    .ptr(*me.weights.samp_fc2_b.device_ptr())
                    .ptr(*me.weights.samp_to_h_w.device_ptr())
                    .ptr(*me.d_samp_h.device_ptr())
                    .i32(me.max_lanes as i32).i32(h as i32).i32(me.weights.cfg.samp_dim as i32);
                me.kernels.launch_on(st, "mc5_dwarp_encode_sampling", (me.max_lanes as u32, (h as u32).div_ceil(256), 1), (256, 1, 1), 0, &mut ka)?;
            }

            // Optional Carry-Over Edit projection
            if any_edit {
                let mut ka = KArgs::new();
                ka.ptr(embed_ptr).ptr(*me.d_edit_tok.device_ptr())
                    .ptr(0).ptr(*me.d_edit_emb_bf16.device_ptr())
                    .i32(total_rows as i32).i32(h as i32).i32(0).i32(vocab as i32);
                me.kernels.launch_on(st, "mc5_embed_lookup", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                launch_dense_gemm(
                    me.kernels, st, &me.weights.edit_proj,
                    *me.d_edit_emb_bf16.device_ptr(), *me.d_edit_proj_f32.device_ptr(),
                    *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 0,
                )?;
            }

            // 2. Block input builder (`h_f32`)
            {
                let mut ka = KArgs::new();
                ka.ptr(embed_ptr)
                    .ptr(*me.d_row_tok.device_ptr())
                    .ptr(*me.d_row_depth.device_ptr())
                    .ptr(*me.d_row_lane.device_ptr())
                    .ptr(if any_edit { *me.d_edit_proj_f32.device_ptr() } else { 0 })
                    .ptr(if any_edit { *me.d_edit_mask.device_ptr() } else { 0 })
                    .ptr(*me.weights.edit_gate.device_ptr())
                    .ptr(if any_commit { *me.d_commit_tok.device_ptr() } else { 0 })
                    .ptr(if any_commit { *me.d_commit_mask.device_ptr() } else { 0 })
                    .ptr(*me.weights.commit_embed.device_ptr())
                    .ptr(*me.weights.slot_pos_embed.device_ptr())
                    .ptr(*me.d_samp_h.device_ptr())
                    .ptr(*me.d_h_bf16.device_ptr())
                    .i32(total_rows as i32).i32(h as i32).i32(0).i32(vocab as i32);
                me.kernels.launch_on(st, "mc5_dwarp_block_in", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }

            // Initial layer 0 RMSNorm
            {
                let mut ka = KArgs::new();
                ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.weights.layers[0].in_norm.device_ptr())
                    .ptr(*me.d_xn_bf16.device_ptr())
                    .i32(total_rows as i32).i32(h as i32).f32(eps);
                me.kernels.launch_on(st, "mc5_rmsnorm_bf16_to_bf16", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }

            // 3. 5 Bidirectional-Block Qwen3 GQA Layers (4/6-MSE NVFP4)
            for (l, layer) in me.weights.layers.iter().enumerate() {
                launch_dense_gemm(
                    me.kernels, st, &layer.wqkv,
                    *me.d_xn_bf16.device_ptr(), *me.d_qkv_f32.device_ptr(),
                    *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(),
                    (nq + 2 * nkv) * hd, total_rows, 0,
                )?;
                {
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_qkv_f32.device_ptr())
                        .ptr(*layer.q_norm.device_ptr()).ptr(*layer.k_norm.device_ptr())
                        .ptr(*me.weights.inv_freq.device_ptr())
                        .ptr(*me.d_row_pos.device_ptr())
                        .ptr(*me.d_q_f32.device_ptr())
                        .ptr(*me.d_blk_k.device_ptr()).ptr(*me.d_blk_v.device_ptr())
                        .i32(total_rows as i32).i32(nq as i32).i32(nkv as i32).f32(eps);
                    me.kernels.launch_on(st, "mc5_dwarp_blk_qkv_neox", ((nq + 2 * nkv) as u32, total_rows as u32, 1), (64, 1, 1), 0, &mut ka)?;
                }

                if let Some((gs, rpc)) = gqa_tc_rpc {
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_q_f32.device_ptr())
                        .ptr(*me.ctx_k[l].device_ptr()).ptr(*me.ctx_v[l].device_ptr())
                        .ptr(*me.d_blk_k.device_ptr()).ptr(*me.d_blk_v.device_ptr())
                        .ptr(*me.d_row_lane.device_ptr())
                        .ptr(*me.d_lane_ctx_len.device_ptr())
                        .ptr(*me.d_phys_blk_r0.device_ptr())
                        .ptr(*me.d_phys_blk_len.device_ptr())
                        .ptr(*me.d_intra_mask.device_ptr())
                        .ptr(0).ptr(0).ptr(*me.d_attn_bf16.device_ptr())
                        .i32(total_rows as i32).i32(nq as i32).i32(nkv as i32)
                        .i32(DWARP_RING_CAP as i32).i32(1).i32(rpc as i32).i32(gs).f32(scale);
                    me.kernels.launch_on(
                        st, "mc5_dwarp_attn_gqa_tc",
                        (nkv as u32, (total_rows as u32).div_ceil(rpc as u32), 1),
                        (128, 1, 1), 0, &mut ka,
                    )?;
                } else {
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_q_f32.device_ptr())
                        .ptr(*me.ctx_k[l].device_ptr()).ptr(*me.ctx_v[l].device_ptr())
                        .ptr(*me.d_blk_k.device_ptr()).ptr(*me.d_blk_v.device_ptr())
                        .ptr(*me.d_row_lane.device_ptr())
                        .ptr(*me.d_lane_ctx_len.device_ptr())
                        .ptr(*me.d_phys_blk_r0.device_ptr())
                        .ptr(*me.d_phys_blk_len.device_ptr())
                        .ptr(*me.weights.q_to_kvh.device_ptr())
                        .ptr(*me.d_intra_mask.device_ptr())
                        .ptr(0).ptr(0).ptr(*me.d_attn_bf16.device_ptr())
                        .i32(total_rows as i32).i32(nq as i32).i32(nkv as i32)
                        .i32(DWARP_RING_CAP as i32).i32(1).f32(scale);
                    me.kernels.launch_on(st, "mc5_dwarp_attn_general", (nq as u32, total_rows as u32, 1), (32, 1, 1), 0, &mut ka)?;
                }

                // O_proj + ST-TP-004 fused 1-RTT K22 AR+ResNorm+L2Prefetch + post_attention_layernorm
                if xport.world > 1 && opts.wire_bf16 {
                    launch_dense_gemm(
                        me.kernels, st, &layer.wo,
                        *me.d_attn_bf16.device_ptr(), *me.d_delta_bf16.device_ptr(),
                        *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 1,
                    )?;
                    let (pf_ptr, pf_bytes) = layer.gate_up.prefetch_span();
                    let fused = xport.try_all_reduce_resnorm_bf16(
                        &me.dev, st,
                        *me.d_xn_bf16.device_ptr(),
                        *me.d_h_bf16.device_ptr(),
                        *me.d_delta_bf16.device_ptr(),
                        *layer.post_norm.device_ptr(),
                        h, total_rows, eps, pf_ptr, pf_bytes,
                    )?;
                    if !fused {
                        if xport.try_all_reduce_bf16_io(&me.dev, st, *me.d_delta_bf16.device_ptr(), total_rows * h)? {
                            let mut ka = KArgs::new();
                            ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_bf16.device_ptr())
                                .ptr(*layer.post_norm.device_ptr()).ptr(*me.d_xn_bf16.device_ptr())
                                .i32(total_rows as i32).i32(h as i32).f32(eps);
                            me.kernels.launch_on(st, "mc5_res_add_bf16_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        } else {
                            launch_dense_gemm(
                                me.kernels, st, &layer.wo,
                                *me.d_attn_bf16.device_ptr(), *me.d_delta_f32.device_ptr(),
                                *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 0,
                            )?;
                            xport.all_reduce_f32(&me.dev, st, *me.d_delta_f32.device_ptr(), total_rows * h)?;
                            let mut ka = KArgs::new();
                            ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_f32.device_ptr())
                                .ptr(*layer.post_norm.device_ptr()).ptr(*me.d_xn_bf16.device_ptr())
                                .i32(total_rows as i32).i32(h as i32).f32(eps);
                            me.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        }
                    }
                } else {
                    launch_dense_gemm(
                        me.kernels, st, &layer.wo,
                        *me.d_attn_bf16.device_ptr(), *me.d_delta_f32.device_ptr(),
                        *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 0,
                    )?;
                    xport.all_reduce_f32(&me.dev, st, *me.d_delta_f32.device_ptr(), total_rows * h)?;
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_f32.device_ptr())
                        .ptr(*layer.post_norm.device_ptr()).ptr(*me.d_xn_bf16.device_ptr())
                        .i32(total_rows as i32).i32(h as i32).f32(eps);
                    me.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                }

                // SwiGLU MLP + ST-TP-004 fused 1-RTT K22 AR+ResNorm+L2Prefetch + next layer norm (or final `norm`)
                launch_dense_gemm(
                    me.kernels, st, &layer.gate_up,
                    *me.d_xn_bf16.device_ptr(), *me.d_mlp_gu_f32.device_ptr(),
                    *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), 2 * inter, total_rows, 0,
                )?;
                {
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_mlp_gu_f32.device_ptr()).ptr(*me.d_mlp_act_bf16.device_ptr())
                        .ptr(0).i32(total_rows as i32).i32(inter as i32);
                    me.kernels.launch_on(st, "mc5_swiglu_packed_f32_to_bf16", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                }
                let (next_w, pf_ptr, pf_bytes) = if l + 1 < me.weights.layers.len() {
                    let (pp, pb) = me.weights.layers[l + 1].wqkv.prefetch_span();
                    (*me.weights.layers[l + 1].in_norm.device_ptr(), pp, pb)
                } else {
                    let (pp, pb) = me.weights.draft_lm_head.prefetch_span();
                    (*me.weights.norm.device_ptr(), pp, pb)
                };
                if xport.world > 1 && opts.wire_bf16 {
                    launch_dense_gemm(
                        me.kernels, st, &layer.down,
                        *me.d_mlp_act_bf16.device_ptr(), *me.d_delta_bf16.device_ptr(),
                        *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 1,
                    )?;
                    let fused = xport.try_all_reduce_resnorm_bf16(
                        &me.dev, st,
                        *me.d_xn_bf16.device_ptr(),
                        *me.d_h_bf16.device_ptr(),
                        *me.d_delta_bf16.device_ptr(),
                        next_w,
                        h, total_rows, eps, pf_ptr, pf_bytes,
                    )?;
                    if !fused {
                        if xport.try_all_reduce_bf16_io(&me.dev, st, *me.d_delta_bf16.device_ptr(), total_rows * h)? {
                            let mut ka = KArgs::new();
                            ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_bf16.device_ptr())
                                .ptr(next_w).ptr(*me.d_xn_bf16.device_ptr())
                                .i32(total_rows as i32).i32(h as i32).f32(eps);
                            me.kernels.launch_on(st, "mc5_res_add_bf16_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        } else {
                            launch_dense_gemm(
                                me.kernels, st, &layer.down,
                                *me.d_mlp_act_bf16.device_ptr(), *me.d_delta_f32.device_ptr(),
                                *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 0,
                            )?;
                            xport.all_reduce_f32(&me.dev, st, *me.d_delta_f32.device_ptr(), total_rows * h)?;
                            let mut ka = KArgs::new();
                            ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_f32.device_ptr())
                                .ptr(next_w).ptr(*me.d_xn_bf16.device_ptr())
                                .i32(total_rows as i32).i32(h as i32).f32(eps);
                            me.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        }
                    }
                } else {
                    launch_dense_gemm(
                        me.kernels, st, &layer.down,
                        *me.d_mlp_act_bf16.device_ptr(), *me.d_delta_f32.device_ptr(),
                        *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(), h, total_rows, 0,
                    )?;
                    xport.all_reduce_f32(&me.dev, st, *me.d_delta_f32.device_ptr(), total_rows * h)?;
                    let mut ka = KArgs::new();
                    ka.ptr(*me.d_h_bf16.device_ptr()).ptr(*me.d_delta_f32.device_ptr())
                        .ptr(next_w).ptr(*me.d_xn_bf16.device_ptr())
                        .i32(total_rows as i32).i32(h as i32).f32(eps);
                    me.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                }
            }

            // 4. Draft `lm_head` (NVFP4!) -> Top-64 shortlist -> 1-RTT AllGather -> CP Trilinear + Confidence Head!
            launch_dense_gemm(
                me.kernels, st, &me.weights.draft_lm_head,
                *me.d_xn_bf16.device_ptr(), *me.d_logits.device_ptr(),
                *me.d_sk_partial.device_ptr(), *me.d_sk_done.device_ptr(),
                me.vn_pad, total_rows, 0,
            )?;
            let per_rank_b = total_rows * me.top_s_loc * 8;
            let my_cand_ptr = *me.d_cand_gather.device_ptr() + (me.weights.rank.rank * per_rank_b) as u64;
            {
                let mut ka = KArgs::new();
                ka.ptr(*me.d_logits.device_ptr())
                    .ptr(my_cand_ptr)
                    .i32(total_rows as i32)
                    .i32(me.vn_pad as i32)
                    .i32(me.weights.rank.v0 as i32)
                    .i32(me.weights.rank.vn as i32)
                    .i32(me.top_s_loc as i32);
                me.kernels.launch_on(st, "mc5_dwarp_top_s_extract", (total_rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }
            if xport.world > 1 {
                let spans: Vec<(usize, usize)> = (0..xport.world).map(|r| (r * per_rank_b, per_rank_b)).collect();
                xport.all_gather_bytes(&me.dev, st, *me.d_cand_gather.device_ptr(), &spans)?;
            }

            // 5. CP Trilinear prep (`delta_down`, `pair_gate`, `conf_h`) + Batched Multi-Lane Markov decode!
            {
                let mut ka = KArgs::new();
                ka.ptr(*me.d_xn_bf16.device_ptr())
                    .ptr(*me.weights.delta_down_w.device_ptr())
                    .ptr(*me.weights.pair_gate_w.device_ptr())
                    .f32(me.weights.pair_gate_b)
                    .ptr(*me.weights.conf_w_h.device_ptr())
                    .f32(me.weights.conf_b)
                    .ptr(*me.d_dd.device_ptr())
                    .ptr(*me.d_pg.device_ptr())
                    .ptr(*me.d_conf_h.device_ptr())
                    .i32(total_rows as i32).i32(h as i32).i32(me.weights.cfg.markov_rank as i32);
                let tp_grid = (total_rows as u32) + (me.weights.cfg.markov_rank as u32).div_ceil(8);
                me.kernels.launch_on(st, "mc5_dwarp_trilinear_prep", (tp_grid, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }
            {
                let mut ka = KArgs::new();
                ka.ptr(*me.d_cand_gather.device_ptr())
                    .ptr(me.weights.markov_w1.device_ptr_u64())
                    .ptr(me.weights.markov_w2.device_ptr_u64())
                    .ptr(*me.weights.conf_w_m.device_ptr())
                    .ptr(*me.d_dd.device_ptr())
                    .ptr(*me.d_pg.device_ptr())
                    .ptr(*me.d_conf_h.device_ptr())
                    .ptr(*me.d_lane_blk_r0.device_ptr())
                    .ptr(*me.d_lane_blk_len.device_ptr())
                    .ptr(*me.d_lane_anchor.device_ptr())
                    .ptr(*me.d_lane_inv_temp.device_ptr())
                    .ptr(*me.d_lane_top_k.device_ptr())
                    .ptr(*me.d_lane_top_p.device_ptr())
                    .ptr(*me.d_lane_min_p.device_ptr())
                    .ptr(*me.d_lane_rep.device_ptr())
                    .ptr(*me.d_lane_freq.device_ptr())
                    .ptr(*me.d_lane_pres.device_ptr())
                    .ptr(*me.d_lane_seed.device_ptr())
                    .ptr(*me.d_row_lane.device_ptr())
                    .ptr(*me.d_full_hist.device_ptr())
                    .ptr(*me.d_out_drafts.device_ptr())
                    .ptr(*me.d_out_lens.device_ptr())
                    .ptr(*me.d_out_confs.device_ptr())
                    .ptr(*me.d_out_sparse.device_ptr())
                    .ptr(*me.d_out_sparse_cnt.device_ptr())
                    .i32(num_lanes as i32)
                    .i32(total_rows as i32)
                    .i32(xport.world.max(1) as i32)
                    .i32(me.top_s_loc as i32)
                    .i32(me.weights.cfg.markov_rank as i32)
                    .i32(vocab as i32)
                    .f32(opts.draft_conf_tau)
                    .f32(me.conf_bias_offset);
                me.kernels.launch_on(st, "mc5_dwarp_markov_decode_batch", (num_lanes as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }
            Ok(())
        };

        if opts.cuda_graphs {
            let kind: u8 = match (any_edit, any_commit) {
                (false, false) => 1,
                (true, false) => 3,
                (false, true) => 4,
                (true, true) => 5,
            };
            let key = MiniCpm5GraphKey {
                kind,
                rows: total_rows,
                n_splits: gqa_tc_rpc.map_or(0, |(_, r)| r),
                capture_taps: false,
                tree_mode: any_commit,
                vp_top_s: true,
                num_lanes,
            };
            let me_ptr: *const Self = self;
            self.graphs.replay_or_capture(st, key, || unsafe { do_draft_body(&*me_ptr) })?;
        } else {
            do_draft_body(self)?;
        }

        // Read back compact batched outputs (tiny: ~2 KB for c=1, ~32 KB for c=32!)
        let out_drafts = self.kernels.dtoh_sync::<i32>(*self.d_out_drafts.device_ptr(), num_lanes * 16)?;
        let out_lens = self.kernels.dtoh_sync::<i32>(*self.d_out_lens.device_ptr(), num_lanes)?;
        let out_confs = self.kernels.dtoh_sync::<f32>(*self.d_out_confs.device_ptr(), num_lanes * 16)?;
        let out_sp_cnt = self.kernels.dtoh_sync::<i32>(*self.d_out_sparse_cnt.device_ptr(), num_lanes * 16)?;
        let any_sampled = reqs.iter().any(|r| r.temp > 1e-6);
        let out_sp = if any_sampled {
            self.kernels.dtoh_sync::<u64>(*self.d_out_sparse.device_ptr(), num_lanes * 16 * 64)?
        } else {
            Vec::new()
        };

        let mut results = Vec::with_capacity(num_lanes);
        for (li, req) in reqs.iter().enumerate() {
            let len = (out_lens[li] as usize).clamp(1, req.block_len.min(16));
            let drafts: Vec<u32> = (0..len).map(|k| out_drafts[li * 16 + k] as u32).collect();
            let confs: Vec<f32> = (0..len).map(|k| out_confs[li * 16 + k]).collect();
            let mut sparse_dists = Vec::with_capacity(len);
            if req.temp > 1e-6 {
                for k in 0..len {
                    let cnt = (out_sp_cnt[li * 16 + k] as usize).min(64);
                    let base = (li * 16 + k) * 64;
                    let mut dist = Vec::with_capacity(cnt);
                    for j in 0..cnt {
                        let packed = out_sp[base + j];
                        let gid = (packed & 0xFFFF_FFFF) as u32;
                        let prob = f32::from_bits((packed >> 32) as u32) as f64;
                        dist.push((gid, prob));
                    }
                    sparse_dists.push(dist);
                }
            }
            results.push(DwarpLaneOut { lane_id: req.lane_id, drafts, confs, sparse_dists });
        }
        Ok(results)
    }

    pub fn hist_reset_lane(&self, lane_id: usize, prompt_toks: &[u32]) -> Result<()> {
        if lane_id >= self.max_lanes { return Ok(()); }
        let vocab = self.weights.cfg.vocab_size;
        let ptr = *self.d_full_hist.device_ptr() + (lane_id * vocab * 4) as u64;
        let mut ka = KArgs::new();
        ka.ptr(ptr).i32(vocab as i32);
        self.kernels.launch("mc5_hist_clear", ((vocab as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &mut ka)?;
        self.hist_bump_lane(lane_id, prompt_toks)
    }

    pub fn hist_bump_lane(&self, lane_id: usize, toks: &[u32]) -> Result<()> {
        if toks.is_empty() || lane_id >= self.max_lanes { return Ok(()); }
        let vocab = self.weights.cfg.vocab_size;
        let ptr = *self.d_full_hist.device_ptr() + (lane_id * vocab * 4) as u64;
        for ch in toks.chunks(2048) {
            let i32s: Vec<i32> = ch.iter().map(|&t| t as i32).collect();
            self.kernels.htod_async(&i32s, *self.d_hist_toks.device_ptr())?;
            let mut ka = KArgs::new();
            ka.ptr(ptr)
                .ptr(*self.d_hist_toks.device_ptr())
                .i32(ch.len() as i32)
                .i32(0)
                .i32(vocab as i32);
            self.kernels.launch("mc5_hist_bump", ((ch.len() as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &mut ka)?;
        }
        Ok(())
    }

    /// Online SPMD confidence bias calibration (mild clamp: DWarp-v1 is already ECE=0.022 calibrated!).
    pub fn observe_acceptance(&mut self, predicted_confs: &[f32], accepted: usize) {
        if predicted_confs.is_empty() { return; }
        let pred_sum: f32 = predicted_confs.iter().sum();
        let err = (accepted as f32 - pred_sum) / (predicted_confs.len() as f32);
        self.conf_bias_offset = (self.conf_bias_offset + 0.02 * err).clamp(-0.25, 0.25);
    }
}

/// Unified Speculation Controller: `DWarp-v1` (when loaded) + `suffix_draft` n-gram/copy-span fallback.
pub struct MiniCpm5SpecController {
    pub dwarp: Option<MiniCpm5DwarpGpu>,
    pub suffix_enabled: bool,
    /// Per-lane trailing rejected drafts for Carry-Over Draft Editing!
    pub carry_edit: Vec<Vec<u32>>,
    /// Per-lane EMA accepted length (selects adaptive `B=8` vs `B=16` at `c=1`!).
    pub ema_accept: Vec<f32>,
}

impl MiniCpm5SpecController {
    pub fn new(dwarp: Option<MiniCpm5DwarpGpu>, suffix_enabled: bool, max_lanes: usize) -> Self {
        Self {
            dwarp,
            suffix_enabled,
            carry_edit: vec![Vec::new(); max_lanes],
            ema_accept: vec![3.5; max_lanes],
        }
    }

    pub fn has_dwarp(&self) -> bool {
        self.dwarp.is_some()
    }

    pub fn reset_lane(&mut self, lane_id: usize) -> Result<()> {
        if lane_id < self.carry_edit.len() {
            self.carry_edit[lane_id].clear();
            self.ema_accept[lane_id] = 3.5;
        }
        if let Some(ref mut d) = self.dwarp {
            d.reset_lane(lane_id)?;
        }
        Ok(())
    }

    /// Adaptive single-lane dual-block policy (TP-aware for E=160, k=16 coupon-collector physics!):
    ///   - TP=1: starts cleanly at `B=8` (<= 9 rows, avoids 130-expert penalty & cold B=15 graph thrash),
    ///     expands to `B=12` when `ema >= 6.0`.
    ///   - TP>=2: 1/TP MoE expert cost makes `B=15` (`rows=16` exact 1-tile) very cheap when `ema >= 4.5`!
    pub fn choose_block_len(&self, lane_id: usize, active_lanes: usize, opts: &MiniCpm5Options) -> usize {
        let model_max = self.dwarp.as_ref().map(|d| d.weights.cfg.block_size).unwrap_or(8);
        if active_lanes > 1 {
            return batched_dwarp_block_width(active_lanes, opts.draft_block, model_max);
        }
        if opts.draft_block > 0 {
            return opts.draft_block.clamp(1, model_max);
        }
        let world = self.dwarp.as_ref().map(|d| d.weights.rank.world).unwrap_or(1);
        let ema = self.ema_accept.get(lane_id).copied().unwrap_or(3.5);
        if world >= 2 {
            if ema >= 4.5 && model_max >= 15 { 15 } else { 8.min(model_max) }
        } else if ema >= 6.0 && model_max >= 12 {
            12
        } else {
            8.min(model_max)
        }
    }

    pub fn record_outcome(&mut self, lane_id: usize, drafts: &[u32], confs: &[f32], accepted: usize) {
        if lane_id < self.ema_accept.len() {
            self.ema_accept[lane_id] = 0.75 * self.ema_accept[lane_id] + 0.25 * (accepted as f32);
            // Save unaccepted tail for Carry-Over Draft Edit on next round!
            self.carry_edit[lane_id].clear();
            if accepted + 1 < drafts.len() {
                self.carry_edit[lane_id].extend_from_slice(&drafts[accepted + 1..]);
            }
        }
        if let Some(ref mut d) = self.dwarp {
            d.observe_acceptance(confs, accepted);
        }
    }
}
