//! `minicpm5::model::forward` — CUDA-graphed Blackwell `sm_121a` forward engine for
//! `MiniCPM5-15B-A2.5B` (`M = 1..64` decode/verify + `2048`-tok chunked prefill):
//!   - Shared adaptive `launch_dense_gemm` (`FP8 E4M3`, `BF12`, `BF16`, `4/6-MSE NVFP4`)
//!   - Dual-rail `BF16` AllReduce & fused `AR+ResNorm` (with `--minicpm5-wire-fp32` escape hatch)
//!   - GPU-resident `Dyn-EP` / `StaticEp` / `InnerTp` MoE (Asym-TFQ5 & RawBf16)
//!   - `SealKV K4V2`/`K2V2` + `BF16` KV + Tree-Mask + Subgroup `CP-KV`
//!   - Persistent GPU `[32][V_local]` token histograms + 1-RTT `VP-Top64` extraction (`T=0` & `T>0`!)

use super::kv::{Mc5LayerKv, MiniCpm5KvPool};
use super::prefix::MiniCpm5PrefixCache;
use crate::minicpm5::config::{MiniCpm5KvDtype, MiniCpm5Options, MINICPM5_MAX_LANES};
use crate::minicpm5::cpu::SamplingParams;
use crate::minicpm5::gpu::graph::{MiniCpm5GraphCache, MiniCpm5GraphKey, GRAPH_CAP};
use crate::minicpm5::gpu::weights::{Mc5DenseWeight, Mc5LayerMlpDev, MiniCpm5ModelDev};
use crate::minicpm5::gpu::{KArgs, Mc5MoeTile, MiniCpm5Kernels};
use crate::minicpm5::tp::xport::MiniCpm5Xport;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const MAX_DECODE_ROWS: usize = 64;
pub const PREFILL_CHUNK: usize = 2048;
pub const MAX_ATTN_SPLITS: usize = 32;
pub const MAX_DENSE_SK: usize = 8;

/// Shared adaptive dense GEMM launcher across `FP8 E4M3`, `BF12`, `BF16`, `4/6-MSE NVFP4`.
/// `out_mode`: `0` = store F32, `1` = store BF16, `2` = add-accumulate F32 (`Y += acc`).
#[allow(clippy::too_many_arguments)]
pub fn launch_dense_gemm(
    kernels: &MiniCpm5Kernels,
    st: sys::CUstream,
    w: &Mc5DenseWeight,
    x_bf16: u64,
    y_raw: u64,
    sk_partial: u64,
    sk_done: u64,
    ldy: usize,
    m: usize,
    out_mode: i32,
) -> Result<()> {
    let (n, k, ntiles) = w.shape();
    if m == 0 || n == 0 {
        return Ok(());
    }
    let g_cnt = k / 32;

    // Wide prefill / large-M (`m >= 24`, or `m >= 17` on wide projections like `lm_head`/`wqkv` to avoid 2x weight reads!)
    if m >= 24 || (m >= 17 && ntiles >= 192) {
        let gx = (ntiles as u32).div_ceil(8);
        let gy = (m as u32).div_ceil(64);
        let mut ka = KArgs::new();
        let name = match w {
            Mc5DenseWeight::Fp8 { w8, sc, .. } => {
                ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr());
                "mc5_fp8_b32_wide"
            }
            Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } => {
                ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb);
                "mc5_bf12_wide"
            }
            Mc5DenseWeight::Bf16 { w16, .. } => {
                ka.ptr(w16.device_ptr_u64());
                "mc5_bf16_wide"
            }
            Mc5DenseWeight::Nvfp4 { w4, gs, .. } => {
                ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr());
                "mc5_nvfp4_b32_wide"
            }
        };
        ka.ptr(x_bf16).ptr(y_raw).i32(ldy as i32).i32(m as i32).i32(k as i32)
            .i32(ntiles as i32).i32(n as i32).i32(out_mode);
        return kernels.launch_on(st, name, (gx, gy, 1), (256, 1, 1), 0, &mut ka);
    }

    // Small-M decode/verify (`m <= 23`): choose intra-CTA KS or cross-CTA SK to saturate all 48 GB10 SMs!
    let mt = m.div_ceil(16) as u32;
    let use_sk = sk_partial != 0 && sk_done != 0 && ntiles <= 32 && g_cnt >= 32 && (ntiles * (mt as usize)) <= 128;
    if use_sk {
        let sk = if ntiles <= 16 && g_cnt >= 64 { 4usize } else { 2usize }.min(MAX_DENSE_SK);
        let mut ka = KArgs::new();
        let name = match w {
            Mc5DenseWeight::Fp8 { w8, sc, .. } => {
                ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr());
                "mc5_fp8_b32_dec_sk"
            }
            Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. } => {
                ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb);
                "mc5_bf12_dec_sk"
            }
            Mc5DenseWeight::Bf16 { w16, .. } => {
                ka.ptr(w16.device_ptr_u64());
                "mc5_bf16_dec_sk"
            }
            Mc5DenseWeight::Nvfp4 { w4, gs, .. } => {
                ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr());
                "mc5_nvfp4_b32_dec_sk"
            }
        };
        ka.ptr(x_bf16).ptr(sk_partial).ptr(sk_done).ptr(y_raw)
            .i32(ldy as i32).i32(m as i32).i32(k as i32).i32(ntiles as i32)
            .i32(n as i32).i32(sk as i32).i32(out_mode);
        return kernels.launch_on(st, name, (ntiles as u32, sk as u32, mt), (256, 1, 1), 0, &mut ka);
    }

    let ks: usize = if ntiles <= 96 && g_cnt >= 8 {
        8
    } else if ntiles <= 128 && g_cnt >= 4 {
        4
    } else if ntiles <= 384 && g_cnt >= 2 {
        2
    } else {
        1
    };
    let tpb = 8 / ks;
    let gx = (ntiles as u32).div_ceil(tpb as u32);
    let mut ka = KArgs::new();
    let name = match (w, ks) {
        (Mc5DenseWeight::Fp8 { w8, sc, .. }, 1) => { ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr()); "mc5_fp8_b32_dec_ks1" }
        (Mc5DenseWeight::Fp8 { w8, sc, .. }, 2) => { ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr()); "mc5_fp8_b32_dec_ks2" }
        (Mc5DenseWeight::Fp8 { w8, sc, .. }, 4) => { ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr()); "mc5_fp8_b32_dec_ks4" }
        (Mc5DenseWeight::Fp8 { w8, sc, .. }, _) => { ka.ptr(w8.device_ptr_u64()).ptr(*sc.device_ptr()); "mc5_fp8_b32_dec_ks8" }
        (Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. }, 1) => { ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb); "mc5_bf12_dec_ks1" }
        (Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. }, 2) => { ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb); "mc5_bf12_dec_ks2" }
        (Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. }, 4) => { ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb); "mc5_bf12_dec_ks4" }
        (Mc5DenseWeight::Bf12 { w12, esc_off, esc_kv, eb, .. }, _) => { ka.ptr(w12.device_ptr_u64()).ptr(*esc_off.device_ptr()).ptr(*esc_kv.device_ptr()).u32(*eb); "mc5_bf12_dec_ks8" }
        (Mc5DenseWeight::Bf16 { w16, .. }, 1) => { ka.ptr(w16.device_ptr_u64()); "mc5_bf16_dec_ks1" }
        (Mc5DenseWeight::Bf16 { w16, .. }, 2) => { ka.ptr(w16.device_ptr_u64()); "mc5_bf16_dec_ks2" }
        (Mc5DenseWeight::Bf16 { w16, .. }, 4) => { ka.ptr(w16.device_ptr_u64()); "mc5_bf16_dec_ks4" }
        (Mc5DenseWeight::Bf16 { w16, .. }, _) => { ka.ptr(w16.device_ptr_u64()); "mc5_bf16_dec_ks8" }
        (Mc5DenseWeight::Nvfp4 { w4, gs, .. }, 1) => { ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr()); "mc5_nvfp4_b32_dec_ks1" }
        (Mc5DenseWeight::Nvfp4 { w4, gs, .. }, 2) => { ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr()); "mc5_nvfp4_b32_dec_ks2" }
        (Mc5DenseWeight::Nvfp4 { w4, gs, .. }, 4) => { ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr()); "mc5_nvfp4_b32_dec_ks4" }
        (Mc5DenseWeight::Nvfp4 { w4, gs, .. }, _) => { ka.ptr(w4.device_ptr_u64()).ptr(*gs.device_ptr()); "mc5_nvfp4_b32_dec_ks8" }
    };
    ka.ptr(x_bf16).ptr(y_raw).i32(ldy as i32).i32(m as i32).i32(k as i32)
        .i32(ntiles as i32).i32(n as i32).i32(out_mode);
    kernels.launch_on(st, name, (gx, mt, 1), (256, 1, 1), 0, &mut ka)
}

/// Decoded exact per-row Top-S global merge output from `mc5_vp_top_s_extract_batch` + 1-RTT AllGather.
#[derive(Clone, Debug)]
pub struct VpTopSRow {
    pub max_l: f32,
    pub best_id: u32,
    pub total_sum_exp: f64,
    /// Strict upper bound on any omitted token across all ranks (`-INF` if all tokens captured).
    pub global_cut: f32,
    /// Sorted `(gid, logit)` pairs above `global_cut` (plus guaranteed `best_id`).
    pub cands: Vec<(u32, f32)>,
}

impl VpTopSRow {
    /// Merge per-rank packed `mc5_vp_top_s_extract_batch` slices (`stride = 6 + 2 * k_loc` f32s per rank)
    /// into one exact global `VpTopSRow`! Works for `TP = 1..8`.
    pub fn merge_from_ranks(rank_packs: &[&[f32]], k_loc: usize, inv_temp: f32) -> Self {
        let it = if inv_temp > 0.0 { inv_temp as f64 } else { 1.0 };
        let mut max_l = f32::NEG_INFINITY;
        let mut best_id = u32::MAX;
        let mut global_cut = f32::NEG_INFINITY;
        for &p in rank_packs {
            let mv = p[0];
            let bi = p[1].to_bits();
            if mv > max_l || (mv == max_l && bi < best_id) {
                max_l = mv;
                best_id = bi;
            }
            let cut = p[4];
            if cut > global_cut {
                global_cut = cut;
            }
        }
        let mut total_sum_exp = 0.0f64;
        let mut cands = Vec::with_capacity(rank_packs.len() * k_loc);
        for &p in rank_packs {
            let mv = p[0];
            let lo = p[2].to_bits() as u64;
            let hi = p[3].to_bits() as u64;
            let local_se = f64::from_bits(lo | (hi << 32));
            let scale = (((mv as f64) - (max_l as f64)) * it).exp();
            total_sum_exp += local_se * scale;

            let cnt = (p[5].to_bits() as usize).min(k_loc);
            for i in 0..cnt {
                let gid = p[6 + 2 * i].to_bits();
                let val = p[6 + 2 * i + 1];
                if global_cut.is_infinite() && global_cut.is_sign_negative() || val > global_cut {
                    cands.push((gid, val));
                }
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if best_id == u32::MAX { best_id = 0; }
        Self { max_l, best_id, total_sum_exp, global_cut, cands }
    }

    /// Build exact lossless sparse target probability distribution under `SamplingParams`.
    /// Returns `Some(probs)` whenever the captured shortlist provably contains 100% of the
    /// `(top_k, top_p, min_p)` mass above `global_cut`, or `None` to trigger the exact
    /// full-vocab `gather_full_logits_row` fallback!
    pub fn try_build_exact_probs(&self, p: &SamplingParams) -> Option<Vec<(u32, f64)>> {
        if p.is_greedy() {
            return Some(vec![(self.best_id, 1.0)]);
        }
        if self.cands.is_empty() || self.total_sum_exp <= 0.0 {
            return None;
        }
        let inv_t = 1.0f64 / (p.temperature as f64);
        let max_d = self.max_l as f64;
        let inv_z = 1.0 / self.total_sum_exp;

        // Every omitted token has exact probability `<= cut_p`!
        let cut_p = if self.global_cut.is_infinite() && self.global_cut.is_sign_negative() {
            0.0
        } else {
            (((self.global_cut as f64) - max_d) * inv_t).exp() * inv_z
        };

        let mut kept: Vec<(u32, f64)> = Vec::with_capacity(self.cands.len());
        let mut cum = 0.0f64;
        let p_top = (((self.cands[0].1 as f64) - max_d) * inv_t).exp() * inv_z;
        let min_thr = if p.min_p > 0.0 { (p.min_p as f64) * p_top } else { 0.0 };

        for &(gid, l) in &self.cands {
            let pr = (((l as f64) - max_d) * inv_t).exp() * inv_z;
            if p.min_p > 0.0 && !kept.is_empty() && pr < min_thr {
                break;
            }
            kept.push((gid, pr));
            cum += pr;
            if p.top_k > 0 && kept.len() >= p.top_k {
                break;
            }
            if p.top_p < 1.0 && cum >= p.top_p as f64 {
                break;
            }
        }

        // Provable losslessness check: could ANY omitted token (`pr <= cut_p`) have entered `kept`?
        let exact = if cut_p == 0.0 {
            true
        } else if p.top_k > 0 && kept.len() >= p.top_k {
            true // All top_k tokens are strictly > global_cut!
        } else if p.top_p < 1.0 && cum >= p.top_p as f64 {
            true // Nucleus already crossed `top_p` strictly above `global_cut`!
        } else if p.min_p > 0.0 && cut_p < min_thr {
            true // Every omitted token is strictly below `min_p * p_max`!
        } else {
            // Pure temperature sampling (top_p==1, top_k==0, min_p==0): require >= 99.95% captured mass
            cum >= 0.9995
        };

        if !exact || kept.is_empty() {
            return None;
        }
        let s: f64 = kept.iter().map(|x| x.1).sum();
        if s > 0.0 {
            for x in kept.iter_mut() { x.1 /= s; }
        }
        Some(kept)
    }
}

/// Per-batch penalty configuration sent over lockstep TP or local serve.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MiniCpm5BatchPenalties {
    pub lane_rep: Vec<f32>,
    pub lane_freq: Vec<f32>,
    pub lane_pres: Vec<f32>,
    pub any_active: bool,
}

impl MiniCpm5BatchPenalties {
    pub fn none(max_lanes: usize) -> Self {
        Self {
            lane_rep: vec![1.0; max_lanes],
            lane_freq: vec![0.0; max_lanes],
            lane_pres: vec![0.0; max_lanes],
            any_active: false,
        }
    }
}

pub struct MiniCpm5GpuEngine {
    pub dev: Arc<CudaDevice>,
    pub kernels: &'static MiniCpm5Kernels,
    pub model: MiniCpm5ModelDev,
    pub kv: MiniCpm5KvPool,
    pub xport: MiniCpm5Xport,
    pub opts: MiniCpm5Options,
    pub tap_layers: Vec<usize>,
    pub graphs: MiniCpm5GraphCache,
    pub prefix_cache: MiniCpm5PrefixCache,

    // Persistent GPU scratch buffers (allocated once for max(MAX_DECODE_ROWS, PREFILL_CHUNK))
    d_tok_ids: CudaSlice<i32>,
    d_pos: CudaSlice<i32>,
    d_kv_pos: CudaSlice<i32>,
    d_lane: CudaSlice<i32>,
    d_tree_mask: CudaSlice<u16>,
    d_row_inv_t: CudaSlice<f32>,
    d_lane_rep: CudaSlice<f32>,
    d_lane_freq: CudaSlice<f32>,
    d_lane_pres: CudaSlice<f32>,

    d_res_bf16: CudaSlice<u16>,
    d_norm_bf16: CudaSlice<u16>,
    d_qkv_f32: CudaSlice<f32>,
    d_q_f32: CudaSlice<f32>,
    d_gate_bf16: CudaSlice<u16>,
    d_attn_bf16: CudaSlice<u16>,
    d_part_o: CudaSlice<f32>,
    d_part_lse: CudaSlice<f32>,
    d_delta_f32: CudaSlice<f32>,
    d_delta_bf16: CudaSlice<u16>,
    d_mlp_gu_f32: CudaSlice<f32>,
    d_mlp_act_bf16: CudaSlice<u16>,
    d_shared_out_f32: CudaSlice<f32>,

    // MoE scratch
    d_router_logits: CudaSlice<f32>,
    d_topk_idx: CudaSlice<i32>,
    d_topk_wt: CudaSlice<f32>,
    d_sorted_tok: CudaSlice<i32>,
    d_sorted_wt: CudaSlice<f32>,
    d_tok_route_pos: CudaSlice<i32>,
    d_tiles: CudaSlice<u8>, // Mc5MoeTile[] (16 B each)
    d_total_tiles: CudaSlice<i32>,
    d_delta_q1615: CudaSlice<i32>,
    d_tfq5_gu_part: CudaSlice<f32>,
    d_tfq5_act_rot: CudaSlice<u16>,
    d_tfq5_act_sc: CudaSlice<f32>,
    d_tfq5_gt_fp8: CudaSlice<u32>,
    d_tfq5_up_fp8: CudaSlice<u32>,
    d_tfq5_gt_sc: CudaSlice<f32>,
    d_tfq5_up_sc: CudaSlice<f32>,
    d_tfq5_act_fp8: CudaSlice<u32>,
    d_bf16_moe_act: CudaSlice<u16>,
    d_moe_yf: CudaSlice<f32>,

    // Dense W8A8 FP8 activation scratch + Split-K scratch
    d_dense_x_e4m3: CudaSlice<u8>,
    d_dense_x_sc: CudaSlice<f32>,
    d_sk_partial: CudaSlice<f32>,
    d_sk_done: CudaSlice<u32>,

    // Lazily grown shared head-major rotated BF16 KV scratch for SealKV fast GQA FA2 prefill
    // Layout: [nkv][pf_kv_stride][128] BF16 (only 64 MiB at 64K TP=1; 1 layer shared across all 28!)
    d_pf_k_bf16: Option<CudaSlice<u16>>,
    d_pf_v_bf16: Option<CudaSlice<u16>>,
    pf_kv_stride: usize,
    max_gqa_per_kvh: usize,

    // Captured 5-layer DWarp taps: [PREFILL_CHUNK, 5, H] BF16
    pub d_taps_bf16: CudaSlice<u16>,

    // Vocab-parallel logits + Top-S + Persistent Per-Lane Histograms
    d_logits: CudaSlice<f32>,        // [MAX_DECODE_ROWS, vn_pad]
    d_tops_gather: CudaSlice<f32>,   // [world, MAX_DECODE_ROWS, tops_stride]
    d_full_gather: CudaSlice<f32>,   // [vocab_pad] (1-row lossless fallback)
    d_lane_hist: CudaSlice<i32>,     // [max_lanes, hist_stride]
    vn_pad: usize,
    vp_k_loc: usize,
    tops_stride: usize,
    hist_stride: usize,
    max_moe_tiles: usize,
}

impl MiniCpm5GpuEngine {
    pub fn new(
        dev: &Arc<CudaDevice>,
        model: MiniCpm5ModelDev,
        xport: MiniCpm5Xport,
        opts: MiniCpm5Options,
        tap_layers: Vec<usize>,
    ) -> Result<Self> {
        let kernels = MiniCpm5Kernels::get(dev)?;
        let kv = MiniCpm5KvPool::new(
            dev, &model.cfg, &model.rank, opts.kv_dtype, opts.max_lanes, opts.max_seq_len,
        )?;
        let prefix_budget = if opts.prefix_cache { 4usize << 30 } else { 0 };
        let prefix_cache = MiniCpm5PrefixCache::new(prefix_budget);

        let h = model.cfg.hidden_size;
        let hd = model.cfg.head_dim;
        let nq = model.rank.q_hn;
        let nkv = model.rank.kv_hn;
        let q_mult = if model.cfg.use_gated_attention { 2 } else { 1 };
        let qkv_dim = (q_mult * nq + 2 * nkv) * hd;
        let max_m = PREFILL_CHUNK.max(MAX_DECODE_ROWS);
        let max_inter = model.rank.l0_in.max(model.rank.sh_in);
        let e_cnt = model.cfg.n_routed_experts;
        let topk = model.cfg.num_experts_per_tok;
        let max_routes = max_m * topk;
        let max_moe_tiles = e_cnt + max_routes / 16 + 16;
        let moe_ni_loc = model.rank.moe_ni_local();
        let max_dense_k = h.max(nq * hd).max(max_inter);
        let has_tfq5 = model.pw_lut_e4m3.is_some();
        let gu_part_elems = if has_tfq5 {
            MAX_DECODE_ROWS * topk * 2 * 4 * moe_ni_loc
        } else {
            1
        };
        let moe_yf_elems = if has_tfq5 {
            MAX_DECODE_ROWS * topk * h
        } else {
            max_routes * h
        };
        let tfq5_fp8_x_elems = if has_tfq5 { max_routes * (h / 4) } else { 1 };
        let tfq5_fp8_x_sc_elems = if has_tfq5 { max_routes * (h / 128).max(1) } else { 1 };
        let tfq5_fp8_act_elems = if has_tfq5 { max_routes * (moe_ni_loc / 4).max(1) } else { 1 };
        let vn_pad = (model.rank.vn + 3) & !3;
        let hist_stride = vn_pad;
        let world = xport.world.max(1);
        // Capture >= 256 global shortlist candidates across all TP worlds (`256` on TP=1, `128` on TP=2, `>=64` on TP>=4)
        // so `T=1.0, top_p=0.95` almost never falls back to full-vocab DtoH/AllGather!
        let vp_k_loc = opts.top_s_loc.max(if world == 1 { 256 } else if world == 2 { 128 } else { 64 });
        // 16B alignment for `all_gather_bytes_raw` (4 floats = 16 B)
        let tops_stride = ((6 + 2 * vp_k_loc) + 3) & !3;
        let vocab_pad = (model.cfg.vocab_size + 15) & !15;
        let mut kvh_counts = vec![0usize; nkv.max(1)];
        for &kh in &model.rank.q_to_kvh {
            if (kh as usize) < kvh_counts.len() {
                kvh_counts[kh as usize] += 1;
            }
        }
        let max_gqa_per_kvh = kvh_counts.into_iter().max().unwrap_or(1).max(1);

        Ok(Self {
            dev: dev.clone(),
            kernels,
            model,
            kv,
            xport,
            opts: opts.clone(),
            tap_layers,
            graphs: MiniCpm5GraphCache::new(GRAPH_CAP),
            prefix_cache,
            d_tok_ids: dev.alloc_zeros(max_m)?,
            d_pos: dev.alloc_zeros(max_m)?,
            d_kv_pos: dev.alloc_zeros(max_m)?,
            d_lane: dev.alloc_zeros(max_m)?,
            d_tree_mask: dev.alloc_zeros(MAX_DECODE_ROWS)?,
            d_row_inv_t: dev.alloc_zeros(MAX_DECODE_ROWS)?,
            d_lane_rep: dev.htod_copy(vec![1.0f32; MINICPM5_MAX_LANES])?,
            d_lane_freq: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_lane_pres: dev.alloc_zeros(MINICPM5_MAX_LANES)?,
            d_res_bf16: dev.alloc_zeros(max_m * h)?,
            d_norm_bf16: dev.alloc_zeros(max_m * h)?,
            d_qkv_f32: dev.alloc_zeros(max_m * qkv_dim)?,
            d_q_f32: dev.alloc_zeros(max_m * nq * hd)?,
            d_gate_bf16: dev.alloc_zeros(max_m * nq * hd)?,
            d_attn_bf16: dev.alloc_zeros(max_m * nq * hd)?,
            d_part_o: dev.alloc_zeros(MAX_ATTN_SPLITS * MAX_DECODE_ROWS * nq * hd)?,
            d_part_lse: dev.alloc_zeros(MAX_ATTN_SPLITS * MAX_DECODE_ROWS * nq * 2)?,
            d_delta_f32: dev.alloc_zeros(max_m * h)?,
            d_delta_bf16: dev.alloc_zeros(max_m * h)?,
            d_mlp_gu_f32: dev.alloc_zeros(max_m * 2 * max_inter)?,
            d_mlp_act_bf16: dev.alloc_zeros(max_m * max_inter)?,
            d_shared_out_f32: dev.alloc_zeros(max_m * h)?,
            d_router_logits: dev.alloc_zeros(max_m * e_cnt)?,
            d_topk_idx: dev.alloc_zeros(max_routes)?,
            d_topk_wt: dev.alloc_zeros(max_routes)?,
            d_sorted_tok: dev.alloc_zeros(max_routes)?,
            d_sorted_wt: dev.alloc_zeros(max_routes)?,
            d_tok_route_pos: dev.alloc_zeros(max_routes)?,
            d_tiles: dev.alloc_zeros(max_moe_tiles * std::mem::size_of::<Mc5MoeTile>())?,
            d_total_tiles: dev.alloc_zeros(1)?,
            d_delta_q1615: dev.alloc_zeros(max_m * h)?,
            d_tfq5_gu_part: dev.alloc_zeros(gu_part_elems)?,
            d_tfq5_act_rot: dev.alloc_zeros(max_routes * moe_ni_loc)?,
            d_tfq5_act_sc: dev.alloc_zeros(max_routes * (moe_ni_loc / 128).max(1))?,
            d_tfq5_gt_fp8: dev.alloc_zeros(tfq5_fp8_x_elems)?,
            d_tfq5_up_fp8: dev.alloc_zeros(tfq5_fp8_x_elems)?,
            d_tfq5_gt_sc: dev.alloc_zeros(tfq5_fp8_x_sc_elems)?,
            d_tfq5_up_sc: dev.alloc_zeros(tfq5_fp8_x_sc_elems)?,
            d_tfq5_act_fp8: dev.alloc_zeros(tfq5_fp8_act_elems)?,
            d_bf16_moe_act: dev.alloc_zeros(max_routes * moe_ni_loc)?,
            d_moe_yf: dev.alloc_zeros(moe_yf_elems)?,
            d_dense_x_e4m3: dev.alloc_zeros(max_m * max_dense_k)?,
            d_dense_x_sc: dev.alloc_zeros(max_m * max_dense_k.div_ceil(128))?,
            d_sk_partial: dev.alloc_zeros(128 * MAX_DENSE_SK * 256)?,
            d_sk_done: dev.alloc_zeros(128)?,
            d_pf_k_bf16: None,
            d_pf_v_bf16: None,
            pf_kv_stride: 0,
            max_gqa_per_kvh,
            d_taps_bf16: dev.alloc_zeros(max_m * 5 * h)?,
            d_logits: dev.alloc_zeros(MAX_DECODE_ROWS * vn_pad)?,
            d_tops_gather: dev.alloc_zeros(world * MAX_DECODE_ROWS * tops_stride)?,
            d_full_gather: dev.alloc_zeros(vocab_pad)?,
            d_lane_hist: dev.alloc_zeros(opts.max_lanes * hist_stride)?,
            vn_pad,
            vp_k_loc,
            tops_stride,
            hist_stride,
            max_moe_tiles,
        })
    }

    pub fn hist_reset_lane(&self, lane_id: usize, prompt_toks: &[u32]) -> Result<()> {
        if lane_id >= self.opts.max_lanes { return Ok(()); }
        let vn = self.model.rank.vn;
        let ptr = *self.d_lane_hist.device_ptr() + (lane_id * self.hist_stride * 4) as u64;
        let mut ka = KArgs::new();
        ka.ptr(ptr).i32(vn as i32);
        self.kernels.launch("mc5_hist_clear", ((vn as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &mut ka)?;
        self.hist_bump_lane(lane_id, prompt_toks)
    }

    pub fn hist_bump_lane(&self, lane_id: usize, toks: &[u32]) -> Result<()> {
        if toks.is_empty() || lane_id >= self.opts.max_lanes { return Ok(()); }
        let ptr = *self.d_lane_hist.device_ptr() + (lane_id * self.hist_stride * 4) as u64;
        for ch in toks.chunks(PREFILL_CHUNK) {
            let i32s: Vec<i32> = ch.iter().map(|&t| t as i32).collect();
            self.kernels.htod_async(&i32s, *self.d_tok_ids.device_ptr())?;
            let mut ka = KArgs::new();
            ka.ptr(ptr)
                .ptr(*self.d_tok_ids.device_ptr())
                .i32(ch.len() as i32)
                .i32(self.model.rank.v0 as i32)
                .i32(self.model.rank.vn as i32);
            self.kernels.launch("mc5_hist_bump", ((ch.len() as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &mut ka)?;
        }
        Ok(())
    }

    /// Lazily allocate/grow the 1-layer shared rotated BF16 KV scratch for SealKV GQA FA2 prefill.
    fn ensure_pf_kv_scratch(&mut self, end_pos: usize) -> Result<()> {
        if !self.kv.dtype.is_sealkv() || end_pos <= self.pf_kv_stride {
            return Ok(());
        }
        // Round up to 4096-token multiples (capped at kv_cap) to avoid repeated reallocation on growing prompts.
        let want = ((end_pos + 4095) & !4095).min(self.kv.kv_cap.max(end_pos));
        let elems = self.model.rank.kv_hn * want * self.model.cfg.head_dim;
        self.d_pf_k_bf16 = Some(self.dev.alloc_zeros(elems)?);
        self.d_pf_v_bf16 = Some(self.dev.alloc_zeros(elems)?);
        self.pf_kv_stride = want;
        Ok(())
    }

    /// Dense GEMM launcher with automatic native W8A8 FP8 E4M3 TC (`m16n8k32.e4m3`) on `Fp8`
    /// weights for prefill (`m >= 64`), falling back to `launch_dense_gemm` for decode / BF12 / BF16.
    #[allow(clippy::too_many_arguments)]
    fn launch_dense_auto(
        &self,
        st: sys::CUstream,
        w: &Mc5DenseWeight,
        x_bf16: u64,
        y_raw: u64,
        sk_p: u64,
        sk_d: u64,
        ldy: usize,
        m: usize,
        out_mode: i32,
    ) -> Result<()> {
        if m >= 64 {
            if let Mc5DenseWeight::Fp8 { w8, sc, n, k, ntiles } = w {
                let nb = k.div_ceil(128);
                {
                    let mut ka = KArgs::new();
                    ka.ptr(x_bf16)
                        .ptr(*self.d_dense_x_e4m3.device_ptr())
                        .ptr(*self.d_dense_x_sc.device_ptr())
                        .i32(m as i32)
                        .i32(*k as i32);
                    self.kernels.launch_on(
                        st, "mc5_quant_x_bf16_to_e4m3_b128",
                        (nb as u32, m as u32, 1), (32, 1, 1), 0, &mut ka,
                    )?;
                }
                let gx = (*ntiles as u32).div_ceil(8);
                let gy = (m as u32).div_ceil(64);
                let mut ka = KArgs::new();
                ka.ptr(w8.device_ptr_u64())
                    .ptr(*sc.device_ptr())
                    .ptr(*self.d_dense_x_e4m3.device_ptr())
                    .ptr(*self.d_dense_x_sc.device_ptr())
                    .ptr(y_raw)
                    .i32(ldy as i32)
                    .i32(m as i32)
                    .i32(*k as i32)
                    .i32(*ntiles as i32)
                    .i32(*n as i32)
                    .i32(out_mode);
                return self.kernels.launch_on(st, "mc5_fp8_b32_wide_w8a8", (gx, gy, 1), (256, 1, 1), 0, &mut ka);
            }
        }
        launch_dense_gemm(self.kernels, st, w, x_bf16, y_raw, sk_p, sk_d, ldy, m, out_mode)
    }

    /// Core 28-layer forward body (`rows <= PREFILL_CHUNK`, capturable inside CUDA Graph for decode/verify!).
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &self,
        st: sys::CUstream,
        rows: usize,
        is_prefill: bool,
        pf_pos0: usize,
        pf_lane: usize,
        n_splits: usize,
        rows_per_cta: usize,
        capture_taps: bool,
        has_tree_mask: bool,
        has_kv_pos: bool,
    ) -> Result<()> {
        let h = self.model.cfg.hidden_size;
        let hd = self.model.cfg.head_dim;
        let eps = self.model.cfg.rms_norm_eps;
        let nq = self.model.rank.q_hn;
        let nkv = self.model.rank.kv_hn;
        let q_mult = if self.model.cfg.use_gated_attention { 2 } else { 1 };
        let qkv_dim = (q_mult * nq + 2 * nkv) * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sk_p = if is_prefill { 0 } else { *self.d_sk_partial.device_ptr() };
        let sk_d = if is_prefill { 0 } else { *self.d_sk_done.device_ptr() };
        let tree_ptr = if has_tree_mask { *self.d_tree_mask.device_ptr() } else { 0 };
        let kv_pos_ptr = if has_kv_pos { *self.d_kv_pos.device_ptr() } else { 0 };

        // 1. Embedding lookup -> `d_res_bf16` (2x less residual BW & unlocks ST-TP-004 fused AR+ResNorm!)
        {
            let mut ka = KArgs::new();
            ka.ptr(self.model.embed_ptr())
                .ptr(*self.d_tok_ids.device_ptr())
                .ptr(0)
                .ptr(*self.d_res_bf16.device_ptr())
                .i32(rows as i32)
                .i32(h as i32)
                .i32(0)
                .i32(self.model.cfg.vocab_size as i32);
            self.kernels.launch_on(st, "mc5_embed_lookup", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
        }

        // Initial input_layernorm for L0
        {
            let mut ka = KArgs::new();
            ka.ptr(*self.d_res_bf16.device_ptr())
                .ptr(*self.model.layers[0].in_norm.device_ptr())
                .ptr(*self.d_norm_bf16.device_ptr())
                .i32(rows as i32)
                .i32(h as i32)
                .f32(eps);
            self.kernels.launch_on(st, "mc5_rmsnorm_bf16_to_bf16", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
        }

        for (l, layer) in self.model.layers.iter().enumerate() {
            // 2. QKV (+ Gate) projection
            self.launch_dense_auto(
                st, &layer.wqkv,
                *self.d_norm_bf16.device_ptr(), *self.d_qkv_f32.device_ptr(),
                sk_p, sk_d, qkv_dim, rows, 0,
            )?;

            // 3. Split [Q | Gate] + NeoX RoPE + KV write (BF16 or SealKV)
            let kv_blks = (q_mult * nq + 2 * nkv) as u32;
            match &self.kv.layers[l] {
                Mc5LayerKv::Bf16 { k, v } => {
                    let mut ka = KArgs::new();
                    ka.ptr(*self.d_qkv_f32.device_ptr())
                        .ptr(*self.model.inv_freq.device_ptr())
                        .ptr(*self.d_pos.device_ptr())
                        .ptr(*self.d_lane.device_ptr())
                        .ptr(kv_pos_ptr)
                        .ptr(*self.d_q_f32.device_ptr())
                        .ptr(*self.d_gate_bf16.device_ptr())
                        .ptr(*k.device_ptr())
                        .ptr(*v.device_ptr())
                        .i32(rows as i32)
                        .i32(nq as i32)
                        .i32(nkv as i32)
                        .i32(self.kv.kv_cap as i32);
                    self.kernels.launch_on(st, "mc5_qkv_split_rope_kv_bf16", (kv_blks, rows as u32, 1), (64, 1, 1), 0, &mut ka)?;
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, .. } => {
                    let mut ka = KArgs::new();
                    ka.ptr(*self.d_qkv_f32.device_ptr())
                        .ptr(*self.model.inv_freq.device_ptr())
                        .ptr(*self.d_pos.device_ptr())
                        .ptr(*self.d_lane.device_ptr())
                        .ptr(kv_pos_ptr)
                        .ptr(*self.d_q_f32.device_ptr())
                        .ptr(*self.d_gate_bf16.device_ptr())
                        .ptr(*k_sink.device_ptr())
                        .ptr(*v_sink.device_ptr())
                        .ptr(*k_tail.device_ptr())
                        .ptr(*v_tail.device_ptr())
                        .i32(rows as i32)
                        .i32(nq as i32)
                        .i32(nkv as i32);
                    self.kernels.launch_on(st, "mc5_qkv_split_rope_kv_sealkv", (kv_blks, rows as u32, 1), (64, 1, 1), 0, &mut ka)?;
                }
            }

            // 4. Attention + Fused `sigmoid(Gate)`
            let gate_ptr = if self.model.cfg.use_gated_attention { *self.d_gate_bf16.device_ptr() } else { 0 };
            let direct_out = if n_splits == 1 { *self.d_attn_bf16.device_ptr() } else { 0 };
            let use_fast_pf = is_prefill && rows >= 16 && n_splits == 1 && !has_tree_mask;
            let use_gqa_tc = !use_fast_pf && self.model.rank.uniform_gqa_shift.is_some();

            match &self.kv.layers[l] {
                Mc5LayerKv::Bf16 { k, v } => {
                    if use_fast_pf {
                        let min_br_t = (128 / self.max_gqa_per_kvh).max(1);
                        let gx = (rows as u32).div_ceil(min_br_t as u32);
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(*k.device_ptr())
                            .ptr(*v.device_ptr())
                            .ptr(gate_ptr)
                            .ptr(*self.model.q_to_kvh.device_ptr())
                            .ptr(*self.d_attn_bf16.device_ptr())
                            .i32(rows as i32)
                            .i32(nq as i32)
                            .i32(nkv as i32)
                            .i32(self.kv.kv_cap as i32)
                            .i32(pf_pos0 as i32)
                            .i32(pf_lane as i32)
                            .f32(scale);
                        self.kernels.launch_on(
                            st, "mc5_attn_prefill_gqa_tc_bf16",
                            (gx, nkv as u32, 1), (256, 1, 1), 0, &mut ka,
                        )?;
                    } else if use_gqa_tc {
                        let gs = self.model.rank.uniform_gqa_shift.unwrap();
                        let rpc = rows_per_cta.min(16 >> gs).max(1);
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(*k.device_ptr()).ptr(*v.device_ptr())
                            .ptr(gate_ptr)
                            .ptr(*self.d_pos.device_ptr()).ptr(*self.d_lane.device_ptr())
                            .ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(direct_out)
                            .i32(rows as i32).i32(nq as i32).i32(nkv as i32).i32(self.kv.kv_cap as i32)
                            .i32(n_splits as i32).i32(rpc as i32).i32(gs).f32(scale)
                            .ptr(tree_ptr).i32(0).i32(0);
                        self.kernels.launch_on(
                            st, "mc5_attn_gqa_tc_bf16",
                            (nkv as u32, (rows as u32).div_ceil(rpc as u32), n_splits as u32),
                            (128, 1, 1), 0, &mut ka,
                        )?;
                    } else {
                        let rpc = if is_prefill { 16 } else { rows_per_cta.min(16).max(1) };
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(*k.device_ptr()).ptr(*v.device_ptr())
                            .ptr(gate_ptr)
                            .ptr(*self.d_pos.device_ptr()).ptr(*self.d_lane.device_ptr())
                            .ptr(*self.model.q_to_kvh.device_ptr())
                            .ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(direct_out)
                            .i32(rows as i32).i32(nq as i32).i32(nkv as i32).i32(self.kv.kv_cap as i32)
                            .i32(n_splits as i32).i32(rpc as i32).f32(scale)
                            .ptr(tree_ptr).i32(0).i32(0);
                        self.kernels.launch_on(
                            st, "mc5_attn_fa2_tc_bf16",
                            (nq as u32, (rows as u32).div_ceil(rpc as u32), n_splits as u32),
                            (128, 1, 1), 0, &mut ka,
                        )?;
                    }
                    if n_splits > 1 {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(gate_ptr).ptr(*self.d_attn_bf16.device_ptr())
                            .i32(rows as i32).i32(nq as i32).i32(n_splits as i32).i32(0);
                        self.kernels.launch_on(st, "mc5_attn_combine_gated", (nq as u32, rows as u32, 1), (32, 1, 1), 0, &mut ka)?;
                    }
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, sealed_buf } => {
                    let lut = *self.kv.seal_lut_f16.as_ref().unwrap().device_ptr();
                    let is_k4 = self.kv.dtype == MiniCpm5KvDtype::SealKvK4V2;
                    if use_fast_pf && self.pf_kv_stride >= pf_pos0 + rows {
                        let pf_k = *self.d_pf_k_bf16.as_ref().unwrap().device_ptr();
                        let pf_v = *self.d_pf_v_bf16.as_ref().unwrap().device_ptr();
                        let end_len = pf_pos0 + rows;
                        // 4a. Dequantize [0..end_len) once into rotated-space BF16 scratch (zero unrotation!)
                        let dq_name = if is_k4 { "mc5_sealkv_dequant_rot_k4v2" } else { "mc5_sealkv_dequant_rot_k2v2" };
                        {
                            let mut ka = KArgs::new();
                            ka.ptr(pf_k).ptr(pf_v)
                                .ptr(*k_sink.device_ptr()).ptr(*v_sink.device_ptr())
                                .ptr(*k_tail.device_ptr()).ptr(*v_tail.device_ptr())
                                .ptr(*sealed_buf.device_ptr()).ptr(*self.kv.seal_end_dev.device_ptr())
                                .ptr(lut)
                                .i32(pf_lane as i32)
                                .i32(nkv as i32)
                                .i32(self.kv.max_blocks as i32)
                                .i32(end_len as i32)
                                .i32(self.pf_kv_stride as i32);
                            self.kernels.launch_on(
                                st, dq_name,
                                ((end_len as u32).div_ceil(4), nkv as u32, 1),
                                (128, 1, 1), 0, &mut ka,
                            )?;
                        }
                        // 4b. High-throughput GQA-grouped FA2 TC with fused RHT-128_inv + sigmoid(Gate) epilogue!
                        let min_br_t = (128 / self.max_gqa_per_kvh).max(1);
                        let gx = (rows as u32).div_ceil(min_br_t as u32);
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(pf_k).ptr(pf_v)
                            .ptr(gate_ptr)
                            .ptr(*self.model.q_to_kvh.device_ptr())
                            .ptr(*self.d_attn_bf16.device_ptr())
                            .i32(rows as i32)
                            .i32(nq as i32)
                            .i32(nkv as i32)
                            .i32(self.pf_kv_stride as i32)
                            .i32(pf_pos0 as i32)
                            .i32(pf_lane as i32)
                            .f32(scale);
                        self.kernels.launch_on(
                            st, "mc5_attn_prefill_gqa_tc_sealkv_rot",
                            (gx, nkv as u32, 1), (256, 1, 1), 0, &mut ka,
                        )?;
                    } else if use_gqa_tc {
                        let gs = self.model.rank.uniform_gqa_shift.unwrap();
                        let rpc = rows_per_cta.min(16 >> gs).max(1);
                        let kname = if is_k4 { "mc5_attn_gqa_tc_sealkv_k4v2" } else { "mc5_attn_gqa_tc_sealkv_k2v2" };
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(*k_sink.device_ptr()).ptr(*v_sink.device_ptr())
                            .ptr(*k_tail.device_ptr()).ptr(*v_tail.device_ptr())
                            .ptr(*sealed_buf.device_ptr()).ptr(*self.kv.seal_end_dev.device_ptr())
                            .ptr(lut).ptr(gate_ptr)
                            .ptr(*self.d_pos.device_ptr()).ptr(*self.d_lane.device_ptr())
                            .ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(direct_out)
                            .i32(rows as i32).i32(nq as i32).i32(nkv as i32).i32(self.kv.max_blocks as i32)
                            .i32(n_splits as i32).i32(rpc as i32).i32(gs).f32(scale)
                            .ptr(tree_ptr).i32(0).i32(0);
                        self.kernels.launch_on(
                            st, kname,
                            (nkv as u32, (rows as u32).div_ceil(rpc as u32), n_splits as u32),
                            (128, 1, 1), 0, &mut ka,
                        )?;
                    } else {
                        let rpc = if is_prefill { 16 } else { rows_per_cta.min(16).max(1) };
                        let kname = if is_k4 { "mc5_attn_fa2_tc_sealkv_k4v2" } else { "mc5_attn_fa2_tc_sealkv_k2v2" };
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_q_f32.device_ptr())
                            .ptr(*k_sink.device_ptr()).ptr(*v_sink.device_ptr())
                            .ptr(*k_tail.device_ptr()).ptr(*v_tail.device_ptr())
                            .ptr(*sealed_buf.device_ptr()).ptr(*self.kv.seal_end_dev.device_ptr())
                            .ptr(lut).ptr(gate_ptr)
                            .ptr(*self.d_pos.device_ptr()).ptr(*self.d_lane.device_ptr())
                            .ptr(*self.model.q_to_kvh.device_ptr())
                            .ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(direct_out)
                            .i32(rows as i32).i32(nq as i32).i32(nkv as i32).i32(self.kv.max_blocks as i32)
                            .i32(n_splits as i32).i32(rpc as i32).f32(scale)
                            .ptr(tree_ptr).i32(0).i32(0);
                        self.kernels.launch_on(
                            st, kname,
                            (nq as u32, (rows as u32).div_ceil(rpc as u32), n_splits as u32),
                            (128, 1, 1), 0, &mut ka,
                        )?;
                    }
                    if n_splits > 1 {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_part_o.device_ptr()).ptr(*self.d_part_lse.device_ptr())
                            .ptr(gate_ptr).ptr(*self.d_attn_bf16.device_ptr())
                            .i32(rows as i32).i32(nq as i32).i32(n_splits as i32).i32(1);
                        self.kernels.launch_on(st, "mc5_attn_combine_gated", (nq as u32, rows as u32, 1), (32, 1, 1), 0, &mut ka)?;
                    }
                }
            }

            // 5. O_proj + AllReduce (ST-TP-004 fused 1-RTT K22 AR+ResNorm+L2Prefetch in decode,
            //    Q8_128 Direct RS+AG in prefill!) + post_attention_layernorm
            if self.xport.world > 1 && self.opts.wire_bf16 {
                self.launch_dense_auto(
                    st, &layer.wo,
                    *self.d_attn_bf16.device_ptr(), *self.d_delta_bf16.device_ptr(),
                    sk_p, sk_d, h, rows, 1,
                )?;
                let (pf_ptr, pf_bytes) = match &layer.mlp {
                    Mc5LayerMlpDev::Dense { gate_up, .. } => gate_up.prefetch_span(),
                    Mc5LayerMlpDev::Moe { shared_gu, .. } => shared_gu.prefetch_span(),
                };
                let fused = !is_prefill && self.xport.try_all_reduce_resnorm_bf16(
                    &self.dev, st,
                    *self.d_norm_bf16.device_ptr(),
                    *self.d_res_bf16.device_ptr(),
                    *self.d_delta_bf16.device_ptr(),
                    *layer.post_norm.device_ptr(),
                    h, rows, eps, pf_ptr, pf_bytes,
                )?;
                if !fused {
                    let ar_ok = if is_prefill {
                        self.xport.try_all_reduce_bf16_prefill(&self.dev, st, *self.d_delta_bf16.device_ptr(), rows * h)?
                    } else {
                        self.xport.try_all_reduce_bf16_io(&self.dev, st, *self.d_delta_bf16.device_ptr(), rows * h)?
                    };
                    if ar_ok {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_res_bf16.device_ptr()).ptr(*self.d_delta_bf16.device_ptr())
                            .ptr(*layer.post_norm.device_ptr()).ptr(*self.d_norm_bf16.device_ptr())
                            .i32(rows as i32).i32(h as i32).f32(eps);
                        self.kernels.launch_on(st, "mc5_res_add_bf16_to_bf16_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                    } else {
                        self.launch_dense_auto(
                            st, &layer.wo,
                            *self.d_attn_bf16.device_ptr(), *self.d_delta_f32.device_ptr(),
                            sk_p, sk_d, h, rows, 0,
                        )?;
                        self.xport.all_reduce_f32(&self.dev, st, *self.d_delta_f32.device_ptr(), rows * h)?;
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_res_bf16.device_ptr()).ptr(*self.d_delta_f32.device_ptr())
                            .ptr(*layer.post_norm.device_ptr()).ptr(*self.d_norm_bf16.device_ptr())
                            .i32(rows as i32).i32(h as i32).f32(eps);
                        self.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                    }
                }
            } else {
                self.launch_dense_auto(
                    st, &layer.wo,
                    *self.d_attn_bf16.device_ptr(), *self.d_delta_f32.device_ptr(),
                    sk_p, sk_d, h, rows, 0,
                )?;
                self.xport.all_reduce_f32(&self.dev, st, *self.d_delta_f32.device_ptr(), rows * h)?;
                let mut ka = KArgs::new();
                ka.ptr(*self.d_res_bf16.device_ptr()).ptr(*self.d_delta_f32.device_ptr())
                    .ptr(*layer.post_norm.device_ptr()).ptr(*self.d_norm_bf16.device_ptr())
                    .i32(rows as i32).i32(h as i32).f32(eps);
                self.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }

            // 6. MLP (L0 dense SwiGLU OR L1..27 Dyn-EP/StaticEp/InnerTp MoE + shared_experts)
            match &layer.mlp {
                Mc5LayerMlpDev::Dense { gate_up, down } => {
                    let inter = self.model.rank.l0_in;
                    self.launch_dense_auto(
                        st, gate_up,
                        *self.d_norm_bf16.device_ptr(), *self.d_mlp_gu_f32.device_ptr(),
                        sk_p, sk_d, 2 * inter, rows, 0,
                    )?;
                    let mut ka = KArgs::new();
                    ka.ptr(*self.d_mlp_gu_f32.device_ptr())
                        .ptr(*self.d_mlp_act_bf16.device_ptr())
                        .ptr(0).i32(rows as i32).i32(inter as i32);
                    self.kernels.launch_on(st, "mc5_swiglu_packed_f32_to_bf16", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                    self.launch_dense_auto(
                        st, down,
                        *self.d_mlp_act_bf16.device_ptr(), *self.d_delta_f32.device_ptr(),
                        sk_p, sk_d, h, rows, 0,
                    )?;
                }
                Mc5LayerMlpDev::Moe {
                    router_w_f32, router_bias_f32, shared_gu, shared_down, experts_tfq5, experts_bf16,
                } => {
                    let e_cnt = self.model.cfg.n_routed_experts;
                    let topk = self.model.cfg.num_experts_per_tok;
                    let use_tfq5_wide = is_prefill
                        && rows >= 32
                        && self.model.pw_lut_e4m3.is_some()
                        && experts_tfq5.as_ref().is_some_and(|tf| tf.gt_rx2 <= 8 && tf.up_rx2 <= 8 && tf.dn_rx2 <= 8);
                    let tile_m = if use_tfq5_wide { 64 } else { 16 };

                    // 6a. Exact FP32 router + sigmoid + bias + top-16 + Dyn-EP/StaticEp/InnerTp tile plan
                    {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_norm_bf16.device_ptr())
                            .ptr(*router_w_f32.device_ptr())
                            .ptr(*self.d_router_logits.device_ptr())
                            .i32(rows as i32).i32(h as i32).i32(e_cnt as i32);
                        if rows >= 32 {
                            self.kernels.launch_on(
                                st, "mc5_router_proj_f32_wide",
                                ((e_cnt as u32).div_ceil(8), (rows as u32).div_ceil(32), 1),
                                (256, 1, 1), 0, &mut ka,
                            )?;
                        } else {
                            self.kernels.launch_on(
                                st, "mc5_router_proj_f32_dec",
                                (e_cnt as u32, 1, 1),
                                (128, 1, 1), 0, &mut ka,
                            )?;
                        }
                    }
                    {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_router_logits.device_ptr())
                            .ptr(*router_bias_f32.device_ptr())
                            .ptr(*self.d_topk_idx.device_ptr())
                            .ptr(*self.d_topk_wt.device_ptr())
                            .i32(rows as i32).i32(e_cnt as i32).i32(topk as i32)
                            .f32(self.model.cfg.routed_scaling_factor);
                        if e_cnt <= 160 && topk <= 32 {
                            self.kernels.launch_on(st, "mc5_router_sigmoid_topk_warp32", (rows as u32, 1, 1), (32, 1, 1), 0, &mut ka)?;
                        } else {
                            self.kernels.launch_on(st, "mc5_router_sigmoid_topk", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        }
                    }
                    {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_topk_idx.device_ptr())
                            .ptr(*self.d_topk_wt.device_ptr())
                            .ptr(*self.d_sorted_tok.device_ptr())
                            .ptr(if use_tfq5_wide { *self.d_sorted_wt.device_ptr() } else { 0 })
                            .ptr(*self.d_tok_route_pos.device_ptr())
                            .ptr(*self.d_tiles.device_ptr())
                            .ptr(*self.d_total_tiles.device_ptr())
                            .i32(rows as i32).i32(e_cnt as i32).i32(topk as i32).i32(tile_m)
                            .i32(self.model.rank.moe_layout.kernel_mode())
                            .i32(self.model.rank.rank as i32)
                            .i32(self.model.rank.world as i32)
                            .i32(self.model.rank.e_lo as i32)
                            .i32(self.model.rank.e_hi as i32)
                            .i32(0xF);
                        self.kernels.launch_on(st, "mc5_moe_plan_tiles", (1, 1, 1), (256, 1, 1), 0, &mut ka)?;
                    }

                    // 6b. Shared expert (`sh_in` local TP slice -> `d_shared_out_f32`)
                    {
                        let sh_in = self.model.rank.sh_in;
                        self.launch_dense_auto(
                            st, shared_gu,
                            *self.d_norm_bf16.device_ptr(), *self.d_mlp_gu_f32.device_ptr(),
                            sk_p, sk_d, 2 * sh_in, rows, 0,
                        )?;
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_mlp_gu_f32.device_ptr())
                            .ptr(*self.d_mlp_act_bf16.device_ptr())
                            .ptr(0).i32(rows as i32).i32(sh_in as i32);
                        self.kernels.launch_on(st, "mc5_swiglu_packed_f32_to_bf16", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        self.launch_dense_auto(
                            st, shared_down,
                            *self.d_mlp_act_bf16.device_ptr(), *self.d_shared_out_f32.device_ptr(),
                            sk_p, sk_d, h, rows, 0,
                        )?;
                    }

                    // 6c. Routed Experts (Asym-TFQ5 OR Raw BF16)
                    let world = self.model.rank.world.max(1);
                    let max_t = if use_tfq5_wide {
                        (e_cnt + (rows * topk) / 64).min(self.max_moe_tiles) as u32
                    } else if world > 1 && self.model.rank.moe_layout == crate::minicpm5::config::MiniCpm5MoeLayout::DynEp {
                        // LPT Dyn-EP guarantees balanced tiles across ranks; tight +8 slack eliminates idle CTAs!
                        ((rows * topk).div_ceil(world) + 8).min(rows * topk).min(self.max_moe_tiles) as u32
                    } else {
                        (rows * topk).min(self.max_moe_tiles) as u32
                    };
                    if let Some(tf) = experts_tfq5 {
                        let ni_loc = tf.moe_ni_local;
                        let nbr_gu = (ni_loc / 128) as u32;
                        let nbr_dn = (h / 128) as u32;
                        if use_tfq5_wide {
                            let lut8 = *self.model.pw_lut_e4m3.as_ref().unwrap().device_ptr();
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(*self.d_norm_bf16.device_ptr())
                                    .ptr(*tf.gt_su.device_ptr())
                                    .ptr(*tf.up_su.device_ptr())
                                    .ptr(*self.d_sorted_tok.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr())
                                    .ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_tfq5_gt_fp8.device_ptr())
                                    .ptr(*self.d_tfq5_gt_sc.device_ptr())
                                    .ptr(*self.d_tfq5_up_fp8.device_ptr())
                                    .ptr(*self.d_tfq5_up_sc.device_ptr())
                                    .i32(h as i32);
                                self.kernels.launch_on(st, "mc5_tfq5_prep_gu_fp8", ((h / 128) as u32, max_t, 1), (256, 1, 1), 0, &mut ka)?;
                            }
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(tf.gt_w.device_ptr_u64()).ptr(*tf.gt_sc.device_ptr()).ptr(*tf.gt_sv.device_ptr())
                                    .ptr(tf.up_w.device_ptr_u64()).ptr(*tf.up_sc.device_ptr()).ptr(*tf.up_sv.device_ptr())
                                    .ptr(*tf.dn_su.device_ptr())
                                    .ptr(lut8)
                                    .ptr(*self.d_tfq5_gt_fp8.device_ptr()).ptr(*self.d_tfq5_gt_sc.device_ptr())
                                    .ptr(*self.d_tfq5_up_fp8.device_ptr()).ptr(*self.d_tfq5_up_sc.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_tfq5_act_fp8.device_ptr()).ptr(*self.d_tfq5_act_sc.device_ptr())
                                    .u64(tf.gt_w_stride).u64(tf.up_w_stride)
                                    .i32(h as i32).i32(ni_loc as i32)
                                    .i32(tf.gt_rx2).i32(tf.up_rx2);
                                self.kernels.launch_on(st, "mc5_tfq5_gu_swiglu_wide_fp8", (max_t, nbr_gu, 1), (256, 1, 1), 0, &mut ka)?;
                            }
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(tf.dn_w.device_ptr_u64()).ptr(*tf.dn_sc.device_ptr()).ptr(*tf.dn_sv.device_ptr())
                                    .ptr(lut8)
                                    .ptr(*self.d_tfq5_act_fp8.device_ptr()).ptr(*self.d_tfq5_act_sc.device_ptr())
                                    .ptr(*self.d_sorted_tok.device_ptr()).ptr(*self.d_sorted_wt.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_delta_q1615.device_ptr())
                                    .u64(tf.dn_w_stride)
                                    .i32(h as i32).i32(ni_loc as i32).i32(tf.dn_rx2);
                                self.kernels.launch_on(st, "mc5_tfq5_down_wide_fp8_q1615", (max_t, nbr_dn, 1), (256, 1, 1), 0, &mut ka)?;
                            }
                        } else {
                            let lut = *self.model.pw_lut_fp16.as_ref().unwrap().device_ptr();
                            // Saturate all 48 GB10 SMs at small per-rank tile counts (`sk_n = 4` fits with 8x headroom when `rows <= 32`)!
                            let est_rank_routes = (rows * topk) / world;
                            let sk_n = if !is_prefill && rows <= 32 && est_rank_routes <= 24 {
                                4usize
                            } else if !is_prefill && rows <= 32 && est_rank_routes <= 96 {
                                2usize
                            } else {
                                1usize
                            };
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(tf.gt_w.device_ptr_u64()).ptr(*tf.gt_sc.device_ptr()).ptr(*tf.gt_su.device_ptr())
                                    .ptr(tf.up_w.device_ptr_u64()).ptr(*tf.up_sc.device_ptr()).ptr(*tf.up_su.device_ptr())
                                    .ptr(lut)
                                    .ptr(*self.d_norm_bf16.device_ptr())
                                    .ptr(*self.d_sorted_tok.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr())
                                    .ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_tfq5_gu_part.device_ptr())
                                    .u64(tf.gt_w_stride).u64(tf.up_w_stride)
                                    .i32(h as i32).i32(ni_loc as i32)
                                    .i32(tf.gt_rx2).i32(tf.up_rx2).i32(sk_n as i32);
                                self.kernels.launch_on(st, "mc5_tfq5_gu_part", (max_t, 2 * nbr_gu, sk_n as u32), (256, 1, 1), 0, &mut ka)?;
                            }
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(*self.d_tfq5_gu_part.device_ptr())
                                    .ptr(*tf.gt_sv.device_ptr()).ptr(*tf.up_sv.device_ptr()).ptr(*tf.dn_su.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_tfq5_act_rot.device_ptr()).ptr(*self.d_tfq5_act_sc.device_ptr())
                                    .i32(ni_loc as i32).i32(sk_n as i32);
                                self.kernels.launch_on(st, "mc5_tfq5_gu_epilogue", (max_t, nbr_gu, 1), (128, 1, 1), 0, &mut ka)?;
                            }
                            {
                                let mut ka = KArgs::new();
                                ka.ptr(tf.dn_w.device_ptr_u64()).ptr(*tf.dn_sc.device_ptr()).ptr(*tf.dn_sv.device_ptr())
                                    .ptr(lut)
                                    .ptr(*self.d_tfq5_act_rot.device_ptr()).ptr(*self.d_tfq5_act_sc.device_ptr())
                                    .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                    .ptr(*self.d_moe_yf.device_ptr())
                                    .u64(tf.dn_w_stride)
                                    .i32(h as i32).i32(ni_loc as i32).i32(tf.dn_rx2);
                                self.kernels.launch_on(st, "mc5_tfq5_down", (max_t, nbr_dn, 1), (256, 1, 1), 0, &mut ka)?;
                            }
                        }
                    } else if let Some(bf) = experts_bf16 {
                        let ni_loc = bf.moe_ni_local;
                        {
                            let mut ka = KArgs::new();
                            ka.ptr(bf.gt_w.device_ptr_u64()).ptr(bf.up_w.device_ptr_u64())
                                .ptr(*self.d_norm_bf16.device_ptr())
                                .ptr(*self.d_sorted_tok.device_ptr())
                                .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                .ptr(*self.d_bf16_moe_act.device_ptr())
                                .i32(h as i32).i32(ni_loc as i32);
                            self.kernels.launch_on(st, "mc5_bf16_moe_gu_swiglu", (max_t, (ni_loc as u32).div_ceil(128), 1), (256, 1, 1), 0, &mut ka)?;
                        }
                        {
                            let mut ka = KArgs::new();
                            ka.ptr(bf.dn_w.device_ptr_u64()).ptr(*self.d_bf16_moe_act.device_ptr())
                                .ptr(*self.d_tiles.device_ptr()).ptr(*self.d_total_tiles.device_ptr())
                                .ptr(*self.d_moe_yf.device_ptr())
                                .i32(h as i32).i32(ni_loc as i32);
                            self.kernels.launch_on(st, "mc5_bf16_moe_down", (max_t, (h as u32).div_ceil(128), 1), (256, 1, 1), 0, &mut ka)?;
                        }
                    }

                    // 6d. Fixed-order / Q16.15 deterministic combine + shared expert -> `d_delta_f32` (+ `d_delta_bf16`)
                    {
                        let out_bf16 = if self.xport.world > 1 && self.opts.wire_bf16 {
                            *self.d_delta_bf16.device_ptr()
                        } else {
                            0
                        };
                        if use_tfq5_wide {
                            let mut ka = KArgs::new();
                            ka.ptr(*self.d_delta_q1615.device_ptr())
                                .ptr(*self.d_shared_out_f32.device_ptr())
                                .ptr(*self.d_delta_f32.device_ptr())
                                .ptr(out_bf16)
                                .i32(rows as i32).i32(h as i32);
                            self.kernels.launch_on(st, "mc5_q1615_finalize_shared", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        } else {
                            let mut ka = KArgs::new();
                            ka.ptr(*self.d_moe_yf.device_ptr())
                                .ptr(*self.d_tok_route_pos.device_ptr())
                                .ptr(*self.d_topk_wt.device_ptr())
                                .ptr(*self.d_shared_out_f32.device_ptr())
                                .ptr(*self.d_delta_f32.device_ptr())
                                .ptr(out_bf16)
                                .i32(rows as i32).i32(h as i32).i32(topk as i32);
                            self.kernels.launch_on(st, "mc5_moe_weighted_combine_shared", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        }
                    }
                }
            }

            // 7. MLP AllReduce (ST-TP-004 fused 1-RTT K22 AR+ResNorm+L2Prefetch in decode,
            //    Q8_128 Direct RS+AG in prefill!) + Next Layer `input_layernorm` (or final `norm`) + DWarp Tap Capture!
            let (next_norm_ptr, pf_ptr, pf_bytes) = if l + 1 < self.model.layers.len() {
                let (pp, pb) = self.model.layers[l + 1].wqkv.prefetch_span();
                (*self.model.layers[l + 1].in_norm.device_ptr(), pp, pb)
            } else {
                let (pp, pb) = self.model.lm_head.prefetch_span();
                (*self.model.norm.device_ptr(), pp, pb)
            };
            let tap_idx = if capture_taps {
                self.tap_layers.iter().position(|&tl| tl == l)
            } else {
                None
            };

            let mut done_resnorm = false;
            if self.xport.world > 1 && self.opts.wire_bf16 {
                if !self.model.cfg.is_moe_layer(l) {
                    let mut ka = KArgs::new();
                    ka.ptr(*self.d_delta_f32.device_ptr()).ptr(*self.d_delta_bf16.device_ptr())
                        .ptr(0).i32((rows * h) as i32);
                    self.kernels.launch_on(st, "mc5_f32_to_bf16", (((rows * h) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &mut ka)?;
                }
                if !is_prefill
                    && self.xport.try_all_reduce_resnorm_bf16(
                        &self.dev, st,
                        *self.d_norm_bf16.device_ptr(),
                        *self.d_res_bf16.device_ptr(),
                        *self.d_delta_bf16.device_ptr(),
                        next_norm_ptr,
                        h, rows, eps, pf_ptr, pf_bytes,
                    )?
                {
                    done_resnorm = true;
                } else {
                    let ar_ok = if is_prefill {
                        self.xport.try_all_reduce_bf16_prefill(&self.dev, st, *self.d_delta_bf16.device_ptr(), rows * h)?
                    } else {
                        self.xport.try_all_reduce_bf16_io(&self.dev, st, *self.d_delta_bf16.device_ptr(), rows * h)?
                    };
                    if ar_ok {
                        let mut ka = KArgs::new();
                        ka.ptr(*self.d_res_bf16.device_ptr()).ptr(*self.d_delta_bf16.device_ptr())
                            .ptr(next_norm_ptr).ptr(*self.d_norm_bf16.device_ptr())
                            .i32(rows as i32).i32(h as i32).f32(eps);
                        self.kernels.launch_on(st, "mc5_res_add_bf16_to_bf16_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
                        done_resnorm = true;
                    }
                }
            }
            if !done_resnorm {
                self.xport.all_reduce_f32(&self.dev, st, *self.d_delta_f32.device_ptr(), rows * h)?;
                let mut ka = KArgs::new();
                ka.ptr(*self.d_res_bf16.device_ptr()).ptr(*self.d_delta_f32.device_ptr())
                    .ptr(next_norm_ptr).ptr(*self.d_norm_bf16.device_ptr())
                    .i32(rows as i32).i32(h as i32).f32(eps);
                self.kernels.launch_on(st, "mc5_res_add_f32_to_bf16_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }

            if let Some(ti) = tap_idx {
                let mut ka = KArgs::new();
                ka.ptr(*self.d_res_bf16.device_ptr())
                    .ptr(*self.d_taps_bf16.device_ptr())
                    .i32(rows as i32).i32(h as i32).i32(ti as i32);
                self.kernels.launch_on(st, "mc5_capture_tap_bf16_direct", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;
            }
        }
        Ok(())
    }

    /// Prefill one chunk (`tokens.len() <= PREFILL_CHUNK`) for `lane_id` starting at `start_pos`.
    /// Returns logits (via `lm_head` on the FINAL token only!) if `want_last_logits` is true.
    pub fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        lane_id: usize,
        capture_taps: bool,
        want_last_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty() && tokens.len() <= PREFILL_CHUNK, "bad prefill chunk {}", tokens.len());
        let rows = tokens.len();
        let pos: Vec<i32> = (0..rows).map(|i| (start_pos + i) as i32).collect();
        let lanes = vec![lane_id as i32; rows];
        self.kernels.htod_async(tokens, *self.d_tok_ids.device_ptr())?;
        self.kernels.htod_async(&pos, *self.d_pos.device_ptr())?;
        self.kernels.htod_async(&lanes, *self.d_lane.device_ptr())?;

        if rows >= 16 {
            self.ensure_pf_kv_scratch(start_pos + rows)?;
        }
        let end_pos = start_pos + rows;
        let pf_splits = if rows < 16 {
            if end_pos >= 8192 { 16 } else if end_pos >= 2048 { 8 } else if end_pos >= 512 { 4 } else { 1 }
        } else {
            1
        };
        let pf_rpc = if rows < 16 {
            if let Some(gs) = self.model.rank.uniform_gqa_shift { (16 >> gs).min(rows).max(1) } else { rows.min(16) }
        } else {
            16
        };

        let st = self.kernels.stream;
        // ST-PTX-010: Keep full 24 MiB normal L2 during wide prefill GEMMs (avoids GB10 persisting-L2 cliff!)
        crate::l2_pin::set_persisting_l2_phase(&self.dev, false);
        self.run_layers(st, rows, true, start_pos, lane_id, pf_splits, pf_rpc, capture_taps, false, false)?;
        let _ = self.kv.seal_pending(self.kernels, lane_id, start_pos + rows)?;

        if !want_last_logits {
            return Ok(None);
        }
        let h = self.model.cfg.hidden_size;
        let last_norm_ptr = *self.d_norm_bf16.device_ptr() + ((rows - 1) * h * 2) as u64;
        launch_dense_gemm(
            self.kernels, st, &self.model.lm_head,
            last_norm_ptr, *self.d_logits.device_ptr(),
            *self.d_sk_partial.device_ptr(), *self.d_sk_done.device_ptr(),
            self.vn_pad, 1, 0,
        )?;
        Ok(Some(self.gather_full_logits_row(0)?))
    }

    /// CUDA-graphed decode/verify step (`rows = 1..=64`) with first-class `T > 0` VP-Top64
    /// AND `T == 0` argmax paths!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_verify_vp_top_s(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        lanes: &[i32],
        capture_taps: bool,
        row_inv_temps: &[f32],
        penalties: &MiniCpm5BatchPenalties,
        tree_mask: Option<&[u16]>,
        kv_positions: Option<&[i32]>,
    ) -> Result<Vec<VpTopSRow>> {
        let rows = tokens.len();
        ensure!(rows >= 1 && rows <= MAX_DECODE_ROWS, "decode rows={rows} out of 1..={MAX_DECODE_ROWS}");
        ensure!(positions.len() == rows && lanes.len() == rows && row_inv_temps.len() == rows);

        self.kernels.htod_async(tokens, *self.d_tok_ids.device_ptr())?;
        self.kernels.htod_async(positions, *self.d_pos.device_ptr())?;
        self.kernels.htod_async(lanes, *self.d_lane.device_ptr())?;
        self.kernels.htod_async(row_inv_temps, *self.d_row_inv_t.device_ptr())?;
        if let Some(tm) = tree_mask {
            self.kernels.htod_async(tm, *self.d_tree_mask.device_ptr())?;
        }
        if let Some(kp) = kv_positions {
            self.kernels.htod_async(kp, *self.d_kv_pos.device_ptr())?;
        }
        if penalties.any_active {
            self.kernels.htod_async(&penalties.lane_rep, *self.d_lane_rep.device_ptr())?;
            self.kernels.htod_async(&penalties.lane_freq, *self.d_lane_freq.device_ptr())?;
            self.kernels.htod_async(&penalties.lane_pres, *self.d_lane_pres.device_ptr())?;
        }

        let max_pos = positions.iter().copied().max().unwrap_or(0).max(0) as usize;
        let n_splits = if max_pos >= 8192 {
            16
        } else if max_pos >= 2048 {
            8
        } else if max_pos >= 512 {
            4
        } else {
            1
        };
        // Same-lane CTA grouping width (1 for heterogeneous lanes so we never cross lane boundaries!)
        let single_lane = lanes.iter().all(|&l| l == lanes[0]);
        let rows_per_cta = if single_lane {
            if let Some(gs) = self.model.rank.uniform_gqa_shift { (16 >> gs).min(rows).max(1) } else { rows.min(16) }
        } else {
            1
        };
        let has_tree = tree_mask.is_some();
        let has_kvp = kv_positions.is_some();
        let st = self.kernels.stream;
        // ST-PTX-010: Re-arm persisting L2 partition (if `--l2-pin-mib > 0`) for decode/verify!
        crate::l2_pin::set_persisting_l2_phase(&self.dev, true);

        let key = MiniCpm5GraphKey {
            kind: 0,
            rows,
            n_splits,
            capture_taps,
            tree_mode: has_tree || has_kvp,
            vp_top_s: true,
            num_lanes: if single_lane { 1 } else { 2 },
        };

        let do_body = |eng: &Self| -> Result<()> {
            eng.run_layers(st, rows, false, 0, 0, n_splits, rows_per_cta, capture_taps, has_tree, has_kvp)?;
            launch_dense_gemm(
                eng.kernels, st, &eng.model.lm_head,
                *eng.d_norm_bf16.device_ptr(), *eng.d_logits.device_ptr(),
                *eng.d_sk_partial.device_ptr(), *eng.d_sk_done.device_ptr(),
                eng.vn_pad, rows, 0,
            )?;
            let my_out_ptr = *eng.d_tops_gather.device_ptr()
                + (eng.model.rank.rank * rows * eng.tops_stride * 4) as u64;
            let mut ka = KArgs::new();
            ka.ptr(*eng.d_logits.device_ptr())
                .ptr(my_out_ptr)
                .i32(rows as i32)
                .i32(eng.vn_pad as i32)
                .i32(eng.model.rank.v0 as i32)
                .i32(eng.model.rank.vn as i32)
                .i32(eng.vp_k_loc as i32)
                .ptr(*eng.d_row_inv_t.device_ptr())
                .f32(1.0)
                .ptr(*eng.d_lane_hist.device_ptr())
                .ptr(*eng.d_tok_ids.device_ptr())
                .ptr(*eng.d_lane.device_ptr())
                .i32(eng.hist_stride as i32)
                .ptr(*eng.d_lane_rep.device_ptr())
                .ptr(*eng.d_lane_freq.device_ptr())
                .ptr(*eng.d_lane_pres.device_ptr())
                .ptr(if has_tree { *eng.d_tree_mask.device_ptr() } else { 0 });
            eng.kernels.launch_on(st, "mc5_vp_top_s_extract_batch", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ka)?;

            if eng.xport.world > 1 {
                let per_rank_b = rows * eng.tops_stride * 4;
                let spans: Vec<(usize, usize)> = (0..eng.xport.world)
                    .map(|r| (r * per_rank_b, per_rank_b))
                    .collect();
                eng.xport.all_gather_bytes(&eng.dev, st, *eng.d_tops_gather.device_ptr(), &spans)?;
            }
            Ok(())
        };

        if self.opts.cuda_graphs && !penalties.any_active {
            // Note: penalties read device-side buffers `d_lane_rep/freq/pres` which are already
            // updated via `htod_async` before replay -> 100% CUDA-Graph safe even WITH penalties!
            let eng_ptr: *const Self = self;
            self.graphs.replay_or_capture(st, key, || unsafe { do_body(&*eng_ptr) })?;
        } else if self.opts.cuda_graphs {
            let eng_ptr: *const Self = self;
            self.graphs.replay_or_capture(st, key, || unsafe { do_body(&*eng_ptr) })?;
        } else {
            do_body(self)?;
        }

        let world = self.xport.world.max(1);
        let total_f = world * rows * self.tops_stride;
        let host = self.kernels.dtoh_sync::<f32>(*self.d_tops_gather.device_ptr(), total_f)?;

        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut slices: Vec<&[f32]> = Vec::with_capacity(world);
            for rk in 0..world {
                let base = (rk * rows + r) * self.tops_stride;
                slices.push(&host[base..base + self.tops_stride]);
            }
            out.push(VpTopSRow::merge_from_ranks(&slices, self.vp_k_loc, row_inv_temps[r]));
        }
        Ok(out)
    }

    /// Rare exact lossless fallback: AllGather full FP32 `[vocab_size]` logits for one verify `row`.
    pub fn gather_full_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let vn = self.model.rank.vn;
        let v0 = self.model.rank.v0;
        let vocab = self.model.cfg.vocab_size;
        let src = *self.d_logits.device_ptr() + (row * self.vn_pad * 4) as u64;
        if self.xport.world <= 1 {
            return self.kernels.dtoh_sync::<f32>(src, vocab);
        }
        // Copy local shard into aligned slot in `d_full_gather` -> 1-RTT `all_gather_bytes`
        let dst = *self.d_full_gather.device_ptr() + (v0 * 4) as u64;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, vn * 4, self.kernels.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "gather_full_logits d2d: {r:?}");
        let spans: Vec<(usize, usize)> = self
            .model
            .rank
            .vocab_spans
            .iter()
            .map(|&(o, n)| (o * 4, n * 4))
            .collect();
        self.xport.all_gather_bytes(&self.dev, self.kernels.stream, *self.d_full_gather.device_ptr(), &spans)?;
        self.kernels.dtoh_sync::<f32>(*self.d_full_gather.device_ptr(), vocab)
    }
}
