//! `kimi31::dspark` — Lossless DSpark block-parallel + sequential Markov drafter
//! for `moonshotai/Kimi-K3.1-Pro` (`Inferact/Kimi-K3.1-Pro-DSpark` BF16 and
//! `darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6` MUL1).

pub mod config;
pub mod weights;

pub use config::DsparkConfig;
pub use weights::DsparkWeights;

use crate::kimi31::gpu::{dp, KArgs, Kimi31Kernels};
use crate::kimi31::model::scratch::MAX_M;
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

/// Per-sequence GPU state & scratch buffers for the DSpark drafter (~12 MB/rank).
pub struct DsparkState {
    pub ctx_len: usize,
    pub window: usize,
    pub block_size: usize,
    pub n_taps: usize,
    pub taps_bf16: CudaSlice<u16>,    // [MAX_M, n_taps * H]
    pub fc_in_slice: CudaSlice<u16>,  // [MAX_M, fc_in_local]
    pub th_bf16: CudaSlice<u16>,      // [MAX_M, H]
    pub k_ring: Vec<CudaSlice<u16>>,  // [n_layers][window * kv_heads_local * 64]
    pub v_ring: Vec<CudaSlice<u16>>,  // [n_layers][window * kv_heads_local * 64]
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
    pub fn alloc(dev: &Arc<CudaDevice>, w: &DsparkWeights, v_local: usize) -> Result<Self> {
        let cfg = &w.cfg;
        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let win = cfg.sliding_window;
        let kv_dim = w.kv_heads_local * cfg.head_dim;
        let q_dim = w.q_heads_local * cfg.head_dim;

        let mut k_ring = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ring = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ring.push(dev.alloc_zeros::<u16>(win * kv_dim)?);
            v_ring.push(dev.alloc_zeros::<u16>(win * kv_dim)?);
        }

        Ok(Self {
            ctx_len: 0,
            window: win,
            block_size: b,
            n_taps: cfg.n_taps(),
            taps_bf16: dev.alloc_zeros::<u16>(MAX_M * cfg.n_taps() * h)?,
            fc_in_slice: dev.alloc_zeros::<u16>(MAX_M * w.fc_in_local)?,
            th_bf16: dev.alloc_zeros::<u16>(MAX_M * h)?,
            k_ring,
            v_ring,
            k_tmp: dev.alloc_zeros::<u16>(MAX_M * kv_dim)?,
            v_tmp: dev.alloc_zeros::<u16>(MAX_M * kv_dim)?,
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
            (64, 1, 1),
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
}
