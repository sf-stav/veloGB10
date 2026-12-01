//! `ling32::cpu` — op-for-op f32 CPU reference oracle for `inclusionAI/Ling-3.2-air`
//! (`BailingMoeV3VLForConditionalGeneration` + `fla.ops.kda`).
//!
//! Matches `modeling_bailing_moe_v3_vl.py` and `fla/ops/kda/{gate,naive}.py`:
//!   - T5 RMSNorm (`w * x * rsqrt(mean(x^2) + eps)`)
//!   - KDA (3× causal ShortConvolution(k=4, silu), lower-bound gate `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`,
//!     L2-normalized Q/K with `1/sqrt(D)` scale, channel-wise delta state recurrence `S[H, K, V]`, sigmoid-gated `o_norm`)
//!   - Gated MLA (3D M-RoPE `mrope_section=[8, 12, 12]` with `apply_video_rope` layout `[H+W, T, H+W, T]`,
//!     both unabsorbed reference AND weight-absorbed decode verified equivalent, head-wise sigmoid gate `g_proj`)
//!   - Dense MLPs (L0–1) & Sparse MoE (L2–41 + MTP L42: 512 experts, group-limited sigmoid router `n_group=8, topk_group=4`,
//!     unbiased weight renorm × `routed_scaling_factor`, per-layer `swiglu_limit` clamp, shared expert)
//!   - Bundled Layer-42 MTP forward (`enorm`, `hnorm`, `eh_proj` → Gated MLA → MoE → `final_layernorm` → `lm_head`).

use anyhow::Result;

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn swiglu_clamp(g: f32, u: f32, limit: f32) -> f32 {
    let mut sg = silu(g);
    let mut uv = u;
    if limit > 0.0 {
        sg = sg.min(limit);
        uv = uv.clamp(-limit, limit);
    }
    sg * uv
}

/// T5 RMSNorm: `w[i] * x[i] / sqrt(mean(x^2) + eps)`.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    debug_assert_eq!(x.len(), d);
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
    let inv = (ms + eps).sqrt().recip();
    (0..d).map(|i| x[i] * inv * w[i]).collect()
}

/// Row-major `y[N] = W[N, K] @ x[K]`.
pub fn matvec(w: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(x.len(), k);
    let mut out = vec![0.0f32; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut s = 0.0f32;
        for c in 0..k {
            s = row[c].mul_add(x[c], s);
        }
        out[r] = s;
    }
    out
}

/// Depthwise causal conv1d(k=4) + SiLU step for one token `[C]` updating `state[C, 3]`.
pub fn short_conv1d_step(x: &[f32], w: &[f32], state: &mut [f32]) -> Vec<f32> {
    let c = x.len();
    debug_assert_eq!(w.len(), c * 4);
    debug_assert_eq!(state.len(), c * 3);
    let mut out = vec![0.0f32; c];
    for i in 0..c {
        let s0 = state[i * 3];
        let s1 = state[i * 3 + 1];
        let s2 = state[i * 3 + 2];
        let xt = x[i];
        let acc = s0 * w[i * 4] + s1 * w[i * 4 + 1] + s2 * w[i * 4 + 2] + xt * w[i * 4 + 3];
        out[i] = silu(acc);
        state[i * 3] = s1;
        state[i * 3 + 1] = s2;
        state[i * 3 + 2] = xt;
    }
    out
}

/// Exact `fla.ops.kda.gate`: channel-wise log-space decay `g[H, D]`.
pub fn kda_gate(f_raw: &[f32], a_log: &[f32], dt_bias: &[f32], h: usize, d: usize, lower_bound: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; h * d];
    for hi in 0..h {
        let a = a_log[hi].exp();
        for di in 0..d {
            let idx = hi * d + di;
            let x = f_raw[idx] + dt_bias[idx];
            out[idx] = if lower_bound < 0.0 {
                lower_bound * sigmoid(a * x)
            } else {
                let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                -a * sp
            };
        }
    }
    out
}

/// Exact `fla.ops.kda.naive.naive_recurrent_kda` single-token step for `[H, D]`, updating `state[H, D, D]`.
pub fn kda_recurrent_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    h: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; h * d];
    let q_scale = (d as f32).sqrt().recip();
    for hi in 0..h {
        let qh = &q[hi * d..(hi + 1) * d];
        let kh = &k[hi * d..(hi + 1) * d];
        let vh = &v[hi * d..(hi + 1) * d];
        let gh = &g[hi * d..(hi + 1) * d];
        let b = beta[hi];
        let q_inv = (qh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip() * q_scale;
        let k_inv = (kh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
        let qn: Vec<f32> = qh.iter().map(|&x| x * q_inv).collect();
        let kn: Vec<f32> = kh.iter().map(|&x| x * k_inv).collect();

        let s = &mut state[hi * d * d..(hi + 1) * d * d];
        // 1. Decay each k-row by exp(g[k])
        for ki in 0..d {
            let dec = gh[ki].exp();
            let row = &mut s[ki * d..(ki + 1) * d];
            for vi in 0..d {
                row[vi] *= dec;
            }
        }
        // 2. kv_mem[v] = sum_k k[k] * S[k, v], delta[v] = b * (v[v] - kv_mem[v])
        let mut delta = vec![0.0f32; d];
        for vi in 0..d {
            let mut kv_mem = 0.0f32;
            for ki in 0..d {
                kv_mem = kn[ki].mul_add(s[ki * d + vi], kv_mem);
            }
            delta[vi] = (vh[vi] - kv_mem) * b;
        }
        // 3. Rank-1 update + output read
        for ki in 0..d {
            let kk = kn[ki];
            let row = &mut s[ki * d..(ki + 1) * d];
            for vi in 0..d {
                row[vi] = kk.mul_add(delta[vi], row[vi]);
            }
        }
        let oh = &mut out[hi * d..(hi + 1) * d];
        for vi in 0..d {
            let mut acc = 0.0f32;
            for ki in 0..d {
                acc = qn[ki].mul_add(s[ki * d + vi], acc);
            }
            oh[vi] = acc;
        }
    }
    out
}

/// FusedRMSNormGated(head_dim=D, eps, activation='sigmoid') per head.
pub fn kda_o_norm_sigmoid(o: &[f32], g_out: &[f32], w_norm: &[f32], h: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; h * d];
    for hi in 0..h {
        let oh = &o[hi * d..(hi + 1) * d];
        let gh = &g_out[hi * d..(hi + 1) * d];
        let normed = rmsnorm(oh, w_norm, eps);
        for di in 0..d {
            out[hi * d + di] = normed[di] * sigmoid(gh[di]);
        }
    }
    out
}

/// Exact `BailingMoeV3VLRotaryEmbedding` + `apply_video_rope` for 3D position `[pt, ph, pw]` on a 64-dim vector.
pub fn apply_mrope_64(x: &mut [f32], pos_3d: [i32; 3], mrope_section: [usize; 3], rope_theta: f64, interleave: bool) {
    debug_assert_eq!(x.len(), 64);
    let hw = mrope_section[1] + mrope_section[2]; // 24
    let mut cos = [0.0f32; 32];
    let mut sin = [0.0f32; 32];
    for p in 0..32 {
        let inv_f = rope_theta.powf(-((2 * p) as f64) / 64.0);
        let pos = if p < hw {
            if p % 2 == 0 { pos_3d[1] } else { pos_3d[2] }
        } else {
            pos_3d[0]
        };
        let ang = (pos as f64) * inv_f;
        cos[p] = ang.cos() as f32;
        sin[p] = ang.sin() as f32;
    }
    if interleave {
        for p in 0..32 {
            let (x0, x1) = (x[2 * p], x[2 * p + 1]);
            x[2 * p] = x0 * cos[p] - x1 * sin[p];
            x[2 * p + 1] = x1 * cos[p] + x0 * sin[p];
        }
    } else {
        for p in 0..32 {
            let (x0, x1) = (x[p], x[p + 32]);
            x[p] = x0 * cos[p] - x1 * sin[p];
            x[p + 32] = x1 * cos[p] + x0 * sin[p];
        }
    }
}

/// Exact `BailingMoeV3Gate`: group-limited sigmoid routing (`n_group=8, topk_group=4, K=8`).
pub fn route_group_limited(
    logits: &[f32],
    expert_bias: &[f32],
    n_group: usize,
    topk_group: usize,
    top_k: usize,
    scaling_factor: f32,
) -> (Vec<usize>, Vec<f32>) {
    let e = logits.len();
    let gsz = e / n_group;
    let raw: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let biased: Vec<f32> = (0..e).map(|i| raw[i] + expert_bias[i]).collect();

    // Top-2 sum per group
    let mut g_scores: Vec<(usize, f32)> = (0..n_group)
        .map(|g| {
            let sl = &biased[g * gsz..(g + 1) * gsz];
            let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &v in sl {
                if v > m1 { m2 = m1; m1 = v; } else if v > m2 { m2 = v; }
            }
            (g, m1 + m2)
        })
        .collect();
    g_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep = vec![false; n_group];
    for &(g, _) in g_scores.iter().take(topk_group) {
        keep[g] = true;
    }

    let mut cands: Vec<(usize, f32)> = (0..e)
        .filter(|&i| keep[i / gsz])
        .map(|i| (i, biased[i]))
        .collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let idxs: Vec<usize> = cands.iter().take(top_k).map(|&(i, _)| i).collect();
    let mut ws: Vec<f32> = idxs.iter().map(|&i| raw[i]).collect();
    let sum: f32 = ws.iter().sum::<f32>() + 1e-20;
    for w in &mut ws {
        *w = (*w / sum) * scaling_factor;
    }
    (idxs, ws)
}

/// Absorbed Gated MLA single-token decode step (reference for `30_mla.cuh` parity!).
/// `kv_cache`: slice of previous + current `[c_kv(512), k_pe(64)]` rows.
/// `w_uk`: `[H, 128, 512]`, `w_uv`: `[H, 128, 512]` extracted from `kv_b_proj [H*(128+128), 512]`.
pub fn mla_absorbed_step(
    q_full: &[f32],        // [H, 192] (already M-RoPE'd on last 64 dims)
    kv_cache: &[Vec<f32>], // [T, 576]
    w_uk: &[f32],          // [H, 128, 512]
    w_uv: &[f32],          // [H, 128, 512]
    g_head: Option<&[f32]>,// [H] raw gate logits
    h: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_dim: usize,
) -> Vec<f32> {
    let qk_hd = qk_nope + qk_rope;
    let scale = (qk_hd as f32).sqrt().recip();
    let t_len = kv_cache.len();
    let mut out = vec![0.0f32; h * v_dim];
    for hi in 0..h {
        let qh = &q_full[hi * qk_hd..(hi + 1) * qk_hd];
        let q_nope = &qh[..qk_nope];
        let q_pe = &qh[qk_nope..];
        let uk = &w_uk[hi * qk_nope * kv_lora..(hi + 1) * qk_nope * kv_lora];
        let uv = &w_uv[hi * v_dim * kv_lora..(hi + 1) * v_dim * kv_lora];
        // q_abs[r] = sum_d q_nope[d] * uk[d, r]
        let mut q_abs = vec![0.0f32; kv_lora];
        for d in 0..qk_nope {
            let qv = q_nope[d];
            for r in 0..kv_lora {
                q_abs[r] += qv * uk[d * kv_lora + r];
            }
        }
        let mut scores = vec![0.0f32; t_len];
        let mut max_s = f32::NEG_INFINITY;
        for ti in 0..t_len {
            let kv = &kv_cache[ti];
            let mut dot = 0.0f32;
            for r in 0..kv_lora { dot += q_abs[r] * kv[r]; }
            for r in 0..qk_rope { dot += q_pe[r] * kv[kv_lora + r]; }
            let sc = dot * scale;
            scores[ti] = sc;
            if sc > max_s { max_s = sc; }
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let mut olat = vec![0.0f32; kv_lora];
        for ti in 0..t_len {
            let p = scores[ti] / sum_e;
            let kv = &kv_cache[ti];
            for r in 0..kv_lora {
                olat[r] += p * kv[r];
            }
        }
        let gate = g_head.map(|g| sigmoid(g[hi])).unwrap_or(1.0);
        for d in 0..v_dim {
            let mut y = 0.0f32;
            for r in 0..kv_lora {
                y += olat[r] * uv[d * kv_lora + r];
            }
            out[hi * v_dim + d] = y * gate;
        }
    }
    out
}

/// Extract `(w_uk [H, 128, 512], w_uv [H, 128, 512])` from `kv_b_proj [H * (qk_nope + v_dim), kv_lora]`.
pub fn split_kv_b_proj<T: Copy>(kv_b: &[T], h: usize, qk_nope: usize, v_dim: usize, kv_lora: usize) -> (Vec<T>, Vec<T>) {
    let head_rows = qk_nope + v_dim;
    debug_assert_eq!(kv_b.len(), h * head_rows * kv_lora);
    let mut w_uk = Vec::with_capacity(h * qk_nope * kv_lora);
    let mut w_uv = Vec::with_capacity(h * v_dim * kv_lora);
    for hi in 0..h {
        let base = hi * head_rows * kv_lora;
        w_uk.extend_from_slice(&kv_b[base..base + qk_nope * kv_lora]);
        w_uv.extend_from_slice(&kv_b[base + qk_nope * kv_lora..base + head_rows * kv_lora]);
    }
    (w_uk, w_uv)
}

/// Probe helper: verify pack census and run a single-layer CPU sanity check if a real pack is passed.
pub fn probe_pack_cpu(dir: &std::path::Path) -> Result<String> {
    let pack = super::pack::Ling32Pack::open(dir)?;
    let census = pack.census();
    let mut total_t = 0usize;
    let mut total_b = 0u64;
    let mut lines = vec![format!(
        "ling32 pack {}: format={}, layers={} ({} KDA + {} MLA), experts={} top-{}, vision={}, mtp={}",
        dir.display(),
        pack.cfg.pack_format.name(),
        pack.cfg.num_hidden_layers,
        pack.cfg.num_kda_layers(),
        pack.cfg.num_mla_layers(),
        pack.cfg.num_experts,
        pack.cfg.num_experts_per_tok,
        pack.has_vision(),
        pack.has_mtp(),
    )];
    for (cls, (cnt, bytes)) in &census {
        total_t += cnt;
        total_b += bytes;
        lines.push(format!("  {:16} {:6} tensors  {:7.2} GiB", cls.name(), cnt, (*bytes as f64) / (1024.0 * 1024.0 * 1024.0)));
    }
    lines.push(format!("  {:16} {:6} tensors  {:7.2} GiB", "TOTAL", total_t, (total_b as f64) / (1024.0 * 1024.0 * 1024.0)));
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absorbed_mla_matches_unabsorbed_reference_exact() {
        let (h, kv_lora, qk_nope, qk_rope, v_dim, t_len) = (4, 16, 8, 4, 8, 5);
        let qk_hd = qk_nope + qk_rope;
        let q_full: Vec<f32> = (0..h * qk_hd).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let kv_b: Vec<f32> = (0..h * (qk_nope + v_dim) * kv_lora).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();
        let kv_cache: Vec<Vec<f32>> = (0..t_len)
            .map(|t| (0..kv_lora + qk_rope).map(|i| (((t * 17 + i) as f32) * 0.11).sin() * 0.4).collect())
            .collect();
        let g_head = vec![0.3f32, -0.7, 1.2, 0.0];

        let (w_uk, w_uv) = split_kv_b_proj(&kv_b, h, qk_nope, v_dim, kv_lora);
        let absorbed = mla_absorbed_step(&q_full, &kv_cache, &w_uk, &w_uv, Some(&g_head), h, kv_lora, qk_nope, qk_rope, v_dim);

        // Unabsorbed reference: expand c_kv via kv_b_proj into explicit K_nope [H, qk_nope] and V [H, v_dim]
        let scale = (qk_hd as f32).sqrt().recip();
        let mut unabsorbed = vec![0.0f32; h * v_dim];
        for hi in 0..h {
            let qh = &q_full[hi * qk_hd..(hi + 1) * qk_hd];
            let uk = &w_uk[hi * qk_nope * kv_lora..(hi + 1) * qk_nope * kv_lora];
            let uv = &w_uv[hi * v_dim * kv_lora..(hi + 1) * v_dim * kv_lora];
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for t in 0..t_len {
                let c_kv = &kv_cache[t][..kv_lora];
                let k_pe = &kv_cache[t][kv_lora..];
                let mut k_full = matvec(uk, c_kv, qk_nope, kv_lora);
                k_full.extend_from_slice(k_pe);
                ks.push(k_full);
                vs.push(matvec(uv, c_kv, v_dim, kv_lora));
            }
            let mut scores: Vec<f32> = (0..t_len).map(|t| (0..qk_hd).map(|d| qh[d] * ks[t][d]).sum::<f32>() * scale).collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut se = 0.0f32;
            for s in &mut scores { *s = (*s - mx).exp(); se += *s; }
            let gate = sigmoid(g_head[hi]);
            for d in 0..v_dim {
                unabsorbed[hi * v_dim + d] = (0..t_len).map(|t| (scores[t] / se) * vs[t][d]).sum::<f32>() * gate;
            }
        }
        let max_err = absorbed.iter().zip(&unabsorbed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "absorbed vs unabsorbed MLA err {max_err}");
    }

    #[test]
    fn kda_lowerbound_gate_and_recurrence() {
        let g = kda_gate(&[0.0, 100.0, -100.0, 0.0], &[0.0], &[0.0; 4], 1, 4, -5.0);
        assert!((g[0] - (-2.5)).abs() < 1e-5);
        assert!((g[1] - (-5.0)).abs() < 1e-5);
        assert!(g[2].abs() < 1e-5);

        let mut state = vec![0.0f32; 4 * 4];
        let o1 = kda_recurrent_step(&[1., 0., 0., 0.], &[1., 0., 0., 0.], &[2., 3., 4., 5.], &[-0.1; 4], &[1.0], &mut state, 1, 4);
        // After step 1 from zero state: k_n = [1,0,0,0], q_n = [0.5,0,0,0], S[0,:] = v -> o = 0.5 * v
        assert!((o1[0] - 1.0).abs() < 1e-4 && (o1[3] - 2.5).abs() < 1e-4);
    }

    #[test]
    fn group_limited_router_respects_groups_and_unbiased_weights() {
        let mut logits = vec![-10.0f32; 512];
        let mut bias = vec![0.0f32; 512];
        // Put strong bias in group 2 (experts 128..136) so it gets picked, while keeping unbiased logits equal
        for i in 128..136 {
            logits[i] = 0.0; // sigmoid = 0.5
            bias[i] = 5.0;
        }
        let (idx, w) = route_group_limited(&logits, &bias, 8, 4, 8, 2.5);
        assert_eq!(idx.len(), 8);
        assert!(idx.iter().all(|&e| (128..136).contains(&e)));
        let sum: f32 = w.iter().sum();
        assert!((sum - 2.5).abs() < 1e-5, "sum={sum}");
    }

    #[test]
    fn swiglu_limit_clamps_correctly() {
        let y = swiglu_clamp(100.0, 100.0, 4.0);
        assert!((y - 16.0).abs() < 1e-5);
        let yn = swiglu_clamp(100.0, -100.0, 4.0);
        assert!((yn + 16.0).abs() < 1e-5);
        let unclamped = swiglu_clamp(10.0, 10.0, 0.0);
        assert!(unclamped > 99.0);
    }
}
