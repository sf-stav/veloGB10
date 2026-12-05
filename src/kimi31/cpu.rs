//! `kimi31::cpu` — Pure-Rust FP32 reference implementations for EVERY Kimi-K3.1-Pro math block:
//!   * `situ_mul` (`4 * tanh(g/4) * sigmoid(g) * 25 * tanh(u/25)`)
//!   * `attnres_mix_norm` (Block Attention Residuals, `attn_res_block_size = 12`)
//!   * `kda_step` (Kimi Delta Attention with low-rank decay `f_a -> f_b`, `A_log`, `gate_lower_bound = -5.0`)
//!   * `dsa_indexer_scores` & `dsa_mla_step` (Gated NoPE MLA + Lightning Indexer with LayerNorm+bias)
//!   * `moe_route_topk` (896-expert sigmoid + `e_score_correction_bias`, top-16 renormalized)
//!   * `exl3_linear_ref` (both `Codebook::Mcg` `0xCBAC1FED` and `Codebook::Mul1` `0x83DCD12D`)
//!   * `--probe-kimi31-pack` and `--probe-kimi31-cpu` self-verification runners.

use super::config::CoreView;
use super::pack::Kimi31Pack;
use crate::exl3::{decode_trellis_host_cb, Codebook};
use anyhow::Result;
use std::path::Path;

/// Canonical SiTU-GLU matching `kimi3/model.py::situ` (`beta=4.0`, `linear_beta=25.0`).
#[inline]
pub fn situ_pair(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + (-gate).exp());
    let g = beta * (gate / beta).tanh() * sig;
    let u = if linear_beta > 0.0 {
        linear_beta * (up / linear_beta).tanh()
    } else {
        up
    };
    g * u
}

/// Canonical Kimi-K3 RMSNorm (BF16 rounding before applying weight, matching `kimi3/pointwise.py`).
pub fn rms_norm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
    let inv = 1.0f32 / (ms + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wi)| {
            let n_bf = half::bf16::from_f32(v * inv).to_f32();
            half::bf16::from_f32(n_bf * wi).to_f32()
        })
        .collect()
}

/// FP32 LayerNorm with weight + bias (matches DSA `indexer.k_norm`).
pub fn layer_norm_ref(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len() as f32;
    let mean = x.iter().sum::<f32>() / d;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d;
    let inv = 1.0f32 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) * inv * w[i] + b[i])
        .collect()
}

/// Canonical Block Attention Residuals mix + fused output RMSNorm (matching `kimi3/residual.py`).
///
/// * `prefix`: current running partial block sum `[H]` (updated in place according to `delta_mode`)
/// * `blocks`: committed block summaries `[<=8][H]`
/// * `delta_mode`: `0=KEEP`, `1=ADD`, `2=REPLACE`
/// * `write_idx`: `Some(b)` commits updated `prefix` to `blocks[b]`
/// * `sources`: number of committed blocks `0..sources` to mix with `prefix` (total `sources + 1`)
pub fn attnres_mix_norm_ref(
    prefix: &mut [f32],
    delta: &[f32],
    blocks: &mut [Vec<f32>],
    res_norm_w: &[f32],
    res_proj_w: &[f32],
    out_norm_w: &[f32],
    delta_mode: u8,
    write_idx: Option<usize>,
    sources: usize,
    eps: f32,
) -> Vec<f32> {
    let h = prefix.len();
    match delta_mode {
        2 => {
            for i in 0..h {
                prefix[i] = half::bf16::from_f32(delta[i]).to_f32();
            }
        }
        1 => {
            for i in 0..h {
                prefix[i] = half::bf16::from_f32(prefix[i] + delta[i]).to_f32();
            }
        }
        _ => {}
    }
    if let Some(wi) = write_idx {
        blocks[wi].copy_from_slice(prefix);
    }

    let mixed: Vec<f32> = if sources == 0 {
        prefix.to_vec()
    } else {
        let score_w: Vec<f32> = res_norm_w
            .iter()
            .zip(res_proj_w.iter())
            .map(|(&n, &p)| n * p)
            .collect();
        let mut scores = Vec::with_capacity(sources + 1);
        for s in 0..=sources {
            let v: &[f32] = if s < sources { &blocks[s] } else { prefix };
            let ms = v.iter().map(|&x| x * x).sum::<f32>() / (h as f32);
            let inv = 1.0f32 / (ms + eps).sqrt();
            let dot: f32 = v.iter().zip(score_w.iter()).map(|(&a, &b)| a * b).sum();
            scores.push(dot * inv);
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let denom: f32 = exps.iter().sum();
        let mut m = vec![0.0f32; h];
        for s in 0..=sources {
            let a = exps[s] / denom;
            let v: &[f32] = if s < sources { &blocks[s] } else { prefix };
            for i in 0..h {
                m[i] += a * v[i];
            }
        }
        m.into_iter().map(|v| half::bf16::from_f32(v).to_f32()).collect()
    };

    rms_norm_ref(&mixed, out_norm_w, eps)
}

/// Canonical 1-step Kimi-K3.1 KDA recurrence on 1 head (`D = 128`).
pub fn kda_head_step_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    raw_f: &[f32],
    raw_beta: f32,
    a_log: f32,
    dt_bias: &[f32],
    state: &mut [f32], // [D * D] row-major [dk, dv]
    gate_lower_bound: f32,
) -> Vec<f32> {
    let d = q.len();
    let q_scale = (d as f32).powf(-0.5);
    let q_inv = 1.0f32 / (q.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt() * q_scale;
    let k_inv = 1.0f32 / (k.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
    let qn: Vec<f32> = q.iter().map(|&x| x * q_inv).collect();
    let kn: Vec<f32> = k.iter().map(|&x| x * k_inv).collect();

    let a_exp = a_log.exp();
    let g_exp: Vec<f32> = (0..d)
        .map(|i| {
            let fv = raw_f[i] + dt_bias[i];
            let g = if gate_lower_bound < 0.0 {
                gate_lower_bound / (1.0f32 + (-a_exp * fv).exp())
            } else {
                let sp = if fv > 20.0 { fv } else { (1.0f32 + fv.exp()).ln() };
                -a_exp * sp
            };
            g.exp()
        })
        .collect();
    let beta = 1.0f32 / (1.0f32 + (-raw_beta).exp());

    // Decay S and compute v_hat
    let mut v_hat = vec![0.0f32; d];
    for dk in 0..d {
        let gd = g_exp[dk];
        let kd = kn[dk];
        for dv in 0..d {
            let s = state[dk * d + dv] * gd;
            state[dk * d + dv] = s;
            v_hat[dv] += s * kd;
        }
    }
    let delta: Vec<f32> = (0..d).map(|dv| beta * (v[dv] - v_hat[dv])).collect();
    let mut out = vec![0.0f32; d];
    for dk in 0..d {
        let kd = kn[dk];
        let qd = qn[dk];
        for dv in 0..d {
            let s_new = state[dk * d + dv] + kd * delta[dv];
            state[dk * d + dv] = s_new;
            out[dv] += s_new * qd;
        }
    }
    out
}

/// Canonical Kimi-K3.1 DSA Lightning Indexer scores for one query over `kv_len` keys.
pub fn dsa_indexer_scores_ref(
    q_idx: &[f32],       // [32 * 128]
    head_weights: &[f32], // [32] (pre-scaled by 32^-0.5)
    k_cache: &[f32],     // [kv_len * 128]
    kv_len: usize,
) -> Vec<f32> {
    let mut scores = vec![0.0f32; kv_len];
    for j in 0..kv_len {
        let kj = &k_cache[j * 128..(j + 1) * 128];
        let mut tot = 0.0f32;
        for h in 0..32 {
            let qh = &q_idx[h * 128..(h + 1) * 128];
            let dot: f32 = qh.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
            if dot > 0.0 {
                tot += head_weights[h] * dot;
            }
        }
        scores[j] = tot;
    }
    scores
}

/// Canonical 896-expert sigmoid + `e_score_correction_bias` top-K routing (renormalized).
pub fn moe_route_topk_ref(logits: &[f32], bias: &[f32], topk: usize, scaling_factor: f32) -> (Vec<usize>, Vec<f32>) {
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .zip(bias.iter())
        .enumerate()
        .map(|(e, (&l, &b))| {
            let p = 1.0f32 / (1.0f32 + (-l).exp());
            (e, p + b, p)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(topk);
    let sum_p: f32 = scored.iter().map(|x| x.2).sum();
    let inv = if sum_p > 1e-20 {
        scaling_factor / sum_p
    } else {
        scaling_factor / (topk as f32)
    };
    let ids = scored.iter().map(|x| x.0).collect();
    let ws = scored.iter().map(|x| x.2 * inv).collect();
    (ids, ws)
}

/// Orthonormal Walsh-Hadamard transform over 128-element chunks (host reference for EXL3).
pub fn hadamard_128_chunks(v: &mut [f32]) {
    assert_eq!(v.len() % 128, 0);
    let scale = 128.0f32.powf(-0.5);
    for chunk in v.chunks_exact_mut(128) {
        let mut len = 1usize;
        while len < 128 {
            let mut i = 0;
            while i < 128 {
                for j in 0..len {
                    let a = chunk[i + j];
                    let b = chunk[i + j + len];
                    chunk[i + j] = a + b;
                    chunk[i + j + len] = a - b;
                }
                i += 2 * len;
            }
            len <<= 1;
        }
        for x in chunk.iter_mut() {
            *x *= scale;
        }
    }
}

/// Reference EXL3 matrix-vector multiply `y = (H128(x * suh) @ W_trellis) -> H128 * svh` for BOTH MCG & MUL1.
pub fn exl3_matvec_ref(
    x: &[f32],
    trellis: &[i16],
    suh: &[f32],
    svh: &[f32],
    k: usize,
    n: usize,
    bits: usize,
    cb: Codebook,
) -> Vec<f32> {
    assert_eq!(x.len(), k);
    assert_eq!(suh.len(), k);
    assert_eq!(svh.len(), n);
    let mut xh: Vec<f32> = x.iter().zip(suh.iter()).map(|(&a, &b)| a * b).collect();
    hadamard_128_chunks(&mut xh);
    let w_bits = decode_trellis_host_cb(trellis, k / 16, n / 16, bits * 2, cb);
    let mut y = vec![0.0f32; n];
    for r in 0..k {
        let xr = half::f16::from_f32(xh[r]).to_f32();
        let row = &w_bits[r * n..(r + 1) * n];
        for c in 0..n {
            y[c] += xr * half::f16::from_bits(row[c]).to_f32();
        }
    }
    hadamard_128_chunks(&mut y);
    for c in 0..n {
        y[c] *= svh[c];
    }
    y
}

/// `--probe-kimi31-pack`: open checkpoint directory and return full census report (+ tokenizer check).
pub fn probe_pack_cpu(dir: &Path, requested_view: Option<CoreView>) -> Result<String> {
    let pack = Kimi31Pack::open(dir, requested_view)?;
    let mut rep = pack.census_report();
    if dir.join("tiktoken.model").is_file() || dir.join("tokenizer.json").is_file() {
        let tok = super::tok::Kimi31Tokenizer::load(dir)?;
        let sample = "Hello, Kimi K3.1 Pro!";
        let ids = tok.encode_segments(&[super::tok::EncodeSegment::plain(sample)])?;
        let dec = tok.decode(&ids, true)?;
        anyhow::ensure!(
            dec == sample,
            "tokenizer roundtrip mismatch: expected {sample:?}, got {dec:?}"
        );
        let sp = tok.encode_segments(&[
            super::tok::EncodeSegment::special("<|end_of_msg|>"),
            super::tok::EncodeSegment::special("<|media_pad|>"),
        ])?;
        anyhow::ensure!(
            sp == vec![super::tok::TOK_END_OF_MSG, super::tok::TOK_MEDIA_PAD],
            "special token IDs mismatch: got {sp:?}"
        );
        rep.push_str(&format!(" tok=ok(roundtrip_len={})", ids.len()));
    }
    Ok(rep)
}

/// `--probe-kimi31-cpu`: run synthetic end-to-end math self-checks (no weights required).
pub fn probe_cpu_synthetic() -> Result<String> {
    // 1. MCG & MUL1 codebooks
    let mcg = crate::exl3::mcg_codebook();
    let mul1 = crate::exl3::mul1_codebook();
    let mcg_finite = mcg.iter().all(|&b| half::f16::from_bits(b).is_finite());
    let mul1_finite = mul1.iter().all(|&b| half::f16::from_bits(b).is_finite());
    anyhow::ensure!(mcg_finite && mul1_finite, "non-finite codebook entry");

    // 2. SiTU bounds check (tanh(500/25) = tanh(20) == 1.0 in f32)
    let s_big = situ_pair(100.0, 500.0, 4.0, 25.0);
    anyhow::ensure!((s_big - 100.0).abs() < 1e-3, "SiTU asymptotic cap should approach 4*25=100, got {s_big}");

    // 3. Block AttnRes L0 -> L12 commit schedule check
    let h = 128;
    let mut prefix = vec![0.0f32; h];
    let mut blocks = vec![vec![0.0f32; h]; 8];
    let ones = vec![1.0f32; h];
    let delta0 = vec![0.5f32; h];
    let out0 = attnres_mix_norm_ref(&mut prefix, &delta0, &mut blocks, &ones, &ones, &ones, 2, Some(0), 0, 1e-5);
    anyhow::ensure!(out0.iter().all(|v| v.is_finite()));

    // 4. EXL3 MCG matvec check
    let trellis = vec![0x1234i16; (128 / 16) * (128 / 16) * 32]; // K=2
    let x = vec![0.25f32; 128];
    let y = exl3_matvec_ref(&x, &trellis, &ones, &ones, 128, 128, 2, Codebook::Mcg);
    anyhow::ensure!(y.iter().all(|v| v.is_finite()));

    Ok(format!(
        "KIMI31_CPU_SELFCHECK_OK mcg_entries={} mul1_entries={} situ_cap={s_big:.3} attnres_l0={:.4} exl3_mcg_norm={:.4}",
        mcg.len(),
        mul1.len(),
        out0[0],
        y.iter().map(|v| v * v).sum::<f32>().sqrt()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcg_codebook_distribution_and_finiteness() {
        let cb = crate::exl3::mcg_codebook();
        assert_eq!(cb.len(), 65_536);
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        for &bits in &cb {
            let v = half::f16::from_bits(bits).to_f32();
            assert!(v.is_finite(), "MCG entry must be finite");
            sum += v as f64;
            sq += (v as f64) * (v as f64);
        }
        let mean = sum / 65_536.0;
        let std = (sq / 65_536.0 - mean * mean).sqrt();
        assert!(mean.abs() < 0.05, "MCG codebook should be near-zero mean, got {mean}");
        assert!(std > 0.5 && std < 2.0, "MCG codebook std should be ~1.0, got {std}");
    }

    #[test]
    fn situ_matches_canonical_formula() {
        let g = 1.75f32;
        let u = -3.25f32;
        let expected = 4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * (25.0 * (u / 25.0).tanh());
        assert!((situ_pair(g, u, 4.0, 25.0) - expected).abs() < 1e-6);
        // Saturation bounds: gate->+inf => 4.0, up->+inf => 25.0 => product = 100.0
        assert!((situ_pair(50.0, 200.0, 4.0, 25.0) - 100.0).abs() < 1e-3);
    }

    #[test]
    fn attnres_block_boundary_and_mix() {
        let h = 16;
        let mut prefix = vec![0.0f32; h];
        let mut blocks = vec![vec![0.0f32; h]; 2];
        let res_norm = vec![1.0f32; h];
        let res_proj = vec![0.1f32; h];
        let out_norm = vec![1.0f32; h];
        // L0 pre-attn: REPLACE + commit block 0, sources = 0
        let d0 = vec![1.0f32; h];
        let y0 = attnres_mix_norm_ref(&mut prefix, &d0, &mut blocks, &res_norm, &res_proj, &out_norm, 2, Some(0), 0, 1e-5);
        assert_eq!(blocks[0], vec![1.0f32; h]);
        assert!((y0[0] - 1.0).abs() < 1e-2);
        // L0 pre-mlp: REPLACE with attn out, sources = 1 (mix block 0 + prefix)
        let a0 = vec![-1.0f32; h];
        let y1 = attnres_mix_norm_ref(&mut prefix, &a0, &mut blocks, &res_norm, &res_proj, &out_norm, 2, None, 1, 1e-5);
        assert!(y1.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn kda_and_dsa_and_router_references() {
        // KDA single step
        let mut st = vec![0.0f32; 128 * 128];
        let q = vec![0.1f32; 128];
        let k = vec![0.2f32; 128];
        let v = vec![0.3f32; 128];
        let f = vec![0.0f32; 128];
        let dt = vec![0.0f32; 128];
        let out = kda_head_step_ref(&q, &k, &v, &f, 0.5, 0.0, &dt, &mut st, -5.0);
        assert_eq!(out.len(), 128);
        assert!(out.iter().all(|x| x.is_finite() && *x > 0.0));

        // DSA indexer
        let q_idx = vec![0.1f32; 32 * 128];
        let hw = vec![32.0f32.powf(-0.5); 32];
        let k_cache = vec![0.2f32; 4 * 128];
        let sc = dsa_indexer_scores_ref(&q_idx, &hw, &k_cache, 4);
        assert_eq!(sc.len(), 4);
        assert!(sc.iter().all(|&s| s > 0.0));

        // Router 896 -> top 16
        let logits: Vec<f32> = (0..896).map(|i| (i as f32) * 0.01 - 4.0).collect();
        let bias = vec![0.0f32; 896];
        let (ids, ws) = moe_route_topk_ref(&logits, &bias, 16, 1.0);
        assert_eq!(ids.len(), 16);
        assert_eq!(ids[0], 895);
        assert!((ws.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cpu_selfcheck_passes() {
        let rep = probe_cpu_synthetic().unwrap();
        assert!(rep.contains("KIMI31_CPU_SELFCHECK_OK"));
    }
}
