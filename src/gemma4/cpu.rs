//! `gemma4::cpu` — exact FP32 CPU reference forward oracle for Gemma 4 (`Gemma4ForConditionalGeneration` text).
//!
//! Matches `transformers/models/gemma4/modeling_gemma4.py` op-for-op:
//! - Embedding gather scaled by `sqrt(hidden_size)`
//! - `Gemma4RMSNorm`: `output * weight` (NOT `1 + weight`), and unscaled unit-RMS `v_norm` (`with_scale=false`)
//! - Heterogeneous attention:
//!   - Sliding layers: `head_dim = 256`, `n_kv = 16`, window `1024`, full RoPE (`theta = 1e4`), `v_proj`
//!   - Global layers: `global_head_dim = 512`, `n_kv = 4`, full causal (+ bidirectional vision span mask),
//!     `attention_k_eq_v = true` (`K_raw = k_proj(x)`, `K = pRoPE(k_norm(K_raw))`, `V = v_norm(K_raw)`),
//!     proportional RoPE (`partial_rotary_factor = 0.25`, `theta = 1e6`)
//!   - Attention score scale = **`1.0`** (due to QK-norm + V-norm)
//! - 4-norm sandwich (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
//!   `post_feedforward_layernorm`) + GeGLU (`gelu_pytorch_tanh`) + `layer_scalar`
//! - `final_logit_softcapping`: `30.0 * tanh(x / 30.0)`
//! - Optional target-layer hidden-state tap capture for DFlash/DFlash2 oracle verification.

use super::config::{Gemma4Config, LayerType, RopeParams};
use anyhow::{ensure, Result};

/// One decoder layer's FP32 weights (row-major `[out][in]` for linears).
#[derive(Clone, Debug)]
pub struct CpuLayer {
    pub layer_type: LayerType,
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub pre_ffn_norm: Vec<f32>,
    pub post_ffn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub layer_scalar: f32,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    /// `None` on global layers when `attention_k_eq_v = true`.
    pub wv: Option<Vec<f32>>,
    pub wo: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

/// Complete FP32 CPU reference model (synthetic or loaded from a `Gemma4Pack`).
#[derive(Clone, Debug)]
pub struct CpuModel {
    pub cfg: Gemma4Config,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<CpuLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
}

/// Per-layer KV cache (stores post-norm/post-RoPE K and post-v_norm V).
#[derive(Clone, Debug)]
pub struct CpuKvLayer {
    pub k: Vec<f32>, // [pos][n_kv * hd]
    pub v: Vec<f32>, // [pos][n_kv * hd]
}

/// Incremental decode/prefill KV cache + vision span tags (0 = text token, >0 = image group id).
#[derive(Clone, Debug)]
pub struct CpuCache {
    pub layers: Vec<CpuKvLayer>,
    pub span_ids: Vec<u32>,
    pub len: usize,
}

impl CpuCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| CpuKvLayer { k: Vec::new(), v: Vec::new() }).collect(),
            span_ids: Vec::new(),
            len: 0,
        }
    }
}

/// `Gemma4RMSNorm` with learnable `weight` (`output * weight`, NOT `1 + weight`).
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / d as f32;
    let inv = 1.0f32 / (ms + eps).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
}

/// `Gemma4RMSNorm(..., with_scale=False)` — used for `v_norm` on QKV attention.
pub fn rms_norm_unscaled(x: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / d as f32;
    let inv = 1.0f32 / (ms + eps).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv;
    }
}

/// Exact `gelu_pytorch_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Softcap `cap * tanh(x / cap)`.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// Apply standard or proportional RoPE in-place to a single head vector `v[0..hd]` at `pos`.
///
/// Matches HuggingFace `transformers/models/gemma4/modeling_gemma4.py` (`_compute_proportional_rope_parameters`
/// + `apply_rotary_pos_emb` / `rotate_half`): `inv_freq` is zero-padded from `rotary_dim / 2` to `hd / 2`,
/// so `rotate_half` pairs `(v[i], v[i + hd / 2])` for `i in 0..rotary_dim / 2` and leaves all remaining
/// channels unrotated!
pub fn apply_rope_head(v: &mut [f32], pos: usize, rope: RopeParams) {
    let hd = v.len();
    let half_head = hd / 2;
    let r = rope.rotary_dim(hd);
    let rot_angles = r / 2;
    if rot_angles == 0 { return; }
    let denom = if rope.proportional { hd as f64 } else { r as f64 };
    let p = pos as f64;
    for i in 0..rot_angles {
        let freq = 1.0 / rope.theta.powf((2 * i) as f64 / denom);
        let ang = p * freq;
        let (s, c) = ang.sin_cos();
        let (s, c) = (s as f32, c as f32);
        let x0 = v[i];
        let x1 = v[i + half_head];
        v[i] = x0 * c - x1 * s;
        v[i + half_head] = x1 * c + x0 * s;
    }
}

/// Row-major `Y[rows, out] = X[rows, k] @ W[out, k]^T`.
pub fn matmul_nt(x: &[f32], rows: usize, k: usize, w: &[f32], out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for o in 0..out_dim {
            let wo = &w[o * k..(o + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += xr[j] * wo[j];
            }
            y[r * out_dim + o] = acc;
        }
    }
    y
}

impl CpuModel {
    /// Forward `tokens` (with optional `span_ids` for bidirectional vision blocks: 0 = text, >0 = image id),
    /// returning final logits `[tokens.len()][vocab]` and optional tapped post-layer hidden states.
    pub fn forward(
        &self,
        tokens: &[u32],
        span_ids: Option<&[u32]>,
        cache: &mut CpuCache,
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>)> {
        let t = &self.cfg.text;
        let m = tokens.len();
        ensure!(m > 0, "gemma4 cpu forward: empty token slice");
        let d = t.hidden_size;
        let eps = t.rms_norm_eps;
        let p0 = cache.len;

        // 1. Embedding lookup * sqrt(hidden_size)
        let scale = t.embed_scale();
        let mut h = vec![0.0f32; m * d];
        for (r, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            ensure!(tid < t.vocab_size, "token id {tid} >= vocab {}", t.vocab_size);
            let src = &self.embed_tokens[tid * d..(tid + 1) * d];
            for j in 0..d {
                h[r * d + j] = src[j] * scale;
            }
        }
        // Record span ids
        for r in 0..m {
            cache.span_ids.push(span_ids.map_or(0, |s| s[r]));
        }
        let mut taps = Vec::new();
        let mut xn = vec![0.0f32; m * d];
        let mut tmp_norm = vec![0.0f32; d];

        for (l, layer) in self.layers.iter().enumerate() {
            let hd = t.layer_head_dim(l);
            let nq = t.num_attention_heads;
            let nkv = t.layer_kv_heads(l);
            let gqa = nq / nkv;
            let rope = t.layer_rope(l);
            let is_sliding = layer.layer_type == LayerType::Sliding;

            // Pre-attention RMSNorm
            for r in 0..m {
                rms_norm(&h[r * d..(r + 1) * d], &layer.input_norm, eps, &mut xn[r * d..(r + 1) * d]);
            }

            // Q, K, (optional V) projections
            let mut q = matmul_nt(&xn, m, d, &layer.wq, nq * hd);
            let k_raw = matmul_nt(&xn, m, d, &layer.wk, nkv * hd);
            let v_raw = match &layer.wv {
                Some(wv) => matmul_nt(&xn, m, d, wv, nkv * hd),
                None => k_raw.clone(), // attention_k_eq_v = true
            };

            let mut k = vec![0.0f32; m * nkv * hd];
            let mut v = vec![0.0f32; m * nkv * hd];
            let mut hbuf = vec![0.0f32; hd];
            for r in 0..m {
                let pos = p0 + r;
                for hh in 0..nq {
                    let s = (r * nq + hh) * hd;
                    rms_norm(&q[s..s + hd], &layer.q_norm, eps, &mut hbuf);
                    apply_rope_head(&mut hbuf, pos, rope);
                    q[s..s + hd].copy_from_slice(&hbuf);
                }
                for hh in 0..nkv {
                    let s = (r * nkv + hh) * hd;
                    rms_norm(&k_raw[s..s + hd], &layer.k_norm, eps, &mut hbuf);
                    apply_rope_head(&mut hbuf, pos, rope);
                    k[s..s + hd].copy_from_slice(&hbuf);
                    // V-norm: unscaled unit-RMS norm (no learnable weight, no RoPE)
                    rms_norm_unscaled(&v_raw[s..s + hd], eps, &mut v[s..s + hd]);
                }
            }

            // Append to KV cache
            cache.layers[l].k.extend_from_slice(&k);
            cache.layers[l].v.extend_from_slice(&v);
            let total_len = p0 + m;

            // Self-attention (scale = 1.0, sliding window + optional bidirectional vision span)
            let mut attn_out = vec![0.0f32; m * nq * hd];
            let kv_k = &cache.layers[l].k;
            let kv_v = &cache.layers[l].v;
            for r in 0..m {
                let q_pos = p0 + r;
                let q_span = cache.span_ids[q_pos];
                let min_pos = if is_sliding { q_pos.saturating_sub(t.sliding_window - 1) } else { 0 };
                // Upper bound: causal normally, or end of same bidirectional image span
                let mut max_pos = q_pos;
                if t.bidirectional_vision_attn && q_span != 0 {
                    while max_pos + 1 < total_len && cache.span_ids[max_pos + 1] == q_span {
                        max_pos += 1;
                    }
                }
                let span_len = max_pos - min_pos + 1;
                let mut scores = vec![0.0f32; span_len];
                for hh in 0..nq {
                    let kvh = hh / gqa;
                    let qv = &q[(r * nq + hh) * hd..(r * nq + hh + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for (si, pos) in (min_pos..=max_pos).enumerate() {
                        let kv_off = (pos * nkv + kvh) * hd;
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[j] * kv_k[kv_off + j];
                        }
                        // Scale is 1.0 in Gemma 4!
                        scores[si] = dot;
                        if dot > mx { mx = dot; }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv_s = 1.0 / sum;
                    let ov = &mut attn_out[(r * nq + hh) * hd..(r * nq + hh + 1) * hd];
                    for (si, pos) in (min_pos..=max_pos).enumerate() {
                        let p = scores[si] * inv_s;
                        let kv_off = (pos * nkv + kvh) * hd;
                        for j in 0..hd {
                            ov[j] += p * kv_v[kv_off + j];
                        }
                    }
                }
            }

            // O projection -> post_attention_layernorm -> residual add
            let ao = matmul_nt(&attn_out, m, nq * hd, &layer.wo, d);
            for r in 0..m {
                rms_norm(&ao[r * d..(r + 1) * d], &layer.post_attn_norm, eps, &mut tmp_norm);
                for j in 0..d {
                    h[r * d + j] += tmp_norm[j];
                }
            }

            // Pre-feedforward RMSNorm -> GeGLU (gelu_pytorch_tanh) -> down_proj -> post_ffn_norm -> residual add
            for r in 0..m {
                rms_norm(&h[r * d..(r + 1) * d], &layer.pre_ffn_norm, eps, &mut xn[r * d..(r + 1) * d]);
            }
            let inter = t.intermediate_size;
            let gate = matmul_nt(&xn, m, d, &layer.w_gate, inter);
            let up = matmul_nt(&xn, m, d, &layer.w_up, inter);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| gelu_pytorch_tanh(g) * u).collect();
            let mlp = matmul_nt(&act, m, inter, &layer.w_down, d);
            for r in 0..m {
                rms_norm(&mlp[r * d..(r + 1) * d], &layer.post_ffn_norm, eps, &mut tmp_norm);
                for j in 0..d {
                    h[r * d + j] = (h[r * d + j] + tmp_norm[j]) * layer.layer_scalar;
                }
            }

            if tap_layers.contains(&l) {
                taps.push((l, h.clone()));
            }
        }

        cache.len = p0 + m;

        // Final norm -> LM head -> optional softcap
        for r in 0..m {
            rms_norm(&h[r * d..(r + 1) * d], &self.final_norm, eps, &mut xn[r * d..(r + 1) * d]);
        }
        let mut logits = matmul_nt(&xn, m, d, &self.lm_head, t.vocab_size);
        if let Some(cap) = t.final_logit_softcapping {
            for x in &mut logits {
                *x = softcap(*x, cap);
            }
        }
        Ok((logits, taps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4::config::Gemma4Config;

    /// Build a tiny deterministic Gemma 4 model (2 layers: 1 sliding + 1 global `k_eq_v`)
    /// to test prefill == incremental decode equivalence, sliding window, and bidirectional vision mask.
    pub(crate) fn tiny_gemma4() -> CpuModel {
        let j = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2,
                "head_dim": 8, "global_head_dim": 16, "vocab_size": 32,
                "max_position_embeddings": 64, "sliding_window": 3, "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0, "attention_k_eq_v": true,
                "use_bidirectional_attention": "vision",
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional" },
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
                }
            }
        });
        let cfg = Gemma4Config::from_json(&j, None, None).unwrap();
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 29 + seed * 43) % 97) as f32 - 48.0) * 0.015).collect()
        };
        let ones = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| 0.9 + ((i * 11 + seed * 7) % 21) as f32 * 0.01).collect()
        };
        let l0 = CpuLayer {
            layer_type: LayerType::Sliding,
            input_norm: ones(16, 1), post_attn_norm: ones(16, 2),
            pre_ffn_norm: ones(16, 3), post_ffn_norm: ones(16, 4),
            q_norm: ones(8, 5), k_norm: ones(8, 6), layer_scalar: 0.97,
            wq: mk(4 * 8 * 16, 10), wk: mk(2 * 8 * 16, 11), wv: Some(mk(2 * 8 * 16, 12)), wo: mk(16 * 4 * 8, 13),
            w_gate: mk(32 * 16, 14), w_up: mk(32 * 16, 15), w_down: mk(16 * 32, 16),
        };
        let l1 = CpuLayer {
            layer_type: LayerType::Full,
            input_norm: ones(16, 21), post_attn_norm: ones(16, 22),
            pre_ffn_norm: ones(16, 23), post_ffn_norm: ones(16, 24),
            q_norm: ones(16, 25), k_norm: ones(16, 26), layer_scalar: 1.03,
            wq: mk(4 * 16 * 16, 30), wk: mk(2 * 16 * 16, 31), wv: None, wo: mk(16 * 4 * 16, 33),
            w_gate: mk(32 * 16, 34), w_up: mk(32 * 16, 35), w_down: mk(16 * 32, 36),
        };
        CpuModel {
            cfg,
            embed_tokens: mk(32 * 16, 1),
            layers: vec![l0, l1],
            final_norm: ones(16, 99),
            lm_head: mk(32 * 16, 2),
        }
    }

    #[test]
    fn cpu_prefill_matches_token_by_token_decode_and_taps() {
        let m = tiny_gemma4();
        let toks = [2u32, 5, 11, 19, 7];
        let mut c_full = CpuCache::new(2);
        let (log_full, taps_full) = m.forward(&toks, None, &mut c_full, &[0, 1]).unwrap();
        assert_eq!(taps_full.len(), 2);

        let mut c_inc = CpuCache::new(2);
        let mut last = Vec::new();
        for &tk in &toks {
            let (lg, _) = m.forward(&[tk], None, &mut c_inc, &[]).unwrap();
            last = lg;
        }
        let tail = &log_full[(toks.len() - 1) * 32..];
        let max_d = tail.iter().zip(&last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "prefill vs token-by-token max_diff={max_d}");
        assert!(last.iter().all(|&x| x.abs() <= 30.0), "softcap must bound logits");
    }

    #[test]
    fn cpu_bidirectional_vision_mask_changes_earlier_image_token_only() {
        let m = tiny_gemma4();
        let toks = [2u32, 10, 11, 12, 7];
        let mut c_causal = CpuCache::new(2);
        let (l_causal, _) = m.forward(&toks, None, &mut c_causal, &[]).unwrap();
        let mut c_vis = CpuCache::new(2);
        let (l_vis, _) = m.forward(&toks, Some(&[0, 1, 1, 1, 0]), &mut c_vis, &[]).unwrap();
        // Token 0 (before image) is unaffected
        let d0: f32 = l_causal[..32].iter().zip(&l_vis[..32]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d0 < 1e-6);
        // Token 1 (first image token) sees tokens 2 & 3 bidirectionally -> differs from causal
        let d1: f32 = l_causal[32..64].iter().zip(&l_vis[32..64]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d1 > 1e-4, "bidirectional vision attention must attend to later tokens in same image");
    }

    #[test]
    fn proportional_rope_pairs_half_head_dim_and_leaves_unrotated_dims_untouched() {
        let rope = RopeParams { theta: 1_000_000.0, partial_rotary_factor: 0.25, proportional: true };
        let orig: Vec<f32> = (0..512).map(|i| i as f32 / 512.0).collect();
        let mut v = orig.clone();
        apply_rope_head(&mut v, 1500, rope);

        // Dims 0..64 pair with 256..320 (matching HF transformers rotate_half with zero-padded inv_freq)
        for i in 0..64 {
            let ang = 1500.0 / 1_000_000.0_f64.powf((2 * i) as f64 / 512.0);
            let (s, c) = ang.sin_cos();
            let e0 = (orig[i] as f64 * c - orig[i + 256] as f64 * s) as f32;
            let e1 = (orig[i + 256] as f64 * c + orig[i] as f64 * s) as f32;
            assert!((v[i] - e0).abs() < 1e-6, "dim {i}: got {}, want {e0}", v[i]);
            assert!((v[i + 256] - e1).abs() < 1e-6, "dim {}: got {}, want {e1}", i + 256, v[i + 256]);
        }
        // Dims 64..256 and 320..512 must be completely unrotated
        assert_eq!(&v[64..256], &orig[64..256]);
        assert_eq!(&v[320..512], &orig[320..512]);
    }
}
