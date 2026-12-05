//! `ergo::cpu` — Reference-exact single-threaded deterministic CPU FP32 oracle for BOTH
//! `Amazon-FMR/Ergo` (`ErgoForCausalLM`) and `Amazon-FMR/Ergo-dspark` (`DSparkDraftModel`),
//! plus exact speculative rejection sampling.
//!
//! Used for:
//!   - End-to-end CPU unit tests on synthetic checkpoints (no GPU required)
//!   - `--probe-ergo-cpu` golden reference generation & GPU kernel parity verification
//!   - Bit-exact verification of prefill == token-by-token decode invariance

use super::config::{
    bf16_to_f32, detect_ergo_pack_kind, f32_to_bf16_rne, ErgoConfig, ErgoDsparkConfig, ErgoIndex,
    ErgoPackKind,
};
use super::pack::{e2m1_to_f32, e8m0_to_f32, ergo_residual_coeffs, transpose_bf16};
use super::tfq5::{tfq5_gemv_f32, tfq5_layer_path, Tfq5LayerHost, Tfq5LayerReader, Tfq5Tables};
use anyhow::{ensure, Result};
use std::path::Path;

#[inline]
fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

#[inline]
fn rmsnorm_slice(x: &[f32], w: &[f32], eps: f32, zero_centered: bool, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        let wi = if zero_centered { 1.0f32 + w[i] } else { w[i] };
        out[i] = x[i] * inv * wi;
    }
}

/// Matrix-vector product `y[n] = W[n, k] @ x[k]` (BF16 weights decoded to FP32).
fn linear_bf16(x: &[f32], w_bf16: &[u16], n: usize, k: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), k);
    debug_assert_eq!(w_bf16.len(), n * k);
    let mut y = vec![0.0f32; n];
    for r in 0..n {
        let wrow = &w_bf16[r * k..(r + 1) * k];
        let mut acc = 0.0f32;
        for c in 0..k {
            acc += x[c] * bf16_to_f32(wrow[c]);
        }
        y[r] = acc;
    }
    y
}

/// Dequantize and multiply OCP MXFP4 weight matrix (`w[n, k/2]` u8, `s[n, k/32]` ue8m0) by `x[k]`.
/// Exact OCP convention: element `2j` is LOW nibble, `2j+1` is HIGH nibble.
fn linear_mxfp4(x: &[f32], w_u8: &[u8], s_u8: &[u8], n: usize, k: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), k);
    debug_assert_eq!(w_u8.len(), n * (k / 2));
    debug_assert_eq!(s_u8.len(), n * (k / 32));
    let nkb = k / 32;
    let mut y = vec![0.0f32; n];
    for r in 0..n {
        let wr = &w_u8[r * (k / 2)..(r + 1) * (k / 2)];
        let sr = &s_u8[r * nkb..(r + 1) * nkb];
        let mut acc = 0.0f32;
        for kb in 0..nkb {
            let sc = e8m0_to_f32(sr[kb]);
            let mut blk = 0.0f32;
            let base = kb * 32;
            for j in 0..16 {
                let b = wr[kb * 16 + j];
                let w0 = e2m1_to_f32(b & 0xF);
                let w1 = e2m1_to_f32(b >> 4);
                blk += x[base + 2 * j] * w0 + x[base + 2 * j + 1] * w1;
            }
            acc += blk * sc;
        }
        y[r] = acc;
    }
    y
}

/// GPT-J interleaved RoPE on pairs `(2i, 2i+1)` for `Ergo` local SWA-512 layers.
fn apply_gptj_rope(head: &mut [f32], pos: usize, rope_theta: f32) {
    let hd = head.len();
    let half = hd / 2;
    let pf = pos as f64;
    for i in 0..half {
        let freq = (rope_theta as f64).powf(-(2.0 * (i as f64)) / (hd as f64));
        let ang = pf * freq;
        let c = ang.cos() as f32;
        let s = ang.sin() as f32;
        let a = head[2 * i];
        let b = head[2 * i + 1];
        head[2 * i] = a * c - b * s;
        head[2 * i + 1] = b * c + a * s;
    }
}

/// NeoX half-split RoPE on pairs `(i, i + hd/2)` for `Ergo-dspark`.
fn apply_neox_rope(head: &mut [f32], pos: usize, rope_theta: f32) {
    let hd = head.len();
    let half = hd / 2;
    let pf = pos as f64;
    for i in 0..half {
        let freq = (rope_theta as f64).powf(-(2.0 * (i as f64)) / (hd as f64));
        let ang = pf * freq;
        let c = ang.cos() as f32;
        let s = ang.sin() as f32;
        let a = head[i];
        let b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = b * c + a * s;
    }
}

pub enum CpuErgoMoeWeights {
    Mxfp4 {
        up_proj: Vec<u8>,      // [E, I, H/2]
        up_scale: Vec<u8>,     // [E, I, H/32]
        down_proj: Vec<u8>,    // [E, H, I/2]
        down_scale: Vec<u8>,   // [E, H, I/32]
    },
    Tfq5(Tfq5LayerHost),
}

pub enum CpuFfnLayer {
    Dense {
        up: Vec<u16>,   // [first_dense_inter, H]
        down: Vec<u16>, // [H, first_dense_inter]
    },
    Moe {
        gate_t: Vec<u16>,      // [E, H] (transposed on load from [H, E])
        router_bias: Vec<f32>, // [E]
        experts: CpuErgoMoeWeights,
        expert_norm: Vec<f32>, // [E, H]
        shared_up_t: Vec<u16>, // [I_s, H] (transposed on load from [H, I_s])
        shared_down_t: Vec<u16>, // [H, I_s] (transposed on load from [I_s, H])
        shared_norm: Vec<f32>, // [H]
    },
}

pub struct CpuErgoLayer {
    pub attention_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub post_attn_b: Vec<f32>,
    pub post_attn_r: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn_norm: Vec<f32>,
    pub post_ffn_b: Vec<f32>,
    pub post_ffn_r: Vec<f32>,
    pub wqkv: Vec<u16>,
    pub wo: Vec<u16>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn: CpuFfnLayer,
}

/// CPU FP32 KV cache for incremental `ErgoCpuModel` decode verification.
#[derive(Clone, Debug)]
pub struct CpuErgoKv {
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][nkv * hd]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl CpuErgoKv {
    pub fn new(n_layers: usize) -> Self {
        Self {
            k: (0..n_layers).map(|_| Vec::new()).collect(),
            v: (0..n_layers).map(|_| Vec::new()).collect(),
        }
    }
    pub fn len(&self) -> usize {
        self.k.first().map(|v| v.len()).unwrap_or(0)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Full deterministic CPU FP32 reference implementation of `Amazon-FMR/Ergo`.
pub struct ErgoCpuModel {
    pub cfg: ErgoConfig,
    pub pack_kind: ErgoPackKind,
    pub tfq5_tables: Option<Tfq5Tables>,
    pub tok_embeddings: Vec<f32>, // [V, H]
    pub norm: Vec<f32>,           // [H]
    pub output: Vec<u16>,         // [V, H] BF16
    pub layers: Vec<CpuErgoLayer>,
}

/// Output of one token forward through `ErgoCpuModel` (logits + optional DSpark taps).
pub struct CpuStepOutput {
    pub logits: Vec<f32>,
    pub taps: Vec<Vec<f32>>, // one [H] BF16-rounded vector per requested tap layer
}

impl ErgoCpuModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = ErgoConfig::from_dir(dir)?;
        let pack_kind = detect_ergo_pack_kind(dir, &cfg)?;
        let tfq5_tables = if pack_kind == ErgoPackKind::Tfq5 {
            Some(Tfq5Tables::load(dir)?)
        } else {
            None
        };
        let idx = ErgoIndex::open(dir)?;
        idx.verify_ergo_census_for_kind(&cfg, pack_kind)?;

        let tok_embeddings = idx.read_f32("tok_embeddings.weight")?;
        let norm = idx.read_f32("norm.weight")?;
        let output = idx.read_bf16("output.weight")?;

        let h = cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let attention_norm = idx.read_f32(&format!("{p}.attention_norm.weight"))?;
            let post_attention_norm = idx.read_f32(&format!("{p}.post_attention_norm.weight"))?;
            let pa_scale = idx.read_f32(&format!("{p}.post_attention_residual.scale"))?;
            let (post_attn_b, post_attn_r) = ergo_residual_coeffs(&pa_scale);
            let ffn_norm = idx.read_f32(&format!("{p}.ffn_norm.weight"))?;
            let post_ffn_norm = idx.read_f32(&format!("{p}.post_ffn_norm.weight"))?;
            let pf_scale = idx.read_f32(&format!("{p}.post_ffn_residual.scale"))?;
            let (post_ffn_b, post_ffn_r) = ergo_residual_coeffs(&pf_scale);
            let wqkv = idx.read_bf16(&format!("{p}.attention.wqkv.weight"))?;
            let wo = idx.read_bf16(&format!("{p}.attention.wo.weight"))?;
            let q_norm = idx.read_f32(&format!("{p}.attention.q_norm.weight"))?;
            let k_norm = idx.read_f32(&format!("{p}.attention.k_norm.weight"))?;

            let ffn = if cfg.is_dense_layer(l) {
                CpuFfnLayer::Dense {
                    up: idx.read_bf16(&format!("{p}.feed_forward.up.weight"))?,
                    down: idx.read_bf16(&format!("{p}.feed_forward.down.weight"))?,
                }
            } else {
                let gate_raw = idx.read_bf16(&format!("{p}.feed_forward.gate_kernel"))?;
                let gate_t = transpose_bf16(&gate_raw, h, cfg.num_experts);
                let router_bias = idx.read_f32(&format!("{p}.feed_forward.router_bias"))?;
                let experts = match pack_kind {
                    ErgoPackKind::Mxfp4Native => CpuErgoMoeWeights::Mxfp4 {
                        up_proj: idx.read_raw(&format!("{p}.feed_forward.up_proj"))?,
                        up_scale: idx.read_raw(&format!("{p}.feed_forward.up_proj_scale"))?,
                        down_proj: idx.read_raw(&format!("{p}.feed_forward.down_proj"))?,
                        down_scale: idx.read_raw(&format!("{p}.feed_forward.down_proj_scale"))?,
                    },
                    ErgoPackKind::Tfq5 => {
                        let rdr = Tfq5LayerReader::open(&tfq5_layer_path(dir, l))?;
                        let all_e: Vec<usize> = (0..cfg.num_experts).collect();
                        CpuErgoMoeWeights::Tfq5(rdr.load_experts_ep(&all_e, true)?)
                    }
                };
                let expert_norm = idx.read_f32(&format!("{p}.feed_forward.expert_output_norm.scale"))?;
                let su_raw = idx.read_bf16(&format!("{p}.feed_forward.shared_up_proj"))?;
                let shared_up_t = transpose_bf16(&su_raw, h, cfg.shared_intermediate_size);
                let sd_raw = idx.read_bf16(&format!("{p}.feed_forward.shared_down_proj"))?;
                let shared_down_t = transpose_bf16(&sd_raw, cfg.shared_intermediate_size, h);
                let shared_norm = idx.read_f32(&format!("{p}.feed_forward.shared_expert_output_norm.scale"))?;
                CpuFfnLayer::Moe {
                    gate_t,
                    router_bias,
                    experts,
                    expert_norm,
                    shared_up_t,
                    shared_down_t,
                    shared_norm,
                }
            };
            layers.push(CpuErgoLayer {
                attention_norm,
                post_attention_norm,
                post_attn_b,
                post_attn_r,
                ffn_norm,
                post_ffn_norm,
                post_ffn_b,
                post_ffn_r,
                wqkv,
                wo,
                q_norm,
                k_norm,
                ffn,
            });
        }
        idx.evict_all();
        Ok(Self { cfg, pack_kind, tfq5_tables, tok_embeddings, norm, output, layers })
    }

    /// Run one token at position `kv.len()`, appending to `kv` and optionally recording `tap_layers`.
    pub fn forward_token(
        &self,
        tok: u32,
        kv: &mut CpuErgoKv,
        tap_layers: &[usize],
    ) -> Result<CpuStepOutput> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        ensure!((tok as usize) < cfg.vocab_size, "token {tok} >= vocab {}", cfg.vocab_size);
        let pos = kv.len();

        let mut x = self.tok_embeddings[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
        let mut x_norm = vec![0.0f32; h];
        let mut post_buf = vec![0.0f32; h];
        let mut taps = Vec::with_capacity(tap_layers.len());

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm -> BF16 input
            rmsnorm_slice(&x, &layer.attention_norm, eps, false, &mut x_norm);
            for v in &mut x_norm {
                *v = bf16_round(*v);
            }

            // 2. wqkv projection
            let qkv = linear_bf16(&x_norm, &layer.wqkv, cfg.qkv_dim(), h);
            let q_raw = &qkv[0..nq * hd];
            let k_raw = &qkv[nq * hd..nq * hd + nkv * hd];
            let v_raw = &qkv[nq * hd + nkv * hd..];

            let mut q = vec![0.0f32; nq * hd];
            let mut k = vec![0.0f32; nkv * hd];
            let mut v = vec![0.0f32; nkv * hd];
            for head in 0..nq {
                rmsnorm_slice(
                    &q_raw[head * hd..(head + 1) * hd],
                    &layer.q_norm,
                    eps,
                    false,
                    &mut q[head * hd..(head + 1) * hd],
                );
                if cfg.apply_rope(l) {
                    apply_gptj_rope(&mut q[head * hd..(head + 1) * hd], pos, cfg.rope_theta);
                }
                for d in 0..hd {
                    q[head * hd + d] = bf16_round(q[head * hd + d]);
                }
            }
            for head in 0..nkv {
                rmsnorm_slice(
                    &k_raw[head * hd..(head + 1) * hd],
                    &layer.k_norm,
                    eps,
                    false,
                    &mut k[head * hd..(head + 1) * hd],
                );
                if cfg.apply_rope(l) {
                    apply_gptj_rope(&mut k[head * hd..(head + 1) * hd], pos, cfg.rope_theta);
                }
                for d in 0..hd {
                    k[head * hd + d] = bf16_round(k[head * hd + d]);
                    v[head * hd + d] = bf16_round(v_raw[head * hd + d]);
                }
            }
            kv.k[l].push(k);
            kv.v[l].push(v);

            // 3. Causal GQA attention (SWA-512 on local layers, full on global layers)
            let sw = cfg.sliding_window(l);
            let min_pos = if sw > 0 && pos + 1 > sw { pos + 1 - sw } else { 0 };
            let scale = cfg.attn_scale(l);
            let gqa = cfg.gqa_group();
            let mut sdpa_out = vec![0.0f32; nq * hd];
            for head in 0..nq {
                let kvh = head / gqa;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(pos - min_pos + 1);
                let mut m_max = f32::NEG_INFINITY;
                for p in min_pos..=pos {
                    let kh = &kv.k[l][p][kvh * hd..(kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    let sc = dot * scale;
                    if sc > m_max { m_max = sc; }
                    scores.push(sc);
                }
                let mut l_sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m_max).exp();
                    l_sum += *s;
                }
                let oh = &mut sdpa_out[head * hd..(head + 1) * hd];
                for (idx_p, p) in (min_pos..=pos).enumerate() {
                    let w = scores[idx_p] / l_sum;
                    let vh = &kv.v[l][p][kvh * hd..(kvh + 1) * hd];
                    for d in 0..hd {
                        oh[d] += w * vh[d];
                    }
                }
                for d in 0..hd {
                    oh[d] = bf16_round(oh[d]);
                }
            }

            // 4. wo + post_attention_norm + ErgoResidual
            let attn_proj = linear_bf16(&sdpa_out, &layer.wo, h, nq * hd);
            rmsnorm_slice(&attn_proj, &layer.post_attention_norm, eps, false, &mut post_buf);
            for i in 0..h {
                x[i] = post_buf[i] * layer.post_attn_b[i] + x[i] * layer.post_attn_r[i];
            }

            // 5. Pre-FFN RMSNorm -> BF16 input
            rmsnorm_slice(&x, &layer.ffn_norm, eps, false, &mut x_norm);
            for v in &mut x_norm {
                *v = bf16_round(*v);
            }

            // 6. Dense ReLU^2 FFN or MXFP4 MoE + Shared Expert
            let ffn_out = match &layer.ffn {
                CpuFfnLayer::Dense { up, down } => {
                    let mut h_act = linear_bf16(&x_norm, up, cfg.first_dense_intermediate_size, h);
                    for v in &mut h_act {
                        let r = v.max(0.0);
                        *v = bf16_round(r * r);
                    }
                    linear_bf16(&h_act, down, h, cfg.first_dense_intermediate_size)
                }
                CpuFfnLayer::Moe {
                    gate_t,
                    router_bias,
                    experts,
                    expert_norm,
                    shared_up_t,
                    shared_down_t,
                    shared_norm,
                } => {
                    let e_cnt = cfg.num_experts;
                    let top_k = cfg.num_experts_per_tok;
                    let mi = cfg.moe_intermediate_size;
                    let si = cfg.shared_intermediate_size;

                    // Router: FP32 sigmoid, top-k on scores + router_bias, gather unbiased scores
                    let r_logits = linear_bf16(&x_norm, gate_t, e_cnt, h);
                    let scores: Vec<f32> = r_logits.iter().map(|&z| 1.0f32 / (1.0f32 + (-z).exp())).collect();
                    let mut biased: Vec<(usize, f32)> = scores
                        .iter()
                        .enumerate()
                        .map(|(i, &s)| (i, s + router_bias[i]))
                        .collect();
                    biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let chosen: Vec<usize> = biased[..top_k].iter().map(|&(i, _)| i).collect();
                    let mut w_sum = 0.0f32;
                    for &e in &chosen {
                        w_sum += scores[e];
                    }
                    let denom = w_sum.max(1e-20);

                    let mut combined = vec![0.0f32; h];
                    let mut norm_e = vec![0.0f32; h];

                    match experts {
                        CpuErgoMoeWeights::Mxfp4 {
                            up_proj,
                            up_scale,
                            down_proj,
                            down_scale,
                        } => {
                            let up_e_w = mi * (h / 2);
                            let up_e_s = mi * (h / 32);
                            let dn_e_w = h * (mi / 2);
                            let dn_e_s = h * (mi / 32);
                            for &e in &chosen {
                                let rw = (scores[e] / denom) * cfg.moe_routed_scaling_factor;
                                let mut h_e = linear_mxfp4(
                                    &x_norm,
                                    &up_proj[e * up_e_w..(e + 1) * up_e_w],
                                    &up_scale[e * up_e_s..(e + 1) * up_e_s],
                                    mi,
                                    h,
                                );
                                for v in &mut h_e {
                                    let r = v.max(0.0);
                                    *v = bf16_round(r * r);
                                }
                                let y_e = linear_mxfp4(
                                    &h_e,
                                    &down_proj[e * dn_e_w..(e + 1) * dn_e_w],
                                    &down_scale[e * dn_e_s..(e + 1) * dn_e_s],
                                    h,
                                    mi,
                                );
                                rmsnorm_slice(&y_e, &expert_norm[e * h..(e + 1) * h], eps, false, &mut norm_e);
                                for i in 0..h {
                                    combined[i] += rw * bf16_round(norm_e[i]);
                                }
                            }
                        }
                        CpuErgoMoeWeights::Tfq5(tfq) => {
                            let lut_f32 = &self.tfq5_tables.as_ref().expect("tfq5_tables").lut_f32;
                            let n_sc = (mi / 128) * (h / 128);
                            for &e in &chosen {
                                let rw = (scores[e] / denom) * cfg.moe_routed_scaling_factor;
                                let mut h_e = tfq5_gemv_f32(
                                    &tfq.up_w[e * tfq.up_words_per_e..(e + 1) * tfq.up_words_per_e],
                                    &tfq.up_scales[e * n_sc..(e + 1) * n_sc],
                                    Some(&tfq.up_su[e * h..(e + 1) * h]),
                                    Some(&tfq.up_sv[e * mi..(e + 1) * mi]),
                                    lut_f32,
                                    &x_norm,
                                    mi,
                                    h,
                                    tfq.up_rate_x2,
                                    None,
                                );
                                for v in &mut h_e {
                                    let r = v.max(0.0);
                                    *v = r * r;
                                }
                                let y_e = tfq5_gemv_f32(
                                    &tfq.down_w[e * tfq.down_words_per_e..(e + 1) * tfq.down_words_per_e],
                                    &tfq.down_scales[e * n_sc..(e + 1) * n_sc],
                                    Some(&tfq.down_su[e * mi..(e + 1) * mi]),
                                    Some(&tfq.down_sv[e * h..(e + 1) * h]),
                                    lut_f32,
                                    &h_e,
                                    h,
                                    mi,
                                    tfq.down_rate_x2,
                                    None,
                                );
                                rmsnorm_slice(&y_e, &expert_norm[e * h..(e + 1) * h], eps, false, &mut norm_e);
                                for i in 0..h {
                                    combined[i] += rw * bf16_round(norm_e[i]);
                                }
                            }
                        }
                    }

                    // Shared expert
                    let mut sh = linear_bf16(&x_norm, shared_up_t, si, h);
                    for v in &mut sh {
                        let r = v.max(0.0);
                        *v = bf16_round(r * r);
                    }
                    let sy = linear_bf16(&sh, shared_down_t, h, si);
                    rmsnorm_slice(&sy, shared_norm, eps, false, &mut norm_e);
                    for i in 0..h {
                        combined[i] += norm_e[i];
                    }
                    combined
                }
            };

            // 7. post_ffn_norm + ErgoResidual
            rmsnorm_slice(&ffn_out, &layer.post_ffn_norm, eps, false, &mut post_buf);
            for i in 0..h {
                x[i] = post_buf[i] * layer.post_ffn_b[i] + x[i] * layer.post_ffn_r[i];
            }

            if tap_layers.contains(&l) {
                taps.push(x.iter().map(|&v| bf16_round(v)).collect());
            }
        }

        // 8. Final norm + lm_head
        rmsnorm_slice(&x, &self.norm, eps, false, &mut x_norm);
        for v in &mut x_norm {
            *v = bf16_round(*v);
        }
        let logits = linear_bf16(&x_norm, &self.output, cfg.vocab_size, h);
        Ok(CpuStepOutput { logits, taps })
    }

    pub fn forward_sequence(
        &self,
        tokens: &[u32],
        tap_layers: &[usize],
    ) -> Result<(CpuErgoKv, Vec<CpuStepOutput>)> {
        let mut kv = CpuErgoKv::new(self.cfg.num_hidden_layers);
        let mut outs = Vec::with_capacity(tokens.len());
        for &t in tokens {
            outs.push(self.forward_token(t, &mut kv, tap_layers)?);
        }
        Ok((kv, outs))
    }
}

// =============================================================================
// CPU FP32 Oracle for `Amazon-FMR/Ergo-dspark` (`DSparkDraftModel`)
// =============================================================================

pub struct CpuDsparkLayer {
    pub q_proj: Vec<u16>,
    pub k_proj: Vec<u16>,
    pub v_proj: Vec<u16>,
    pub o_proj: Vec<u16>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub input_ln: Vec<f32>,
    pub post_ln: Vec<f32>,
    pub gate_proj: Vec<u16>,
    pub up_proj: Vec<u16>,
    pub down_proj: Vec<u16>,
}

pub struct ErgoDsparkCpuModel {
    pub cfg: ErgoDsparkConfig,
    pub fc: Vec<u16>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub markov_w1: Vec<u16>,
    pub markov_w2: Vec<u16>,
    pub conf_w: Vec<f32>,
    pub conf_b: f32,
    pub layers: Vec<CpuDsparkLayer>,
}

#[derive(Clone, Debug)]
pub struct CpuDsparkKv {
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][nkv * hd]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl CpuDsparkKv {
    pub fn new(n_layers: usize) -> Self {
        Self {
            k: (0..n_layers).map(|_| Vec::new()).collect(),
            v: (0..n_layers).map(|_| Vec::new()).collect(),
        }
    }
    pub fn len(&self) -> usize {
        self.k.first().map(|v| v.len()).unwrap_or(0)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct CpuDsparkRoundOut {
    pub draft_tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    pub keep_len: usize,
    pub draft_logits: Vec<Vec<f32>>,
}

impl ErgoDsparkCpuModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = ErgoDsparkConfig::from_dir(dir)?;
        let idx = ErgoIndex::open(dir)?;
        idx.verify_dspark_census(&cfg)?;

        let fc = idx.read_bf16("fc.weight")?;
        let hidden_norm = idx.read_f32("hidden_norm.weight")?;
        let norm = idx.read_f32("norm.weight")?;
        let markov_w1 = idx.read_bf16("markov_head.markov_w1.weight")?;
        let markov_w2 = idx.read_bf16("markov_head.markov_w2.weight")?;
        let conf_w = idx.read_f32("confidence_head.proj.weight")?;
        let conf_b = idx.read_f32("confidence_head.proj.bias")?[0];

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{i}");
            layers.push(CpuDsparkLayer {
                q_proj: idx.read_bf16(&format!("{lp}.self_attn.q_proj.weight"))?,
                k_proj: idx.read_bf16(&format!("{lp}.self_attn.k_proj.weight"))?,
                v_proj: idx.read_bf16(&format!("{lp}.self_attn.v_proj.weight"))?,
                o_proj: idx.read_bf16(&format!("{lp}.self_attn.o_proj.weight"))?,
                q_norm: idx.read_f32(&format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: idx.read_f32(&format!("{lp}.self_attn.k_norm.weight"))?,
                input_ln: idx.read_f32(&format!("{lp}.input_layernorm.weight"))?,
                post_ln: idx.read_f32(&format!("{lp}.post_attention_layernorm.weight"))?,
                gate_proj: idx.read_bf16(&format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: idx.read_bf16(&format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: idx.read_bf16(&format!("{lp}.mlp.down_proj.weight"))?,
            });
        }
        idx.evict_all();
        Ok(Self { cfg, fc, hidden_norm, norm, markov_w1, markov_w2, conf_w, conf_b, layers })
    }

    /// Project concatenated target taps `[5*H]` -> `th = hidden_norm(fc(taps))` and append to draft KV.
    pub fn commit_context_step(&self, taps_concat: &[f32], kv: &mut CpuDsparkKv) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        ensure!(taps_concat.len() == cfg.tap_concat_dim(), "tap concat len mismatch");
        let pos = kv.len();

        let fc_out = linear_bf16(taps_concat, &self.fc, h, cfg.tap_concat_dim());
        let mut th = vec![0.0f32; h];
        rmsnorm_slice(&fc_out, &self.hidden_norm, cfg.rms_norm_eps, cfg.zero_centered_norm, &mut th);
        for v in &mut th {
            *v = bf16_round(*v);
        }

        for (li, l) in self.layers.iter().enumerate() {
            let k_raw = linear_bf16(&th, &l.k_proj, nkv * hd, h);
            let mut k = vec![0.0f32; nkv * hd];
            for head in 0..nkv {
                rmsnorm_slice(
                    &k_raw[head * hd..(head + 1) * hd],
                    &l.k_norm,
                    cfg.rms_norm_eps,
                    cfg.zero_centered_norm,
                    &mut k[head * hd..(head + 1) * hd],
                );
                apply_neox_rope(&mut k[head * hd..(head + 1) * hd], pos, cfg.rope_theta);
                for d in 0..hd {
                    k[head * hd + d] = bf16_round(k[head * hd + d]);
                }
            }
            let mut v = linear_bf16(&th, &l.v_proj, nkv * hd, h);
            for x in &mut v {
                *x = bf16_round(*x);
            }
            kv.k[li].push(k);
            kv.v[li].push(v);
        }
        Ok(())
    }

    /// Run one full block-diffusion draft round (`block_size` tokens, Markov chain + confidence head).
    pub fn draft_round(
        &self,
        anchor_tok: u32,
        kv: &CpuDsparkKv,
        target: &ErgoCpuModel,
        top_s: usize,
        conf_tau: f32,
    ) -> Result<CpuDsparkRoundOut> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let inter = cfg.intermediate_size;
        let blk = cfg.block_size;
        let gqa = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let ctx_len = kv.len();
        let pos_start = ctx_len;

        // Build input embeddings for [anchor, MASK, ..., MASK]
        let mut states: Vec<Vec<f32>> = (0..blk)
            .map(|b| {
                let tid = if b == 0 { anchor_tok } else { cfg.mask_token_id } as usize;
                target.tok_embeddings[tid * h..(tid + 1) * h]
                    .iter()
                    .map(|&v| bf16_round(v))
                    .collect()
            })
            .collect();

        for (li, l) in self.layers.iter().enumerate() {
            let mut q_blk = vec![vec![0.0f32; nh * hd]; blk];
            let mut k_blk = vec![vec![0.0f32; nkv * hd]; blk];
            let mut v_blk = vec![vec![0.0f32; nkv * hd]; blk];

            for b in 0..blk {
                let mut ln = vec![0.0f32; h];
                rmsnorm_slice(&states[b], &l.input_ln, cfg.rms_norm_eps, cfg.zero_centered_norm, &mut ln);
                for x in &mut ln { *x = bf16_round(*x); }

                let qr = linear_bf16(&ln, &l.q_proj, nh * hd, h);
                for head in 0..nh {
                    rmsnorm_slice(
                        &qr[head * hd..(head + 1) * hd],
                        &l.q_norm,
                        cfg.rms_norm_eps,
                        cfg.zero_centered_norm,
                        &mut q_blk[b][head * hd..(head + 1) * hd],
                    );
                    apply_neox_rope(&mut q_blk[b][head * hd..(head + 1) * hd], pos_start + b, cfg.rope_theta);
                    for d in 0..hd { q_blk[b][head * hd + d] = bf16_round(q_blk[b][head * hd + d]); }
                }
                let kr = linear_bf16(&ln, &l.k_proj, nkv * hd, h);
                for head in 0..nkv {
                    rmsnorm_slice(
                        &kr[head * hd..(head + 1) * hd],
                        &l.k_norm,
                        cfg.rms_norm_eps,
                        cfg.zero_centered_norm,
                        &mut k_blk[b][head * hd..(head + 1) * hd],
                    );
                    apply_neox_rope(&mut k_blk[b][head * hd..(head + 1) * hd], pos_start + b, cfg.rope_theta);
                    for d in 0..hd { k_blk[b][head * hd + d] = bf16_round(k_blk[b][head * hd + d]); }
                }
                let mut vr = linear_bf16(&ln, &l.v_proj, nkv * hd, h);
                for x in &mut vr { *x = bf16_round(*x); }
                v_blk[b] = vr;
            }

            // Bidirectional block attention over SWA-32768 context + ephemeral block KV
            let min_pos = if cfg.sliding_window > 0 && ctx_len + blk > cfg.sliding_window {
                ctx_len + blk - cfg.sliding_window
            } else {
                0
            };

            let mut next_states = Vec::with_capacity(blk);
            for b in 0..blk {
                let mut attn_o = vec![0.0f32; nh * hd];
                for head in 0..nh {
                    let kvh = head / gqa;
                    let qh = &q_blk[b][head * hd..(head + 1) * hd];
                    let mut scores = Vec::with_capacity((ctx_len - min_pos) + blk);
                    let mut m_max = f32::NEG_INFINITY;
                    for p in min_pos..ctx_len {
                        let kh = &kv.k[li][p][kvh * hd..(kvh + 1) * hd];
                        let dot: f32 = (0..hd).map(|d| qh[d] * kh[d]).sum();
                        let sc = dot * scale;
                        if sc > m_max { m_max = sc; }
                        scores.push(sc);
                    }
                    for jb in 0..blk {
                        let kh = &k_blk[jb][kvh * hd..(kvh + 1) * hd];
                        let dot: f32 = (0..hd).map(|d| qh[d] * kh[d]).sum();
                        let sc = dot * scale;
                        if sc > m_max { m_max = sc; }
                        scores.push(sc);
                    }
                    let mut l_sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m_max).exp();
                        l_sum += *s;
                    }
                    let oh = &mut attn_o[head * hd..(head + 1) * hd];
                    let mut si = 0usize;
                    for p in min_pos..ctx_len {
                        let w = scores[si] / l_sum;
                        si += 1;
                        let vh = &kv.v[li][p][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd { oh[d] += w * vh[d]; }
                    }
                    for jb in 0..blk {
                        let w = scores[si] / l_sum;
                        si += 1;
                        let vh = &v_blk[jb][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd { oh[d] += w * vh[d]; }
                    }
                    for d in 0..hd { oh[d] = bf16_round(oh[d]); }
                }
                let o_proj = linear_bf16(&attn_o, &l.o_proj, h, nh * hd);
                let mut h2 = vec![0.0f32; h];
                for i in 0..h { h2[i] = states[b][i] + o_proj[i]; }

                let mut post_ln = vec![0.0f32; h];
                rmsnorm_slice(&h2, &l.post_ln, cfg.rms_norm_eps, cfg.zero_centered_norm, &mut post_ln);
                for x in &mut post_ln { *x = bf16_round(*x); }
                let gate = linear_bf16(&post_ln, &l.gate_proj, inter, h);
                let up = linear_bf16(&post_ln, &l.up_proj, inter, h);
                let mut ffn_in = vec![0.0f32; inter];
                for i in 0..inter {
                    let g = gate[i];
                    let silu = g / (1.0f32 + (-g).exp());
                    ffn_in[i] = bf16_round(silu * up[i]);
                }
                let dn = linear_bf16(&ffn_in, &l.down_proj, h, inter);
                for i in 0..h { h2[i] += dn[i]; }
                next_states.push(h2);
            }
            states = next_states;
        }

        // Final norm + borrowed target lm_head
        let mut h_final = Vec::with_capacity(blk);
        let mut logits0 = Vec::with_capacity(blk);
        for b in 0..blk {
            let mut hn = vec![0.0f32; h];
            rmsnorm_slice(&states[b], &self.norm, cfg.rms_norm_eps, cfg.zero_centered_norm, &mut hn);
            for x in &mut hn { *x = bf16_round(*x); }
            let l0 = linear_bf16(&hn, &target.output, cfg.vocab_size, h);
            h_final.push(hn);
            logits0.push(l0);
        }

        // Teacher-forced Markov chain + confidence head survival truncation
        let rank = cfg.markov_rank;
        let vocab = cfg.vocab_size;
        let mut draft_tokens = Vec::with_capacity(blk);
        let mut confidences = Vec::with_capacity(blk.saturating_sub(1));
        let mut draft_logits = Vec::with_capacity(blk);
        let mut prev = anchor_tok as usize;
        let mut surv = 1.0f32;
        let mut keep_len = blk;

        for k in 0..blk {
            let w1_row: Vec<f32> = self.markov_w1[prev * rank..(prev + 1) * rank]
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();

            if k > 0 {
                let mut dot = self.conf_b;
                for i in 0..h { dot += h_final[k][i] * self.conf_w[i]; }
                for i in 0..rank { dot += w1_row[i] * self.conf_w[h + i]; }
                let c = 1.0f32 / (1.0f32 + (-dot).exp());
                confidences.push(c);
                surv *= c;
                if conf_tau > 0.0 && surv < conf_tau && keep_len == blk {
                    keep_len = k;
                }
            }

            let mut adj = logits0[k].clone();
            if top_s > 0 && top_s < vocab {
                let mut order: Vec<usize> = (0..vocab).collect();
                order.sort_by(|&a, &b| logits0[k][b].total_cmp(&logits0[k][a]).then_with(|| a.cmp(&b)));
                for &v in &order[..top_s] {
                    let w2r = &self.markov_w2[v * rank..(v + 1) * rank];
                    let mut m = 0.0f32;
                    for d in 0..rank { m += bf16_to_f32(w2r[d]) * w1_row[d]; }
                    adj[v] += m;
                }
            } else {
                for v in 0..vocab {
                    let w2r = &self.markov_w2[v * rank..(v + 1) * rank];
                    let mut m = 0.0f32;
                    for d in 0..rank { m += bf16_to_f32(w2r[d]) * w1_row[d]; }
                    adj[v] += m;
                }
            }

            let mut best_id = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (v, &lv) in adj.iter().enumerate() {
                if lv > best_v { best_v = lv; best_id = v; }
            }
            draft_tokens.push(best_id as u32);
            draft_logits.push(adj);
            prev = best_id;
        }

        Ok(CpuDsparkRoundOut { draft_tokens, confidences, keep_len, draft_logits })
    }
}

/// Deterministic softmax in FP32.
fn softmax_f32(logits: &[f32], temp: f32) -> Vec<f32> {
    let inv_t = 1.0f32 / temp.max(1e-6);
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&x| ((x - m) * inv_t).exp()).collect();
    let s: f32 = p.iter().sum();
    for x in &mut p { *x /= s; }
    p
}

#[inline]
fn argmax_tie_low(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v { best_v = v; best_i = i; }
    }
    best_i as u32
}

#[inline]
fn sm64_uniform(seed: u64, ctr: u64) -> f64 {
    let mut z = seed.wrapping_add(ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

/// Lossless speculative rejection sampling (greedy when `temp <= 0.0`, exact Leviathan/DSpark
/// residual `max(q - alpha * p, 0)` when `temp > 0.0`).
/// `target_logits` has length `draft_tokens.len() + 1` (the bonus slot at the end).
pub fn exact_rejection_sample(
    draft_tokens: &[u32],
    draft_logits: &[Vec<f32>],
    target_logits: &[Vec<f32>],
    temp: f32,
    seed: u64,
    pos_base: usize,
) -> (Vec<u32>, usize) {
    assert_eq!(target_logits.len(), draft_tokens.len() + 1);
    assert_eq!(draft_logits.len(), draft_tokens.len());
    let mut emitted = Vec::with_capacity(draft_tokens.len() + 1);
    let mut n_acc = 0usize;

    if temp <= 0.0 {
        for (i, &d) in draft_tokens.iter().enumerate() {
            let t_tok = argmax_tie_low(&target_logits[i]);
            if d == t_tok {
                emitted.push(d);
                n_acc += 1;
            } else {
                emitted.push(t_tok);
                return (emitted, n_acc);
            }
        }
        emitted.push(argmax_tie_low(&target_logits[draft_tokens.len()]));
        return (emitted, n_acc);
    }

    let alpha = (-5e-5f32).exp();
    for (i, &d) in draft_tokens.iter().enumerate() {
        let q = softmax_f32(&target_logits[i], temp);
        let p = softmax_f32(&draft_logits[i], temp);
        let qi = q[d as usize];
        let pi = p[d as usize].max(1e-30);
        let acc_prob = (qi / pi).min(1.0) as f64;
        let u = sm64_uniform(seed, ((pos_base + i) as u64) * 3 + 2);
        if u < acc_prob {
            emitted.push(d);
            n_acc += 1;
        } else {
            let r: Vec<f32> = q.iter().zip(&p).map(|(&qv, &pv)| (qv - alpha * pv).max(0.0)).collect();
            let rs: f32 = r.iter().sum();
            let corr = if rs > 0.0 {
                let u2 = sm64_uniform(seed, ((pos_base + i) as u64) * 3 + 1) as f32 * rs;
                let mut cdf = 0.0f32;
                let mut pick = 0u32;
                for (v, &rv) in r.iter().enumerate() {
                    cdf += rv;
                    if cdf >= u2 { pick = v as u32; break; }
                }
                pick
            } else {
                argmax_tie_low(&target_logits[i])
            };
            emitted.push(corr);
            return (emitted, n_acc);
        }
    }
    // All drafts accepted -> sample bonus token from target_logits[K]
    let q_bonus = softmax_f32(&target_logits[draft_tokens.len()], temp);
    let ub = sm64_uniform(seed, ((pos_base + draft_tokens.len()) as u64) * 3) as f32;
    let mut cdf = 0.0f32;
    let mut bonus = 0u32;
    for (v, &qv) in q_bonus.iter().enumerate() {
        cdf += qv;
        if cdf >= ub { bonus = v as u32; break; }
    }
    emitted.push(bonus);
    (emitted, n_acc)
}
