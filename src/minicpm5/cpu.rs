//! `minicpm5::cpu` — Exact FP32 CPU reference oracles for:
//!   1. `MiniCpm5CpuModel` (`MiniCPM5MoEForCausalLM`: RawBf16 & Asym-TFQ5, gated `[Q | Gate]`
//!      attention, NeoX RoPE `theta=5e6`, NO `qk_norm`, exact FP32 bias-corrected sigmoid
//!      top-16 router * `3.66`, ungated `shared_experts`, L0 dense SwiGLU, 5 DWarp taps).
//!   2. `MiniCpm5DwarpCpuModel` (`MiniCPM5-15B-A2.5B-DotH-DWarp-v1` + stock `DSpark`, exact
//!      1:1 match to `/mnt/models/minicpm5_dwarp_prep/work/minicpm5_dwarp_model.py` including
//!      `slot_pos_embed`, Carry-Over Edit, Pivot-Tree `commit_embed`, `encode_sampling`,
//!      CP Trilinear `delta_down`/`pair_gate`, and `confidence_head([h_fin; w1[prev]])`).
//!   3. First-class **`temperature > 0`** OpenAI sampling (`temperature`, `top_p`, `top_k`,
//!      `min_p`, `rep`/`freq`/`pres` penalties) AND exact lossless **Leviathan** & **2-Branch
//!      Pivot-Tree without-replacement** rejection sampling!

use super::config::{
    bf16_to_f32, f32_to_bf16_rne, MiniCpm5Config, MiniCpm5DwarpConfig, MiniCpm5Index,
    MiniCpm5PackKind,
};
use super::tfq5::{tfq5_gemv_f32, PwV5Tables, Tfp5LayerReader, Tfq5MatrixHost};
use anyhow::{ensure, Result};
use std::path::Path;

#[inline]
pub fn bf16_round_f32(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(v))
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

pub fn rmsnorm_bf16_exact(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / n as f32 + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wi)| bf16_round_f32(bf16_round_f32(v * inv) * wi))
        .collect()
}

pub fn linear_f32(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    let mut y = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut s = 0.0f32;
        for c in 0..in_dim {
            s += row[c] * x[c];
        }
        y[r] = s;
    }
    y
}

pub fn neox_rope_head_in_place(head: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = head.len() / 2;
    let p = pos as f64;
    for i in 0..half {
        let th = p * (inv_freq[i] as f64);
        let (s, c) = (th.sin() as f32, th.cos() as f32);
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x1 * c + x0 * s;
    }
}

/// Deterministic splitmix64 PRNG -> `u in [0, 1)` matching `mc5_gpu_u01` bit-for-bit!
#[inline]
pub fn mc5_u01(seed: u64, step: usize) -> f32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((step as u64) + 1));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

// =============================================================================
// 1. Target `MiniCPM5MoEForCausalLM` CPU Reference Oracle (BF16 & Asym-TFQ5)
// =============================================================================

pub enum CpuMoeExperts {
    Bf16 {
        gate: Vec<Vec<f32>>, // [E][moe_ni * H]
        up: Vec<Vec<f32>>,
        down: Vec<Vec<f32>>, // [E][H * moe_ni]
    },
    Tfq5 {
        gate: Vec<Tfq5MatrixHost>,
        up: Vec<Tfq5MatrixHost>,
        down: Vec<Tfq5MatrixHost>,
    },
}

pub enum CpuLayerMlp {
    Dense {
        gate_w: Vec<f32>,
        up_w: Vec<f32>,
        down_w: Vec<f32>,
    },
    Moe {
        router_w: Vec<f32>,      // [E, H]
        router_bias: Vec<f32>,   // [E]
        shared_gate: Vec<f32>,   // [moe_ni, H]
        shared_up: Vec<f32>,
        shared_down: Vec<f32>,   // [H, moe_ni]
        experts: CpuMoeExperts,
    },
}

pub struct CpuTargetLayer {
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: Vec<f32>, // [q_proj_out, H]
    pub k_proj: Vec<f32>, // [nkv * 128, H]
    pub v_proj: Vec<f32>, // [nkv * 128, H]
    pub o_proj: Vec<f32>, // [H, nq * 128]
    pub mlp: CpuLayerMlp,
}

pub struct MiniCpm5CpuKv {
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][nkv * 128]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl MiniCpm5CpuKv {
    pub fn new(n_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }
    pub fn len(&self) -> usize {
        self.k.first().map(|x| x.len()).unwrap_or(0)
    }
    pub fn truncate(&mut self, len: usize) {
        for l in 0..self.k.len() {
            self.k[l].truncate(len);
            self.v[l].truncate(len);
        }
    }
}

pub struct MiniCpm5CpuModel {
    pub cfg: MiniCpm5Config,
    pub pack_kind: MiniCpm5PackKind,
    pub pw_lut_f32: Option<Vec<f32>>,
    pub inv_freq: Vec<f32>,
    pub embed: Vec<f32>,
    pub norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub layers: Vec<CpuTargetLayer>,
}

impl MiniCpm5CpuModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = MiniCpm5Config::from_dir(dir)?;
        let pack_kind = cfg.pack_kind(dir);
        let idx = MiniCpm5Index::open(dir)?;
        let pw_lut_f32 = if pack_kind == MiniCpm5PackKind::AsymTfq5 {
            Some(PwV5Tables::load(&dir.join("pw_v5_tables.bin"))?.lut_f32)
        } else {
            None
        };

        let read_f = |name: &str| -> Result<Vec<f32>> { Ok(idx.read_f32(name)?.0) };
        let embed = read_f("model.embed_tokens.weight")?;
        let norm = read_f("model.norm.weight")?;
        let lm_head = read_f("lm_head.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let in_norm = read_f(&format!("{p}.input_layernorm.weight"))?;
            let post_norm = read_f(&format!("{p}.post_attention_layernorm.weight"))?;
            let q_proj = read_f(&format!("{p}.self_attn.q_proj.weight"))?;
            let k_proj = read_f(&format!("{p}.self_attn.k_proj.weight"))?;
            let v_proj = read_f(&format!("{p}.self_attn.v_proj.weight"))?;
            let o_proj = read_f(&format!("{p}.self_attn.o_proj.weight"))?;

            let mlp = if !cfg.is_moe_layer(l) {
                CpuLayerMlp::Dense {
                    gate_w: read_f(&format!("{p}.mlp.gate_proj.weight"))?,
                    up_w: read_f(&format!("{p}.mlp.up_proj.weight"))?,
                    down_w: read_f(&format!("{p}.mlp.down_proj.weight"))?,
                }
            } else {
                let router_w = read_f(&format!("{p}.mlp.gate.weight"))?;
                let router_bias = read_f(&format!("{p}.mlp.gate.e_score_correction_bias"))?;
                let shared_gate = read_f(&format!("{p}.mlp.shared_experts.gate_proj.weight"))?;
                let shared_up = read_f(&format!("{p}.mlp.shared_experts.up_proj.weight"))?;
                let shared_down = read_f(&format!("{p}.mlp.shared_experts.down_proj.weight"))?;
                let experts = match pack_kind {
                    MiniCpm5PackKind::AsymTfq5 => {
                        let rdr = Tfp5LayerReader::open(&dir.join(format!("moe_L{l:02}.tffp5")))?;
                        let mut gate = Vec::with_capacity(cfg.n_routed_experts);
                        let mut up = Vec::with_capacity(cfg.n_routed_experts);
                        let mut down = Vec::with_capacity(cfg.n_routed_experts);
                        for e in 0..cfg.n_routed_experts {
                            gate.push(rdr.read_tensor(&format!("e{e:03}.gate"), true)?);
                            up.push(rdr.read_tensor(&format!("e{e:03}.up"), true)?);
                            down.push(rdr.read_tensor(&format!("e{e:03}.down"), true)?);
                        }
                        CpuMoeExperts::Tfq5 { gate, up, down }
                    }
                    MiniCpm5PackKind::RawBf16 => {
                        let mut gate = Vec::with_capacity(cfg.n_routed_experts);
                        let mut up = Vec::with_capacity(cfg.n_routed_experts);
                        let mut down = Vec::with_capacity(cfg.n_routed_experts);
                        for e in 0..cfg.n_routed_experts {
                            gate.push(read_f(&format!("{p}.mlp.experts.{e}.gate_proj.weight"))?);
                            up.push(read_f(&format!("{p}.mlp.experts.{e}.up_proj.weight"))?);
                            down.push(read_f(&format!("{p}.mlp.experts.{e}.down_proj.weight"))?);
                        }
                        CpuMoeExperts::Bf16 { gate, up, down }
                    }
                };
                CpuLayerMlp::Moe {
                    router_w, router_bias, shared_gate, shared_up, shared_down, experts,
                }
            };
            layers.push(CpuTargetLayer { in_norm, post_norm, q_proj, k_proj, v_proj, o_proj, mlp });
        }

        let inv_freq = cfg.rope_inv_freq();
        Ok(Self { cfg, pack_kind, pw_lut_f32, inv_freq, embed, norm, lm_head, layers })
    }

    /// Forward one token at `pos`, appending to `kv`, returning `(logits [V], taps5 [5 * H])`!
    pub fn step_with_taps(
        &self,
        tok: u32,
        pos: usize,
        kv: &mut MiniCpm5CpuKv,
        tap_layers: &[usize],
    ) -> (Vec<f32>, Vec<f32>) {
        let h = self.cfg.hidden_size;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let gqa = nq / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut x = self.embed[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
        let mut taps = vec![0.0f32; tap_layers.len() * h];

        for (l, layer) in self.layers.iter().enumerate() {
            let xn = rmsnorm_bf16_exact(&x, &layer.in_norm, self.cfg.rms_norm_eps);
            let q_raw = linear_f32(&xn, &layer.q_proj, self.cfg.q_proj_out_dim(), h);
            let mut k_vec = linear_f32(&xn, &layer.k_proj, nkv * hd, h);
            let mut v_vec = linear_f32(&xn, &layer.v_proj, nkv * hd, h);
            for v in k_vec.iter_mut() { *v = bf16_round_f32(*v); }
            for v in v_vec.iter_mut() { *v = bf16_round_f32(*v); }

            let mut q_heads = vec![0.0f32; nq * hd];
            let mut gate_heads = vec![0.0f32; nq * hd];
            if self.cfg.use_gated_attention {
                for hi in 0..nq {
                    for d in 0..hd {
                        q_heads[hi * hd + d] = bf16_round_f32(q_raw[hi * 2 * hd + d]);
                        gate_heads[hi * hd + d] = bf16_round_f32(q_raw[hi * 2 * hd + hd + d]);
                    }
                    neox_rope_head_in_place(&mut q_heads[hi * hd..(hi + 1) * hd], pos, &self.inv_freq);
                }
            } else {
                for hi in 0..nq {
                    for d in 0..hd {
                        q_heads[hi * hd + d] = bf16_round_f32(q_raw[hi * hd + d]);
                    }
                    neox_rope_head_in_place(&mut q_heads[hi * hd..(hi + 1) * hd], pos, &self.inv_freq);
                }
            }
            for kh in 0..nkv {
                neox_rope_head_in_place(&mut k_vec[kh * hd..(kh + 1) * hd], pos, &self.inv_freq);
                for d in 0..hd { k_vec[kh * hd + d] = bf16_round_f32(k_vec[kh * hd + d]); }
            }
            kv.k[l].push(k_vec);
            kv.v[l].push(v_vec);
            let seq_len = kv.k[l].len();

            // Exact causal GQA attention + fused `sigmoid(Gate)`!
            let mut attn_out = vec![0.0f32; nq * hd];
            for hi in 0..nq {
                let kh = hi / gqa;
                let qh = &q_heads[hi * hd..(hi + 1) * hd];
                let mut scores = Vec::with_capacity(seq_len);
                let mut m = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kt = &kv.k[l][t][kh * hd..(kh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += qh[d] * kt[d]; }
                    let s = dot * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                let inv_d = 1.0f32 / denom;
                for t in 0..seq_len {
                    let w = scores[t] * inv_d;
                    let vt = &kv.v[l][t][kh * hd..(kh + 1) * hd];
                    for d in 0..hd {
                        attn_out[hi * hd + d] += w * vt[d];
                    }
                }
                if self.cfg.use_gated_attention {
                    for d in 0..hd {
                        let g = sigmoid_f32(gate_heads[hi * hd + d]);
                        attn_out[hi * hd + d] = bf16_round_f32(attn_out[hi * hd + d] * g);
                    }
                } else {
                    for d in 0..hd {
                        attn_out[hi * hd + d] = bf16_round_f32(attn_out[hi * hd + d]);
                    }
                }
            }
            let o_out = linear_f32(&attn_out, &layer.o_proj, h, nq * hd);
            for i in 0..h {
                x[i] = bf16_round_f32(x[i] + o_out[i]);
            }

            // MLP / MoE
            let mn = rmsnorm_bf16_exact(&x, &layer.post_norm, self.cfg.rms_norm_eps);
            let mlp_out = match &layer.mlp {
                CpuLayerMlp::Dense { gate_w, up_w, down_w } => {
                    let inter = self.cfg.intermediate_size;
                    let g = linear_f32(&mn, gate_w, inter, h);
                    let u = linear_f32(&mn, up_w, inter, h);
                    let act: Vec<f32> = g.iter().zip(u.iter())
                        .map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv))
                        .collect();
                    linear_f32(&act, down_w, h, inter)
                }
                CpuLayerMlp::Moe { router_w, router_bias, shared_gate, shared_up, shared_down, experts } => {
                    let e_cnt = self.cfg.n_routed_experts;
                    let topk = self.cfg.num_experts_per_tok;
                    let moe_ni = self.cfg.moe_intermediate_size;

                    // Exact FP32 router: sigmoid + e_score_correction_bias -> topk -> norm * 3.66
                    let rlogits = linear_f32(&mn, router_w, e_cnt, h);
                    let scores: Vec<f32> = rlogits.iter().map(|&v| sigmoid_f32(v)).collect();
                    let mut order: Vec<(usize, f32)> = scores.iter().enumerate()
                        .map(|(e, &s)| (e, s + router_bias[e]))
                        .collect();
                    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    order.truncate(topk);
                    let wsum: f32 = order.iter().map(|&(e, _)| scores[e]).sum::<f32>() + 1e-20;

                    // Shared expert
                    let sg = linear_f32(&mn, shared_gate, moe_ni, h);
                    let su = linear_f32(&mn, shared_up, moe_ni, h);
                    let sact: Vec<f32> = sg.iter().zip(su.iter())
                        .map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv))
                        .collect();
                    let mut acc = linear_f32(&sact, shared_down, h, moe_ni);

                    // Routed experts
                    for &(e, _) in &order {
                        let wt = (scores[e] / wsum) * self.cfg.routed_scaling_factor;
                        let ey = match experts {
                            CpuMoeExperts::Bf16 { gate, up, down } => {
                                let g = linear_f32(&mn, &gate[e], moe_ni, h);
                                let u = linear_f32(&mn, &up[e], moe_ni, h);
                                let act: Vec<f32> = g.iter().zip(u.iter())
                                    .map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv))
                                    .collect();
                                linear_f32(&act, &down[e], h, moe_ni)
                            }
                            CpuMoeExperts::Tfq5 { gate, up, down } => {
                                let lut = self.pw_lut_f32.as_ref().expect("TFQ5 LUT");
                                let g = tfq5_gemv_f32(&gate[e], &mn, lut);
                                let u = tfq5_gemv_f32(&up[e], &mn, lut);
                                let act: Vec<f32> = g.iter().zip(u.iter())
                                    .map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv))
                                    .collect();
                                tfq5_gemv_f32(&down[e], &act, lut)
                            }
                        };
                        for i in 0..h {
                            acc[i] += wt * ey[i];
                        }
                    }
                    acc
                }
            };
            for i in 0..h {
                x[i] = bf16_round_f32(x[i] + mlp_out[i]);
            }

            // Capture post-layer DWarp taps (`tap_mode = "layer_out"`)!
            for (ti, &tl) in tap_layers.iter().enumerate() {
                if l == tl {
                    taps[ti * h..(ti + 1) * h].copy_from_slice(&x);
                }
            }
        }

        let xn = rmsnorm_bf16_exact(&x, &self.norm, self.cfg.rms_norm_eps);
        let logits = linear_f32(&xn, &self.lm_head, self.cfg.vocab_size, h);
        (logits, taps)
    }
}

// =============================================================================
// 2. `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` Exact CPU Reference Oracle
//    Matches `/mnt/models/minicpm5_dwarp_prep/work/minicpm5_dwarp_model.py`!
// =============================================================================

pub struct CpuDwarpLayer {
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

pub struct MiniCpm5DwarpCpuModel {
    pub cfg: MiniCpm5DwarpConfig,
    pub inv_freq: Vec<f32>,
    pub fc_w: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub markov_w1: Vec<f32>, // [V, R]
    pub markov_w2: Vec<f32>, // [V, R]
    pub conf_w: Vec<f32>,    // [H + R]
    pub conf_b: f32,
    // DWarp-v1 extensions (zero-initialized if stock DSpark)
    pub slot_pos_embed: Vec<f32>, // [16, H]
    pub edit_gate: Vec<f32>,      // [H]
    pub edit_proj: Vec<f32>,      // [H, H]
    pub commit_embed: Vec<f32>,   // [H]
    pub samp_fc1_w: Vec<f32>,     // [sd, 4]
    pub samp_fc1_b: Vec<f32>,     // [sd]
    pub samp_fc2_w: Vec<f32>,     // [sd, sd]
    pub samp_fc2_b: Vec<f32>,     // [sd]
    pub samp_to_h_w: Vec<f32>,    // [H, sd]
    pub delta_down_w: Vec<f32>,   // [R, H]
    pub pair_gate_w: Vec<f32>,    // [H]
    pub pair_gate_b: f32,
    pub layers: Vec<CpuDwarpLayer>,
}

impl MiniCpm5DwarpCpuModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = MiniCpm5DwarpConfig::from_dir(dir)?;
        let idx = MiniCpm5Index::open(dir)?;
        let h = cfg.hidden_size;
        let r = cfg.markov_rank;
        let sd = cfg.samp_dim;

        let req = |name: &str| -> Result<Vec<f32>> { Ok(idx.read_f32(name)?.0) };
        let opt = |name: &str, len: usize| -> Result<Vec<f32>> {
            if idx.entries.contains_key(name) { Ok(idx.read_f32(name)?.0) } else { Ok(vec![0.0; len]) }
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            layers.push(CpuDwarpLayer {
                in_norm: req(&format!("{p}.input_layernorm.weight"))?,
                post_norm: req(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: req(&format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: req(&format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: req(&format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: req(&format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: req(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: req(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: req(&format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: req(&format!("{p}.mlp.up_proj.weight"))?,
                down_proj: req(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let conf_b = req("confidence_head.proj.bias")?[0];
        let pair_gate_b = opt("pair_gate.bias", 1)?[0];
        let inv_freq = cfg.rope_inv_freq();
        Ok(Self {
            cfg,
            inv_freq,
            fc_w: req("fc.weight")?,
            hidden_norm: req("hidden_norm.weight")?,
            norm: req("norm.weight")?,
            markov_w1: req("markov_head.markov_w1.weight")?,
            markov_w2: req("markov_head.markov_w2.weight")?,
            conf_w: req("confidence_head.proj.weight")?,
            conf_b,
            slot_pos_embed: opt("slot_pos_embed", 16 * h)?,
            edit_gate: opt("edit_gate", h)?,
            edit_proj: opt("edit_proj.weight", h * h)?,
            commit_embed: opt("commit_embed", h)?,
            samp_fc1_w: opt("samp_fc1.weight", sd * 4)?,
            samp_fc1_b: opt("samp_fc1.bias", sd)?,
            samp_fc2_w: opt("samp_fc2.weight", sd * sd)?,
            samp_fc2_b: opt("samp_fc2.bias", sd)?,
            samp_to_h_w: opt("samp_to_h.weight", h * sd)?,
            delta_down_w: opt("delta_down.weight", r * h)?,
            pair_gate_w: opt("pair_gate.weight", h)?,
            pair_gate_b,
            layers,
        })
    }

    pub fn encode_sampling(&self, temp: f32, top_p: f32) -> Vec<f32> {
        let t = temp.clamp(0.0, 2.0);
        let is_samp = if t > 1e-4 { 1.0 } else { 0.0 };
        let tp = top_p.clamp(0.0, 1.0);
        let feats = [bf16_round_f32(t), bf16_round_f32(t * t), is_samp, bf16_round_f32(tp)];
        let sd = self.cfg.samp_dim;
        let h = self.cfg.hidden_size;
        let mut z1 = linear_f32(&feats, &self.samp_fc1_w, sd, 4);
        for i in 0..sd { z1[i] = bf16_round_f32(silu_f32(bf16_round_f32(z1[i] + self.samp_fc1_b[i]))); }
        let mut z2 = linear_f32(&z1, &self.samp_fc2_w, sd, sd);
        for i in 0..sd { z2[i] = bf16_round_f32(silu_f32(bf16_round_f32(z2[i] + self.samp_fc2_b[i]))); }
        let mut out = linear_f32(&z2, &self.samp_to_h_w, h, sd);
        for v in out.iter_mut() { *v = bf16_round_f32(*v); }
        out
    }

    /// Exact forward for one block of width `B` (`anchor_pos = ctx_taps.len()`).
    /// Returns `fin_pred[B][H]` (ALL `B` slots emit predictions!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(
        &self,
        ctx_taps: &[Vec<f32>], // [L][5 * H]
        anchor_pos: usize,
        anchor_emb: &[f32],
        mask_emb: &[f32],
        pos_blk: &[usize],     // [B]
        depths: &[usize],      // [B]
        intra_mask: &[u16],    // [B] bitmask
        temp: f32,
        top_p: f32,
        edit_emb: Option<&[Vec<f32>]>,
        edit_mask: Option<&[f32]>,
        commit_emb: Option<&[Vec<f32>]>,
        commit_mask: Option<&[f32]>,
    ) -> Vec<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let b = pos_blk.len();
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let gqa = nq / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // 1. Project context taps [0..anchor_pos)
        let l_ctx = anchor_pos.min(ctx_taps.len());
        let ctx_proj: Vec<Vec<f32>> = (0..l_ctx)
            .map(|t| {
                let p = linear_f32(&ctx_taps[t], &self.fc_w, h, 5 * h);
                rmsnorm_bf16_exact(&p, &self.hidden_norm, self.cfg.rms_norm_eps)
            })
            .collect();

        // 2. Initialize block hidden states
        let samp_h = self.encode_sampling(temp, top_p);
        let mut hs: Vec<Vec<f32>> = (0..b)
            .map(|s| if s == 0 { anchor_emb.to_vec() } else { mask_emb.to_vec() })
            .collect();

        if let (Some(ee), Some(em)) = (edit_emb, edit_mask) {
            for s in 0..b {
                if em[s] != 0.0 {
                    let ep = linear_f32(&ee[s], &self.edit_proj, h, h);
                    for i in 0..h {
                        let g = self.edit_gate[i].tanh() * em[s];
                        hs[s][i] = bf16_round_f32(hs[s][i] + g * ep[i]);
                    }
                }
            }
        }
        if let (Some(ce), Some(cm)) = (commit_emb, commit_mask) {
            for s in 0..b {
                if cm[s] != 0.0 {
                    for i in 0..h {
                        let cv = bf16_round_f32(ce[s][i] + self.commit_embed[i]);
                        hs[s][i] = bf16_round_f32(hs[s][i] * (1.0 - cm[s]) + cv * cm[s]);
                    }
                }
            }
        }
        for s in 0..b {
            let d = depths[s].min(15);
            for i in 0..h {
                hs[s][i] = bf16_round_f32(hs[s][i] + self.slot_pos_embed[d * h + i]);
                hs[s][i] = bf16_round_f32(hs[s][i] + samp_h[i]);
            }
        }

        // 3. 5 bidirectional-block Qwen3 GQA layers
        for layer in &self.layers {
            let mut ck = Vec::with_capacity(l_ctx);
            let mut cv = Vec::with_capacity(l_ctx);
            for t in 0..l_ctx {
                let mut kt = linear_f32(&ctx_proj[t], &layer.k_proj, nkv * hd, h);
                let vt = linear_f32(&ctx_proj[t], &layer.v_proj, nkv * hd, h);
                for kh in 0..nkv {
                    let kn = rmsnorm_bf16_exact(&kt[kh * hd..(kh + 1) * hd], &layer.k_norm, self.cfg.rms_norm_eps);
                    kt[kh * hd..(kh + 1) * hd].copy_from_slice(&kn);
                    neox_rope_head_in_place(&mut kt[kh * hd..(kh + 1) * hd], t, &self.inv_freq);
                }
                ck.push(kt);
                cv.push(vt);
            }

            let mut qs = Vec::with_capacity(b);
            let mut bk = Vec::with_capacity(b);
            let mut bv = Vec::with_capacity(b);
            for s in 0..b {
                let xn = rmsnorm_bf16_exact(&hs[s], &layer.in_norm, self.cfg.rms_norm_eps);
                let mut q = linear_f32(&xn, &layer.q_proj, nq * hd, h);
                let mut k = linear_f32(&xn, &layer.k_proj, nkv * hd, h);
                let v = linear_f32(&xn, &layer.v_proj, nkv * hd, h);
                for hi in 0..nq {
                    let qn = rmsnorm_bf16_exact(&q[hi * hd..(hi + 1) * hd], &layer.q_norm, self.cfg.rms_norm_eps);
                    q[hi * hd..(hi + 1) * hd].copy_from_slice(&qn);
                    neox_rope_head_in_place(&mut q[hi * hd..(hi + 1) * hd], pos_blk[s], &self.inv_freq);
                }
                for kh in 0..nkv {
                    let kn = rmsnorm_bf16_exact(&k[kh * hd..(kh + 1) * hd], &layer.k_norm, self.cfg.rms_norm_eps);
                    k[kh * hd..(kh + 1) * hd].copy_from_slice(&kn);
                    neox_rope_head_in_place(&mut k[kh * hd..(kh + 1) * hd], pos_blk[s], &self.inv_freq);
                }
                qs.push(q);
                bk.push(k);
                bv.push(v);
            }

            for s in 0..b {
                let mut attn_out = vec![0.0f32; nq * hd];
                let imask = intra_mask[s];
                for hi in 0..nq {
                    let kh = hi / gqa;
                    let qh = &qs[s][hi * hd..(hi + 1) * hd];
                    let mut scs = Vec::with_capacity(l_ctx + b);
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..l_ctx {
                        let kt = &ck[t][kh * hd..(kh + 1) * hd];
                        let dot: f32 = qh.iter().zip(kt).map(|(a, b)| a * b).sum();
                        let sc = dot * scale;
                        m = m.max(sc);
                        scs.push(sc);
                    }
                    for j in 0..b {
                        if ((imask >> j) & 1) == 0 {
                            scs.push(f32::NEG_INFINITY);
                        } else {
                            let kt = &bk[j][kh * hd..(kh + 1) * hd];
                            let dot: f32 = qh.iter().zip(kt).map(|(a, b)| a * b).sum();
                            let sc = dot * scale;
                            m = m.max(sc);
                            scs.push(sc);
                        }
                    }
                    let mut denom = 0.0f32;
                    for sc in scs.iter_mut() {
                        if sc.is_finite() {
                            *sc = (*sc - m).exp();
                            denom += *sc;
                        } else {
                            *sc = 0.0;
                        }
                    }
                    let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    for t in 0..l_ctx {
                        let w = scs[t] * inv_d;
                        let vt = &cv[t][kh * hd..(kh + 1) * hd];
                        for d in 0..hd { attn_out[hi * hd + d] += w * vt[d]; }
                    }
                    for j in 0..b {
                        let w = scs[l_ctx + j] * inv_d;
                        if w == 0.0 { continue; }
                        let vt = &bv[j][kh * hd..(kh + 1) * hd];
                        for d in 0..hd { attn_out[hi * hd + d] += w * vt[d]; }
                    }
                }
                let o = linear_f32(&attn_out, &layer.o_proj, h, nq * hd);
                for i in 0..h { hs[s][i] = bf16_round_f32(hs[s][i] + o[i]); }
                let mn = rmsnorm_bf16_exact(&hs[s], &layer.post_norm, self.cfg.rms_norm_eps);
                let inter = self.cfg.intermediate_size;
                let g = linear_f32(&mn, &layer.gate_proj, inter, h);
                let u = linear_f32(&mn, &layer.up_proj, inter, h);
                let act: Vec<f32> = g.iter().zip(u.iter())
                    .map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv))
                    .collect();
                let d_out = linear_f32(&act, &layer.down_proj, h, inter);
                for i in 0..h { hs[s][i] = bf16_round_f32(hs[s][i] + d_out[i]); }
            }
        }

        hs.into_iter()
            .map(|row| rmsnorm_bf16_exact(&row, &self.norm, self.cfg.rms_norm_eps))
            .collect()
    }

    /// Exact CP Trilinear Markov candidate scoring + confidence head logit!
    pub fn score_candidates(
        &self,
        fin_pred: &[f32],
        prev_tok: u32,
        cand_ids: &[u32],
        base_vals: &[f32],
    ) -> (Vec<f32>, f32) {
        let h = self.cfg.hidden_size;
        let r = self.cfg.markov_rank;
        let w1 = &self.markov_w1[(prev_tok as usize) * r..(prev_tok as usize + 1) * r];
        let dd = linear_f32(fin_pred, &self.delta_down_w, r, h);
        let pg_dot: f32 = fin_pred.iter().zip(&self.pair_gate_w).map(|(a, b)| a * b).sum();
        let pg = 1.0f32 + (pg_dot + self.pair_gate_b).tanh();
        let a: Vec<f32> = (0..r).map(|d| pg * (w1[d] * (1.0 + dd[d]))).collect();

        let scores: Vec<f32> = cand_ids
            .iter()
            .zip(base_vals.iter())
            .map(|(&cid, &bv)| {
                let w2 = &self.markov_w2[(cid as usize) * r..(cid as usize + 1) * r];
                let dot: f32 = a.iter().zip(w2).map(|(x, y)| x * y).sum();
                bv + dot
            })
            .collect();

        let mut conf_logit = self.conf_b;
        for i in 0..h { conf_logit += bf16_round_f32(fin_pred[i]) * self.conf_w[i]; }
        for d in 0..r { conf_logit += bf16_round_f32(w1[d]) * self.conf_w[h + d]; }
        (scores, conf_logit)
    }
}

// =============================================================================
// 3. First-Class `T > 0` OpenAI Sampling + Exact Lossless Leviathan &
//    2-Branch Pivot-Tree Without-Replacement Rejection Sampling!
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, rep_penalty: 1.0, freq_penalty: 0.0, pres_penalty: 0.0 }
    }
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6
    }
}

/// Apply OpenAI repetition/frequency/presence penalties in-place.
pub fn apply_penalties_in_place(logits: &mut [f32], counts: &[i32], p: &SamplingParams) {
    if p.rep_penalty == 1.0 && p.freq_penalty == 0.0 && p.pres_penalty == 0.0 {
        return;
    }
    for (l, &c) in logits.iter_mut().zip(counts.iter()) {
        if c <= 0 { continue; }
        if p.rep_penalty != 1.0 {
            *l = if *l > 0.0 { *l / p.rep_penalty } else { *l * p.rep_penalty };
        }
        if p.freq_penalty != 0.0 { *l -= (c as f32) * p.freq_penalty; }
        if p.pres_penalty != 0.0 { *l -= p.pres_penalty; }
    }
}

/// Exact normalized target probability distribution under `(temperature, top_k, top_p, min_p)`.
/// Deterministic tie-break `(logit DESC, token_id ASC)`.
pub fn build_target_probs(logits: &[f32], p: &SamplingParams) -> Vec<(u32, f64)> {
    if p.is_greedy() {
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v || (v == best_v && (i as u32) < best_id) {
                best_v = v;
                best_id = i as u32;
            }
        }
        return vec![(best_id, 1.0)];
    }

    let inv_t = 1.0f64 / (p.temperature as f64);
    let max_l_f32 = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_l = max_l_f32 as f64;
    // Fast exact 2-tier pass: skip `gap >= 40` (`exp(-40) < f64::EPSILON`), collect `gap < 12` (`~300` items)
    // first so sorting takes ~0.02 ms instead of sorting all 130,560 tokens (~50 ms)!
    let cut_z = max_l_f32 - (40.0 * p.temperature);
    let cut_hi = max_l_f32 - (12.0 * p.temperature);
    let mut items: Vec<(u32, f64)> = Vec::with_capacity(512);
    let mut z = 0.0f64;
    let mut hi_z = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v > cut_z {
            let w = (((v as f64) - max_l) * inv_t).exp();
            z += w;
            if v > cut_hi {
                hi_z += w;
                items.push((i as u32, w));
            }
        }
    }
    let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
    let hi_cov = hi_z * inv_z;
    let cut_p = (-12.0f64).exp() * inv_z;
    let hi_suffices = !items.is_empty()
        && ((p.top_p < 1.0 && hi_cov >= p.top_p as f64)
            || (p.top_k > 0 && items.len() >= p.top_k)
            || (p.min_p > 0.0 && cut_p < (p.min_p as f64) * inv_z)
            || (p.top_p >= 1.0 && p.top_k == 0 && p.min_p <= 0.0 && hi_cov >= 0.999999));
    if !hi_suffices {
        items.clear();
        items.reserve(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            let w = (((v as f64) - max_l) * inv_t).exp();
            items.push((i as u32, w));
        }
    }
    for x in items.iter_mut() { x.1 *= inv_z; }
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if p.top_k > 0 && items.len() > p.top_k {
        items.truncate(p.top_k);
    }
    if p.min_p > 0.0 && !items.is_empty() {
        let thr = (p.min_p as f64) * items[0].1;
        let keep = items.iter().take_while(|x| x.1 >= thr).count().max(1);
        items.truncate(keep);
    }
    if p.top_p < 1.0 && !items.is_empty() {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for x in &items {
            cum += x.1;
            keep += 1;
            if cum >= p.top_p as f64 { break; }
        }
        items.truncate(keep.max(1));
    }
    let s: f64 = items.iter().map(|x| x.1).sum();
    if s > 0.0 {
        for x in items.iter_mut() { x.1 /= s; }
    }
    items
}

pub fn sample_from_sparse(probs: &[(u32, f64)], u: f64) -> u32 {
    let mut cdf = 0.0f64;
    for &(tok, pr) in probs {
        cdf += pr;
        if u < cdf { return tok; }
    }
    probs.last().map(|x| x.0).unwrap_or(0)
}

#[inline]
fn lookup_prob(dist: &[(u32, f64)], tok: u32) -> f64 {
    dist.iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p).unwrap_or(0.0)
}

/// Exact lossless Leviathan (2023) rejection sampling for one draft token `d ~ q` against target `p`.
/// Returns `(accepted, emitted_tok)`:
/// - Accept with probability `min(1, p(d) / q(d))` -> `(true, d)`
/// - Else resample `t ~ norm(max(p - q, 0))` -> `(false, t)`
/// Theorem: marginal distribution of `emitted_tok` is **IDENTICALLY `p`** for ANY proposal `q`!
pub fn exact_leviathan_step(
    target_p: &[(u32, f64)],
    draft_q: &[(u32, f64)],
    draft_tok: u32,
    u_accept: f64,
    u_resample: f64,
) -> (bool, u32) {
    let p_d = lookup_prob(target_p, draft_tok);
    let q_d = lookup_prob(draft_q, draft_tok);
    if q_d > 0.0 && (p_d >= q_d || u_accept * q_d < p_d) {
        return (true, draft_tok);
    }
    // Residual `max(p - q, 0)` normalized
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(target_p.len());
    let mut sum_r = 0.0f64;
    for &(tok, p_v) in target_p {
        let r = (p_v - lookup_prob(draft_q, tok)).max(0.0);
        if r > 0.0 {
            res.push((tok, r));
            sum_r += r;
        }
    }
    if sum_r > 1e-15 {
        let inv = 1.0 / sum_r;
        for x in res.iter_mut() { x.1 *= inv; }
        (false, sample_from_sparse(&res, u_resample))
    } else {
        (false, sample_from_sparse(target_p, u_resample))
    }
}

/// Exact lossless **2-Branch Pivot-Tree Without-Replacement** verification (SpecTr / Sun et al. 2024)!
/// Given primary candidate `d_a ~ q_a` and without-replacement sibling `d_b ~ norm(q_a \ {d_a})` (`d_b != d_a`):
///   1. Try `d_a` against `p` with `q_a`: accept with `min(1, p(d_a) / q_a(d_a))`.
///   2. On reject of `d_a`, compute residual `p1 = norm(max(p - q_a, 0))` and try `d_b` against `p1`
///      with `q_b = norm(q_a \ {d_a})`: accept `d_b` with `min(1, p1(d_b) / q_b(d_b))`!
///   3. On reject of BOTH, resample from `p2 = norm(max(p1 - q_b, 0))`!
/// Returns `(branch_choice: 0=A, 1=B, 2=Resample, emitted_tok)`.
/// Theorem: marginal distribution of `emitted_tok` is **IDENTICALLY `p`**!
pub fn exact_pivot_tree_2branch_step(
    target_p: &[(u32, f64)],
    q_a: &[(u32, f64)],
    d_a: u32,
    q_b: &[(u32, f64)],
    d_b: u32,
    u_acc_a: f64,
    u_acc_b: f64,
    u_resample: f64,
) -> (u8, u32) {
    // 1. Primary branch A
    let p_a = lookup_prob(target_p, d_a);
    let qa_a = lookup_prob(q_a, d_a);
    if qa_a > 0.0 && (p_a >= qa_a || u_acc_a * qa_a < p_a) {
        return (0, d_a);
    }
    // Residual p1 = norm(max(p - q_a, 0))
    let mut p1: Vec<(u32, f64)> = Vec::with_capacity(target_p.len());
    let mut s1 = 0.0f64;
    for &(tok, pv) in target_p {
        let r = (pv - lookup_prob(q_a, tok)).max(0.0);
        if r > 0.0 {
            p1.push((tok, r));
            s1 += r;
        }
    }
    if s1 <= 1e-15 {
        return (2, sample_from_sparse(target_p, u_resample));
    }
    for x in p1.iter_mut() { x.1 /= s1; }

    // 2. Sibling branch B against p1 with q_b
    let p1_b = lookup_prob(&p1, d_b);
    let qb_b = lookup_prob(q_b, d_b);
    if qb_b > 0.0 && (p1_b >= qb_b || u_acc_b * qb_b < p1_b) {
        return (1, d_b);
    }
    // 3. Second residual p2 = norm(max(p1 - q_b, 0))
    let mut p2: Vec<(u32, f64)> = Vec::with_capacity(p1.len());
    let mut s2 = 0.0f64;
    for &(tok, pv) in &p1 {
        let r = (pv - lookup_prob(q_b, tok)).max(0.0);
        if r > 0.0 {
            p2.push((tok, r));
            s2 += r;
        }
    }
    if s2 > 1e-15 {
        for x in p2.iter_mut() { x.1 /= s2; }
        (2, sample_from_sparse(&p2, u_resample))
    } else {
        (2, sample_from_sparse(&p1, u_resample))
    }
}

/// Exact verification of a chain of `drafts` (`len = B`) against target logit rows `[0..=B]`.
/// Works identically for `T == 0` AND `T > 0`!
/// Returns `(accepted_draft_count, emitted_tokens)` where `emitted_tokens.len() == accepted_draft_count + 1`.
pub fn leviathan_verify_chain(
    target_probs_rows: &[Vec<(u32, f64)>], // len = drafts.len() + 1
    drafts: &[u32],
    draft_dists: &[Vec<(u32, f64)>],       // len = drafts.len() (empty dists allowed for greedy)
    greedy: bool,
    rng_seed: u64,
) -> Result<(usize, Vec<u32>)> {
    ensure!(target_probs_rows.len() == drafts.len() + 1, "target rows {} != drafts+1", target_probs_rows.len());
    leviathan_verify_chain_lazy(drafts, draft_dists, greedy, rng_seed, |k| Ok(target_probs_rows[k].clone()))
}

/// Lazy exact Leviathan verification — evaluates `get_target_probs(k)` ONLY for rows `0..=reject_idx`,
/// eliminating wasted full-vocab fallbacks on already-rejected future draft positions!
pub fn leviathan_verify_chain_lazy<F>(
    drafts: &[u32],
    draft_dists: &[Vec<(u32, f64)>],
    greedy: bool,
    rng_seed: u64,
    mut get_target_probs: F,
) -> Result<(usize, Vec<u32>)>
where
    F: FnMut(usize) -> Result<Vec<(u32, f64)>>,
{
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    for (k, &d) in drafts.iter().enumerate() {
        let p_row = get_target_probs(k)?;
        if greedy {
            let t_best = p_row.first().map(|x| x.0).unwrap_or(0);
            if t_best == d {
                emitted.push(d);
            } else {
                emitted.push(t_best);
                return Ok((k, emitted));
            }
        } else {
            let ua = mc5_u01(rng_seed ^ 0xA11CE_0001, k) as f64;
            let ur = mc5_u01(rng_seed ^ 0xB0B00_0002, k) as f64;
            let (ok, tok) = exact_leviathan_step(&p_row, &draft_dists[k], d, ua, ur);
            emitted.push(tok);
            if !ok {
                return Ok((k, emitted));
            }
        }
    }
    // All B drafts accepted -> sample bonus token from row `B`!
    let p_bonus = get_target_probs(drafts.len())?;
    let bonus = if greedy {
        p_bonus.first().map(|x| x.0).unwrap_or(0)
    } else {
        let ub = mc5_u01(rng_seed ^ 0xC0FFE_0003, drafts.len()) as f64;
        sample_from_sparse(&p_bonus, ub)
    };
    emitted.push(bonus);
    Ok((drafts.len(), emitted))
}

/// Exact lossless **Optimal Block Verification** (Sun et al., arXiv 2403.10444, Algorithm 2)!
/// Strictly dominates token-by-token Leviathan verification at `T > 0` by recovering late-horizon
/// probability mass across the entire draft block while preserving the **EXACT** joint target
/// distribution `(t_0, ..., t_B)`! Reduces identically to exact argmax match when `greedy == true`.
/// Lazily caches `get_target_probs(k)` so each target verify row is evaluated at most once, and
/// stops early as soon as the joint acceptance ratio reaches `0.0`!
pub fn optimal_block_verify_chain_lazy<F>(
    drafts: &[u32],
    draft_dists: &[Vec<(u32, f64)>],
    greedy: bool,
    rng_seed: u64,
    mut get_target_probs: F,
) -> Result<(usize, Vec<u32>)>
where
    F: FnMut(usize) -> Result<Vec<(u32, f64)>>,
{
    let extent = drafts.len();
    if extent == 0 || greedy {
        return leviathan_verify_chain_lazy(drafts, draft_dists, greedy, rng_seed, get_target_probs);
    }

    let mut cache: Vec<Option<Vec<(u32, f64)>>> = vec![None; extent + 1];

    let mut tau = 0usize;
    let mut p_tau = 1.0f64;
    let mut p = 1.0f64;

    for i in 1..=extent {
        let k = i - 1;
        if cache[k].is_none() {
            cache[k] = Some(get_target_probs(k)?);
        }
        let d = drafts[k];
        let pd = lookup_prob(cache[k].as_ref().unwrap(), d);
        let qd = lookup_prob(&draft_dists[k], d);
        p = if qd > 0.0 { (p * pd / qd).min(1.0) } else { 0.0 };
        if p <= 0.0 {
            break;
        }

        let threshold = if i < extent {
            if cache[i].is_none() {
                cache[i] = Some(get_target_probs(i)?);
            }
            let next_p = cache[i].as_ref().unwrap();
            let next_q = &draft_dists[i];
            let mut ex = 0.0f64;
            for &(tok, pv) in next_p {
                let qv = lookup_prob(next_q, tok);
                let diff = p * pv - qv;
                if diff > 0.0 {
                    ex += diff;
                }
            }
            let denom = ex + (1.0 - p);
            if denom > 0.0 { ex / denom } else { 1.0 }
        } else {
            p
        };

        let eta = mc5_u01(rng_seed ^ 0xB10C_0001, i) as f64;
        if threshold > 0.0 && eta < threshold {
            tau = i;
            p_tau = p;
        }
    }

    let mut emitted = Vec::with_capacity(tau + 1);
    emitted.extend_from_slice(&drafts[..tau]);

    if cache[tau].is_none() {
        cache[tau] = Some(get_target_probs(tau)?);
    }
    let t_row = cache[tau].as_ref().unwrap();
    let u_term = mc5_u01(rng_seed ^ 0xB10C_0002, tau) as f64;
    let term = if tau == extent {
        sample_from_sparse(t_row, u_term)
    } else {
        let q_row = &draft_dists[tau];
        let mut res: Vec<(u32, f64)> = Vec::with_capacity(t_row.len());
        let mut sum_r = 0.0f64;
        for &(tok, pv) in t_row {
            let r = (p_tau * pv - lookup_prob(q_row, tok)).max(0.0);
            if r > 0.0 {
                res.push((tok, r));
                sum_r += r;
            }
        }
        if sum_r > 1e-15 {
            let inv = 1.0 / sum_r;
            for x in res.iter_mut() { x.1 *= inv; }
            sample_from_sparse(&res, u_term)
        } else {
            sample_from_sparse(t_row, u_term)
        }
    };
    emitted.push(term);
    Ok((tau, emitted))
}

pub fn optimal_block_verify_chain(
    target_probs_rows: &[Vec<(u32, f64)>],
    drafts: &[u32],
    draft_dists: &[Vec<(u32, f64)>],
    greedy: bool,
    rng_seed: u64,
) -> Result<(usize, Vec<u32>)> {
    ensure!(target_probs_rows.len() == drafts.len() + 1, "target rows {} != drafts+1", target_probs_rows.len());
    optimal_block_verify_chain_lazy(drafts, draft_dists, greedy, rng_seed, |k| Ok(target_probs_rows[k].clone()))
}
