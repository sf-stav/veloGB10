//! Phase 0: Exact f32/bf16 CPU oracle for `DWarp-v1` (op-for-op match to `tools/inkling2/dwarp_model.py`).
//!
//! Covers every DWarp-v1 architectural component:
//!   * 5-tap loop-trajectory fusion `[5, 17, 29, 41, 48]` + cross-loop delta `delta_13 = rmsnorm_no_weight(tap[3] - tap[1])`
//!   * Tree-aware `DynConv2` (`group_size=16`) before Attention and MLP on all layers
//!   * Unified block input: Cold `[MASK] + slot_pos_embed + sD`, Carry-Over Edit, and Pass-2 Commit
//!   * `B=16` block attention with local SWA / global context + arbitrary `u16` per-row block mask (`blk_mask`)
//!   * `DWarpHead`: Micro-RNN + `pair_gate([fin_h || next_state])` bilinear residual + `pivot_mlp`
//!   * Top-`S` shortlisted exact rejection sampling (`accept_shortlist_lazy`) + 400K-trial chi-squared lossless proof

use super::super::config::DwarpConfig;
use super::super::cpu::matmul;
use super::super::gpu::k1::{bf16_to_f32, f32_to_bf16};
use super::super::pack::open_single;
use super::gpu::fuse_alpha;
use anyhow::{ensure, Result};
use std::path::Path;

#[inline]
fn bf(x: f32) -> f32 { bf16_to_f32(f32_to_bf16(x)) }
#[inline]
fn q(x: f32, r: bool) -> f32 { if r { bf(x) } else { x } }

fn rmsnorm_w(x: &[f32], w: &[f32], eps: f32, r: bool) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let inv = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| q(g * (v * inv), r)).collect()
}

fn rmsnorm_no_w(x: &[f32], eps: f32, r: bool) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let inv = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    x.iter().map(|&v| q(v * inv, r)).collect()
}

fn rope_neox(x: &mut [f32], pos: usize, theta: f32, hd: usize, r: bool) {
    for i in 0..hd / 2 {
        let inv = 1.0f32 / theta.powf((2 * i) as f32 / hd as f32);
        let ang = pos as f32 * inv;
        let (s, c) = ang.sin_cos();
        let (a, b) = (x[i], x[i + hd / 2]);
        x[i] = q(a * c - b * s, r);
        x[i + hd / 2] = q(b * c + a * s, r);
    }
}

fn linear_op(x: &[f32], w: &[f32], bias: Option<&[f32]>, m: usize, n: usize, k: usize, r: bool) -> Vec<f32> {
    let xin: Vec<f32> = if r { x.iter().map(|&v| bf(v)).collect() } else { x.to_vec() };
    let mut y = matmul(&xin, m, w, n, k);
    if let Some(b) = bias {
        for row in 0..m {
            for c in 0..n {
                y[row * n + c] = q(y[row * n + c] + b[c], r);
            }
        }
    } else if r {
        for v in &mut y { *v = bf(*v); }
    }
    y
}

struct DynConv2Cpu {
    base_w: Vec<f32>,   // [2, D]
    dyn_proj: Vec<f32>, // [2 * ng, D]
    ng: usize,
    group_size: usize,
    d: usize,
}

impl DynConv2Cpu {
    fn apply(&self, x: &[f32], parent_idx: &[i32], m: usize, rnd: bool) -> Vec<f32> {
        let d = self.d;
        let dk = linear_op(x, &self.dyn_proj, None, m, 2 * self.ng, d, rnd);
        let mut out = vec![0.0f32; m * d];
        for r in 0..m {
            let p = parent_idx[r];
            for c in 0..d {
                let g = c / self.group_size;
                let k0 = q(self.base_w[c] + dk[r * 2 * self.ng + g], rnd);
                let k1 = q(self.base_w[d + c] + dk[r * 2 * self.ng + self.ng + g], rnd);
                let xr = x[r * d + c];
                let xp = if p >= 0 { x[(p as usize) * d + c] } else { 0.0 };
                out[r * d + c] = q(q(k0 * xr, rnd) + q(k1 * xp, rnd), rnd);
            }
        }
        out
    }
}

struct DwarpLayerCpu {
    local: bool,
    dflare: Vec<f32>,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    dconv_attn: DynConv2Cpu,
    dconv_mlp: DynConv2Cpu,
    q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, o: Vec<f32>,
    kc: Vec<f32>, vc: Vec<f32>,
    q_norm: Vec<f32>, k_norm: Vec<f32>, k_norm_ctx: Vec<f32>,
    gate: Vec<f32>, up: Vec<f32>, down: Vec<f32>,
}

pub struct DwarpCpu {
    pub cfg: DwarpConfig,
    pub alpha: Vec<f32>,
    pub alpha_f32: Vec<f32>,
    layers: Vec<DwarpLayerCpu>,
    norm: Vec<f32>,
    mask_embed: Vec<f32>,
    slot_pos_embed: Vec<f32>,
    edit_embed: Vec<f32>,
    edit_gate: Vec<f32>,
    commit_embed: Vec<f32>,
    samp_w0: Vec<f32>, samp_b0: Vec<f32>,
    samp_w2: Vec<f32>, samp_b2: Vec<f32>,
    samp_to_hidden: Vec<f32>,
    mk_dflare: Vec<f32>,
    w1: Vec<f32>,
    rnn_w: Vec<f32>, rnn_b: Vec<f32>,
    ho_w: Vec<f32>, ho_b: Vec<f32>,
    pg_w: Vec<f32>, pg_b: Vec<f32>,
    loop_delta_w: Vec<f32>,
    piv_w0: Vec<f32>, piv_b0: Vec<f32>,
    piv_w2: Vec<f32>, piv_b2: Vec<f32>,
}

/// Output of one CPU oracle forward over a single block of `M <= 16` rows.
pub struct DwarpCpuOut {
    pub s16: Vec<f32>,
    pub sd: Vec<f32>,
    pub fin: Vec<f32>,          // [M, D]
    pub delta_13: Vec<f32>,     // [D]
    pub f_rnn: Vec<f32>,        // [D]
    pub pivot_logits: Vec<f32>, // [M - 1]
    pub markov_z: Vec<f32>,     // [M - 1, R]
    pub markov_state: Vec<f32>, // [M - 1, R]
    pub step_hidden: Vec<f32>,  // [M - 1, D]
}

impl DwarpCpu {
    pub fn load(dir: &Path) -> Result<DwarpCpu> {
        let cfg = DwarpConfig::load(dir)?;
        let st = open_single(&dir.join("dwarp.safetensors"))?;
        let f = |n: &str| st.plain_f32(n);
        let d = cfg.hidden;
        let ng = d / cfg.dynconv_group_size;
        let ntaps = cfg.target_layer_ids.len();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("layers.{l}.");
            layers.push(DwarpLayerCpu {
                local: cfg.local_layer_ids.contains(&l),
                dflare: f(&format!("{p}dflare_norm.weight"))?,
                in_norm: f(&format!("{p}input_layernorm.weight"))?,
                post_norm: f(&format!("{p}post_attention_layernorm.weight"))?,
                dconv_attn: DynConv2Cpu {
                    base_w: f(&format!("{p}dconv_attn.base_w"))?,
                    dyn_proj: f(&format!("{p}dconv_attn.dyn_proj.weight"))?,
                    ng, group_size: cfg.dynconv_group_size, d,
                },
                dconv_mlp: DynConv2Cpu {
                    base_w: f(&format!("{p}dconv_mlp.base_w"))?,
                    dyn_proj: f(&format!("{p}dconv_mlp.dyn_proj.weight"))?,
                    ng, group_size: cfg.dynconv_group_size, d,
                },
                q: f(&format!("{p}q_proj.weight"))?,
                k: f(&format!("{p}k_proj.weight"))?,
                v: f(&format!("{p}v_proj.weight"))?,
                o: f(&format!("{p}o_proj.weight"))?,
                kc: f(&format!("{p}k_proj_ctx.weight"))?,
                vc: f(&format!("{p}v_proj_ctx.weight"))?,
                q_norm: f(&format!("{p}q_norm.weight"))?,
                k_norm: f(&format!("{p}k_norm.weight"))?,
                k_norm_ctx: f(&format!("{p}k_norm_ctx.weight"))?,
                gate: f(&format!("{p}gate_proj.weight"))?,
                up: f(&format!("{p}up_proj.weight"))?,
                down: f(&format!("{p}down_proj.weight"))?,
            });
        }
        let fw = f("fuse_weight")?;
        let mut alpha_f32 = vec![0.0f32; (cfg.layers + 1) * ntaps];
        for r in 0..cfg.layers + 1 {
            let row = &fw[r * ntaps..(r + 1) * ntaps];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|&x| (x - mx).exp()).collect();
            let s: f32 = e.iter().sum();
            for t in 0..ntaps { alpha_f32[r * ntaps + t] = e[t] / s; }
        }
        Ok(DwarpCpu {
            alpha: fuse_alpha(&fw, cfg.layers + 1, ntaps),
            alpha_f32,
            layers,
            norm: f("norm.weight")?,
            mask_embed: f("mask_embed")?,
            slot_pos_embed: f("slot_pos_embed")?,
            edit_embed: f("edit_embed")?,
            edit_gate: f("edit_gate")?,
            commit_embed: f("commit_embed")?,
            samp_w0: f("samp_feat.0.weight")?, samp_b0: f("samp_feat.0.bias")?,
            samp_w2: f("samp_feat.2.weight")?, samp_b2: f("samp_feat.2.bias")?,
            samp_to_hidden: f("samp_to_hidden.weight")?,
            mk_dflare: f("markov_head.dflare_norm.weight")?,
            w1: f("markov_head.markov_w1.weight")?,
            rnn_w: f("markov_head.rnn_proj.weight")?, rnn_b: f("markov_head.rnn_proj.bias")?,
            ho_w: f("markov_head.hidden_out.weight")?, ho_b: f("markov_head.hidden_out.bias")?,
            pg_w: f("markov_head.pair_gate.weight")?, pg_b: f("markov_head.pair_gate.bias")?,
            loop_delta_w: f("markov_head.loop_delta_proj.weight")?,
            piv_w0: f("markov_head.pivot_mlp.0.weight")?, piv_b0: f("markov_head.pivot_mlp.0.bias")?,
            piv_w2: f("markov_head.pivot_mlp.2.weight")?, piv_b2: f("markov_head.pivot_mlp.2.bias")?,
            cfg,
        })
    }

    pub fn mix_taps(&self, tap: &[f32], row: usize, w: &[f32], rnd: bool) -> Vec<f32> {
        let (d, nt) = (self.cfg.hidden, self.cfg.target_layer_ids.len());
        let src_a = if rnd { &self.alpha } else { &self.alpha_f32 };
        let a = &src_a[row * nt..(row + 1) * nt];
        let m: Vec<f32> = (0..d).map(|c| {
            let mut s = tap[c] * a[0];
            for i in 1..nt { s = tap[i * d + c].mul_add(a[i], s); }
            s
        }).collect();
        rmsnorm_w(&m, w, self.cfg.eps, rnd)
    }

    pub fn encode_sampler(&self, temp: f32, top_p: f32, rnd: bool) -> (Vec<f32>, Vec<f32>) {
        let is_greedy = if temp <= 1e-4 { 1.0f32 } else { 0.0f32 };
        let feats = [q(temp.clamp(0.0, 2.0), rnd), q(top_p.clamp(0.0, 1.0), rnd), q(is_greedy, rnd), q(temp * top_p, rnd)];
        let mut h1 = linear_op(&feats, &self.samp_w0, Some(&self.samp_b0), 1, 64, 4, rnd);
        for v in &mut h1 { *v = q(*v / (1.0 + (-*v).exp()), rnd); }
        let s16 = linear_op(&h1, &self.samp_w2, Some(&self.samp_b2), 1, 16, 64, rnd);
        let sd = linear_op(&s16, &self.samp_to_hidden, None, 1, self.cfg.hidden, 16, rnd);
        (s16, sd)
    }

    /// Run a single-block forward matching `DWarpV1.forward_sequence` (`N_blk = 1`).
    /// `bf16_round = true` rounds activations to bf16 after every op; `false` runs exact fp32 (matches PyTorch float32 to ~1e-5).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(
        &self,
        taps: &[f32],
        l_seq: usize,
        anchor_pos: usize,
        anchor_emb: &[f32],
        depths: &[usize],
        parent_idx: &[i32],
        blk_mask: &[u16],
        temp: f32,
        top_p: f32,
        prev_toks: &[u32],
        carry_emb: Option<&[f32]>,
        is_carry: Option<&[bool]>,
        commit_emb: Option<&[f32]>,
        is_commit: Option<&[bool]>,
        bf16_round: bool,
    ) -> Result<DwarpCpuOut> {
        let rnd = bf16_round;
        let d = self.cfg.hidden;
        let nh = self.cfg.heads;
        let nkv = self.cfg.kv_heads;
        let hd = self.cfg.head_dim;
        let inter = self.cfg.inter;
        let ntaps = self.cfg.target_layer_ids.len();
        let rank = self.cfg.markov_rank;
        let gqa = nh / nkv;
        let m = depths.len();
        ensure!(anchor_pos >= 1 && anchor_pos <= l_seq, "anchor_pos {anchor_pos} out of 1..={l_seq}");
        ensure!(taps.len() == l_seq * ntaps * d && prev_toks.len() == m - 1);

        let (s16, sd) = self.encode_sampler(temp, top_p, rnd);

        // Build block inputs
        let mut h = vec![0.0f32; m * d];
        for r in 0..m {
            if r == 0 {
                for c in 0..d { h[c] = q(anchor_emb[c], rnd); }
                continue;
            }
            let dep = depths[r];
            let commit_r = commit_emb.is_some() && is_commit.is_some_and(|ic| ic[r]);
            let carry_r = carry_emb.is_some() && is_carry.is_some_and(|ic| ic[r]);
            for c in 0..d {
                let spe = self.slot_pos_embed[dep * d + c];
                if commit_r {
                    let ce = commit_emb.unwrap()[r * d + c];
                    h[r * d + c] = q(q(ce + self.commit_embed[c], rnd) + spe, rnd);
                } else {
                    let h_cold = q(q(self.mask_embed[c] + spe, rnd) + sd[c], rnd);
                    if carry_r {
                        let gate = q(1.0 / (1.0 + (-self.edit_gate[c]).exp()), rnd);
                        let ce = carry_emb.unwrap()[r * d + c];
                        h[r * d + c] = q(h_cold + q(gate * q(ce + self.edit_embed[c], rnd), rnd), rnd);
                    } else {
                        h[r * d + c] = h_cold;
                    }
                }
            }
        }

        // 4 layers
        let scale = 1.0f32 / (hd as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            // Context K/V for positions lo..anchor_pos
            let lo = if ly.local { anchor_pos.saturating_sub(self.cfg.sliding_window) } else { 0 };
            let nctx = anchor_pos - lo;
            let mut ctx_k = vec![0.0f32; nctx * nkv * hd];
            let mut ctx_v = vec![0.0f32; nctx * nkv * hd];
            for t in 0..nctx {
                let pos = lo + t;
                let feat = self.mix_taps(&taps[pos * ntaps * d..(pos + 1) * ntaps * d], l, &ly.dflare, rnd);
                let mut kt = linear_op(&feat, &ly.kc, None, 1, nkv * hd, d, rnd);
                let vt = linear_op(&feat, &ly.vc, None, 1, nkv * hd, d, rnd);
                for kh in 0..nkv {
                    let sl = &mut kt[kh * hd..(kh + 1) * hd];
                    let nrm = rmsnorm_w(sl, &ly.k_norm_ctx, self.cfg.eps, rnd);
                    sl.copy_from_slice(&nrm);
                    rope_neox(sl, pos, self.cfg.rope_theta as f32, hd, rnd);
                }
                ctx_k[t * nkv * hd..(t + 1) * nkv * hd].copy_from_slice(&kt);
                ctx_v[t * nkv * hd..(t + 1) * nkv * hd].copy_from_slice(&vt);
            }

            // Input norm + DynConv2
            let mut x1 = vec![0.0f32; m * d];
            for r in 0..m {
                let nr = rmsnorm_w(&h[r * d..(r + 1) * d], &ly.in_norm, self.cfg.eps, rnd);
                x1[r * d..(r + 1) * d].copy_from_slice(&nr);
            }
            let x1 = ly.dconv_attn.apply(&x1, parent_idx, m, rnd);

            let mut qv = linear_op(&x1, &ly.q, None, m, nh * hd, d, rnd);
            let mut bk = linear_op(&x1, &ly.k, None, m, nkv * hd, d, rnd);
            let bv = linear_op(&x1, &ly.v, None, m, nkv * hd, d, rnd);
            for r in 0..m {
                let pos = anchor_pos + depths[r];
                for qh in 0..nh {
                    let sl = &mut qv[(r * nh + qh) * hd..(r * nh + qh + 1) * hd];
                    let nr = rmsnorm_w(sl, &ly.q_norm, self.cfg.eps, rnd);
                    sl.copy_from_slice(&nr);
                    rope_neox(sl, pos, self.cfg.rope_theta as f32, hd, rnd);
                }
                for kh in 0..nkv {
                    let sl = &mut bk[(r * nkv + kh) * hd..(r * nkv + kh + 1) * hd];
                    let nr = rmsnorm_w(sl, &ly.k_norm, self.cfg.eps, rnd);
                    sl.copy_from_slice(&nr);
                    rope_neox(sl, pos, self.cfg.rope_theta as f32, hd, rnd);
                }
            }

            // Attention over ctx[0..nctx] ++ block[0..m] with blk_mask[r]
            let ntot = nctx + m;
            let mut att = vec![0.0f32; m * nh * hd];
            for r in 0..m {
                let bmask = blk_mask[r];
                for qh in 0..nh {
                    let kh = qh / gqa;
                    let qr = &qv[(r * nh + qh) * hd..(r * nh + qh + 1) * hd];
                    let mut sc = vec![f32::NEG_INFINITY; ntot];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..ntot {
                        let kr = if t < nctx {
                            &ctx_k[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                        } else {
                            let bt = t - nctx;
                            if ((bmask >> bt) & 1) == 0 { continue; }
                            &bk[(bt * nkv + kh) * hd..(bt * nkv + kh + 1) * hd]
                        };
                        let mut dot = 0.0f64;
                        for j in 0..hd { dot += qr[j] as f64 * kr[j] as f64; }
                        let s = (dot as f32) * scale;
                        sc[t] = s;
                        if s > mx { mx = s; }
                    }
                    let mut den = 0.0f64;
                    let mut pr = vec![0.0f64; ntot];
                    for t in 0..ntot {
                        if sc[t] > f32::NEG_INFINITY {
                            let e = ((sc[t] - mx) as f64).exp();
                            pr[t] = e;
                            den += e;
                        }
                    }
                    let out = &mut att[(r * nh + qh) * hd..(r * nh + qh + 1) * hd];
                    for t in 0..ntot {
                        if pr[t] == 0.0 { continue; }
                        let w = (pr[t] / den) as f32;
                        let vr = if t < nctx {
                            &ctx_v[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]
                        } else {
                            let bt = t - nctx;
                            &bv[(bt * nkv + kh) * hd..(bt * nkv + kh + 1) * hd]
                        };
                        for j in 0..hd { out[j] += w * vr[j]; }
                    }
                    for v in out.iter_mut() { *v = q(*v, rnd); }
                }
            }

            let ao = linear_op(&att, &ly.o, None, m, d, nh * hd, rnd);
            for i in 0..m * d { h[i] = q(h[i] + ao[i], rnd); }

            let mut x2 = vec![0.0f32; m * d];
            for r in 0..m {
                let nr = rmsnorm_w(&h[r * d..(r + 1) * d], &ly.post_norm, self.cfg.eps, rnd);
                x2[r * d..(r + 1) * d].copy_from_slice(&nr);
            }
            let x2 = ly.dconv_mlp.apply(&x2, parent_idx, m, rnd);
            let gv = linear_op(&x2, &ly.gate, None, m, inter, d, rnd);
            let uv = linear_op(&x2, &ly.up, None, m, inter, d, rnd);
            let mut act = vec![0.0f32; m * inter];
            for i in 0..m * inter {
                let sg = q(gv[i] / (1.0 + (-gv[i]).exp()), rnd);
                act[i] = q(sg * uv[i], rnd);
            }
            let mo = linear_op(&act, &ly.down, None, m, d, inter, rnd);
            for i in 0..m * d { h[i] = q(h[i] + mo[i], rnd); }
        }

        // Final norm
        let mut fin = vec![0.0f32; m * d];
        for r in 0..m {
            let nr = rmsnorm_w(&h[r * d..(r + 1) * d], &self.norm, self.cfg.eps, rnd);
            fin[r * d..(r + 1) * d].copy_from_slice(&nr);
        }

        // Anchor-1 taps -> delta_13 + f_rnn
        let a_taps = &taps[(anchor_pos - 1) * ntaps * d..anchor_pos * ntaps * d];
        let f_rnn_base = self.mix_taps(a_taps, self.cfg.layers, &self.mk_dflare, rnd);
        let (idx_lo, idx_hi) = if ntaps >= 5 { (1usize, 3usize) } else { (0usize, ntaps - 1) };
        let diff: Vec<f32> = (0..d).map(|c| q(a_taps[idx_hi * d + c] - a_taps[idx_lo * d + c], rnd)).collect();
        let delta_13 = rmsnorm_no_w(&diff, self.cfg.eps, rnd);
        let ld = linear_op(&delta_13, &self.loop_delta_w, None, 1, d, d, rnd);
        let f_rnn: Vec<f32> = (0..d).map(|c| q(f_rnn_base[c] + ld[c], rnd)).collect();

        // Pivot MLP over slots 1..m-1
        let k_draft = m - 1;
        let piv_in_dim = 2 * d + 16;
        let mut piv_in = vec![0.0f32; k_draft * piv_in_dim];
        for j in 0..k_draft {
            let dst = &mut piv_in[j * piv_in_dim..(j + 1) * piv_in_dim];
            dst[..d].copy_from_slice(&fin[(j + 1) * d..(j + 2) * d]);
            dst[d..2 * d].copy_from_slice(&delta_13);
            dst[2 * d..2 * d + 16].copy_from_slice(&s16);
        }
        let mut piv_h = linear_op(&piv_in, &self.piv_w0, Some(&self.piv_b0), k_draft, 512, piv_in_dim, rnd);
        for v in &mut piv_h { *v = q(*v / (1.0 + (-*v).exp()), rnd); }
        let pivot_logits = linear_op(&piv_h, &self.piv_w2, Some(&self.piv_b2), k_draft, 1, 512, rnd);

        // Markov head teacher-forced chain
        let mut state = vec![0.0f32; rank];
        let mut markov_z = Vec::with_capacity(k_draft * rank);
        let mut markov_state = Vec::with_capacity(k_draft * rank);
        let mut step_hidden = Vec::with_capacity(k_draft * d);
        for j in 0..k_draft {
            let fin_j = &fin[(j + 1) * d..(j + 2) * d];
            let ptok = prev_toks[j] as usize;
            let w1_j = &self.w1[ptok * rank..(ptok + 1) * rank];
            let mut rin = Vec::with_capacity(2 * rank + 2 * d);
            rin.extend_from_slice(&state);
            rin.extend_from_slice(w1_j);
            rin.extend_from_slice(fin_j);
            rin.extend_from_slice(&f_rnn);
            let ry = linear_op(&rin, &self.rnn_w, Some(&self.rnn_b), 1, 3 * rank, 2 * rank + 2 * d, rnd);
            let mut next_state = vec![0.0f32; rank];
            let mut latent = vec![0.0f32; rank];
            for c in 0..rank {
                let gate = q(1.0 / (1.0 + (-ry[c]).exp()), rnd);
                next_state[c] = q(q(gate * state[c], rnd) + q(q(1.0 - gate, rnd) * q(ry[rank + c].tanh(), rnd), rnd), rnd);
                latent[c] = q(ry[2 * rank + c].tanh(), rnd);
            }
            let mut pg_in = Vec::with_capacity(d + rank);
            pg_in.extend_from_slice(fin_j);
            pg_in.extend_from_slice(&next_state);
            let pg_y = linear_op(&pg_in, &self.pg_w, Some(&self.pg_b), 1, rank, d + rank, rnd);
            let mut z = vec![0.0f32; rank];
            for c in 0..rank {
                let pg = q(pg_y[c].tanh(), rnd);
                z[c] = q(latent[c] + q(pg * w1_j[c], rnd), rnd);
            }
            let hv = linear_op(&z, &self.ho_w, Some(&self.ho_b), 1, d, rank, rnd);
            state = next_state;
            markov_state.extend_from_slice(&state);
            markov_z.extend_from_slice(&z);
            for c in 0..d { step_hidden.push(q(fin_j[c] + hv[c], rnd)); }
        }

        Ok(DwarpCpuOut { s16, sd, fin, delta_13, f_rnn, pivot_logits, markov_z, markov_state, step_hidden })
    }
}

/// Exact shortlisted speculative accept over a `S`-token draft shortlist (`q(id) = 0` outside `shortlist[j]`).
/// 100.000% mathematically lossless: emitted law == `p` identically for ANY shortlist subset `S`!
pub fn accept_shortlist_exact(
    c: usize,
    drafts: &[usize],
    p_rows: &[Vec<f64>],
    q_short: &[Vec<(usize, f64)>],
    u: &[f64],
    v: f64,
) -> (usize, usize) {
    let mut a = 0usize;
    while a < c {
        let d = drafts[a];
        let pd = p_rows[a][d];
        let qd = q_short[a].iter().find(|&&(id, _)| id == d).map_or(0.0, |&(_, q)| q);
        if !(qd > 0.0 && u[a] < pd / qd) {
            break;
        }
        a += 1;
    }
    if a == c {
        let mut acc = 0.0;
        for (i, &pr) in p_rows[c].iter().enumerate() {
            acc += pr;
            if v < acc { return (c, i); }
        }
        return (c, p_rows[c].len() - 1);
    }
    let mut w = vec![0.0f64; p_rows[a].len()];
    let mut s = 0.0;
    for (i, &pr) in p_rows[a].iter().enumerate() {
        let qi = q_short[a].iter().find(|&&(id, _)| id == i).map_or(0.0, |&(_, q)| q);
        let rw = (pr - qi).max(0.0);
        w[i] = rw;
        s += rw;
    }
    let thresh = v * s;
    let mut acc = 0.0;
    for (i, &rw) in w.iter().enumerate() {
        acc += rw;
        if thresh < acc { return (a, i); }
    }
    (a, p_rows[a].len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn draw_from(probs: &[(usize, f64)], u: f64) -> usize {
        let mut acc = 0.0;
        for &(id, p) in probs {
            acc += p;
            if u < acc { return id; }
        }
        probs.last().unwrap().0
    }

    #[test]
    fn dwarp_shortlist_rejection_sampling_is_mathematically_lossless() {
        // Gate 2 statistical exactness proof (chi2 < 26.12 at 8 df, p = 1e-3, 400,000 trials):
        // Target p has support over V = 9 tokens, drafter q is strictly shortlisted to S = 4 tokens
        // (leaving 5 target tokens with q = 0!). Residual (p - q)+ must recover exact p!
        let p = [0.22, 0.17, 0.14, 0.12, 0.10, 0.09, 0.07, 0.05, 0.04];
        let p_vec: Vec<f64> = p.to_vec();
        // Deliberately mismatched shortlist over {0, 2, 4, 8} (missing #2 highest token 1!)
        let q_short = vec![(0usize, 0.45), (2, 0.25), (4, 0.20), (8, 0.10)];
        let n_trials = 400_000usize;
        let mut counts = [0u64; 9];
        let mut rng = 0x51a7_d4a9_c0de_1234u64;
        for _ in 0..n_trials {
            let d0 = draw_from(&q_short, lcg(&mut rng));
            let d1 = draw_from(&q_short, lcg(&mut rng));
            let u0 = lcg(&mut rng);
            let u1 = lcg(&mut rng);
            let v = lcg(&mut rng);
            let (a, tok) = accept_shortlist_exact(
                2,
                &[d0, d1],
                &[p_vec.clone(), p_vec.clone(), p_vec.clone()],
                &[q_short.clone(), q_short.clone()],
                &[u0, u1],
                v,
            );
            // First emitted token is d0 if a >= 1 else tok
            let first = if a >= 1 { d0 } else { tok };
            counts[first] += 1;
        }
        let mut chi2 = 0.0f64;
        for i in 0..9 {
            let exp = p[i] * n_trials as f64;
            let diff = counts[i] as f64 - exp;
            chi2 += diff * diff / exp;
        }
        assert!(chi2 < 26.12, "shortlist rejection sampling chi2 = {chi2:.3} >= 26.12 (counts={counts:?})");
    }

    #[test]
    fn dwarp_cpu_matches_pytorch_golden_if_present() {
        let dir = Path::new("/tmp/dwarp_pert");
        let golden = dir.join("golden.safetensors");
        if !golden.exists() { return; }
        let cpu = DwarpCpu::load(dir).expect("load DwarpCpu");
        let g = open_single(&golden).expect("open golden");
        let meta_i = g.raw("meta_i32").unwrap();
        let i32v = |b: &[u8]| -> Vec<i32> { b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let mi = i32v(&meta_i);
        let (ap, l_seq, bsz) = (mi[0] as usize, mi[1] as usize, mi[2] as usize);
        let mf = g.plain_f32("meta_f32").unwrap();
        let (temp, top_p) = (mf[0], mf[1]);
        let taps = g.plain_f32("taps").unwrap();
        let anchor_emb = g.plain_f32("anchor_emb").unwrap();
        let carry_emb = g.plain_f32("carry_emb").unwrap();
        let is_carry: Vec<bool> = i32v(&g.raw("is_carry").unwrap()).into_iter().map(|x| x != 0).collect();
        let depths: Vec<usize> = i32v(&g.raw("depths").unwrap()).into_iter().map(|x| x as usize).collect();
        let parent_idx = i32v(&g.raw("parent_idx").unwrap());
        let prev_toks: Vec<u32> = i32v(&g.raw("prev_toks").unwrap()).into_iter().map(|x| x as u32).collect();
        let blk_mask = vec![((1u32 << bsz) - 1) as u16; bsz];

        let out_f32 = cpu.forward_block(
            &taps, l_seq, ap, &anchor_emb, &depths, &parent_idx, &blk_mask, temp, top_p,
            &prev_toks, Some(&carry_emb), Some(&is_carry), None, None, false,
        ).expect("forward_block f32");

        let stats = |name: &str, a: &[f32], b: &[f32]| -> (f32, f32, f32) {
            assert_eq!(a.len(), b.len());
            let (mut mx, mut mi, mut e2, mut b2, mut dot, mut a2) = (0.0f32, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                let d = (x - y).abs();
                if d > mx { mx = d; mi = i; }
                e2 += (x as f64 - y as f64).powi(2);
                a2 += (x as f64).powi(2);
                b2 += (y as f64).powi(2);
                dot += (x as f64) * (y as f64);
            }
            let rel = (e2 / b2.max(1e-30)).sqrt() as f32;
            let cos = (dot / (a2.sqrt() * b2.sqrt()).max(1e-30)) as f32;
            eprintln!("  {name:16}: max_abs={mx:.3e} (@{mi}: cpu={:.4} py={:.4}) rel_l2={rel:.4e} cos={cos:.7}", a[mi], b[mi]);
            (mx, rel, cos)
        };
        if let Ok(py_f32_fin) = g.plain_f32("f32_fin") {
            let (_, r_s16, _) = stats("f32_s16", &out_f32.s16, &g.plain_f32("f32_s16").unwrap());
            let (_, r_sd, _) = stats("f32_sD", &out_f32.sd, &g.plain_f32("f32_sD").unwrap());
            let (_, r_d13, _) = stats("f32_delta_13", &out_f32.delta_13, &g.plain_f32("f32_delta_13").unwrap());
            let (_, r_frnn, _) = stats("f32_f_rnn", &out_f32.f_rnn, &g.plain_f32("f32_f_rnn").unwrap());
            let (_, r_fin, c_fin) = stats("f32_fin", &out_f32.fin, &py_f32_fin);
            let (_, r_piv, c_piv) = stats("f32_pivot", &out_f32.pivot_logits, &g.plain_f32("f32_pivot_logits").unwrap());
            let (_, r_z, c_z) = stats("f32_markov_z", &out_f32.markov_z, &g.plain_f32("f32_markov_z").unwrap());
            let (_, r_sh, c_sh) = stats("f32_step_hidden", &out_f32.step_hidden, &g.plain_f32("f32_step_hidden").unwrap());
            assert!(r_s16 < 1e-4, "f32 s16 rel {r_s16}");
            assert!(r_sd < 1e-4, "f32 sD rel {r_sd}");
            assert!(r_d13 < 1e-4, "f32 delta_13 rel {r_d13}");
            assert!(r_frnn < 1e-3, "f32 f_rnn rel {r_frnn}");
            assert!(r_fin < 1e-3 && c_fin > 0.999999, "f32 fin rel={r_fin} cos={c_fin}");
            assert!(r_piv < 1e-3 && c_piv > 0.999999, "f32 pivot rel={r_piv} cos={c_piv}");
            assert!(r_z < 1e-3 && c_z > 0.999999, "f32 z rel={r_z} cos={c_z}");
            assert!(r_sh < 1e-3 && c_sh > 0.999999, "f32 step_hidden rel={r_sh} cos={c_sh}");
        }
        let out_bf = cpu.forward_block(
            &taps, l_seq, ap, &anchor_emb, &depths, &parent_idx, &blk_mask, temp, top_p,
            &prev_toks, Some(&carry_emb), Some(&is_carry), None, None, true,
        ).expect("forward_block bf16");
        let (_, _, c_fin_bf) = stats("bf16_fin", &out_bf.fin, &g.plain_f32("fin").unwrap());
        let (_, _, c_z_bf) = stats("bf16_markov_z", &out_bf.markov_z, &g.plain_f32("markov_z").unwrap());
        let (_, _, c_sh_bf) = stats("bf16_step_hidden", &out_bf.step_hidden, &g.plain_f32("step_hidden").unwrap());
        assert!(c_fin_bf > 0.99 && c_z_bf > 0.98 && c_sh_bf > 0.99);
    }
}
