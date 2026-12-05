//! Exact FP32 CPU reference oracle for `FlintForCausalLM` (`flint_sglang/model.py` parity).
//!
//! Used by `--probe-flint-pack` (4-layer / N-layer GPU vs CPU rel-L2 & top-1 verification on both
//! `RecursiveSI/flint-v1.1-nvfp4` and `RecursiveSI/flint-v1.1`) and unit tests.

use super::config::FlintConfig;
use super::pack::FlintPack;
use anyhow::Result;
use std::path::Path;

#[inline]
fn round_bf16(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

pub fn rmsnorm_bf16(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let ss: f32 = x.iter().map(|&v| { let b = round_bf16(v); b * b }).sum::<f32>() / (d as f32);
    let inv = 1.0f32 / (ss + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| round_bf16(round_bf16(xi) * inv * round_bf16(wi)))
        .collect()
}

pub fn matvec_f32(w: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut s = 0.0f32;
        for c in 0..k {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

pub fn apply_neox_rope_inplace(vec_hd: &mut [f32], pos: usize, inv_freq: &[f32; 64]) {
    assert_eq!(vec_hd.len(), 128);
    for j in 0..64 {
        let ang = (pos as f64) * (inv_freq[j] as f64);
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let x0 = vec_hd[j];
        let x1 = vec_hd[j + 64];
        vec_hd[j] = round_bf16(x0 * c - x1 * s);
        vec_hd[j + 64] = round_bf16(x1 * c + x0 * s);
    }
}

/// Exact learned-sink causal / sliding-window attention for 1 query position `q_pos`:
/// `denom = exp(sink[h] - m) + sum_j exp(s_j - m)`, `out = sum_j (exp(s_j - m) / denom) * v_j`.
pub fn attn_step_cpu(
    q: &[f32],                   // [nq * 128]
    k_hist: &[Vec<f32>],         // [seq_len][nkv * 128]
    v_hist: &[Vec<f32>],         // [seq_len][nkv * 128]
    sink: &[f32],                // [nq]
    nq: usize,
    nkv: usize,
    sliding_window: usize,       // 0 for full attention, 513 for sliding
) -> Vec<f32> {
    let seq_len = k_hist.len();
    assert!(seq_len >= 1 && seq_len == v_hist.len());
    let q_pos = seq_len - 1;
    let min_p = if sliding_window > 0 && q_pos + 1 > sliding_window {
        q_pos + 1 - sliding_window
    } else {
        0
    };
    let gqa = nq / nkv;
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut out = vec![0.0f32; nq * 128];

    for h in 0..nq {
        let kvh = h / gqa;
        let qh = &q[h * 128..(h + 1) * 128];
        let mut m = round_bf16(sink[h]);
        let mut scores = Vec::with_capacity(q_pos + 1 - min_p);
        for p in min_p..=q_pos {
            let kh = &k_hist[p][kvh * 128..(kvh + 1) * 128];
            let dot: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
            let s = dot * scale;
            if s > m {
                m = s;
            }
            scores.push((p, s));
        }
        let mut denom = (round_bf16(sink[h]) - m).exp();
        let mut acc = [0.0f32; 128];
        for &(p, s) in &scores {
            let w = (s - m).exp();
            denom += w;
            let vh = &v_hist[p][kvh * 128..(kvh + 1) * 128];
            for d in 0..128 {
                acc[d] += w * vh[d];
            }
        }
        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        for d in 0..128 {
            out[h * 128 + d] = round_bf16(acc[d] * inv);
        }
    }
    out
}

/// Flint sigmoid top-K router (`flint_sglang/model.py` `sigmoid_routing`).
pub fn sigmoid_topk(logits: &[f32], bias: Option<&[f32]>, topk: usize) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = logits.iter().map(|&x| 1.0f32 / (1.0f32 + (-x).exp())).collect();
    let mut order: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, s + bias.map_or(0.0, |b| b[i])))
        .collect();
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    let chosen = &order[..topk];
    let sum_w: f32 = chosen.iter().map(|&(i, _)| scores[i]).sum::<f32>() + 1e-20;
    chosen.iter().map(|&(i, _)| (i, scores[i] / sum_w)).collect()
}

pub fn swiglu_mlp_cpu(
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    x: &[f32],
    ni: usize,
    d: usize,
) -> Vec<f32> {
    let g = matvec_f32(gate_w, x, ni, d);
    let u = matvec_f32(up_w, x, ni, d);
    let mut mid = vec![0.0f32; ni];
    for i in 0..ni {
        let sg = g[i] / (1.0f32 + (-g[i]).exp());
        mid[i] = round_bf16(sg * u[i]);
    }
    matvec_f32(down_w, &mid, d, ni)
}

/// Run an exact FP32 CPU slice forward over layers `0..n_layers` on `tokens`, returning final hidden
/// states `[tokens.len()][hidden_size]` (plus full-model logits of the last token when `n_layers == cfg.num_hidden_layers`).
pub fn forward_cpu_slice(
    pack: &FlintPack,
    tokens: &[u32],
    n_layers: usize,
) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>)> {
    let cfg: &FlintConfig = &pack.cfg;
    let nl = n_layers.min(cfg.num_hidden_layers);
    let d = cfg.hidden_size;
    let nq = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let inv_freq = cfg.inv_freq_64();

    let emb = pack.read_f32("model.embed_tokens.weight")?;
    let mut h_seq: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&id| emb[(id as usize) * d..(id as usize + 1) * d].to_vec())
        .collect();

    for l in 0..nl {
        let p = format!("model.layers.{l}");
        let in_ln = pack.read_f32(&format!("{p}.input_layernorm.weight"))?;
        let post_ln = pack.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
        let q_norm = pack.read_f32(&format!("{p}.self_attn.q_norm.weight"))?;
        let k_norm = pack.read_f32(&format!("{p}.self_attn.k_norm.weight"))?;
        let sink = if cfg.learnable_sinks {
            pack.read_f32(&format!("{p}.self_attn.softmax_offset"))?
        } else {
            vec![-3.4028235e38; nq]
        };
        let (qw, _, _) = pack.read_linear_f32(&format!("{p}.self_attn.q_proj"))?;
        let (kw, _, _) = pack.read_linear_f32(&format!("{p}.self_attn.k_proj"))?;
        let (vw, _, _) = pack.read_linear_f32(&format!("{p}.self_attn.v_proj"))?;
        let (ow, _, _) = pack.read_linear_f32(&format!("{p}.self_attn.o_proj"))?;

        let sw = if cfg.is_sliding_layer(l) { cfg.sliding_window } else { 0 };
        let skip_rope = cfg.skip_rope(l);
        let mut k_hist: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut v_hist: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());

        for (pos, h) in h_seq.iter_mut().enumerate() {
            let xn = rmsnorm_bf16(h, &in_ln, cfg.rms_norm_eps);
            let mut q = matvec_f32(&qw, &xn, nq * 128, d);
            let mut k = matvec_f32(&kw, &xn, nkv * 128, d);
            let v: Vec<f32> = matvec_f32(&vw, &xn, nkv * 128, d).into_iter().map(round_bf16).collect();

            for hh in 0..nq {
                let qn = rmsnorm_bf16(&q[hh * 128..(hh + 1) * 128], &q_norm, cfg.rms_norm_eps);
                q[hh * 128..(hh + 1) * 128].copy_from_slice(&qn);
                if !skip_rope {
                    apply_neox_rope_inplace(&mut q[hh * 128..(hh + 1) * 128], pos, &inv_freq);
                }
            }
            for kh in 0..nkv {
                let kn = rmsnorm_bf16(&k[kh * 128..(kh + 1) * 128], &k_norm, cfg.rms_norm_eps);
                k[kh * 128..(kh + 1) * 128].copy_from_slice(&kn);
                if !skip_rope {
                    apply_neox_rope_inplace(&mut k[kh * 128..(kh + 1) * 128], pos, &inv_freq);
                }
            }
            k_hist.push(k);
            v_hist.push(v);

            let attn_out = attn_step_cpu(&q, &k_hist, &v_hist, &sink, nq, nkv, sw);
            let o_out = matvec_f32(&ow, &attn_out, d, nq * 128);
            for i in 0..d {
                h[i] = round_bf16(h[i] + o_out[i]);
            }
        }

        if cfg.is_dense_layer(l) {
            let (gw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.gate_proj"))?;
            let (uw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.up_proj"))?;
            let (dw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.down_proj"))?;
            for h in h_seq.iter_mut() {
                let xn = rmsnorm_bf16(h, &post_ln, cfg.rms_norm_eps);
                let delta = swiglu_mlp_cpu(&gw, &uw, &dw, &xn, cfg.intermediate_size, d);
                for i in 0..d {
                    h[i] = round_bf16(h[i] + delta[i]);
                }
            }
        } else {
            let gate_w = pack.read_f32(&format!("{p}.mlp.gate.weight"))?;
            let bias_name = format!("{p}.mlp.gate.expert_bias");
            let bias = if pack.st.has(&bias_name) { Some(pack.read_f32(&bias_name)?) } else { None };
            let (sgw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.shared_expert.gate_proj"))?;
            let (suw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.shared_expert.up_proj"))?;
            let (sdw, _, _) = pack.read_linear_f32(&format!("{p}.mlp.shared_expert.down_proj"))?;

            let tfq5_pw = if cfg.pack_format == super::config::PackFormat::AsymTfq5 {
                Some(super::tfq5::PwV5Tables::load(&pack.dir)?)
            } else {
                None
            };
            let tfq5_layer = if cfg.pack_format == super::config::PackFormat::AsymTfq5 {
                Some(super::tfq5::Tfq5SwigluLayerHost::load_ep_slice(
                    &super::tfq5::tfq5_layer_path(&pack.dir, l),
                    0,
                    cfg.num_experts,
                    cfg.num_experts,
                    d,
                    cfg.moe_intermediate_size,
                )?)
            } else {
                None
            };

            for h in h_seq.iter_mut() {
                let xn = rmsnorm_bf16(h, &post_ln, cfg.rms_norm_eps);
                let mut delta = swiglu_mlp_cpu(&sgw, &suw, &sdw, &xn, cfg.shared_expert_intermediate_size, d);
                let r_logits = matvec_f32(&gate_w, &xn, cfg.num_experts, d);
                let top = sigmoid_topk(&r_logits, bias.as_deref(), cfg.num_experts_per_tok);
                for (e, w) in top {
                    let ey = if let (Some(tl), Some(pw)) = (tfq5_layer.as_ref(), tfq5_pw.as_ref()) {
                        tl.eval_expert_f32(e, &xn, &pw.lut_f32)
                    } else {
                        let ep = format!("{p}.mlp.experts.{e}");
                        let (egw, _, _) = pack.read_linear_f32(&format!("{ep}.gate_proj"))?;
                        let (euw, _, _) = pack.read_linear_f32(&format!("{ep}.up_proj"))?;
                        let (edw, _, _) = pack.read_linear_f32(&format!("{ep}.down_proj"))?;
                        swiglu_mlp_cpu(&egw, &euw, &edw, &xn, cfg.moe_intermediate_size, d)
                    };
                    for i in 0..d {
                        delta[i] += w * ey[i];
                    }
                }
                for i in 0..d {
                    h[i] = round_bf16(h[i] + delta[i]);
                }
            }
        }
    }

    let logits = if nl == cfg.num_hidden_layers {
        let fn_w = pack.read_f32("model.norm.weight")?;
        let (lm_w, v, _) = pack.read_linear_f32("lm_head")?;
        let xn = rmsnorm_bf16(h_seq.last().unwrap(), &fn_w, cfg.rms_norm_eps);
        Some(matvec_f32(&lm_w, &xn, v, d))
    } else {
        None
    };

    Ok((h_seq, logits))
}

pub fn probe_pack_summary(dir: &Path) -> Result<String> {
    let pack = FlintPack::open(dir)?;
    let census = pack.census();
    let mut total_t = 0usize;
    let mut total_b = 0u64;
    let mut out = format!(
        "Flint pack census: {}\n  format: {} ({} layers: {} dense + {} MoE, {} full NoPE + {} SWA={}, V={})\n",
        dir.display(),
        pack.cfg.pack_format.label(),
        pack.cfg.num_hidden_layers,
        pack.cfg.mlp_only_layers.len(),
        pack.cfg.num_hidden_layers - pack.cfg.mlp_only_layers.len(),
        pack.cfg.num_full_layers(),
        pack.cfg.num_sliding_layers(),
        pack.cfg.sliding_window,
        pack.cfg.vocab_size,
    );
    for (cls, (cnt, bytes)) in &census {
        total_t += *cnt;
        total_b += *bytes;
        out.push_str(&format!(
            "  {:18} {:7} tensors   {:8.2} GiB\n",
            cls.name(),
            cnt,
            *bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    }
    out.push_str(&format!(
        "  {:18} {:7} tensors   {:8.2} GiB\n",
        "TOTAL",
        total_t,
        total_b as f64 / (1024.0 * 1024.0 * 1024.0)
    ));
    Ok(out)
}
