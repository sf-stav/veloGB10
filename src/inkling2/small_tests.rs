//! CPU-only unit tests for Inkling-2-Small EXL3 (`0xSero/Inkling-2-Small-EXL3-3.48bpw`) support:
//! config parsing, TP1/2/3/4/6/8 rank/Ulysses geometry, EXL3 mul1 Hadamard dequant across all 5 bpw
//! levels {2.5, 3, 3.5, 4, 5}, unlooped CpuModel prefill==decode parity, generalized MtpCpu,
//! ShardFormat::Inkling2 EP-contiguous shipping (including whole-file zero-synthesis fast path),
//! and `shard_hashes.json` generation + `load_pack_shard_hashes` validation.

use super::config::Inkling2Config;
use super::cpu::CpuModel;
use super::mtp::cpu::MtpCpu;
use super::pack::{ExpFmt, Inkling2Pack, P};
use super::tp::kern::InkUlyHeads;
use super::tp::shard::Rank;
use crate::shard_plan::{applies, detect_format, shard_plan, write_segment, PlanSrc, ShardFormat};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn make_temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "ink2_small_test_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&super::gpu::k1::f32_to_bf16(x).to_le_bytes());
    }
    out
}

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&half::f16::from_f32(x).to_le_bytes());
    }
    out
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, dt, shape, data) in tensors {
        let a = body.len();
        body.extend_from_slice(data);
        let b = body.len();
        hdr.insert((*name).into(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [a, b]}));
    }
    hdr.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut hb = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
    while hb.len() % 8 != 0 { hb.push(b' '); }
    let mut full = (hb.len() as u64).to_le_bytes().to_vec();
    full.extend_from_slice(&hb);
    full.extend_from_slice(&body);
    std::fs::write(path, full).unwrap();
}

#[test]
fn small_48l_config_and_tp_geometry_all_worlds() {
    let mut layer_types = Vec::new();
    for l in 0..48 {
        layer_types.push(if l % 6 == 5 { "full_attention" } else { "hybrid_sliding" });
    }
    let mtp_json = serde_json::json!({
        "hidden_size": 4608,
        "num_hidden_layers": 5,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 18432,
        "block_size": 8,
        "sliding_window_size": 1024,
        "local_layer_ids": [0, 1, 3, 4],
        "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48],
        "markov_head_type": "rnn_hidden",
        "markov_rank": 256,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6
    });
    let text_json = serde_json::json!({
        "model_type": "inkling2_text",
        "hidden_size": 4608,
        "num_hidden_layers": 48,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "layer_types": layer_types,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window_size": 1024,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2304,
        "n_layers_per_attn_res_block": 6,
        "sconv_kernel_size": 4,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "max_position_embeddings": 1048576,
        "eos_token_id": [200001]
    });
    let cfg_json = serde_json::json!({
        "model_type": "inkling2",
        "quantization_config": { "quant_method": "exl3", "version": "exl3" },
        "text_config": text_json,
        "mtp_config": mtp_json
    });
    let cfg = Inkling2Config::from_json(&cfg_json).expect("parse Inkling-2-Small config");
    assert!(!cfg.is_looped());
    assert_eq!(cfg.visits(), 48);
    assert_eq!(cfg.gqa_group(), 6);
    assert_eq!(cfg.max_attnres_vals(), 9);
    assert_eq!(cfg.hidden, 4608);
    assert_eq!(cfg.heads, 48);
    assert_eq!(cfg.kv_heads, 8);
    assert_eq!(cfg.n_experts, 384);
    assert_eq!(cfg.inter, 2304);
    let mtp = cfg.mtp.as_ref().expect("mtp_config");
    assert_eq!(mtp.layers, 5);
    assert_eq!(mtp.target_layer_ids.len(), 8);
    assert_eq!(*mtp.target_layer_ids.last().unwrap(), cfg.visits());

    // TP1 solo
    let solo = Rank::solo_for_cfg(&cfg);
    assert_eq!((solo.nq, solo.nkv, solo.gqa, solo.e0, solo.e1), (48, 8, 6, 0, 384));

    // TP2, TP3, TP4, TP6, TP8: heads, KV heads, experts, and vocab all partition exactly
    for &world in &[2usize, 3, 4, 6, 8] {
        let mut h_cov = 0usize;
        let mut g_cov = 0usize;
        let mut e_cov = 0usize;
        let mut v_cov = 0usize;
        for r in 0..world {
            let rk = Rank::for_cfg(r, world, &cfg, true).expect("valid Rank::for_cfg");
            assert_eq!(rk.gqa, 6);
            assert_eq!(rk.h0, h_cov);
            assert_eq!(rk.g0, g_cov);
            assert_eq!(rk.e0, e_cov);
            assert_eq!(rk.v0, v_cov);
            assert_eq!(rk.nq, rk.nkv * 6);
            assert_eq!(rk.c0, 0);
            assert_eq!(rk.c1, cfg.inter);
            assert_eq!(rk.n_local_experts(), 384 / world);
            h_cov += rk.nq;
            g_cov += rk.nkv;
            e_cov = rk.e1;
            v_cov += rk.vn;
        }
        assert_eq!((h_cov, g_cov, e_cov, v_cov), (48, 8, 384, 200058));

        let (uly, max_nq, max_nkv) = InkUlyHeads::for_cfg_world(world, &cfg, true).expect("InkUlyHeads");
        assert_eq!(max_nq, max_nkv * 6);
        let sum_nq: i32 = (0..world).map(|r| uly.nq[r]).sum();
        let sum_nkv: i32 = (0..world).map(|r| uly.nkv[r]).sum();
        assert_eq!((sum_nq, sum_nkv), (48, 8));
    }
}

#[test]
fn synthetic_small_exl3_pack_cpu_mtp_shard_plan_and_hashes() {
    let dir = make_temp_dir("full");
    let (d, nh, nkv, hd, inter, ne, topk, nl, vocab, unpad) = (256usize, 12usize, 2usize, 128usize, 128usize, 8usize, 8usize, 2usize, 32usize, 30usize);
    let mtp_layers = 2usize;
    let mtp_inter = 256usize;
    let mtp_taps = [0usize, 1, 2]; // 3 taps, last == visits() == 2
    let mul1_bytes = (0x83DCD12Du32 as i32).to_le_bytes().to_vec();

    // Layer 0: fractional EXL3 (2.5 bpw gate/up, 3.5 bpw down); Layer 1: integer EXL3 (3.0 bpw gate/up, 5.0 bpw down).
    let layer_bpw = [(40usize, 56usize), (48usize, 80usize)];

    let mtp_json = serde_json::json!({
        "hidden_size": d,
        "num_hidden_layers": mtp_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "intermediate_size": mtp_inter,
        "block_size": 8,
        "sliding_window": 16,
        "local_layer_ids": [0],
        "target_layer_ids": mtp_taps,
        "markov_head_type": "rnn_hidden",
        "markov_rank": 256,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6
    });
    let text_json = serde_json::json!({
        "model_type": "inkling2_text",
        "hidden_size": d,
        "num_hidden_layers": nl,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpad,
        "layer_types": ["hybrid_sliding", "full_attention"],
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "sliding_window_size": 16,
        "rel_extent": 16,
        "n_routed_experts": ne,
        "num_experts_per_tok": topk,
        "moe_intermediate_size": inter,
        "n_layers_per_attn_res_block": 1,
        "sconv_kernel_size": 4,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "max_position_embeddings": 1024,
        "eos_token_id": [1]
    });
    let cfg_json = serde_json::json!({
        "model_type": "inkling2",
        "quantization_config": { "quant_method": "exl3", "version": "exl3" },
        "text_config": text_json,
        "mtp_config": mtp_json
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();

    // Deterministic pseudo-random helper
    let seed = std::cell::Cell::new(0x1234_5678_9abc_def0u64);
    let next_u64 = || -> u64 {
        let s = seed.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed.set(s);
        s
    };
    let next_f = |scale: f32| -> f32 {
        let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
        u * scale
    };
    let mk_bf16 = |n: usize, sc: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..n).map(|_| next_f(sc)).collect();
        f32_to_bf16_bytes(&v)
    };
    let mk_f16_signs = |n: usize| -> Vec<u8> {
        let v: Vec<f32> = (0..n).map(|_| if next_f(1.0) >= 0.0 { 1.0 } else { -1.0 }).collect();
        f32_to_f16_bytes(&v)
    };
    let mk_trellis = |k: usize, n: usize, k_words: usize| -> Vec<u8> {
        let cnt = (k / 16) * (n / 16) * k_words;
        let mut b = Vec::with_capacity(cnt * 2);
        for _ in 0..cnt {
            b.extend_from_slice(&((next_u64() >> 48) as u16).to_le_bytes());
        }
        b
    };

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    // 1. Non-expert LLM shard (no visual tensors -> ships PlanSrc::Whole!)
    let mut common_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_c = |name: String, dt: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        weight_map.insert(name.clone(), "model-nonexpert-01.safetensors".into());
        common_t.push((name, dt, shape, data));
    };
    push_c(format!("{P}embed.weight"), "BF16", vec![vocab, d], mk_bf16(vocab * d, 0.2));
    push_c(format!("{P}embed_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
    push_c(format!("{P}norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
    push_c(format!("{P}unembed.weight"), "BF16", vec![vocab, d], mk_bf16(vocab * d, 0.2));
    push_c(format!("{P}attn_res.output_query"), "BF16", vec![d], mk_bf16(d, 0.1));
    for l in 0..nl {
        let p = format!("{P}layers.{l}.");
        let sliding = l == 0;
        let a = format!("{p}attn.");
        push_c(format!("{a}attn_sink_proj.weight"), "BF16", vec![nh, d], mk_bf16(nh * d, 0.1));
        push_c(format!("{a}gate_attn.weight"), "BF16", vec![nh * hd, d], mk_bf16(nh * hd * d, 0.1));
        push_c(format!("{a}wq_du.weight"), "BF16", vec![nh * hd, d], mk_bf16(nh * hd * d, 0.1));
        push_c(format!("{a}wk_dv.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1));
        push_c(format!("{a}wv_dv.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1));
        push_c(format!("{a}wo_ud.weight"), "BF16", vec![d, nh * hd], mk_bf16(d * nh * hd, 0.1));
        push_c(format!("{a}wr_du.weight"), "BF16", vec![nh * 16, d], mk_bf16(nh * 16 * d, 0.1));
        push_c(format!("{a}q_l2_clip.scale"), "BF16", vec![nh, hd], f32_to_bf16_bytes(&vec![1.0; nh * hd]));
        push_c(format!("{a}rel_l2_clip.scale"), "BF16", vec![nh, 16], f32_to_bf16_bytes(&vec![1.0; nh * 16]));
        push_c(format!("{a}rel_logits_proj.proj"), "BF16", vec![16, 16], mk_bf16(256, 0.1));
        if sliding {
            push_c(format!("{a}k_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], mk_bf16(nkv * hd * 4, 0.1));
            push_c(format!("{a}v_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], mk_bf16(nkv * hd * 4, 0.1));
            push_c(format!("{p}attn_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
        } else {
            push_c(format!("{a}k_sconv.static_w"), "BF16", vec![4, nkv * hd], mk_bf16(4 * nkv * hd, 0.1));
            push_c(format!("{a}v_sconv.static_w"), "BF16", vec![4, nkv * hd], mk_bf16(4 * nkv * hd, 0.1));
            push_c(format!("{a}k_sconv.weight_proj"), "BF16", vec![nkv * 4, d], mk_bf16(nkv * 4 * d, 0.1));
            push_c(format!("{a}v_sconv.weight_proj"), "BF16", vec![nkv * 4, d], mk_bf16(nkv * 4 * d, 0.1));
            push_c(format!("{p}q_input_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
            push_c(format!("{p}k_input_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
            push_c(format!("{p}v_input_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
        }
        push_c(format!("{p}attn_sconv.weight"), "BF16", vec![d, 1, 4], mk_bf16(d * 4, 0.1));
        push_c(format!("{p}mlp_sconv.weight"), "BF16", vec![d, 1, 4], mk_bf16(d * 4, 0.1));
        push_c(format!("{p}mlp_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
        push_c(format!("{p}mlp.gate.weight"), "BF16", vec![ne, d], mk_bf16(ne * d, 0.1));
        push_c(format!("{p}mlp.gate.bias"), "F32", vec![ne], vec![0u8; ne * 4]);
        if l > 0 {
            let nq = if sliding { 1 } else { 3 };
            push_c(format!("{P}attn_res.attn_queries.{}", l - 1), "BF16", vec![nq, d], mk_bf16(nq * d, 0.1));
        }
        push_c(format!("{P}attn_res.mlp_queries.{l}"), "BF16", vec![d], mk_bf16(d, 0.1));
    }
    let common_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = common_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("model-nonexpert-01.safetensors"), &common_refs);

    // 2. Vision shard (must be EXCLUDED from node shard plans!)
    let vis_data = mk_bf16(16, 0.1);
    weight_map.insert("model.visual.dummy.weight".into(), "model-visual-01.safetensors".into());
    write_st(&dir.join("model-visual-01.safetensors"), &[("model.visual.dummy.weight", "BF16", vec![16], vis_data)]);

    // 3. Per-layer 4-way expert shards (mirrors 0xSero/Inkling-2-Small-EXL3-3.48bpw layout!)
    for l in 0..nl {
        let (k_gu, k_dn) = layer_bpw[l];
        for grp in 0..4 {
            let fname = format!("model-experts-{l:02}-0{grp}.safetensors");
            let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
            for e in (grp * 2)..(grp * 2 + 2) {
                for (proj, k, n, kw) in [("gate_proj", d, inter, k_gu), ("up_proj", d, inter, k_gu), ("down_proj", inter, d, k_dn)] {
                    let base = format!("{P}layers.{l}.mlp.experts.{e}.{proj}");
                    for (suf, dt, shape, data) in [
                        ("trellis", "I16", vec![k / 16, n / 16, kw], mk_trellis(k, n, kw)),
                        ("suh", "F16", vec![k], mk_f16_signs(k)),
                        ("svh", "F16", vec![n], mk_f16_signs(n)),
                        ("mul1", "I32", vec![1], mul1_bytes.clone()),
                    ] {
                        let nm = format!("{base}.{suf}");
                        weight_map.insert(nm.clone(), fname.clone());
                        ts.push((nm, dt, shape, data));
                    }
                }
            }
            let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
            write_st(&dir.join(&fname), &refs);
        }
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    ).unwrap();

    // 4. Synthetic bundled MTP drafter (2L, 3 taps)
    let mut mtp_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for l in 0..mtp_layers {
        let p = format!("layers.{l}.");
        let a = format!("{p}self_attn.");
        mtp_t.push((format!("{a}q_proj.weight"), "BF16", vec![nh * hd, d], mk_bf16(nh * hd * d, 0.1)));
        mtp_t.push((format!("{a}k_proj.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1)));
        mtp_t.push((format!("{a}v_proj.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1)));
        mtp_t.push((format!("{a}k_proj_ctx.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1)));
        mtp_t.push((format!("{a}v_proj_ctx.weight"), "BF16", vec![nkv * hd, d], mk_bf16(nkv * hd * d, 0.1)));
        mtp_t.push((format!("{a}o_proj.weight"), "BF16", vec![d, nh * hd], mk_bf16(d * nh * hd, 0.1)));
        mtp_t.push((format!("{p}mlp.gate_proj.weight"), "BF16", vec![mtp_inter, d], mk_bf16(mtp_inter * d, 0.1)));
        mtp_t.push((format!("{p}mlp.up_proj.weight"), "BF16", vec![mtp_inter, d], mk_bf16(mtp_inter * d, 0.1)));
        mtp_t.push((format!("{p}mlp.down_proj.weight"), "BF16", vec![d, mtp_inter], mk_bf16(d * mtp_inter, 0.1)));
        mtp_t.push((format!("{p}input_layernorm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d])));
        mtp_t.push((format!("{p}post_attention_layernorm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d])));
        mtp_t.push((format!("{a}q_norm.weight"), "BF16", vec![hd], f32_to_bf16_bytes(&vec![1.0; hd])));
        mtp_t.push((format!("{a}k_norm.weight"), "BF16", vec![hd], f32_to_bf16_bytes(&vec![1.0; hd])));
        mtp_t.push((format!("{a}k_norm_ctx.weight"), "BF16", vec![hd], f32_to_bf16_bytes(&vec![1.0; hd])));
        mtp_t.push((format!("{p}dflare_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d])));
    }
    mtp_t.push(("fuse_weight".into(), "BF16", vec![mtp_layers + 1, mtp_taps.len()], mk_bf16((mtp_layers + 1) * mtp_taps.len(), 0.2)));
    mtp_t.push(("norm.weight".into(), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d])));
    mtp_t.push(("mask_embed".into(), "BF16", vec![d], mk_bf16(d, 0.1)));
    mtp_t.push(("markov_head.dflare_norm.weight".into(), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d])));
    mtp_t.push(("markov_head.markov_w1.weight".into(), "BF16", vec![vocab, 256], mk_bf16(vocab * 256, 0.1)));
    mtp_t.push(("markov_head.rnn_proj.weight".into(), "BF16", vec![768, 2 * 256 + 2 * d], mk_bf16(768 * (2 * 256 + 2 * d), 0.05)));
    mtp_t.push(("markov_head.rnn_proj.bias".into(), "BF16", vec![768], mk_bf16(768, 0.05)));
    mtp_t.push(("markov_head.hidden_out.weight".into(), "BF16", vec![d, 256], mk_bf16(d * 256, 0.1)));
    mtp_t.push(("markov_head.hidden_out.bias".into(), "BF16", vec![d], mk_bf16(d, 0.05)));
    let mtp_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mtp_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("mtp.safetensors"), &mtp_refs);

    // --- Test A: Inkling2Pack::open + EXL3 detection + Hadamard dequant identity ---
    let pack = Inkling2Pack::open(&dir).expect("open synthetic EXL3 pack");
    assert!(pack.is_exl3());
    assert_eq!(pack.expert_range(), (0, ne));
    assert_eq!(pack.exp_fmt, vec![ExpFmt::Exl3 { k_gu: 40, k_dn: 56 }, ExpFmt::Exl3 { k_gu: 48, k_dn: 80 }]);
    let (n13, k13, w13) = pack.expert_f32(0, 3, "w13").expect("dequant EXL3 w13");
    assert_eq!((n13, k13, w13.len()), (2 * inter, d, 2 * inter * d));
    assert!(w13.iter().all(|x| x.is_finite()));
    let (n2, k2, w2) = pack.expert_f32(1, 5, "w2").expect("dequant EXL3 w2");
    assert_eq!((n2, k2, w2.len()), (d, inter, d * inter));
    assert!(w2.iter().all(|x| x.is_finite()));

    // Verify Hadamard equivalence: y = x @ W_deq^T == H128((x * suh) H128 @ W_q) * svh
    {
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.031 - 1.5).sin()).collect();
        let base = format!("{P}layers.0.mlp.experts.3.gate_proj");
        let suh = pack.plain(&format!("{base}.suh")).unwrap();
        let svh = pack.plain(&format!("{base}.svh")).unwrap();
        let tr_raw = pack.st.raw(&format!("{base}.trellis")).unwrap();
        let tr_i16: Vec<i16> = tr_raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let wq_kn = crate::naive::frac::decode_trellis_host(&tr_i16, d / 16, inter / 16, crate::naive::frac::BitsK::from_words(40).unwrap());
        // Step 1: xh = H128(x * suh)
        let mut xh: Vec<f32> = x.iter().zip(&suh).map(|(a, b)| a * b).collect();
        for blk in xh.chunks_exact_mut(128) { crate::naive::dequant::had128(blk); }
        // Step 2: yraw = xh @ W_q (where wq_kn is [K, N] in f16 bits)
        let mut yraw = vec![0f32; inter];
        for r in 0..d { for c in 0..inter { yraw[c] += xh[r] * half::f16::from_bits(wq_kn[r * inter + c]).to_f32(); } }
        // Step 3: y_had = H128(yraw) * svh
        for blk in yraw.chunks_exact_mut(128) { crate::naive::dequant::had128(blk); }
        let y_had: Vec<f32> = yraw.iter().zip(&svh).map(|(a, b)| a * b).collect();
        // Compare against x @ W_gate^T (first `inter` rows of w13)
        let y_mat = super::cpu::matmul(&x, 1, &w13[..inter * d], inter, d);
        let max_err = y_had.iter().zip(&y_mat).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-4, "EXL3 Hadamard identity mismatch: max_err={max_err}");
    }

    // --- Test B: Unlooped CpuModel prefill == step-by-step decode ---
    let cpu = CpuModel::load(&dir).expect("CpuModel::load");
    let ids = [3u32, 7, 11, 15];
    let mut st_pf = cpu.new_state();
    let h_pf = cpu.forward(&mut st_pf, &ids, None).expect("prefill");
    let lg_pf = cpu.logits(&h_pf[(ids.len() - 1) * d..]);
    assert_eq!(lg_pf.len(), unpad);
    assert!(lg_pf.iter().all(|x| x.is_finite()));

    let mut st_dec = cpu.new_state();
    let mut h_last = Vec::new();
    for &id in &ids { h_last = cpu.forward(&mut st_dec, &[id], None).expect("decode"); }
    let lg_dec = cpu.logits(&h_last);
    let max_diff = lg_pf.iter().zip(&lg_dec).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_diff < 1e-4, "unlooped CpuModel prefill vs decode diff={max_diff}");

    // --- Test C: Generalized MtpCpu (arbitrary layers/taps/dims) ---
    let mtp_cpu = MtpCpu::load(&pack).expect("MtpCpu::load");
    assert_eq!((mtp_cpu.d, mtp_cpu.nh, mtp_cpu.inter, mtp_cpu.ntaps), (d, nh, mtp_inter, 3));
    let taps = vec![0.1f32; 4 * 3 * d];
    let ctx = mtp_cpu.context(&taps, 4);
    let unembed = pack.plain(&format!("{P}unembed.weight")).unwrap();
    let anchor_emb = vec![0.2f32; d];
    let prev = [3u32, 4, 5, 6, 7, 8, 9];
    let bo = mtp_cpu.block(&ctx, &anchor_emb, &prev, &unembed[..unpad * d]);
    assert_eq!((bo.fin.len(), bo.base.len(), bo.step.len()), (8 * d, 7 * unpad, 7 * unpad));
    assert!(bo.step.iter().all(|x| x.is_finite()));

    // --- Test D: ShardFormat::Inkling2 detection, whole-file TP4 optimization, and EP-sharded open ---
    assert_eq!(detect_format(&dir), Some(ShardFormat::Inkling2));
    assert_eq!(applies(&dir, 2), Some(ShardFormat::Inkling2));
    assert_eq!(applies(&dir, 4), Some(ShardFormat::Inkling2));
    assert_eq!(applies(&dir, 8), Some(ShardFormat::Inkling2));
    assert_eq!(applies(&dir, 3), None); // 8 % 3 != 0

    // At TP4, every expert shard `model-experts-LL-0{r}.safetensors` holds exactly rank r's experts [2r..2r+2),
    // and `model-nonexpert-01.safetensors` has no visual tensors -> ZERO synthesized segments at TP4!
    for r in 0..4 {
        let plan = shard_plan(&dir, ShardFormat::Inkling2, 4, r, "ep_contig").expect("TP4 plan");
        assert!(plan.files.iter().all(|f| !matches!(f.src, PlanSrc::Segment(_))), "TP4 should use zero segments");
        let tensors = plan.tensors().unwrap();
        assert!(!tensors.contains("model.visual.dummy.weight"), "visual tensor must stay on head");
        assert!(plan.files.iter().any(|f| f.logical == "mtp.safetensors"), "mtp.safetensors must ship");
        for l in 0..nl {
            for e in 0..ne {
                let name = format!("{P}layers.{l}.mlp.experts.{e}.gate_proj.trellis");
                assert_eq!(tensors.contains(&name), e >= r * 2 && e < (r + 1) * 2);
            }
        }
    }

    // At TP8, each 2-expert shard splits in half -> synthesized segments! Assemble rank 3's shard dir and open it.
    let plan_w8_r3 = shard_plan(&dir, ShardFormat::Inkling2, 8, 3, "ep_contig").expect("TP8 rank 3 plan");
    assert!(plan_w8_r3.files.iter().any(|f| matches!(f.src, PlanSrc::Segment(_))));
    let r3_dir = make_temp_dir("w8_r3");
    for f in &plan_w8_r3.files {
        let dst = r3_dir.join(&f.logical);
        std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
        match &f.src {
            PlanSrc::Whole(src) => { std::fs::copy(src, &dst).unwrap(); }
            PlanSrc::Bytes(b) => { std::fs::write(&dst, b).unwrap(); }
            PlanSrc::Segment(ps) => {
                let mut fh = std::fs::File::create(&dst).unwrap();
                write_segment(ps, &mut fh).unwrap();
            }
            PlanSrc::Generated(_) => unreachable!(),
        }
    }
    let sharded_pack = Inkling2Pack::open(&r3_dir).expect("open EP-sharded node dir");
    assert!(sharded_pack.is_exl3());
    assert_eq!(sharded_pack.expert_range(), (3, 4));
    assert_eq!(sharded_pack.exp_fmt, pack.exp_fmt);
    let (_, _, w2_full) = pack.expert_f32(1, 3, "w2").unwrap();
    let (_, _, w2_shard) = sharded_pack.expert_f32(1, 3, "w2").unwrap();
    assert_eq!(w2_full, w2_shard, "EP-sharded segment bytes must match source expert bit-identically");

    // --- Test E: shard_hashes.json generation + validation + ship_plans_for roundtrip ---
    let (hpath, nf, ns) = crate::cluster::generate_shard_hashes(&dir, &[2, 4, 8], None).expect("generate_shard_hashes");
    assert_eq!(hpath, dir.join("shard_hashes.json"));
    assert!(nf >= 10, "expected whole files in shard_hashes.json, got {nf}");
    assert!(ns >= 16, "expected TP8 per-rank segments in shard_hashes.json, got {ns}");
    assert!(crate::cluster::validate_pack_shard_hashes(&dir), "generated shard_hashes.json must validate");
    let ships = crate::cluster::ship_plans_for(&dir, 4, &[1, 2, 3]).expect("ship_plans_for TP4");
    assert_eq!(ships.len(), 4);
    for r in 1..4 {
        let names: BTreeSet<&str> = ships[r].artifacts.iter().map(|a| a.logical.as_str()).collect();
        assert!(names.contains("mtp.safetensors"));
        assert!(names.contains("gb10_shard.json"));
        assert!(names.contains(&format!("model-experts-00-0{r}.safetensors").as_str()));
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&r3_dir);
}

#[test]
fn synthetic_small_nvfp4_mxfp8_inner_tp_shard_plan_and_hashes() {
    use crate::shard_plan::{hash_segments_single_pass, inkling2_deal, Piece};
    use sha2::{Digest, Sha256};

    let dir = make_temp_dir("nvfp4_inner_tp");
    // Mirrors thinkingmachines/Inkling-2-Small: stacked NVFP4 (L0) + MXFP8 (L1), n_experts >= 256 -> inner_tp shipping!
    let (d, nh, nkv, hd, inter, ne, topk, nl, vocab, unpad) = (256usize, 12usize, 2usize, 128usize, 512usize, 256usize, 8usize, 2usize, 32usize, 30usize);
    let mtp_layers = 2usize;
    let mtp_inter = 256usize;
    let mtp_taps = [0usize, 1, 2];

    let mtp_json = serde_json::json!({
        "hidden_size": d,
        "num_hidden_layers": mtp_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "intermediate_size": mtp_inter,
        "block_size": 8,
        "sliding_window": 16,
        "local_layer_ids": [0],
        "target_layer_ids": mtp_taps,
        "markov_head_type": "rnn_hidden",
        "markov_rank": 256,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6
    });
    let text_json = serde_json::json!({
        "model_type": "inkling2_text",
        "hidden_size": d,
        "num_hidden_layers": nl,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpad,
        "layer_types": ["hybrid_sliding", "full_attention"],
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "sliding_window_size": 16,
        "rel_extent": 16,
        "n_routed_experts": ne,
        "num_experts_per_tok": topk,
        "moe_intermediate_size": inter,
        "n_layers_per_attn_res_block": 1,
        "sconv_kernel_size": 4,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "max_position_embeddings": 1024,
        "eos_token_id": [1]
    });
    let cfg_json = serde_json::json!({
        "model_type": "inkling2",
        "text_config": text_json,
        "mtp_config": mtp_json
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    std::fs::write(dir.join("hf_quant_config.json"), b"{\"quant_method\":\"inkling2\"}").unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut common_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_c = |name: String, dt: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        weight_map.insert(name.clone(), "model-00001-of-00003.safetensors".into());
        common_t.push((name, dt, shape, data));
    };
    let z_bf16 = |n: usize| vec![0u8; n * 2];
    let z_f32 = |n: usize| vec![0u8; n * 4];
    push_c(format!("{P}embed.weight"), "BF16", vec![vocab, d], z_bf16(vocab * d));
    push_c(format!("{P}embed_norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
    push_c(format!("{P}norm.weight"), "BF16", vec![d], f32_to_bf16_bytes(&vec![1.0; d]));
    push_c(format!("{P}unembed.weight"), "BF16", vec![vocab, d], z_bf16(vocab * d));
    push_c(format!("{P}attn_res.output_query"), "F32", vec![d], z_f32(d));
    for l in 0..nl {
        let p = format!("{P}layers.{l}.");
        let sliding = l == 0;
        let a = format!("{p}attn.");
        push_c(format!("{a}attn_sink_proj.weight"), "BF16", vec![nh, d], z_bf16(nh * d));
        push_c(format!("{a}gate_attn.weight"), "BF16", vec![nh * hd, d], z_bf16(nh * hd * d));
        push_c(format!("{a}wq_du.weight"), "BF16", vec![nh * hd, d], z_bf16(nh * hd * d));
        push_c(format!("{a}wk_dv.weight"), "BF16", vec![nkv * hd, d], z_bf16(nkv * hd * d));
        push_c(format!("{a}wv_dv.weight"), "BF16", vec![nkv * hd, d], z_bf16(nkv * hd * d));
        push_c(format!("{a}wo_ud.weight"), "BF16", vec![d, nh * hd], z_bf16(d * nh * hd));
        push_c(format!("{a}wr_du.weight"), "BF16", vec![nh * 16, d], z_bf16(nh * 16 * d));
        push_c(format!("{a}q_l2_clip.scale"), "BF16", vec![nh, hd], z_bf16(nh * hd));
        push_c(format!("{a}rel_l2_clip.scale"), "BF16", vec![nh, 16], z_bf16(nh * 16));
        push_c(format!("{a}rel_logits_proj.proj"), "BF16", vec![16, 16], z_bf16(256));
        if sliding {
            push_c(format!("{a}k_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], z_bf16(nkv * hd * 4));
            push_c(format!("{a}v_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], z_bf16(nkv * hd * 4));
            push_c(format!("{p}attn_norm.weight"), "BF16", vec![d], z_bf16(d));
        } else {
            push_c(format!("{a}k_sconv.static_w"), "BF16", vec![4, nkv * hd], z_bf16(4 * nkv * hd));
            push_c(format!("{a}v_sconv.static_w"), "BF16", vec![4, nkv * hd], z_bf16(4 * nkv * hd));
            push_c(format!("{a}k_sconv.weight_proj"), "BF16", vec![nkv * 4, d], z_bf16(nkv * 4 * d));
            push_c(format!("{a}v_sconv.weight_proj"), "BF16", vec![nkv * 4, d], z_bf16(nkv * 4 * d));
            push_c(format!("{p}q_input_norm.weight"), "BF16", vec![d], z_bf16(d));
            push_c(format!("{p}k_input_norm.weight"), "BF16", vec![d], z_bf16(d));
            push_c(format!("{p}v_input_norm.weight"), "BF16", vec![d], z_bf16(d));
        }
        push_c(format!("{p}attn_sconv.weight"), "BF16", vec![d, 1, 4], z_bf16(d * 4));
        push_c(format!("{p}mlp_sconv.weight"), "BF16", vec![d, 1, 4], z_bf16(d * 4));
        push_c(format!("{p}mlp_norm.weight"), "BF16", vec![d], z_bf16(d));
        push_c(format!("{p}mlp.gate.weight"), "BF16", vec![ne, d], z_bf16(ne * d));
        push_c(format!("{p}mlp.gate.bias"), "F32", vec![ne], z_f32(ne));
        if l > 0 {
            push_c(format!("{P}attn_res.attn_queries.{}", l - 1), "F32", vec![3, d], z_f32(3 * d));
        }
        push_c(format!("{P}attn_res.mlp_queries.{l}"), "F32", vec![d], z_f32(d));
    }
    let common_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = common_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("model-00001-of-00003.safetensors"), &common_refs);

    // Stacked experts shard (L0 = NVFP4, L1 = MXFP8) with unique per-(e, r, c) byte patterns!
    let mut exp_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_e = |name: String, dt: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        weight_map.insert(name.clone(), "model-00002-of-00003.safetensors".into());
        exp_t.push((name, dt, shape, data));
    };
    let mk_pat = |len: usize, tag: u8| -> Vec<u8> {
        (0..len).map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) as u8).wrapping_add(tag)).collect()
    };
    // L0: NVFP4
    let l0_w13_c = mk_pat(ne * (2 * inter) * (d / 2), 11);
    let l0_w13_s = mk_pat(ne * (2 * inter) * (d / 16), 22);
    let l0_w2_c = mk_pat(ne * d * (inter / 2), 33);
    let l0_w2_s = mk_pat(ne * d * (inter / 16), 44);
    let f32_ones = |n: usize| vec![1.0f32; n].into_iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    push_e(format!("{P}layers.0.mlp.experts.w13_weight"), "U8", vec![ne, 2 * inter, d / 2], l0_w13_c.clone());
    push_e(format!("{P}layers.0.mlp.experts.w13_weight_scale"), "F8_E4M3", vec![ne, 2 * inter, d / 16], l0_w13_s.clone());
    push_e(format!("{P}layers.0.mlp.experts.w13_weight_amax"), "F32", vec![ne], f32_ones(ne));
    push_e(format!("{P}layers.0.mlp.experts.w13_weight_outer_scale_denominator"), "F32", vec![1], f32_ones(1));
    push_e(format!("{P}layers.0.mlp.experts.w2_weight"), "U8", vec![ne, d, inter / 2], l0_w2_c.clone());
    push_e(format!("{P}layers.0.mlp.experts.w2_weight_scale"), "F8_E4M3", vec![ne, d, inter / 16], l0_w2_s.clone());
    push_e(format!("{P}layers.0.mlp.experts.w2_weight_amax"), "F32", vec![ne], f32_ones(ne));
    push_e(format!("{P}layers.0.mlp.experts.w2_weight_outer_scale_denominator"), "F32", vec![1], f32_ones(1));
    // L1: MXFP8
    let l1_w13_c = mk_pat(ne * (2 * inter) * d, 55);
    let l1_w13_s = mk_pat(ne * (2 * inter) * (d / 32), 66);
    let l1_w2_c = mk_pat(ne * d * inter, 77);
    let l1_w2_s = mk_pat(ne * d * (inter / 32), 88);
    push_e(format!("{P}layers.1.mlp.experts.w13_weight"), "F8_E4M3", vec![ne, 2 * inter, d], l1_w13_c.clone());
    push_e(format!("{P}layers.1.mlp.experts.w13_weight_scale"), "U8", vec![ne, 2 * inter, d / 32], l1_w13_s.clone());
    push_e(format!("{P}layers.1.mlp.experts.w2_weight"), "F8_E4M3", vec![ne, d, inter], l1_w2_c.clone());
    push_e(format!("{P}layers.1.mlp.experts.w2_weight_scale"), "U8", vec![ne, d, inter / 32], l1_w2_s.clone());
    let exp_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = exp_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("model-00002-of-00003.safetensors"), &exp_refs);

    // Vision shard (excluded from node plans)
    weight_map.insert("model.visual.dummy.weight".into(), "model-00003-of-00003.safetensors".into());
    write_st(&dir.join("model-00003-of-00003.safetensors"), &[("model.visual.dummy.weight", "BF16", vec![16], z_bf16(16))]);
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    ).unwrap();
    // Valid synthetic MTP drafter so Inkling2Pack::census() validates mtp.safetensors too!
    let mut mtp_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for l in 0..mtp_layers {
        let p = format!("layers.{l}.");
        let a = format!("{p}self_attn.");
        mtp_t.push((format!("{a}q_proj.weight"), "BF16", vec![nh * hd, d], z_bf16(nh * hd * d)));
        for s in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
            mtp_t.push((format!("{a}{s}.weight"), "BF16", vec![nkv * hd, d], z_bf16(nkv * hd * d)));
        }
        mtp_t.push((format!("{a}o_proj.weight"), "BF16", vec![d, nh * hd], z_bf16(d * nh * hd)));
        mtp_t.push((format!("{p}mlp.gate_proj.weight"), "BF16", vec![mtp_inter, d], z_bf16(mtp_inter * d)));
        mtp_t.push((format!("{p}mlp.up_proj.weight"), "BF16", vec![mtp_inter, d], z_bf16(mtp_inter * d)));
        mtp_t.push((format!("{p}mlp.down_proj.weight"), "BF16", vec![d, mtp_inter], z_bf16(d * mtp_inter)));
        for s in ["input_layernorm", "post_attention_layernorm", "dflare_norm"] {
            mtp_t.push((format!("{p}{s}.weight"), "BF16", vec![d], z_bf16(d)));
        }
        for s in ["q_norm", "k_norm", "k_norm_ctx"] {
            mtp_t.push((format!("{a}{s}.weight"), "BF16", vec![hd], z_bf16(hd)));
        }
    }
    mtp_t.push(("fuse_weight".into(), "BF16", vec![mtp_layers + 1, mtp_taps.len()], z_bf16((mtp_layers + 1) * mtp_taps.len())));
    mtp_t.push(("norm.weight".into(), "BF16", vec![d], z_bf16(d)));
    mtp_t.push(("mask_embed".into(), "BF16", vec![d], z_bf16(d)));
    mtp_t.push(("markov_head.dflare_norm.weight".into(), "BF16", vec![d], z_bf16(d)));
    mtp_t.push(("markov_head.markov_w1.weight".into(), "BF16", vec![vocab, 256], z_bf16(vocab * 256)));
    mtp_t.push(("markov_head.rnn_proj.weight".into(), "BF16", vec![768, 2 * 256 + 2 * d], z_bf16(768 * (2 * 256 + 2 * d))));
    mtp_t.push(("markov_head.rnn_proj.bias".into(), "BF16", vec![768], z_bf16(768)));
    mtp_t.push(("markov_head.hidden_out.weight".into(), "BF16", vec![d, 256], z_bf16(d * 256)));
    mtp_t.push(("markov_head.hidden_out.bias".into(), "BF16", vec![d], z_bf16(d)));
    let mtp_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mtp_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("mtp.safetensors"), &mtp_refs);

    // 1. Format detection + inner_tp deal selection
    assert_eq!(detect_format(&dir), Some(ShardFormat::Inkling2));
    assert_eq!(inkling2_deal(&dir).unwrap(), "inner_tp");
    for w in [2usize, 3, 4, 6, 8] {
        assert_eq!(applies(&dir, w), Some(ShardFormat::Inkling2), "world={w}");
    }
    let full_pack = Inkling2Pack::open(&dir).expect("open full NVFP4+MXFP8 pack");
    assert!(!full_pack.is_exl3());
    assert_eq!(full_pack.exp_fmt, vec![ExpFmt::Nvfp4, ExpFmt::Mxfp8]);
    assert_eq!(full_pack.inner_range(), (0, inter));

    // 2. Plan all 8 ranks, verify Fast Path C single-pass hashing == independent write_segment SHA-256!
    let mut plans = Vec::new();
    let mut by_logical: BTreeMap<String, Vec<Vec<Piece>>> = BTreeMap::new();
    for r in 0..8 {
        let p = shard_plan(&dir, ShardFormat::Inkling2, 8, r, "inner_tp").expect("TP8 inner_tp plan");
        assert!(p.files.iter().any(|f| f.logical == "mtp.safetensors"));
        assert!(p.files.iter().any(|f| f.logical == "hf_quant_config.json"));
        let tensors = p.tensors().unwrap();
        assert!(!tensors.contains("model.visual.dummy.weight"));
        for f in &p.files {
            if let PlanSrc::Segment(ps) = &f.src {
                by_logical.entry(f.logical.clone()).or_default().push(ps.clone());
            }
        }
        plans.push(p);
    }
    for (logical, segs) in &by_logical {
        let seg_refs: Vec<&[Piece]> = segs.iter().map(|v| v.as_slice()).collect();
        let fast_hashes = hash_segments_single_pass(&seg_refs, |_| {}).expect("hash_segments_single_pass");
        assert_eq!(fast_hashes.len(), segs.len());
        for (ri, ps) in segs.iter().enumerate() {
            let mut buf = Vec::new();
            write_segment(ps, &mut buf).expect("write_segment");
            let mut h = Sha256::new();
            h.update(&buf);
            let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(fast_hashes[ri], hex, "Fast Path C hash mismatch for {logical} rank {ri}");
        }
    }

    // 3. Assemble rank 0 and rank 7 shard dirs, verify Inkling2Pack::open + census() + exact sliced bytes!
    for r in [0usize, 7] {
        let rdir = make_temp_dir(&format!("inner_tp_r{r}"));
        for f in &plans[r].files {
            let dst = rdir.join(&f.logical);
            std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
            match &f.src {
                PlanSrc::Whole(src) => { std::fs::copy(src, &dst).unwrap(); }
                PlanSrc::Bytes(b) => { std::fs::write(&dst, b).unwrap(); }
                PlanSrc::Segment(ps) => {
                    let mut fh = std::fs::File::create(&dst).unwrap();
                    write_segment(ps, &mut fh).unwrap();
                }
                PlanSrc::Generated(_) => unreachable!(),
            }
        }
        let sp = Inkling2Pack::open(&rdir).expect("open inner_tp node dir");
        assert_eq!(sp.inner_range(), (r * 64, (r + 1) * 64));
        assert!(sp.is_inner_presliced(&format!("{P}layers.0.mlp.experts.w13_weight")));
        assert!(sp.is_inner_presliced(&format!("{P}layers.1.mlp.experts.w2_weight_scale")));
        sp.census().expect("inner_tp node dir census must pass");

        // Spot-check exact sliced bytes for L0 NVFP4 w13 and L1 MXFP8 w2 across experts 0, 17, 255
        let (c0, c1) = sp.inner_range();
        let inner = c1 - c0;
        let got_l0_w13 = sp.st.raw(&format!("{P}layers.0.mlp.experts.w13_weight")).unwrap();
        let got_l1_w2 = sp.st.raw(&format!("{P}layers.1.mlp.experts.w2_weight")).unwrap();
        for e in [0usize, 17, ne - 1] {
            let src_e = &l0_w13_c[e * (2 * inter) * (d / 2)..(e + 1) * (2 * inter) * (d / 2)];
            let want_w13 = &src_e[(2 * c0) * (d / 2)..(2 * c1) * (d / 2)];
            let got_w13 = &got_l0_w13[e * (2 * inner) * (d / 2)..(e + 1) * (2 * inner) * (d / 2)];
            assert_eq!(got_w13, want_w13, "rank {r} expert {e} L0 w13 mismatch");

            for row in 0..d {
                let want_w2 = &l1_w2_c[(e * d + row) * inter + c0..(e * d + row) * inter + c1];
                let got_w2 = &got_l1_w2[(e * d + row) * inner..(e * d + row + 1) * inner];
                assert_eq!(got_w2, want_w2, "rank {r} expert {e} row {row} L1 w2 mismatch");
            }
        }
        let _ = std::fs::remove_dir_all(&rdir);
    }

    // 4. generate_shard_hashes + validate + ship_plans_for roundtrip
    let (hpath, nf, ns) = crate::cluster::generate_shard_hashes(&dir, &[4, 8], None).expect("generate_shard_hashes inner_tp");
    assert_eq!(hpath, dir.join("shard_hashes.json"));
    assert!(nf >= 3 && ns >= 12, "nf={nf} ns={ns}");
    assert!(crate::cluster::validate_pack_shard_hashes(&dir));
    let ships = crate::cluster::ship_plans_for(&dir, 8, &[1, 2, 3, 4, 5, 6, 7]).expect("ship_plans_for TP8 inner_tp");
    assert_eq!(ships.len(), 8);
    assert!(ships[1].artifacts.iter().any(|a| a.logical == "gb10_shard.json"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_vp_topk128_and_sparse_trunc_accept_exact_parity() {
    use super::gpu::{dp, Ink2Kernels, KArgs};
    use super::model::serve::{cpu_sample, sample_from_topk128, trunc_support_from_topk128};
    use super::model::TopK128Row;
    use super::mtp::policy::{accept_lazy, softmax_t, trunc_probs};
    use super::mtp::serve::accept_sparse_trunc;
    use cudarc::driver::CudaDevice;

    let dev = CudaDevice::new(0).expect("CudaDevice::new(0)");
    let k = Ink2Kernels::global(&dev).expect("Ink2Kernels::global");

    // Deterministic RNG
    struct Rng(u64);
    impl Rng {
        fn u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn f32(&mut self) -> f32 { ((self.u64() >> 40) as f32) / ((1u32 << 24) as f32) }
    }
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15u64);

    // Test 6 diverse rows across vocab=200058 (exact Inkling-2 unpadded vocab):
    // row 0: peaked distribution, row 1: negative-shifted logits, row 2: exact ties among top-10,
    // row 3: contains NaN entries (must be ignored / sunk), row 4: moderately flat, row 5: ultra-flat (triggers >128 fallback)
    let v = 200_058usize;
    let nrows = 6usize;
    let inv_t = [1.0f32, 1.0 / 0.7, 1.0, 1.0 / 1.2, 1.0 / 0.8, 1.0];
    let temps = [1.0f32, 0.7, 1.0, 1.2, 0.8, 1.0];
    let mut logits = vec![0.0f32; nrows * v];
    for i in 0..v {
        logits[0 * v + i] = -8.0 + rng.f32() * 6.0;
        logits[1 * v + i] = -120.0 + rng.f32() * 5.0;
        logits[2 * v + i] = -6.0 + rng.f32() * 4.0;
        logits[3 * v + i] = -7.0 + rng.f32() * 5.0;
        logits[4 * v + i] = -5.0 + rng.f32() * 4.5;
        logits[5 * v + i] = 1.0 + rng.f32() * 0.01; // ultra-flat
    }
    // Inject peaked spikes & exact ties & NaNs (spikes high enough that top-128 holds >98% of mass for rows 0..4)
    for &(idx, val) in &[(42usize, 13.5f32), (100001, 12.9), (199999, 12.7), (5, 12.2), (77777, 11.9)] {
        logits[0 * v + idx] = val;
        logits[1 * v + idx] = val - 100.0;
        logits[3 * v + idx] = val;
        logits[4 * v + idx] = val - 0.5;
    }
    // Exact ties in row 2 (tie-break must be lowest token index)
    for &idx in &[150_000usize, 12_345, 50_001, 50_000, 199_000, 3, 99_999] {
        logits[2 * v + idx] = 12.25;
    }
    logits[3 * v + 100] = f32::NAN;
    logits[3 * v + 150_123] = f32::NAN;

    let _d_logits = dev.htod_sync_copy(&logits).unwrap();
    let d_inv_t = dev.htod_sync_copy(&inv_t).unwrap();

    // Run both TP1 (whole vocab) and simulated TP4 (4 slices merged exactly like GpuModel::vp_topk128)
    for &world in &[1usize, 4] {
        let mut all_vals = vec![0.0f32; nrows * world * 128];
        let mut all_ids = vec![0u32; nrows * world * 128];
        let mut all_mx = vec![0.0f32; nrows * world];
        let mut all_sum = vec![0.0f32; nrows * world];
        for r in 0..world {
            let (v0, vn) = super::tp::shard::vocab_range(v, world, r);
            // Pack rank r's contiguous [nrows, vn] slice
            let mut slice_h = vec![0.0f32; nrows * vn];
            for row in 0..nrows {
                slice_h[row * vn..(row + 1) * vn].copy_from_slice(&logits[row * v + v0..row * v + v0 + vn]);
            }
            let d_sl = dev.htod_sync_copy(&slice_h).unwrap();
            let d_ov = dev.alloc_zeros::<f32>(nrows * 128).unwrap();
            let d_oi = dev.alloc_zeros::<u32>(nrows * 128).unwrap();
            let d_ol = dev.alloc_zeros::<f32>(nrows * 2).unwrap();
            super::tp::kern::vp_topk128(
                k, dp(&d_sl), vn, vn, v0, dp(&d_inv_t),
                dp(&d_ov), dp(&d_oi), dp(&d_ol), nrows,
            ).unwrap();
            k.sync().unwrap();
            let ov = dev.dtoh_sync_copy(&d_ov).unwrap();
            let oi = dev.dtoh_sync_copy(&d_oi).unwrap();
            let ol = dev.dtoh_sync_copy(&d_ol).unwrap();
            for row in 0..nrows {
                all_vals[(row * world + r) * 128..(row * world + r + 1) * 128].copy_from_slice(&ov[row * 128..(row + 1) * 128]);
                all_ids[(row * world + r) * 128..(row * world + r + 1) * 128].copy_from_slice(&oi[row * 128..(row + 1) * 128]);
                all_mx[row * world + r] = ol[row * 2];
                all_sum[row * world + r] = ol[row * 2 + 1];
            }
        }
        let mut rows = Vec::with_capacity(nrows);
        for row in 0..nrows {
            let mut cands = Vec::with_capacity(world * 128);
            let mut gmax = f64::NEG_INFINITY;
            for rk in 0..world {
                let lm = all_mx[row * world + rk] as f64;
                if lm.is_finite() && lm > gmax { gmax = lm; }
                let b = (row * world + rk) * 128;
                for j in 0..128 {
                    let val = all_vals[b + j];
                    let id = all_ids[b + j];
                    if id != u32::MAX && val.is_finite() { cands.push((val, id)); }
                }
            }
            cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            cands.truncate(128);
            let mut tot = 0.0f64;
            let it = inv_t[row] as f64;
            for rk in 0..world {
                let lm = all_mx[row * world + rk] as f64;
                let ls = all_sum[row * world + rk] as f64;
                if lm.is_finite() && ls > 0.0 { tot += ls * ((lm - gmax) * it).exp(); }
            }
            rows.push(TopK128Row { cands, global_max: gmax, total_sumexp: tot });
        }

        // Verify exact match against CPU trunc_probs and cpu_sample for rows 0..5
        for row in 0..5 {
            let clean: Vec<f32> = logits[row * v..(row + 1) * v].iter().map(|&x| if x.is_nan() { f32::NEG_INFINITY } else { x }).collect();
            for &(tp, tk) in &[(0.95f32, 20usize), (0.95, 0), (1.0, 50), (0.8, 128)] {
                let supp = trunc_support_from_topk128(&rows[row], temps[row], tp, tk)
                    .unwrap_or_else(|| panic!("world={world} row={row} tp={tp} tk={tk} unexpectedly fell back"));
                let ref_p = trunc_probs(&clean, temps[row], tp, tk);
                let mut ref_nz = 0usize;
                for (id, &pr) in ref_p.iter().enumerate() {
                    if pr > 0.0 { ref_nz += 1; }
                    let got_p = supp.iter().find(|&&(sid, _)| sid as usize == id).map_or(0.0, |&(_, p)| p);
                    assert!((got_p - pr).abs() < 1e-6, "world={world} row={row} tp={tp} tk={tk} id={id}: got={got_p} ref={pr}");
                }
                assert_eq!(supp.len(), ref_nz, "world={world} row={row} tp={tp} tk={tk} support size mismatch");
                for seed in [1u64, 42, 999999, 0xdeadbeef] {
                    let gtok = sample_from_topk128(&rows[row], temps[row], tp, tk, seed).unwrap();
                    let ctok = cpu_sample(&clean, temps[row], tp, tk, seed);
                    assert_eq!(gtok, ctok, "world={world} row={row} tp={tp} tk={tk} seed={seed}: gpu={gtok} cpu={ctok}");
                }
            }
        }
        // Row 5 (ultra-flat) with top_k=0, top_p=0.95 MUST safely return None (triggering exact fallback)
        assert!(trunc_support_from_topk128(&rows[5], temps[5], 0.95, 0).is_none(), "ultra-flat top_p must trigger fallback");
    }

    // Verify accept_sparse_trunc == accept_lazy bit-identically across 100 random trials (c=5 drafts)
    let sv = 512usize;
    let c = 5usize;
    for trial in 0..100u64 {
        let t = 0.7f32 + (trial % 5) as f32 * 0.15;
        let tp = if trial % 2 == 0 { 0.95 } else { 0.85 };
        let tk = if trial % 3 == 0 { 20 } else { 0 };
        let mut p_logits = vec![vec![0.0f32; sv]; c + 1];
        let mut q_logits = vec![vec![0.0f32; sv]; c];
        for j in 0..=c {
            for i in 0..sv { p_logits[j][i] = -6.0 + rng.f32() * 5.0; }
            for _ in 0..6 { let idx = (rng.u64() as usize) % sv; p_logits[j][idx] = 3.0 + rng.f32() * 4.0; }
        }
        for j in 0..c {
            for i in 0..sv { q_logits[j][i] = p_logits[j][i] + (rng.f32() - 0.5) * 1.5; }
        }
        let drafts_u32: Vec<u32> = (0..c).map(|j| {
            let mut b = 0usize;
            for i in 1..sv { if q_logits[j][i] > q_logits[j][b] { b = i; } }
            b as u32
        }).collect();
        let drafts_usize: Vec<usize> = drafts_u32.iter().map(|&x| x as usize).collect();

        let ref_ps: Vec<Vec<f64>> = (0..=c).map(|j| trunc_probs(&p_logits[j], t, tp, tk)).collect();
        let supps: Vec<Vec<(u32, f64)>> = ref_ps.iter().map(|p| {
            let mut s: Vec<(u32, f64)> = p.iter().enumerate().filter(|&(_, &pr)| pr > 0.0).map(|(i, &pr)| (i as u32, pr)).collect();
            s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            s
        }).collect();
        let k_stride = supps[..c].iter().map(|s| s.len()).max().unwrap_or(1).max(1);
        let mut dl_sparse = vec![f32::NEG_INFINITY; c * k_stride];
        let mut lse_q = vec![0.0f32; c];
        let it = 1.0f64 / t as f64;
        for j in 0..c {
            let mx = q_logits[j].iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = q_logits[j].iter().map(|&x| ((x as f64 - mx) * it).exp()).sum();
            lse_q[j] = (mx * it + sum.ln()) as f32;
            for (pos, &(id, _)) in supps[j].iter().enumerate() {
                dl_sparse[j * k_stride + pos] = q_logits[j][id as usize];
            }
        }
        let u: Vec<f64> = (0..c).map(|_| rng.f32() as f64).collect();
        let v_u = rng.f32() as f64;
        let (a_sp, tok_sp) = accept_sparse_trunc(c, &drafts_u32, &supps, &dl_sparse, k_stride, &lse_q, t, &u, v_u);
        let (a_ref, tok_ref) = accept_lazy(
            c, &drafts_usize,
            &mut |j| ref_ps[j].clone(),
            &mut |j| softmax_t(&q_logits[j], t),
            &u, v_u,
        );
        assert_eq!((a_sp, tok_sp as usize), (a_ref, tok_ref), "trial={trial} mismatch");
    }

    // Verify ink_proj8_tile2 vs ink_proj8_wide bit-exactness (FP8 tiled prefill GEMM)
    let (m_pf, n_pf, k_pf) = (128usize, 512usize, 512usize);
    let nt_pf = n_pf / 16;
    let x_bf16: Vec<u16> = (0..m_pf * k_pf).map(|_| super::gpu::k1::f32_to_bf16((rng.f32() - 0.5) * 2.0)).collect();
    let w_f32: Vec<f32> = (0..n_pf * k_pf).map(|_| (rng.f32() - 0.5) * 1.5).collect();
    let pw8 = super::gpu::k1::ProjW8::new(k, &[&w_f32], k_pf).unwrap();
    let d_x = dev.htod_sync_copy(&x_bf16).unwrap();
    let d_y_wide = dev.alloc_zeros::<f32>(m_pf * n_pf).unwrap();
    let d_y_tile = dev.alloc_zeros::<f32>(m_pf * n_pf).unwrap();
    k.launch("ink_proj8_wide", (nt_pf.div_ceil(8) as u32, m_pf.div_ceil(64) as u32, 1), (256, 1, 1), 0,
             KArgs::new().v(dp(&pw8.buf)).v(dp(&pw8.rs)).v(dp(&d_x)).v(dp(&d_x)).v(dp(&d_x))
                 .v(1i32 << 30).v(1i32 << 30).v(dp(&d_y_wide)).v(n_pf as i32).v(m_pf as i32).v(k_pf as i32).v(nt_pf as i32)).unwrap();
    k.launch("ink_proj8_tile2", (m_pf.div_ceil(128) as u32, nt_pf.div_ceil(8) as u32, 1), (256, 1, 1), 2 * (128 * 80 + 8 * 512),
             KArgs::new().v(dp(&pw8.buf)).v(dp(&pw8.rs)).v(dp(&d_x)).v(dp(&d_x)).v(dp(&d_x))
                 .v(1i32 << 30).v(1i32 << 30).v(dp(&d_y_tile)).v(n_pf as i32).v(m_pf as i32).v(k_pf as i32).v(nt_pf as i32)).unwrap();
    k.sync().unwrap();
    let yw = dev.dtoh_sync_copy(&d_y_wide).unwrap();
    let yt = dev.dtoh_sync_copy(&d_y_tile).unwrap();
    let max_proj_err = yw.iter().zip(&yt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_proj_err == 0.0, "ink_proj8_tile2 vs ink_proj8_wide must be bit-exact, got max_err={max_proj_err}");
}

#[test]
fn synthetic_small_tfq5_pack_shard_plan_and_gpu_parity() {
    use super::gpu::moe::{self, MoeLayerDev, MoeScratch, Tfq5Luts, TOPK};
    use super::gpu::{dptr, load_module};
    use super::pack::Class;
    use super::tp::shard::inner_range_iblk;
    use crate::ergo::tfq5::{
        f32_to_e4m3_fn, f32_to_f16_rne, xxh64, PwV5Header, Tfp5Header, Tfp5TensorMeta,
        PWV5_LUT_SHIFT, PWV5_LUT_SIZE, PWV5_MAGIC, PWV5_MUL_CONST, PWV5_SEED_INIT, PWV5_VERSION,
        TFP5_ALIGN, TFP5_FLAG_HAS_SU, TFP5_FLAG_HAS_SV, TFP5_MAGIC, TFP5_VERSION,
    };
    use crate::kimi31::tfq5::{
        load_tables, situ_pair_f32, tfq5_gemv_cpu_f32, tfq5_layer_path, KimiTfp5Reader,
    };
    use crate::shard_plan::inkling2_deal;
    use cudarc::driver::CudaDevice;
    use std::io::Write;

    let dir = make_temp_dir("tfq5_small");
    let (nl, d, inter, ne) = (1usize, 256usize, 1024usize, 16usize);
    let (nh, nkv, hd, d_rel, rel_ext, vocab) = (16usize, 8usize, 16usize, 16usize, 32usize, 64usize);

    // 1. Write valid PWV5 v5 shared codebook (`pw_v5_tables.bin`)
    let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
    let mut lut_e4m3 = Vec::with_capacity(PWV5_LUT_SIZE);
    for i in 0..PWV5_LUT_SIZE {
        // Smooth symmetric bounded Gaussian-like codebook in [-2.5, 2.5]
        let u = ((i as f32 + 0.5) / (PWV5_LUT_SIZE as f32)) * 2.0 - 1.0;
        let v = u * (1.2 + 1.1 * u * u);
        lut_fp16.push(f32_to_f16_rne(v));
        lut_e4m3.push(f32_to_e4m3_fn(v));
    }
    let mut pw_payload = Vec::with_capacity(PWV5_LUT_SIZE * 3);
    for &h in &lut_fp16 { pw_payload.extend_from_slice(&h.to_le_bytes()); }
    pw_payload.extend_from_slice(&lut_e4m3);
    let pw_hdr = PwV5Header {
        magic: PWV5_MAGIC,
        version: PWV5_VERSION,
        lut_size: PWV5_LUT_SIZE as u32,
        mul_const: PWV5_MUL_CONST,
        seed_init: PWV5_SEED_INIT,
        lut_shift: PWV5_LUT_SHIFT,
        table_kind: 0,
        flags: 0,
        payload_xxh64: xxh64(&pw_payload, 0),
        reserved: [0u8; 24],
    };
    let mut pw_bytes = Vec::with_capacity(64 + pw_payload.len());
    pw_bytes.extend_from_slice(&pw_hdr.magic.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.version.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.lut_size.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.mul_const.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.seed_init.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.lut_shift.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.table_kind.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.flags.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.payload_xxh64.to_le_bytes());
    pw_bytes.extend_from_slice(&pw_hdr.reserved);
    pw_bytes.extend_from_slice(&pw_payload);
    std::fs::write(dir.join("pw_v5_tables.bin"), &pw_bytes).unwrap();

    // 2. Write valid TFP5 v5 layer 0 (`moe_L00.tffp5`) mixing all active rates {3, 4, 5, 6, 8}
    let align_up = |v: u64| (v + TFP5_ALIGN - 1) & !(TFP5_ALIGN - 1);
    let mut lcg: u64 = 0x517C_C1B7_2722_0A95;
    let next_u32 = |s: &mut u64| -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 32) as u32
    };
    let next_scale = |s: &mut u64, lo: f32, hi: f32| -> u16 {
        let u = (next_u32(s) as f32) / (u32::MAX as f32);
        f32_to_f16_rne(lo + u * (hi - lo))
    };
    let next_sign_vec = |s: &mut u64| -> u16 {
        let u = (next_u32(s) as f32) / (u32::MAX as f32);
        let mag = 0.5 + 0.5 * ((next_u32(s) as f32) / (u32::MAX as f32));
        f32_to_f16_rne(if u >= 0.5 { mag } else { -mag })
    };
    let rates = [3u32, 4, 5, 6, 8];
    let num_tensors = ne * 3;
    let off_meta = 64u64;
    let off_scales = align_up(off_meta + (num_tensors * 128) as u64);
    let mut scales_u16: Vec<u16> = Vec::new();
    let mut su_sv_u16: Vec<u16> = Vec::new();
    let mut weights_u32: Vec<u32> = Vec::new();
    let mut metas: Vec<Tfp5TensorMeta> = Vec::with_capacity(num_tensors);
    for e in 0..ne {
        for (k, (suffix, r, c)) in [("gate", inter, d), ("up", inter, d), ("down", d, inter)].into_iter().enumerate() {
            let rx2 = rates[(e * 3 + k) % rates.len()];
            let n_sc = (r / 128) * (c / 128);
            let n_w = n_sc * 64 * 4 * (rx2 as usize);
            let sc_off = scales_u16.len() as u32;
            for _ in 0..n_sc { scales_u16.push(next_scale(&mut lcg, 0.015, 0.045)); }
            let su_off = su_sv_u16.len() as u32;
            for _ in 0..c { su_sv_u16.push(next_sign_vec(&mut lcg)); }
            let sv_off = su_sv_u16.len() as u32;
            for _ in 0..r { su_sv_u16.push(next_sign_vec(&mut lcg)); }
            let word_off = weights_u32.len() as u64;
            let mut w_bytes = Vec::with_capacity(n_w * 4);
            for _ in 0..n_w {
                let w = next_u32(&mut lcg);
                weights_u32.push(w);
                w_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let tname = format!("e{e:03}.{suffix}");
            let mut name_arr = [0u8; 56];
            name_arr[..tname.len()].copy_from_slice(tname.as_bytes());
            metas.push(Tfp5TensorMeta {
                name: name_arr,
                r: r as u32,
                c: c as u32,
                orig_r: r as u32,
                orig_c: c as u32,
                rate_x2: rx2,
                flags: TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV,
                sc_off,
                su_off,
                sv_off,
                snr_db: 18.0,
                word_off,
                word_count: n_w as u64,
                weight_xxh64: xxh64(&w_bytes, 0),
                block_meta_off: 0,
            });
        }
    }
    let off_su_sv = align_up(off_scales + (scales_u16.len() * 2) as u64);
    let off_weights = align_up(off_su_sv + (su_sv_u16.len() * 2) as u64);
    let tfp_hdr = Tfp5Header {
        magic: TFP5_MAGIC,
        version: TFP5_VERSION,
        num_tensors: num_tensors as u32,
        flags: 0,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        total_scale_halfs: scales_u16.len() as u64,
        total_weight_words: weights_u32.len() as u64,
    };
    let mut tfp_buf = Vec::with_capacity((off_weights + (weights_u32.len() * 4) as u64) as usize);
    tfp_buf.extend_from_slice(&tfp_hdr.to_bytes());
    for m in &metas { tfp_buf.extend_from_slice(&m.to_bytes()); }
    tfp_buf.resize(off_scales as usize, 0);
    for &s in &scales_u16 { tfp_buf.extend_from_slice(&s.to_le_bytes()); }
    tfp_buf.resize(off_su_sv as usize, 0);
    for &s in &su_sv_u16 { tfp_buf.extend_from_slice(&s.to_le_bytes()); }
    tfp_buf.resize(off_weights as usize, 0);
    for &w in &weights_u32 { tfp_buf.extend_from_slice(&w.to_le_bytes()); }
    std::fs::write(tfq5_layer_path(&dir, 0), &tfp_buf).unwrap();

    // 3. Write config.json + nonmoe safetensors + index + quant_manifest.json
    let cfg_json = serde_json::json!({
        "model_type": "inkling2",
        "quantization_config": {
            "brand": "VeloQ1",
            "quant_method": "asym_tfq5_chalice_v1",
            "profile": "inkling2-rtaq-2.00"
        },
        "text_config": {
            "model_type": "inkling2_text",
            "hidden_size": d,
            "num_hidden_layers": nl,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "layer_types": ["hybrid_sliding"],
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "sliding_window_num_attention_heads": nh,
            "sliding_window_num_key_value_heads": nkv,
            "sliding_window_head_dim": hd,
            "sliding_window_size": rel_ext,
            "rel_extent": rel_ext,
            "n_routed_experts": ne,
            "num_experts_per_tok": TOPK,
            "moe_intermediate_size": inter,
            "n_layers_per_attn_res_block": 1,
            "sconv_kernel_size": 4,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "max_position_embeddings": 1024,
            "eos_token_id": [1]
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    std::fs::write(dir.join("quant_manifest.json"), b"{\"brand\":\"VeloQ1\"}\n").unwrap();

    let z_bf16 = |n: usize| vec![0u8; n * 2];
    let z_f32 = |n: usize| vec![0u8; n * 4];
    let mut nonmoe_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let p0 = format!("{P}layers.0.");
    nonmoe_t.push((format!("{p0}attn.attn_sink_proj.weight"), "BF16", vec![nh, d], z_bf16(nh * d)));
    nonmoe_t.push((format!("{p0}attn.gate_attn.weight"), "BF16", vec![nh * hd, d], z_bf16(nh * hd * d)));
    nonmoe_t.push((format!("{p0}attn.q_l2_clip.scale"), "BF16", vec![nh, hd], z_bf16(nh * hd)));
    nonmoe_t.push((format!("{p0}attn.rel_l2_clip.scale"), "BF16", vec![nh, d_rel], z_bf16(nh * d_rel)));
    nonmoe_t.push((format!("{p0}attn.rel_logits_proj.proj"), "BF16", vec![d_rel, rel_ext], z_bf16(d_rel * rel_ext)));
    nonmoe_t.push((format!("{p0}attn.wq_du.weight"), "BF16", vec![nh * hd, d], z_bf16(nh * hd * d)));
    nonmoe_t.push((format!("{p0}attn.wk_dv.weight"), "BF16", vec![nkv * hd, d], z_bf16(nkv * hd * d)));
    nonmoe_t.push((format!("{p0}attn.wv_dv.weight"), "BF16", vec![nkv * hd, d], z_bf16(nkv * hd * d)));
    nonmoe_t.push((format!("{p0}attn.wr_du.weight"), "BF16", vec![nh * d_rel, d], z_bf16(nh * d_rel * d)));
    nonmoe_t.push((format!("{p0}attn.wo_ud.weight"), "BF16", vec![d, nh * hd], z_bf16(d * nh * hd)));
    nonmoe_t.push((format!("{p0}attn.k_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], z_bf16(nkv * hd * 4)));
    nonmoe_t.push((format!("{p0}attn.v_sconv.weight"), "BF16", vec![nkv * hd, 1, 4], z_bf16(nkv * hd * 4)));
    nonmoe_t.push((format!("{p0}attn_norm.weight"), "BF16", vec![d], z_bf16(d)));
    nonmoe_t.push((format!("{p0}attn_sconv.weight"), "BF16", vec![d, 1, 4], z_bf16(d * 4)));
    nonmoe_t.push((format!("{p0}mlp_sconv.weight"), "BF16", vec![d, 1, 4], z_bf16(d * 4)));
    nonmoe_t.push((format!("{p0}mlp_norm.weight"), "BF16", vec![d], z_bf16(d)));
    nonmoe_t.push((format!("{p0}mlp.gate.weight"), "BF16", vec![ne, d], z_bf16(ne * d)));
    nonmoe_t.push((format!("{p0}mlp.gate.bias"), "F32", vec![ne], z_f32(ne)));
    nonmoe_t.push((format!("{P}attn_res.mlp_queries.0"), "F32", vec![d], z_f32(d)));
    nonmoe_t.push((format!("{P}attn_res.output_query"), "F32", vec![d], z_f32(d)));
    nonmoe_t.push((format!("{P}embed.weight"), "BF16", vec![vocab, d], z_bf16(vocab * d)));
    nonmoe_t.push((format!("{P}unembed.weight"), "BF16", vec![vocab, d], z_bf16(vocab * d)));
    nonmoe_t.push((format!("{P}embed_norm.weight"), "BF16", vec![d], z_bf16(d)));
    nonmoe_t.push((format!("{P}norm.weight"), "BF16", vec![d], z_bf16(d)));
    let mut weight_map = BTreeMap::new();
    for (n, _, _, _) in &nonmoe_t {
        weight_map.insert(n.clone(), "nonmoe-00001-of-00002.safetensors".to_string());
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = nonmoe_t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), b.clone())).collect();
    write_st(&dir.join("nonmoe-00001-of-00002.safetensors"), &refs);
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    ).unwrap();

    // 4. Verify pack detection, full-pack census (before adding dummy visual tensor), and CPU dense dequant == tfq5_gemv_cpu_f32
    assert_eq!(detect_format(&dir), Some(ShardFormat::Inkling2));
    assert_eq!(inkling2_deal(&dir).unwrap(), "tfq5_tp");
    for w in [2usize, 4, 8] {
        assert_eq!(applies(&dir, w), Some(ShardFormat::Inkling2), "applies w={w}");
    }
    let pack = Inkling2Pack::open(&dir).expect("open TFQ5 pack");
    assert!(pack.is_tfq5());
    assert!(!pack.is_exl3());
    assert_eq!(pack.exp_fmt, vec![ExpFmt::Tfq5]);
    let (main_census, _) = pack.census().expect("TFQ5 census");
    assert_eq!(main_census[&Class::ExpertsTfq5].0, ne * 3);

    // Add a visual shard to verify `tfq5_tp` shard_plan strips `model.visual.*` cleanly
    write_st(&dir.join("nonmoe-00002-of-00002.safetensors"), &[("model.visual.dummy.weight", "BF16", vec![16], z_bf16(16))]);
    weight_map.insert("model.visual.dummy.weight".into(), "nonmoe-00002-of-00002.safetensors".into());
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    ).unwrap();

    let tables = load_tables(&dir).expect("load PWV5 tables");
    let full_rd = KimiTfp5Reader::open(&tfq5_layer_path(&dir, 0)).unwrap();
    let full_host = full_rd.load_tp_slice(ne, 0, inter, d, inter).unwrap();
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let diff = x as f64 - y as f64;
            num += diff * diff;
            den += (y as f64) * (y as f64);
        }
        (num / den.max(1e-30)).sqrt()
    };
    let test_x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.37).sin()) * 0.8).collect();
    for e in [0usize, 1, 2, 3, 4] {
        let (nr13, nc13, w13) = pack.expert_f32(0, e, "w13").unwrap();
        assert_eq!((nr13, nc13), (2 * inter, d));
        let (nr2, nc2, w2) = pack.expert_f32(0, e, "w2").unwrap();
        assert_eq!((nr2, nc2), (d, inter));
        let gu_mat = super::cpu::matmul(&test_x, 1, &w13, 2 * inter, d);
        let n_sc = (inter / 128) * (d / 128);
        let w1_off = full_host.w1_word_offs[e] as usize;
        let w1_end = if e + 1 < ne { full_host.w1_word_offs[e + 1] as usize } else { full_host.w1_w.len() };
        let g_ref = tfq5_gemv_cpu_f32(
            &full_host.w1_w[w1_off..w1_end],
            &full_host.w1_scales[e * n_sc..(e + 1) * n_sc],
            &full_host.w1_su[e * d..(e + 1) * d],
            &full_host.w1_sv[e * inter..(e + 1) * inter],
            &tables.lut_f32, full_host.w1_rx2[e] as u32, inter, d, &test_x,
        );
        let r_g = rel_l2(&gu_mat[..inter], &g_ref);
        assert!(r_g < 1e-5, "expert {e} w13 dequant vs gemv_cpu rel_l2={r_g}");

        let mid: Vec<f32> = (0..inter).map(|i| situ_pair_f32(gu_mat[i], gu_mat[inter + i], 4.0, 25.0)).collect();
        let dn_mat = super::cpu::matmul(&mid, 1, &w2, d, inter);
        let w2_off = full_host.w2_word_offs[e] as usize;
        let w2_end = if e + 1 < ne { full_host.w2_word_offs[e + 1] as usize } else { full_host.w2_w.len() };
        let dn_ref = tfq5_gemv_cpu_f32(
            &full_host.w2_w[w2_off..w2_end],
            &full_host.w2_scales[e * n_sc..(e + 1) * n_sc],
            &full_host.w2_su[e * inter..(e + 1) * inter],
            &full_host.w2_sv[e * d..(e + 1) * d],
            &tables.lut_f32, full_host.w2_rx2[e] as u32, d, inter, &mid,
        );
        let r_d = rel_l2(&dn_mat, &dn_ref);
        assert!(r_d < 1e-5, "expert {e} w2 dequant vs gemv_cpu rel_l2={r_d}");
    }

    // 5. Verify shard_plan (`deal = "tfq5_tp"`) + Tfp5SliceGenSource -> KimiTfp5Reader roundtrip across TP=2,4,8
    let mut tp2_dirs = Vec::new();
    for w in [2usize, 4, 8] {
        for r in 0..w {
            let (c0, c1) = inner_range_iblk(inter, w, r, 128).unwrap();
            let plan = shard_plan(&dir, ShardFormat::Inkling2, w, r, "tfq5_tp").unwrap();
            assert!(plan.files.iter().any(|f| f.logical == "pw_v5_tables.bin"));
            assert!(plan.files.iter().any(|f| f.logical == "moe_L00.tffp5"));
            assert!(plan.files.iter().any(|f| f.logical == "quant_manifest.json"));
            assert!(!plan.tensors().unwrap().contains("model.visual.dummy.weight"));

            let rdir = make_temp_dir(&format!("tfq5_tp_w{w}_r{r}"));
            for f in &plan.files {
                let dst = rdir.join(&f.logical);
                std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
                match &f.src {
                    PlanSrc::Whole(src) => { std::fs::copy(src, &dst).unwrap(); }
                    PlanSrc::Bytes(b) => { std::fs::write(&dst, b).unwrap(); }
                    PlanSrc::Segment(ps) => {
                        let mut fh = std::fs::File::create(&dst).unwrap();
                        write_segment(ps, &mut fh).unwrap();
                    }
                    PlanSrc::Generated(g) => {
                        let mut fh = std::fs::File::create(&dst).unwrap();
                        g.write_to(&mut fh).unwrap();
                        fh.flush().unwrap();
                    }
                }
            }
            let rpack = Inkling2Pack::open(&rdir).expect("open tfq5_tp rank dir");
            assert!(rpack.is_tfq5());
            assert_eq!(rpack.inner_range(), (c0, c1));
            rpack.census().expect("tfq5_tp rank dir census");

            let direct = full_rd.load_tp_slice(ne, c0, c1, d, inter).unwrap();
            let shipped = KimiTfp5Reader::open(&tfq5_layer_path(&rdir, 0))
                .unwrap()
                .load_tp_slice(ne, c0, c1, d, inter)
                .unwrap();
            assert_eq!(shipped.w1_w, direct.w1_w, "w={w} r={r} w1_w mismatch");
            assert_eq!(shipped.w3_w, direct.w3_w, "w={w} r={r} w3_w mismatch");
            assert_eq!(shipped.w2_w, direct.w2_w, "w={w} r={r} w2_w mismatch");
            assert_eq!(shipped.w1_scales, direct.w1_scales, "w={w} r={r} w1_scales mismatch");
            assert_eq!(shipped.w3_scales, direct.w3_scales, "w={w} r={r} w3_scales mismatch");
            assert_eq!(shipped.w2_scales, direct.w2_scales, "w={w} r={r} w2_scales mismatch");
            assert_eq!(shipped.w1_su, direct.w1_su);
            assert_eq!(shipped.w1_sv, direct.w1_sv);
            assert_eq!(shipped.w3_su, direct.w3_su);
            assert_eq!(shipped.w3_sv, direct.w3_sv);
            assert_eq!(shipped.w2_su, direct.w2_su);
            assert_eq!(shipped.w2_sv, direct.w2_sv);
            assert_eq!(shipped.w1_rx2, direct.w1_rx2);
            assert_eq!(shipped.w3_rx2, direct.w3_rx2);
            assert_eq!(shipped.w2_rx2, direct.w2_rx2);

            if w == 2 {
                tp2_dirs.push((rdir, c0, c1));
            } else {
                let _ = std::fs::remove_dir_all(&rdir);
            }
        }
    }

    // 6. GPU vs exact CPU FP32 oracle parity (m=1, m=8 FP16 TC; m=64 FP8 SB Q15.16 both f32 & f16; TP=2 partial sum!)
    let dev = CudaDevice::new(0).expect("CudaDevice::new(0)");
    load_module(&dev).expect("load gpu_inkling2");
    let luts = Tfq5Luts::load(&dev, &dir).unwrap();
    let lay_full = MoeLayerDev::load_tfq5(&dev, &pack, 0, 0, inter, Some(luts.clone())).unwrap();
    let max_m = 64usize;
    let rk_solo = Rank::solo_for_cfg(&pack.cfg);
    let mut sc = MoeScratch::new_for_pack(&dev, &pack.cfg, &rk_solo, max_m, false, true).unwrap();

    // Construct 64 input tokens and routing covering BOTH hot experts (len >= 17 -> wide_fp8_sb)
    // and cold experts (len <= 16 -> narrow_fp8_sb)!
    let mut x_host = vec![0.0f32; max_m * d];
    let mut xh_host = vec![0u16; max_m * d];
    for t in 0..max_m {
        for j in 0..d {
            let v = (((t * 17 + j * 13) as f32) * 0.11).sin() * 0.7 + (((t + j * 3) as f32) * 0.05).cos() * 0.3;
            x_host[t * d + j] = v;
            xh_host[t * d + j] = f32_to_f16_rne(v);
        }
    }
    let mut ids_host = vec![0i32; max_m * TOPK];
    let mut wts_host = vec![0.0f32; max_m * TOPK];
    for t in 0..max_m {
        // 4 hot experts (0..4: 64 hits -> wide), 3 warm experts (4..10: ~32 hits -> wide),
        // and 1 cold expert (10..16: 10..11 hits <= 16 -> exercises narrow_fp8_sb too!).
        let picks = [
            0i32, 1, 2, 3,
            4 + ((t % 6) as i32),
            4 + (((t + 1) % 6) as i32),
            4 + (((t + 2) % 6) as i32),
            10 + ((t % 6) as i32),
        ];
        // Ensure distinct ascending picks per token
        let mut set: Vec<i32> = picks.to_vec();
        set.sort_unstable();
        set.dedup();
        let mut cand = 4i32;
        while set.len() < TOPK {
            if !set.contains(&cand) { set.push(cand); }
            cand += 1;
        }
        set.sort_unstable();
        for s in 0..TOPK {
            ids_host[t * TOPK + s] = set[s];
            wts_host[t * TOPK + s] = 0.5 + 0.15 * (s as f32);
        }
    }
    // Exact CPU FP32 reference for all 64 tokens
    let n_sc = (inter / 128) * (d / 128);
    let mut cpu_ref = vec![0.0f32; max_m * d];
    for t in 0..max_m {
        let xr = &x_host[t * d..(t + 1) * d];
        let mut acc = vec![0.0f64; d];
        for s in 0..TOPK {
            let e = ids_host[t * TOPK + s] as usize;
            let rw = wts_host[t * TOPK + s];
            let w1_o = full_host.w1_word_offs[e] as usize;
            let w1_e = if e + 1 < ne { full_host.w1_word_offs[e + 1] as usize } else { full_host.w1_w.len() };
            let w3_o = full_host.w3_word_offs[e] as usize;
            let w3_e = if e + 1 < ne { full_host.w3_word_offs[e + 1] as usize } else { full_host.w3_w.len() };
            let w2_o = full_host.w2_word_offs[e] as usize;
            let w2_e = if e + 1 < ne { full_host.w2_word_offs[e + 1] as usize } else { full_host.w2_w.len() };
            let g = tfq5_gemv_cpu_f32(
                &full_host.w1_w[w1_o..w1_e], &full_host.w1_scales[e * n_sc..(e + 1) * n_sc],
                &full_host.w1_su[e * d..(e + 1) * d], &full_host.w1_sv[e * inter..(e + 1) * inter],
                &tables.lut_f32, full_host.w1_rx2[e] as u32, inter, d, xr,
            );
            let u = tfq5_gemv_cpu_f32(
                &full_host.w3_w[w3_o..w3_e], &full_host.w3_scales[e * n_sc..(e + 1) * n_sc],
                &full_host.w3_su[e * d..(e + 1) * d], &full_host.w3_sv[e * inter..(e + 1) * inter],
                &tables.lut_f32, full_host.w3_rx2[e] as u32, inter, d, xr,
            );
            let mid: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| situ_pair_f32(gv, uv, 4.0, 25.0)).collect();
            let y = tfq5_gemv_cpu_f32(
                &full_host.w2_w[w2_o..w2_e], &full_host.w2_scales[e * n_sc..(e + 1) * n_sc],
                &full_host.w2_su[e * inter..(e + 1) * inter], &full_host.w2_sv[e * d..(e + 1) * d],
                &tables.lut_f32, full_host.w2_rx2[e] as u32, d, inter, &mid,
            );
            for j in 0..d { acc[j] += (y[j] * rw) as f64; }
        }
        for j in 0..d { cpu_ref[t * d + j] = acc[j] as f32; }
    }

    let d_x = dev.htod_sync_copy(&x_host).unwrap();
    dev.htod_sync_copy_into(&xh_host, &mut sc.xh).unwrap();
    dev.htod_sync_copy_into(&ids_host, &mut sc.ids).unwrap();
    dev.htod_sync_copy_into(&wts_host, &mut sc.wts).unwrap();
    let d_out = dev.alloc_zeros::<f32>(max_m * d).unwrap();

    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    };

    // 6a. Decode m=1 (FP16 TC)
    moe::experts_tfq5(&dev, &lay_full, &sc, dptr(&d_x, 0), dptr(&d_out, 0), 1).unwrap();
    dev.synchronize().unwrap();
    let out_m1 = dev.dtoh_sync_copy(&d_out).unwrap();
    let e_m1 = rel_l2(&out_m1[..d], &cpu_ref[..d]);
    let c_m1 = cos_sim(&out_m1[..d], &cpu_ref[..d]);
    assert!(e_m1 < 2e-3 && c_m1 > 0.99999, "TFQ5 GPU decode m=1 rel_l2={e_m1:.3e} cos={c_m1:.6}");

    // 6b. Verify m=8 (FP16 TC) + strict bitwise batch invariance on row 0 vs m=1
    moe::experts_tfq5(&dev, &lay_full, &sc, dptr(&d_x, 0), dptr(&d_out, 0), 8).unwrap();
    dev.synchronize().unwrap();
    let out_m8 = dev.dtoh_sync_copy(&d_out).unwrap();
    let mut e_m8 = 0.0f64;
    let mut c_m8 = 1.0f64;
    for t in 0..8 {
        e_m8 = e_m8.max(rel_l2(&out_m8[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
        c_m8 = c_m8.min(cos_sim(&out_m8[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
    }
    assert!(e_m8 < 2e-3 && c_m8 > 0.99999, "TFQ5 GPU verify m=8 rel_l2={e_m8:.3e} cos={c_m8:.6}");
    for j in 0..d {
        assert_eq!(out_m8[j].to_bits(), out_m1[j].to_bits(), "row0 batch invariance failed at j={j}");
    }

    // 6c. Prefill m=64 (FP8 TC super-batched Q15.16, f32 input; exercises BOTH narrow<=16 & wide>=17!)
    moe::experts_tfq5(&dev, &lay_full, &sc, dptr(&d_x, 0), dptr(&d_out, 0), 64).unwrap();
    dev.synchronize().unwrap();
    let out_m64 = dev.dtoh_sync_copy(&d_out).unwrap();
    let mut e_m64 = 0.0f64;
    let mut c_m64 = 1.0f64;
    for t in 0..64 {
        e_m64 = e_m64.max(rel_l2(&out_m64[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
        c_m64 = c_m64.min(cos_sim(&out_m64[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
    }
    assert!(e_m64 < 9e-2 && c_m64 > 0.997, "TFQ5 GPU prefill m=64 (f32) rel_l2={e_m64:.3e} cos={c_m64:.6}");

    // 6d. SP Prefill m=64 (FP8 TC super-batched Q15.16, f16 xh input via forward_routed; verifies self-zeroing + bit-exactness vs f32 of exact f16 values!)
    moe::forward_routed(&dev, &lay_full, &sc, dptr(&d_out, 0), 64).unwrap();
    dev.synchronize().unwrap();
    let out_sp = dev.dtoh_sync_copy(&d_out).unwrap();
    let mut e_sp = 0.0f64;
    let mut c_sp = 1.0f64;
    for t in 0..64 {
        e_sp = e_sp.max(rel_l2(&out_sp[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
        c_sp = c_sp.min(cos_sim(&out_sp[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
    }
    assert!(e_sp < 9e-2 && c_sp > 0.997, "TFQ5 GPU SP prefill m=64 (f16) rel_l2={e_sp:.3e} cos={c_sp:.6}");
    let x_f16_exact_f32: Vec<f32> = xh_host.iter().map(|&h| crate::ergo::tfq5::f16_to_f32(h)).collect();
    let d_x_f16_f32 = dev.htod_sync_copy(&x_f16_exact_f32).unwrap();
    moe::experts_tfq5(&dev, &lay_full, &sc, dptr(&d_x_f16_f32, 0), dptr(&d_out, 0), 64).unwrap();
    dev.synchronize().unwrap();
    let out_sp_ref = dev.dtoh_sync_copy(&d_out).unwrap();
    for i in 0..64 * d {
        assert_eq!(out_sp[i].to_bits(), out_sp_ref[i].to_bits(), "SP f16 vs f32(f16) bit mismatch at {i}");
    }

    // 6e. TP=2 inner-TP shipped shards partial-sum parity across m=1, m=8, m=64!
    let mut tp2_sum_1 = vec![0.0f32; d];
    let mut tp2_sum_8 = vec![0.0f32; 8 * d];
    let mut tp2_sum_64 = vec![0.0f32; 64 * d];
    for (rdir, c0, c1) in &tp2_dirs {
        let rpack = Inkling2Pack::open(rdir).unwrap();
        let rk = Rank::for_pack(0, 2, &pack.cfg, false, true).unwrap();
        let lay_r = MoeLayerDev::load_tfq5(&dev, &rpack, 0, *c0, *c1, Some(luts.clone())).unwrap();
        let mut sc_r = MoeScratch::new_for_pack(&dev, &pack.cfg, &rk, max_m, false, true).unwrap();
        dev.htod_sync_copy_into(&ids_host, &mut sc_r.ids).unwrap();
        dev.htod_sync_copy_into(&wts_host, &mut sc_r.wts).unwrap();
        let d_out_r = dev.alloc_zeros::<f32>(max_m * d).unwrap();

        moe::experts_tfq5(&dev, &lay_r, &sc_r, dptr(&d_x, 0), dptr(&d_out_r, 0), 1).unwrap();
        dev.synchronize().unwrap();
        let o1 = dev.dtoh_sync_copy(&d_out_r).unwrap();
        for i in 0..d { tp2_sum_1[i] += o1[i]; }

        moe::experts_tfq5(&dev, &lay_r, &sc_r, dptr(&d_x, 0), dptr(&d_out_r, 0), 8).unwrap();
        dev.synchronize().unwrap();
        let o8 = dev.dtoh_sync_copy(&d_out_r).unwrap();
        for i in 0..8 * d { tp2_sum_8[i] += o8[i]; }

        moe::experts_tfq5(&dev, &lay_r, &sc_r, dptr(&d_x, 0), dptr(&d_out_r, 0), 64).unwrap();
        dev.synchronize().unwrap();
        let o64 = dev.dtoh_sync_copy(&d_out_r).unwrap();
        for i in 0..64 * d { tp2_sum_64[i] += o64[i]; }

        let _ = std::fs::remove_dir_all(rdir);
    }
    let e_tp2_1 = rel_l2(&tp2_sum_1, &cpu_ref[..d]);
    assert!(e_tp2_1 < 2e-3, "TP=2 m=1 partial-sum rel_l2={e_tp2_1:.3e} >= 2e-3");
    let mut e_tp2_8 = 0.0f64;
    for t in 0..8 {
        e_tp2_8 = e_tp2_8.max(rel_l2(&tp2_sum_8[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
    }
    assert!(e_tp2_8 < 2e-3, "TP=2 m=8 partial-sum rel_l2={e_tp2_8:.3e} >= 2e-3");
    let mut e_tp2_64 = 0.0f64;
    let mut c_tp2_64 = 1.0f64;
    for t in 0..64 {
        e_tp2_64 = e_tp2_64.max(rel_l2(&tp2_sum_64[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
        c_tp2_64 = c_tp2_64.min(cos_sim(&tp2_sum_64[t * d..(t + 1) * d], &cpu_ref[t * d..(t + 1) * d]));
    }
    assert!(e_tp2_64 < 9e-2 && c_tp2_64 > 0.997, "TP=2 m=64 partial-sum rel_l2={e_tp2_64:.3e} cos={c_tp2_64:.6}");
    println!(
        "INK2_TFQ5_SYNTH_OK m1={e_m1:.2e}(cos={c_m1:.6}) m8={e_m8:.2e}(bit-inv=PASS) m64_f32={e_m64:.2e}(cos={c_m64:.5}) m64_sp_f16={e_sp:.2e}(cos={c_sp:.5}) tp2_m1={e_tp2_1:.2e} tp2_m8={e_tp2_8:.2e} tp2_m64={e_tp2_64:.2e}(cos={c_tp2_64:.5})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
