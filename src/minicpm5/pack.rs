//! `minicpm5::pack` — Weight packers (`FP8 E4M3` B32 W8A16, exact `BF16` B32, lossless `BF12` B32,
//! `4/6-MSE NVFP4` B32) + exact CPU verification GEMVs + deterministic synthetic `MiniCPM5`
//! (`Asym-TFQ5` & `RawBf16`) and `DWarp-v1` checkpoint generators (`--minicpm5-gen-synth`).

use super::config::{bf16_to_f32, f32_to_bf16_rne, MiniCpm5Config, MiniCpm5DwarpConfig};
use super::tfq5::{write_synthetic_tfq5_layer, PwV5Tables};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

#[inline]
pub fn e4m3_to_f32(c: u8) -> f32 {
    crate::ergo::pack::e4m3_to_f32(c)
}

#[inline]
pub fn f32_to_e4m3(v: f32) -> u8 {
    crate::ergo::pack::f32_to_e4m3(v)
}

#[inline]
pub fn e2m1_to_f32(c: u8) -> f32 {
    crate::ergo::pack::e2m1_to_f32(c)
}

/// Exact B32 fragment-native BF16 weight layout (`mc5_bf16_dec_ks*` / `mc5_bf16_wide`).
/// `[ntiles][k/32][2][32][8]` u16 = `1 KB` per `16×32` tile.
pub fn b32_pack_bf16(bits: &[u16], n: usize, k: usize) -> (Vec<u16>, usize) {
    crate::ergo::pack::b32_pack_bf16(bits, n, k)
}

/// Per-row FP8 E4M3 B32 W8A16 quantizer & coalesced packer matching `mc5_fp8_b32_*` bit-for-bit!
/// Layout: `[ntiles][k/32][32 lanes][16 bytes = {row_a[0..8], row_b[0..8]}]` (`512 B` per `16×32` tile)
/// + `row_scale[ntiles * 16]` FP32 (`max(|W[r, :]|) / 448.0`).
pub fn quantize_fp8_b32(bits: &[u16], n: usize, k: usize) -> (Vec<u8>, Vec<f32>, usize) {
    assert_eq!(bits.len(), n * k, "quantize_fp8_b32: len {} != {n}*{k}", bits.len());
    assert!(k % 32 == 0, "quantize_fp8_b32: k={k} not multiple of 32");
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut row_scale = vec![0.0f32; ntiles * 16];
    let mut q_rm = vec![0u8; n * k];

    // Fast LUT for E4M3 RNE quantization (127 non-negative codes)
    let mut e4m3_tab = [0.0f32; 127];
    for (c, slot) in e4m3_tab.iter_mut().enumerate() {
        *slot = e4m3_to_f32(c as u8);
    }
    #[inline]
    fn fast_e4m3(v: f32, tab: &[f32; 127]) -> u8 {
        let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
        let a = v.abs().min(448.0f32);
        if a == 0.0 || a.is_nan() {
            return sign;
        }
        let mut lo = 0usize;
        let mut hi = 126usize;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if tab[mid] < a { lo = mid + 1; } else { hi = mid; }
        }
        if lo == 0 {
            return sign;
        }
        let e_lo = (a - tab[lo - 1]).abs();
        let e_hi = (tab[lo] - a).abs();
        let code = if e_lo < e_hi || (e_lo == e_hi && ((lo - 1) & 1) == 0) {
            (lo - 1) as u8
        } else {
            lo as u8
        };
        sign | code
    }

    let n_threads = if n >= 256 { 8usize } else { 1usize };
    let r_chunk = n.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut q_rem = q_rm.as_mut_slice();
        let mut sc_rem = row_scale.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * r_chunk;
            if r0 >= n { break; }
            let rn = (n - r0).min(r_chunk);
            let (q_cur, q_next) = q_rem.split_at_mut(rn * k);
            let (sc_cur, sc_next) = sc_rem.split_at_mut(rn);
            q_rem = q_next;
            sc_rem = sc_next;
            let tab_ref = &e4m3_tab;
            s.spawn(move || {
                for lr in 0..rn {
                    let row = &bits[(r0 + lr) * k..(r0 + lr + 1) * k];
                    let mut amax = 0.0f32;
                    for &b in row {
                        amax = amax.max(bf16_to_f32(b).abs());
                    }
                    let sc = (amax / 448.0f32).max(1e-12f32);
                    sc_cur[lr] = sc;
                    let inv_sc = 1.0f32 / sc;
                    let dst = &mut q_cur[lr * k..(lr + 1) * k];
                    for c in 0..k {
                        dst[c] = fast_e4m3(bf16_to_f32(row[c]) * inv_sc, tab_ref);
                    }
                }
            });
        }
    });

    // Coalesced B32 repack: 512 B per (tile, g) block
    let mut w8 = vec![0u8; ntiles * g_cnt * 512];
    let t_chunk = ntiles.div_ceil(n_threads);
    let q_slice = q_rm.as_slice();
    std::thread::scope(|s| {
        let mut w_rem = w8.as_mut_slice();
        for ti in 0..n_threads {
            let t0 = ti * t_chunk;
            if t0 >= ntiles { break; }
            let tn = (ntiles - t0).min(t_chunk);
            let (w_cur, w_next) = w_rem.split_at_mut(tn * g_cnt * 512);
            w_rem = w_next;
            s.spawn(move || {
                for lt in 0..tn {
                    let t = t0 + lt;
                    let tile_dst = &mut w_cur[lt * g_cnt * 512..(lt + 1) * g_cnt * 512];
                    for g in 0..g_cnt {
                        let gbase = g * 512;
                        for lane in 0..32usize {
                            let (gid, tig) = (lane >> 2, lane & 3);
                            let row_a = t * 16 + gid;
                            let row_b = row_a + 8;
                            let k_off = g * 32 + tig * 8;
                            let dst = gbase + lane * 16;
                            if row_a < n {
                                tile_dst[dst..dst + 8].copy_from_slice(&q_slice[row_a * k + k_off..row_a * k + k_off + 8]);
                            }
                            if row_b < n {
                                tile_dst[dst + 8..dst + 16].copy_from_slice(&q_slice[row_b * k + k_off..row_b * k + k_off + 8]);
                            }
                        }
                    }
                }
            });
        }
    });
    (w8, row_scale, ntiles)
}

/// Exact CPU reference GEMV for `quantize_fp8_b32` (bit-exact match to `mc5_fp8_b32_*`!).
pub fn fp8_b32_gemv_f32(w8: &[u8], row_scale: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), k);
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut y = vec![0.0f32; n];
    for t in 0..ntiles {
        for g in 0..g_cnt {
            let gbase = (t * g_cnt + g) * 512;
            for lane in 0..32usize {
                let (gid, tig) = (lane >> 2, lane & 3);
                let row_a = t * 16 + gid;
                let row_b = row_a + 8;
                let k_off = g * 32 + tig * 8;
                let src = gbase + lane * 16;
                if row_a < n {
                    let mut s = 0.0f32;
                    for j in 0..8 {
                        s += e4m3_to_f32(w8[src + j]) * x[k_off + j];
                    }
                    y[row_a] += s;
                }
                if row_b < n {
                    let mut s = 0.0f32;
                    for j in 0..8 {
                        s += e4m3_to_f32(w8[src + 8 + j]) * x[k_off + j];
                    }
                    y[row_b] += s;
                }
            }
        }
    }
    for r in 0..n {
        y[r] *= row_scale[r];
    }
    y
}

/// 4/6-MSE NVFP4 per-row quantizer + coalesced B32 packer (`288 B` per `16×32` tile + `gs[ntiles*16]`),
/// matching `mc5_nvfp4_b32_*` bit-for-bit!
pub fn quantize_nvfp4_b32(bits: &[u16], n: usize, k: usize, threads: usize) -> (Vec<u8>, Vec<f32>, usize) {
    let wf: Vec<f32> = bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let (codes, scales, gs) = crate::ergo::pack::quantize_nvfp4_46mse_per_row(&wf, n, k, threads);
    let (packed, ntiles) = crate::ergo::pack::b32_pack_nvfp4(&codes, &scales, n, k);
    (packed, gs, ntiles)
}

/// Exact CPU reference GEMV for `quantize_nvfp4_b32` (matches `mc5_nvfp4_b32_*`!).
pub fn nvfp4_b32_gemv_f32(w4: &[u8], gs: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), k);
    let ntiles = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut y = vec![0.0f32; n];
    for t in 0..ntiles {
        for g in 0..g_cnt {
            let gbase = (t * g_cnt + g) * 288;
            for lane in 0..32usize {
                let (gid, tig) = (lane >> 2, lane & 3);
                let row_a = t * 16 + gid;
                let row_b = row_a + 8;
                let k_off = g * 32 + tig * 8;
                let s_off = gbase + 256 + (gid * 2 + (tig >> 1)) * 2;
                let sc_a = e4m3_to_f32(w4[s_off] & 0x7F);
                let sc_b = e4m3_to_f32(w4[s_off + 1] & 0x7F);
                let src = gbase + lane * 8;
                if row_a < n {
                    let mut s = 0.0f32;
                    for jb in 0..4 {
                        let byte = w4[src + jb];
                        s += e2m1_to_f32(byte & 0xF) * sc_a * x[k_off + 2 * jb];
                        s += e2m1_to_f32(byte >> 4) * sc_a * x[k_off + 2 * jb + 1];
                    }
                    y[row_a] += s;
                }
                if row_b < n {
                    let mut s = 0.0f32;
                    for jb in 0..4 {
                        let byte = w4[src + 4 + jb];
                        s += e2m1_to_f32(byte & 0xF) * sc_b * x[k_off + 2 * jb];
                        s += e2m1_to_f32(byte >> 4) * sc_b * x[k_off + 2 * jb + 1];
                    }
                    y[row_b] += s;
                }
            }
        }
    }
    for r in 0..n {
        y[r] *= gs[r];
    }
    y
}

// ---- Deterministic Synthetic Safetensors Writers ----------------------------

struct StTensor {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors_file(path: &Path, tensors: &BTreeMap<String, StTensor>) -> Result<()> {
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (name, t) in tensors {
        let end = off + t.bytes.len();
        hdr.insert(
            name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [off, end],
            }),
        );
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut f = File::create(path)?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for t in tensors.values() {
        f.write_all(&t.bytes)?;
    }
    Ok(())
}

fn synth_bf16_bytes(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as f32) / (u32::MAX as f32 * 0.5)) - 1.0;
        out.extend_from_slice(&f32_to_bf16_rne(u * scale).to_le_bytes());
    }
    out
}

fn synth_ones_bf16_bytes(n: usize) -> Vec<u8> {
    let one = f32_to_bf16_rne(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(&one);
    }
    out
}

fn synth_f32_bytes(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as f32) / (u32::MAX as f32 * 0.5)) - 1.0;
        out.extend_from_slice(&(u * scale).to_le_bytes());
    }
    out
}

/// Write a complete synthetic `MiniCPM5-15B-A2.5B` checkpoint (`tfq5 = true` writes `Asym-TFQ5`
/// with `pw_v5_tables.bin` + `moe_L*.tffp5` + `nonmoe-00001-of-00001.safetensors`; `tfq5 = false`
/// writes raw BF16 safetensors including all `experts.{e}.{gate,up,down}_proj`).
pub fn write_synthetic_minicpm5(
    dir: &Path,
    cfg: &MiniCpm5Config,
    tfq5: bool,
    mut seed: u64,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let cfg_json = serde_json::to_string_pretty(cfg)?;
    fs::write(dir.join("config.json"), cfg_json)?;

    let h = cfg.hidden_size;
    let q_out = cfg.q_proj_out_dim();
    let kv_out = cfg.kv_proj_out_dim();
    let a_out = cfg.attn_out_dim();
    let inter = cfg.intermediate_size;
    let moe_ni = cfg.moe_intermediate_size;
    let e_cnt = cfg.n_routed_experts;
    let v = cfg.vocab_size;

    let mut tensors = BTreeMap::new();
    let mut f32_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add_bf16 = |name: String, shape: Vec<usize>, bytes: Vec<u8>| {
        tensors.insert(name, StTensor { dtype: "BF16", shape, bytes });
    };

    add_bf16("model.embed_tokens.weight".into(), vec![v, h], synth_bf16_bytes(&mut seed, v * h, 0.05));
    add_bf16("model.norm.weight".into(), vec![h], synth_ones_bf16_bytes(h));
    add_bf16("lm_head.weight".into(), vec![v, h], synth_bf16_bytes(&mut seed, v * h, 0.05));

    if tfq5 {
        PwV5Tables::synthetic().write(&dir.join("pw_v5_tables.bin"))?;
    }

    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        add_bf16(format!("{p}.input_layernorm.weight"), vec![h], synth_ones_bf16_bytes(h));
        add_bf16(format!("{p}.post_attention_layernorm.weight"), vec![h], synth_ones_bf16_bytes(h));
        add_bf16(format!("{p}.self_attn.q_proj.weight"), vec![q_out, h], synth_bf16_bytes(&mut seed, q_out * h, 0.04));
        add_bf16(format!("{p}.self_attn.k_proj.weight"), vec![kv_out, h], synth_bf16_bytes(&mut seed, kv_out * h, 0.04));
        add_bf16(format!("{p}.self_attn.v_proj.weight"), vec![kv_out, h], synth_bf16_bytes(&mut seed, kv_out * h, 0.04));
        add_bf16(format!("{p}.self_attn.o_proj.weight"), vec![h, a_out], synth_bf16_bytes(&mut seed, h * a_out, 0.04));

        if !cfg.is_moe_layer(l) {
            add_bf16(format!("{p}.mlp.gate_proj.weight"), vec![inter, h], synth_bf16_bytes(&mut seed, inter * h, 0.04));
            add_bf16(format!("{p}.mlp.up_proj.weight"), vec![inter, h], synth_bf16_bytes(&mut seed, inter * h, 0.04));
            add_bf16(format!("{p}.mlp.down_proj.weight"), vec![h, inter], synth_bf16_bytes(&mut seed, h * inter, 0.04));
        } else {
            add_bf16(format!("{p}.mlp.gate.weight"), vec![e_cnt, h], synth_bf16_bytes(&mut seed, e_cnt * h, 0.08));
            f32_tensors.push((
                format!("{p}.mlp.gate.e_score_correction_bias"),
                vec![e_cnt],
                synth_f32_bytes(&mut seed, e_cnt, 0.02),
            ));
            add_bf16(format!("{p}.mlp.shared_experts.gate_proj.weight"), vec![moe_ni, h], synth_bf16_bytes(&mut seed, moe_ni * h, 0.04));
            add_bf16(format!("{p}.mlp.shared_experts.up_proj.weight"), vec![moe_ni, h], synth_bf16_bytes(&mut seed, moe_ni * h, 0.04));
            add_bf16(format!("{p}.mlp.shared_experts.down_proj.weight"), vec![h, moe_ni], synth_bf16_bytes(&mut seed, h * moe_ni, 0.04));

            if tfq5 {
                write_synthetic_tfq5_layer(&dir.join(format!("moe_L{l:02}.tffp5")), cfg, l, seed)?;
                seed = seed.wrapping_add(0x1337_CAFE);
            } else {
                for e in 0..e_cnt {
                    add_bf16(format!("{p}.mlp.experts.{e}.gate_proj.weight"), vec![moe_ni, h], synth_bf16_bytes(&mut seed, moe_ni * h, 0.03));
                    add_bf16(format!("{p}.mlp.experts.{e}.up_proj.weight"), vec![moe_ni, h], synth_bf16_bytes(&mut seed, moe_ni * h, 0.03));
                    add_bf16(format!("{p}.mlp.experts.{e}.down_proj.weight"), vec![h, moe_ni], synth_bf16_bytes(&mut seed, h * moe_ni, 0.03));
                }
            }
        }
    }

    drop(add_bf16);
    for (name, shape, bytes) in f32_tensors {
        tensors.insert(name, StTensor { dtype: "F32", shape, bytes });
    }

    let shard_name = if tfq5 { "nonmoe-00001-of-00001.safetensors" } else { "model.safetensors" };
    write_safetensors_file(&dir.join(shard_name), &tensors)?;
    if tfq5 {
        let mut wmap = serde_json::Map::new();
        for name in tensors.keys() {
            wmap.insert(name.clone(), serde_json::Value::String(shard_name.to_string()));
        }
        let idx = serde_json::json!({ "metadata": {}, "weight_map": wmap });
        fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&idx)?)?;
    }
    Ok(())
}

/// Write a complete synthetic 74-tensor `MiniCPM5-DWarp-v1` checkpoint (all 13 DWarp-v1 params populated!).
pub fn write_synthetic_minicpm5_dwarp(
    dir: &Path,
    cfg: &MiniCpm5DwarpConfig,
    mut seed: u64,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg)?)?;

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.num_attention_heads * cfg.head_dim;
    let kvd = cfg.num_key_value_heads * cfg.head_dim;
    let hd = cfg.head_dim;
    let v = cfg.vocab_size;
    let r = cfg.markov_rank;
    let sd = cfg.samp_dim;
    ensure!(cfg.target_layer_ids.len() == 5, "DWarp-v1 expects 5 taps");

    let mut tensors = BTreeMap::new();
    let mut add = |name: String, shape: Vec<usize>, bytes: Vec<u8>| {
        tensors.insert(name, StTensor { dtype: "BF16", shape, bytes });
    };

    add("fc.weight".into(), vec![h, 5 * h], synth_bf16_bytes(&mut seed, h * 5 * h, 0.03));
    add("hidden_norm.weight".into(), vec![h], synth_ones_bf16_bytes(h));
    add("norm.weight".into(), vec![h], synth_ones_bf16_bytes(h));
    add("markov_head.markov_w1.weight".into(), vec![v, r], synth_bf16_bytes(&mut seed, v * r, 0.04));
    add("markov_head.markov_w2.weight".into(), vec![v, r], synth_bf16_bytes(&mut seed, v * r, 0.04));
    add("confidence_head.proj.weight".into(), vec![1, h + r], synth_bf16_bytes(&mut seed, h + r, 0.04));
    add("confidence_head.proj.bias".into(), vec![1], synth_bf16_bytes(&mut seed, 1, 0.1));

    // DWarp-v1 extensions
    add("slot_pos_embed".into(), vec![16, h], synth_bf16_bytes(&mut seed, 16 * h, 0.02));
    add("edit_gate".into(), vec![h], synth_bf16_bytes(&mut seed, h, 0.05));
    add("edit_proj.weight".into(), vec![h, h], synth_bf16_bytes(&mut seed, h * h, 0.03));
    add("commit_embed".into(), vec![h], synth_bf16_bytes(&mut seed, h, 0.02));
    add("samp_fc1.weight".into(), vec![sd, 4], synth_bf16_bytes(&mut seed, sd * 4, 0.05));
    add("samp_fc1.bias".into(), vec![sd], synth_bf16_bytes(&mut seed, sd, 0.01));
    add("samp_fc2.weight".into(), vec![sd, sd], synth_bf16_bytes(&mut seed, sd * sd, 0.05));
    add("samp_fc2.bias".into(), vec![sd], synth_bf16_bytes(&mut seed, sd, 0.01));
    add("samp_to_h.weight".into(), vec![h, sd], synth_bf16_bytes(&mut seed, h * sd, 0.02));
    add("delta_down.weight".into(), vec![r, h], synth_bf16_bytes(&mut seed, r * h, 0.02));
    add("pair_gate.weight".into(), vec![1, h], synth_bf16_bytes(&mut seed, h, 0.02));
    add("pair_gate.bias".into(), vec![1], synth_bf16_bytes(&mut seed, 1, 0.05));

    for i in 0..cfg.num_hidden_layers {
        let p = format!("layers.{i}");
        add(format!("{p}.input_layernorm.weight"), vec![h], synth_ones_bf16_bytes(h));
        add(format!("{p}.post_attention_layernorm.weight"), vec![h], synth_ones_bf16_bytes(h));
        add(format!("{p}.self_attn.q_proj.weight"), vec![qd, h], synth_bf16_bytes(&mut seed, qd * h, 0.04));
        add(format!("{p}.self_attn.k_proj.weight"), vec![kvd, h], synth_bf16_bytes(&mut seed, kvd * h, 0.04));
        add(format!("{p}.self_attn.v_proj.weight"), vec![kvd, h], synth_bf16_bytes(&mut seed, kvd * h, 0.04));
        add(format!("{p}.self_attn.o_proj.weight"), vec![h, qd], synth_bf16_bytes(&mut seed, h * qd, 0.04));
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], synth_ones_bf16_bytes(hd));
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], synth_ones_bf16_bytes(hd));
        add(format!("{p}.mlp.gate_proj.weight"), vec![inter, h], synth_bf16_bytes(&mut seed, inter * h, 0.04));
        add(format!("{p}.mlp.up_proj.weight"), vec![inter, h], synth_bf16_bytes(&mut seed, inter * h, 0.04));
        add(format!("{p}.mlp.down_proj.weight"), vec![h, inter], synth_bf16_bytes(&mut seed, h * inter, 0.04));
    }

    write_safetensors_file(&dir.join("model.safetensors"), &tensors)?;
    Ok(())
}
