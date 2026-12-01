//! `gemma4::tp::ship` — Per-rank EXL3 shard planner (`ShardFormat::Gemma4`) for Velo-Fabric
//! `TP2 / TP3 / TP4 / TP6 / TP8` RoCEv2 shard shipping.
//!
//! Produces per-layer safetensors segments (`seg/L00.safetensors` .. `seg/L59.safetensors`) and
//! `seg/global.safetensors` with pre-sliced EXL3 `trellis` / `suh` / `svh` tensors matching
//! `Rank::new(rank, world, &cfg.text)` byte-for-byte. Vision tower tensors stay head-only (rank 0),
//! shrinking peer downloads on TP8 from ~22.7 GB to ~5.6 GB!

use super::shard::{Rank, SUPPORTED_WORLDS};
use crate::gemma4::config::{Gemma4Config, LayerType};
use crate::gemma4::pack::Gemma4Pack;
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub fn applies(dir: &Path, world: usize) -> bool {
    if world < 2 || !SUPPORTED_WORLDS.contains(&world) {
        return false;
    }
    if !Gemma4Config::is_gemma4_dir(dir) {
        return false;
    }
    let Ok(cfg) = Gemma4Config::load(dir) else { return false };
    Rank::new(0, world, &cfg.text).is_ok()
}

/// Slice specification for one EXL3 linear prefix (`Out` = output column slice, `In` = input row slice).
#[derive(Clone, Copy)]
enum Cut {
    Whole,
    Out(usize, usize),
    In(usize, usize),
}

fn classify_tensor(name: &str, rank: &Rank, cfg: &Gemma4Config) -> Option<(String, Cut)> {
    // Vision tower & embed_vision run head-only (skip on peer ranks 1..W)
    if name.contains("vision_tower") || name.contains("embed_vision") {
        return if rank.rank == 0 { Some(("seg/vision.safetensors".into(), Cut::Whole)) } else { None };
    }
    if name.starts_with("lm_head.") {
        return Some(("seg/global.safetensors".into(), Cut::Out(rank.v0, rank.v0 + rank.vn)));
    }
    // Check decoder layers: `model.language_model.layers.{L}.*` or `model.layers.{L}.*`
    let after = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."));
    if let Some(rest) = after {
        if let Some((l_str, sub)) = rest.split_once('.') {
            if let Ok(l) = l_str.parse::<usize>() {
                if l < cfg.text.num_hidden_layers {
                    let seg = format!("seg/L{l:02}.safetensors");
                    if let Some(exp_rest) = sub.strip_prefix("experts.") {
                        if let Some((e_str, _)) = exp_rest.split_once('.') {
                            if let Ok(e) = e_str.parse::<usize>() {
                                return if e >= rank.e0 && e < rank.e1 {
                                    Some((seg, Cut::Whole))
                                } else {
                                    None
                                };
                            }
                        }
                    }
                    let lt: LayerType = cfg.text.layer_type(l);
                    let hs = rank.heads_for(lt);
                    let cut = if sub.starts_with("self_attn.q_proj.") {
                        Cut::Out(hs.q_col_start(), hs.q_col_start() + hs.q_dim())
                    } else if sub.starts_with("self_attn.k_proj.") || sub.starts_with("self_attn.v_proj.") {
                        Cut::Out(hs.kv_col_start(), hs.kv_col_start() + hs.kv_dim())
                    } else if sub.starts_with("self_attn.o_proj.") {
                        Cut::In(hs.q_col_start(), hs.q_col_start() + hs.q_dim())
                    } else if sub.starts_with("mlp.gate_proj.") || sub.starts_with("mlp.up_proj.") {
                        Cut::Out(rank.c0, rank.c1)
                    } else if sub.starts_with("mlp.down_proj.") {
                        Cut::In(rank.c0, rank.c1)
                    } else {
                        Cut::Whole
                    };
                    return Some((seg, cut));
                }
            }
        }
    }
    Some(("seg/global.safetensors".into(), Cut::Whole))
}

fn dtype_elem_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("gemma4 ship: unsupported dtype {other} for 2D slicing"),
    }
}

fn make_piece(name: &str, t: &crate::gemma4::pack::StTensor, src: &Path, cut: Cut) -> Result<Piece> {
    let whole = || Piece {
        name: name.to_string(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        src: src.to_path_buf(),
        off: t.data_offset,
        len: t.byte_len,
        rows: 1,
        stride: 0,
    };
    match cut {
        Cut::Whole => Ok(whole()),
        Cut::Out(n_lo, n_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt, nt_full, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (nb0, nnb) = (n_lo / 16, (n_hi - n_lo) / 16);
                ensure!(nb0 + nnb <= nt_full, "{name}: out slice {n_lo}..{n_hi} exceeds shape {:?}", t.shape);
                let row_len = nnb as u64 * tile_b;
                let stride = nt_full as u64 * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![kt, nnb, dim2],
                    src: src.to_path_buf(),
                    off: t.data_offset + nb0 as u64 * tile_b,
                    len: kt as u64 * row_len,
                    rows: kt as u64,
                    stride,
                })
            } else if name.ends_with(".svh") && t.shape.len() == 1 {
                ensure!(n_hi <= t.shape[0], "{name}: svh slice {n_lo}..{n_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_hi - n_lo],
                    src: src.to_path_buf(),
                    off: t.data_offset + (n_lo * 2) as u64,
                    len: ((n_hi - n_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2
                && (name.ends_with(".weight_packed")
                    || name.ends_with(".weight_scale")
                    || name.ends_with(".weight"))
            {
                // Row-major [N, cols]: Out slice [n_lo..n_hi] is a contiguous run of rows!
                let (n_full, cols) = (t.shape[0], t.shape[1]);
                ensure!(n_hi <= n_full, "{name}: out slice {n_lo}..{n_hi} > {n_full}");
                let eb = dtype_elem_bytes(&t.dtype)? as u64;
                let row_b = cols as u64 * eb;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_hi - n_lo, cols],
                    src: src.to_path_buf(),
                    off: t.data_offset + n_lo as u64 * row_b,
                    len: (n_hi - n_lo) as u64 * row_b,
                    rows: 1,
                    stride: 0,
                })
            } else {
                // `.suh`, `.mul1`, `.weight_global_scale`, `.weight_scale_2`, `.input_*scale`
                Ok(whole())
            }
        }
        Cut::In(k_lo, k_hi) => {
            if name.ends_with(".trellis") && t.shape.len() == 3 {
                let (kt_full, nt, dim2) = (t.shape[0], t.shape[1], t.shape[2]);
                let tile_b = (dim2 * 2) as u64;
                let (kb0, nkb) = (k_lo / 16, (k_hi - k_lo) / 16);
                ensure!(kb0 + nkb <= kt_full, "{name}: in slice {k_lo}..{k_hi} exceeds shape {:?}", t.shape);
                let k_row_b = nt as u64 * tile_b;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![nkb, nt, dim2],
                    src: src.to_path_buf(),
                    off: t.data_offset + kb0 as u64 * k_row_b,
                    len: nkb as u64 * k_row_b,
                    rows: 1,
                    stride: 0,
                })
            } else if name.ends_with(".suh") && t.shape.len() == 1 {
                ensure!(k_hi <= t.shape[0], "{name}: suh slice {k_lo}..{k_hi} > {}", t.shape[0]);
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![k_hi - k_lo],
                    src: src.to_path_buf(),
                    off: t.data_offset + (k_lo * 2) as u64,
                    len: ((k_hi - k_lo) * 2) as u64,
                    rows: 1,
                    stride: 0,
                })
            } else if t.shape.len() == 2
                && (name.ends_with(".weight_packed")
                    || name.ends_with(".weight_scale")
                    || name.ends_with(".weight"))
            {
                // Row-major [N, cols]: In slice [k_lo..k_hi] is a strided column slice!
                // - `.weight_packed` / U8 `.weight`: 2 elements per byte (divisor 2, eb = 1)
                // - `.weight_scale` (F8_E4M3): 16 elements per byte (divisor 16, eb = 1)
                // - Plain BF16/F16/F32 `.weight`: 1 element per entry (divisor 1, eb = 2 or 4)
                let (n_rows, cols_full) = (t.shape[0], t.shape[1]);
                let (k_div, eb) = if name.ends_with(".weight_scale") {
                    (16usize, 1usize)
                } else if name.ends_with(".weight_packed") || t.dtype == "U8" {
                    (2usize, 1usize)
                } else {
                    (1usize, dtype_elem_bytes(&t.dtype)?)
                };
                ensure!(
                    k_lo % k_div == 0 && k_hi % k_div == 0 && k_hi / k_div <= cols_full,
                    "{name}: in slice {k_lo}..{k_hi} (div {k_div}) incompatible with shape {:?}",
                    t.shape
                );
                let (c0, nc) = (k_lo / k_div, (k_hi - k_lo) / k_div);
                let stride = (cols_full * eb) as u64;
                let row_len = (nc * eb) as u64;
                Ok(Piece {
                    name: name.to_string(),
                    dtype: t.dtype.clone(),
                    shape: vec![n_rows, nc],
                    src: src.to_path_buf(),
                    off: t.data_offset + (c0 * eb) as u64,
                    len: n_rows as u64 * row_len,
                    rows: n_rows as u64,
                    stride,
                })
            } else {
                Ok(whole())
            }
        }
    }
}

/// Build `RankPlan` for rank `rank` of `world` for a Gemma 4 EXL3 pack.
pub fn plan_rank(dir: &Path, world: usize, rank: usize) -> Result<RankPlan> {
    if !SUPPORTED_WORLDS.contains(&world) || world < 2 || rank >= world {
        bail!("gemma4 shard plan: invalid rank {rank} of world {world}");
    }
    let pack = Gemma4Pack::open(dir)?;
    let r = Rank::new(rank, world, &pack.cfg.text)?;

    let mut by_seg: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut presliced: Vec<String> = Vec::new();

    let mut names: Vec<&String> = pack.tensors.keys().collect();
    names.sort();
    for name in names {
        let t = &pack.tensors[name];
        let Some((seg, cut)) = classify_tensor(name, &r, &pack.cfg) else { continue };
        let pc = make_piece(name, t, &t.file, cut)?;
        if !matches!(cut, Cut::Whole) && (pc.shape != t.shape) {
            presliced.push(name.clone());
        }
        weight_map.insert(name.clone(), seg.clone());
        by_seg.entry(seg).or_default().push(pc);
    }

    let mut files: Vec<PlanFile> = by_seg
        .into_iter()
        .map(|(logical, ps)| PlanFile { logical, src: PlanSrc::Segment(ps) })
        .collect();
    let total_size: u64 = files.iter().map(RankPlan::file_size).sum::<Result<u64>>()?;
    let index = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_size, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile { logical: "model.safetensors.index.json".into(), src: PlanSrc::Bytes(index) });

    for f in crate::cluster::PACK_READ_FILES {
        if f != "model.safetensors.index.json" && dir.join(f).is_file() {
            files.push(PlanFile { logical: f.to_string(), src: PlanSrc::Whole(dir.join(f)) });
        }
    }
    if dir.join("hf_quant_config.json").is_file()
        && !files.iter().any(|pf| pf.logical == "hf_quant_config.json")
    {
        files.push(PlanFile {
            logical: "hf_quant_config.json".into(),
            src: PlanSrc::Whole(dir.join("hf_quant_config.json")),
        });
    }
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Gemma4.name().into(),
        world,
        rank,
        deal: "tp".into(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile { logical: SHARD_FILE.into(), src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?) });
    files.sort_by(|a, b| a.logical.cmp(&b.logical));

    Ok(RankPlan { format: ShardFormat::Gemma4, world, rank, deal: "tp".into(), files, presliced })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard_plan::write_segment;

    #[test]
    fn gemma4_shard_plan_exl3_roundtrips_all_worlds_bit_exact() {
        let dir = std::env::temp_dir().join(format!("gemma4_ship_test_{}", std::process::id()));
        let out_dir = std::env::temp_dir().join(format!("gemma4_ship_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        // Tiny Gemma 4 config (1 sliding layer, 1 global layer, D=256, I=768 = 6*128 -> divides 1,2,3,4,6! Wait: 1536 = 12*128 divides 1,2,3,4,6,8? 24*128 = 3072 divides ALL 6!)
        let cfg = serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 256, "intermediate_size": 3072,
                "num_hidden_layers": 2, "num_attention_heads": 8,
                "num_key_value_heads": 8, "num_global_key_value_heads": 4,
                "head_dim": 128, "global_head_dim": 128,
                "vocab_size": 3072, "sliding_window": 128,
                "layer_types": ["sliding_attention", "full_attention"],
                "attention_k_eq_v": true
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        // Synthesize a real safetensors file with deterministic bytes for gate_proj (Out-cut) & down_proj (In-cut) & lm_head (Out-cut) & vision (rank 0 only)
        let mut raw = Vec::<u8>::new();
        let mut hdr = serde_json::Map::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
            let a = raw.len();
            raw.extend_from_slice(bytes);
            hdr.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [a, raw.len()]}));
        };
        // gate_proj: in=256 (16 tiles), out=3072 (192 tiles), K=4 (64 u16 = 128 B/tile)
        let gate_tr: Vec<u8> = (0..(16 * 192 * 128)).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        let gate_svh: Vec<u8> = (0..(3072 * 2)).map(|i| ((i * 5 + 3) & 0xff) as u8).collect();
        let gate_suh: Vec<u8> = (0..(256 * 2)).map(|i| ((i * 3 + 1) & 0xff) as u8).collect();
        add("model.language_model.layers.0.mlp.gate_proj.trellis", "I16", vec![16, 192, 64], &gate_tr);
        add("model.language_model.layers.0.mlp.gate_proj.svh", "F16", vec![3072], &gate_svh);
        add("model.language_model.layers.0.mlp.gate_proj.suh", "F16", vec![256], &gate_suh);
        // down_proj: in=3072 (192 tiles), out=256 (16 tiles), K=4 (128 B/tile)
        let down_tr: Vec<u8> = (0..(192 * 16 * 128)).map(|i| ((i * 17 + 11) & 0xff) as u8).collect();
        let down_suh: Vec<u8> = (0..(3072 * 2)).map(|i| ((i * 7 + 2) & 0xff) as u8).collect();
        add("model.language_model.layers.0.mlp.down_proj.trellis", "I16", vec![192, 16, 64], &down_tr);
        add("model.language_model.layers.0.mlp.down_proj.suh", "F16", vec![3072], &down_suh);
        // Vision tensor (must ONLY appear on rank 0!)
        add("model.vision_tower.std_bias", "BF16", vec![16], &[1u8; 32]);

        let mut hj = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hj.len() % 8 != 0 { hj.push(b' '); }
        let mut st = (hj.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(&hj);
        st.extend_from_slice(&raw);
        std::fs::write(dir.join("model.safetensors"), &st).unwrap();

        for &world in &[2usize, 3, 4, 6, 8] {
            assert!(applies(&dir, world), "applies w={world}");
            let mut rebuilt_gate_tr = vec![0u8; gate_tr.len()];
            let mut rebuilt_gate_svh = Vec::new();
            let mut rebuilt_down_tr = Vec::new();
            let mut rebuilt_down_suh = Vec::new();

            let cfg_parsed = Gemma4Config::load(&dir).unwrap();
            for r in 0..world {
                let plan = plan_rank(&dir, world, r).unwrap();
                let rk = Rank::new(r, world, &cfg_parsed.text).unwrap();
                let has_vis = plan.files.iter().any(|f| f.logical == "seg/vision.safetensors");
                assert_eq!(has_vis, r == 0, "vision must ship to rank 0 only (w={world}, r={r})");

                let seg = plan.files.iter().find(|f| f.logical == "seg/L00.safetensors").unwrap();
                let PlanSrc::Segment(pieces) = &seg.src else { panic!("expected segment") };
                let mut seg_bytes = Vec::new();
                write_segment(pieces, &mut seg_bytes).unwrap();
                let seg_path = out_dir.join(format!("out_w{world}_r{r}.safetensors"));
                std::fs::write(&seg_path, &seg_bytes).unwrap();
                let h = crate::exl3::shard_header(&seg_path.to_string_lossy()).unwrap();

                // Reassemble gate_proj.trellis (strided Out slice)
                let ge = &h["model.language_model.layers.0.mlp.gate_proj.trellis"];
                let gdata = &seg_bytes[ge.offset..ge.offset + ge.n_bytes];
                let (nb0, nnb) = (rk.c0 / 16, rk.inner() / 16);
                for kt in 0..16 {
                    let src_row = &gdata[kt * nnb * 128..(kt + 1) * nnb * 128];
                    let dst_off = (kt * 192 + nb0) * 128;
                    rebuilt_gate_tr[dst_off..dst_off + nnb * 128].copy_from_slice(src_row);
                }
                let gse = &h["model.language_model.layers.0.mlp.gate_proj.svh"];
                rebuilt_gate_svh.extend_from_slice(&seg_bytes[gse.offset..gse.offset + gse.n_bytes]);
                let de = &h["model.language_model.layers.0.mlp.down_proj.trellis"];
                rebuilt_down_tr.extend_from_slice(&seg_bytes[de.offset..de.offset + de.n_bytes]);
                let dse = &h["model.language_model.layers.0.mlp.down_proj.suh"];
                rebuilt_down_suh.extend_from_slice(&seg_bytes[dse.offset..dse.offset + dse.n_bytes]);
            }
            assert_eq!(rebuilt_gate_tr, gate_tr, "gate_proj.trellis mismatch at w={world}");
            assert_eq!(rebuilt_gate_svh, gate_svh, "gate_proj.svh mismatch at w={world}");
            assert_eq!(rebuilt_down_tr, down_tr, "down_proj.trellis mismatch at w={world}");
            assert_eq!(rebuilt_down_suh, down_suh, "down_proj.suh mismatch at w={world}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn gemma4_shard_plan_nvfp4_and_bf16_roundtrips_all_worlds_bit_exact() {
        let dir = std::env::temp_dir().join(format!("gemma4_ship_nv4_test_{}", std::process::id()));
        let out_dir = std::env::temp_dir().join(format!("gemma4_ship_nv4_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        let cfg = serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 256, "intermediate_size": 3072,
                "num_hidden_layers": 2, "num_attention_heads": 8,
                "num_key_value_heads": 8, "num_global_key_value_heads": 4,
                "head_dim": 128, "global_head_dim": 128,
                "vocab_size": 3072, "sliding_window": 128,
                "layer_types": ["sliding_attention", "full_attention"],
                "attention_k_eq_v": true
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut raw = Vec::<u8>::new();
        let mut hdr = serde_json::Map::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
            let a = raw.len();
            raw.extend_from_slice(bytes);
            hdr.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [a, raw.len()]}));
        };
        // Compressed-tensors NVFP4 gate_proj (Out-cut): [3072, 128] U8 + [3072, 16] F8_E4M3
        let gate_wp: Vec<u8> = (0..(3072 * 128)).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        let gate_ws: Vec<u8> = (0..(3072 * 16)).map(|i| ((i * 5 + 3) & 0x7e) as u8).collect();
        add("model.language_model.layers.0.mlp.gate_proj.weight_packed", "U8", vec![3072, 128], &gate_wp);
        add("model.language_model.layers.0.mlp.gate_proj.weight_scale", "F8_E4M3", vec![3072, 16], &gate_ws);
        add("model.language_model.layers.0.mlp.gate_proj.weight_global_scale", "F32", vec![1], &10000.0f32.to_le_bytes());
        // ModelOpt NVFP4 down_proj (In-cut): [256, 1536] U8 + [256, 192] F8_E4M3
        let down_w: Vec<u8> = (0..(256 * 1536)).map(|i| ((i * 17 + 11) & 0xff) as u8).collect();
        let down_ws: Vec<u8> = (0..(256 * 192)).map(|i| ((i * 7 + 2) & 0x7e) as u8).collect();
        add("model.language_model.layers.0.mlp.down_proj.weight", "U8", vec![256, 1536], &down_w);
        add("model.language_model.layers.0.mlp.down_proj.weight_scale", "F8_E4M3", vec![256, 192], &down_ws);
        add("model.language_model.layers.0.mlp.down_proj.weight_scale_2", "F32", vec![], &1e-4f32.to_le_bytes());
        // Plain BF16 o_proj (In-cut): [256, 1024] BF16 (2 B/elem)
        let o_w: Vec<u8> = (0..(256 * 1024 * 2)).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        add("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", vec![256, 1024], &o_w);
        // Plain BF16 lm_head (Out-cut): [3072, 256] BF16
        let lm_w: Vec<u8> = (0..(3072 * 256 * 2)).map(|i| ((i * 23 + 1) & 0xff) as u8).collect();
        add("lm_head.weight", "BF16", vec![3072, 256], &lm_w);

        let mut hj = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hj.len() % 8 != 0 { hj.push(b' '); }
        let mut st = (hj.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(&hj);
        st.extend_from_slice(&raw);
        std::fs::write(dir.join("model.safetensors"), &st).unwrap();

        let cfg_parsed = Gemma4Config::load(&dir).unwrap();
        for &world in &[2usize, 3, 4, 6, 8] {
            let mut rebuilt_gate_wp = Vec::new();
            let mut rebuilt_gate_ws = Vec::new();
            let mut rebuilt_down_w = vec![0u8; down_w.len()];
            let mut rebuilt_down_ws = vec![0u8; down_ws.len()];
            let mut rebuilt_o_w = vec![0u8; o_w.len()];
            let mut rebuilt_lm_w = Vec::new();

            for r in 0..world {
                let plan = plan_rank(&dir, world, r).unwrap();
                let rk = Rank::new(r, world, &cfg_parsed.text).unwrap();
                let seg_l0 = plan.files.iter().find(|f| f.logical == "seg/L00.safetensors").unwrap();
                let PlanSrc::Segment(pieces) = &seg_l0.src else { panic!("expected segment") };
                let mut sb = Vec::new();
                write_segment(pieces, &mut sb).unwrap();
                let sp = out_dir.join(format!("nv4_l0_w{world}_r{r}.safetensors"));
                std::fs::write(&sp, &sb).unwrap();
                let h = crate::exl3::shard_header(&sp.to_string_lossy()).unwrap();

                let e = &h["model.language_model.layers.0.mlp.gate_proj.weight_packed"];
                rebuilt_gate_wp.extend_from_slice(&sb[e.offset..e.offset + e.n_bytes]);
                let e = &h["model.language_model.layers.0.mlp.gate_proj.weight_scale"];
                rebuilt_gate_ws.extend_from_slice(&sb[e.offset..e.offset + e.n_bytes]);

                let e = &h["model.language_model.layers.0.mlp.down_proj.weight"];
                let ddata = &sb[e.offset..e.offset + e.n_bytes];
                let (c0, nc) = (rk.c0 / 2, rk.inner() / 2);
                for row in 0..256 {
                    rebuilt_down_w[row * 1536 + c0..row * 1536 + c0 + nc]
                        .copy_from_slice(&ddata[row * nc..(row + 1) * nc]);
                }
                let e = &h["model.language_model.layers.0.mlp.down_proj.weight_scale"];
                let sdata = &sb[e.offset..e.offset + e.n_bytes];
                let (sc0, snc) = (rk.c0 / 16, rk.inner() / 16);
                for row in 0..256 {
                    rebuilt_down_ws[row * 192 + sc0..row * 192 + sc0 + snc]
                        .copy_from_slice(&sdata[row * snc..(row + 1) * snc]);
                }
                let e = &h["model.language_model.layers.0.self_attn.o_proj.weight"];
                let odata = &sb[e.offset..e.offset + e.n_bytes];
                let hs = rk.heads_for(LayerType::Sliding);
                let (oc0, onc) = (hs.q_col_start() * 2, hs.q_dim() * 2);
                for row in 0..256 {
                    rebuilt_o_w[row * 2048 + oc0..row * 2048 + oc0 + onc]
                        .copy_from_slice(&odata[row * onc..(row + 1) * onc]);
                }

                let seg_gl = plan.files.iter().find(|f| f.logical == "seg/global.safetensors").unwrap();
                let PlanSrc::Segment(gpieces) = &seg_gl.src else { panic!("expected global segment") };
                let mut gb = Vec::new();
                write_segment(gpieces, &mut gb).unwrap();
                let gp = out_dir.join(format!("nv4_gl_w{world}_r{r}.safetensors"));
                std::fs::write(&gp, &gb).unwrap();
                let gh = crate::exl3::shard_header(&gp.to_string_lossy()).unwrap();
                let e = &gh["lm_head.weight"];
                rebuilt_lm_w.extend_from_slice(&gb[e.offset..e.offset + e.n_bytes]);
            }
            assert_eq!(rebuilt_gate_wp, gate_wp, "gate_proj.weight_packed w={world}");
            assert_eq!(rebuilt_gate_ws, gate_ws, "gate_proj.weight_scale w={world}");
            assert_eq!(rebuilt_down_w, down_w, "down_proj.weight w={world}");
            assert_eq!(rebuilt_down_ws, down_ws, "down_proj.weight_scale w={world}");
            assert_eq!(rebuilt_o_w, o_w, "o_proj.weight w={world}");
            assert_eq!(rebuilt_lm_w, lm_w, "lm_head.weight w={world}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn gemma4_shard_plan_moe_nvfp4_roundtrips_all_worlds_bit_exact() {
        let dir = std::env::temp_dir().join(format!("gemma4_ship_moe_test_{}", std::process::id()));
        let out_dir = std::env::temp_dir().join(format!("gemma4_ship_moe_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        let cfg = serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 256, "intermediate_size": 2112,
                "num_hidden_layers": 1, "num_attention_heads": 16,
                "num_key_value_heads": 8, "num_global_key_value_heads": 2,
                "head_dim": 256, "global_head_dim": 512,
                "vocab_size": 3072, "sliding_window": 128,
                "layer_types": ["sliding_attention"],
                "attention_k_eq_v": true,
                "enable_moe_block": true, "num_experts": 16,
                "top_k_experts": 4, "moe_intermediate_size": 128
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut raw = Vec::<u8>::new();
        let mut hdr = serde_json::Map::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
            let a = raw.len();
            raw.extend_from_slice(bytes);
            hdr.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [a, raw.len()]}));
        };
        // Shared MLP 64-aligned Out-cut (`I=2112`, not divisible by 128!)
        let gate_wp: Vec<u8> = (0..(2112 * 128)).map(|i| ((i * 11 + 3) & 0xff) as u8).collect();
        add("model.language_model.layers.0.mlp.gate_proj.weight_packed", "U8", vec![2112, 128], &gate_wp);
        // Router (replicated)
        let router_w: Vec<u8> = (0..(16 * 256 * 2)).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        add("model.language_model.layers.0.router.proj.weight", "BF16", vec![16, 256], &router_w);
        // 16 EP experts (each expert must ship to EXACTLY ONE rank!)
        let mut exp_bytes: Vec<Vec<u8>> = Vec::new();
        for e in 0..16usize {
            let b: Vec<u8> = (0..(128 * 128)).map(|i| (((i * 13 + e * 37) ^ 0x5a) & 0xff) as u8).collect();
            add(&format!("model.language_model.layers.0.experts.{e}.gate_proj.weight_packed"), "U8", vec![128, 128], &b);
            exp_bytes.push(b);
        }

        let mut hj = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hj.len() % 8 != 0 { hj.push(b' '); }
        let mut st = (hj.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(&hj);
        st.extend_from_slice(&raw);
        std::fs::write(dir.join("model.safetensors"), &st).unwrap();

        let cfg_parsed = Gemma4Config::load(&dir).unwrap();
        for &world in &[2usize, 3, 4, 6, 8] {
            assert!(applies(&dir, world), "MoE applies w={world}");
            let mut rebuilt_gate = Vec::new();
            let mut seen_experts = vec![0usize; 16];
            for r in 0..world {
                let plan = plan_rank(&dir, world, r).unwrap();
                let rk = Rank::new(r, world, &cfg_parsed.text).unwrap();
                let seg_l0 = plan.files.iter().find(|f| f.logical == "seg/L00.safetensors").unwrap();
                let PlanSrc::Segment(pieces) = &seg_l0.src else { panic!("expected segment") };
                let mut sb = Vec::new();
                write_segment(pieces, &mut sb).unwrap();
                let sp = out_dir.join(format!("moe_l0_w{world}_r{r}.safetensors"));
                std::fs::write(&sp, &sb).unwrap();
                let h = crate::exl3::shard_header(&sp.to_string_lossy()).unwrap();

                let ge = &h["model.language_model.layers.0.mlp.gate_proj.weight_packed"];
                rebuilt_gate.extend_from_slice(&sb[ge.offset..ge.offset + ge.n_bytes]);
                assert!(h.contains_key("model.language_model.layers.0.router.proj.weight"));
                for e in 0..16usize {
                    let k = format!("model.language_model.layers.0.experts.{e}.gate_proj.weight_packed");
                    if e >= rk.e0 && e < rk.e1 {
                        let ee = &h[&k];
                        assert_eq!(&sb[ee.offset..ee.offset + ee.n_bytes], exp_bytes[e].as_slice());
                        seen_experts[e] += 1;
                    } else {
                        assert!(!h.contains_key(&k), "rank {r}/{world} must NOT receive expert {e}");
                    }
                }
            }
            assert_eq!(rebuilt_gate, gate_wp, "MoE shared gate_proj w={world}");
            assert!(seen_experts.iter().all(|&c| c == 1), "every expert must ship to exactly 1 rank (w={world}): {seen_experts:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
