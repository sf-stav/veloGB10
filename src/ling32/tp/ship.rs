//! Per-rank shard shipping (`ShardFormat::Ling32`) for Velo-Fabric multi-node clusters.
//!
//! Produces a standard `crate::shard_plan::RankPlan` for `(world, rank)` that streams ONLY the bytes
//! rank `rank` needs into the cluster's content-addressed `blobs/<sha256>` cache:
//!   - Metadata/tokenizer/chat_template shipped whole (`PlanSrc::Whole`).
//!   - Vision tower (`model.visual.*`, `linear_proj.*`) shipped ONLY to rank 0 (vision runs on head;
//!     nodes receive the small projected BF16 image embeddings over the control stream).
//!   - Attention projections (KDA `q/k/v/f/g/o`, conv1d, `A_log`, `dt_bias`, `b_proj`; MLA `q_proj`, `kv_b_proj`,
//!     `g_proj`, `dense`) sliced to rank's heads `[h0, h0 + nh)`!
//!   - Dense MLPs (L0–1) sliced to `[d0, d1)`!
//!   - Routed MoE experts:
//!     * `ModelOptMixed`: 3D stacked `[E, N, K]` tensors strided-sliced to `[c0, c1)` on inner dim (1/W bytes!).
//!     * `StockFp8B128`: per-expert tensors filtered to `[e0, e1)` (1/W bytes, zero mid-block slicing!).
//!   - `lm_head.weight` sliced to vocab band `[v0, v0 + vn)`.
//!   - Emits `model.safetensors.index.json` + `gb10_shard.json` with `presliced` tensor list.

use super::shard::{Rank, HEAD_DIM};
use crate::ling32::config::{Ling32Config, PackFormat};
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DEFAULT_DEAL: &str = "ling32-balanced-v2";
const MAX_SEG_BYTES: u64 = 2 << 30; // 2 GiB segments for parallel RoCEv2 shipping & blob dedup

pub fn applies(dir: &Path, world: usize) -> bool {
    if !matches!(world, 2 | 3 | 4 | 6 | 8) {
        return false;
    }
    Ling32Config::is_ling32_dir(dir)
}

fn dtype_bytes(dt: &str) -> Result<usize> {
    Ok(match dt {
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        "F64" | "I64" | "U64" => 8,
        o => bail!("ling32 ship: unsupported dtype {o}"),
    })
}

/// Slice decision for one tensor on `rank`.
enum SliceAction {
    Skip,
    Whole,
    /// Slice contiguous range `[start, end)` along leading dim 0.
    RowRange(usize, usize),
    /// Strided slice `[c0, c1)` along dim 1 of a 2D `[R, C]` tensor.
    ColRange2D(usize, usize),
    /// Strided slice along dim 1 (N) of a 3D `[E, N, K]` tensor (ModelOpt stacked gate/up experts).
    Dim1Range3D(usize, usize),
    /// Strided slice along dim 2 (K) of a 3D `[E, N, K]` tensor (ModelOpt stacked down experts).
    Dim2Range3D(usize, usize),
}

fn classify_slice(name: &str, shape: &[usize], cfg: &Ling32Config, r: &Rank) -> SliceAction {
    // Vision stays on rank 0 (head runs ViT + linear_proj)
    if name.starts_with("model.visual.") || name.starts_with("linear_proj.") {
        return if r.rank == 0 { SliceAction::Whole } else { SliceAction::Skip };
    }
    // Vocab-parallel lm_head
    if name == "lm_head.weight" {
        return SliceAction::RowRange(r.v0, r.v0 + r.vn);
    }
    // Embeddings, final norm replicated
    if !name.starts_with("model.layers.") {
        return SliceAction::Whole;
    }
    let Some(rest) = name.strip_prefix("model.layers.") else { return SliceAction::Whole };
    let Some((ls, tail)) = rest.split_once('.') else { return SliceAction::Whole };
    let Ok(l) = ls.parse::<usize>() else { return SliceAction::Whole };

    // Norms, routers, MTP eh_proj, MLA kv_a replicated
    if tail.contains("layernorm")
        || tail.starts_with("mlp.gate.")
        || tail.starts_with("eh_proj.")
        || tail.starts_with("enorm.")
        || tail.starts_with("hnorm.")
        || tail == "attention.o_norm.weight"
        || tail.starts_with("attention.kv_a_")
    {
        return SliceAction::Whole;
    }

    // Attention tensors
    if let Some(at) = tail.strip_prefix("attention.") {
        let is_mla = cfg.is_mla_layer(l);
        if is_mla {
            let qk_hd = cfg.qk_head_dim(); // 192
            let kv_b_hd = cfg.qk_nope_head_dim + cfg.v_head_dim; // 256
            if at == "q_proj.weight" {
                return SliceAction::RowRange(r.h0 * qk_hd, (r.h0 + r.nh) * qk_hd);
            }
            if at == "q_proj.weight_scale" {
                return SliceAction::RowRange(r.h0 * qk_hd, (r.h0 + r.nh) * qk_hd);
            }
            if at == "q_proj.weight_scale_inv" {
                // Keep whole scale table when 128-row scale block could straddle uneven TP3/TP6 head boundary
                return if (r.h0 * qk_hd) % 128 == 0 && (r.nh * qk_hd) % 128 == 0 {
                    SliceAction::RowRange((r.h0 * qk_hd) / 128, ((r.h0 + r.nh) * qk_hd) / 128)
                } else {
                    SliceAction::Whole
                };
            }
            if at == "kv_b_proj.weight" || at == "kv_b_proj.weight_scale" {
                return SliceAction::RowRange(r.h0 * kv_b_hd, (r.h0 + r.nh) * kv_b_hd);
            }
            if at == "kv_b_proj.weight_scale_inv" {
                return SliceAction::RowRange((r.h0 * kv_b_hd) / 128, ((r.h0 + r.nh) * kv_b_hd) / 128);
            }
            if at == "g_proj.weight" {
                return SliceAction::RowRange(r.h0, r.h0 + r.nh);
            }
            if at == "dense.weight" {
                return SliceAction::ColRange2D(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
            if at == "dense.weight_scale" {
                return SliceAction::ColRange2D((r.h0 * HEAD_DIM) / 32, ((r.h0 + r.nh) * HEAD_DIM) / 32);
            }
            if at == "dense.weight_scale_inv" {
                return SliceAction::ColRange2D(r.h0, r.h0 + r.nh); // 128 dims/head = 1 block/head!
            }
            return SliceAction::Whole;
        } else {
            // KDA layer (32 heads, head_dim = 128 -> 1 head = 128 rows = exact 128-block!)
            if at == "A_log" || at == "b_proj.weight" {
                return SliceAction::RowRange(r.h0, r.h0 + r.nh);
            }
            if at == "dt_bias" || at == "q_conv1d.weight" || at == "k_conv1d.weight" || at == "v_conv1d.weight" {
                return SliceAction::RowRange(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
            if matches!(
                at,
                "q_proj.weight" | "k_proj.weight" | "v_proj.weight" | "f_proj.weight" | "g_proj.weight"
                | "q_proj.weight_scale" | "k_proj.weight_scale" | "v_proj.weight_scale" | "f_proj.weight_scale" | "g_proj.weight_scale"
            ) {
                return SliceAction::RowRange(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
            if matches!(
                at,
                "q_proj.weight_scale_inv" | "k_proj.weight_scale_inv" | "v_proj.weight_scale_inv"
                | "f_proj.weight_scale_inv" | "g_proj.weight_scale_inv"
            ) {
                return SliceAction::RowRange(r.h0, r.h0 + r.nh);
            }
            if at == "o_proj.weight" {
                return SliceAction::ColRange2D(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
            if at == "o_proj.weight_scale" {
                return SliceAction::ColRange2D((r.h0 * HEAD_DIM) / 32, ((r.h0 + r.nh) * HEAD_DIM) / 32);
            }
            if at == "o_proj.weight_scale_inv" {
                return SliceAction::ColRange2D(r.h0, r.h0 + r.nh);
            }
            return SliceAction::Whole;
        }
    }

    // Dense MLP (layers 0..first_k_dense_replace)
    if !cfg.is_moe_layer(l) && tail.starts_with("mlp.") {
        if tail == "mlp.gate_proj.weight" || tail == "mlp.up_proj.weight"
            || tail == "mlp.gate_proj.weight_scale" || tail == "mlp.up_proj.weight_scale"
        {
            return SliceAction::RowRange(r.d0, r.d1);
        }
        if tail == "mlp.gate_proj.weight_scale_inv" || tail == "mlp.up_proj.weight_scale_inv" {
            return SliceAction::RowRange(r.d0 / 128, r.d1 / 128);
        }
        if tail == "mlp.down_proj.weight" {
            return SliceAction::ColRange2D(r.d0, r.d1);
        }
        if tail == "mlp.down_proj.weight_scale" {
            return SliceAction::ColRange2D(r.d0 / 32, r.d1 / 32);
        }
        if tail == "mlp.down_proj.weight_scale_inv" {
            return SliceAction::ColRange2D(r.d0 / 128, r.d1 / 128);
        }
    }

    // Shared expert (L2..42)
    if let Some(sh) = tail.strip_prefix("mlp.shared_experts.") {
        if r.c1 == r.c0 {
            return SliceAction::Skip;
        }
        if matches!(sh, "gate_proj.weight" | "up_proj.weight" | "gate_proj.weight_scale" | "up_proj.weight_scale") {
            return SliceAction::RowRange(r.c0, r.c1);
        }
        if matches!(sh, "gate_proj.weight_scale_inv" | "up_proj.weight_scale_inv") {
            return SliceAction::RowRange(r.c0 / 128, r.c1 / 128);
        }
        if sh == "down_proj.weight" {
            return SliceAction::ColRange2D(r.c0, r.c1);
        }
        if sh == "down_proj.weight_scale" {
            return SliceAction::ColRange2D(r.c0 / 32, r.c1 / 32);
        }
        if sh == "down_proj.weight_scale_inv" {
            return SliceAction::ColRange2D(r.c0 / 128, r.c1 / 128);
        }
    }

    // Routed experts
    if let Some(exp) = tail.strip_prefix("mlp.experts.") {
        match cfg.pack_format {
            PackFormat::ModelOptMixed => {
                // Stacked 3D NVFP4 tensors: [E, N, K/2] / [E, N, K/16]
                if shape.len() == 3 {
                    if exp == "gate_proj.weight" || exp == "up_proj.weight"
                        || exp == "gate_proj.weight_scale" || exp == "up_proj.weight_scale"
                    {
                        return SliceAction::Dim1Range3D(r.c0, r.c1);
                    }
                    if exp == "down_proj.weight" {
                        return SliceAction::Dim2Range3D(r.c0 / 2, r.c1 / 2);
                    }
                    if exp == "down_proj.weight_scale" {
                        return SliceAction::Dim2Range3D(r.c0 / 16, r.c1 / 16);
                    }
                }
                return SliceAction::Whole; // weight_scale_2 / input_scale [E]
            }
            PackFormat::StockFp8B128 => {
                // Per-expert tensors: `mlp.experts.<e>.<proj>.*` -> Expert-Parallel ownership `[e0, e1)`
                if let Some((es, _)) = exp.split_once('.') {
                    if let Ok(e_id) = es.parse::<usize>() {
                        return if e_id >= r.e0 && e_id < r.e1 { SliceAction::Whole } else { SliceAction::Skip };
                    }
                }
            }
        }
    }

    SliceAction::Whole
}

/// Build the `RankPlan` for `rank` of `world` for a Ling-3.2 model directory.
pub fn plan_rank(dir: &Path, world: usize, rank: usize, deal: &str) -> Result<RankPlan> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8) && rank < world, "ling32 ship: invalid rank {rank}/{world}");
    let cfg = Ling32Config::load(dir)?;
    let r = Rank::new(rank, world, &cfg)?;

    let mut files: Vec<PlanFile> = Vec::new();
    let mut presliced: Vec<String> = Vec::new();

    // Small metadata / tokenizer / template / processor files shipped whole
    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "preprocessor_config.json",
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            files.push(PlanFile { logical: fname.to_string(), src: PlanSrc::Whole(p) });
        }
    }

    // Collect safetensors files in deterministic order
    let mut st_files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read_dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    st_files.sort();
    ensure!(!st_files.is_empty(), "ling32 ship: no *.safetensors in {}", dir.display());

    let mut segments: Vec<Vec<Piece>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;

    for st_path in &st_files {
        let hdr = crate::exl3::shard_header(&st_path.to_string_lossy())?;
        let mut ents: Vec<(&String, &crate::exl3::HdrEntry)> = hdr.iter().collect();
        ents.sort_by_key(|(_, e)| e.offset);

        for (name, e) in ents {
            let eb = dtype_bytes(&e.dtype)? as u64;
            let action = classify_slice(name, &e.shape, &cfg, &r);
            let piece = match action {
                SliceAction::Skip => continue,
                SliceAction::Whole => Piece {
                    name: name.clone(),
                    dtype: e.dtype.clone(),
                    shape: e.shape.clone(),
                    src: st_path.clone(),
                    off: e.offset as u64,
                    len: e.n_bytes as u64,
                    rows: 1,
                    stride: 0,
                },
                SliceAction::RowRange(a, b) => {
                    ensure!(a <= b && b <= e.shape[0], "ling32 ship: {name} row [{a},{b}) > {}", e.shape[0]);
                    let tail: u64 = e.shape[1..].iter().map(|&d| d as u64).product::<u64>().max(1);
                    let rb = tail * eb;
                    let mut sh = e.shape.clone();
                    sh[0] = b - a;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: sh,
                        src: st_path.clone(),
                        off: e.offset as u64 + (a as u64) * rb,
                        len: ((b - a) as u64) * rb,
                        rows: 1,
                        stride: 0,
                    }
                }
                SliceAction::ColRange2D(c0, c1) => {
                    ensure!(e.shape.len() == 2 && c0 <= c1 && c1 <= e.shape[1], "ling32 ship: {name} col [{c0},{c1}) vs {:?}", e.shape);
                    let rows = e.shape[0] as u64;
                    let stride = e.shape[1] as u64 * eb;
                    let local_rb = (c1 - c0) as u64 * eb;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: vec![e.shape[0], c1 - c0],
                        src: st_path.clone(),
                        off: e.offset as u64 + (c0 as u64) * eb,
                        len: rows * local_rb,
                        rows,
                        stride,
                    }
                }
                SliceAction::Dim1Range3D(a, b) => {
                    // 3D [E, N, K] -> slice N in [a, b): `E` strided runs of `(b - a) * K * eb` bytes, stride = `N * K * eb`.
                    ensure!(e.shape.len() == 3 && a <= b && b <= e.shape[1], "ling32 ship: {name} dim1 [{a},{b}) vs {:?}", e.shape);
                    let (d0, d1, d2) = (e.shape[0] as u64, e.shape[1] as u64, e.shape[2] as u64);
                    let k_bytes = d2 * eb;
                    let stride = d1 * k_bytes;
                    let run_bytes = (b - a) as u64 * k_bytes;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: vec![e.shape[0], b - a, e.shape[2]],
                        src: st_path.clone(),
                        off: e.offset as u64 + (a as u64) * k_bytes,
                        len: d0 * run_bytes,
                        rows: d0,
                        stride,
                    }
                }
                SliceAction::Dim2Range3D(c0, c1) => {
                    // 3D [E, N, K] -> slice K in [c0, c1): `E * N` strided runs of `(c1 - c0) * eb` bytes, stride = `K * eb`.
                    ensure!(e.shape.len() == 3 && c0 <= c1 && c1 <= e.shape[2], "ling32 ship: {name} dim2 [{c0},{c1}) vs {:?}", e.shape);
                    let rows = (e.shape[0] * e.shape[1]) as u64;
                    let stride = e.shape[2] as u64 * eb;
                    let run_bytes = (c1 - c0) as u64 * eb;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: vec![e.shape[0], e.shape[1], c1 - c0],
                        src: st_path.clone(),
                        off: e.offset as u64 + (c0 as u64) * eb,
                        len: rows * run_bytes,
                        rows,
                        stride,
                    }
                }
            };

            if cur_bytes > 0 && cur_bytes + piece.len > MAX_SEG_BYTES {
                segments.push(Vec::new());
                cur_bytes = 0;
            }
            cur_bytes += piece.len;
            segments.last_mut().unwrap().push(piece);
        }
    }

    let mut weight_map = BTreeMap::<String, String>::new();
    let mut total_bytes = 0u64;
    for (idx, ps) in segments.into_iter().enumerate() {
        if ps.is_empty() { continue; }
        let logical = format!("seg/ling32-r{rank}-{idx:03}.safetensors");
        for p in &ps {
            weight_map.insert(p.name.clone(), logical.clone());
            total_bytes += p.len;
        }
        files.push(PlanFile { logical, src: PlanSrc::Segment(ps) });
    }

    let idx_bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "total_size": total_bytes, "gb10_shard": PLAN_VERSION },
        "weight_map": weight_map,
    }))?;
    files.push(PlanFile { logical: "model.safetensors.index.json".into(), src: PlanSrc::Bytes(idx_bytes) });

    let deal_s = if deal.is_empty() { DEFAULT_DEAL } else { deal };
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Ling32.name().into(),
        world,
        rank,
        deal: deal_s.into(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile { logical: SHARD_FILE.into(), src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?) });

    // Sanity: no duplicate logical paths
    let mut seen = BTreeSet::new();
    for f in &files {
        ensure!(seen.insert(f.logical.clone()), "ling32 ship: duplicate logical path {}", f.logical);
    }

    Ok(RankPlan {
        format: ShardFormat::Ling32,
        world,
        rank,
        deal: deal_s.into(),
        files,
        presliced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_plan_slices_modelopt_3d_experts_and_skips_vision_on_peers() {
        let cfg = Ling32Config::stock_ling32_air(PackFormat::ModelOptMixed);
        let r0 = Rank::new(0, 4, &cfg).unwrap();
        let r1 = Rank::new(1, 4, &cfg).unwrap();

        assert!(matches!(classify_slice("model.visual.blocks.0.norm1.weight", &[1152], &cfg, &r0), SliceAction::Whole));
        assert!(matches!(classify_slice("model.visual.blocks.0.norm1.weight", &[1152], &cfg, &r1), SliceAction::Skip));
        assert!(matches!(classify_slice("linear_proj.0.weight", &[2560, 4608], &cfg, &r1), SliceAction::Skip));

        assert!(matches!(
            classify_slice("model.layers.2.mlp.experts.gate_proj.weight", &[512, 768, 1280], &cfg, &r1),
            SliceAction::Dim1Range3D(192, 384)
        ));
        assert!(matches!(
            classify_slice("model.layers.2.mlp.experts.down_proj.weight", &[512, 2560, 384], &cfg, &r1),
            SliceAction::Dim2Range3D(96, 192)
        ));
        assert!(matches!(
            classify_slice("model.layers.5.attention.kv_b_proj.weight", &[8192, 512], &cfg, &r1),
            SliceAction::RowRange(2048, 4096)
        ));
    }

    #[test]
    fn shard_plan_uses_ep_for_stock_fp8_experts() {
        let cfg = Ling32Config::stock_ling32_air(PackFormat::StockFp8B128);
        let r0 = Rank::new(0, 4, &cfg).unwrap();
        let r2 = Rank::new(2, 4, &cfg).unwrap();
        assert!(matches!(classify_slice("model.layers.2.mlp.experts.0.gate_proj.weight", &[768, 2560], &cfg, &r0), SliceAction::Whole));
        assert!(matches!(classify_slice("model.layers.2.mlp.experts.0.gate_proj.weight", &[768, 2560], &cfg, &r2), SliceAction::Skip));
        assert!(matches!(classify_slice("model.layers.2.mlp.experts.256.gate_proj.weight", &[768, 2560], &cfg, &r2), SliceAction::Whole));
    }

    #[test]
    fn end_to_end_synthetic_modelopt_shard_ship_roundtrip() {
        use std::collections::HashMap;
        let tmp = std::env::temp_dir().join(format!("ling32_ship_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Write minimal valid Ling-3.2 ModelOpt config.json
        let cfg_json = serde_json::json!({
            "model_type": "bailing_moe_v3_vl",
            "text_config": {
                "model_type": "bailing_hybrid",
                "num_hidden_layers": 6,
                "hidden_size": 2560,
                "intermediate_size": 6144,
                "moe_intermediate_size": 768,
                "moe_shared_expert_intermediate_size": 768,
                "first_k_dense_replace": 2,
                "vocab_size": 157184,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "num_experts": 512,
                "num_experts_per_tok": 8,
                "n_group": 8,
                "topk_group": 4,
                "layer_group_size": 6,
                "mrope_section": [8, 12, 12],
                "no_kda_lora": true
            },
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {}
            }
        });
        std::fs::write(tmp.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

        // Write a tiny valid safetensors file with a stacked 3D expert tensor [4, 768, 16] + vision tensor + norm
        let e_data = vec![0xABu8; 4 * 768 * 16];
        let v_data = vec![0x11u8; 64 * 2];
        let n_data = vec![0x22u8; 2560 * 2];
        let mut tensors: HashMap<String, safetensors::tensor::TensorView<'_>> = HashMap::new();
        tensors.insert(
            "model.layers.2.mlp.experts.gate_proj.weight".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![4, 768, 16], &e_data).unwrap(),
        );
        tensors.insert(
            "model.visual.blocks.0.norm1.weight".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![64], &v_data).unwrap(),
        );
        tensors.insert(
            "model.norm.weight".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![2560], &n_data).unwrap(),
        );
        let st_bytes = safetensors::serialize(&tensors, None).unwrap();
        std::fs::write(tmp.join("model-00001-of-00001.safetensors"), &st_bytes).unwrap();

        assert_eq!(dtype_bytes("F8_E8M0").unwrap(), 1);
        assert_eq!(crate::fp4l::pack::Dt::parse("F8_E8M0").unwrap(), crate::fp4l::pack::Dt::U8);

        // Verify ShardFormat::Ling32 detection and TP=4 rank plans (rank 0 keeps vision, rank 1 drops vision & slices experts to 192!)
        assert_eq!(crate::shard_plan::detect_format(&tmp), Some(ShardFormat::Ling32));
        assert_eq!(crate::shard_plan::applies(&tmp, 4), Some(ShardFormat::Ling32));

        let p0 = plan_rank(&tmp, 4, 0, DEFAULT_DEAL).unwrap();
        let p1 = plan_rank(&tmp, 4, 1, DEFAULT_DEAL).unwrap();
        assert!(p0.tensors().unwrap().contains("model.visual.blocks.0.norm1.weight"));
        assert!(!p1.tensors().unwrap().contains("model.visual.blocks.0.norm1.weight"));
        assert!(p1.presliced.contains(&"model.layers.2.mlp.experts.gate_proj.weight".to_string()));

        // Stream rank 1's segment and verify the emitted safetensors parses cleanly with sliced shape [4, 192, 16]!
        for f in &p1.files {
            if let PlanSrc::Segment(ps) = &f.src {
                let mut buf = Vec::new();
                crate::shard_plan::write_segment(ps, &mut buf).unwrap();
                let st = safetensors::SafeTensors::deserialize(&buf).unwrap();
                let tv = st.tensor("model.layers.2.mlp.experts.gate_proj.weight").unwrap();
                assert_eq!(tv.shape(), &[4, 192, 16]);
                assert_eq!(tv.data().len(), 4 * 192 * 16);
                assert!(tv.data().iter().all(|&b| b == 0xAB));
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
