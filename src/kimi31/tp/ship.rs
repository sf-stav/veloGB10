//! `kimi31::tp::ship` — Core-view-aware per-rank shard shipping (`ShardFormat::Kimi31`) for Velo-Fabric clusters.
//!
//! Designed specifically for running `--head` from `.18` (`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC`):
//!   * Reads ONLY the active `CoreView` index (`model.k6.safetensors.index.json` by default on MC packs!),
//!     never shipping unused alternate core views (`k8` / `original` BF16).
//!   * Routes the 896 EXL3 routed experts (`experts.{e}.w{1,2,3}.*`) via **EP (`Whole` if `e in [e0, e1)`,
//!     else `Skip`)** — zero mid-tensor byte slicing on 247,296 expert matrices!
//!   * Slices 128-aligned EXL3 (`trellis [kb, nb, 16*bits]`, `suh [K]`, `svh [N]`) & BF16 attention,
//!     dense MLP, shared experts, `embed_tokens`, and `lm_head` to `1/W` bytes per rank!
//!   * Ships MoonViT (`vision_tower.*`, `mm_projector.*`) ONLY to rank 0 (head `.18`).
//!   * Emits canonical `config.json` (copying the selected view's `config.k6.json`), `model.safetensors.index.json`,
//!     and `gb10_shard.json` so worker ranks load directly with zero special cases.

use super::shard::Rank;
use crate::kimi31::config::{CoreView, Kimi31Config};
use crate::kimi31::pack::{discover_shard_files, dtype_bytes};
use crate::kimi31::tfq5::{tfq5_layer_path, Tfp5SliceGenSource};
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

pub const DEFAULT_DEAL: &str = "kimi31-ep-k6-v1";
pub const TFQ5_DEAL: &str = "kimi31-tp-tfq5-v2";
const MAX_SEG_BYTES: u64 = 2 << 30; // 2 GiB segments for parallel RoCEv2 shipping & blob dedup

pub fn deal_for_dir(dir: &Path) -> String {
    if dir.join("pw_v5_tables.bin").is_file() && dir.join("moe_L01.tffp5").is_file() {
        TFQ5_DEAL.to_string()
    } else {
        DEFAULT_DEAL.to_string()
    }
}

pub fn applies(dir: &Path, world: usize) -> bool {
    matches!(world, 2 | 4 | 8) && Kimi31Config::is_kimi31_dir(dir)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliceAction {
    Skip,
    Whole,
    /// Contiguous range `[a, b)` along dim 0.
    Dim0(usize, usize),
    /// Strided range `[a, b)` along dim 1 of 2D `[D0, D1]` or 3D `[D0, D1, D2]`.
    Dim1(usize, usize),
}

/// Classify how tensor `name` (with `dtype` & `shape`) is partitioned onto `rank`.
fn classify_slice(name: &str, dtype: &str, shape: &[usize], cfg: &Kimi31Config, r: &Rank) -> SliceAction {
    // 1. Vision stays exclusively on rank 0 (head)
    if name.starts_with("vision_tower.") || name.starts_with("mm_projector.") {
        return if r.rank == 0 { SliceAction::Whole } else { SliceAction::Skip };
    }

    // 2. Vocab-sharded embeddings & lm_head
    if name == "language_model.model.embed_tokens.weight" {
        return SliceAction::Dim0(r.v0, r.v1);
    }
    if let Some(suf) = name.strip_prefix("language_model.lm_head.") {
        return slice_linear_out(suf, dtype, shape, r.v0, r.v1);
    }

    // 3. Top-level norms & output AttnRes replicated
    let Some(rest) = name.strip_prefix("language_model.model.layers.") else {
        return SliceAction::Whole;
    };
    let Some((ls, tail)) = rest.split_once('.') else {
        return SliceAction::Whole;
    };
    let Ok(l) = ls.parse::<usize>() else {
        return SliceAction::Whole;
    };

    // 4. Layer norms & AttnRes replicated; for AsymTfq5 also pre-slice K-sharded router & latent down/up!
    if tail.contains("layernorm") || tail.contains("_res_norm") || tail.contains("_res_proj") {
        return SliceAction::Whole;
    }
    if tail.starts_with("block_sparse_moe.gate.") || tail.starts_with("block_sparse_moe.routed_expert_") {
        if cfg.pack_format.is_tfq5() {
            let ru_local = cfg.hidden_size / r.world;
            let ru0 = r.rank * ru_local;
            let ru1 = ru0 + ru_local;
            if let Some(suf) = tail.strip_prefix("block_sparse_moe.gate.") {
                if suf == "weight" {
                    return slice_linear_in(suf, dtype, shape, ru0, ru1);
                }
                return SliceAction::Whole;
            }
            if let Some(suf) = tail.strip_prefix("block_sparse_moe.routed_expert_down_proj.") {
                return slice_linear_in(suf, dtype, shape, ru0, ru1);
            }
            if let Some(suf) = tail.strip_prefix("block_sparse_moe.routed_expert_up_proj.") {
                return slice_linear_out(suf, dtype, shape, ru0, ru1);
            }
        }
        return SliceAction::Whole;
    }

    // 5. Routed MoE experts: Expert Parallelism (`[e0, e1)` whole, else skip!)
    if let Some(erest) = tail.strip_prefix("block_sparse_moe.experts.") {
        if let Some((es, _)) = erest.split_once('.') {
            if let Ok(eid) = es.parse::<usize>() {
                return if eid >= r.e0 && eid < r.e1 {
                    SliceAction::Whole
                } else {
                    SliceAction::Skip
                };
            }
        }
        return SliceAction::Whole;
    }

    // 6. Shared experts (TP on intermediate dim `6144 -> [s0, s1)`)
    if let Some(sh) = tail.strip_prefix("block_sparse_moe.shared_experts.") {
        if let Some(suf) = sh.strip_prefix("gate_proj.").or_else(|| sh.strip_prefix("up_proj.")) {
            return slice_linear_out(suf, dtype, shape, r.s0, r.s1);
        }
        if let Some(suf) = sh.strip_prefix("down_proj.") {
            return slice_linear_in(suf, dtype, shape, r.s0, r.s1);
        }
    }

    // 7. Layer 0 dense MLP (TP on `33792 -> [d0, d1)`)
    if let Some(ml) = tail.strip_prefix("mlp.") {
        if let Some(suf) = ml.strip_prefix("gate_proj.").or_else(|| ml.strip_prefix("up_proj.")) {
            return slice_linear_out(suf, dtype, shape, r.d0, r.d1);
        }
        if let Some(suf) = ml.strip_prefix("down_proj.") {
            return slice_linear_in(suf, dtype, shape, r.d0, r.d1);
        }
    }

    // 8. Attention (KDA or DSA)
    if let Some(at) = tail.strip_prefix("self_attn.") {
        let c0 = r.h0 * 128;
        let c1 = r.h1 * 128;
        if cfg.is_kda(l) {
            if at == "A_log" {
                return SliceAction::Dim0(r.h0, r.h1);
            }
            if at == "dt_bias" || at == "q_conv1d.weight" || at == "k_conv1d.weight" || at == "v_conv1d.weight" {
                return SliceAction::Dim0(c0, c1);
            }
            if at == "o_norm.weight" || at.starts_with("f_a_proj.") {
                return SliceAction::Whole;
            }
            if let Some(suf) = at.strip_prefix("b_proj.") {
                return slice_linear_out(suf, dtype, shape, r.h0, r.h1);
            }
            for p in ["q_proj.", "k_proj.", "v_proj.", "g_proj.", "f_b_proj."] {
                if let Some(suf) = at.strip_prefix(p) {
                    return slice_linear_out(suf, dtype, shape, c0, c1);
                }
            }
            if let Some(suf) = at.strip_prefix("o_proj.") {
                return slice_linear_in(suf, dtype, shape, c0, c1);
            }
        } else {
            // DSA / NoPE MLA
            if at.starts_with("q_a_") || at.starts_with("kv_a_") || at.starts_with("indexer.") {
                return SliceAction::Whole;
            }
            if let Some(suf) = at.strip_prefix("q_b_proj.") {
                let qk = cfg.qk_head_dim(); // 192
                return slice_linear_out(suf, dtype, shape, r.h0 * qk, r.h1 * qk);
            }
            if at == "kv_b_proj.weight" {
                let kvb = cfg.qk_nope_head_dim + cfg.v_head_dim; // 256
                return SliceAction::Dim0(r.h0 * kvb, r.h1 * kvb);
            }
            if let Some(suf) = at.strip_prefix("g_proj.") {
                return slice_linear_out(suf, dtype, shape, c0, c1);
            }
            if let Some(suf) = at.strip_prefix("o_proj.") {
                return slice_linear_in(suf, dtype, shape, c0, c1);
            }
        }
    }

    SliceAction::Whole
}

/// Output-dim (row) slice for EXL3, ModelOpt NVFP4 (`weight U8`, `weight_scale F8_E4M3`, `weight_scale_2 F32`), or BF16.
fn slice_linear_out(suf: &str, _dtype: &str, shape: &[usize], r0: usize, r1: usize) -> SliceAction {
    match suf {
        "weight" | "weight_scale" | "svh" => SliceAction::Dim0(r0, r1),
        "trellis" if shape.len() == 3 => SliceAction::Dim1(r0 / 16, r1 / 16),
        "suh" | "mcg" | "mul1" | "weight_scale_2" | "input_scale" => SliceAction::Whole,
        _ => SliceAction::Whole,
    }
}

/// Input-dim (col) slice for EXL3, ModelOpt NVFP4 (`weight U8 [N, K/2]`, `weight_scale F8_E4M3 [N, K/16]`, `weight_scale_2`), or BF16.
fn slice_linear_in(suf: &str, dtype: &str, shape: &[usize], c0: usize, c1: usize) -> SliceAction {
    match suf {
        "weight" if shape.len() == 2 && dtype == "U8" => SliceAction::Dim1(c0 / 2, c1 / 2),
        "weight" if shape.len() == 2 => SliceAction::Dim1(c0, c1),
        "weight_scale" if shape.len() == 2 => SliceAction::Dim1(c0 / 16, c1 / 16),
        "suh" => SliceAction::Dim0(c0, c1),
        "trellis" if shape.len() == 3 => SliceAction::Dim0(c0 / 16, c1 / 16),
        "svh" | "mcg" | "mul1" | "weight_scale_2" | "input_scale" => SliceAction::Whole,
        _ => SliceAction::Whole,
    }
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize, deal: &str) -> Result<RankPlan> {
    plan_rank_with_view(dir, world, rank, deal, None)
}

pub fn plan_rank_with_view(
    dir: &Path,
    world: usize,
    rank: usize,
    deal: &str,
    requested_view: Option<CoreView>,
) -> Result<RankPlan> {
    ensure!(matches!(world, 2 | 4 | 8) && rank < world, "kimi31 ship: invalid rank {rank}/{world}");
    let cfg = Kimi31Config::load(dir, requested_view)?;
    let r = Rank::new(rank, world, &cfg)?;

    let mut files: Vec<PlanFile> = Vec::new();
    let mut presliced: Vec<String> = Vec::new();

    // Ship the selected view's config as canonical `config.json` on the worker!
    files.push(PlanFile {
        logical: "config.json".to_string(),
        src: PlanSrc::Whole(cfg.config_path.clone()),
    });
    for fname in [
        "generation_config.json",
        "tokenizer.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "quantization_config.json",
        "preprocessor_config.json",
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            files.push(PlanFile { logical: fname.to_string(), src: PlanSrc::Whole(p) });
        }
    }

    // ONLY walk safetensors referenced by the selected CoreView index!
    let st_files = discover_shard_files(dir, &cfg.index_path)?;
    ensure!(!st_files.is_empty(), "kimi31 ship: no safetensors shards for {}", cfg.index_path.display());

    // Build exact allowed tensor set from the selected index (prevents pulling unused view tensors)
    let allowed: Option<BTreeSet<String>> = if cfg.index_path.is_file() {
        let raw = std::fs::read_to_string(&cfg.index_path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        v.get("weight_map")
            .and_then(|w| w.as_object())
            .map(|m| m.keys().cloned().collect())
    } else {
        None
    };

    let mut segments: Vec<Vec<Piece>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;

    for st_path in &st_files {
        let hdr = crate::exl3::shard_header(&st_path.to_string_lossy())?;
        let mut ents: Vec<(&String, &crate::exl3::HdrEntry)> = hdr.iter().collect();
        ents.sort_by_key(|(_, e)| e.offset);

        for (name, e) in ents {
            if let Some(ref allow) = allowed {
                if !allow.contains(name) {
                    continue;
                }
            }
            let eb = dtype_bytes(&e.dtype) as u64;
            let action = classify_slice(name, &e.dtype, &e.shape, &cfg, &r);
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
                SliceAction::Dim0(a, b) => {
                    ensure!(a <= b && b <= e.shape[0], "kimi31 ship: {name} dim0 [{a},{b}) > {}", e.shape[0]);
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
                SliceAction::Dim1(a, b) => {
                    ensure!(e.shape.len() >= 2 && a <= b && b <= e.shape[1], "kimi31 ship: {name} dim1 [{a},{b}) vs {:?}", e.shape);
                    let tail: u64 = e.shape[2..].iter().map(|&d| d as u64).product::<u64>().max(1);
                    let elem_stride = tail * eb;
                    let d0 = e.shape[0] as u64;
                    let stride = (e.shape[1] as u64) * elem_stride;
                    let run_bytes = ((b - a) as u64) * elem_stride;
                    let mut sh = e.shape.clone();
                    sh[1] = b - a;
                    presliced.push(name.clone());
                    Piece {
                        name: name.clone(),
                        dtype: e.dtype.clone(),
                        shape: sh,
                        src: st_path.clone(),
                        off: e.offset as u64 + (a as u64) * elem_stride,
                        len: d0 * run_bytes,
                        rows: d0,
                        stride,
                    }
                }
            };

            if cur_bytes + piece.len > MAX_SEG_BYTES && !segments.last().unwrap().is_empty() {
                segments.push(Vec::new());
                cur_bytes = 0;
            }
            cur_bytes += piece.len;
            segments.last_mut().unwrap().push(piece);
        }
    }

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let total_segs = segments.len();
    for (si, pieces) in segments.into_iter().enumerate() {
        if pieces.is_empty() {
            continue;
        }
        let logical = format!("kimi31-r{rank}-of-{world}-{:05}-of-{:05}.safetensors", si + 1, total_segs);
        for p in &pieces {
            weight_map.insert(p.name.clone(), logical.clone());
        }
        files.push(PlanFile {
            logical,
            src: PlanSrc::Segment(pieces),
        });
    }

    let index_json = serde_json::to_vec_pretty(&serde_json::json!({
        "metadata": { "format": "pt", "kimi31_format": cfg.pack_format.label() },
        "weight_map": weight_map,
    }))
    .context("kimi31 ship index json")?;
    files.push(PlanFile {
        logical: "model.safetensors.index.json".to_string(),
        src: PlanSrc::Bytes(index_json),
    });

    // For AsymTfq5 packs: ship pw_v5_tables.bin whole + stream TP-sharded moe_L{01..92}.tffp5
    // (all 896 experts sliced to mi0..mi1 = 3072/W -> strict 1.000x load balance across ranks!).
    if cfg.pack_format.is_tfq5() {
        let pw = dir.join("pw_v5_tables.bin");
        ensure!(pw.is_file(), "kimi31 ship: missing {}", pw.display());
        files.push(PlanFile {
            logical: "pw_v5_tables.bin".to_string(),
            src: PlanSrc::Whole(pw),
        });
        for l in 1..cfg.num_hidden_layers {
            let src_path = tfq5_layer_path(dir, l);
            ensure!(src_path.is_file(), "kimi31 ship: missing {}", src_path.display());
            let gen = Tfp5SliceGenSource::build_tp(
                &src_path,
                cfg.num_experts,
                r.mi0,
                r.mi1,
                cfg.routed_expert_hidden_size,
                cfg.moe_intermediate_size,
            )?;
            files.push(PlanFile {
                logical: format!("moe_L{l:02}.tffp5"),
                src: PlanSrc::Generated(Arc::new(gen)),
            });
            presliced.push(format!("moe_L{l:02}.tffp5:mi{}..{}", r.mi0, r.mi1));
        }
    }

    let deal_s = if deal.is_empty() {
        if cfg.pack_format.is_tfq5() { TFQ5_DEAL } else { DEFAULT_DEAL }
    } else {
        deal
    };
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Kimi31.name().to_string(),
        world,
        rank,
        deal: deal_s.to_string(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile {
        logical: SHARD_FILE.to_string(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });

    Ok(RankPlan {
        format: ShardFormat::Kimi31,
        world,
        rank,
        deal: deal.to_string(),
        files,
        presliced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::Codebook;
    use crate::kimi31::config::Kimi31PackFormat;

    #[test]
    fn classify_slice_tp8_exact_rules() {
        let cfg = Kimi31Config::canonical_pro(Kimi31PackFormat::Exl3 {
            codebook: Codebook::Mcg,
            multi_core: true,
            view: CoreView::K6Compact,
        });
        let r0 = Rank::new(0, 8, &cfg).unwrap();
        let r5 = Rank::new(5, 8, &cfg).unwrap();

        // Vision: rank 0 only
        assert_eq!(classify_slice("vision_tower.encoder.blocks.0.wo.weight", "BF16", &[1024, 1536], &cfg, &r0), SliceAction::Whole);
        assert_eq!(classify_slice("vision_tower.encoder.blocks.0.wo.weight", "BF16", &[1024, 1536], &cfg, &r5), SliceAction::Skip);

        // Routed experts EP: rank 0 owns 0..112, rank 5 owns 560..672
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis", "I16", &[224, 192, 32], &cfg, &r0), SliceAction::Whole);
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis", "I16", &[224, 192, 32], &cfg, &r5), SliceAction::Skip);
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.experts.560.w1.trellis", "I16", &[224, 192, 32], &cfg, &r5), SliceAction::Whole);

        // KDA q_proj EXL3 trellis [7168/16=448, 12288/16=768, 96]: rank 5 gets nb 480..576
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.q_proj.trellis", "I16", &[448, 768, 96], &cfg, &r5), SliceAction::Dim1(480, 576));
        // KDA o_proj EXL3 trellis [12288/16=768, 7168/16=448, 96]: rank 5 gets kb 480..576
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.o_proj.trellis", "I16", &[768, 448, 96], &cfg, &r5), SliceAction::Dim0(480, 576));
        // KDA A_log [128]: rank 5 gets heads 60..72
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.A_log", "F32", &[128], &cfg, &r5), SliceAction::Dim0(60, 72));
        // DSA q_b_proj [96, 1152, 96]: rank 5 gets nb 720..864 (12*192/16 = 144)
        assert_eq!(classify_slice("language_model.model.layers.3.self_attn.q_b_proj.trellis", "I16", &[96, 1152, 96], &cfg, &r5), SliceAction::Dim1(720, 864));
        // DSA indexer replicated
        assert_eq!(classify_slice("language_model.model.layers.3.self_attn.indexer.wq_b.weight", "BF16", &[4096, 1536], &cfg, &r5), SliceAction::Whole);
        // Shared experts EXL3
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.trellis", "I16", &[448, 384, 96], &cfg, &r5), SliceAction::Dim1(240, 288));
        // Vocab-sharded lm_head EXL3
        assert_eq!(classify_slice("language_model.lm_head.trellis", "I16", &[448, 10240, 96], &cfg, &r5), SliceAction::Dim1(6400, 7680));

        // AsymTfq5 + ModelOpt NVFP4 slicing rules:
        let tcfg = Kimi31Config::canonical_pro(Kimi31PackFormat::AsymTfq5);
        // KDA q_proj NVFP4 U8 [12288, 3584] -> col-split Dim0(7680, 9216); weight_scale [12288, 448] -> Dim0(7680, 9216); weight_scale_2 -> Whole
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.q_proj.weight", "U8", &[12288, 3584], &tcfg, &r5), SliceAction::Dim0(7680, 9216));
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", &[12288, 448], &tcfg, &r5), SliceAction::Dim0(7680, 9216));
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.q_proj.weight_scale_2", "F32", &[1], &tcfg, &r5), SliceAction::Whole);
        // KDA o_proj NVFP4 U8 [7168, 6144] -> row-split Dim1(3840, 4608); weight_scale [7168, 768] -> Dim1(480, 576)
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.o_proj.weight", "U8", &[7168, 6144], &tcfg, &r5), SliceAction::Dim1(3840, 4608));
        assert_eq!(classify_slice("language_model.model.layers.0.self_attn.o_proj.weight_scale", "F8_E4M3", &[7168, 768], &tcfg, &r5), SliceAction::Dim1(480, 576));
        // TFQ5 pre-sliced router gate.weight & routed_down/up along H/8 = 896 (rank 5 -> 4480..5376)
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.gate.weight", "BF16", &[896, 7168], &tcfg, &r5), SliceAction::Dim1(4480, 5376));
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight", "BF16", &[3584, 7168], &tcfg, &r5), SliceAction::Dim1(4480, 5376));
        assert_eq!(classify_slice("language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight", "BF16", &[7168, 3584], &tcfg, &r5), SliceAction::Dim0(4480, 5376));
    }

    #[test]
    fn multi_core_k6_pack_and_shard_plan_roundtrip() {
        let dir = std::env::temp_dir().join(format!("kimi31_mc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Write cuteafd-mc.json + config.json + config.k6.json
        std::fs::write(dir.join("cuteafd-mc.json"), r#"{"schema":"cuteafd-mc-v1"}"#).unwrap();
        let cfg_j = serde_json::json!({
            "model_type": "kimi_k31",
            "quantization_config": {"quant_method": "exl3", "bits": 2.0, "core_bits": 6},
            "text_config": {
                "model_type": "kimi_linear",
                "hidden_size": 7168,
                "intermediate_size": 33792,
                "num_hidden_layers": 93,
                "num_attention_heads": 96,
                "num_key_value_heads": 96,
                "attn_res_block_size": 12,
                "routed_expert_hidden_size": 3584,
                "moe_intermediate_size": 3072,
                "num_experts": 896,
                "num_experts_per_token": 16,
                "num_shared_experts": 2,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_j).unwrap()).unwrap();
        std::fs::write(dir.join("config.k6.json"), serde_json::to_vec(&cfg_j).unwrap()).unwrap();

        // Synthesize 1 tiny safetensors shard referenced by model.k6.safetensors.index.json
        let e0_tr = vec![0x11u8; 2 * 2 * 32 * 2];
        let e560_tr = vec![0x22u8; 2 * 2 * 32 * 2];
        let vis_w = vec![0x33u8; 4 * 4 * 2];
        let norm_w = vec![0x44u8; 7168 * 2];
        let mut tmap: BTreeMap<String, safetensors::tensor::TensorView<'_>> = BTreeMap::new();
        tmap.insert(
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::I16, vec![2, 2, 32], &e0_tr).unwrap(),
        );
        tmap.insert(
            "language_model.model.layers.1.block_sparse_moe.experts.560.w1.trellis".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::I16, vec![2, 2, 32], &e560_tr).unwrap(),
        );
        tmap.insert(
            "vision_tower.encoder.blocks.0.wo.weight".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![4, 4], &vis_w).unwrap(),
        );
        tmap.insert(
            "language_model.model.norm.weight".into(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![7168], &norm_w).unwrap(),
        );
        let st_bytes = safetensors::serialize(&tmap, None).unwrap();
        std::fs::write(dir.join("model-k6-00001.safetensors"), &st_bytes).unwrap();
        let idx = serde_json::json!({
            "weight_map": {
                "language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis": "model-k6-00001.safetensors",
                "language_model.model.layers.1.block_sparse_moe.experts.560.w1.trellis": "model-k6-00001.safetensors",
                "vision_tower.encoder.blocks.0.wo.weight": "model-k6-00001.safetensors",
                "language_model.model.norm.weight": "model-k6-00001.safetensors"
            }
        });
        std::fs::write(dir.join("model.k6.safetensors.index.json"), serde_json::to_vec(&idx).unwrap()).unwrap();

        let p0 = plan_rank_with_view(&dir, 8, 0, DEFAULT_DEAL, Some(CoreView::K6Compact)).unwrap();
        let p5 = plan_rank_with_view(&dir, 8, 5, DEFAULT_DEAL, Some(CoreView::K6Compact)).unwrap();
        let t0 = p0.tensors().unwrap();
        let t5 = p5.tensors().unwrap();
        // Rank 0 gets expert 0, vision, norm (NOT expert 560)
        assert!(t0.contains("language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis"));
        assert!(!t0.contains("language_model.model.layers.1.block_sparse_moe.experts.560.w1.trellis"));
        assert!(t0.contains("vision_tower.encoder.blocks.0.wo.weight"));
        assert!(t0.contains("language_model.model.norm.weight"));
        // Rank 5 gets expert 560, norm (NOT expert 0, NOT vision)
        assert!(!t5.contains("language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis"));
        assert!(t5.contains("language_model.model.layers.1.block_sparse_moe.experts.560.w1.trellis"));
        assert!(!t5.contains("vision_tower.encoder.blocks.0.wo.weight"));
        assert!(t5.contains("language_model.model.norm.weight"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
