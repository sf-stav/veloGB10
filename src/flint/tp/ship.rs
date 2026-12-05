//! Per-rank shard shipping (`ShardFormat::Flint`) for Velo-Fabric multi-node clusters.
//!
//! Produces a standard `crate::shard_plan::RankPlan` for `(world, rank)` supporting BOTH:
//!   - `RecursiveSI/flint-v1.1-nvfp4` (`ModelOptNvfp4`)
//!   - `RecursiveSI/flint-v1.1` (`StockBf16`)
//! Streams ONLY the bytes rank `rank` needs into the cluster's content-addressed `blobs/<sha256>` cache:
//!   - Attention `q_proj` / `softmax_offset` / `o_proj` sliced to `[h0, h0 + nh)`, `k_proj` / `v_proj`
//!     sliced to `[kv0, kv0 + nkv)`.
//!   - Dense MLPs (`L0..=1`) sliced to `[d0, d1)`.
//!   - Shared Experts (`L2..=48`) sliced to `[s0, s1)`.
//!   - Routed Experts (`L2..=48`) filtered whole by Expert Parallelism `[e0, e1)` (zero strided 12,032-expert split!).
//!   - `lm_head` sliced to vocab band `[v0, v0 + vn)`.

use super::shard::{Rank, HEAD_DIM};
use crate::flint::config::FlintConfig;
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DEFAULT_DEAL: &str = "flint-ep-tp-v1";
const MAX_SEG_BYTES: u64 = 2 << 30; // 2 GiB segments for parallel RoCEv2 shipping & blob dedup

pub fn applies(dir: &Path, world: usize) -> bool {
    if !matches!(world, 2 | 3 | 4 | 6 | 8) {
        return false;
    }
    FlintConfig::is_flint_dir(dir) && !crate::flint::tfq5::is_asym_tfq5_dir(dir)
}

fn dtype_bytes(dt: &str) -> Result<usize> {
    Ok(match dt {
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        "F64" | "I64" | "U64" => 8,
        o => bail!("flint ship: unsupported dtype {o}"),
    })
}

enum SliceAction {
    Skip,
    Whole,
    RowRange(usize, usize),
    ColRange2D(usize, usize),
}

fn col_range_for_dtype(dtype: &str, suffix: &str, c0: usize, c1: usize) -> SliceAction {
    if suffix == "weight_scale" {
        SliceAction::ColRange2D(c0 / 16, c1 / 16)
    } else if dtype == "U8" {
        // NVFP4 packed E2M1 codes: 2 columns per byte
        SliceAction::ColRange2D(c0 / 2, c1 / 2)
    } else {
        SliceAction::ColRange2D(c0, c1)
    }
}

fn classify_slice(name: &str, dtype: &str, _shape: &[usize], cfg: &FlintConfig, r: &Rank) -> SliceAction {
    // Vocab-parallel lm_head
    if name == "lm_head.weight" || name == "lm_head.weight_scale" {
        return SliceAction::RowRange(r.v0, r.v0 + r.vn);
    }
    if !name.starts_with("model.layers.") {
        return SliceAction::Whole;
    }
    let Some(rest) = name.strip_prefix("model.layers.") else { return SliceAction::Whole };
    let Some((ls, tail)) = rest.split_once('.') else { return SliceAction::Whole };
    let Ok(l) = ls.parse::<usize>() else { return SliceAction::Whole };

    // Norms, routers, scalar scale_2 / input_scale replicated
    if tail.contains("layernorm")
        || tail.starts_with("mlp.gate.")
        || tail.ends_with(".weight_scale_2")
        || tail.ends_with(".input_scale")
        || tail == "self_attn.q_norm.weight"
        || tail == "self_attn.k_norm.weight"
    {
        return SliceAction::Whole;
    }

    // Attention projections & learned sinks
    if let Some(at) = tail.strip_prefix("self_attn.") {
        if at == "softmax_offset" {
            return SliceAction::RowRange(r.h0, r.h0 + r.nh);
        }
        if at == "q_proj.weight" || at == "q_proj.weight_scale" {
            return SliceAction::RowRange(r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
        }
        if at == "k_proj.weight" || at == "k_proj.weight_scale"
            || at == "v_proj.weight" || at == "v_proj.weight_scale"
        {
            return SliceAction::RowRange(r.kv0 * HEAD_DIM, (r.kv0 + r.nkv) * HEAD_DIM);
        }
        if let Some(suf) = at.strip_prefix("o_proj.") {
            if suf == "weight" || suf == "weight_scale" {
                return col_range_for_dtype(dtype, suf, r.h0 * HEAD_DIM, (r.h0 + r.nh) * HEAD_DIM);
            }
        }
        return SliceAction::Whole;
    }

    // Dense MLP (layers 0..=1)
    if cfg.is_dense_layer(l) && tail.starts_with("mlp.") {
        if matches!(
            tail,
            "mlp.gate_proj.weight" | "mlp.gate_proj.weight_scale"
            | "mlp.up_proj.weight" | "mlp.up_proj.weight_scale"
        ) {
            return SliceAction::RowRange(r.d0, r.d1);
        }
        if let Some(suf) = tail.strip_prefix("mlp.down_proj.") {
            if suf == "weight" || suf == "weight_scale" {
                return col_range_for_dtype(dtype, suf, r.d0, r.d1);
            }
        }
        return SliceAction::Whole;
    }

    // Shared expert (layers 2..=48)
    if let Some(sh) = tail.strip_prefix("mlp.shared_expert.") {
        if matches!(
            sh,
            "gate_proj.weight" | "gate_proj.weight_scale"
            | "up_proj.weight" | "up_proj.weight_scale"
        ) {
            return SliceAction::RowRange(r.s0, r.s1);
        }
        if let Some(suf) = sh.strip_prefix("down_proj.") {
            if suf == "weight" || suf == "weight_scale" {
                return col_range_for_dtype(dtype, suf, r.s0, r.s1);
            }
        }
        return SliceAction::Whole;
    }

    // Routed experts: Expert Parallelism `[e0, e1)` across both ModelOptNvfp4 & StockBf16
    if let Some(exp) = tail.strip_prefix("mlp.experts.") {
        if let Some((es, _)) = exp.split_once('.') {
            if let Ok(e_id) = es.parse::<usize>() {
                return if e_id >= r.e0 && e_id < r.e1 { SliceAction::Whole } else { SliceAction::Skip };
            }
        }
    }

    SliceAction::Whole
}

pub fn plan_rank(dir: &Path, world: usize, rank: usize, deal: &str) -> Result<RankPlan> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8) && rank < world, "flint ship: invalid rank {rank}/{world}");
    let cfg = FlintConfig::load(dir)?;
    let r = Rank::new(rank, world, &cfg)?;

    let mut files: Vec<PlanFile> = Vec::new();
    let mut presliced: Vec<String> = Vec::new();

    for fname in [
        "config.json",
        "generation_config.json",
        "hf_quant_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            files.push(PlanFile { logical: fname.to_string(), src: PlanSrc::Whole(p) });
        }
    }

    let mut st_files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read_dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    st_files.sort();
    ensure!(!st_files.is_empty(), "flint ship: no *.safetensors in {}", dir.display());

    let mut segments: Vec<Vec<Piece>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;

    for st_path in &st_files {
        let hdr = crate::exl3::shard_header(&st_path.to_string_lossy())?;
        let mut ents: Vec<(&String, &crate::exl3::HdrEntry)> = hdr.iter().collect();
        ents.sort_by_key(|(_, e)| e.offset);

        for (name, e) in ents {
            let eb = dtype_bytes(&e.dtype)? as u64;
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
                SliceAction::RowRange(a, b) => {
                    ensure!(a <= b && b <= e.shape[0], "flint ship: {name} row [{a},{b}) > {}", e.shape[0]);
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
                    ensure!(e.shape.len() == 2 && c0 <= c1 && c1 <= e.shape[1], "flint ship: {name} col [{c0},{c1}) vs {:?}", e.shape);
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
        let logical = format!("seg/flint-r{rank}-{idx:03}.safetensors");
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
        format: ShardFormat::Flint.name().into(),
        world,
        rank,
        deal: deal_s.into(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        presliced: presliced.clone(),
    };
    files.push(PlanFile { logical: SHARD_FILE.into(), src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?) });

    let mut seen = BTreeSet::new();
    for f in &files {
        ensure!(seen.insert(f.logical.clone()), "flint ship: duplicate logical path {}", f.logical);
    }

    Ok(RankPlan {
        format: ShardFormat::Flint,
        world,
        rank,
        deal: deal_s.into(),
        files,
        presliced,
    })
}
