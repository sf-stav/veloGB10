//! `minicpm5::tp::ship` — Per-rank cluster shard planner (`ShardFormat::MiniCpm5`)
//! for Velo-Fabric `--ship-shards` / `--sync-only` distribution across `TP ∈ {2, 3, 4, 6, 8}`.
//!
//! Because `MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw` is only `7.82 GB` total (`5.17 GB` MoE +
//! `2.65 GB` non-MoE), shipping the full `Asym-TFQ5` pack under `Dyn-EP` takes `< 0.5 s` over
//! 200 GbE RoCEv2, while `StaticEp` slices each rank's exact owned experts and `non-MoE` shards!

use super::shard::{MiniCpm5Rank, SUPPORTED_WORLDS};
use crate::minicpm5::config::{
    is_minicpm5_dir, MiniCpm5Config, MiniCpm5Index, MiniCpm5MoeLayout, MiniCpm5PackKind,
    MiniCpm5TensorEntry,
};
use crate::shard_plan::{
    Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE,
};
use anyhow::{bail, ensure, Result};
use std::path::Path;

pub fn deal_from_opts() -> String {
    let raw = crate::opts::get(crate::opt!("minicpm5-moe-layout")).unwrap_or_default();
    let layout = if raw.trim().is_empty() {
        MiniCpm5MoeLayout::DynEp
    } else {
        MiniCpm5MoeLayout::parse(&raw).unwrap_or(MiniCpm5MoeLayout::DynEp)
    };
    format!("minicpm5-{}", layout.as_str())
}

pub fn parse_deal(deal: &str) -> MiniCpm5MoeLayout {
    let d = deal.trim().to_ascii_lowercase();
    if d.contains("static") {
        MiniCpm5MoeLayout::StaticEp
    } else if d.contains("inner") {
        MiniCpm5MoeLayout::InnerTp
    } else {
        MiniCpm5MoeLayout::DynEp
    }
}

pub fn applies(dir: &Path, world: usize) -> bool {
    if world < 2 || !SUPPORTED_WORLDS.contains(&world) {
        return false;
    }
    if !is_minicpm5_dir(dir) {
        return false;
    }
    let Ok(cfg) = MiniCpm5Config::from_dir(dir) else { return false };
    MiniCpm5Rank::new(0, world, &cfg, MiniCpm5MoeLayout::DynEp).is_ok()
}

fn dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("minicpm5 ship: unsupported dtype {other}"),
    }
}

fn whole_piece(e: &MiniCpm5TensorEntry, src: &Path) -> Piece {
    Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: e.shape.clone(),
        src: src.to_path_buf(),
        off: e.offset,
        len: e.n_bytes as u64,
        rows: 1,
        stride: 0,
    }
}

fn row_slice_piece(e: &MiniCpm5TensorEntry, src: &Path, r0: usize, rn: usize) -> Result<Piece> {
    let eb = dtype_bytes(&e.dtype)?;
    ensure!(!e.shape.is_empty() && r0 + rn <= e.shape[0], "row_slice OOB for {}", e.name);
    let inner: usize = e.shape[1..].iter().product();
    let mut sh = e.shape.clone();
    sh[0] = rn;
    Ok(Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: sh,
        src: src.to_path_buf(),
        off: e.offset + (r0 * inner * eb) as u64,
        len: (rn * inner * eb) as u64,
        rows: 1,
        stride: 0,
    })
}

fn col_slice_piece(e: &MiniCpm5TensorEntry, src: &Path, c0: usize, cn: usize) -> Result<Piece> {
    let eb = dtype_bytes(&e.dtype)?;
    ensure!(e.shape.len() == 2, "col_slice expects 2D for {}", e.name);
    let (rows, cols) = (e.shape[0], e.shape[1]);
    ensure!(c0 + cn <= cols, "col_slice OOB for {}", e.name);
    let mut sh = e.shape.clone();
    sh[1] = cn;
    Ok(Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: sh,
        src: src.to_path_buf(),
        off: e.offset + (c0 * eb) as u64,
        len: (rows * cn * eb) as u64,
        rows: rows as u64,
        stride: (cols * eb) as u64,
    })
}

/// Build the per-rank `RankPlan` for `ShardFormat::MiniCpm5` across `TP ∈ {2, 3, 4, 6, 8}`.
pub fn plan(dir: &Path, world: usize, rank: usize, layout: MiniCpm5MoeLayout) -> Result<RankPlan> {
    let cfg = MiniCpm5Config::from_dir(dir)?;
    let pack = cfg.pack_kind(dir);
    let rk = MiniCpm5Rank::new(rank, world, &cfg, layout)?;
    let idx = MiniCpm5Index::open(dir)?;
    let hd = cfg.head_dim;
    let q_mult = if cfg.use_gated_attention { 2 } else { 1 };

    let mut pieces: Vec<Piece> = Vec::new();
    let mut presliced: Vec<String> = Vec::new();

    for (name, e) in &idx.entries {
        let src = dir.join(&e.shard);
        if name == "lm_head.weight" {
            pieces.push(row_slice_piece(e, &src, rk.v0, rk.vn)?);
            presliced.push(name.clone());
        } else if name == "model.embed_tokens.weight" || name == "model.norm.weight" {
            pieces.push(whole_piece(e, &src));
        } else if name.ends_with(".self_attn.q_proj.weight") {
            pieces.push(row_slice_piece(e, &src, rk.q_h0 * q_mult * hd, rk.q_hn * q_mult * hd)?);
            presliced.push(name.clone());
        } else if name.ends_with(".self_attn.k_proj.weight") || name.ends_with(".self_attn.v_proj.weight") {
            pieces.push(row_slice_piece(e, &src, rk.kv_h0 * hd, rk.kv_hn * hd)?);
            presliced.push(name.clone());
        } else if name.ends_with(".self_attn.o_proj.weight") {
            pieces.push(col_slice_piece(e, &src, rk.q_h0 * hd, rk.q_hn * hd)?);
            presliced.push(name.clone());
        } else if name.contains(".mlp.shared_experts.gate_proj.") || name.contains(".mlp.shared_experts.up_proj.") {
            pieces.push(row_slice_piece(e, &src, rk.sh_i0, rk.sh_in)?);
            presliced.push(name.clone());
        } else if name.contains(".mlp.shared_experts.down_proj.") {
            pieces.push(col_slice_piece(e, &src, rk.sh_i0, rk.sh_in)?);
            presliced.push(name.clone());
        } else if name.starts_with("model.layers.0.mlp.gate_proj.") || name.starts_with("model.layers.0.mlp.up_proj.") {
            pieces.push(row_slice_piece(e, &src, rk.l0_i0, rk.l0_in)?);
            presliced.push(name.clone());
        } else if name.starts_with("model.layers.0.mlp.down_proj.") {
            pieces.push(col_slice_piece(e, &src, rk.l0_i0, rk.l0_in)?);
            presliced.push(name.clone());
        } else if let Some(rest) = name.split(".mlp.experts.").nth(1) {
            // Raw BF16 expert tensor: filter by [e_lo..e_hi)
            let eid: usize = rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
            if eid >= rk.e_lo && eid < rk.e_hi {
                pieces.push(whole_piece(e, &src));
            }
        } else {
            // Norms, routers, biases -> replicated (tiny)
            pieces.push(whole_piece(e, &src));
        }
    }

    let mut files: Vec<PlanFile> = Vec::new();
    files.push(PlanFile {
        logical: "model.safetensors".into(),
        src: PlanSrc::Segment(pieces),
    });

    // Companion files: config, tokenizer, generation_config, chat_template, plus TFQ5 files!
    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "quant_manifest.json",
        "quantization_config.json",
        "expert_routing_profile.json",
    ] {
        let p = dir.join(fname);
        if p.is_file() {
            files.push(PlanFile { logical: fname.into(), src: PlanSrc::Whole(p) });
        }
    }
    if pack == MiniCpm5PackKind::AsymTfq5 {
        let pw = dir.join("pw_v5_tables.bin");
        if pw.is_file() {
            files.push(PlanFile { logical: "pw_v5_tables.bin".into(), src: PlanSrc::Whole(pw) });
        }
        for l in cfg.first_k_dense_replace..cfg.num_hidden_layers {
            let fname = format!("moe_L{l:02}.tffp5");
            let p = dir.join(&fname);
            if p.is_file() {
                files.push(PlanFile { logical: fname, src: PlanSrc::Whole(p) });
            }
        }
    }

    let deal = format!("minicpm5-{}", layout.as_str());
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::MiniCpm5.name().into(),
        world,
        rank,
        deal: deal.clone(),
        source_model: dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "minicpm5".into()),
        presliced: presliced.clone(),
    };
    files.push(PlanFile {
        logical: SHARD_FILE.into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });

    Ok(RankPlan {
        format: ShardFormat::MiniCpm5,
        world,
        rank,
        deal,
        files,
        presliced,
    })
}
