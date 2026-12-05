//! Startup configuration banner rows for `FlintForCausalLM` (`src/startup.rs`).

use super::config::{FlintConfig, PackFormat};
use super::tp::shard::Rank;
use std::path::Path;

pub fn config_rows(dir: &Path, tp_world: Option<usize>) -> Option<Vec<(String, String)>> {
    if !FlintConfig::is_flint_dir(dir) {
        return None;
    }
    let cfg = FlintConfig::load(dir).ok()?;
    let world = tp_world.unwrap_or(1).max(1);
    let mut rows = Vec::new();
    rows.push((
        "flint arch".into(),
        format!(
            "{}L ({} dense + {} MoE E={} top-{} + shared={}), {}Q/{}KV HD={} ({} full NoPE + {} SWA={} RoPE + learned sinks), V={}",
            cfg.num_hidden_layers,
            cfg.mlp_only_layers.len(),
            cfg.num_hidden_layers - cfg.mlp_only_layers.len(),
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.shared_expert_intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.num_full_layers(),
            cfg.num_sliding_layers(),
            cfg.sliding_window,
            cfg.vocab_size,
        ),
    ));
    let fmt_desc = match cfg.pack_format {
        PackFormat::ModelOptNvfp4 => "RecursiveSI/flint-v1.1-nvfp4 (ModelOpt W4A16_NVFP4 F128 + BF16 embed/router/sinks)",
        PackFormat::StockBf16 => "RecursiveSI/flint-v1.1 (Stock BF16 -> 0-ULP lossless BF12 B32, -25% DRAM)",
        PackFormat::AsymTfq5 => "Flint-v1.1-Asym-TFQ5-3.0bpw (PWV5+TFP5 v5 2.5/3.0/3.5 bpw SwiGLU MoE + BF16 trunk: bf12-lossless | nvfp4)",
    };
    rows.push(("flint format".into(), fmt_desc.into()));
    if let Ok(r0) = Rank::new(0, world, &cfg) {
        rows.push(("flint shard".into(), r0.describe()));
    }
    Some(rows)
}

pub fn speculation_row(dir: &Path, mtp: Option<&str>, draft_dir: Option<&str>) -> Option<String> {
    if !FlintConfig::is_flint_dir(dir) {
        return None;
    }
    if matches!(mtp, Some("off" | "0" | "false" | "none")) {
        return Some("off (--mtp off)".into());
    }
    if let Some(dd) = draft_dir.filter(|s| !s.trim().is_empty()) {
        return Some(format!(
            "Flint-DFlash2 ({dd}) + copy-span (Tier-1 + Tier-2 COPYPF) — CUDA-Graphed T>=0 exact Real-Q Leviathan + mtp_reprobe"
        ));
    }
    Some("copy-span (Tier-1 + Tier-2 COPYPF) + suffix-automaton + history-drafts (exact lossless T>=0 Leviathan + mtp_reprobe)".into())
}
