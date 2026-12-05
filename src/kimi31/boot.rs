//! Startup configuration banner rows for `moonshotai/Kimi-K3.1-Pro` (`src/startup.rs`).

use super::config::Kimi31Config;
use super::tp::shard::Rank;
use std::path::Path;

pub fn config_rows(dir: &Path, tp_world: Option<usize>) -> Option<Vec<(String, String)>> {
    if !Kimi31Config::is_kimi31_dir(dir) {
        return None;
    }
    let cfg = Kimi31Config::load(dir, None).ok()?;
    let world = tp_world.unwrap_or(1).max(1);
    let mut rows = Vec::new();
    rows.push((
        "kimi31 arch".into(),
        format!(
            "{}L ({} KDA + {} Gated NoPE MLA/DSA topk={}), Block AttnRes (block={}), Latent MoE ({}->{}->{} E={} top-{}, shared={}), V={}",
            cfg.num_hidden_layers,
            cfg.kda.kda_layers.len(),
            cfg.dsa.dsa_layers.len(),
            cfg.dsa.index_topk,
            cfg.attn_res_block_size,
            cfg.hidden_size,
            cfg.routed_expert_hidden_size,
            cfg.hidden_size,
            cfg.num_experts,
            cfg.num_experts_per_token,
            cfg.num_shared_experts,
            cfg.vocab_size,
        ),
    ));
    rows.push(("kimi31 format".into(), cfg.pack_format.label().into()));
    if let Ok(r0) = Rank::new(0, world, &cfg) {
        rows.push(("kimi31 shard".into(), r0.describe()));
    }
    Some(rows)
}

pub fn speculation_row(dir: &Path, mtp: Option<&str>, draft_dir: Option<&str>) -> Option<String> {
    if !Kimi31Config::is_kimi31_dir(dir) {
        return None;
    }
    if matches!(mtp, Some("off" | "0" | "false" | "none")) {
        return Some("off (--mtp off)".into());
    }
    if let Some(dd) = draft_dir.filter(|s| !s.trim().is_empty() && *s != "unset") {
        return Some(format!(
            "Kimi-DSpark ({dd}) + copy-span + suffix-automaton + history-drafts — CUDA-Graphed T>=0 exact Leviathan + mtp_reprobe"
        ));
    }
    Some("copy-span + suffix-automaton + history-drafts (CUDA-Graphed exact lossless T>=0 Leviathan + mtp_reprobe)".into())
}
