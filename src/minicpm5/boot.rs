//! `minicpm5::boot` — Structured startup banner & UMA/topology summary.

use super::config::{MiniCpm5Config, MiniCpm5DwarpConfig, MiniCpm5Options, MiniCpm5PackKind};

pub fn log_startup_banner(
    cfg: &MiniCpm5Config,
    opts: &MiniCpm5Options,
    pack_kind: MiniCpm5PackKind,
    dwarp: Option<&MiniCpm5DwarpConfig>,
    rank: usize,
    world: usize,
    bind_addr: Option<&str>,
) {
    let dw_str = match dwarp {
        Some(dc) => format!(
            "{} ({}L, B={}, draft={}, head={}, edit={}, tree={}, verify={}, tau={:.2})",
            if dc.is_dwarp_v1() { "DWarp-v1" } else { "DSpark" },
            dc.num_hidden_layers,
            if opts.draft_block == 0 { dc.block_size } else { opts.draft_block },
            opts.draft_dtype.as_str(),
            opts.draft_head_dtype.as_str(),
            if opts.draft_edit { "on" } else { "off" },
            if opts.draft_tree { "on" } else { "off" },
            if opts.block_verify { "block" } else { "token" },
            opts.draft_conf_tau,
        ),
        None => format!("off (suffix_draft only, verify={})", if opts.block_verify { "block" } else { "token" }),
    };
    crate::rprintln!(
        "[minicpm5] rank={rank}/{world} pack={} L={} ({} dense + {} MoE E={}x{}k{}) H={} Q/KV={}/{} dense={} head={} kv={} moe_layout={} wire={} max_seq={} max_lanes={} drafter=[{}] bind={}",
        pack_kind.as_str(),
        cfg.num_hidden_layers,
        cfg.first_k_dense_replace,
        cfg.num_moe_layers(),
        cfg.n_routed_experts,
        cfg.moe_intermediate_size,
        cfg.num_experts_per_tok,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        opts.dense_dtype.as_str(),
        opts.head_dtype.as_str(),
        opts.kv_dtype.as_str(),
        opts.moe_layout.as_str(),
        if opts.wire_bf16 { "bf16" } else { "fp32" },
        opts.max_seq_len,
        opts.max_lanes,
        dw_str,
        bind_addr.unwrap_or("node"),
    );
}
