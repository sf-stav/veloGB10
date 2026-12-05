//! `ergo::boot` — Structured `boot_report` startup banner and progress bars for Ergo
//! (zero bare `println!`/`eprintln!`, 100% Wave A parity with Inkling-2 / Gemma-4 / DSV4.1).

use super::config::{ErgoConfig, ErgoDsparkConfig, ErgoOptions, ErgoPackKind};

/// Emit the Ergo startup census banner through `crate::boot_report` / `crate::rprintln!`.
pub fn log_startup_banner(
    cfg: &ErgoConfig,
    opts: &ErgoOptions,
    pack_kind: ErgoPackKind,
    dspark_cfg: Option<&ErgoDsparkConfig>,
    rank: usize,
    world: usize,
    host_bind: Option<&str>,
) {
    if rank != 0 {
        return;
    }
    let (total_p, active_p) = cfg.param_counts();
    let total_b = (total_p as f64) / 1e9;
    let active_b = (active_p as f64) / 1e9;
    let pack_label = match pack_kind {
        ErgoPackKind::Mxfp4Native => "MXFP4",
        ErgoPackKind::Tfq5 => "TFQ5",
    };
    let draft_desc = match dspark_cfg {
        Some(dc) => format!(
            "Ergo-DSpark ({}L, block={}, SWA={}, dtype={}, head={}, tau={:.2}, top_s={}, spectr={}, budget={})",
            dc.num_hidden_layers,
            dc.block_size,
            dc.sliding_window,
            opts.draft_dtype.as_str(),
            opts.draft_head_dtype.as_str(),
            opts.draft_conf_tau,
            opts.markov_top_s,
            if opts.spectr { "on" } else { "off" },
            opts.tree_budget,
        ),
        None => "off".to_string(),
    };
    crate::rprintln!(
        "[ergo] Amazon-FMR/Ergo ({:.1}B total / {:.2}B active, {}L [{} dense + {} {} MoE {}x top-{}], H={}, {}Q/{}KV HD={})",
        total_b,
        active_b,
        cfg.num_hidden_layers,
        cfg.num_dense_blocks,
        cfg.num_hidden_layers - cfg.num_dense_blocks,
        pack_label,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    );
    crate::rprintln!(
        "[ergo] runtime: TP={} pack={} layout={} ep_mirror={} tfq5_pf={} dense={} head={} kv={} max_seq={} lanes={} ulysses_min={} graphs={} stage_cache={} draft=[{}]",
        world,
        pack_kind.as_str(),
        opts.moe_layout.as_str(),
        opts.ep_mirror,
        opts.tfq5_prefill.as_str(),
        opts.dense_dtype.as_str(),
        opts.resolved_head_dtype().as_str(),
        opts.kv_dtype.as_str(),
        opts.max_seq_len,
        opts.max_lanes,
        opts.ulysses_min_tokens,
        if opts.cuda_graphs { "on" } else { "off" },
        opts.stage_cache,
        draft_desc,
    );
    if let Some(addr) = host_bind {
        crate::rprintln!("[ergo] serving OpenAI API on http://{addr}");
    }
}

/// Helper to build a `boot_report::Progress` bar for parallel layer loading.
pub fn layer_load_progress(total_layers: usize, rank: usize) -> Option<crate::boot_report::Progress> {
    if rank == 0 {
        Some(crate::boot_report::Progress::new(
            "ergo load layers",
            total_layers as u64,
            crate::boot_report::Unit::Items("layers"),
        ))
    } else {
        None
    }
}
