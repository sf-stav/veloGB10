//! `minicpm5::serve::metrics` — Prometheus exposition (`velogb10_minicpm5_*`) + health liveness.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub static WORKER_ALIVE: AtomicBool = AtomicBool::new(false);
pub static REQS_TOTAL: AtomicU64 = AtomicU64::new(0);
pub static REQS_ACTIVE: AtomicU64 = AtomicU64::new(0);
pub static REQS_QUEUED: AtomicU64 = AtomicU64::new(0);
pub static PROMPT_TOKS: AtomicU64 = AtomicU64::new(0);
pub static GEN_TOKS: AtomicU64 = AtomicU64::new(0);
pub static SPEC_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static SPEC_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static SPEC_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static FALLBACK_FULL_LOGITS: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_MISSES: AtomicU64 = AtomicU64::new(0);

pub fn render_prometheus() -> String {
    let (g_live, g_hits, g_misses, g_evicts) = crate::minicpm5::gpu::graph::metrics();
    let (tp_reds, tp_bytes) = crate::minicpm5::tp::xport::counts();
    let mut s = crate::metrics::render(WORKER_ALIVE.load(Ordering::Relaxed));
    s.push_str(&format!(
        "\n# HELP velogb10_minicpm5_worker_alive MiniCPM5 worker liveness\n\
         # TYPE velogb10_minicpm5_worker_alive gauge\n\
         velogb10_minicpm5_worker_alive {}\n\
         velogb10_minicpm5_requests_total {}\n\
         velogb10_minicpm5_requests_active {}\n\
         velogb10_minicpm5_requests_queued {}\n\
         velogb10_minicpm5_prompt_tokens_total {}\n\
         velogb10_minicpm5_generated_tokens_total {}\n\
         velogb10_minicpm5_spec_rounds_total {}\n\
         velogb10_minicpm5_spec_drafted_total {}\n\
         velogb10_minicpm5_spec_accepted_total {}\n\
         velogb10_minicpm5_vp_full_fallback_total {}\n\
         velogb10_minicpm5_prefix_cache_hits_total {}\n\
         velogb10_minicpm5_prefix_cache_misses_total {}\n\
         velogb10_minicpm5_graphs_live {}\n\
         velogb10_minicpm5_graph_hits_total {}\n\
         velogb10_minicpm5_graph_misses_total {}\n\
         velogb10_minicpm5_graph_evicts_total {}\n\
         velogb10_minicpm5_tp_reduces_total {}\n\
         velogb10_minicpm5_tp_bytes_total {}\n",
        u8::from(WORKER_ALIVE.load(Ordering::Relaxed)),
        REQS_TOTAL.load(Ordering::Relaxed),
        REQS_ACTIVE.load(Ordering::Relaxed),
        REQS_QUEUED.load(Ordering::Relaxed),
        PROMPT_TOKS.load(Ordering::Relaxed),
        GEN_TOKS.load(Ordering::Relaxed),
        SPEC_ROUNDS.load(Ordering::Relaxed),
        SPEC_DRAFTED.load(Ordering::Relaxed),
        SPEC_ACCEPTED.load(Ordering::Relaxed),
        FALLBACK_FULL_LOGITS.load(Ordering::Relaxed),
        PREFIX_HITS.load(Ordering::Relaxed),
        PREFIX_MISSES.load(Ordering::Relaxed),
        g_live, g_hits, g_misses, g_evicts,
        tp_reds, tp_bytes,
    ));
    s
}
