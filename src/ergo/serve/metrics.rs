//! `ergo::serve::metrics` — Prometheus `/metrics` exposition for `Amazon-FMR/Ergo`,
//! combining shared engine metrics (`crate::metrics::render`) with `velogb10_ergo_*` counters
//! and gauges (strict `# HELP` / `# TYPE` parity across all model families).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static START: OnceLock<Instant> = OnceLock::new();
static SERVING: AtomicBool = AtomicBool::new(false);
static WORKER_ALIVE: AtomicBool = AtomicBool::new(false);

pub static REQ_OK: AtomicU64 = AtomicU64::new(0);
pub static REQ_BAD: AtomicU64 = AtomicU64::new(0);
pub static REQ_ERR: AtomicU64 = AtomicU64::new(0);
pub static REQ_CANCELLED: AtomicU64 = AtomicU64::new(0);
pub static REQ_STREAMED: AtomicU64 = AtomicU64::new(0);
pub static REQ_NONSTREAMED: AtomicU64 = AtomicU64::new(0);
pub static REQ_JSON_SCHEMA: AtomicU64 = AtomicU64::new(0);
pub static PROMPT_TOKENS: AtomicU64 = AtomicU64::new(0);
pub static GEN_TOKENS: AtomicU64 = AtomicU64::new(0);
pub static ACTIVE_LANES: AtomicU64 = AtomicU64::new(0);
pub static QUEUED_REQS: AtomicU64 = AtomicU64::new(0);
pub static THINK_BUDGET_HITS: AtomicU64 = AtomicU64::new(0);
pub static LOOP_DETECT_HITS: AtomicU64 = AtomicU64::new(0);
pub static TP_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static TP_IDLE_NOPS: AtomicU64 = AtomicU64::new(0);

pub fn mark_started() {
    let _ = START.set(Instant::now());
    SERVING.store(true, Ordering::Relaxed);
    WORKER_ALIVE.store(true, Ordering::Relaxed);
}

pub fn set_worker_alive(alive: bool) {
    WORKER_ALIVE.store(alive, Ordering::Relaxed);
}

pub fn is_worker_alive() -> bool {
    WORKER_ALIVE.load(Ordering::Relaxed)
}

fn row(o: &mut String, name: &str, help: &str, kind: &str, v: u64) {
    let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}");
}

/// Render Ergo-specific Prometheus metrics section.
pub fn render_ergo_section() -> String {
    let mut o = String::new();
    row(&mut o, "velogb10_ergo_serving", "1 when Amazon-FMR/Ergo server is active.", "gauge", u64::from(SERVING.load(Ordering::Relaxed)));
    row(&mut o, "velogb10_ergo_worker_alive", "1 when Ergo GPU worker loop is alive.", "gauge", u64::from(is_worker_alive()));
    if let Some(t) = START.get() {
        let _ = writeln!(
            o,
            "# HELP velogb10_ergo_uptime_seconds Seconds since Ergo server started.\n# TYPE velogb10_ergo_uptime_seconds gauge\nvelogb10_ergo_uptime_seconds {:.1}",
            t.elapsed().as_secs_f64()
        );
    }
    row(&mut o, "velogb10_ergo_lanes_active", "Active concurrent Ergo decoding lanes.", "gauge", ACTIVE_LANES.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_waiting", "Queued requests awaiting a lane.", "gauge", QUEUED_REQS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_requests_ok_total", "Completed Ergo requests.", "counter", REQ_OK.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_requests_bad_total", "HTTP 400 requests.", "counter", REQ_BAD.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_requests_err_total", "HTTP 500 engine failures.", "counter", REQ_ERR.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_requests_cancelled_total", "Client-cancelled requests.", "counter", REQ_CANCELLED.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_streamed_total", "Streamed SSE requests.", "counter", REQ_STREAMED.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_nonstreamed_total", "Non-streamed requests.", "counter", REQ_NONSTREAMED.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_json_schema_requests_total", "Requests specifying response_format json_object/json_schema.", "counter", REQ_JSON_SCHEMA.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_prompt_tokens_total", "Total prompt tokens processed.", "counter", PROMPT_TOKENS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_generated_tokens_total", "Total tokens emitted.", "counter", GEN_TOKENS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_think_budget_hits_total", "Requests that hit --think-budget and injected <ctrl2>.", "counter", THINK_BUDGET_HITS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_loop_detect_hits_total", "Requests halted early by repetition loop detection.", "counter", LOOP_DETECT_HITS.load(Ordering::Relaxed));

    let (glive, ghits, gmiss, gevict) = crate::ergo::gpu::graph::metrics();
    row(&mut o, "velogb10_ergo_graphs_live", "Live CUDA graph executables (bounded by GRAPH_CAP=64).", "gauge", glive);
    row(&mut o, "velogb10_ergo_graph_hits_total", "CUDA graph cache hits.", "counter", ghits);
    row(&mut o, "velogb10_ergo_graph_misses_total", "CUDA graph cache misses (captures).", "counter", gmiss);
    row(&mut o, "velogb10_ergo_graph_evictions_total", "CUDA graph LRU / UMA-trim evictions.", "counter", gevict);

    let (phits, pmiss, psaved, pevict) = crate::ergo::model::prefix::metrics();
    row(&mut o, "velogb10_ergo_prefix_hits_total", "Prompt prefix cache hits.", "counter", phits);
    row(&mut o, "velogb10_ergo_prefix_misses_total", "Prompt prefix cache misses.", "counter", pmiss);
    row(&mut o, "velogb10_ergo_prefix_tokens_saved_total", "Prefill tokens skipped via prefix cache.", "counter", psaved);
    row(&mut o, "velogb10_ergo_prefix_evictions_total", "Prefix cache entries evicted.", "counter", pevict);

    let spec = crate::ergo::model::spec::ErgoSpecStats::global();
    row(&mut o, "velogb10_ergo_spec_rounds_total", "Speculative verify rounds.", "counter", spec.rounds);
    row(&mut o, "velogb10_ergo_spec_drafted_total", "Speculative tokens drafted.", "counter", spec.drafted);
    row(&mut o, "velogb10_ergo_spec_accepted_total", "Speculative tokens accepted.", "counter", spec.accepted);
    row(&mut o, "velogb10_ergo_spec_copy_hits_total", "Suffix/copy-span draft hits.", "counter", spec.copy_hits);
    row(&mut o, "velogb10_ergo_spec_gated_rounds_total", "Rounds gated by SpecGuard cooldown.", "counter", spec.gated_rounds);

    let (reduces, bytes) = crate::ergo::tp::xport::counts();
    row(&mut o, "velogb10_ergo_tp_collectives_total", "Velo-Fabric collectives executed.", "counter", reduces);
    row(&mut o, "velogb10_ergo_tp_collective_bytes_total", "Bytes transferred across Velo-Fabric collectives.", "counter", bytes);
    row(&mut o, "velogb10_ergo_tp_rounds_total", "TP lockstep serve rounds.", "counter", TP_ROUNDS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ergo_tp_idle_nops_total", "TP idle keepalive heartbeats.", "counter", TP_IDLE_NOPS.load(Ordering::Relaxed));

    let (trims, gfreed, pfreed) = crate::ergo::gpu::mem::trim_metrics();
    row(&mut o, "velogb10_ergo_uma_trims_total", "UMA pressure trim invocations.", "counter", trims);
    row(&mut o, "velogb10_ergo_uma_trim_graphs_freed_total", "CUDA graphs freed by UMA trim.", "counter", gfreed);
    row(&mut o, "velogb10_ergo_uma_trim_prefix_freed_total", "Prefix cache entries freed by UMA trim.", "counter", pfreed);
    o
}

/// Full `/metrics` response combining shared `crate::metrics::render` + `velogb10_ergo_*`.
pub fn render_full() -> String {
    let mut out = crate::metrics::render(is_worker_alive());
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&render_ergo_section());
    out
}
