//! Prometheus `/metrics` counters for the Ling-3.2 server.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static START: OnceLock<Instant> = OnceLock::new();
pub static SERVING: AtomicU64 = AtomicU64::new(0);
pub static LANES: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_ON: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);
pub static REQUESTS: AtomicU64 = AtomicU64::new(0);
pub static TOKENS_OUT: AtomicU64 = AtomicU64::new(0);
pub static MTP_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static MTP_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static MTP_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_ACCEPTED: AtomicU64 = AtomicU64::new(0);

pub fn mark_start() {
    let _ = START.set(Instant::now());
}
pub fn set(c: &AtomicU64, v: u64) {
    c.store(v, Ordering::Relaxed);
}
pub fn add(c: &AtomicU64, v: u64) {
    c.fetch_add(v, Ordering::Relaxed);
}

fn row(o: &mut String, name: &str, help: &str, kind: &str, v: u64) {
    o.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n"));
}

pub fn render() -> String {
    let up = START.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
    let mtp_r = MTP_ROUNDS.load(Ordering::Relaxed);
    let mtp_d = MTP_DRAFTED.load(Ordering::Relaxed);
    let mtp_a = MTP_ACCEPTED.load(Ordering::Relaxed);
    let cs_r = COPYSPAN_ROUNDS.load(Ordering::Relaxed);
    let cs_d = COPYSPAN_DRAFTED.load(Ordering::Relaxed);
    let cs_a = COPYSPAN_ACCEPTED.load(Ordering::Relaxed);
    let cp_r = COPYPF_ROUNDS.load(Ordering::Relaxed);
    let cp_d = COPYPF_DRAFTED.load(Ordering::Relaxed);
    let cp_a = COPYPF_ACCEPTED.load(Ordering::Relaxed);
    let tot_r = mtp_r + cs_r + cp_r;
    let tot_d = mtp_d + cs_d + cp_d;
    let tot_a = mtp_a + cs_a + cp_a;
    let accept_rate = if tot_d > 0 { tot_a as f64 / tot_d as f64 } else { 0.0 };
    let mean_depth = if tot_r > 0 { tot_d as f64 / tot_r as f64 } else { 0.0 };
    let mut o = String::with_capacity(2048);
    row(&mut o, "velogb10_ling32_serving", "1 when this server is the Ling-3.2 serve shell.", "gauge", SERVING.load(Ordering::Relaxed));
    o.push_str(&format!("# HELP velogb10_ling32_uptime_seconds Seconds since the Ling-3.2 server came up.\n# TYPE velogb10_ling32_uptime_seconds gauge\nvelogb10_ling32_uptime_seconds {up:.1}\n"));
    row(&mut o, "velogb10_ling32_lanes", "Concurrent decode lanes configured.", "gauge", LANES.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ling32_prefix_on", "1 when prefix caching is active.", "gauge", PREFIX_ON.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ling32_prefix_hits_total", "Total Ling-3.2 prefix cache hits.", "counter", PREFIX_HITS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ling32_requests_total", "Total Ling-3.2 HTTP inference requests.", "counter", REQUESTS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ling32_tokens_out_total", "Total generated tokens on Ling-3.2.", "counter", TOKENS_OUT.load(Ordering::Relaxed));
    row(&mut o, "velogb10_ling32_mtp_rounds_total", "Total Layer-42 MTP speculation rounds.", "counter", mtp_r);
    row(&mut o, "velogb10_ling32_mtp_drafted_total", "Total Layer-42 MTP drafted tokens.", "counter", mtp_d);
    row(&mut o, "velogb10_ling32_mtp_accepted_total", "Total Layer-42 MTP accepted tokens.", "counter", mtp_a);
    row(&mut o, "velogb10_ling32_copyspan_rounds_total", "Total Copy-Span Tier 1 rounds.", "counter", cs_r);
    row(&mut o, "velogb10_ling32_copyspan_drafted_total", "Total Copy-Span Tier 1 drafted tokens.", "counter", cs_d);
    row(&mut o, "velogb10_ling32_copyspan_accepted_total", "Total Copy-Span Tier 1 accepted tokens.", "counter", cs_a);
    row(&mut o, "velogb10_ling32_copypf_rounds_total", "Total Copy-Span Tier 2 prefill-verify rounds.", "counter", cp_r);
    row(&mut o, "velogb10_ling32_copypf_drafted_total", "Total Copy-Span Tier 2 drafted tokens.", "counter", cp_d);
    row(&mut o, "velogb10_ling32_copypf_accepted_total", "Total Copy-Span Tier 2 accepted tokens.", "counter", cp_a);
    o.push_str(&format!("# HELP velogb10_ling32_mtp_accept_rate Cumulative speculation acceptance rate.\n# TYPE velogb10_ling32_mtp_accept_rate gauge\nvelogb10_ling32_mtp_accept_rate {accept_rate:.4}\n"));
    o.push_str(&format!("# HELP velogb10_ling32_mtp_mean_depth Mean drafted tokens per speculation round.\n# TYPE velogb10_ling32_mtp_mean_depth gauge\nvelogb10_ling32_mtp_mean_depth {mean_depth:.2}\n"));
    o
}

/// Full `/metrics` body: shared engine/thermal/host_wait/fabric metrics + Ling-3.2 counters.
pub fn render_all(alive: bool) -> String {
    let mut o = crate::metrics::render(alive);
    o.push_str(&render());
    o
}
