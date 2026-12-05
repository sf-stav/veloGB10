//! Prometheus `/metrics` counters for the Flint 1.1 server.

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
pub static COPYSPAN_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPYSPAN_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPYPF_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_ENGAGED: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_BLOCK: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static DFLASH2_EMITTED: AtomicU64 = AtomicU64::new(0);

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
    let cs_r = COPYSPAN_ROUNDS.load(Ordering::Relaxed);
    let cs_d = COPYSPAN_DRAFTED.load(Ordering::Relaxed);
    let cs_a = COPYSPAN_ACCEPTED.load(Ordering::Relaxed);
    let cp_r = COPYPF_ROUNDS.load(Ordering::Relaxed);
    let cp_d = COPYPF_DRAFTED.load(Ordering::Relaxed);
    let cp_a = COPYPF_ACCEPTED.load(Ordering::Relaxed);
    let df_e = DFLASH2_ENGAGED.load(Ordering::Relaxed);
    let df_b = DFLASH2_BLOCK.load(Ordering::Relaxed);
    let df_r = DFLASH2_ROUNDS.load(Ordering::Relaxed);
    let df_d = DFLASH2_DRAFTED.load(Ordering::Relaxed);
    let df_a = DFLASH2_ACCEPTED.load(Ordering::Relaxed);
    let df_em = DFLASH2_EMITTED.load(Ordering::Relaxed);
    let tot_r = cs_r + cp_r + df_r;
    let tot_d = cs_d + cp_d + df_d;
    let tot_a = cs_a + cp_a + df_a;
    let accept_rate = if tot_d > 0 { tot_a as f64 / tot_d as f64 } else { 0.0 };
    let mean_depth = if tot_r > 0 { tot_d as f64 / tot_r as f64 } else { 0.0 };
    let mut o = String::with_capacity(2560);
    row(&mut o, "velogb10_flint_serving", "1 when this server is the Flint 1.1 serve shell.", "gauge", SERVING.load(Ordering::Relaxed));
    o.push_str(&format!("# HELP velogb10_flint_uptime_seconds Seconds since the Flint 1.1 server came up.\n# TYPE velogb10_flint_uptime_seconds gauge\nvelogb10_flint_uptime_seconds {up:.1}\n"));
    row(&mut o, "velogb10_flint_lanes", "Concurrent decode lanes configured.", "gauge", LANES.load(Ordering::Relaxed));
    row(&mut o, "velogb10_flint_prefix_on", "1 when prefix caching is active.", "gauge", PREFIX_ON.load(Ordering::Relaxed));
    row(&mut o, "velogb10_flint_prefix_hits_total", "Total Flint prefix cache hits.", "counter", PREFIX_HITS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_flint_requests_total", "Total Flint HTTP inference requests.", "counter", REQUESTS.load(Ordering::Relaxed));
    row(&mut o, "velogb10_flint_tokens_out_total", "Total generated tokens on Flint.", "counter", TOKENS_OUT.load(Ordering::Relaxed));
    row(&mut o, "velogb10_flint_dflash2_engaged", "1 when incoai/Flint-DFlash2 drafter is loaded and active.", "gauge", df_e);
    row(&mut o, "velogb10_flint_dflash2_block", "DFlash2 block width (anchor + drafts).", "gauge", df_b);
    row(&mut o, "velogb10_flint_dflash2_rounds_total", "Total Flint-DFlash2 block-diffusion speculation rounds.", "counter", df_r);
    row(&mut o, "velogb10_flint_dflash2_drafted_total", "Total Flint-DFlash2 drafted tokens.", "counter", df_d);
    row(&mut o, "velogb10_flint_dflash2_accepted_total", "Total Flint-DFlash2 accepted tokens.", "counter", df_a);
    row(&mut o, "velogb10_flint_dflash2_emitted_total", "Total tokens emitted by Flint-DFlash2 verify rounds (accepted + bonus).", "counter", df_em);
    row(&mut o, "velogb10_flint_copyspan_rounds_total", "Total Copy-Span / Suffix speculation rounds.", "counter", cs_r);
    row(&mut o, "velogb10_flint_copyspan_drafted_total", "Total Copy-Span / Suffix drafted tokens.", "counter", cs_d);
    row(&mut o, "velogb10_flint_copyspan_accepted_total", "Total Copy-Span / Suffix accepted tokens.", "counter", cs_a);
    row(&mut o, "velogb10_flint_copypf_rounds_total", "Total Copy-Span Tier 2 prefill-verify rounds.", "counter", cp_r);
    row(&mut o, "velogb10_flint_copypf_drafted_total", "Total Copy-Span Tier 2 drafted tokens.", "counter", cp_d);
    row(&mut o, "velogb10_flint_copypf_accepted_total", "Total Copy-Span Tier 2 accepted tokens.", "counter", cp_a);
    o.push_str(&format!("# HELP velogb10_flint_spec_accept_rate Cumulative speculation acceptance rate.\n# TYPE velogb10_flint_spec_accept_rate gauge\nvelogb10_flint_spec_accept_rate {accept_rate:.4}\n"));
    o.push_str(&format!("# HELP velogb10_flint_spec_mean_depth Mean drafted tokens per speculation round.\n# TYPE velogb10_flint_spec_mean_depth gauge\nvelogb10_flint_spec_mean_depth {mean_depth:.2}\n"));
    crate::copy_prefill::metrics_append(&mut o);
    o
}

pub fn render_all(alive: bool) -> String {
    let mut o = crate::metrics::render(alive);
    o.push_str(&render());
    o
}
