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
    format!(
        "velogb10_ling32_serving {}\n\
         velogb10_ling32_uptime_seconds {:.1}\n\
         velogb10_ling32_lanes {}\n\
         velogb10_ling32_prefix_on {}\n\
         velogb10_ling32_prefix_hits_total {}\n\
         velogb10_ling32_requests_total {}\n\
         velogb10_ling32_tokens_out_total {}\n\
         velogb10_ling32_mtp_rounds_total {}\n\
         velogb10_ling32_mtp_drafted_total {}\n\
         velogb10_ling32_mtp_accepted_total {}\n\
         velogb10_ling32_copyspan_rounds_total {}\n\
         velogb10_ling32_copyspan_drafted_total {}\n\
         velogb10_ling32_copyspan_accepted_total {}\n\
         velogb10_ling32_copypf_rounds_total {}\n\
         velogb10_ling32_copypf_drafted_total {}\n\
         velogb10_ling32_copypf_accepted_total {}\n\
         velogb10_ling32_mtp_accept_rate {:.4}\n\
         velogb10_ling32_mtp_mean_depth {:.2}\n",
        SERVING.load(Ordering::Relaxed),
        up,
        LANES.load(Ordering::Relaxed),
        PREFIX_ON.load(Ordering::Relaxed),
        PREFIX_HITS.load(Ordering::Relaxed),
        REQUESTS.load(Ordering::Relaxed),
        TOKENS_OUT.load(Ordering::Relaxed),
        mtp_r,
        mtp_d,
        mtp_a,
        cs_r,
        cs_d,
        cs_a,
        cp_r,
        cp_d,
        cp_a,
        accept_rate,
        mean_depth,
    )
}
