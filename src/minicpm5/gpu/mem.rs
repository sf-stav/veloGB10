//! `minicpm5::gpu::mem` — GB10 UMA pressure telemetry and safe allocation helpers.

use anyhow::Result;

/// Read Linux `/proc/meminfo` MemAvailable in MiB (returns `0` if unavailable).
pub fn uma_avail_mib() -> u64 {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else { return 0; };
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                return kb / 1024;
            }
        }
    }
    0
}

pub fn check_uma_headroom(min_mib: u64, what: &str) -> Result<()> {
    let avail = uma_avail_mib();
    if avail > 0 && avail < min_mib {
        crate::rprintln!(
            "[minicpm5-uma] WARNING low MemAvailable={avail} MiB (< {min_mib} MiB) at {what}"
        );
    }
    Ok(())
}
