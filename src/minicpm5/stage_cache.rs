//! `minicpm5::stage_cache` — Bounded UMA page-cache eviction & stage-cache helpers.

use anyhow::{bail, Result};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU8, Ordering};

static STAGE_MODE: AtomicU8 = AtomicU8::new(0); // 0 = auto, 1 = on, 2 = off

pub fn set_mode(mode: &str) -> Result<u8> {
    let m = match mode.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => 0,
        "on" | "1" | "true" => 1,
        "off" | "0" | "false" => 2,
        other => bail!("--minicpm5-stage-cache {other}: expected auto|on|off"),
    };
    STAGE_MODE.store(m, Ordering::Relaxed);
    Ok(m)
}

pub fn mode() -> u8 {
    STAGE_MODE.load(Ordering::Relaxed)
}

/// Advise kernel to drop page-cache pages for `file` immediately (keeps GB10 UMA clean!).
pub fn evict_file_cache(file: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        let fd = file.as_raw_fd();
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}
