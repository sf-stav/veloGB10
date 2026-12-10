//! Cross-family Automatic Local-NVMe PLE Streaming Cache (`--ple-local-cache auto|on|off`, `--ple-cache-dir`).
//!
//! When a model lives on network storage (NAS over NFS, SMB/CIFS, FUSE, Ceph, 9P, Lustre, ...)
//! or a spinning HDD (`queue/rotational == 1`) and a PLE n-gram table is streamed from disk
//! (`--ple-offload ssd` on Qwen4, or `--ple-ram ssd` / `--ple-ram auto` staying on disk on EXL3/FP4L),
//! random 72–102 byte `pread`s on every decode step and prefill chunk would saturate NAS/HDD IOPS
//! and collapse throughput.
//!
//! With zero user configuration (`--ple-local-cache auto`, the default), this module:
//! 1. Classifies source storage (`statfs` remote filesystem magic + Linux sysfs `queue/rotational`,
//!    including partitions and md/dm/LVM RAID slaves) and cache destination storage.
//! 2. Does **nothing** when the model is already on local fast SSD/NVMe.
//! 3. When source is slow (`Remote` or `LocalHdd`) and the cache directory (`--ple-cache-dir`,
//!    defaulting to `<tp-cache>/ple_v1` = `~/.cache/gb10_tp/ple_v1`) is on local fast SSD/NVMe:
//!    - Computes a deterministic 64-bit FNV-1a fingerprint over format tag, geometry, and canonical
//!      source file path/size/mtime.
//!    - Warm boot (< 1 ms): verifies exact payload length + trailing 8-byte `GBPLEEND` sentinel +
//!      `.meta.json` fingerprint, refreshes `mtime` (LRU), acquires shared `flock(LOCK_SH)`, and
//!      streams directly from local NVMe with zero NAS I/O.
//!    - Cold boot (one-time copy): reaps any dead-PID `.tmp.<pid>` leftovers, automatically evicts
//!      oldest **unused** (unlocked) `.gbple` caches if needed to preserve `25 GiB` local NVMe
//!      headroom, streams sequentially in 16 MiB chunks with periodic `POSIX_FADV_DONTNEED` on both
//!      source and destination (zero GB10 UMA page-cache bloat), atomically renames `.tmp.<pid>`
//!      into place, and opens with `flock(LOCK_SH)`.
//! 4. **Failure posture**: never refuses to boot — if local NVMe is unavailable, lacks headroom even
//!    after LRU eviction, or any I/O error occurs, logs one clear actionable notice and returns
//!    `Ok(None)` so the caller falls back cleanly to reading from `--model-dir`.

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

const CACHE_VER: u32 = 1;
const PLE_END_SENTINEL: &[u8; 8] = b"GBPLEEND";
/// Minimum free headroom preserved on the local NVMe cache filesystem (`25 GiB`, matching `stage_cache`).
pub const MIN_FREE_HEADROOM_BYTES: u64 = 25u64 << 30;
const COPY_CHUNK_BYTES: usize = 16 << 20;
const SRC_EVICT_INTERVAL_BYTES: u64 = 64 << 20;
const DST_FLUSH_INTERVAL_BYTES: u64 = 256 << 20;

/// Active `--ple-local-cache` mode (`auto` default, `on` forces local staging, `off` disables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleLocalCacheMode {
    Off,
    Auto,
    On,
}

impl PleLocalCacheMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("off" | "0" | "false" | "none") => Self::Off,
            Some("on" | "1" | "true" | "force") => Self::On,
            _ => Self::Auto,
        }
    }
}

/// Read the active `--ple-local-cache` mode from the option registry (default `Auto`).
pub fn mode() -> PleLocalCacheMode {
    PleLocalCacheMode::parse(crate::opts::var(crate::opt!("ple-local-cache")).ok().as_deref())
}

/// Resolved local NVMe PLE cache directory:
/// 1. `--ple-cache-dir` (`GB10_PLE_CACHE_DIR`) if explicitly set, else
/// 2. `<tp-cache>/ple_v1` (`GB10_TP_CACHE`), else
/// 3. `$HOME/.cache/gb10_tp/ple_v1`.
pub fn cache_dir() -> PathBuf {
    if let Ok(p) = crate::opts::var(crate::opt!("ple-cache-dir")) {
        let t = p.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("unset") {
            return PathBuf::from(t);
        }
    }
    if let Some(root) = crate::opts::lookup("tp-cache").and_then(crate::opts::get) {
        let t = root.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("ple_v1");
        }
    }
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join(".cache").join("gb10_tp").join("ple_v1")
}

/// Storage speed classification for automatic local-NVMe staging decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageClass {
    /// Local non-rotational SSD/NVMe, tmpfs, or memory-backed filesystem.
    LocalFast,
    /// Local rotational spinning disk (including partitions and md/dm/LVM arrays backed by HDDs).
    LocalHdd,
    /// Network or virtual remote filesystem (NFS, SMB/CIFS, FUSE, Ceph, 9P, Lustre, ...).
    Remote(&'static str),
}

impl StorageClass {
    pub fn is_slow(self) -> bool {
        matches!(self, Self::Remote(_) | Self::LocalHdd)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LocalFast => "local SSD/NVMe",
            Self::LocalHdd => "local HDD (rotational)",
            Self::Remote(fs) => fs,
        }
    }
}

/// Classify a Linux `statfs::f_type` magic number if it belongs to a remote / network / FUSE filesystem.
pub fn remote_fs_name_from_magic(f_type: i64) -> Option<&'static str> {
    match f_type as u64 {
        0x6969 => Some("NFS"),
        0x517b => Some("SMB"),
        0xfe53_4d42 => Some("SMB2"),
        0xff53_4d42 => Some("CIFS"),
        0x6573_5546 => Some("FUSE"),
        0x00c3_6400 => Some("CephFS"),
        0x0102_1997 => Some("9P"),
        0x0bd0_0bd0 => Some("Lustre"),
        0x5346_414f => Some("AFS"),
        0x7375_7245 => Some("Coda"),
        0x7461_636f => Some("OCFS2"),
        0x4750_4653 => Some("GPFS"),
        0x564c => Some("NCP"),
        0x0187 => Some("autofs"),
        _ => None,
    }
}

/// Walk up to the nearest existing ancestor of `path` and canonicalize symlinks when possible.
fn resolve_existing_path(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            return PathBuf::from("/");
        }
    }
    fs::canonicalize(&cur).unwrap_or(cur)
}

#[cfg(target_os = "linux")]
fn sysfs_device_is_rotational(dev_dir: &Path, depth: usize) -> Option<bool> {
    if depth > 4 {
        return None;
    }
    // 1. Direct queue/rotational on whole block device or virtual dm/md device.
    let q = dev_dir.join("queue/rotational");
    if let Ok(raw) = fs::read_to_string(&q) {
        let t = raw.trim();
        if t == "1" {
            return Some(true);
        }
        if t == "0" {
            // For dm/md virtual devices, also inspect slaves in case a RAID/LVM sits on HDDs.
            let slaves_dir = dev_dir.join("slaves");
            if let Ok(rd) = fs::read_dir(&slaves_dir) {
                let mut saw_slave = false;
                for ent in rd.flatten() {
                    saw_slave = true;
                    if sysfs_device_is_rotational(&ent.path(), depth + 1) == Some(true) {
                        return Some(true);
                    }
                }
                if saw_slave {
                    return Some(false);
                }
            }
            return Some(false);
        }
    }
    // 2. Partition (e.g. /sys/dev/block/259:2 -> nvme0n1p2): check parent block device's queue/rotational.
    let parent_q = dev_dir.join("../queue/rotational");
    if let Ok(raw) = fs::read_to_string(&parent_q) {
        let t = raw.trim();
        if t == "1" {
            return Some(true);
        }
        if t == "0" {
            return Some(false);
        }
    }
    None
}

/// Classify whether `path` (following symlinks, or its nearest existing ancestor) resides on
/// local fast SSD/NVMe, a local rotational HDD, or remote/network storage.
pub fn classify_storage(path: &Path) -> StorageClass {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::fs::MetadataExt;

        let resolved = resolve_existing_path(path);
        if let Ok(cpath) = CString::new(resolved.to_string_lossy().as_bytes()) {
            let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statfs(cpath.as_ptr(), &mut sfs) } == 0 {
                if let Some(name) = remote_fs_name_from_magic(sfs.f_type as i64) {
                    return StorageClass::Remote(name);
                }
            }
        }
        if let Ok(meta) = fs::metadata(&resolved) {
            let dev = meta.dev();
            let maj = libc::major(dev);
            let min = libc::minor(dev);
            if maj > 0 {
                let sys_path = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
                if sysfs_device_is_rotational(&sys_path, 0) == Some(true) {
                    return StorageClass::LocalHdd;
                }
            }
        }
        StorageClass::LocalFast
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        StorageClass::LocalFast
    }
}

/// Returns `true` if `a` and `b` resolve to the same underlying filesystem device (`st_dev`).
pub fn same_device(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ra = resolve_existing_path(a);
        let rb = resolve_existing_path(b);
        match (fs::metadata(&ra), fs::metadata(&rb)) {
            (Ok(ma), Ok(mb)) => ma.dev() == mb.dev(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

/// Pure policy decision (unit-tested independently of host mounts):
/// returns `Ok(true)` if we should stage to `cache_dir`, `Ok(false)` if we should read directly
/// from `src`, or `Err(reason)` when staging is desired (`Auto` on slow storage or explicit `On`)
/// but cannot safely proceed because `cache_dir` is itself slow or identical to `src`.
pub fn should_stage_policy(
    mode: PleLocalCacheMode,
    src_class: StorageClass,
    dst_class: StorageClass,
    on_same_device: bool,
) -> std::result::Result<bool, String> {
    match mode {
        PleLocalCacheMode::Off => Ok(false),
        PleLocalCacheMode::Auto => {
            if !src_class.is_slow() {
                return Ok(false);
            }
            if on_same_device {
                return Err(format!(
                    "source ({}) and cache dir are on the same filesystem; point --ple-cache-dir at a local NVMe",
                    src_class.label()
                ));
            }
            if dst_class.is_slow() {
                return Err(format!(
                    "cache dir is also on {} (not local SSD/NVMe); point --ple-cache-dir at a local NVMe",
                    dst_class.label()
                ));
            }
            Ok(true)
        }
        PleLocalCacheMode::On => {
            if dst_class.is_slow() {
                return Err(format!(
                    "--ple-local-cache on requested, but cache dir is on {} (not local SSD/NVMe)",
                    dst_class.label()
                ));
            }
            Ok(true)
        }
    }
}

/// A verified local-NVMe staged PLE file, holding a shared advisory `flock(LOCK_SH)` so concurrent
/// boots on the same machine never evict a PLE cache actively used by a running server.
pub struct StagedPleFile {
    pub file: File,
    pub path: PathBuf,
    pub payload_bytes: u64,
    pub hit: bool,
    pub source_class: StorageClass,
}

/// Byte slice inside a source file to copy sequentially into a flat local NVMe PLE cache.
#[derive(Clone, Debug)]
pub struct ByteRangeSrc {
    pub path: PathBuf,
    pub offset: u64,
    pub len: u64,
}

/// FP4L per-shard nibble + scale planes to interleave into contiguous 90-byte records
/// (`80 B nibbles + 10 B E4M3 scales` per row) in the local NVMe PLE cache.
#[derive(Clone, Debug)]
pub struct Fp4lShardSrc {
    pub path: PathBuf,
    pub w_off: u64,
    pub s_off: u64,
    pub rows: usize,
}

#[derive(Serialize, Deserialize, Debug)]
struct PleCacheMeta {
    fmt_ver: u32,
    tag: String,
    fingerprint: String,
    payload_bytes: u64,
    source: String,
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// Deterministic 64-bit FNV-1a fingerprint over format tag, geometry words, and canonical source
/// file paths + sizes + mtimes (fast metadata-only check so warm cache hits take < 1 ms).
pub fn compute_fingerprint(tag: &str, src_files: &[&Path], geom_words: &[u64]) -> Result<String> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, &CACHE_VER.to_le_bytes());
    fnv1a_update(&mut h, tag.as_bytes());
    fnv1a_update(&mut h, b"|");
    for &w in geom_words {
        fnv1a_update(&mut h, &w.to_le_bytes());
    }
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut unique: Vec<PathBuf> = Vec::new();
    for &p in src_files {
        let canon = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        if seen.insert(canon.clone()) {
            unique.push(canon);
        }
    }
    unique.sort();
    for p in unique {
        let meta = fs::metadata(&p).with_context(|| format!("ple_cache stat {}", p.display()))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .unwrap_or_default();
        fnv1a_update(&mut h, p.to_string_lossy().as_bytes());
        fnv1a_update(&mut h, b"|");
        fnv1a_update(&mut h, &meta.len().to_le_bytes());
        fnv1a_update(&mut h, &mtime.as_secs().to_le_bytes());
        fnv1a_update(&mut h, &mtime.subsec_nanos().to_le_bytes());
    }
    Ok(format!("{h:016x}"))
}

fn cache_paths(dir: &Path, tag: &str, fp: &str) -> (PathBuf, PathBuf) {
    (
        dir.join(format!("{tag}-{fp}.gbple")),
        dir.join(format!("{tag}-{fp}.meta.json")),
    )
}

fn evict_file_cache(f: &File, off: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(f.as_raw_fd(), off, len, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (f, off, len);
    }
}

fn flock_shared(f: &File) -> bool {
    #[cfg(unix)]
    unsafe {
        libc::flock(f.as_raw_fd(), libc::LOCK_SH) == 0
    }
    #[cfg(not(unix))]
    {
        let _ = f;
        true
    }
}

fn try_flock_exclusive(f: &File) -> bool {
    #[cfg(unix)]
    unsafe {
        libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0
    }
    #[cfg(not(unix))]
    {
        let _ = f;
        true
    }
}

fn touch_mtime_now(f: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::futimens(f.as_raw_fd(), std::ptr::null());
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = f;
    }
}

fn pid_is_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

/// Reap dead-PID `*.tmp.<pid>` leftover files left behind by crashed/killed cold copies.
pub fn reap_stale_temps(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut reclaimed = 0u64;
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        let Some((_, pid_s)) = name.rsplit_once(".tmp.") else {
            continue;
        };
        let Ok(pid) = pid_s.parse::<u32>() else {
            continue;
        };
        if !pid_is_alive(pid) {
            let len = ent.metadata().map(|m| m.len()).unwrap_or(0);
            if fs::remove_file(ent.path()).is_ok() {
                reclaimed = reclaimed.saturating_add(len);
            }
        }
    }
    reclaimed
}

/// Evict oldest unused (unlocked) `.gbple` cache files in `dir` until `free_bytes >= need_free_bytes`.
/// Never evicts `keep_path` or any `.gbple` currently held open with `flock(LOCK_SH)` by another
/// running server. Returns `(evicted_files, reclaimed_bytes)`.
pub fn evict_lru_until_headroom(
    dir: &Path,
    keep_path: &Path,
    need_free_bytes: u64,
    free_fn: impl Fn(&Path) -> Option<u64>,
) -> (usize, u64) {
    if let Some(free) = free_fn(dir) {
        if free >= need_free_bytes {
            return (0, 0);
        }
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut cands: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if p == keep_path {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".gbple") {
            continue;
        }
        if let Ok(md) = ent.metadata() {
            let mt = md.modified().unwrap_or(UNIX_EPOCH);
            cands.push((mt, md.len(), p));
        }
    }
    // Oldest mtime first (true LRU because cache hits refresh mtime via futimens).
    cands.sort_by_key(|c| c.0);

    let mut evicted = 0usize;
    let mut reclaimed = 0u64;
    for (_, len, path) in cands {
        if let Some(free) = free_fn(dir) {
            if free >= need_free_bytes {
                break;
            }
        }
        // Only unlink if no running server holds a shared flock on this cache file.
        let Ok(f) = File::open(&path) else {
            continue;
        };
        if !try_flock_exclusive(&f) {
            continue;
        }
        let meta_path = path.with_extension("meta.json");
        if fs::remove_file(&path).is_ok() {
            let _ = fs::remove_file(&meta_path);
            evicted += 1;
            reclaimed = reclaimed.saturating_add(len);
            crate::boot_report::notice(&format!(
                "PLE local NVMe cache: evicted oldest unused entry {} ({:.2} GiB) to preserve NVMe headroom",
                path.file_name().unwrap_or_default().to_string_lossy(),
                len as f64 / (1u64 << 30) as f64
            ));
        }
        drop(f);
    }
    (evicted, reclaimed)
}

/// Try opening an existing verified local NVMe cache entry (`file_len == payload_bytes + 8`,
/// trailing `GBPLEEND` sentinel, matching `.meta.json` fingerprint) with `flock(LOCK_SH)`.
fn try_open_hit(
    final_path: &Path,
    meta_path: &Path,
    expected_fp: &str,
    payload_bytes: u64,
    source_class: StorageClass,
) -> Option<StagedPleFile> {
    let f = File::open(final_path).ok()?;
    let _ = flock_shared(&f);
    let md = f.metadata().ok()?;
    let want_len = payload_bytes.checked_add(PLE_END_SENTINEL.len() as u64)?;
    if md.len() != want_len {
        return None;
    }
    let mut tail = [0u8; 8];
    if f.read_exact_at(&mut tail, payload_bytes).is_err() || &tail != PLE_END_SENTINEL {
        return None;
    }
    let raw_meta = fs::read_to_string(meta_path).ok()?;
    let parsed: PleCacheMeta = serde_json::from_str(&raw_meta).ok()?;
    if parsed.fmt_ver != CACHE_VER
        || parsed.fingerprint != expected_fp
        || parsed.payload_bytes != payload_bytes
    {
        return None;
    }
    touch_mtime_now(&f);
    Some(StagedPleFile {
        file: f,
        path: final_path.to_path_buf(),
        payload_bytes,
        hit: true,
        source_class,
    })
}

/// Core generic stager: checks policy, checks warm cache hit, reaps dead temps + evicts LRU if
/// needed, writes atomically via `write_payload`, publishes `.meta.json` + `.gbple`, and opens
/// with `flock(LOCK_SH)`. Never fails a boot on local-cache unavailability (returns `Ok(None)`).
fn stage_with<F>(
    tag: &str,
    src_paths: &[&Path],
    payload_bytes: u64,
    geom_words: &[u64],
    override_mode: Option<PleLocalCacheMode>,
    override_dir: Option<&Path>,
    write_payload: F,
) -> Result<Option<StagedPleFile>>
where
    F: FnOnce(&mut File, &mut u64) -> Result<()>,
{
    if payload_bytes == 0 || src_paths.is_empty() {
        return Ok(None);
    }
    let m = override_mode.unwrap_or_else(mode);
    if m == PleLocalCacheMode::Off {
        return Ok(None);
    }
    let dir = override_dir.map(PathBuf::from).unwrap_or_else(cache_dir);
    let src_class = classify_storage(src_paths[0]);
    let dst_class = classify_storage(&dir);
    let on_same = same_device(src_paths[0], &dir);

    match should_stage_policy(m, src_class, dst_class, on_same) {
        Ok(false) => return Ok(None),
        Ok(true) => {}
        Err(reason) => {
            crate::boot_report::notice(&format!(
                "PLE local NVMe cache skipped ({reason}); streaming PLE directly from {}",
                src_paths[0].display()
            ));
            return Ok(None);
        }
    }

    let fp = compute_fingerprint(tag, src_paths, geom_words)?;
    let (final_path, meta_path) = cache_paths(&dir, tag, &fp);

    // 1. Fast warm cache hit (< 1 ms, zero NAS I/O).
    if let Some(hit) = try_open_hit(&final_path, &meta_path, &fp, payload_bytes, src_class) {
        crate::boot_report::notice(&format!(
            "PLE local NVMe cache HIT: {} ({:.2} GiB, source on {} — streaming from local NVMe)",
            hit.path.display(),
            payload_bytes as f64 / (1u64 << 30) as f64,
            src_class.label()
        ));
        return Ok(Some(hit));
    }

    // 2. Ensure cache directory exists, reap stale crash temps, and ensure 25 GiB headroom (LRU).
    if let Err(e) = fs::create_dir_all(&dir) {
        crate::boot_report::notice(&format!(
            "PLE local NVMe cache skipped (cannot create {}: {e}); streaming directly from {}",
            dir.display(),
            src_paths[0].display()
        ));
        return Ok(None);
    }
    let _ = reap_stale_temps(&dir);
    let need_free = payload_bytes
        .saturating_add(PLE_END_SENTINEL.len() as u64)
        .saturating_add(MIN_FREE_HEADROOM_BYTES);
    let _ = evict_lru_until_headroom(&dir, &final_path, need_free, |d| {
        crate::stage_cache::free_space_bytes(d)
    });
    if let Some(free) = crate::stage_cache::free_space_bytes(&dir) {
        if free < need_free {
            crate::boot_report::notice(&format!(
                "PLE local NVMe cache skipped: need {:.2} GiB + {:.0} GiB headroom, only {:.2} GiB free in {} \
                 (set --ple-cache-dir <local-nvme> or free space); streaming directly from {}",
                payload_bytes as f64 / (1u64 << 30) as f64,
                MIN_FREE_HEADROOM_BYTES as f64 / (1u64 << 30) as f64,
                free as f64 / (1u64 << 30) as f64,
                dir.display(),
                src_paths[0].display()
            ));
            return Ok(None);
        }
    }

    // 3. Cold one-time streaming copy to PID-scoped temp file, then atomic publish.
    let pid = std::process::id();
    let tmp_path = dir.join(format!("{tag}-{fp}.gbple.tmp.{pid}"));
    let tmp_meta = dir.join(format!("{tag}-{fp}.meta.json.tmp.{pid}"));
    let t0 = Instant::now();
    crate::boot_report::notice(&format!(
        "PLE local NVMe cache: source is on {} — staging {:.2} GiB to {} (one-time copy; subsequent boots hit local NVMe instantly)",
        src_class.label(),
        payload_bytes as f64 / (1u64 << 30) as f64,
        final_path.display()
    ));

    let write_res: Result<()> = (|| {
        let mut dst = File::create(&tmp_path)
            .with_context(|| format!("create {}", tmp_path.display()))?;
        let mut written = 0u64;
        write_payload(&mut dst, &mut written)?;
        ensure!(
            written == payload_bytes,
            "ple_cache wrote {written} bytes, expected {payload_bytes}"
        );
        dst.write_all(PLE_END_SENTINEL)?;
        dst.sync_data()?;
        evict_file_cache(&dst, 0, 0);
        drop(dst);

        let meta = PleCacheMeta {
            fmt_ver: CACHE_VER,
            tag: tag.to_string(),
            fingerprint: fp.clone(),
            payload_bytes,
            source: src_paths[0].display().to_string(),
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        fs::write(&tmp_meta, &meta_bytes)?;
        fs::rename(&tmp_meta, &meta_path)?;
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_file(&tmp_meta);
        crate::boot_report::notice(&format!(
            "PLE local NVMe cache write failed ({e}); falling back to streaming directly from {}",
            src_paths[0].display()
        ));
        return Ok(None);
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let mb_s = (payload_bytes as f64 / 1e6) / elapsed;
    let f = match File::open(&final_path) {
        Ok(f) => f,
        Err(e) => {
            crate::boot_report::notice(&format!(
                "PLE local NVMe cache reopen failed ({e}); falling back to {}",
                src_paths[0].display()
            ));
            return Ok(None);
        }
    };
    let _ = flock_shared(&f);
    crate::boot_report::notice(&format!(
        "PLE local NVMe cache READY: {} ({:.2} GiB in {:.1}s, {:.0} MB/s)",
        final_path.display(),
        payload_bytes as f64 / (1u64 << 30) as f64,
        elapsed,
        mb_s
    ));
    Ok(Some(StagedPleFile {
        file: f,
        path: final_path,
        payload_bytes,
        hit: false,
        source_class: src_class,
    }))
}

/// Helper: write `chunk` to `dst`, periodically flushing + evicting destination page cache so
/// copying 11–31 GiB never bloats Linux page cache on GB10 UMA.
fn write_chunk_uma_safe(
    dst: &mut File,
    buf: &[u8],
    written: &mut u64,
    since_flush: &mut u64,
) -> Result<()> {
    dst.write_all(buf)?;
    let n = buf.len() as u64;
    *written += n;
    *since_flush += n;
    if *since_flush >= DST_FLUSH_INTERVAL_BYTES {
        let _ = dst.sync_data();
        evict_file_cache(dst, 0, 0);
        *since_flush = 0;
    }
    Ok(())
}

/// Stage a single contiguous PLE file (e.g., Qwen4 `ple_ngram_nvfp4.bin`) to local NVMe when needed.
pub fn stage_single_file(
    tag: &str,
    src_path: &Path,
    payload_bytes: u64,
    geom_words: &[u64],
) -> Result<Option<StagedPleFile>> {
    stage_single_file_with(tag, src_path, payload_bytes, geom_words, None, None)
}

fn stage_single_file_with(
    tag: &str,
    src_path: &Path,
    payload_bytes: u64,
    geom_words: &[u64],
    override_mode: Option<PleLocalCacheMode>,
    override_dir: Option<&Path>,
) -> Result<Option<StagedPleFile>> {
    let srcs = [src_path];
    stage_with(
        tag,
        &srcs,
        payload_bytes,
        geom_words,
        override_mode,
        override_dir,
        |dst, written| {
            let mut src =
                File::open(src_path).with_context(|| format!("open {}", src_path.display()))?;
            let prog = crate::boot_report::Progress::new(
                "staging PLE table to local NVMe",
                payload_bytes,
                crate::boot_report::Unit::Bytes,
            );
            let mut buf = vec![0u8; COPY_CHUNK_BYTES];
            let mut rem = payload_bytes;
            let mut since_src_evict = 0u64;
            let mut since_dst_flush = 0u64;
            let mut src_pos = 0u64;
            while rem > 0 {
                let take = (rem as usize).min(buf.len());
                src.read_exact(&mut buf[..take])?;
                write_chunk_uma_safe(dst, &buf[..take], written, &mut since_dst_flush)?;
                prog.add(take as u64);
                rem -= take as u64;
                src_pos += take as u64;
                since_src_evict += take as u64;
                if since_src_evict >= SRC_EVICT_INTERVAL_BYTES {
                    evict_file_cache(&src, (src_pos - since_src_evict) as i64, since_src_evict as i64);
                    since_src_evict = 0;
                }
            }
            evict_file_cache(&src, 0, 0);
            prog.finish();
            Ok(())
        },
    )
}

/// Stage a sequence of shard byte ranges (e.g., Qwen4 raw BF16/FP8 PLE shards or EXL3 128-shard
/// trellis PLE) sequentially into ONE contiguous flat local NVMe file (`shard s` begins at
/// `sum_{i<s} ranges[i].len`).
pub fn stage_byte_ranges(
    tag: &str,
    ranges: &[ByteRangeSrc],
    geom_words: &[u64],
) -> Result<Option<StagedPleFile>> {
    stage_byte_ranges_with(tag, ranges, geom_words, None, None)
}

fn stage_byte_ranges_with(
    tag: &str,
    ranges: &[ByteRangeSrc],
    geom_words: &[u64],
    override_mode: Option<PleLocalCacheMode>,
    override_dir: Option<&Path>,
) -> Result<Option<StagedPleFile>> {
    if ranges.is_empty() {
        return Ok(None);
    }
    let payload_bytes: u64 = ranges.iter().map(|r| r.len).sum();
    let src_paths: Vec<&Path> = ranges.iter().map(|r| r.path.as_path()).collect();
    let mut full_geom = Vec::with_capacity(geom_words.len() + ranges.len() * 2);
    full_geom.extend_from_slice(geom_words);
    for r in ranges {
        full_geom.push(r.offset);
        full_geom.push(r.len);
    }
    stage_with(
        tag,
        &src_paths,
        payload_bytes,
        &full_geom,
        override_mode,
        override_dir,
        |dst, written| {
            let prog = crate::boot_report::Progress::new(
                "staging PLE table to local NVMe",
                payload_bytes,
                crate::boot_report::Unit::Bytes,
            );
            let mut buf = vec![0u8; COPY_CHUNK_BYTES];
            let mut open_path: Option<PathBuf> = None;
            let mut open_file: Option<File> = None;
            let mut since_dst_flush = 0u64;
            for r in ranges {
                if open_path.as_deref() != Some(r.path.as_path()) {
                    if let Some(prev) = open_file.take() {
                        evict_file_cache(&prev, 0, 0);
                    }
                    let f = File::open(&r.path)
                        .with_context(|| format!("open {}", r.path.display()))?;
                    open_file = Some(f);
                    open_path = Some(r.path.clone());
                }
                let src = open_file.as_mut().unwrap();
                src.seek(SeekFrom::Start(r.offset))?;
                let mut rem = r.len;
                let mut off_cur = r.offset;
                let mut since_src_evict = 0u64;
                while rem > 0 {
                    let take = (rem as usize).min(buf.len());
                    src.read_exact(&mut buf[..take])?;
                    write_chunk_uma_safe(dst, &buf[..take], written, &mut since_dst_flush)?;
                    prog.add(take as u64);
                    rem -= take as u64;
                    off_cur += take as u64;
                    since_src_evict += take as u64;
                    if since_src_evict >= SRC_EVICT_INTERVAL_BYTES {
                        evict_file_cache(src, (off_cur - since_src_evict) as i64, since_src_evict as i64);
                        since_src_evict = 0;
                    }
                }
                if since_src_evict > 0 {
                    evict_file_cache(src, (off_cur - since_src_evict) as i64, since_src_evict as i64);
                }
            }
            if let Some(prev) = open_file.take() {
                evict_file_cache(&prev, 0, 0);
            }
            prog.finish();
            Ok(())
        },
    )
}

/// Stage FP4L NVFP4 PLE shards (separate `[rows, 80]` nibble plane + `[rows, 10]` scale plane)
/// into ONE flat local NVMe file of contiguous **interleaved 90-byte records** (`80 B nibbles +
/// 10 B scales` per row). Cuts random decode/prefill NVMe IOPS in half (1 `pread` per row instead
/// of 2) while serving bit-identical bytes.
pub fn stage_fp4l_interleaved(
    tag: &str,
    shards: &[Fp4lShardSrc],
    geom_words: &[u64],
) -> Result<Option<StagedPleFile>> {
    stage_fp4l_interleaved_with(tag, shards, geom_words, None, None)
}

fn stage_fp4l_interleaved_with(
    tag: &str,
    shards: &[Fp4lShardSrc],
    geom_words: &[u64],
    override_mode: Option<PleLocalCacheMode>,
    override_dir: Option<&Path>,
) -> Result<Option<StagedPleFile>> {
    const NIB_BYTES: usize = 80;
    const SC_BYTES: usize = 10;
    const ROW_BYTES: usize = NIB_BYTES + SC_BYTES;
    const ROWS_PER_BATCH: usize = 65_536; // ~5.9 MiB interleaved per chunk

    if shards.is_empty() {
        return Ok(None);
    }
    let payload_bytes: u64 = shards.iter().map(|s| s.rows as u64 * ROW_BYTES as u64).sum();
    let src_paths: Vec<&Path> = shards.iter().map(|s| s.path.as_path()).collect();
    let mut full_geom = Vec::with_capacity(geom_words.len() + shards.len() * 3);
    full_geom.extend_from_slice(geom_words);
    for s in shards {
        full_geom.push(s.w_off);
        full_geom.push(s.s_off);
        full_geom.push(s.rows as u64);
    }
    stage_with(
        tag,
        &src_paths,
        payload_bytes,
        &full_geom,
        override_mode,
        override_dir,
        |dst, written| {
            let prog = crate::boot_report::Progress::new(
                "staging FP4L PLE table to local NVMe",
                payload_bytes,
                crate::boot_report::Unit::Bytes,
            );
            let mut w_buf = vec![0u8; ROWS_PER_BATCH * NIB_BYTES];
            let mut s_buf = vec![0u8; ROWS_PER_BATCH * SC_BYTES];
            let mut out_buf = vec![0u8; ROWS_PER_BATCH * ROW_BYTES];
            let mut open_path: Option<PathBuf> = None;
            let mut open_file: Option<File> = None;
            let mut since_dst_flush = 0u64;
            for sh in shards {
                if open_path.as_deref() != Some(sh.path.as_path()) {
                    if let Some(prev) = open_file.take() {
                        evict_file_cache(&prev, 0, 0);
                    }
                    let f = File::open(&sh.path)
                        .with_context(|| format!("open {}", sh.path.display()))?;
                    open_file = Some(f);
                    open_path = Some(sh.path.clone());
                }
                let src = open_file.as_ref().unwrap();
                let mut r0 = 0usize;
                while r0 < sh.rows {
                    let take = (sh.rows - r0).min(ROWS_PER_BATCH);
                    let w_len = take * NIB_BYTES;
                    let s_len = take * SC_BYTES;
                    let w_pos = sh.w_off + (r0 * NIB_BYTES) as u64;
                    let s_pos = sh.s_off + (r0 * SC_BYTES) as u64;
                    src.read_exact_at(&mut w_buf[..w_len], w_pos)?;
                    src.read_exact_at(&mut s_buf[..s_len], s_pos)?;
                    for i in 0..take {
                        let o = i * ROW_BYTES;
                        out_buf[o..o + NIB_BYTES]
                            .copy_from_slice(&w_buf[i * NIB_BYTES..(i + 1) * NIB_BYTES]);
                        out_buf[o + NIB_BYTES..o + ROW_BYTES]
                            .copy_from_slice(&s_buf[i * SC_BYTES..(i + 1) * SC_BYTES]);
                    }
                    let out_len = take * ROW_BYTES;
                    write_chunk_uma_safe(dst, &out_buf[..out_len], written, &mut since_dst_flush)?;
                    prog.add(out_len as u64);
                    evict_file_cache(src, w_pos as i64, w_len as i64);
                    evict_file_cache(src, s_pos as i64, s_len as i64);
                    r0 += take;
                }
            }
            if let Some(prev) = open_file.take() {
                evict_file_cache(&prev, 0, 0);
            }
            prog.finish();
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn mk_temp_dir(label: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!(
            "gb10_ple_cache_test_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn remote_fs_magic_table_covers_nas_filesystems() {
        assert_eq!(remote_fs_name_from_magic(0x6969), Some("NFS"));
        assert_eq!(remote_fs_name_from_magic(0xfe53_4d42), Some("SMB2"));
        assert_eq!(remote_fs_name_from_magic(0xff53_4d42), Some("CIFS"));
        assert_eq!(remote_fs_name_from_magic(0x6573_5546), Some("FUSE"));
        assert_eq!(remote_fs_name_from_magic(0x00c3_6400), Some("CephFS"));
        assert_eq!(remote_fs_name_from_magic(0x0102_1997), Some("9P"));
        assert_eq!(remote_fs_name_from_magic(0xef53), None); // ext4
        assert_eq!(remote_fs_name_from_magic(0x5846_5342), None); // XFS
        assert_eq!(remote_fs_name_from_magic(0x0102_1994), None); // tmpfs
        assert_eq!(remote_fs_name_from_magic(0x9123_683e), None); // btrfs
    }

    #[test]
    fn policy_matrix_auto_on_off() {
        // Off never stages.
        assert_eq!(
            should_stage_policy(PleLocalCacheMode::Off, StorageClass::Remote("NFS"), StorageClass::LocalFast, false),
            Ok(false)
        );
        // Auto skips local NVMe -> local NVMe (zero copy, zero overhead).
        assert_eq!(
            should_stage_policy(PleLocalCacheMode::Auto, StorageClass::LocalFast, StorageClass::LocalFast, true),
            Ok(false)
        );
        // Auto stages NAS (NFS) -> local NVMe.
        assert_eq!(
            should_stage_policy(PleLocalCacheMode::Auto, StorageClass::Remote("NFS"), StorageClass::LocalFast, false),
            Ok(true)
        );
        // Auto stages local rotational HDD -> local NVMe.
        assert_eq!(
            should_stage_policy(PleLocalCacheMode::Auto, StorageClass::LocalHdd, StorageClass::LocalFast, false),
            Ok(true)
        );
        // Auto refuses to copy NAS -> NAS (same or slow cache dir).
        assert!(should_stage_policy(
            PleLocalCacheMode::Auto,
            StorageClass::Remote("NFS"),
            StorageClass::Remote("NFS"),
            false
        )
        .is_err());
        assert!(should_stage_policy(
            PleLocalCacheMode::Auto,
            StorageClass::LocalHdd,
            StorageClass::LocalFast,
            true
        )
        .is_err());
        // On forces staging even from LocalFast to LocalFast, unless cache dir itself is slow.
        assert_eq!(
            should_stage_policy(PleLocalCacheMode::On, StorageClass::LocalFast, StorageClass::LocalFast, true),
            Ok(true)
        );
        assert!(should_stage_policy(
            PleLocalCacheMode::On,
            StorageClass::LocalFast,
            StorageClass::Remote("NFS"),
            false
        )
        .is_err());
    }

    #[test]
    fn stage_single_file_cold_miss_warm_hit_and_invalidation() {
        let root = mk_temp_dir("single");
        let src = root.join("ple_ngram_nvfp4.bin");
        let cache = root.join("cache");
        let payload: Vec<u8> = (0..(72 * 512)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        fs::write(&src, &payload).unwrap();

        // Cold stage (forced On since /tmp is LocalFast).
        let s1 = stage_single_file_with(
            "qwen4-nvfp4",
            &src,
            payload.len() as u64,
            &[512, 128, 72],
            Some(PleLocalCacheMode::On),
            Some(&cache),
        )
        .unwrap()
        .expect("cold stage should succeed");
        assert!(!s1.hit);
        assert_eq!(s1.payload_bytes, payload.len() as u64);
        let mut got = vec![0u8; payload.len()];
        s1.file.read_exact_at(&mut got, 0).unwrap();
        assert_eq!(got, payload);
        let path1 = s1.path.clone();
        drop(s1);

        // Warm hit on second call — identical path, hit == true, identical bytes.
        let s2 = stage_single_file_with(
            "qwen4-nvfp4",
            &src,
            payload.len() as u64,
            &[512, 128, 72],
            Some(PleLocalCacheMode::On),
            Some(&cache),
        )
        .unwrap()
        .expect("warm hit should succeed");
        assert!(s2.hit);
        assert_eq!(s2.path, path1);
        let mut got2 = vec![0u8; payload.len()];
        s2.file.read_exact_at(&mut got2, 0).unwrap();
        assert_eq!(got2, payload);
        drop(s2);

        // Mutating source size invalidates fingerprint and restages cleanly.
        let payload2: Vec<u8> = (0..(72 * 520)).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        fs::write(&src, &payload2).unwrap();
        let s3 = stage_single_file_with(
            "qwen4-nvfp4",
            &src,
            payload2.len() as u64,
            &[520, 128, 72],
            Some(PleLocalCacheMode::On),
            Some(&cache),
        )
        .unwrap()
        .expect("restage should succeed");
        assert!(!s3.hit);
        assert_ne!(s3.path, path1);
        let mut got3 = vec![0u8; payload2.len()];
        s3.file.read_exact_at(&mut got3, 0).unwrap();
        assert_eq!(got3, payload2);
        drop(s3);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stage_byte_ranges_concatenates_shards_bitwise() {
        let root = mk_temp_dir("ranges");
        let f0 = root.join("shard_a.safetensors");
        let f1 = root.join("shard_b.safetensors");
        let cache = root.join("cache");
        let mut b0 = vec![0xAAu8; 64]; // fake safetensors header
        let s0: Vec<u8> = (0..1020).map(|i| (i & 0xff) as u8).collect();
        let s1: Vec<u8> = (0..1020).map(|i| ((i + 77) & 0xff) as u8).collect();
        b0.extend_from_slice(&s0);
        b0.extend_from_slice(&[0xBBu8; 32]);
        b0.extend_from_slice(&s1);
        fs::write(&f0, &b0).unwrap();

        let mut b1 = vec![0xCCu8; 16];
        let s2: Vec<u8> = (0..1020).map(|i| ((i * 5 + 11) & 0xff) as u8).collect();
        b1.extend_from_slice(&s2);
        fs::write(&f1, &b1).unwrap();

        let ranges = vec![
            ByteRangeSrc { path: f0.clone(), offset: 64, len: 1020 },
            ByteRangeSrc { path: f0.clone(), offset: 64 + 1020 + 32, len: 1020 },
            ByteRangeSrc { path: f1.clone(), offset: 16, len: 1020 },
        ];
        let staged = stage_byte_ranges_with(
            "exl3-trellis",
            &ranges,
            &[3, 10, 102],
            Some(PleLocalCacheMode::On),
            Some(&cache),
        )
        .unwrap()
        .expect("range stage should succeed");
        let mut expected = Vec::new();
        expected.extend_from_slice(&s0);
        expected.extend_from_slice(&s1);
        expected.extend_from_slice(&s2);
        let mut got = vec![0u8; expected.len()];
        staged.file.read_exact_at(&mut got, 0).unwrap();
        assert_eq!(got, expected);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stage_fp4l_interleaves_80b_nibbles_and_10b_scales() {
        let root = mk_temp_dir("fp4l");
        let f0 = root.join("fp4l.safetensors");
        let cache = root.join("cache");
        let rows = 16usize;
        let header = vec![0x55u8; 40];
        let mut nibs = vec![0u8; rows * 80];
        let mut scs = vec![0u8; rows * 10];
        for r in 0..rows {
            for j in 0..80 {
                nibs[r * 80 + j] = ((r * 13 + j) & 0xff) as u8;
            }
            for j in 0..10 {
                scs[r * 10 + j] = ((r * 7 + j + 100) & 0xff) as u8;
            }
        }
        let mut raw = Vec::new();
        raw.extend_from_slice(&header);
        let w_off = raw.len() as u64;
        raw.extend_from_slice(&nibs);
        raw.extend_from_slice(&[0u8; 24]);
        let s_off = raw.len() as u64;
        raw.extend_from_slice(&scs);
        fs::write(&f0, &raw).unwrap();

        let staged = stage_fp4l_interleaved_with(
            "fp4l-nvfp4",
            &[Fp4lShardSrc { path: f0, w_off, s_off, rows }],
            &[1, rows as u64, 90],
            Some(PleLocalCacheMode::On),
            Some(&cache),
        )
        .unwrap()
        .expect("fp4l stage should succeed");
        assert_eq!(staged.payload_bytes, (rows * 90) as u64);
        for r in 0..rows {
            let mut rec = [0u8; 90];
            staged.file.read_exact_at(&mut rec, (r * 90) as u64).unwrap();
            assert_eq!(&rec[..80], &nibs[r * 80..(r + 1) * 80]);
            assert_eq!(&rec[80..90], &scs[r * 10..(r + 1) * 10]);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reap_stale_temps_keeps_live_pid_and_removes_dead_pid() {
        let root = mk_temp_dir("reap");
        let dead = root.join("qwen4-nvfp4-abc.gbple.tmp.4194300");
        let live = root.join(format!("qwen4-nvfp4-def.gbple.tmp.{}", std::process::id()));
        fs::write(&dead, vec![1u8; 4096]).unwrap();
        fs::write(&live, vec![2u8; 4096]).unwrap();
        let reclaimed = reap_stale_temps(&root);
        assert_eq!(reclaimed, 4096);
        assert!(!dead.exists(), "dead-pid temp must be reaped");
        assert!(live.exists(), "live-pid temp must NOT be touched");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lru_eviction_skips_active_flocked_entries_and_evicts_oldest_unlocked() {
        let root = mk_temp_dir("lru");
        let locked_old = root.join("old-locked.gbple");
        let unlocked_mid = root.join("mid-unlocked.gbple");
        let unlocked_new = root.join("new-unlocked.gbple");
        let keep = root.join("target.gbple");
        fs::write(&locked_old, vec![1u8; 8192]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&unlocked_mid, vec![2u8; 8192]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&unlocked_new, vec![3u8; 8192]).unwrap();

        // Simulate a running server holding LOCK_SH on `locked_old` (plus a try_clone'd fd).
        let active_fd = File::open(&locked_old).unwrap();
        assert!(flock_shared(&active_fd));
        {
            let cloned = active_fd.try_clone().unwrap();
            drop(cloned); // closing a dup fd must NOT drop LOCK_SH on active_fd!
        }

        // Simulate free space growing by 8192 after 1 eviction (stopping before evicting `unlocked_new`).
        let sim_free = std::cell::Cell::new(1000u64);
        let (evicted, reclaimed) = evict_lru_until_headroom(&root, &keep, 9000, |_| {
            let v = sim_free.get();
            if !unlocked_mid.exists() {
                sim_free.set(10_000);
                return Some(10_000);
            }
            Some(v)
        });
        assert_eq!(evicted, 1);
        assert_eq!(reclaimed, 8192);
        assert!(locked_old.exists(), "actively flocked PLE cache MUST NOT be evicted");
        assert!(!unlocked_mid.exists(), "oldest unlocked PLE cache MUST be evicted");
        assert!(unlocked_new.exists(), "newer cache kept once headroom met");
        drop(active_fd);
        let _ = fs::remove_dir_all(&root);
    }
}
