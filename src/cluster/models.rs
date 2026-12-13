//! Blob cache management (ops CLI): list / remove cached models and blobs. See `mod.rs` for the map.

use super::*;

// ---------------------------------------------------------------------------------------------------
// Blob cache management (ops CLI: --cached-models-list / --cached-models-remove /
// --cached-models-remove-all — MODEL-centric; the old blob-centric names are deprecated aliases)
// ---------------------------------------------------------------------------------------------------

/// Walk every symlink under `cache/models/<model_id>/`, calling `f(model_id, link_path, target)`.
fn walk_model_links(mut f: impl FnMut(&str, &Path, &Path)) {
    let mdir = cache_root().join("models");
    let Ok(models) = std::fs::read_dir(&mdir) else { return };
    for e in models.flatten() {
        let mid = e.file_name().to_string_lossy().to_string();
        let mut stack = vec![e.path()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for ent in rd.flatten() {
                let p = ent.path();
                let Ok(ft) = ent.file_type() else { continue };
                if ft.is_dir() { stack.push(p); continue; }
                if ft.is_symlink() {
                    if let Ok(t) = std::fs::read_link(&p) { f(&mid, &p, &t); }
                }
            }
        }
    }
}

fn fmt_gib(b: u64) -> String { format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64) }

/// The blobs (by hash) referenced by the assembled model dir `model_id` (empty if absent).
pub(super) fn model_blob_hashes(model_id: &str) -> Vec<String> {
    let mut v = Vec::new();
    walk_model_links(|mid, _p, t| {
        if mid == model_id {
            if let Some(h) = t.file_name() { v.push(h.to_string_lossy().to_string()); }
        }
    });
    v.sort(); v.dedup();
    v
}

/// Blob file size in `blobs/<hash>` (0 if missing).
fn blob_size(hash: &str) -> u64 {
    std::fs::metadata(blob_path(hash)).map(|m| m.len()).unwrap_or(0)
}

/// `--cached-models-list`: ONE line per assembled MODEL — name, total size (sum of its blob
/// files), blob count — plus a cache summary and any orphan-blob / interrupted-fetch tail.
pub fn list_cached_models() -> Result<()> {
    let mdir = cache_root().join("models");
    let mut names: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&mdir) {
        for e in rd.flatten() {
            let mid = e.file_name().to_string_lossy().to_string();
            if e.file_type().map(|ft| ft.is_dir()).unwrap_or(false) { names.push(mid); }
        }
    }
    names.sort();
    // B32: per model — its total (every blob it links), its blob count, and how much of it is SHARED with another
    // model (those blobs stay when this model is removed).
    let per_model: Vec<(String, Vec<String>)> = names.iter().map(|m| (m.clone(), model_blob_hashes(m))).collect();
    let mut refcount: HashMap<String, usize> = HashMap::new();
    for (_, hs) in &per_model { for h in hs { *refcount.entry(h.clone()).or_default() += 1; } }
    let mut rows: Vec<(String, u64, usize, usize, u64)> = Vec::new();
    let mut all_blobs: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (mid, hashes) in &per_model {
        let total: u64 = hashes.iter().map(|h| blob_size(h)).sum();
        let shared: Vec<&String> = hashes.iter().filter(|h| refcount[*h] > 1).collect();
        let shared_b: u64 = shared.iter().map(|h| blob_size(h)).sum();
        all_blobs.extend(hashes.iter().cloned());
        rows.push((mid.clone(), total, hashes.len(), shared.len(), shared_b));
    }
    let blob_dir = cache_root().join("blobs");
    let mut blob_total = 0u64;
    let mut n_blobs = 0usize;
    let mut tmp: Vec<(String, u64)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&blob_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            if name.starts_with("tmp.") { tmp.push((name, size)); }
            else { blob_total += size; n_blobs += 1; }
        }
    }
    let orphans: Vec<String> = std::fs::read_dir(&blob_dir).into_iter().flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| !n.starts_with("tmp.") && !all_blobs.contains(n))
        .collect();
    println!("cached models ({}):", rows.len());
    for (mid, total, n, ns, sb) in &rows {
        if *n == 0 {
            println!("  {mid}  (empty: nothing cached — a placeholder left by the legacy EXL3 sync; --cached-models-remove clears it)");
        } else if *ns > 0 {
            println!("  {mid}  {:>12}  {n} blob(s)  ({ns} blob(s), {} shared with other models)", fmt_gib(*total), fmt_gib(*sb));
        } else {
            println!("  {mid}  {:>12}  {n} blob(s)", fmt_gib(*total));
        }
    }
    println!("cache {} — {} blob(s), {} total", blob_dir.display(), n_blobs, fmt_gib(blob_total));
    if !orphans.is_empty() {
        let osz: u64 = orphans.iter().map(|h| blob_size(h)).sum();
        println!("-- {} orphan blob(s), {} (referenced by no model; --cached-stage-remove orphans or --cached-models-remove-all reclaims)", orphans.len(), fmt_gib(osz));
    }
    if !tmp.is_empty() {
        let t: u64 = tmp.iter().map(|x| x.1).sum();
        println!("-- {} interrupted-fetch partial(s), {} reclaimable (tmp.*; --cached-stage-remove tmp reclaims)", tmp.len(), fmt_gib(t));
    }
    let stage_items = scan_stage_items();
    if !stage_items.is_empty() {
        let sbytes: u64 = stage_items.iter().map(|i| i.bytes).sum();
        let mut buckets: Vec<&str> = stage_items.iter().map(|i| i.bucket.as_str()).collect();
        buckets.sort();
        buckets.dedup();
        println!(
            "-- non-model stage/PLE/loader cache in {}: {} across {} item(s) [{}] (--cached-stage-list to inspect, --cached-stage-remove / --cached-stage-remove-all to reclaim)",
            cache_root().display(),
            fmt_gib(sbytes),
            stage_items.len(),
            buckets.join(", "),
        );
    }
    Ok(())
}

fn is_glob(s: &str) -> bool { s.contains('*') || s.contains('?') }

/// Standard glob matcher (`*` = 0+ chars, `?` = 1 char), case-sensitive.
pub(super) fn glob_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' { pi += 1; }
    pi == p.len()
}

/// Match cached model dir(s) by exact name, unique prefix (4-char floor), or glob wildcard (`*`, `?`).
fn resolve_models(id: &str) -> Result<Vec<String>> {
    let mdir = cache_root().join("models");
    let mut all: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&mdir) {
        for e in rd.flatten() {
            if e.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                all.push(e.file_name().to_string_lossy().to_string());
            }
        }
    }
    all.sort();
    if is_glob(id) {
        if !id.chars().any(|c| c != '*' && c != '?') {
            bail!("refusing wildcard-only pattern '{id}' — use --cached-models-remove-all to clear the whole cache");
        }
        let matches: Vec<String> = all.iter().filter(|m| glob_match(id, m)).cloned().collect();
        if matches.is_empty() {
            let pat_lc = id.to_ascii_lowercase();
            let ci: Vec<&String> = all.iter().filter(|m| glob_match(&pat_lc, &m.to_ascii_lowercase())).collect();
            if !ci.is_empty() {
                let sample = ci.iter().take(3).map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
                bail!("no cached model matching '{id}' in {} (matching is case-sensitive; {} case-insensitive match(es), e.g. {sample})",
                      mdir.display(), ci.len());
            }
            bail!("no cached model matching '{id}' in {}", mdir.display());
        }
        return Ok(matches);
    }
    if id.len() < 4 { bail!("refusing to match an id shorter than 4 characters"); }
    if all.iter().any(|m| m == id) {
        return Ok(vec![id.to_string()]);
    }
    let matches: Vec<String> = all.into_iter().filter(|m| m.starts_with(id)).collect();
    match matches.len() {
        1 => Ok(matches),
        0 => bail!("no cached model matching '{id}' in {}", mdir.display()),
        n => bail!("'{id}' matches {n} models — give a longer prefix or use a wildcard (e.g. '{id}*')"),
    }
}

/// `--cached-models-remove <id|glob>...`: remove one or more cached MODELs — their assembled dir(s)
/// plus the blobs referenced by NO remaining model (shared blobs with remaining models stay;
/// blobs shared only among the removed models are reclaimed). Other models, unrelated orphans,
/// and in-flight `tmp.*` partials are untouched.
pub fn remove_cached_model(id: &str) -> Result<()> {
    remove_cached_models(&[id])
}

/// Remove all cached models matching one or more exact ids, unique prefixes, or glob patterns (`*`, `?`).
pub fn remove_cached_models<S: AsRef<str>>(patterns: &[S]) -> Result<()> {
    anyhow::ensure!(!patterns.is_empty(), "at least one model id or glob pattern is required");
    let mut mids: Vec<String> = Vec::new();
    for pat in patterns {
        mids.extend(resolve_models(pat.as_ref())?);
    }
    mids.sort();
    mids.dedup();
    let mut hashes: Vec<String> = Vec::new();
    for mid in &mids {
        hashes.extend(model_blob_hashes(mid));
    }
    hashes.sort();
    hashes.dedup();
    for mid in &mids {
        let mdir = cache_root().join("models").join(mid);
        std::fs::remove_dir_all(&mdir).with_context(|| format!("remove model dir {mdir:?}"))?;
    }
    // Delete the removed model(s)' blobs that no remaining model references (B32: only theirs —
    // other models' orphans and in-flight tmp.* partials of a running fetch are left to --cached-models-remove-all).
    let mut refs: std::collections::HashSet<String> = std::collections::HashSet::new();
    walk_model_links(|_m, _p, t| {
        if let Some(h) = t.file_name() { refs.insert(h.to_string_lossy().to_string()); }
    });
    let mut removed = 0u64;
    let mut n_removed = 0usize;
    for h in &hashes {
        if refs.contains(h) { continue; }
        let p = blob_path(h);
        if let Ok(md) = std::fs::metadata(&p) {
            let _ = std::fs::remove_file(&p);
            removed += md.len(); n_removed += 1;
        }
    }
    let kept = hashes.iter().filter(|h| blob_path(h).exists()).count();
    if mids.len() == 1 {
        println!("removed model {} — {n_removed} unreferenced blob(s) reclaimed, {}",
                 mids[0], fmt_gib(removed));
        println!("  {kept} of its blob(s) still referenced by other models were kept");
    } else {
        println!("removed {} model(s):", mids.len());
        for mid in &mids {
            println!("  {mid}");
        }
        println!("reclaimed {n_removed} unreferenced blob(s), {} ({kept} blob(s) still referenced by other models were kept)",
                 fmt_gib(removed));
    }
    Ok(())
}

/// `--cached-models-remove-all`: clear the whole cache (blobs incl. tmp.* partials + assembled
/// model dirs). The next head run re-syncs from scratch.
pub fn remove_all_cached_models() -> Result<()> {
    let dir = cache_root().join("blobs");
    let mut total = 0u64;
    let mut n = 0usize;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            total += e.metadata().map(|m| m.len()).unwrap_or(0);
            let _ = std::fs::remove_file(e.path());
            n += 1;
        }
    }
    let mdir = cache_root().join("models");
    if mdir.exists() { std::fs::remove_dir_all(&mdir).context("remove assembled model dirs")?; }
    println!("cleared {n} blob(s), {} — assembled model dirs removed; next head run re-syncs from scratch",
             fmt_gib(total));
    let stage_items = scan_stage_items();
    if !stage_items.is_empty() {
        let sbytes: u64 = stage_items.iter().map(|i| i.bytes).sum();
        println!(
            "note: {} of non-model stage/PLE/loader cache ({} item(s)) remains in {} (--cached-stage-list / --cached-stage-remove-all to reclaim)",
            fmt_gib(sbytes),
            stage_items.len(),
            cache_root().display(),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------
// Stage / PLE / loader cache management (ops CLI: --cached-stage-list / --cached-stage-remove /
// --cached-stage-remove-all — covers everything under --tp-cache outside models/ + referenced blobs)
// ---------------------------------------------------------------------------------------------------

/// Known non-model cache buckets under `<tp-cache>` (default `~/.cache/gb10_tp`), ordered by display priority.
const KNOWN_STAGE_BUCKETS: &[(&str, &str)] = &[
    ("stage_v1",      "post-repack GPU warm-boot slabs (*.gbstg / *.ink2stg)"),
    ("head-rank0",    "head rank-0 local staged shards"),
    ("naive-load",    "Naive-N0.5 local staged layer caches"),
    ("dsv41-load",    "DeepSeek-V4.1 local staged shard caches"),
    ("ple_v1",        "local NVMe PLE n-gram tables (*.gbple)"),
    ("ergo_stage_v1", "Ergo staged binary slabs (*.stg)"),
];

#[derive(Clone, Debug)]
struct StageCacheItem {
    /// `<bucket>/<name>` (or `other/<name>` for stray top-level files).
    id: String,
    bucket: String,
    name: String,
    path: PathBuf,
    /// Optional companion metadata file (e.g. `<stem>.meta.json` paired with `<stem>.gbple`).
    companion: Option<PathBuf>,
    is_dir: bool,
    bytes: u64,
    /// Human hint (e.g. source model dir read from `ple_v1/*.meta.json`).
    hint: Option<String>,
    /// True if another live `gb10_inference` process currently holds a shared `flock` on this file.
    in_use: bool,
}

/// Compute local disk size without following symlinks (prevents counting NAS targets symlinked by head-rank0).
fn local_disk_bytes(path: &Path) -> u64 {
    let Ok(md) = std::fs::symlink_metadata(path) else { return 0 };
    if md.file_type().is_symlink() {
        return 0;
    }
    if !md.is_dir() {
        return md.len();
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
            } else if let Ok(m) = std::fs::symlink_metadata(&p) {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

/// Probe whether another live process currently holds a `flock` (e.g. `LOCK_SH` on `ple_v1/*.gbple`).
fn is_flock_busy(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let Ok(f) = std::fs::File::open(path) else { return false };
        let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_UN); }
            false
        } else {
            let err = std::io::Error::last_os_error();
            err.raw_os_error() == Some(libc::EWOULDBLOCK) || err.raw_os_error() == Some(libc::EAGAIN)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Extract a compact source-model hint from a `ple_v1/*.meta.json` sidecar if present.
fn ple_meta_hint(meta_path: &Path) -> Option<String> {
    let txt = std::fs::read_to_string(meta_path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&txt).ok()?;
    let src = v.get("source")?.as_str()?;
    let p = Path::new(src);
    let label = p.parent()
        .and_then(|d| d.file_name())
        .or_else(|| p.file_name())
        .map(|s| s.to_string_lossy().to_string())?;
    if label.is_empty() { None } else { Some(label) }
}

/// Scan every non-model stage/PLE/loader item under `cache_root()`, including any unknown extra entries.
fn scan_stage_items() -> Vec<StageCacheItem> {
    let root = cache_root();
    let Ok(top) = std::fs::read_dir(&root) else { return Vec::new() };
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut stray_files: Vec<(String, PathBuf)> = Vec::new();
    for ent in top.flatten() {
        let name = ent.file_name().to_string_lossy().to_string();
        if name == "models" || name == "blobs" || name == "hashcache.json" {
            continue;
        }
        let p = ent.path();
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_dir() {
            dirs.push((name, p));
        } else {
            stray_files.push((name, p));
        }
    }
    // Order known buckets first in canonical order, then any extra discovered buckets alphabetically.
    dirs.sort_by(|a, b| {
        let ia = KNOWN_STAGE_BUCKETS.iter().position(|(k, _)| *k == a.0).unwrap_or(usize::MAX);
        let ib = KNOWN_STAGE_BUCKETS.iter().position(|(k, _)| *k == b.0).unwrap_or(usize::MAX);
        ia.cmp(&ib).then_with(|| a.0.cmp(&b.0))
    });

    let mut out = Vec::new();
    for (bucket, bdir) in dirs {
        let Ok(rd) = std::fs::read_dir(&bdir) else { continue };
        let mut raw_entries: Vec<(String, PathBuf, bool)> = Vec::new();
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            let p = e.path();
            let is_dir = e.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
            raw_entries.push((n, p, is_dir));
        }
        // For `ple_v1`, attach `<stem>.meta.json` to its paired `<stem>.gbple` so they list & delete as one unit.
        let mut paired_meta: std::collections::HashSet<String> = std::collections::HashSet::new();
        if bucket == "ple_v1" {
            for (n, _, is_dir) in &raw_entries {
                if !*is_dir {
                    if let Some(stem) = n.strip_suffix(".gbple") {
                        paired_meta.insert(format!("{stem}.meta.json"));
                    }
                }
            }
        }
        let mut bucket_items = Vec::new();
        for (name, path, is_dir) in raw_entries {
            if bucket == "ple_v1" && !is_dir && paired_meta.contains(&name) {
                continue;
            }
            let mut bytes = local_disk_bytes(&path);
            let mut companion = None;
            let mut hint = None;
            let mut in_use = false;
            if bucket == "ple_v1" && !is_dir {
                if let Some(stem) = name.strip_suffix(".gbple") {
                    let mp = bdir.join(format!("{stem}.meta.json"));
                    if mp.exists() {
                        bytes = bytes.saturating_add(local_disk_bytes(&mp));
                        hint = ple_meta_hint(&mp);
                        companion = Some(mp);
                    }
                    in_use = is_flock_busy(&path);
                }
            }
            bucket_items.push(StageCacheItem {
                id: format!("{bucket}/{name}"),
                bucket: bucket.clone(),
                name,
                path,
                companion,
                is_dir,
                bytes,
                hint,
                in_use,
            });
        }
        // Largest items first inside each bucket so disk hogs are immediately obvious.
        bucket_items.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        out.extend(bucket_items);
    }

    stray_files.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in stray_files {
        let bytes = local_disk_bytes(&path);
        out.push(StageCacheItem {
            id: format!("other/{name}"),
            bucket: "other".into(),
            name,
            path,
            companion: None,
            is_dir: false,
            bytes,
            hint: None,
            in_use: false,
        });
    }
    out
}

/// Return `(orphan_blob_paths, tmp_partial_paths_in_blobs)` under `cache_root()/blobs`.
fn scan_blob_reclaimables() -> (Vec<(PathBuf, u64)>, Vec<(PathBuf, u64)>) {
    let mut ref_blobs: std::collections::HashSet<String> = std::collections::HashSet::new();
    walk_model_links(|_mid, _p, t| {
        if let Some(h) = t.file_name() {
            ref_blobs.insert(h.to_string_lossy().to_string());
        }
    });
    let blob_dir = cache_root().join("blobs");
    let mut orphans = Vec::new();
    let mut tmps = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&blob_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let p = e.path();
            let sz = local_disk_bytes(&p);
            if name.starts_with("tmp.") {
                tmps.push((p, sz));
            } else if !ref_blobs.contains(&name) {
                orphans.push((p, sz));
            }
        }
    }
    (orphans, tmps)
}

fn bucket_description(bucket: &str) -> &'static str {
    KNOWN_STAGE_BUCKETS
        .iter()
        .find(|(k, _)| *k == bucket)
        .map(|(_, d)| *d)
        .unwrap_or("additional local cache")
}

fn is_tmp_partial_name(name: &str) -> bool {
    name.starts_with("tmp.") || name.contains(".tmp.")
}

/// Verify `path` resolves strictly inside `cache_root()` (defense in depth against stray paths).
fn ensure_inside_cache_root(path: &Path) -> Result<()> {
    let root = cache_root();
    anyhow::ensure!(
        path.starts_with(&root) && path != root,
        "refusing to delete path outside cache root {}: {}",
        root.display(),
        path.display()
    );
    Ok(())
}

fn delete_stage_item(item: &StageCacheItem) -> Result<u64> {
    ensure_inside_cache_root(&item.path)?;
    if item.is_dir {
        std::fs::remove_dir_all(&item.path)
            .with_context(|| format!("remove cache dir {}", item.path.display()))?;
    } else if item.path.exists() || std::fs::symlink_metadata(&item.path).is_ok() {
        std::fs::remove_file(&item.path)
            .with_context(|| format!("remove cache file {}", item.path.display()))?;
    }
    if let Some(comp) = &item.companion {
        ensure_inside_cache_root(comp)?;
        if comp.exists() {
            let _ = std::fs::remove_file(comp);
        }
    }
    Ok(item.bytes)
}

/// `--cached-stage-list`: list all non-model caches under `--tp-cache` (`~/.cache/gb10_tp`) —
/// GPU stage slabs (`stage_v1`), head rank-0 shards (`head-rank0`), Naive/DSv41 staged dirs,
/// local NVMe PLE tables (`ple_v1`), Ergo slabs (`ergo_stage_v1`), orphan blobs, `tmp.*` partials,
/// and a full per-bucket + grand-total disk summary.
pub fn list_cached_stage() -> Result<()> {
    let root = cache_root();
    let items = scan_stage_items();
    let (orphans, blob_tmps) = scan_blob_reclaimables();

    // Also compute models/blobs total so the user gets one honest picture of all of ~/.cache/gb10_tp.
    let mdir = root.join("models");
    let n_models = std::fs::read_dir(&mdir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .count();
    let blob_dir = root.join("blobs");
    let mut blobs_total = 0u64;
    let mut n_blobs = 0usize;
    if let Ok(rd) = std::fs::read_dir(&blob_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let sz = local_disk_bytes(&e.path());
            blobs_total = blobs_total.saturating_add(sz);
            if !name.starts_with("tmp.") {
                n_blobs += 1;
            }
        }
    }
    let orphan_bytes: u64 = orphans.iter().map(|x| x.1).sum();
    let tmp_blob_bytes: u64 = blob_tmps.iter().map(|x| x.1).sum();
    let hashcache_bytes = local_disk_bytes(&root.join("hashcache.json"));

    println!("cached stage / PLE / loader files in {} ({} item(s)):", root.display(), items.len());
    let mut cur_bucket: Option<&str> = None;
    let mut bucket_totals: Vec<(String, usize, u64)> = Vec::new();
    for item in &items {
        if cur_bucket != Some(item.bucket.as_str()) {
            cur_bucket = Some(item.bucket.as_str());
            let bcount = items.iter().filter(|x| x.bucket == item.bucket).count();
            let bbytes: u64 = items.iter().filter(|x| x.bucket == item.bucket).map(|x| x.bytes).sum();
            bucket_totals.push((item.bucket.clone(), bcount, bbytes));
            println!(
                "\n  [{}] — {} ({} item(s), {})",
                item.bucket,
                bucket_description(&item.bucket),
                bcount,
                fmt_gib(bbytes),
            );
        }
        let kind = if item.is_dir { "dir " } else { "file" };
        let mut tags = Vec::new();
        if let Some(h) = &item.hint {
            tags.push(format!("source: {h}"));
        }
        if item.in_use {
            tags.push("IN USE (flock)".into());
        }
        if is_tmp_partial_name(&item.name) {
            tags.push("partial tmp".into());
        }
        if tags.is_empty() {
            println!("    {:>10}  {kind}  {}", fmt_gib(item.bytes), item.id);
        } else {
            println!("    {:>10}  {kind}  {}  [{}]", fmt_gib(item.bytes), item.id, tags.join("; "));
        }
    }

    if !orphans.is_empty() {
        println!(
            "\n  [orphans] — {} unreferenced blob(s) in blobs/, {} (--cached-stage-remove orphans to reclaim)",
            orphans.len(),
            fmt_gib(orphan_bytes),
        );
    }
    if !blob_tmps.is_empty() {
        println!(
            "\n  [tmp] — {} interrupted-fetch partial(s) in blobs/, {} (--cached-stage-remove tmp to reclaim)",
            blob_tmps.len(),
            fmt_gib(tmp_blob_bytes),
        );
    }

    let stage_total: u64 = items.iter().map(|i| i.bytes).sum();
    let grand_total = blobs_total.saturating_add(stage_total).saturating_add(hashcache_bytes);
    println!("\ncache summary ({}):", root.display());
    println!(
        "  {:<16} {:>10}  ({} model(s), {} blob(s); {} orphan(s) = {})",
        "models/blobs",
        fmt_gib(blobs_total),
        n_models,
        n_blobs,
        orphans.len(),
        fmt_gib(orphan_bytes),
    );
    for (b, cnt, sz) in &bucket_totals {
        println!("  {:<16} {:>10}  ({} item(s))", b, fmt_gib(*sz), cnt);
    }
    if hashcache_bytes > 0 {
        println!("  {:<16} {:>10}", "hashcache.json", fmt_gib(hashcache_bytes));
    }
    println!(
        "  {:<16} {:>10}  ({} outside models/blobs; {} reclaimable without touching models)",
        "total",
        fmt_gib(grand_total),
        fmt_gib(stage_total.saturating_add(hashcache_bytes)),
        fmt_gib(stage_total.saturating_add(orphan_bytes).saturating_add(tmp_blob_bytes)),
    );
    println!("hint: remove items, whole buckets (e.g. stage_v1, ple_v1, head-rank0, naive-load, dsv41-load, ergo_stage_v1, orphans, tmp), or globs with:");
    println!("  --cached-stage-remove <ID|BUCKET|GLOB>...   or   --cached-stage-remove-all");
    Ok(())
}

/// Remove one or more stage/PLE/loader cache items, whole buckets, globs, `orphans`, or `tmp` partials.
pub fn remove_cached_stage<S: AsRef<str>>(patterns: &[S]) -> Result<()> {
    anyhow::ensure!(
        !patterns.is_empty(),
        "at least one item id, bucket name, or glob pattern is required"
    );
    let items = scan_stage_items();
    let root = cache_root();
    let known_bucket_names: std::collections::HashSet<&str> =
        KNOWN_STAGE_BUCKETS.iter().map(|(k, _)| *k).collect();
    let active_buckets: std::collections::HashSet<&str> =
        items.iter().map(|i| i.bucket.as_str()).collect();

    let mut want_orphans = false;
    let mut want_tmp = false;
    let mut want_hashcache = false;
    let mut empty_buckets_to_prune: Vec<PathBuf> = Vec::new();
    let mut selected_indices: Vec<usize> = Vec::new();

    for raw in patterns {
        let pat = raw.as_ref().trim().trim_end_matches('/');
        if pat.is_empty() {
            bail!("empty pattern is not allowed");
        }
        if pat.contains("..") || pat.starts_with('/') || pat.starts_with('\\') {
            bail!("refusing unsafe path pattern '{pat}' — pass a cache id (e.g. stage_v1/...), bucket name, or glob");
        }
        if pat == "models" || pat == "blobs" || pat.starts_with("models/") || pat.starts_with("blobs/") {
            bail!("'{pat}' belongs to cached TP models — use --cached-models-remove or --cached-stage-remove orphans");
        }
        match pat {
            "orphans" | "orphan" | "orphan-blobs" => {
                want_orphans = true;
                continue;
            }
            "tmp" | "partials" => {
                want_tmp = true;
                continue;
            }
            "hashcache.json" | "hashcache" => {
                want_hashcache = true;
                continue;
            }
            _ => {}
        }

        // Exact bucket name (e.g. `stage_v1`, `ple_v1`, `head-rank0`, `naive-load`, `dsv41-load`, `ergo_stage_v1`, or discovered dir)
        if active_buckets.contains(pat) || known_bucket_names.contains(pat) {
            let mut matched_any = false;
            for (idx, it) in items.iter().enumerate() {
                if it.bucket == pat {
                    selected_indices.push(idx);
                    matched_any = true;
                }
            }
            if !matched_any {
                let bpath = root.join(pat);
                if bpath.is_dir() {
                    empty_buckets_to_prune.push(bpath);
                } else {
                    bail!("cache bucket '{pat}' is empty or absent in {}", root.display());
                }
            }
            continue;
        }

        if is_glob(pat) {
            if !pat.chars().any(|c| c != '*' && c != '?' && c != '/') {
                bail!("refusing wildcard-only pattern '{pat}' — use --cached-stage-remove-all to clear all stage caches");
            }
            let has_slash = pat.contains('/');
            let matched: Vec<usize> = items
                .iter()
                .enumerate()
                .filter(|(_, it)| {
                    if has_slash {
                        glob_match(pat, &it.id)
                    } else {
                        glob_match(pat, &it.name) || glob_match(pat, &it.id)
                    }
                })
                .map(|(idx, _)| idx)
                .collect();
            if matched.is_empty() {
                let pat_lc = pat.to_ascii_lowercase();
                let ci: Vec<&str> = items
                    .iter()
                    .filter(|it| {
                        if has_slash {
                            glob_match(&pat_lc, &it.id.to_ascii_lowercase())
                        } else {
                            glob_match(&pat_lc, &it.name.to_ascii_lowercase())
                                || glob_match(&pat_lc, &it.id.to_ascii_lowercase())
                        }
                    })
                    .map(|it| it.id.as_str())
                    .collect();
                if !ci.is_empty() {
                    let sample = ci.iter().take(3).copied().collect::<Vec<_>>().join(", ");
                    bail!(
                        "no stage cache entry matching '{pat}' in {} (matching is case-sensitive; {} case-insensitive match(es), e.g. {sample})",
                        root.display(),
                        ci.len()
                    );
                }
                bail!("no stage cache entry matching '{pat}' in {}", root.display());
            }
            selected_indices.extend(matched);
            continue;
        }

        if pat.len() < 4 {
            bail!("refusing to match an id shorter than 4 characters ('{pat}')");
        }

        // Exact match on `<bucket>/<name>`
        if let Some((idx, _)) = items.iter().enumerate().find(|(_, it)| it.id == pat) {
            selected_indices.push(idx);
            continue;
        }
        // Exact match on bare `<name>` (unique)
        let exact_name: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, it)| it.name == pat)
            .map(|(idx, _)| idx)
            .collect();
        if exact_name.len() == 1 {
            selected_indices.push(exact_name[0]);
            continue;
        } else if exact_name.len() > 1 {
            let sample = exact_name.iter().take(3).map(|&i| items[i].id.as_str()).collect::<Vec<_>>().join(", ");
            bail!("'{pat}' matches {} entries ({sample}) — qualify with <bucket>/<name>", exact_name.len());
        }

        // Unique prefix match on `<bucket>/<name>` or bare `<name>`
        let has_slash = pat.contains('/');
        let pref: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, it)| {
                if has_slash {
                    it.id.starts_with(pat)
                } else {
                    it.name.starts_with(pat) || it.id.starts_with(pat)
                }
            })
            .map(|(idx, _)| idx)
            .collect();
        match pref.len() {
            1 => selected_indices.push(pref[0]),
            0 => bail!("no stage cache entry matching '{pat}' in {}", root.display()),
            n => {
                let sample = pref.iter().take(3).map(|&i| items[i].id.as_str()).collect::<Vec<_>>().join(", ");
                bail!(
                    "'{pat}' matches {n} entries (e.g. {sample}) — give a longer prefix or use a wildcard (e.g. '{pat}*')"
                );
            }
        }
    }

    if want_tmp {
        for (idx, it) in items.iter().enumerate() {
            if is_tmp_partial_name(&it.name) {
                selected_indices.push(idx);
            }
        }
    }

    selected_indices.sort();
    selected_indices.dedup();

    let mut total_bytes = 0u64;
    let mut removed_ids: Vec<String> = Vec::new();
    let mut skipped_in_use: Vec<String> = Vec::new();

    for idx in selected_indices {
        let item = &items[idx];
        if item.in_use {
            skipped_in_use.push(item.id.clone());
            continue;
        }
        total_bytes = total_bytes.saturating_add(delete_stage_item(item)?);
        removed_ids.push(item.id.clone());
    }

    for bpath in empty_buckets_to_prune {
        ensure_inside_cache_root(&bpath)?;
        let _ = std::fs::remove_dir(&bpath);
    }

    let mut n_orphans_removed = 0usize;
    let mut orphan_bytes_removed = 0u64;
    let mut n_tmp_blobs_removed = 0usize;
    let mut tmp_blob_bytes_removed = 0u64;

    if want_orphans || want_tmp {
        let (orphans, blob_tmps) = scan_blob_reclaimables();
        if want_orphans {
            for (p, sz) in orphans {
                ensure_inside_cache_root(&p)?;
                if std::fs::remove_file(&p).is_ok() {
                    n_orphans_removed += 1;
                    orphan_bytes_removed = orphan_bytes_removed.saturating_add(sz);
                }
            }
        }
        if want_tmp {
            for (p, sz) in blob_tmps {
                ensure_inside_cache_root(&p)?;
                if std::fs::remove_file(&p).is_ok() {
                    n_tmp_blobs_removed += 1;
                    tmp_blob_bytes_removed = tmp_blob_bytes_removed.saturating_add(sz);
                }
            }
        }
    }

    let mut hashcache_removed = 0u64;
    if want_hashcache {
        let hc = root.join("hashcache.json");
        if hc.exists() {
            let sz = local_disk_bytes(&hc);
            if std::fs::remove_file(&hc).is_ok() {
                hashcache_removed = sz;
            }
        }
    }

    let grand = total_bytes
        .saturating_add(orphan_bytes_removed)
        .saturating_add(tmp_blob_bytes_removed)
        .saturating_add(hashcache_removed);

    if !removed_ids.is_empty() {
        println!("removed {} stage cache entry(ies):", removed_ids.len());
        for id in &removed_ids {
            println!("  {id}");
        }
    }
    if n_orphans_removed > 0 {
        println!("reclaimed {n_orphans_removed} orphan blob(s), {}", fmt_gib(orphan_bytes_removed));
    }
    if n_tmp_blobs_removed > 0 {
        println!("reclaimed {n_tmp_blobs_removed} interrupted-fetch tmp.* partial(s), {}", fmt_gib(tmp_blob_bytes_removed));
    }
    if hashcache_removed > 0 {
        println!("removed hashcache.json, {}", fmt_gib(hashcache_removed));
    }
    for id in &skipped_in_use {
        eprintln!("warning: skipped {id} — currently locked/in-use by a running gb10_inference process");
    }
    println!("total reclaimed: {}", fmt_gib(grand));
    Ok(())
}

/// `--cached-stage-remove-all`: clear ALL non-model stage/PLE/loader caches (`stage_v1`,
/// `head-rank0`, `naive-load`, `dsv41-load`, `ple_v1` [skipping live-locked files], `ergo_stage_v1`,
/// any unknown entries), plus orphan blobs, `tmp.*` partials, and `hashcache.json`.
/// Assembled `models/` and their referenced `blobs/` are preserved untouched.
pub fn remove_all_cached_stage() -> Result<()> {
    let root = cache_root();
    let items = scan_stage_items();
    let (orphans, blob_tmps) = scan_blob_reclaimables();

    let mut total_bytes = 0u64;
    let mut n_items = 0usize;
    let mut skipped_in_use: Vec<String> = Vec::new();
    let mut touched_buckets: std::collections::HashSet<String> = std::collections::HashSet::new();

    for item in &items {
        if item.in_use {
            skipped_in_use.push(item.id.clone());
            continue;
        }
        total_bytes = total_bytes.saturating_add(delete_stage_item(item)?);
        n_items += 1;
        touched_buckets.insert(item.bucket.clone());
    }

    // Prune now-empty known/touched bucket directories (leaves locked files' dir intact).
    for (k, _) in KNOWN_STAGE_BUCKETS {
        touched_buckets.insert((*k).to_string());
    }
    for b in touched_buckets {
        if b == "other" || b == "models" || b == "blobs" {
            continue;
        }
        let bp = root.join(&b);
        if bp.is_dir() {
            let _ = std::fs::remove_dir(&bp);
        }
    }

    let mut n_orphans = 0usize;
    let mut orphan_bytes = 0u64;
    for (p, sz) in orphans {
        ensure_inside_cache_root(&p)?;
        if std::fs::remove_file(&p).is_ok() {
            n_orphans += 1;
            orphan_bytes = orphan_bytes.saturating_add(sz);
        }
    }

    let mut n_tmps = 0usize;
    let mut tmp_bytes = 0u64;
    for (p, sz) in blob_tmps {
        ensure_inside_cache_root(&p)?;
        if std::fs::remove_file(&p).is_ok() {
            n_tmps += 1;
            tmp_bytes = tmp_bytes.saturating_add(sz);
        }
    }

    let hc = root.join("hashcache.json");
    let mut hc_bytes = 0u64;
    if hc.exists() {
        let sz = local_disk_bytes(&hc);
        if std::fs::remove_file(&hc).is_ok() {
            hc_bytes = sz;
        }
    }

    let grand = total_bytes
        .saturating_add(orphan_bytes)
        .saturating_add(tmp_bytes)
        .saturating_add(hc_bytes);

    for id in &skipped_in_use {
        eprintln!("warning: skipped {id} — currently locked/in-use by a running gb10_inference process");
    }
    println!(
        "cleared {n_items} stage/PLE/loader item(s) ({}), {n_orphans} orphan blob(s) ({}), {n_tmps} tmp.* partial(s) ({}) — total reclaimed: {} (assembled models/ preserved)",
        fmt_gib(total_bytes),
        fmt_gib(orphan_bytes),
        fmt_gib(tmp_bytes),
        fmt_gib(grand),
    );
    Ok(())
}

// -- deprecated aliases (the old blob-centric names; warn once, route to the model-centric ops) --

/// DEPRECATED alias for `--cached-models-list` (was: one line per BLOB). Warns once.
pub fn list_model_blobs() -> Result<()> {
    eprintln!("warning: --list-model-blobs is deprecated — use --cached-models-list (lists MODELS, not blobs)");
    list_cached_models()
}

/// DEPRECATED alias for `--cached-models-remove <model-id>` (was: remove one BLOB by hash).
/// The argument is now a MODEL name/prefix.
pub fn remove_model_blob(id: &str) -> Result<()> {
    eprintln!("warning: --remove-model-blob is deprecated — use --cached-models-remove <model> (removes a MODEL, not a blob)");
    remove_cached_model(id)
}

/// DEPRECATED alias for `--cached-models-remove-all`. Warns once.
pub fn clear_model_blobs() -> Result<()> {
    eprintln!("warning: --clear-model-blobs is deprecated — use --cached-models-remove-all");
    remove_all_cached_models()
}
