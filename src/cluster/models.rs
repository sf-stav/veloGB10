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
        println!("-- {} orphan blob(s), {} (referenced by no model; --cached-models-remove-all reclaims)", orphans.len(), fmt_gib(osz));
    }
    if !tmp.is_empty() {
        let t: u64 = tmp.iter().map(|x| x.1).sum();
        println!("-- {} interrupted-fetch partial(s), {} reclaimable (tmp.*)", tmp.len(), fmt_gib(t));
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
