//! Layer 3 Anti-Drift Mechanical Static Guards (`#[cfg(test)]` only — 0 B binary / 0.00 ms runtime cost).
//!
//! Enforces four cross-family invariants mechanically via `cargo test`:
//! 1. `ptx_local_spill_ratchet`: pins exact `.local` stack-frame kernel counts per built PTX module.
//! 2. `pdl_entry_all_families`: verifies `griddepcontrol.wait` in compiled PTX across all 7 PDL modules.
//! 3. `no_raw_safetensors_reads_ratchet`: prevents new loaders from bypassing `crate::io::ShardReader`.
//! 4. `shared_module_flags_are_family_agnostic`: enforces AGENTS.md §7 in neutral/shared modules.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn split_ptx_entries(ptx: &str) -> Vec<(String, &str)> {
        let mut out = Vec::new();
        let needle = ".visible .entry ";
        let idxs: Vec<usize> = ptx.match_indices(needle).map(|(i, _)| i).collect();
        for (k, &start) in idxs.iter().enumerate() {
            let end = idxs.get(k + 1).copied().unwrap_or(ptx.len());
            let body = &ptx[start..end];
            let rest = &body[needle.len()..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                out.push((name, body));
            }
        }
        out
    }

    /// Guard 1: Every compiled PTX module in `build.rs` has an exact ratcheted ceiling on kernels
    /// declaring `.local` memory (register spills or dynamically-indexed local arrays).
    /// Counts may only decrease (and tightening the baseline locks the win permanently).
    #[test]
    fn ptx_local_spill_ratchet() {
        let ptx_dir = repo_root().join("src/ptx");
        // Exact per-module `.local` kernel counts for all 20 PTX modules built by `build.rs`.
        let baseline: &[(&str, usize)] = &[
            ("gpu_batch.ptx", 33),
            ("gpu_kernels.ptx", 1),
            ("gpu_dsv4.ptx", 0),
            ("gpu_dsv4_attn.ptx", 0),
            ("gpu_dsv4_comp.ptx", 0),
            ("gpu_dflash.ptx", 0),
            ("gpu_dspark.ptx", 0),
            ("gpu_vision.ptx", 0),
            ("mxfp4_bench.ptx", 0),
            ("gpu_mxfp4.ptx", 4),
            ("gpu_mxfp4_moe.ptx", 0),
            ("gpu_w4a4.ptx", 1),
            ("exl3_bench.ptx", 8),
            ("gpu_naive.ptx", 3),
            ("gpu_naive_draft.ptx", 1),
            ("gpu_dsv41.ptx", 34),
            ("gpu_fp4l.ptx", 0),
            ("gpu_inkling2.ptx", 32),
            ("gpu_gemma4.ptx", 0),
            ("gpu_ling32.ptx", 0),
            ("gpu_ergo.ptx", 0),
            ("gpu_minicpm5.ptx", 0),
            ("gpu_flint.ptx", 0),
            ("gpu_kimi31.ptx", 0),
        ];

        let mut regressions = Vec::new();
        let mut improvements = Vec::new();
        for &(file, max_allowed) in baseline {
            let path = ptx_dir.join(file);
            let txt = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("missing built PTX {}: {e}", path.display()));
            let entries = split_ptx_entries(&txt);
            assert!(
                !entries.is_empty(),
                "{file}: found 0 .visible .entry kernels — PTX parser broken"
            );
            let local_kernels: Vec<String> = entries
                .into_iter()
                .filter(|(_, body)| body.contains(".local ") || body.contains(".local\t"))
                .map(|(name, _)| name)
                .collect();
            if local_kernels.len() > max_allowed {
                regressions.push(format!(
                    "{file}: {} kernels with .local (max {max_allowed}) -> {:?}",
                    local_kernels.len(),
                    &local_kernels[..local_kernels.len().min(6)]
                ));
            } else if local_kernels.len() < max_allowed {
                improvements.push(format!(
                    "{file}: {} -> {} (tighten baseline in src/parity_guards.rs!)",
                    max_allowed,
                    local_kernels.len()
                ));
            }
        }
        assert!(
            regressions.is_empty(),
            "PTX .local spill regression detected:\n  {}",
            regressions.join("\n  ")
        );
        assert!(
            improvements.is_empty(),
            "PTX .local spill count IMPROVED — tighten baseline in src/parity_guards.rs to lock it in:\n  {}",
            improvements.join("\n  ")
        );
    }

    /// Guard 2: Every `__global__` kernel across all 7 PDL-enabled PTX modules must emit
    /// `griddepcontrol.wait` in compiled PTX (catching both direct and macro-expanded kernels),
    /// unless explicitly listed in the small probe/metadata exempt list.
    #[test]
    fn pdl_entry_all_families() {
        let ptx_dir = repo_root().join("src/ptx");
        let suites: &[(&str, usize, &[&str])] = &[
            ("gpu_naive.ptx", 50, &["nv_kernel_build_id"]),
            ("gpu_naive_draft.ptx", 20, &["nd_kernel_build_id"]),
            ("gpu_gemma4.ptx", 50, &["g4_kernel_build_id"]),
            ("gpu_ling32.ptx", 50, &[]),
            ("gpu_flint.ptx", 60, &[]),
            ("gpu_inkling2.ptx", 100, &[]),
            ("gpu_ergo.ptx", 100, &[]),
            ("gpu_minicpm5.ptx", 70, &[]),
            ("gpu_kimi31.ptx", 75, &[]),
            ("gpu_fp4l.ptx", 20, &["kernel_build_id"]),
            (
                "gpu_dsv41.ptx",
                100,
                &[
                    "d41x_xc_clock",
                    "d41x_xc_ctx_layout",
                    "d41x_md_sizes",
                    "d41x_mp_sizes",
                    "d41x_dw_sizes",
                    "d41x_l2_paced",
                    "d41x_dd_sizes",
                    "d41x_mc_sizes",
                    "d41_idx_abi",
                ],
            ),
        ];

        let mut violations = Vec::new();
        let mut stale = Vec::new();
        for &(file, min_kernels, exempt) in suites {
            let txt = std::fs::read_to_string(ptx_dir.join(file))
                .unwrap_or_else(|e| panic!("read {file}: {e}"));
            let entries = split_ptx_entries(&txt);
            assert!(
                entries.len() >= min_kernels,
                "{file}: found only {} kernels (expected >= {min_kernels})",
                entries.len()
            );
            let exempt_set: BTreeSet<&str> = exempt.iter().copied().collect();
            let mut missing_set: BTreeSet<String> = BTreeSet::new();
            for (name, body) in entries {
                if !body.contains("griddepcontrol.wait") {
                    if !exempt_set.contains(name.as_str()) {
                        violations.push(format!("{file}: {name}"));
                    }
                    missing_set.insert(name);
                }
            }
            for &ex in exempt {
                if !missing_set.contains(ex) {
                    stale.push(format!("{file}: {ex}"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "Kernels missing PDL `griddepcontrol.wait`:\n  {}",
            violations.join("\n  ")
        );
        assert!(
            stale.is_empty(),
            "Stale PDL exemptions (kernel now has wait or was removed — prune list):\n  {}",
            stale.join("\n  ")
        );
    }

    fn walk_rs(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                walk_rs(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }

    /// Guard 3: Prevents new runtime weight loaders from reading `.safetensors` files via raw
    /// `SafeTensors::deserialize` / `std::fs::read` instead of `crate::io::ShardReader`.
    /// Existing legacy/drafter/offline-tool files sit on an exact shrinking allow-list.
    #[test]
    fn no_raw_safetensors_reads_ratchet() {
        let src_dir = repo_root().join("src");
        let mut files = Vec::new();
        walk_rs(&src_dir, &mut files);
        files.sort();

        // Exact allow-list of non-test files currently calling `SafeTensors::deserialize` directly.
        // Shrink this list as remaining drafter/legacy loaders move to `crate::io::ShardReader`.
        let allowed: BTreeSet<&str> = [
            "src/cli/probe_df2_round.rs",
            "src/cli/quantize.rs",
            "src/cli/stq.rs",
            "src/dflash.rs",
            "src/dflash2/load.rs",
            "src/dflash2/round/state.rs",
            "src/dspark/load.rs",
            "src/dsv4_convert.rs",
            "src/dsv4_load.rs",
            "src/gpu/load.rs",
            "src/inkling2/actq/probe.rs",
            "src/model.rs",
            "src/naive/cpu.rs",
            "src/naive/drafter_cpu.rs",
            "src/naive/drafter_gpu.rs",
        ]
        .into_iter()
        .collect();

        let mut found: BTreeSet<String> = BTreeSet::new();
        for p in files {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname == "parity_guards.rs" {
                continue;
            }
            let rel = p
                .strip_prefix(repo_root())
                .unwrap()
                .to_string_lossy()
                .to_string();
            let txt = std::fs::read_to_string(&p).unwrap_or_default();
            let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
            let has_raw = code.lines().any(|l| {
                let t = l.trim_start();
                !t.starts_with("//") && t.contains("SafeTensors::deserialize")
            });
            if has_raw {
                found.insert(rel);
            }
        }

        let new_violators: Vec<&String> = found
            .iter()
            .filter(|r| !allowed.contains(r.as_str()))
            .collect();
        let stale: Vec<&&str> = allowed
            .iter()
            .filter(|a| !found.contains(**a))
            .collect();
        assert!(
            new_violators.is_empty(),
            "New raw SafeTensors::deserialize loader(s) bypass crate::io::ShardReader: {new_violators:?}"
        );
        assert!(
            stale.is_empty(),
            "Stale SafeTensors allow-list entries (migrated to ShardReader — remove to lock in!): {stale:?}"
        );
    }

    /// Guard 4: Enforces AGENTS.md §7 in shared/neutral modules — no new family-prefixed CLI
    /// flag (`opt!("dsv41-...")`, `opt!("naive-...")`, etc.) may be read inside shared transport,
    /// server, cluster, scheduling, or I/O modules outside the shrinking legacy alias allow-list.
    #[test]
    fn shared_module_flags_are_family_agnostic() {
        let shared_paths = [
            "src/server",
            "src/net",
            "src/cluster",
            "src/kelly_sched.rs",
            "src/elastic_pool.rs",
            "src/shard_plan.rs",
            "src/exl3.rs",
            "src/cuda_graph.rs",
            "src/uma_mem.rs",
            "src/dsv41/tp/rdma.rs",
        ];
        let prefixes = [
            "dsv41-",
            "naive-",
            "gemma4-",
            "ling32-",
            "flint-",
            "kimi31-",
            "inkling2-",
            "ergo-",
            "minicpm5-",
            "exl3-",
            "fp4l-",
        ];

        // Legacy family-prefixed flags currently read inside shared `dsv41/tp/rdma.rs` (tracked for
        // Tier-1 neutral aliasing `--wire-bf16`, `--dual-rail`, etc.).
        let allowed: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([(
            "src/dsv41/tp/rdma.rs",
            [
                "dsv41-dual-rail",
                "dsv41-dual-rail-min-kib",
                "dsv41-tp-pipe-min-kib",
                "dsv41-tp4-pipe-min-kib",
                "dsv41-tp4-rsag-min-kib",
                "dsv41-tp4-single-kib",
                "dsv41-tp8-rsag-min-kib",
                "dsv41-wire-bf16",
                "dsv41-xchg-trace",
            ]
            .into_iter()
            .collect(),
        )]);

        let mut files = Vec::new();
        for sp in shared_paths {
            let p = repo_root().join(sp);
            if p.is_dir() {
                walk_rs(&p, &mut files);
            } else if p.is_file() {
                files.push(p);
            }
        }
        files.sort();

        let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for p in files {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") {
                continue;
            }
            let rel = p
                .strip_prefix(repo_root())
                .unwrap()
                .to_string_lossy()
                .to_string();
            let txt = std::fs::read_to_string(&p).unwrap_or_default();
            let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
            for line in code.lines() {
                let t = line.trim_start();
                if t.starts_with("//") {
                    continue;
                }
                let mut rest = t;
                while let Some(pos) = rest.find("opt!(\"") {
                    rest = &rest[pos + 6..];
                    if let Some(end) = rest.find('"') {
                        let flag = &rest[..end];
                        if prefixes.iter().any(|pfx| flag.starts_with(pfx)) {
                            found.entry(rel.clone()).or_default().insert(flag.to_string());
                        }
                        rest = &rest[end + 1..];
                    }
                }
            }
        }

        let mut violations = Vec::new();
        for (file, flags) in &found {
            let ok = allowed.get(file.as_str());
            for fl in flags {
                if !ok.is_some_and(|s| s.contains(fl.as_str())) {
                    violations.push(format!("{file}: opt!(\"{fl}\")"));
                }
            }
        }
        let mut stale = Vec::new();
        for (file, flags) in &allowed {
            let got = found.get(*file);
            for fl in flags {
                if !got.is_some_and(|s| s.contains(*fl)) {
                    stale.push(format!("{file}: opt!(\"{fl}\")"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "Shared module reads family-prefixed CLI flag (violates AGENTS.md §7):\n  {}",
            violations.join("\n  ")
        );
        assert!(
            stale.is_empty(),
            "Legacy shared-module flag allow-list entry retired — prune in src/parity_guards.rs:\n  {}",
            stale.join("\n  ")
        );
    }
}
