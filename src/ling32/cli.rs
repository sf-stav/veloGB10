//! Single-entry CLI probe hook for `ling32` (`--probe-ling32-pack`, `--probe-ling32-shard-plan`).
//! Keeps `src/main.rs` to a single dispatch line with zero new `eprintln!` rows in `logq`.

use anyhow::Result;
use std::path::Path;

/// Returns `Some(Result<()>)` if a `--probe-ling32-*` flag was handled, `None` otherwise.
pub fn try_dispatch(args: &[String]) -> Option<Result<()>> {
    if args.iter().any(|a| a == "--probe-ling32-pack") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-ling32-pack requires --model-dir <DIR>"))?;
            let report = super::cpu::probe_pack_cpu(Path::new(dir))?;
            crate::rprintln!("{report}");
            Ok(())
        })());
    }
    if args.iter().any(|a| a == "--probe-ling32-shard-plan") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-ling32-shard-plan requires --model-dir <DIR>"))?;
            let world: usize = crate::arg_value(args, "--tp").and_then(|s| s.parse().ok()).unwrap_or(2);
            for r in 0..world {
                let plan = super::tp::ship::plan_rank(Path::new(dir), world, r, super::tp::ship::DEFAULT_DEAL)?;
                let gb = plan.total_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0);
                crate::rprintln!(
                    "ling32 shard-plan world={world} rank={r}: {} files, {} presliced tensors, {:.2} GiB",
                    plan.files.len(),
                    plan.presliced.len(),
                    gb
                );
            }
            Ok(())
        })());
    }
    None
}
