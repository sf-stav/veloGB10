//! Single-entry CLI probe hook for `kimi31`:
//!   * `--probe-kimi31-cpu` (synthetic CPU self-check: MCG/MUL1, SiTU, AttnRes, KDA, DSA, router)
//!   * `--probe-kimi31-pack --model-dir <DIR> [--kimi-core-view k6-compact|k8-compact|original]`
//!   * `--probe-kimi31-shard-plan --model-dir <DIR> --tp 8 [--kimi-core-view ...]`

use super::tp::launch::parse_core_view;
use anyhow::Result;
use std::path::Path;

pub fn try_dispatch(args: &[String]) -> Option<Result<()>> {
    if args.iter().any(|a| a == "--probe-kimi31-cpu") {
        return Some((|| {
            let report = super::cpu::probe_cpu_synthetic()?;
            crate::rprintln!("{report}");
            Ok(())
        })());
    }
    if args.iter().any(|a| a == "--probe-kimi31-pack") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-kimi31-pack requires --model-dir <DIR>"))?;
            let view = parse_core_view(args)?;
            let report = super::cpu::probe_pack_cpu(Path::new(dir), view)?;
            crate::rprintln!("{report}");
            Ok(())
        })());
    }
    if args.iter().any(|a| a == "--probe-kimi31-shard-plan") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-kimi31-shard-plan requires --model-dir <DIR>"))?;
            let world: usize = crate::arg_value(args, "--tp").and_then(|s| s.parse().ok()).unwrap_or(8);
            let view = parse_core_view(args)?;
            let deal = super::tp::ship::deal_for_dir(Path::new(dir));
            for r in 0..world {
                let plan = super::tp::ship::plan_rank_with_view(
                    Path::new(dir),
                    world,
                    r,
                    &deal,
                    view,
                )?;
                let gib = plan.total_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0);
                crate::rprintln!(
                    "kimi31 shard-plan world={world} rank={r}: {} files, {} presliced tensors, {:.2} GiB",
                    plan.files.len(),
                    plan.presliced.len(),
                    gib
                );
            }
            Ok(())
        })());
    }
    None
}
