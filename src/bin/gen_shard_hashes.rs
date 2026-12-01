//! Generate a pack-bundled `shard_hashes.json` (`velogb10-shard-hashes` v1) for publishing a model pack
//! to Hugging Face so first-time Velo-Fabric cluster boots skip the multi-hundred-GB local hashing pass.
//!
//! Usage:
//!   gen_shard_hashes --model-dir <DIR> [--worlds 2,3,4,6,8] [--out <PATH>]

use anyhow::{Context, Result};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };
    if args.iter().any(|a| a == "-h" || a == "--help") || arg("--model-dir").is_none() {
        eprintln!("Usage: gen_shard_hashes --model-dir <DIR> [--worlds 2,3,4,6,8] [--out <PATH>]");
        std::process::exit(if args.iter().any(|a| a == "-h" || a == "--help") { 0 } else { 2 });
    }
    let dir = PathBuf::from(arg("--model-dir").context("--model-dir required")?);
    let worlds: Vec<usize> = arg("--worlds")
        .unwrap_or_else(|| "2,3,4,6,8".into())
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().with_context(|| format!("bad world '{s}'")))
        .collect::<Result<_>>()?;
    let out = arg("--out").map(PathBuf::from);
    let t0 = std::time::Instant::now();
    let (dst, nf, ns) = gb10_inference::cluster::generate_shard_hashes(&dir, &worlds, out.as_deref())?;
    eprintln!(
        "Wrote {} ({nf} whole files, {ns} per-rank segments across worlds {:?}) in {:.1}s",
        dst.display(), worlds, t0.elapsed().as_secs_f64()
    );
    Ok(())
}
