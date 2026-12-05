//! `kimi31::tp::launch` — Head (`.18`) and zero-config worker (`.11`–`.17`) bring-up for Kimi-K3.1-Pro TP=2/4/8.

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::kimi31::config::{CoreView, Kimi31Config};
use crate::kimi31::gpu::Kimi31Kernels;
use crate::kimi31::model::GpuModel;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "kimi31-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else {
        return Ok(None);
    };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        v.push(if p.contains(':') {
            p.parse().with_context(|| format!("--nodes {p}"))?
        } else {
            std::net::SocketAddr::new(p.parse().with_context(|| format!("--nodes {p}"))?, 29500)
        });
    }
    Ok(Some(v))
}

pub fn parse_core_view(args: &[String]) -> Result<Option<CoreView>> {
    match crate::arg_value(args, "--kimi-core-view") {
        Some(s) => Ok(Some(CoreView::from_str_opt(s)?)),
        None => Ok(None),
    }
}

pub struct HeadBoot {
    pub model: GpuModel,
    pub world: usize,
    pub describe: String,
}

/// Head bring-up (typically executed on `.18`): ships per-rank shards (`ShardFormat::Kimi31`),
/// attaches Velo-Fabric RDMA (`TpBranch::Kimi31`, `row_bytes = 28 KiB`), loads rank 0, waits for peer Ready.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize, max_seq_len: usize) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 4 | 8), "kimi31 TP: --tp 2, 4, or 8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let requested_view = parse_core_view(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(5),
    );

    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    let mtp_off = matches!(
        crate::opt_or_arg(args, "--mtp")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no" | "none")
    );
    let draft_abs = if !mtp_off {
        if let Some(dd) = crate::opt_or_arg(args, "--draft-dir").filter(|s| !s.is_empty() && s != "unset") {
            let p = std::fs::canonicalize(&dd).with_context(|| format!("--draft-dir {dd}"))?;
            tpc.spec_source = "dspark".into();
            tpc.df2_draft_dir = p.to_string_lossy().to_string();
            Some(p)
        } else {
            None
        }
    } else {
        None
    };
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "kimi31 TP={world}: shipping per-rank shards of {} via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "kimi31 TP={world}: {} worker node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let _ = Kimi31Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let cfg = Kimi31Config::load(&dir_abs, requested_view)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx, cfg.hidden_size)?;
    watch.disarm(&streams);

    let rank = Rank::new(0, world, &cfg)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut model = GpuModel::load_rank(&dir_abs, &dev, Some(rank), requested_view, max_seq_len)?;
    if let Some(ref dd) = draft_abs {
        model.attach_dspark(dd)?;
    }
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
        let _ = s.set_nodelay(true);
    }
    crate::thermal::start();
    model.tp = Some(TpRank::new(&dev, x, Some(streams))?);
    Ok(HeadBoot { model, world, describe })
}

/// Zero-config worker entry (dispatched by `src/cli/tp_cluster.rs` when `tpc.exl3_mode` starts with `kimi31-`).
pub fn run_node(
    tpc: &crate::tp::TpConfig,
    dir: &Path,
    head_ip: std::net::IpAddr,
    mut stream: std::net::TcpStream,
) -> Result<()> {
    crate::net::set_head_liveness(&stream);
    let fail = |s: &mut std::net::TcpStream, e: anyhow::Error| -> anyhow::Error {
        crate::cluster::node_report_failure(s, &format!("{e:#}"));
        e
    };
    let Some(j) = tpc.exl3_mode.strip_prefix(SERVE_PREFIX) else {
        return Err(fail(&mut stream, anyhow::anyhow!("kimi31 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let max_seq_len: usize = crate::arg_value(&argv, "--max-seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(crate::kimi31::serve::DEFAULT_CTX);
    let kv_mode = crate::kimi31::model::DsaKvMode::parse(
        crate::opt_or_arg(&argv, "--kv-cache").as_deref(),
    );
    crate::cpu_affinity::ensure_worker_mask(&[5, 18, 19]);
    crate::kv_vmm::note_tp_role();

    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = Kimi31Kernels::global(&dev) {
        return Err(fail(&mut stream, e));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let cfg = match Kimi31Config::load(dir, None) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let x = match Xport::attach(&dev, ctx, cfg.hidden_size) {
        Ok(x) => x,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let rank = match Rank::new(tpc.node_rank as usize, tpc.world as usize, &cfg) {
        Ok(r) => r,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let mut model = match GpuModel::load_rank(dir, &dev, Some(rank), None, max_seq_len) {
        Ok(m) => m,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if !tpc.df2_draft_dir.is_empty() {
        if let Err(e) = model.attach_dspark(Path::new(&tpc.df2_draft_dir)) {
            return Err(fail(&mut stream, e));
        }
    }
    model.tp = Some(match TpRank::new(&dev, x, None) {
        Ok(t) => t,
        Err(e) => return Err(fail(&mut stream, e)),
    });
    let mut state = match model.alloc_state_with_kv_mode(max_seq_len, kv_mode) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let mut prefix_cache = crate::kimi31::model::PrefixCache::new(4);
    crate::thermal::start();
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::boot_report::notice(&format!(
        "kimi31-node rank {}: Ready (ctx={max_seq_len}, kv={}) — replaying head",
        model.weights.rank.rank,
        kv_mode.label()
    ));

    // Lockstep worker loop
    loop {
        match TpRank::recv_op(&mut stream)? {
            Op::Reset => state.reset(model.k)?,
            Op::ForwardChunk { tokens, topk_k, penalties, schema_bits } => {
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let _ = model.forward_chunk_topk_with(&mut state, &tokens, topk_k, penalties.as_ref(), sm)?;
            }
            Op::Verify { tokens, topk_k, penalties, schema_bits } => {
                let sm = schema_bits.as_ref().map(|(w, f, nw)| (w.as_slice(), f.as_slice(), *nw));
                let _ = model.forward_verify_topk_with(&mut state, &tokens, topk_k, penalties.as_ref(), sm)?;
            }
            Op::CommitVerify { kept, total } => {
                model.commit_verify(&mut state, kept, total)?;
            }
            Op::DsparkPropose { anchor, sample } => {
                let _ = model.dspark_propose(&mut state, anchor, sample.as_ref(), None)?;
            }
            Op::SavePrefix { slot } => {
                if state.seq_len > 0 {
                    let snap = crate::kimi31::model::prefix::Snap::capture(
                        &model.dev,
                        model.k,
                        &state,
                        Vec::new(),
                        0,
                    )?;
                    prefix_cache.store_slot(slot, snap);
                }
            }
            Op::RestorePrefix { slot } => {
                if let Some(snap) = prefix_cache.get(slot) {
                    snap.restore(model.k, &mut state)?;
                }
            }
            Op::EvictPrefix { slots } => {
                prefix_cache.drop_slots(&slots);
                crate::uma_mem::trim(&model.dev);
            }
            Op::Shutdown => break,
        }
    }
    Ok(())
}
