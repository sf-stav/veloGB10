//! Head / node bring-up of an Inkling-2 TP session and the node's replay loop.
//!
//! Head: `--server --model-dir <stock pack> --tp 2|4 [--nodes ip[:port],..]` (`.11` by default, AGENTS §1.0); every
//! other box runs the plain zero-config `--node --port 29500`. The pack ships through the cluster sync's
//! content-addressed blob cache (a node that holds it by hash is sent nothing); the head's options ride `TpConfig`
//! (the option registry snapshot) and the serve argv rides `exl3_mode` (`inkling2-serve:<json argv>`), so the node
//! sizes its lanes / context exactly as the head does. The build-id handshake of the sync refuses a head and a node
//! from different builds, and `TpBranch::Inkling2` refuses a node that would run another family's program.

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::inkling2::model::{GpuModel, Lane, Seg};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "inkling2-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else { return Ok(None) };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        v.push(if p.contains(':') { p.parse().with_context(|| format!("--nodes {p}"))? }
               else { std::net::SocketAddr::new(p.parse().with_context(|| format!("--nodes {p}"))?, 29500) });
    }
    Ok(Some(v))
}

/// Deferred worker-Ready barrier so the Head overlaps Vision + Lanes + MTP loading while workers finish loading!
pub struct PendingHeadTp {
    x: Xport,
    streams: Vec<std::net::TcpStream>,
}
impl PendingHeadTp {
    pub fn finish(mut self, g: &mut GpuModel) -> Result<()> {
        for (i, s) in self.streams.iter_mut().enumerate() {
            match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
                crate::tp_serve::ServingMsg::Ready => {}
                other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
            }
        }
        g.tp = Some(TpRank::new(&g.dev, self.x, Some(self.streams))?);
        Ok(())
    }
}

/// The pieces the serve worker needs on the head: the model (rank 0) plus deferred worker Ready barrier.
pub struct HeadBoot { pub model: GpuModel, pub world: usize, pub describe: String, pub pending_tp: PendingHeadTp }

/// The head of an Inkling-2 TP session: ship, link, load rank 0, wait for every node's Ready.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8), "inkling2 TP: --tp 2, 3, 4, 6, or 8 (got {world})");
    // C24: apply --shard-balance / --tp-heavy-ranks BEFORE shard planning & Rank-0 staging!
    let bal = super::shard::set_shard_balance_from_args(args)?;
    let hmask = super::shard::heavy_ranks_mask();
    crate::boot_report::notice(&format!(
        "inkling2 TP={world} shard balance: {:?}{}",
        bal,
        if hmask != 0 { format!(" (heavy_ranks mask=0x{hmask:02x})") } else { String::new() }
    ));
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3));
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    let mtp_s = crate::opts::lookup("mtp")
        .and_then(crate::opts::get)
        .or_else(|| crate::arg_value(args, "--mtp").map(str::to_string))
        .unwrap_or_else(|| "auto".into());
    if let Some(sp) = crate::inkling2::serve::spec_opts(args, &mtp_s, &dir_abs) {
        if let Some(dw) = sp.dwarp {
            let dw_abs = std::fs::canonicalize(&dw.dir)
                .with_context(|| format!("--draft-dir {}", dw.dir.display()))?;
            tpc.df2_draft_dir = dw_abs.to_string_lossy().to_string();
        } else if let Some(dd) = sp.draft_dir {
            let dd_abs = std::fs::canonicalize(&dd)
                .with_context(|| format!("--draft-dir {}", dd.display()))?;
            tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
        }
    }
    crate::tp::set_tp_config(tpc.clone());
    crate::boot_report::notice(&format!("inkling2 TP={world}: shipping the pack {} to the node(s) through the blob cache (a node that holds it is sent nothing)", dir_abs.display()));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!("inkling2 TP={world}: {} node(s) synced in {:.1} s: {}", nodes.len(), t0.elapsed().as_secs_f64(),
                                        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    // C41: reuse (or materialize once) Rank-0's local presliced shard cache so warm head boots avoid reading
    // the full 394 GB unsharded pack. Original `dir_abs` is still used for Vision Tower / tokenizer / MTP.
    let head_cache_mode = crate::shard_plan::HeadCacheMode::from_args(args);
    let load_dir = crate::shard_plan::stage_head_rank0(&dir_abs, world, "", head_cache_mode)
        .unwrap_or_else(|| dir_abs.clone());
    // Reclaim any clean safetensors page cache & O_DIRECT TFQ5 ship buffers before CUDA context init.
    crate::kimi31::tfq5::clear_tfq5_ship_cache();
    crate::cluster::evict_dir_page_cache(&dir_abs);
    if load_dir != dir_abs {
        crate::cluster::evict_dir_page_cache(&load_dir);
    }
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    // Preload both CUDA PTX modules BEFORE RDMA TCP handshake so cold-JIT peers finish compiling before QPs go live.
    let _ = crate::inkling2::gpu::Ink2Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let pack_probe = crate::inkling2::pack::Inkling2Pack::open(&load_dir)?;
    let cfg = pack_probe.cfg.clone();
    let is_exl3 = pack_probe.is_exl3();
    let is_tfq5 = pack_probe.is_tfq5();
    drop(pack_probe);
    let x = Xport::attach_with_hidden(&dev, ctx, cfg.hidden)?;
    watch.disarm(&streams);
    let rank = Rank::for_pack(0, world, &cfg, is_exl3, is_tfq5)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let g = GpuModel::load_rank(&load_dir, &dev, Some(rank))?;
    Ok(HeadBoot { model: g, world, describe, pending_tp: PendingHeadTp { x, streams } })
}

pub enum NodeDrafter {
    Stock(crate::inkling2::mtp::spec::Spec),
    Dwarp {
        dev: crate::inkling2::mtp::dwarp::DwarpDev,
        batch: crate::inkling2::mtp::dwarp::DwarpBatchWork,
        w: Vec<crate::inkling2::mtp::dwarp::DwarpWork>,
        lanes: Vec<crate::inkling2::mtp::dwarp::DwarpLane>,
    },
}

enum NodeDrafterSnap {
    Stock(crate::inkling2::mtp::gpu::MtpSnap),
    Dwarp(crate::inkling2::mtp::dwarp::DwarpSnap),
}

/// The node side (called by `tp_cluster`'s node arm for an `exl3_mode` starting `inkling2-`).
pub fn run_node(tpc: &crate::tp::TpConfig, dir: &Path, head_ip: std::net::IpAddr, mut stream: std::net::TcpStream) -> Result<()> {
    crate::net::set_head_liveness(&stream);
    let fail = |stream: &mut std::net::TcpStream, e: anyhow::Error| -> anyhow::Error { crate::cluster::node_report_failure(stream, &format!("{e:#}")); e };
    let Some(j) = tpc.exl3_mode.strip_prefix(SERVE_PREFIX) else {
        return Err(fail(&mut stream, anyhow::anyhow!("inkling2 node: unknown program '{}' (this build runs '{SERVE_PREFIX}')", tpc.exl3_mode)));
    };
    let mut argv: Vec<String> = match serde_json::from_str(j) { Ok(v) => v, Err(e) => return Err(fail(&mut stream, e.into())) };
    // When the head shipped a drafter (DWarp-v1 or DFlash2) through the content-addressed blob cache, rewrite
    // `--draft-dir` to this node's materialized cache directory so setup() and DwarpDev::load() read locally.
    if !tpc.df2_draft_dir.is_empty() {
        let mut replaced = false;
        let mut idx = 0;
        while idx < argv.len() {
            if argv[idx] == "--draft-dir" && idx + 1 < argv.len() {
                argv[idx + 1] = tpc.df2_draft_dir.clone();
                replaced = true;
                idx += 2;
            } else if argv[idx].starts_with("--draft-dir=") {
                argv[idx] = format!("--draft-dir={}", tpc.df2_draft_dir);
                replaced = true;
                idx += 1;
            } else {
                idx += 1;
            }
        }
        if !replaced {
            argv.push("--draft-dir".into());
            argv.push(tpc.df2_draft_dir.clone());
        }
    }
    // C24 + C21: set shard balance & aux-stream overlap BEFORE opening presliced pack so pack.inner_range() matches!
    if let Err(e) = super::shard::set_shard_balance_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::actq::set_aux_overlap_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::inkling2::serve::setup(&argv, &dir_s) { Ok(s) => s, Err(e) => return Err(fail(&mut stream, e)) };
    let pack_meta = match crate::inkling2::pack::Inkling2Pack::open(dir) {
        Ok(p) => (p.cfg.clone(), p.is_exl3(), p.is_tfq5()),
        Err(e) => return Err(fail(&mut stream, e.context("node pack open failed"))),
    };
    let (cfg, is_exl3, is_tfq5) = pack_meta;
    let is_small_nvfp4 = !is_exl3 && !is_tfq5 && cfg.hidden >= 4096;
    if let Err(e) = crate::inkling2::actq::set_mode_from_args_for_pack(&argv, is_small_nvfp4) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::tp::xport::set_wire_bf16_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::model::set_ulysses_wire_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    crate::inkling2::model::set_kv_fp8(su.kv_fp8);
    crate::inkling2::model::set_attn_dtype(su.attn_dtype);
    if let Err(e) = crate::inkling2::gpu::head::set_lm_head_dtype_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::tp::kern::set_mr_tc_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::gpu::moe::set_adamoe_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::gpu::moe::set_tail_skip_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::gpu::moe::set_mxfp8_to_nvfp4_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::mtp::gpu::set_mtp_graph_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::stage_cache::set_mode_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    if let Err(e) = crate::inkling2::model::set_wfd_from_args(&argv) {
        return Err(fail(&mut stream, e));
    }
    // Reclaim any clean safetensors page cache written during shard sync before CUDA context init.
    crate::cluster::evict_dir_page_cache(dir);
    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    // Preload both CUDA PTX modules BEFORE RDMA TCP handshake so cold JIT never stalls RDMA self-tests.
    if let Err(e) = crate::inkling2::gpu::Ink2Kernels::global(&dev) {
        return Err(fail(&mut stream, e.context("node CUDA PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("the node's RDMA data-plane link bring-up failed"))),
    };
    let init = (|| -> Result<(GpuModel, crate::inkling2::model::Work, Vec<Lane>, Option<NodeDrafter>)> {
        let x = Xport::attach_with_hidden(&dev, ctx, cfg.hidden)?;
        let rank = Rank::for_pack(x.rank, x.world, &cfg, is_exl3, is_tfq5)?;
        crate::dprintln!("[inkling2-node] {} ; pack {}", rank.describe(), dir.display());
        let mut g = GpuModel::load_rank(dir, &dev, Some(rank))?;
        let spec_o = crate::inkling2::serve::spec_opts(&argv, &su.mtp, dir);
        let spec_on = spec_o.is_some();
        g.decode_tc = argv.iter().any(|a| a == "--inkling2-decode-attn-tc") && !spec_on;
        g.attn_single_pass = argv.iter().any(|a| a == "--inkling2-attn-single-pass");
        g.tp = Some(TpRank::new(&dev, x, None)?);
        let mut ws = g.new_work()?;
        let mut lanes: Vec<Lane> = Vec::new();
        for _ in 0..su.lanes { lanes.push(g.new_lane(su.settings.max_seq_len)?); }
        g.bind_lanes(&mut ws, &lanes)?;
        let drafter = if let Some(so) = spec_o {
            let pack = crate::inkling2::pack::Inkling2Pack::open(dir)?;
            if let Some(mut dw_opts) = so.dwarp {
                if !tpc.df2_draft_dir.is_empty() {
                    dw_opts.dir = std::path::PathBuf::from(&tpc.df2_draft_dir);
                }
                let ddev = crate::inkling2::mtp::dwarp::DwarpDev::load(&g, &pack, &dw_opts)?;
                let dw_batch = ddev.new_batch_work(&g.dev, su.lanes, g.rank.world)?;
                let dw_w = (0..su.lanes).map(|_| ddev.new_work(&g.dev)).collect::<Result<Vec<_>>>()?;
                let dw_lanes = (0..su.lanes).map(|_| ddev.new_lane(&g.dev, su.settings.max_seq_len)).collect::<Result<Vec<_>>>()?;
                let mut t = g.dev.alloc_zeros::<u16>(crate::inkling2::model::CHUNK * ddev.ntaps * ddev.hidden)?;
                g.dev.memset_zeros(&mut t)?;
                ws.taps = Some(t);
                ws.tap_visits = ddev.tap_visits();
                Some(NodeDrafter::Dwarp { dev: ddev, batch: dw_batch, w: dw_w, lanes: dw_lanes })
            } else {
                Some(NodeDrafter::Stock(crate::inkling2::mtp::spec::Spec::new(&g, &pack, &mut ws, su.lanes, su.settings.max_seq_len)?))
            }
        } else { None };
        Ok((g, ws, lanes, drafter))
    })();
    let (g, mut ws, mut lanes, mut drafter) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    let spec_desc = match &drafter {
        Some(NodeDrafter::Dwarp { .. }) => "dwarp-v1",
        Some(NodeDrafter::Stock(_)) => "vocab-parallel",
        None => "off",
    };
    crate::dprintln!("[inkling2-node] rank {}: Ready, {} lanes x {} positions (spec: {}) — replaying the head",
                     g.rank.rank, su.lanes, su.settings.max_seq_len, spec_desc);
    let r = node_loop(&g, &mut ws, &mut lanes, drafter.as_mut(), &mut stream);
    if let Err(e) = &r { eprintln!("[inkling2-node] rank {}: stopping: {e:#}", g.rank.rank); }
    r
}

/// Replay the head's calls until Shutdown (or the head goes away).
pub fn node_loop(g: &GpuModel, ws: &mut crate::inkling2::model::Work, lanes: &mut [Lane],
                 mut drafter: Option<&mut NodeDrafter>, stream: &mut std::net::TcpStream) -> Result<()> {
    crate::thermal::start();
    crate::kv_vmm::note_tp_role();
    crate::cpu_affinity::ensure_worker_mask(&[5, 18, 19]);
    crate::net::pin_thread(5);
    use crate::inkling2::gpu::dp;
    let d = g.cfg.hidden;
    let mut snaps: Vec<Option<crate::inkling2::model::prefix::Snap>> = (0..lanes.len()).map(|_| None).collect();
    let mut mtp_snaps: Vec<Option<NodeDrafterSnap>> = (0..lanes.len()).map(|_| None).collect();
    let mut pool_snaps: std::collections::HashMap<u64, (crate::inkling2::model::prefix::Snap, crate::inkling2::model::prefix::FullKv, Option<NodeDrafterSnap>)> = std::collections::HashMap::new();
    let mut prev: Vec<u32> = Vec::new();
    let tp = g.tp.as_ref().context("node without TP state")?;
    loop {
        let op: Op = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("the control stream from the head closed (head gone)")),
        };
        crate::thermal::pace();
        match op {
            Op::Forward { segs, ids, out, img } => {
                let s: Vec<Seg> = segs.iter().map(|&(lane, p0, m)| Seg { lane, p0, m }).collect();
                let mut bufs = Vec::new();
                let mut spl = Vec::new();
                for (r0, f) in &img {
                    let b = g.dev.htod_sync_copy(f)?;
                    spl.push((*r0, f.len() / d, dp(&b)));
                    bufs.push(b);
                }
                ws.set_img_chunk(&spl, 0, ids.len());
                let refs: Vec<&Lane> = lanes.iter().collect();
                g.forward(ws, &refs, &s, &ids, &out)?;
                if !bufs.is_empty() { g.k.sync()?; }
                drop(bufs);
            }
            Op::Verify { segs, graph, greedy } => {
                for (l, _, p) in &segs { lanes[*l].pos = *p; }
                let sv: Vec<(usize, &[u32])> = segs.iter().map(|(l, t, _)| (*l, &t[..])).collect();
                ws.greedy_head = greedy;
                let r = g.verify_lanes(ws, lanes, &sv, graph);
                ws.greedy_head = false;
                r?;
            }
            Op::GatherLogits { n } => { g.logits_full(ws, n)?; }
            Op::Sample { t, seeds, check } => {
                ensure!(check == prev, "INKLING2 TP LOCKSTEP BROKEN: the head drew {check:?} at the previous step, this rank {prev:?}");
                prev = g.sample(ws, &t, &seeds)?;
            }
            Op::Logits { n } => { g.logits_host(ws, n)?; }
            Op::DraftMulti { reqs } => {
                let Some(NodeDrafter::Stock(sp)) = drafter.as_deref_mut() else {
                    bail!("node received DraftMulti without stock drafter loaded");
                };
                let rq: Vec<crate::inkling2::mtp::gpu::DraftReq> = reqs.into_iter()
                    .map(|(lane, anchor, p, t, seed, cap)| crate::inkling2::mtp::gpu::DraftReq { lane, anchor, p, t, seed, cap })
                    .collect();
                sp.dev.draft_multi_node(g, &mut sp.batch, &mut sp.w, &sp.lanes, &rq, stream)?;
            }
            Op::MtpAccept { lane, r0, c, t, seed, p0 } => {
                let Some(NodeDrafter::Stock(sp)) = drafter.as_deref_mut() else {
                    bail!("node received MtpAccept without stock drafter loaded");
                };
                let vn = sp.dev.n;
                let (acc, _nt) = sp.dev.accept_tp(g, &mut sp.w[lane], dp(&ws.logits) + (r0 * vn * 4) as u64, c, t, seed)?;
                let taps = dp(ws.taps.as_ref().context("node MtpAccept without taps")?);
                let tap_rb = sp.dev.tap_row_bytes();
                sp.dev.commit_ctx(g.k, &mut sp.w[lane], &sp.lanes[lane], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
                lanes[lane].pos = p0 + acc + 1;
            }
            Op::DwarpDraft { lane, anchor, p, temp, top_p, seed, max_steps, carry } => {
                let Some(NodeDrafter::Dwarp { dev, w, lanes: dw_lanes, .. }) = drafter.as_deref_mut() else {
                    bail!("node received DwarpDraft without DWarp drafter loaded");
                };
                let _ = dev.draft(g, &mut w[lane], &dw_lanes[lane], anchor, p, temp, top_p, seed, max_steps, &carry)?;
            }
            Op::DwarpDraftMulti { reqs } => {
                let Some(NodeDrafter::Dwarp { dev, batch, w, lanes: dw_lanes }) = drafter.as_deref_mut() else {
                    bail!("node received DwarpDraftMulti without DWarp drafter loaded");
                };
                let rq: Vec<crate::inkling2::mtp::dwarp::DwarpDraftReq> = reqs.into_iter()
                    .map(|(lane, anchor, p, temp, top_p, seed, max_steps, carry)| {
                        crate::inkling2::mtp::dwarp::DwarpDraftReq { lane, anchor, p, temp, top_p, seed, max_steps, carry }
                    }).collect();
                let _ = dev.draft_multi(g, batch, w, dw_lanes, &rq)?;
            }
            Op::DwarpAccept { lane, r0, c, t, seed, p0 } => {
                let Some(NodeDrafter::Dwarp { dev, w, lanes: dw_lanes, .. }) = drafter.as_deref_mut() else {
                    bail!("node received DwarpAccept without DWarp drafter loaded");
                };
                let vn = dev.n;
                let (acc, _nt) = dev.accept_tp(g, &mut w[lane], dp(&ws.logits) + (r0 * vn * 4) as u64, c, t, seed)?;
                let taps = dp(ws.taps.as_ref().context("node DwarpAccept without taps")?);
                let tap_rb = dev.tap_row_bytes();
                dev.commit_ctx(g.k, &mut w[lane], &dw_lanes[lane], taps + (r0 * tap_rb) as u64, acc + 1, p0)?;
                lanes[lane].pos = p0 + acc + 1;
            }
            Op::MtpCommit { lane, tap_off, rows, p0 } => {
                let taps = dp(ws.taps.as_ref().context("node MtpCommit without taps")?);
                match drafter.as_deref_mut().context("node received MtpCommit without drafter loaded")? {
                    NodeDrafter::Stock(sp) => {
                        let tap_rb = sp.dev.tap_row_bytes();
                        sp.dev.commit_ctx(g.k, &mut sp.w[lane], &sp.lanes[lane], taps + (tap_off * tap_rb) as u64, rows, p0)?;
                    }
                    NodeDrafter::Dwarp { dev, w, lanes: dw_lanes, .. } => {
                        let tap_rb = dev.tap_row_bytes();
                        dev.commit_ctx(g.k, &mut w[lane], &dw_lanes[lane], taps + (tap_off * tap_rb) as u64, rows, p0)?;
                    }
                }
            }
            Op::MtpCommitBatch { items } => {
                let Some(NodeDrafter::Stock(sp)) = drafter.as_deref_mut() else {
                    bail!("node received MtpCommitBatch without stock drafter loaded");
                };
                let taps = dp(ws.taps.as_ref().context("node MtpCommitBatch without taps")?);
                sp.dev.commit_ctx_batch(g.k, &mut sp.batch, &mut sp.w, &sp.lanes, taps, &items)?;
            }
            Op::MtpGatherStep { lane, c } => {
                let step_p = match drafter.as_deref().context("node received MtpGatherStep without drafter loaded")? {
                    NodeDrafter::Stock(sp) => dp(&sp.w[lane].step),
                    NodeDrafter::Dwarp { w, .. } => dp(w[lane].step.as_ref().context("node DWarp MtpGatherStep without full step buf")?),
                };
                let _ = g.gather_vocab_rows(step_p, c)?;
            }
            Op::VpTopK128 { n, inv_t } => {
                let _ = g.vp_topk128(ws, n, &inv_t)?;
            }
            Op::ApplyPenalties(sp) => {
                g.apply_penalties_sparse(ws, &sp)?;
            }
            Op::ApplySchemaMask { rows, words, nw, flags } => {
                g.apply_schema_mask(ws, rows, &words, nw, &flags)?;
            }
            Op::MtpGatherIds { lane, rows, k_stride, ids } => {
                let step_p = match drafter.as_deref().context("node received MtpGatherIds without drafter loaded")? {
                    NodeDrafter::Stock(sp) => dp(&sp.w[lane].step),
                    NodeDrafter::Dwarp { w, .. } => dp(w[lane].step.as_ref().context("node DWarp MtpGatherIds without full step buf")?),
                };
                let _ = g.gather_sparse_ids(ws, step_p, rows, k_stride, &ids)?;
            }
            Op::WfdStep { lane, tok, pos, graph } => {
                lanes[lane].pos = pos;
                g.wfd_step_lane(ws, lanes, lane, tok, pos, graph)?;
            }
            Op::SnapSave { lane, pos } => {
                lanes[lane].pos = pos;
                if snaps[lane].is_none() { snaps[lane] = Some(g.new_snap(&lanes[lane])?); }
                g.snap_save(&lanes[lane], snaps[lane].as_mut().unwrap())?;
                match drafter.as_deref() {
                    Some(NodeDrafter::Stock(sp)) => {
                        if mtp_snaps[lane].is_none() { mtp_snaps[lane] = Some(NodeDrafterSnap::Stock(sp.dev.new_snap(&g.dev, &sp.lanes[lane])?)); }
                        if let Some(NodeDrafterSnap::Stock(ms)) = mtp_snaps[lane].as_mut() {
                            sp.dev.snap_copy(&sp.lanes[lane], ms, true)?;
                        }
                    }
                    Some(NodeDrafter::Dwarp { dev, lanes: dw_lanes, .. }) => {
                        if mtp_snaps[lane].is_none() { mtp_snaps[lane] = Some(NodeDrafterSnap::Dwarp(dev.new_snap(&g.dev, &dw_lanes[lane])?)); }
                        if let Some(NodeDrafterSnap::Dwarp(ds)) = mtp_snaps[lane].as_mut() {
                            dev.snap_copy(&dw_lanes[lane], ds, true)?;
                        }
                    }
                    None => {}
                }
            }
            Op::SnapRestore { lane, p } => {
                let s = snaps[lane].as_ref().context("prefix restore of a lane this rank never saved")?;
                g.snap_restore(&lanes[lane], s, p)?;
                match (drafter.as_deref(), mtp_snaps[lane].as_ref()) {
                    (Some(NodeDrafter::Stock(sp)), Some(NodeDrafterSnap::Stock(ms))) => {
                        sp.dev.snap_copy(&sp.lanes[lane], ms, false)?;
                    }
                    (Some(NodeDrafter::Dwarp { dev, lanes: dw_lanes, .. }), Some(NodeDrafterSnap::Dwarp(ds))) => {
                        dev.snap_copy(&dw_lanes[lane], ds, false)?;
                    }
                    (Some(_), _) => bail!("prefix restore of drafter lane never saved"),
                    (None, _) => {}
                }
            }
            Op::PoolSave { lane, id, pos } => {
                if let Some(sn) = snaps[lane].take() {
                    let full = g.save_full_kv(&lanes[lane], pos)?;
                    let ms = mtp_snaps[lane].take();
                    pool_snaps.insert(id, (sn, full, ms));
                }
            }
            Op::PoolRestore { lane, id, p } => {
                let (sn, full, ms) = pool_snaps.get(&id).context("pool restore of unknown entry on node")?;
                g.snap_copy_local(&lanes[lane], sn, false, p)?;
                g.restore_full_kv(&lanes[lane], full)?;
                match (drafter.as_deref(), ms.as_ref()) {
                    (Some(NodeDrafter::Stock(sp)), Some(NodeDrafterSnap::Stock(m))) => {
                        sp.dev.snap_copy(&sp.lanes[lane], m, false)?;
                    }
                    (Some(NodeDrafter::Dwarp { dev, lanes: dw_lanes, .. }), Some(NodeDrafterSnap::Dwarp(d))) => {
                        dev.snap_copy(&dw_lanes[lane], d, false)?;
                    }
                    (Some(_), _) => bail!("pool restore of drafter entry missing drafter snap"),
                    (None, _) => {}
                }
            }
            Op::PoolDrop { ids } => {
                let mut dropped = false;
                for id in ids {
                    if pool_snaps.remove(&id).is_some() {
                        dropped = true;
                    }
                }
                if dropped {
                    crate::uma_mem::trim(&g.dev);
                }
            }
            Op::Shutdown => return Ok(()),
        }
        tp.x.check("in the node's replay loop")?;
    }
}
