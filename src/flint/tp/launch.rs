//! Head / node bring-up for a Flint 1.1 Velo-Fabric TP session (`--tp 2|3|4|6|8`).

use super::shard::Rank;
use super::xport::Xport;
use super::{Op, TpRank};
use crate::flint::config::FlintConfig;
use crate::flint::gpu::weights::StockWeightMode;
use crate::flint::model::{GpuModel, Lane};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub const SERVE_PREFIX: &str = "flint-serve:";

fn nodes_of(args: &[String]) -> Result<Option<Vec<std::net::SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else { return Ok(None) };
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

pub struct HeadBoot {
    pub model: GpuModel,
    pub world: usize,
    pub describe: String,
}

pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    stock_mode: StockWeightMode,
    stage_cache: bool,
) -> Result<HeadBoot> {
    ensure!(matches!(world, 2 | 3 | 4 | 6 | 8), "flint TP: --tp 2, 3, 4, 6, or 8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    if let Ok(su) = crate::flint::serve::setup(args, &dir_abs.to_string_lossy()) {
        if let Some(dd) = su.draft_dir {
            let dd_abs = std::fs::canonicalize(&dd)
                .with_context(|| format!("--draft-dir {}", dd.display()))?;
            tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
        }
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "flint TP={world}: shipping per-rank shards of {} via Velo-Fabric blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "flint TP={world}: {} node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let _ = crate::flint::gpu::FlintKernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = Xport::attach(&dev, ctx)?;
    watch.disarm(&streams);

    let cfg = FlintConfig::load(&dir_abs)?;
    let rank = Rank::new(0, world, &cfg)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut model = GpuModel::load_rank_opts(&dir_abs, &dev, Some(rank), stock_mode, stage_cache)?;
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => {}
            other => bail!("expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    model.tp = Some(TpRank::new(&dev, x, Some(streams))?);
    Ok(HeadBoot { model, world, describe })
}

/// Zero-config node entry (dispatched by `src/cli/tp_cluster.rs` when `tpc.exl3_mode` starts with `flint-`).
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
        return Err(fail(&mut stream, anyhow::anyhow!("flint node: unknown program '{}'", tpc.exl3_mode)));
    };
    let mut argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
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
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::flint::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = crate::flint::gpu::FlintKernels::global(&dev) {
        return Err(fail(&mut stream, e.context("flint node PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("flint node RDMA bring-up failed"))),
    };
    let init = (|| -> Result<(GpuModel, crate::flint::model::Work, Vec<Lane>, Option<(crate::flint::dflash2::FlintDFlash2, crate::flint::dflash2::Df2Work, Vec<crate::flint::dflash2::Df2Lane>)>)> {
        let x = Xport::attach(&dev, ctx)?;
        let cfg = FlintConfig::load(dir)?;
        let rank = Rank::new(x.rank, x.world, &cfg)?;
        crate::boot_report::notice(&format!("flint-node: {}; pack {}", rank.describe(), dir.display()));
        let mut g = GpuModel::load_rank_opts(dir, &dev, Some(rank), su.stock_mode, su.stage_cache)?;
        g.kv_mode = su.kv_mode;
        g.tp = Some(TpRank::new(&dev, x, None)?);
        let df2_state = if let Some(dd) = su.draft_dir.as_deref() {
            ensure!(dd.exists(), "flint-node: --draft-dir {} missing on node", dd.display());
            let df2 = crate::flint::dflash2::FlintDFlash2::load(dd, &g, su.df2_weight_mode)?;
            g.tap_layers = df2.geom.tap_layers.clone();
            let dfw = df2.new_work(&g)?;
            let dfl = df2.new_lanes(su.lanes)?;
            Some((df2, dfw, dfl))
        } else {
            None
        };
        let ws = g.new_work(su.settings.max_seq_len)?;
        let lanes = g.new_lanes(su.lanes, su.settings.max_seq_len)?;
        Ok((g, ws, lanes, df2_state))
    })();
    let (g, mut ws, mut lanes, mut df2_state) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::boot_report::notice(&format!(
        "flint-node rank {}: Ready ({} lanes x {} ctx, kv={}) — replaying head",
        g.rank.rank,
        su.lanes,
        su.settings.max_seq_len,
        g.kv_mode.label()
    ));
    node_loop(&g, &mut ws, &mut lanes, &mut df2_state, &mut stream)
}

fn node_loop(
    g: &GpuModel,
    ws: &mut crate::flint::model::Work,
    lanes: &mut [Lane],
    df2_state: &mut Option<(crate::flint::dflash2::FlintDFlash2, crate::flint::dflash2::Df2Work, Vec<crate::flint::dflash2::Df2Lane>)>,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    crate::kv_vmm::note_tp_role();
    crate::thermal::start();
    crate::cpu_affinity::ensure_worker_mask(&[5, 18, 19]);
    let _ = crate::net::pin_thread(5);
    let mut snaps: Vec<Option<crate::flint::model::prefix::Snap>> = (0..lanes.len().max(4)).map(|_| None).collect();
    let mut prev_tokens: Vec<u32> = Vec::new();
    let tp = g.tp.as_ref().context("flint node missing TpRank")?;
    loop {
        let op: Op = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("control stream from head closed")),
        };
        crate::thermal::pace();
        match op {
            Op::Forward { lane, p0, ids, need_logits } => {
                lanes[lane].pos = p0;
                if p0 == 0 {
                    g.reset_lane(&mut lanes[lane])?;
                }
                g.forward_tokens_peer(ws, &mut lanes[lane], &ids, need_logits)?;
            }
            Op::ForwardBatched { lanes: lids, p0s, ids, temps, top_ps, min_ps, top_ks, seeds, pen, schema_mask } => {
                for (&lid, &p0) in lids.iter().zip(&p0s) {
                    lanes[lid].pos = p0;
                }
                let _ = g.forward_lanes_batched_peer(
                    ws,
                    lanes,
                    &lids,
                    &ids,
                    &temps,
                    &top_ps,
                    &min_ps,
                    &top_ks,
                    &seeds,
                    pen.as_ref(),
                    schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
                )?;
            }
            Op::VerifyAndCommit { lane, p0, ids, q_cands, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen, schema_mask } => {
                let _ = g.verify_and_commit_peer(
                    ws,
                    &mut lanes[lane],
                    p0,
                    &ids,
                    q_cands.as_deref(),
                    temperature,
                    top_p,
                    min_p,
                    top_k,
                    seed,
                    pos0,
                    rem_new,
                    pen.as_ref(),
                    schema_mask.as_ref().map(|(w, nw, f)| (w.as_slice(), *nw, f.as_slice())),
                )?;
            }
            Op::Df2CommitCtx { lane, rows, p0 } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    df2.commit_ctx(ws, dfw, &mut dfl[lane], rows, p0)?;
                }
            }
            Op::Df2CommitCtxBatched { lanes: lids, p0s } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    let tap_stride = (df2.geom.tap_concat_dim() * 2) as u64;
                    let base = crate::flint::gpu::dp(&ws.df2_taps);
                    for (r, (&lid, &p0)) in lids.iter().zip(&p0s).enumerate() {
                        df2.commit_ctx_from_ptr(dfw, &mut dfl[lid], base + (r as u64) * tap_stride, 1, p0)?;
                    }
                }
            }
            Op::Df2Draft { lane, anchor, p0, cap, temperature, top_p, seed } => {
                if let Some((df2, dfw, dfl)) = df2_state.as_mut() {
                    let _ = df2.draft(g, ws, dfw, &dfl[lane], anchor, p0, cap, temperature, top_p, seed)?;
                }
            }
            Op::Df2Reset { lane } => {
                if let Some((_, _, dfl)) = df2_state.as_mut() {
                    dfl[lane].pos = 0;
                }
            }
            Op::CopyPfVerifyAndCommit { lane, p0, ids, temperature, top_p, min_p, top_k, seed, pos0, rem_new, pen } => {
                let _ = g.copypf_verify_and_commit_peer(
                    ws,
                    &mut lanes[lane],
                    p0,
                    &ids,
                    temperature,
                    top_p,
                    min_p,
                    top_k,
                    seed,
                    pos0,
                    rem_new,
                    pen.as_ref(),
                )?;
            }
            Op::ApplyPenalties(sp) => {
                g.apply_penalties_sparse(ws, &sp)?;
            }
            Op::ApplySchemaMask { rows, words, nw, flags } => {
                g.apply_schema_mask(ws, rows, &words, nw, &flags)?;
            }
            Op::Sample { temperature, top_p, min_p, top_k, seed, pos0, prev_check } => {
                ensure!(
                    prev_check == prev_tokens,
                    "FLINT TP LOCKSTEP BROKEN: head={prev_check:?} vs rank {}={prev_tokens:?}",
                    g.rank.rank
                );
                let tok = g.sample_last_row_peer(ws, temperature, top_p, min_p, top_k, seed, pos0)?;
                prev_tokens = vec![tok];
            }
            Op::SnapSave { lane, slot, pos } => {
                lanes[lane].pos = pos;
                if slot >= snaps.len() {
                    snaps.resize_with(slot + 1, || None);
                }
                if snaps[slot].is_none() {
                    snaps[slot] = Some(g.new_snap(&lanes[lane])?);
                }
                let sn = snaps[slot].as_mut().unwrap();
                g.snap_save(&lanes[lane], sn)?;
                if let Some((df2, _, dfl)) = df2_state.as_mut() {
                    dfl[lane].pos = pos;
                    if sn.df2.is_none() {
                        sn.df2 = Some(df2.new_snap()?);
                    }
                    df2.snap_save(&dfl[lane], sn.df2.as_mut().unwrap())?;
                }
            }
            Op::SnapRestore { lane, slot, pos } => {
                let s = snaps.get(slot).and_then(|x| x.as_ref()).context("prefix restore before save on node")?;
                g.snap_restore(&mut lanes[lane], s, pos)?;
                if let (Some((df2, _, dfl)), Some(ds)) = (df2_state.as_mut(), s.df2.as_ref()) {
                    df2.snap_restore(&mut dfl[lane], ds, pos)?;
                }
            }
            Op::SnapEvict { slots } => {
                let mut dropped = false;
                for slot in slots {
                    if let Some(entry) = snaps.get_mut(slot) {
                        if entry.take().is_some() {
                            dropped = true;
                        }
                    }
                }
                if dropped {
                    crate::uma_mem::trim(&g.dev);
                }
            }
            Op::LogitsFromLastHidden { lane } => {
                g.logits_from_last_hidden_peer(ws, &lanes[lane])?;
            }
            Op::Shutdown => return Ok(()),
        }
        tp.x.check("flint node loop")?;
    }
}
