//! `gemma4::tp::launch` — Head & node bring-up for Velo-Fabric Gemma 4 (`TP2 / TP3 / TP4 / TP6 / TP8`)
//! and the node's lockstep replay loop (including CUDA-Graphed verify, DFlash/DFlash2 drafting,
//! and prefix-cache snapshots).

use super::shard::{Rank, SUPPORTED_WORLDS};
use super::xport::G4Xport;
use super::{Op, SampleParams, TpRank};
use crate::gemma4::config::Gemma4Config;
use crate::gemma4::gpu::dp;
use crate::gemma4::model::{G4Model, G4Work, KvPool, KvSnapshot, Seg, TapTarget};
use crate::gemma4::spec::{accept_greedy, DFlashDrafter, DFlashKvPool, DFlashWork, SpecOpts};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub const SERVE_PREFIX: &str = "gemma4-serve:";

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
    pub model: G4Model,
    pub drafter: Option<DFlashDrafter>,
    pub world: usize,
    pub describe: String,
}

/// Head bring-up: ship per-rank EXL3 shards (`ShardFormat::Gemma4`), preload PTX before RDMA
/// handshake, attach Velo-Fabric, load rank 0 shard (+ optional DFlash/DFlash2 drafter), wait for
/// every peer node's `Ready`.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize, spec: Option<&SpecOpts>) -> Result<HeadBoot> {
    ensure!(
        SUPPORTED_WORLDS.contains(&world) && world >= 2,
        "gemma4 TP: --tp 2, 3, 4, 6, or 8 (got {world})"
    );
    let dir_abs = std::fs::canonicalize(model_dir).with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(args).context("argv json")?);
    if let Some(sp) = spec {
        let dd_abs = std::fs::canonicalize(&sp.draft_dir).unwrap_or_else(|_| sp.draft_dir.clone());
        tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
    } else {
        tpc.df2_draft_dir.clear();
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "gemma4 TP={world}: syncing per-rank shards from {} via RoCEv2 blob cache",
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "gemma4 TP={world}: {} node(s) synced in {:.1} s: {}",
        nodes.len(),
        t0.elapsed().as_secs_f64(),
        nodes.iter().map(|n| n.addr.to_string()).collect::<Vec<_>>().join(", ")
    ));
    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;

    // Preload BOTH CUDA PTX modules BEFORE RDMA handshake so cold-JIT never stalls RDMA self-tests.
    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    let _ = crate::gemma4::gpu::G4Kernels::global(&dev)?;
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");

    let cfg = Gemma4Config::load(&dir_abs)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let x = G4Xport::attach(&dev, ctx, cfg.text.hidden_size, cfg.text.num_hidden_layers)?;
    watch.disarm(&streams);
    st_rdma.ok_detail(Some(&x.describe));

    let rank = Rank::new(0, world, &cfg.text)?;
    let describe = format!("{}; {}", rank.describe(), x.describe);
    let mut g = G4Model::load_rank(&dir_abs, &dev, Some(rank))?;
    let drafter = match spec {
        Some(sp) => {
            let st_d = crate::boot_report::Stage::begin("drafter");
            let d = DFlashDrafter::load_with_target(&sp.draft_dir, &dev, 0, world, Some(&g))?;
            st_d.ok_detail(Some(&sp.cfg.describe()));
            Some(d)
        }
        None => None,
    };
    let st_peers = crate::boot_report::Stage::begin("peers");
    let p_peers = crate::boot_report::Progress::new(
        "waiting for TP peers (weights + KV + drafter)",
        streams.len() as u64,
        crate::boot_report::Unit::Items("peers"),
    );
    for (i, s) in streams.iter_mut().enumerate() {
        match crate::tp_serve::recv_serving(s).with_context(|| format!("node rank {} Ready", i + 1))? {
            crate::tp_serve::ServingMsg::Ready => p_peers.add(1),
            other => bail!("gemma4 TP: expected Ready from node rank {}, got {other:?}", i + 1),
        }
    }
    p_peers.finish();
    st_peers.ok_detail(Some(&format!("{} peer(s) ready", streams.len())));
    g.tp = Some(TpRank::new(&dev, x, Some(streams))?);
    Ok(HeadBoot { model: g, drafter, world, describe })
}

/// Node entry point dispatched from `src/cli/tp_cluster.rs` when `tpc.exl3_mode.starts_with("gemma4-")`.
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
        return Err(fail(&mut stream, anyhow::anyhow!("gemma4 node: unknown program '{}'", tpc.exl3_mode)));
    };
    let argv: Vec<String> = match serde_json::from_str(j) {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e.into())),
    };
    let dir_s = dir.to_string_lossy().to_string();
    let su = match crate::gemma4::serve::setup(&argv, &dir_s) {
        Ok(s) => s,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    // Preload PTX before RDMA TCP handshake
    if let Err(e) = crate::gemma4::gpu::G4Kernels::global(&dev) {
        return Err(fail(&mut stream, e.context("gemma4 node PTX preload failed")));
    }
    let _ = crate::dsv41::gpu::raw_fn("d41x_xc2_stage");
    let cfg = match Gemma4Config::load(dir) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("gemma4 node RDMA bring-up failed"))),
    };
    let init = (|| -> Result<(G4Model, G4Work, KvPool, Option<(DFlashDrafter, DFlashWork, DFlashKvPool)>)> {
        let x = G4Xport::attach(&dev, ctx, cfg.text.hidden_size, cfg.text.num_hidden_layers)?;
        let rank = Rank::new(x.rank, x.world, &cfg.text)?;
        crate::drprintln!("[gemma4-node] {} ; pack {}", rank.describe(), dir.display());
        let mut g = G4Model::load_rank(dir, &dev, Some(rank))?;
        g.kv_mode = su.kv_mode;
        g.tp = Some(TpRank::new(&dev, x, None)?);
        let ws = g.new_work()?;
        let kv = g.new_kv_pool(su.lanes, su.settings.max_seq_len)?;
        let dflash = if !tpc.df2_draft_dir.is_empty() && Path::new(&tpc.df2_draft_dir).is_dir() {
            let d = DFlashDrafter::load_with_target(Path::new(&tpc.df2_draft_dir), &dev, g.rank.rank, g.rank.world, Some(&g))?;
            let dw = d.new_work(ws.max_rows)?;
            let dkv = d.new_kv_pool(su.lanes)?;
            Some((d, dw, dkv))
        } else if let Some(sp) = &su.spec {
            if sp.draft_dir.is_dir() {
                let d = DFlashDrafter::load_with_target(&sp.draft_dir, &dev, g.rank.rank, g.rank.world, Some(&g))?;
                let dw = d.new_work(ws.max_rows)?;
                let dkv = d.new_kv_pool(su.lanes)?;
                Some((d, dw, dkv))
            } else { None }
        } else {
            None
        };
        Ok((g, ws, kv, dflash))
    })();
    let (g, mut ws, mut kv, mut dflash) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::drprintln!(
        "[gemma4-node] rank {}: Ready, {} lanes x {} ctx — replaying head",
        g.rank.rank, su.lanes, su.settings.max_seq_len
    );
    let r = node_loop(&g, &mut ws, &mut kv, &mut dflash, &mut stream);
    if let Err(e) = &r {
        crate::reprintln!("[gemma4-node] rank {}: stopping: {e:#}", g.rank.rank);
    }
    r
}

pub fn node_loop(
    g: &G4Model,
    ws: &mut G4Work,
    kv: &mut KvPool,
    dflash: &mut Option<(DFlashDrafter, DFlashWork, DFlashKvPool)>,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    // Pin peer compute loop off hot Cluster 1 zone0 cores (15..19) and RDMA proxy cores.
    crate::kv_vmm::note_tp_role();
    crate::thermal::start();
    crate::cpu_affinity::ensure_worker_mask(&[5, 18, 19]);
    crate::net::pin_thread(5);
    let mut prev: Vec<u32> = Vec::new();
    let mut snaps: HashMap<u64, KvSnapshot> = HashMap::new();
    let mut snap_order: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
    let mut snap_tokens: usize = 0;
    let tp = g.tp.as_ref().context("gemma4 node without TP state")?;
    loop {
        let op: Op = match crate::cluster::recv_json(stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("gemma4 node: head control stream closed")),
        };
        crate::thermal::pace();
        match op {
            Op::Forward { segs, ids, spans, out, img, taps: want_taps } => {
                let s: Vec<Seg> = segs.iter().map(|&(lane, p0, m)| Seg { lane, p0, m }).collect();
                let taps = if want_taps {
                    dflash.as_ref().map(|(d, dw, _)| TapTarget {
                        layer_ids: &d.cfg.target_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                g.forward(ws, kv, &s, &ids, &spans, &out, &img, taps)?;
                for &(lane, p0, m) in &segs { kv.pos[lane] = p0 + m; }
            }
            Op::Verify { segs, graph, taps: want_taps } => {
                for (l, _, p) in &segs { kv.pos[*l] = *p; }
                let sv: Vec<(usize, &[u32])> = segs.iter().map(|(l, t, _)| (*l, &t[..])).collect();
                let taps = if want_taps {
                    dflash.as_ref().map(|(d, dw, _)| TapTarget {
                        layer_ids: &d.cfg.target_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                g.verify_lanes(ws, kv, &sv, graph, taps)?;
            }
            Op::Sample { params, check } => {
                ensure!(
                    check == prev,
                    "GEMMA4 TP LOCKSTEP BROKEN: head drew {check:?}, rank {} drew {prev:?}",
                    g.rank.rank
                );
                prev = g.sample(ws, &params)?;
            }
            Op::ApplyPenalties { rows, entries, rep, freq, pres } => {
                g.apply_penalties_sparse(ws, rows, &entries, &rep, &freq, &pres)?;
            }
            Op::ApplySchemaMask { rows, words, nw, flags } => {
                g.apply_schema_mask(ws, rows, &words, nw, &flags)?;
            }
            Op::VerifyAndSample { segs, graph, taps: want_taps, params, ingest_copy, check } => {
                ensure!(
                    check == prev,
                    "GEMMA4 TP LOCKSTEP BROKEN: head drew {check:?}, rank {} drew {prev:?}",
                    g.rank.rank
                );
                for (l, _, p) in &segs { kv.pos[*l] = *p; }
                let sv: Vec<(usize, &[u32])> = segs.iter().map(|(l, t, _)| (*l, &t[..])).collect();
                let taps = if want_taps {
                    dflash.as_ref().map(|(d, dw, _)| TapTarget {
                        layer_ids: &d.cfg.target_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                g.verify_lanes(ws, kv, &sv, graph, taps)?;
                let draws = g.sample(ws, &params)?;
                if let Some((lane, pos0)) = ingest_copy {
                    let n_commit = if segs.len() == 1 && segs[0].1.len() >= 2 {
                        let (n_acc, _) = accept_greedy(&segs[0].1[1..], &draws);
                        n_acc + 1
                    } else {
                        1
                    };
                    kv.pos[lane] = pos0 + n_commit;
                    if want_taps {
                        if let Some((d, dw, dkv)) = dflash.as_mut() {
                            d.ingest_taps(g, ws, dw, dkv, lane, n_commit, pos0)?;
                        }
                    }
                }
                prev = draws;
            }
            Op::DFlashRound { lanes, block_size, check } => {
                ensure!(
                    check == prev,
                    "GEMMA4 TP LOCKSTEP BROKEN: head drew {check:?}, rank {} drew {prev:?}",
                    g.rank.rank
                );
                let (d, dw, dkv) = dflash.as_mut().context("gemma4 node: DFlashRound without drafter")?;
                let drafted_per = d.draft_lanes(g, ws, dw, dkv, &lanes, block_size)?;
                let b = block_size.clamp(2, d.cfg.block_size);
                let mut verify_owned: Vec<(usize, Vec<u32>, usize)> = Vec::with_capacity(lanes.len());
                let mut ver_params: Vec<SampleParams> = Vec::with_capacity(lanes.len() * b);
                for ((lane, anchor, pos0, samp0), drafted) in lanes.iter().zip(&drafted_per) {
                    kv.pos[*lane] = *pos0;
                    let mut v = Vec::with_capacity(1 + drafted.len());
                    v.push(*anchor);
                    v.extend_from_slice(drafted);
                    for j in 0..v.len() {
                        ver_params.push(SampleParams {
                            temperature: samp0.temperature,
                            top_p: samp0.top_p,
                            min_p: samp0.min_p,
                            top_k: samp0.top_k,
                            seed: samp0.seed.wrapping_add(j as u64),
                        });
                    }
                    verify_owned.push((*lane, v, *pos0));
                }
                let sv: Vec<(usize, &[u32])> = verify_owned.iter().map(|(l, v, _)| (*l, &v[..])).collect();
                let taps = TapTarget { layer_ids: &d.cfg.target_layer_ids, dst_ptr: dp(&dw.taps_bf16) };
                g.verify_lanes(ws, kv, &sv, true, Some(taps))?;
                let target_draws = g.sample(ws, &ver_params)?;
                let mut ingest_spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(lanes.len());
                let mut row_off = 0usize;
                for ((lane, _, pos0), drafted) in verify_owned.iter().zip(&drafted_per) {
                    let cnt = 1 + drafted.len();
                    let (n_acc, _) = accept_greedy(drafted, &target_draws[row_off..row_off + cnt]);
                    let n_commit = n_acc + 1;
                    kv.pos[*lane] = *pos0 + n_commit;
                    ingest_spans.push((*lane, row_off, n_commit, *pos0));
                    row_off += cnt;
                }
                d.ingest_taps_batch(g, ws, dw, dkv, &ingest_spans)?;
                prev = target_draws;
            }
            Op::Logits { n } => { let _ = g.logits_host(ws, n)?; }
            Op::DFlashIngest { lane, n_rows, pos0 } => {
                if let Some((d, dw, dkv)) = dflash.as_mut() {
                    d.ingest_taps(g, ws, dw, dkv, lane, n_rows, pos0)?;
                }
            }
            Op::DFlashDraft { lane, anchor, pos, block_size, samp } => {
                if let Some((d, dw, dkv)) = dflash.as_mut() {
                    let _ = d.draft_block(g, ws, dw, dkv, lane, anchor, pos, block_size, samp)?;
                }
            }
            Op::CopyPrefillVerify { lane, pos0, ids, samp0, taps: want_taps, check } => {
                ensure!(
                    check == prev,
                    "GEMMA4 TP LOCKSTEP BROKEN: head drew {check:?}, rank {} drew {prev:?}",
                    g.rank.rank
                );
                let taps = if want_taps {
                    dflash.as_ref().map(|(d, dw, _)| TapTarget {
                        layer_ids: &d.cfg.target_layer_ids,
                        dst_ptr: dp(&dw.taps_bf16),
                    })
                } else {
                    None
                };
                let (_n_acc, bonus, _judged) = g.copy_prefill_verify(ws, kv, lane, pos0, &ids, samp0, taps)?;
                prev = vec![bonus];
            }
            Op::SnapSave { lane, key } => {
                if !snaps.contains_key(&key) {
                    let need_toks = kv.pos[lane];
                    while snaps.len() >= crate::gemma4::serve::PREFIX_CACHE_MAX_ENTRIES
                        || (!snap_order.is_empty() && snap_tokens + need_toks > crate::gemma4::serve::PREFIX_CACHE_MAX_TOKENS)
                    {
                        if let Some(k0) = snap_order.pop_front() {
                            if let Some(old) = snaps.remove(&k0) {
                                snap_tokens = snap_tokens.saturating_sub(old.pos);
                            }
                        } else {
                            break;
                        }
                    }
                    let mut snap = kv.save_snapshot(&g.dev, lane)?;
                    if let Some((d, _, dkv)) = dflash.as_ref() {
                        snap.dflash = Some(dkv.save_snapshot(&d.dev, lane)?);
                    }
                    snap_tokens += snap.pos;
                    snap_order.push_back(key);
                    snaps.insert(key, snap);
                }
            }
            Op::SnapRestore { lane, key } => {
                if let Some(snap) = snaps.get(&key) {
                    kv.restore_snapshot(&g.dev, lane, snap)?;
                    if let (Some((d, _, dkv)), Some(ds)) = (dflash.as_mut(), snap.dflash.as_ref()) {
                        dkv.restore_snapshot(&d.dev, lane, ds)?;
                    }
                }
            }
            Op::SnapEvict { keys } => {
                let mut removed = false;
                for k in keys {
                    if let Some(old) = snaps.remove(&k) {
                        snap_tokens = snap_tokens.saturating_sub(old.pos);
                        removed = true;
                    }
                }
                if removed {
                    snap_order.retain(|k| snaps.contains_key(k));
                    crate::uma_mem::trim(&g.dev);
                }
            }
            Op::Shutdown => return Ok(()),
        }
        tp.x.check("node_loop op")?;
    }
}
