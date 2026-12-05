//! `ergo::tp::launch` — Head & Node Velo-Fabric cluster bring-up for `Amazon-FMR/Ergo`
//! (`TP ∈ {2, 3, 4, 6, 8}`) with pre-sliced `ShardFormat::Ergo` shipping, PTX preload prior
//! to RDMA handshake, lockstep node replay (with Lever 1 VP-TopS, Lever 2 CUDA-graphed DSpark,
//! Lever 8B lockstep UMA prefix snapshots, and Lever 9A piggybacked commit+hist_bump), and
//! idle heartbeat parking.

use super::shard::{ErgoDsparkRank, ErgoRank, SUPPORTED_WORLDS};
use super::xport::ErgoXport;
use crate::ergo::config::{
    detect_ergo_pack_kind, ErgoConfig, ErgoDsparkConfig, ErgoOptions, ERGO_DSPARK_DEFAULT_TAPS,
};
use crate::ergo::gpu::weights::{ErgoDsparkDev, ErgoModelDev};
use crate::ergo::gpu::ErgoKernels;
use crate::ergo::model::forward::{ErgoDecodePenalties, ErgoGpuEngine};
use crate::ergo::model::prefix::ErgoKvSnapshotStore;
use crate::ergo::model::spec::{ErgoDraftSampleCfg, ErgoDsparkGpu, ErgoSpecController};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::path::Path;

pub const SERVE_PREFIX: &str = "ergo-serve:";

/// Lockstep control message broadcast by head rank 0 to peer nodes `1..world`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ErgoTpOp {
    PrefillChunk {
        tokens: Vec<i32>,
        start_pos: usize,
        lane_id: usize,
    },
    /// Greedy or raw decode/verify step (with Lever 9A optional piggybacked `prev_commit_m` & `hist_bump`,
    /// plus optional SpecTr `kv_positions`/`tree_mask` for 2-branch `M <= 16` tree verification).
    DecodeStep {
        tokens: Vec<i32>,
        positions: Vec<i32>,
        lanes: Vec<i32>,
        capture_taps: bool,
        inv_temp: f32,
        #[serde(default)]
        kv_positions: Vec<i32>,
        #[serde(default)]
        tree_mask: Vec<u16>,
        #[serde(default)]
        prev_commit_m: usize,
        #[serde(default)]
        hist_lane: usize,
        #[serde(default)]
        hist_bump: Vec<u32>,
    },
    /// Lever 1: Sampled (`temperature > 0` / penalties) decode/verify with GPU prefix-delta penalties
    /// + 1-RTT `VP-TopS` AllGather (ZERO `GatherLogitsBatch`!) + Lever 9A piggybacked commit & hist_bump
    /// + optional SpecTr `kv_positions`/`tree_mask`.
    DecodeStepVpTopS {
        tokens: Vec<i32>,
        positions: Vec<i32>,
        lanes: Vec<i32>,
        capture_taps: bool,
        inv_temp: f32,
        penalties: ErgoDecodePenalties,
        #[serde(default)]
        kv_positions: Vec<i32>,
        #[serde(default)]
        tree_mask: Vec<u16>,
        #[serde(default)]
        prev_commit_m: usize,
        #[serde(default)]
        hist_lane: usize,
        #[serde(default)]
        hist_bump: Vec<u32>,
    },
    /// SpecTr Branch-B accepted KV + DSpark tap slot relocation across all 64 layers in lockstep.
    RelocateBranchB {
        lane_id: usize,
        cur_pos: usize,
        b_start: usize,
        count: usize,
        relocate_taps: bool,
    },
    /// Reset & populate per-lane GPU penalty histogram from prompt tokens.
    HistReset {
        lane_id: usize,
        tokens: Vec<u32>,
    },
    /// Rare exact lossless fallback: AllGather full FP32 vocab logits `[vocab_size]` for one `row`.
    GatherLogits {
        row: usize,
    },
    /// Batched AllGather of `[0..rows)` full FP32 vocab logits (for diagnostic / fallback paths).
    GatherLogitsBatch {
        rows: usize,
    },
    DsparkCommit {
        m: usize,
    },
    DsparkDraft {
        lane_id: usize,
        anchor_tok: u32,
        ctx_len: usize,
        #[serde(default)]
        penalties: ErgoDecodePenalties,
        #[serde(default)]
        prev_commit_m: usize,
        #[serde(default)]
        hist_bump: Vec<u32>,
    },
    DsparkDraftSampled {
        lane_id: usize,
        anchor_tok: u32,
        ctx_len: usize,
        sample: ErgoDraftSampleCfg,
        #[serde(default)]
        penalties: ErgoDecodePenalties,
        #[serde(default)]
        prev_commit_m: usize,
        #[serde(default)]
        hist_bump: Vec<u32>,
    },
    /// Lever 8B: Lockstep multi-slot UMA KV snapshot save/restore/clear across all TP ranks.
    PrefixSave {
        lane_id: usize,
        block_hash: u64,
        seq_len: usize,
    },
    PrefixRestore {
        lane_id: usize,
        block_hash: u64,
    },
    PrefixClear,
    /// Periodic idle heartbeat keeping peers alive without tripping transport watchdogs.
    IdleNop,
    Shutdown,
}

/// Broadcast one lockstep `ErgoTpOp` from head rank 0 to all peer nodes `1..world`.
pub fn broadcast_tp_op(streams: &mut [TcpStream], op: &ErgoTpOp) -> Result<()> {
    for (i, st) in streams.iter_mut().enumerate() {
        crate::cluster::send_json(st, op)
            .with_context(|| format!("ergo head broadcast {op:?} -> peer {}", i + 1))?;
    }
    Ok(())
}

fn nodes_of(args: &[String]) -> Result<Option<Vec<SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else {
        return Ok(None);
    };
    let mut v = Vec::new();
    for p in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        v.push(if p.contains(':') {
            p.parse().with_context(|| format!("--nodes {p}"))?
        } else {
            SocketAddr::new(p.parse().with_context(|| format!("--nodes {p}"))?, 29500)
        });
    }
    Ok(Some(v))
}

pub struct ErgoHeadBoot {
    pub engine: ErgoGpuEngine,
    pub spec: ErgoSpecController,
    pub dspark_cfg: Option<ErgoDsparkConfig>,
    pub streams: Vec<TcpStream>,
    pub world: usize,
    pub describe: String,
}

/// Head-node (rank 0) bring-up: ship pre-sliced `ShardFormat::Ergo` segments via RoCEv2 blob
/// cache, preload `gpu_ergo.ptx` BEFORE RDMA handshake, attach Velo-Fabric (`TpBranch::Ergo`),
/// load rank 0 target (+ optional `Ergo-dspark`), and wait for every peer node's `Ready`.
pub fn boot_head(args: &[String], model_dir: &Path, world: usize, opts: &ErgoOptions) -> Result<ErgoHeadBoot> {
    ensure!(
        SUPPORTED_WORLDS.contains(&world) && world >= 2,
        "ergo TP: --tp must be 2, 3, 4, 6, or 8 (got {world})"
    );
    let dir_abs = std::fs::canonicalize(model_dir)
        .with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait")
            .and_then(|s| s.parse().ok())
            .unwrap_or(3),
    );
    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!(
        "{SERVE_PREFIX}{}",
        serde_json::to_string(opts).context("ergo opts json")?
    );
    if let Some(ref dd) = opts.draft_path {
        let dd_abs = std::fs::canonicalize(dd).unwrap_or_else(|_| dd.clone());
        tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
    } else {
        tpc.df2_draft_dir.clear();
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "ergo TP={world}: shipping pre-sliced {} shards from {} via RoCEv2 blob cache",
        opts.moe_layout.as_str(),
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "ergo TP={world}: {} peer node(s) synced in {:.1}s",
        nodes.len(),
        t0.elapsed().as_secs_f64()
    ));

    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;

    // Preload gpu_ergo PTX BEFORE RDMA handshake so cold-JIT never stalls Velo-Fabric!
    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    let _ = ErgoKernels::global(&dev)?;

    let cfg = ErgoConfig::from_dir(&dir_abs)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let xport = ErgoXport::attach(&dev, ctx, cfg.hidden_size)?;
    watch.disarm(&streams);
    let describe = xport.describe.clone();
    st_rdma.ok_detail(Some(&describe));

    let pack_kind = detect_ergo_pack_kind(&dir_abs, &cfg)?;
    let rank = ErgoRank::new_for_pack(0, world, &cfg, opts.moe_layout, pack_kind)?;
    let model = ErgoModelDev::load(&dev, &dir_abs, &cfg, &rank, opts)?;

    let (dspark_gpu, dspark_cfg, tap_layers) = match opts.draft_path {
        Some(ref dd) if dd.is_dir() => {
            let dc = ErgoDsparkConfig::from_dir(dd)?;
            let drk = ErgoDsparkRank::new(0, world, &dc)?;
            let ddev = ErgoDsparkDev::load(&dev, dd, &drk, opts.draft_dtype)?;
            let taps = dc.target_layer_ids.clone();
            let dgpu = ErgoDsparkGpu::new(&dev, ddev, opts.max_lanes, opts.max_seq_len)?;
            (Some(dgpu), Some(dc), taps)
        }
        _ => (None, None, ERGO_DSPARK_DEFAULT_TAPS.to_vec()),
    };

    let engine = ErgoGpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
    let spec = ErgoSpecController::new(dspark_gpu, opts.suffix_draft);

    // Wait for every peer node to report Ready.
    for (i, st) in streams.iter_mut().enumerate() {
        let msg = crate::tp_serve::recv_serving(st)
            .with_context(|| format!("ergo head waiting Ready from peer {}", i + 1))?;
        ensure!(
            matches!(msg, crate::tp_serve::ServingMsg::Ready),
            "ergo peer {} failed bring-up: {msg:?}",
            i + 1
        );
        let _ = st.set_nodelay(true);
    }

    Ok(ErgoHeadBoot {
        engine,
        spec,
        dspark_cfg,
        streams,
        world,
        describe,
    })
}

/// Apply piggybacked DSpark tap commit & GPU penalty histogram bumps in lockstep.
fn apply_piggyback(
    engine: &ErgoGpuEngine,
    spec: &ErgoSpecController,
    prev_commit_m: usize,
    hist_lane: usize,
    hist_bump: &[u32],
) -> Result<()> {
    if prev_commit_m > 0 {
        if let Some(ref dspark) = spec.dspark {
            dspark.commit_taps_async(
                engine.k,
                &engine.xport,
                crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                crate::ergo::gpu::dp(&engine.scratch.row_pos),
                crate::ergo::gpu::dp(&engine.scratch.row_lane),
                prev_commit_m,
                engine.opts.dspark_overlap,
            )?;
        }
    }
    if !hist_bump.is_empty() {
        engine.hist_bump_lane(hist_lane, hist_bump)?;
    }
    Ok(())
}

/// Peer-node (`rank 1..world-1`) entry point called by `src/cli/tp_cluster.rs` when
/// `tpc.exl3_mode.starts_with("ergo-")`.
pub fn run_node(
    tpc: &crate::tp::TpConfig,
    dir: &Path,
    head_ip: IpAddr,
    mut stream: TcpStream,
) -> Result<()> {
    let fail = |st: &mut TcpStream, e: anyhow::Error| -> anyhow::Error {
        let _ = crate::tp_serve::send_serving(st, &crate::tp_serve::ServingMsg::Shutdown);
        e
    };

    let payload = tpc.exl3_mode.strip_prefix(SERVE_PREFIX).unwrap_or("");
    let opts = serde_json::from_str::<ErgoOptions>(payload)
        .or_else(|_| {
            let argv: Vec<String> = serde_json::from_str(payload).unwrap_or_default();
            ErgoOptions::from_args(&argv)
        })
        .unwrap_or_default();
    let _ = crate::ergo::stage_cache::set_mode(&opts.stage_cache);
    let cfg = match ErgoConfig::from_dir(dir) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };

    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    if let Err(e) = ErgoKernels::global(&dev) {
        return Err(fail(&mut stream, e));
    }

    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("ergo node RDMA bring-up failed"))),
    };

    let init = (|| -> Result<(ErgoGpuEngine, ErgoSpecController)> {
        let xport = ErgoXport::attach(&dev, ctx, cfg.hidden_size)?;
        let pack_kind = detect_ergo_pack_kind(dir, &cfg)?;
        let rank = ErgoRank::new_for_pack(xport.rank, xport.world, &cfg, opts.moe_layout, pack_kind)?;
        crate::rprintln!(
            "[ergo-node] rank {}/{} ({}, ep_mirror={}, dense={}, kv={}); shard {}",
            rank.rank,
            rank.world,
            opts.moe_layout.as_str(),
            opts.ep_mirror,
            opts.dense_dtype.as_str(),
            opts.kv_dtype.as_str(),
            dir.display()
        );
        let model = ErgoModelDev::load(&dev, dir, &cfg, &rank, &opts)?;
        let (dspark_gpu, tap_layers) = if !tpc.df2_draft_dir.is_empty() {
            let dd = Path::new(&tpc.df2_draft_dir);
            ensure!(
                dd.is_dir(),
                "ergo-node rank {}: shipped draft dir '{}' missing on peer (refusing silent desync!)",
                rank.rank,
                dd.display()
            );
            let dc = ErgoDsparkConfig::from_dir(dd)?;
            let drk = ErgoDsparkRank::new(rank.rank, rank.world, &dc)?;
            let ddev = ErgoDsparkDev::load(&dev, dd, &drk, opts.draft_dtype)?;
            let taps = dc.target_layer_ids.clone();
            let dgpu = ErgoDsparkGpu::new(&dev, ddev, opts.max_lanes, opts.max_seq_len)?;
            (Some(dgpu), taps)
        } else {
            (None, ERGO_DSPARK_DEFAULT_TAPS.to_vec())
        };
        let engine = ErgoGpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
        let spec = ErgoSpecController::new(dspark_gpu, opts.suffix_draft);
        Ok((engine, spec))
    })();

    let (mut engine, spec) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let mut snap_store = ErgoKvSnapshotStore::default();

    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);
    crate::drprintln!(
        "[ergo-node] rank {}/{}: Ready — entering lockstep replay loop",
        engine.model.rank.rank,
        engine.model.rank.world
    );

    crate::net::pin_thread(5);
    loop {
        let op: ErgoTpOp = match crate::cluster::recv_json(&mut stream) {
            Ok(o) => o,
            Err(e) => return Err(e.context("ergo node: head control stream closed")),
        };
        match op {
            ErgoTpOp::PrefillChunk { tokens, start_pos, lane_id } => {
                engine.forward_prefill_chunk_with_dspark(&tokens, start_pos, lane_id, spec.dspark.as_ref())?;
            }
            ErgoTpOp::DecodeStep {
                tokens,
                positions,
                lanes,
                capture_taps,
                inv_temp,
                kv_positions,
                tree_mask,
                prev_commit_m,
                hist_lane,
                hist_bump,
            } => {
                apply_piggyback(&engine, &spec, prev_commit_m, hist_lane, &hist_bump)?;
                if !tree_mask.is_empty() {
                    let _ = engine.forward_decode_tree(
                        &tokens,
                        &positions,
                        &kv_positions,
                        &lanes,
                        &tree_mask,
                        capture_taps,
                        inv_temp,
                    )?;
                } else {
                    let _ = engine.forward_decode(&tokens, &positions, &lanes, capture_taps, inv_temp)?;
                }
            }
            ErgoTpOp::DecodeStepVpTopS {
                tokens,
                positions,
                lanes,
                capture_taps,
                inv_temp,
                penalties,
                kv_positions,
                tree_mask,
                prev_commit_m,
                hist_lane,
                hist_bump,
            } => {
                apply_piggyback(&engine, &spec, prev_commit_m, hist_lane, &hist_bump)?;
                if !tree_mask.is_empty() {
                    let _ = engine.forward_decode_tree_vp_top_s(
                        &tokens,
                        &positions,
                        &kv_positions,
                        &lanes,
                        &tree_mask,
                        capture_taps,
                        inv_temp,
                        penalties,
                    )?;
                } else {
                    let _ = engine.forward_decode_vp_top_s(
                        &tokens,
                        &positions,
                        &lanes,
                        capture_taps,
                        inv_temp,
                        penalties,
                    )?;
                }
            }
            ErgoTpOp::RelocateBranchB { lane_id, cur_pos, b_start, count, relocate_taps } => {
                engine.relocate_branch_b(lane_id, cur_pos, b_start, count, relocate_taps)?;
            }
            ErgoTpOp::HistReset { lane_id, tokens } => {
                engine.hist_reset_lane(lane_id)?;
                engine.hist_bump_lane(lane_id, &tokens)?;
            }
            ErgoTpOp::GatherLogits { row } => {
                let _ = engine.gather_full_logits_row(row)?;
            }
            ErgoTpOp::GatherLogitsBatch { rows } => {
                let _ = engine.gather_full_logits_rows(rows)?;
            }
            ErgoTpOp::DsparkCommit { m } => {
                if let Some(ref dspark) = spec.dspark {
                    dspark.commit_taps_async(
                        engine.k,
                        &engine.xport,
                        crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                        crate::ergo::gpu::dp(&engine.scratch.row_pos),
                        crate::ergo::gpu::dp(&engine.scratch.row_lane),
                        m,
                        engine.opts.dspark_overlap,
                    )?;
                }
            }
            ErgoTpOp::DsparkDraft {
                lane_id,
                anchor_tok,
                ctx_len,
                penalties,
                prev_commit_m,
                hist_bump,
            } => {
                apply_piggyback(&engine, &spec, prev_commit_m, lane_id, &hist_bump)?;
                if let Some(ref dspark) = spec.dspark {
                    let _ = dspark.draft_block(
                        engine.k,
                        &engine.model,
                        &engine.xport,
                        lane_id,
                        anchor_tok,
                        ctx_len,
                        &engine.opts,
                        penalties,
                        crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                        0,
                        Some(&mut engine.graphs),
                    )?;
                }
            }
            ErgoTpOp::DsparkDraftSampled {
                lane_id,
                anchor_tok,
                ctx_len,
                sample,
                penalties,
                prev_commit_m,
                hist_bump,
            } => {
                apply_piggyback(&engine, &spec, prev_commit_m, lane_id, &hist_bump)?;
                if let Some(ref dspark) = spec.dspark {
                    let _ = dspark.draft_block_with_sampling(
                        engine.k,
                        &engine.model,
                        &engine.xport,
                        lane_id,
                        anchor_tok,
                        ctx_len,
                        &engine.opts,
                        Some(sample),
                        penalties,
                        crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                        0,
                        Some(&mut engine.graphs),
                    )?;
                }
            }
            ErgoTpOp::PrefixSave { lane_id, block_hash, seq_len } => {
                let _ = snap_store.save_lane(
                    engine.k,
                    &engine.kv,
                    spec.dspark.as_ref().map(|d| &d.kv),
                    lane_id,
                    block_hash,
                    seq_len,
                )?;
            }
            ErgoTpOp::PrefixRestore { lane_id, block_hash } => {
                let _ = snap_store.restore_lane(
                    engine.k,
                    &engine.kv,
                    spec.dspark.as_ref().map(|d| &d.kv),
                    lane_id,
                    block_hash,
                )?;
            }
            ErgoTpOp::PrefixClear => {
                snap_store.clear();
            }
            ErgoTpOp::IdleNop => {
                crate::ergo::serve::metrics::TP_IDLE_NOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                engine.xport.check("idle nop")?;
            }
            ErgoTpOp::Shutdown => break,
        }
    }
    Ok(())
}
