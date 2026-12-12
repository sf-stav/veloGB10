//! `minicpm5::tp::launch` — Head & Node Velo-Fabric cluster bring-up for `MiniCPM5-15B-A2.5B`
//! (`TP ∈ {2, 3, 4, 6, 8}`) with pre-sliced `ShardFormat::MiniCpm5` shipping, PTX preload prior
//! to RDMA handshake, lockstep SPMD node replay (including Batched Multi-Lane `DWarp-v1` up to
//! `c = 32` lanes, `VP-Top64` at `T > 0`, SealKV sealing, Branch-B slot relocation, and UMA
//! prefix snapshots), and idle heartbeat parking.

use super::shard::{MiniCpm5DwarpRank, MiniCpm5Rank, SUPPORTED_WORLDS};
use super::xport::MiniCpm5Xport;
use crate::minicpm5::config::{
    MiniCpm5Config, MiniCpm5DwarpConfig, MiniCpm5Options, MINICPM5_DWARP_DEFAULT_TAPS,
};
use crate::minicpm5::gpu::weights::{MiniCpm5DwarpDev, MiniCpm5ModelDev};
use crate::minicpm5::gpu::MiniCpm5Kernels;
use crate::minicpm5::model::dwarp::{DwarpLaneReq, MiniCpm5DwarpGpu, MiniCpm5SpecController};
use crate::minicpm5::model::forward::{MiniCpm5BatchPenalties, MiniCpm5GpuEngine};
use anyhow::{ensure, Context, Result};
use cudarc::driver::DevicePtr;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::path::Path;

pub const SERVE_PREFIX: &str = "minicpm5-serve:";

/// Lockstep SPMD operation broadcast from head rank 0 to peers `1..world`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MiniCpm5TpOp {
    PrefillChunk {
        tokens: Vec<i32>,
        start_pos: usize,
        lane_id: usize,
        capture_taps: bool,
        want_last_logits: bool,
        commit_dwarp: bool,
    },
    DecodeVerifyVpTopS {
        tokens: Vec<i32>,
        positions: Vec<i32>,
        lanes: Vec<i32>,
        capture_taps: bool,
        row_inv_temps: Vec<f32>,
        penalties: MiniCpm5BatchPenalties,
        tree_mask: Option<Vec<u16>>,
        kv_positions: Option<Vec<i32>>,
    },
    GatherFullLogits {
        row: usize,
    },
    DwarpCommitTaps {
        row_offset: usize,
        positions: Vec<i32>,
        lanes: Vec<i32>,
    },
    DwarpDraftBatch {
        reqs: Vec<DwarpLaneReq>,
        conf_bias_offset: f32,
    },
    LaneReset {
        lane_id: usize,
        prompt_toks: Vec<u32>,
    },
    HistBump {
        lane_id: usize,
        toks: Vec<u32>,
    },
    SealKv {
        lane_id: usize,
        seq_len: usize,
    },
    PostVerifyBatch {
        commits: Vec<(usize, Vec<i32>, Vec<i32>)>,
        hist_bumps: Vec<(usize, Vec<u32>)>,
        seal_kvs: Vec<(usize, usize)>,
    },
    RelocateBranchB {
        lane_id: usize,
        dst_pos0: usize,
        src_pos0: usize,
        count: usize,
    },
    PrefixSave {
        lane_id: usize,
        key: u64,
        alt_hash: u64,
        seq_len: usize,
    },
    PrefixRestore {
        lane_id: usize,
        key: u64,
    },
    IdleNop,
    Shutdown,
}

pub fn broadcast_tp_op(streams: &mut [TcpStream], op: &MiniCpm5TpOp) -> Result<()> {
    if streams.is_empty() {
        return Ok(());
    }
    // Serialize ONCE into a single length-prefixed frame so every peer gets 1 atomic TCP write!
    let body = serde_json::to_vec(op)?;
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    use std::io::Write;
    for (i, st) in streams.iter_mut().enumerate() {
        st.write_all(&frame)
            .with_context(|| format!("minicpm5 head broadcast {op:?} -> peer {}", i + 1))?;
    }
    Ok(())
}

fn nodes_of(args: &[String]) -> Result<Option<Vec<SocketAddr>>> {
    let Some(s) = crate::arg_value(args, "--nodes") else { return Ok(None); };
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

pub struct MiniCpm5HeadBoot {
    pub engine: MiniCpm5GpuEngine,
    pub spec: MiniCpm5SpecController,
    pub dwarp_cfg: Option<MiniCpm5DwarpConfig>,
    pub streams: Vec<TcpStream>,
    pub world: usize,
    pub describe: String,
}

pub fn boot_head(
    args: &[String],
    model_dir: &Path,
    world: usize,
    opts: &MiniCpm5Options,
) -> Result<MiniCpm5HeadBoot> {
    ensure!(SUPPORTED_WORLDS.contains(&world) && world >= 2, "minicpm5 TP: --tp must be 2,3,4,6,8 (got {world})");
    let dir_abs = std::fs::canonicalize(model_dir)
        .with_context(|| format!("--model-dir {}", model_dir.display()))?;
    let explicit = nodes_of(args)?;
    let wait = std::time::Duration::from_secs(
        crate::arg_value(args, "--discover-wait").and_then(|s| s.parse().ok()).unwrap_or(3),
    );

    let mut tpc = crate::tp::TpConfig::from_opts();
    tpc.world = world as u32;
    tpc.mode_serve = false;
    tpc.exl3_mode = format!("{SERVE_PREFIX}{}", serde_json::to_string(opts)?);
    if let Some(ref dd) = opts.draft_path {
        let dd_abs = std::fs::canonicalize(dd).unwrap_or_else(|_| dd.clone());
        tpc.df2_draft_dir = dd_abs.to_string_lossy().to_string();
    } else {
        tpc.df2_draft_dir.clear();
    }
    crate::tp::set_tp_config(tpc.clone());

    crate::boot_report::notice(&format!(
        "minicpm5 TP={world}: shipping {} shards from {} via RoCEv2",
        opts.moe_layout.as_str(),
        dir_abs.display()
    ));
    let t0 = std::time::Instant::now();
    let (nodes, mut streams) = crate::cluster::run_head_retain(&dir_abs, explicit, wait, &tpc)?;
    crate::boot_report::notice(&format!(
        "minicpm5 TP={world}: {} peer node(s) synced in {:.1}s",
        nodes.len(),
        t0.elapsed().as_secs_f64()
    ));

    let watch = crate::cluster::watch_nodes_during_bring_up(&streams)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let _ = crate::l2_pin::init_persisting_l2(&dev);

    // Preload gpu_minicpm5 PTX BEFORE RDMA handshake so cold-JIT never stalls Velo-Fabric!
    let st_rdma = crate::boot_report::Stage::begin("velo-fabric");
    MiniCpm5Kernels::preload(&dev)?;

    let cfg = MiniCpm5Config::from_dir(&dir_abs)?;
    let ctx = crate::tp::TpContext::bring_up_head(world as i32)?;
    let xport = MiniCpm5Xport::attach(&dev, ctx, cfg.hidden_size, opts.wire_bf16)?;
    watch.disarm(&streams);
    let describe = xport.describe.clone();
    st_rdma.ok_detail(Some(&describe));

    let rank = MiniCpm5Rank::new(0, world, &cfg, opts.moe_layout)?;
    let mut model = MiniCpm5ModelDev::load(&dev, &dir_abs, &cfg, &rank, opts)?;

    let (dwarp_gpu, dwarp_cfg, tap_layers) = match opts.draft_path {
        Some(ref dd) if dd.is_dir() => {
            let dc = MiniCpm5DwarpConfig::from_dir(dd)?;
            let drk = MiniCpm5DwarpRank::new(0, world, &dc)?;
            let ddev = MiniCpm5DwarpDev::load(
                &dev, dd, &drk, &model.lm_head_local_bf16, opts.draft_dtype, opts.draft_head_dtype,
            )?;
            let taps = dc.target_layer_ids.clone();
            let dgpu = MiniCpm5DwarpGpu::new(&dev, ddev, opts.max_lanes, opts.top_s_loc, world)?;
            (Some(dgpu), Some(dc), taps)
        }
        _ => (None, None, MINICPM5_DWARP_DEFAULT_TAPS.to_vec()),
    };
    model.lm_head_local_bf16.clear();
    model.lm_head_local_bf16.shrink_to_fit();
    crate::uma_mem::trim(&dev);

    let engine = MiniCpm5GpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
    let spec = MiniCpm5SpecController::new(dwarp_gpu, opts.suffix_draft, opts.max_lanes);

    for (i, st) in streams.iter_mut().enumerate() {
        let msg = crate::tp_serve::recv_serving(st)
            .with_context(|| format!("minicpm5 head waiting Ready from peer {}", i + 1))?;
        ensure!(matches!(msg, crate::tp_serve::ServingMsg::Ready), "minicpm5 peer {} failed: {msg:?}", i + 1);
        let _ = st.set_nodelay(true);
    }

    Ok(MiniCpm5HeadBoot { engine, spec, dwarp_cfg, streams, world, describe })
}

/// Peer-node (`rank 1..world-1`) entry point called by `src/cli/tp_cluster.rs` when
/// `tpc.exl3_mode.starts_with("minicpm5-serve:")`.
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
    let opts = serde_json::from_str::<MiniCpm5Options>(payload).unwrap_or_default();
    let _ = crate::minicpm5::stage_cache::set_mode(&opts.stage_cache);
    let cfg = match MiniCpm5Config::from_dir(dir) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let dev = match cudarc::driver::CudaDevice::new(0).context("CUDA device 0") {
        Ok(d) => d,
        Err(e) => return Err(fail(&mut stream, e)),
    };
    let _ = crate::thermal::start();
    let _ = crate::l2_pin::init_persisting_l2(&dev);
    crate::cpu_affinity::ensure_worker_mask(&[]);
    crate::cpu_affinity::pin_worker();
    if let Err(e) = MiniCpm5Kernels::preload(&dev) {
        return Err(fail(&mut stream, e));
    }
    let ctx = match crate::tp::TpContext::bring_up_node(head_ip, tpc.node_rank, tpc.world as i32) {
        Ok(c) => c,
        Err(e) => return Err(fail(&mut stream, e.context("minicpm5 node RDMA bring-up failed"))),
    };

    let init = (|| -> Result<(MiniCpm5GpuEngine, MiniCpm5SpecController)> {
        let xport = MiniCpm5Xport::attach(&dev, ctx, cfg.hidden_size, opts.wire_bf16)?;
        let rank = MiniCpm5Rank::new(xport.rank, xport.world, &cfg, opts.moe_layout)?;
        let mut model = MiniCpm5ModelDev::load(&dev, dir, &cfg, &rank, &opts)?;
        let (dwarp_gpu, tap_layers) = if !tpc.df2_draft_dir.is_empty() {
            let dd = Path::new(&tpc.df2_draft_dir);
            ensure!(dd.is_dir(), "minicpm5 node: draft dir {} missing!", dd.display());
            let dc = MiniCpm5DwarpConfig::from_dir(dd)?;
            let drk = MiniCpm5DwarpRank::new(rank.rank, rank.world, &dc)?;
            let ddev = MiniCpm5DwarpDev::load(
                &dev, dd, &drk, &model.lm_head_local_bf16, opts.draft_dtype, opts.draft_head_dtype,
            )?;
            let taps = dc.target_layer_ids.clone();
            let dgpu = MiniCpm5DwarpGpu::new(&dev, ddev, opts.max_lanes, opts.top_s_loc, rank.world)?;
            (Some(dgpu), taps)
        } else {
            (None, MINICPM5_DWARP_DEFAULT_TAPS.to_vec())
        };
        model.lm_head_local_bf16.clear();
        model.lm_head_local_bf16.shrink_to_fit();
        crate::uma_mem::trim(&dev);
        let engine = MiniCpm5GpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
        let spec = MiniCpm5SpecController::new(dwarp_gpu, opts.suffix_draft, opts.max_lanes);
        Ok((engine, spec))
    })();

    let (mut engine, mut spec) = match init {
        Ok(v) => v,
        Err(e) => return Err(fail(&mut stream, e)),
    };

    crate::tp_serve::send_serving(&mut stream, &crate::tp_serve::ServingMsg::Ready)?;
    let _ = stream.set_nodelay(true);

    loop {
        let op: MiniCpm5TpOp = match crate::cluster::recv_json(&mut stream) {
            Ok(o) => o,
            Err(e) => {
                crate::rprintln!("[minicpm5-node] rank {} head disconnected: {e:#}", engine.model.rank.rank);
                break;
            }
        };
        match op {
            MiniCpm5TpOp::PrefillChunk {
                tokens, start_pos, lane_id, capture_taps, want_last_logits, commit_dwarp,
            } => {
                crate::thermal::pace();
                let _ = engine.prefill_chunk(&tokens, start_pos, lane_id, capture_taps, want_last_logits)?;
                if commit_dwarp {
                    if let Some(ref mut dw) = spec.dwarp {
                        let pos: Vec<i32> = (0..tokens.len()).map(|i| (start_pos + i) as i32).collect();
                        let lns = vec![lane_id as i32; tokens.len()];
                        dw.commit_taps(*engine.d_taps_bf16.device_ptr(), &pos, &lns)?;
                    }
                }
            }
            MiniCpm5TpOp::DecodeVerifyVpTopS {
                tokens, positions, lanes, capture_taps, row_inv_temps, penalties, tree_mask, kv_positions,
            } => {
                crate::thermal::pace();
                let _ = engine.decode_verify_vp_top_s(
                    &tokens, &positions, &lanes, capture_taps, &row_inv_temps, &penalties,
                    tree_mask.as_deref(), kv_positions.as_deref(),
                )?;
            }
            MiniCpm5TpOp::GatherFullLogits { row } => {
                let _ = engine.gather_full_logits_row(row)?;
            }
            MiniCpm5TpOp::DwarpCommitTaps { row_offset, positions, lanes } => {
                if let Some(ref mut dw) = spec.dwarp {
                    let h = engine.model.cfg.hidden_size;
                    let tap_ptr = *engine.d_taps_bf16.device_ptr() + (row_offset * 5 * h * 2) as u64;
                    dw.commit_taps(tap_ptr, &positions, &lanes)?;
                }
            }
            MiniCpm5TpOp::DwarpDraftBatch { reqs, conf_bias_offset } => {
                if let Some(ref mut dw) = spec.dwarp {
                    dw.conf_bias_offset = conf_bias_offset;
                    let _ = dw.draft_batch(engine.model.embed_ptr(), &engine.xport, &engine.opts, &reqs)?;
                }
            }
            MiniCpm5TpOp::LaneReset { lane_id, prompt_toks } => {
                engine.kv.reset_lane(engine.kernels, lane_id)?;
                engine.hist_reset_lane(lane_id, &prompt_toks)?;
                spec.reset_lane(lane_id)?;
                if let Some(ref dw) = spec.dwarp {
                    dw.hist_reset_lane(lane_id, &prompt_toks)?;
                }
            }
            MiniCpm5TpOp::HistBump { lane_id, toks } => {
                engine.hist_bump_lane(lane_id, &toks)?;
                if let Some(ref dw) = spec.dwarp {
                    dw.hist_bump_lane(lane_id, &toks)?;
                }
            }
            MiniCpm5TpOp::SealKv { lane_id, seq_len } => {
                let _ = engine.kv.seal_pending(engine.kernels, lane_id, seq_len)?;
            }
            MiniCpm5TpOp::PostVerifyBatch { commits, hist_bumps, seal_kvs } => {
                if let Some(ref mut dw) = spec.dwarp {
                    dw.commit_taps_multi(*engine.d_taps_bf16.device_ptr(), &commits)?;
                }
                for (lane_id, toks) in hist_bumps {
                    engine.hist_bump_lane(lane_id, &toks)?;
                    if let Some(ref dw) = spec.dwarp {
                        dw.hist_bump_lane(lane_id, &toks)?;
                    }
                }
                for (lane_id, seq_len) in seal_kvs {
                    let _ = engine.kv.seal_pending(engine.kernels, lane_id, seq_len)?;
                }
            }
            MiniCpm5TpOp::RelocateBranchB { lane_id, dst_pos0, src_pos0, count } => {
                engine.kv.relocate_slots(engine.kernels, lane_id, dst_pos0, src_pos0, count)?;
            }
            MiniCpm5TpOp::PrefixSave { lane_id, key, alt_hash, seq_len } => {
                let _ = engine.prefix_cache.save_lane(
                    &engine.dev, engine.kernels, &engine.kv, spec.dwarp.as_ref(), lane_id, key, alt_hash, seq_len,
                )?;
            }
            MiniCpm5TpOp::PrefixRestore { lane_id, key } => {
                let _ = engine.prefix_cache.restore_lane(
                    engine.kernels, &mut engine.kv, spec.dwarp.as_mut(), lane_id, key,
                )?;
            }
            MiniCpm5TpOp::IdleNop => {}
            MiniCpm5TpOp::Shutdown => break,
        }
    }
    Ok(())
}
