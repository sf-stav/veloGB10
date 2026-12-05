//! `ergo::cli` — CLI subcommands and unified `--serve` entrypoint for `Amazon-FMR/Ergo`:
//!   - `is_ergo_pack(path)` — auto-detects any Ergo checkpoint for `--serve` / `--head`
//!   - `run_serve(args, model_dir)` — single-box (`TP=1`) or multi-box (`--tp 2|3|4|6|8`) server
//!   - `cmd_gen_synth(dir, draft_dir)` — `--ergo-gen-synth` deterministic tiny safetensors generator
//!   - `cmd_slice_pack(src, dst, n_layers)` — `--ergo-slice-pack` 4L bring-up checkpoint slicer
//!   - `cmd_probe_cpu(model_dir, draft_dir)` — `--probe-ergo-cpu` CPU FP32 oracle verification (no GPU!)

use super::boot::log_startup_banner;
use super::chat::ErgoTokenizer;
use super::config::{
    is_ergo_dir, ErgoConfig, ErgoDsparkConfig, ErgoOptions, ERGO_DSPARK_DEFAULT_TAPS,
};
use super::cpu::{exact_rejection_sample, CpuDsparkKv, ErgoCpuModel, ErgoDsparkCpuModel};
use super::gpu::weights::{ErgoDsparkDev, ErgoModelDev};
use super::model::forward::{ErgoDecodePenalties, ErgoGpuEngine};
use super::model::spec::{ErgoDraftSampleCfg, ErgoDsparkGpu, ErgoSpecController};
use super::pack::{build_ergo_slice, write_synthetic_ergo, write_synthetic_ergo_dspark};
use super::serve::engine::{
    build_sampling_probs, build_verify_tree_batch, build_vp_top_s_probs,
    leviathan_verify_vp_top_s, spectr_verify_vp_top_s, ErgoSamplingParams,
};
use super::serve::{serve_http, ErgoServeWorker};
use super::stage_cache;
use super::tp::launch::{boot_head, broadcast_tp_op, ErgoTpOp};
use super::tp::shard::{ErgoDsparkRank, ErgoRank};
use super::tp::xport::ErgoXport;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub fn is_ergo_pack(path: &str) -> bool {
    let p = Path::new(path);
    p.is_dir() && is_ergo_dir(p)
}

/// Unified `--serve` entrypoint for `Amazon-FMR/Ergo` (TP=1 solo or TP=2/3/4/6/8 cluster head).
pub fn run_serve(args: &[String], model_path: &str) -> Result<()> {
    let model_dir = Path::new(model_path);
    let cfg = ErgoConfig::from_dir(model_dir)?;
    let opts = ErgoOptions::from_args(args)?;
    let _ = stage_cache::set_mode(&opts.stage_cache)?;
    let _ = crate::kelly_sched::set_from_args(args);

    let world = crate::opt_or_arg(args, "--tp")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let host = crate::arg_value(args, "--host").unwrap_or("0.0.0.0");
    let port: u16 = crate::arg_value(args, "--port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let bind_addr = format!("{host}:{port}");
    let max_waiting: usize = crate::opt_or_arg(args, "--max-waiting")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let think_budget: Option<usize> = crate::opt_or_arg(args, "--think-budget")
        .and_then(|s| s.parse().ok());

    let gen_defaults = cfg.load_gen_defaults(model_dir);
    let tok = if model_dir.join("tokenizer.json").exists() {
        Arc::new(ErgoTokenizer::from_dir(model_dir)?)
    } else {
        Arc::new(ErgoTokenizer::synthetic(cfg.vocab_size))
    };

    let model_name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "Amazon-FMR/Ergo".to_string());

    if world >= 2 {
        let head = boot_head(args, model_dir, world, &opts)?;
        log_startup_banner(&cfg, &opts, head.engine.model.pack_kind, head.dspark_cfg.as_ref(), 0, world, Some(&bind_addr));
        let worker = ErgoServeWorker::spawn(head.engine, head.spec, head.streams, tok, model_name, max_waiting);
        serve_http(
            worker,
            &bind_addr,
            gen_defaults.temperature,
            gen_defaults.top_p,
            gen_defaults.max_new_tokens.min(opts.max_seq_len),
            think_budget,
        )
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let rank = ErgoRank::new(0, 1, &cfg, opts.moe_layout)?;
        let model = ErgoModelDev::load(&dev, model_dir, &cfg, &rank, &opts)?;
        let (dspark_gpu, dspark_cfg, tap_layers) = match opts.draft_path {
            Some(ref dd) if dd.is_dir() => {
                let dc = ErgoDsparkConfig::from_dir(dd)?;
                let drk = ErgoDsparkRank::new(0, 1, &dc)?;
                let ddev = ErgoDsparkDev::load(&dev, dd, &drk, opts.draft_dtype)?;
                let taps = dc.target_layer_ids.clone();
                let dgpu = ErgoDsparkGpu::new(&dev, ddev, opts.max_lanes, opts.max_seq_len)?;
                (Some(dgpu), Some(dc), taps)
            }
            _ => (None, None, ERGO_DSPARK_DEFAULT_TAPS.to_vec()),
        };
        let xport = ErgoXport::solo(cfg.hidden_size);
        let engine = ErgoGpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
        let spec = ErgoSpecController::new(dspark_gpu, opts.suffix_draft);
        log_startup_banner(&cfg, &opts, engine.model.pack_kind, dspark_cfg.as_ref(), 0, 1, Some(&bind_addr));
        let worker = ErgoServeWorker::spawn(engine, spec, Vec::new(), tok, model_name, max_waiting);
        serve_http(
            worker,
            &bind_addr,
            gen_defaults.temperature,
            gen_defaults.top_p,
            gen_defaults.max_new_tokens.min(opts.max_seq_len),
            think_budget,
        )
    }
}

/// `--ergo-gen-synth <out_dir> [draft_out_dir]` — write production-geometry (`HD=128`,
/// all-6-worlds `TP ∈ {1,2,3,4,6,8}`) deterministic synthetic Ergo + DSpark safetensors
/// checkpoints for CPU/GPU verification without downloading 626 GB.
pub fn cmd_gen_synth(out_dir: &Path, draft_dir: Option<&Path>) -> Result<()> {
    let cfg = ErgoConfig::synth_gpu();
    write_synthetic_ergo(out_dir, &cfg, 0xE260_2026_0001)?;
    crate::rprintln!(
        "[ergo-gen-synth] wrote synth Ergo ({} tensors, {}L, H={}, {}Q/{}KV HD={}, E={}) -> {}",
        cfg.expected_tensor_count(),
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.num_experts,
        out_dir.display()
    );
    if let Some(dd) = draft_dir {
        let dcfg = ErgoDsparkConfig::synth_gpu();
        write_synthetic_ergo_dspark(dd, &dcfg, 0xE260_D5A2_0001)?;
        crate::rprintln!(
            "[ergo-gen-synth] wrote synth Ergo-DSpark ({} tensors, {}L, HD={}, block={}) -> {}",
            dcfg.expected_tensor_count(),
            dcfg.num_hidden_layers,
            dcfg.head_dim,
            dcfg.block_size,
            dd.display()
        );
    }
    Ok(())
}

/// `--ergo-slice-pack <src_dir> <dst_dir> [n_layers=4]` — build an N-layer bring-up slice pack.
pub fn cmd_slice_pack(src_dir: &Path, dst_dir: &Path, n_layers: usize) -> Result<()> {
    crate::rprintln!(
        "[ergo-slice-pack] slicing {} -> {} ({n_layers} layers)...",
        src_dir.display(),
        dst_dir.display()
    );
    build_ergo_slice(src_dir, dst_dir, n_layers)?;
    crate::rprintln!("[ergo-slice-pack] DONE -> {}", dst_dir.display());
    Ok(())
}

/// `--probe-ergo-cpu <model_dir> [draft_dir]` — CPU-only FP32 reference oracle verification (0 GPU!).
pub fn cmd_probe_cpu(model_dir: &Path, draft_dir: Option<&Path>) -> Result<()> {
    let model = ErgoCpuModel::load(model_dir)?;
    let (tot, act) = model.cfg.param_counts();
    crate::rprintln!(
        "[probe-ergo-cpu] loaded {}L Ergo ({} total / {} active params, {} tensors verified)",
        model.cfg.num_hidden_layers,
        tot,
        act,
        model.cfg.expected_tensor_count()
    );

    let prompt = [2u32, 10, 20, 30];
    let taps_cfg: Vec<usize> = (0..model.cfg.num_hidden_layers.min(4)).collect();
    let (mut kv, outs) = model.forward_sequence(&prompt, &taps_cfg)?;
    let last = outs.last().unwrap();
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in last.logits.iter().enumerate() {
        if v > best_v { best_v = v; best_i = i; }
    }
    crate::rprintln!(
        "[probe-ergo-cpu] prompt {:?} -> top1 token={} logit={:.5} (taps={})",
        prompt, best_i, best_v, last.taps.len()
    );

    if let Some(dd) = draft_dir {
        let dspark = ErgoDsparkCpuModel::load(dd)?;
        let mut dkv = CpuDsparkKv::new(dspark.cfg.num_hidden_layers);
        for out in &outs {
            let flat: Vec<f32> = out.taps.iter().flat_map(|v| v.iter().copied()).collect();
            dspark.commit_context_step(&flat, &mut dkv)?;
        }
        let rd = dspark.draft_round(best_i as u32, &dkv, &model, 64, 0.35)?;
        let mut target_logits = Vec::with_capacity(rd.draft_tokens.len() + 1);
        target_logits.push(last.logits.clone());
        for &dt in &rd.draft_tokens {
            let step = model.forward_token(dt, &mut kv, &[])?;
            target_logits.push(step.logits);
        }
        let (emitted, n_acc) = exact_rejection_sample(
            &rd.draft_tokens,
            &rd.draft_logits,
            &target_logits,
            0.0,
            42,
            prompt.len(),
        );
        crate::rprintln!(
            "[probe-ergo-cpu] Ergo-DSpark round: drafts={:?} confs={:?} keep={} accepted={}/{} emitted={:?}",
            rd.draft_tokens, rd.confidences, rd.keep_len, n_acc, rd.draft_tokens.len(), emitted
        );
    }
    Ok(())
}

/// Compute `(max_abs_err, cosine_sim, top1_match, top5_overlap)` between two FP32 logit vectors.
pub fn logit_parity_stats(a: &[f32], b: &[f32]) -> (f32, f64, bool, usize) {
    let n = a.len().min(b.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let d = (a[i] - b[i]).abs();
        if d > max_abs {
            max_abs = d;
        }
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    let topk = |v: &[f32], k: usize| -> Vec<usize> {
        let mut idx: Vec<(usize, f32)> = v.iter().copied().enumerate().collect();
        idx.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        idx.truncate(k);
        idx.into_iter().map(|(i, _)| i).collect()
    };
    let ta = topk(&a[..n], 5);
    let tb = topk(&b[..n], 5);
    let top1 = !ta.is_empty() && !tb.is_empty() && ta[0] == tb[0];
    let top5 = ta.iter().filter(|id| tb.contains(id)).count();
    (max_abs, cos, top1, top5)
}

/// `--probe-ergo-gpu --model-dir <DIR> [--draft-dir <D> | --ergo-draft <D>] [--tp 1|2|3|4|6|8]`
/// GPU parity + M=1 vs M=9 batch-invariance + A/B timing probe (works for synthetic checkpoints,
/// 4L slices, and full 1.1T TP=6/TP=8 clusters!).
pub fn cmd_probe_gpu(args: &[String], model_dir: &Path, draft_dir_arg: Option<&Path>) -> Result<()> {
    let cfg = ErgoConfig::from_dir(model_dir)?;
    let mut opts = ErgoOptions::from_args(args)?;
    if opts.draft_path.is_none() {
        opts.draft_path = draft_dir_arg.map(|p| p.to_path_buf());
    }
    opts.max_lanes = opts.max_lanes.max(2);
    let _ = stage_cache::set_mode(&opts.stage_cache)?;

    let world = crate::opt_or_arg(args, "--tp")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);

    let (mut engine, spec, mut peers, dspark_cfg) = if world >= 2 {
        let head = boot_head(args, model_dir, world, &opts)?;
        (head.engine, head.spec, head.streams, head.dspark_cfg)
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let rank = ErgoRank::new(0, 1, &cfg, opts.moe_layout)?;
        let model = ErgoModelDev::load(&dev, model_dir, &cfg, &rank, &opts)?;
        let (dspark_gpu, dc, tap_layers) = match opts.draft_path {
            Some(ref dd) if dd.is_dir() => {
                let dc = ErgoDsparkConfig::from_dir(dd)?;
                let drk = ErgoDsparkRank::new(0, 1, &dc)?;
                let ddev = ErgoDsparkDev::load(&dev, dd, &drk, opts.draft_dtype)?;
                let taps = dc.target_layer_ids.clone();
                let dgpu = ErgoDsparkGpu::new(&dev, ddev, opts.max_lanes, opts.max_seq_len)?;
                (Some(dgpu), Some(dc), taps)
            }
            _ => (None, None, ERGO_DSPARK_DEFAULT_TAPS.to_vec()),
        };
        let xport = ErgoXport::solo(cfg.hidden_size);
        let engine = ErgoGpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
        let spec = ErgoSpecController::new(dspark_gpu, opts.suffix_draft);
        (engine, spec, Vec::new(), dc)
    };

    log_startup_banner(&cfg, &opts, engine.model.pack_kind, dspark_cfg.as_ref(), 0, world, None);

    let real_tok = if model_dir.join("tokenizer.json").exists() {
        Some(ErgoTokenizer::from_dir(model_dir)?)
    } else {
        None
    };
    let prompt: Vec<i32> = if let Some(ref tok) = real_tok {
        let msgs = vec![super::chat::ErgoChatMessage {
            role: "user".into(),
            content: "Write a concise binary search function in Rust and explain its time complexity.".into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }];
        let rendered = super::chat::render_chat_prompt(tok, &msgs, &[], true, true)?;
        rendered.token_ids.into_iter().map(|t| t as i32).collect()
    } else {
        vec![2, 10, 20, 30]
    };
    let p_len = prompt.len();
    let capture_taps = spec.dspark.is_some();

    // 1. Prefill `prompt[..p_len-1]` into lane 0 & lane 1 (committing DSpark context KV!),
    // then decode `prompt[p_len-1]` at `pos = p_len - 1` on lane 0 (M=1).
    for lane in [0usize, 1usize] {
        let pf = prompt[..p_len - 1].to_vec();
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::PrefillChunk { tokens: pf.clone(), start_pos: 0, lane_id: lane })?;
        }
        engine.forward_prefill_chunk_with_dspark(&pf, 0, lane, spec.dspark.as_ref())?;
    }

    // M=1 on lane 0 at pos = p_len - 1
    let last_pos = (p_len - 1) as i32;
    let m1_ids = vec![prompt[p_len - 1]];
    let m1_pos = vec![last_pos];
    let m1_lanes = vec![0i32];
    if !peers.is_empty() {
        broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
            tokens: m1_ids.clone(),
            positions: m1_pos.clone(),
            lanes: m1_lanes.clone(),
            capture_taps,
            inv_temp: 0.0,
            kv_positions: Vec::new(),
            tree_mask: Vec::new(),
            prev_commit_m: 0,
            hist_lane: 0,
            hist_bump: Vec::new(),
        })?;
    }
    let vp1 = engine.forward_decode(&m1_ids, &m1_pos, &m1_lanes, capture_taps, 0.0)?;
    if let Some(ref dspark) = spec.dspark {
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DsparkCommit { m: 1 })?;
        }
        dspark.commit_taps_async(
            engine.k,
            &engine.xport,
            crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
            crate::ergo::gpu::dp(&engine.scratch.row_pos),
            crate::ergo::gpu::dp(&engine.scratch.row_lane),
            1,
            engine.opts.dspark_overlap,
        )?;
    }
    if !peers.is_empty() {
        broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
    }
    let logits_m1 = engine.gather_full_logits_row(0)?;

    // Optional CPU FP32 oracle comparison on small / bring-up models
    if cfg.num_hidden_layers <= 8 && cfg.hidden_size <= 2048 {
        let cpu = ErgoCpuModel::load(model_dir)?;
        let p_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
        let (_, cpu_outs) = cpu.forward_sequence(&p_u32, &[])?;
        let (max_err, cos, top1, top5) = logit_parity_stats(&logits_m1, &cpu_outs.last().unwrap().logits);
        crate::rprintln!(
            "[probe-ergo-gpu] CPU FP32 oracle parity (dense={}, head={}, kv={}, layout={}): max_abs={:.5} cos={:.6} top1={} top5={}/5",
            opts.dense_dtype.as_str(),
            opts.resolved_head_dtype().as_str(),
            opts.kv_dtype.as_str(),
            opts.moe_layout.as_str(),
            max_err,
            cos,
            top1,
            top5
        );
    }

    // 2. M=9 verify batch-invariance on lane 1 at pos = last_pos..last_pos+9 (compare row 0 against M=1!)
    {
        let m1_l1_lanes = vec![1i32];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: m1_ids.clone(),
                positions: m1_pos.clone(),
                lanes: m1_l1_lanes.clone(),
                capture_taps: false,
                inv_temp: 0.0,
                kv_positions: Vec::new(),
                tree_mask: Vec::new(),
                prev_commit_m: 0,
                hist_lane: 1,
                hist_bump: Vec::new(),
            })?;
        }
        let _ = engine.forward_decode(&m1_ids, &m1_pos, &m1_l1_lanes, false, 0.0)?;
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
        }
        let logits_m1_l1 = engine.gather_full_logits_row(0)?;
        let (l_err, l_cos, l_t1, _) = logit_parity_stats(&logits_m1, &logits_m1_l1);
        crate::rprintln!(
            "[probe-ergo-gpu] lane-0 vs lane-1 M=1 parity: max_abs={:.5} cos={:.6} top1={}",
            l_err, l_cos, l_t1
        );
    }
    let m9_ids: Vec<i32> = vec![prompt[p_len - 1], 11, 12, 13, 14, 15, 16, 17, 18];
    let m9_pos: Vec<i32> = (last_pos..last_pos + 9).collect();
    let m9_lanes = vec![1i32; 9];
    if !peers.is_empty() {
        broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
            tokens: m9_ids.clone(),
            positions: m9_pos.clone(),
            lanes: m9_lanes.clone(),
            capture_taps,
            inv_temp: 0.0,
            kv_positions: Vec::new(),
            tree_mask: Vec::new(),
            prev_commit_m: 0,
            hist_lane: 1,
            hist_bump: Vec::new(),
        })?;
    }
    let vp9 = engine.forward_decode(&m9_ids, &m9_pos, &m9_lanes, capture_taps, 0.0)?;
    if !peers.is_empty() {
        broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
    }
    let logits_m9_row0 = engine.gather_full_logits_row(0)?;
    let (bi_err, bi_cos, bi_top1, bi_top5) = logit_parity_stats(&logits_m1, &logits_m9_row0);
    crate::rprintln!(
        "[probe-ergo-gpu] M=1 vs M=9 verify row-0 batch invariance: max_abs={:.5} cos={:.6} top1={} (m1={}, m9={}) top5={}/5",
        bi_err,
        bi_cos,
        bi_top1,
        vp1[0][1].to_bits(),
        vp9[0][1].to_bits(),
        bi_top5
    );

    // 2a. M=16 SpecTr tree verify batch-invariance on lane 1 (compare row 0 against M=1!)
    if engine.model.cfg.gqa_group() == 8 && engine.model.rank.q_nh == engine.model.rank.kv_nh * 8 {
        let m16_ids: Vec<i32> = (0..16).map(|i| if i == 0 { prompt[p_len - 1] } else { 10 + i }).collect();
        let mut m16_pos = Vec::with_capacity(16);
        let mut m16_kvp = Vec::with_capacity(16);
        let mut m16_msk = Vec::with_capacity(16);
        m16_pos.push(last_pos);
        m16_kvp.push(last_pos);
        m16_msk.push(1u16);
        for i in 0..8 {
            let r = 1 + i;
            m16_pos.push(last_pos + 1 + i as i32);
            m16_kvp.push(last_pos + r as i32);
            m16_msk.push(((1u32 << (r + 1)) - 1) as u16);
        }
        for j in 0..7 {
            let r = 9 + j;
            m16_pos.push(last_pos + 1 + j as i32);
            m16_kvp.push(last_pos + r as i32);
            m16_msk.push(1u16 | ((((1u32 << (j + 1)) - 1) << 9) as u16));
        }
        let m16_lanes = vec![1i32; 16];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: m16_ids.clone(),
                positions: m16_pos.clone(),
                lanes: m16_lanes.clone(),
                capture_taps: false,
                inv_temp: 0.0,
                kv_positions: m16_kvp.clone(),
                tree_mask: m16_msk.clone(),
                prev_commit_m: 0,
                hist_lane: 1,
                hist_bump: Vec::new(),
            })?;
        }
        let vp16 = engine.forward_decode_tree(&m16_ids, &m16_pos, &m16_kvp, &m16_lanes, &m16_msk, false, 0.0)?;
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
        }
        let logits_m16_row0 = engine.gather_full_logits_row(0)?;
        let (t_err, t_cos, t_top1, t_top5) = logit_parity_stats(&logits_m1, &logits_m16_row0);
        crate::rprintln!(
            "[probe-ergo-gpu] M=1 vs M=16 SpecTr tree row-0 invariance: max_abs={:.5} cos={:.6} top1={} (m1={}, m16={}) top5={}/5",
            t_err,
            t_cos,
            t_top1,
            vp1[0][1].to_bits(),
            vp16[0][1].to_bits(),
            t_top5
        );

        // Gate 3: M=1 vs fixed-budget 3-branch Tree(M=7 = 1 + 3 + 2 + 1) row-0 invariance!
        let m7_ids: Vec<i32> = vec![prompt[p_len - 1], 21, 22, 23, 31, 32, 41];
        let m7_pos: Vec<i32> = vec![
            last_pos,
            last_pos + 1, last_pos + 2, last_pos + 3,
            last_pos + 1, last_pos + 2,
            last_pos + 1,
        ];
        let m7_kvp: Vec<i32> = (0..7).map(|r| last_pos + r).collect();
        let m7_msk: Vec<u16> = vec![
            0b000_0001,
            0b000_0011, 0b000_0111, 0b000_1111,
            0b001_0001, 0b011_0001,
            0b100_0001,
        ];
        let m7_lanes = vec![1i32; 7];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: m7_ids.clone(),
                positions: m7_pos.clone(),
                lanes: m7_lanes.clone(),
                capture_taps: false,
                inv_temp: 0.0,
                kv_positions: m7_kvp.clone(),
                tree_mask: m7_msk.clone(),
                prev_commit_m: 0,
                hist_lane: 1,
                hist_bump: Vec::new(),
            })?;
        }
        let vp7 = engine.forward_decode_tree(&m7_ids, &m7_pos, &m7_kvp, &m7_lanes, &m7_msk, false, 0.0)?;
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
        }
        let logits_m7_row0 = engine.gather_full_logits_row(0)?;
        let (t7_err, t7_cos, t7_top1, t7_top5) = logit_parity_stats(&logits_m1, &logits_m7_row0);
        crate::rprintln!(
            "[probe-ergo-gpu] M=1 vs Tree(M=7, 3-branch) row-0 invariance: max_abs={:.5} cos={:.6} top1={} (m1={}, m7={}) top5={}/5",
            t7_err,
            t7_cos,
            t7_top1,
            vp1[0][1].to_bits(),
            vp7[0][1].to_bits(),
            t7_top5
        );
    }

    // 2b. Lever 1 VP-TopS bit-exactness verification on lane 1 (T=0.80, top_p=0.95, rep=1.05)!
    {
        let samp_chk = ErgoSamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.05,
            ..Default::default()
        };
        let p_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::HistReset { lane_id: 1, tokens: p_u32.clone() })?;
        }
        engine.hist_reset_lane(1)?;
        engine.hist_bump_lane(1, &p_u32)?;
        let pen = samp_chk.decode_penalties();
        let inv_t = 1.0 / samp_chk.temperature;
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStepVpTopS {
                tokens: m9_ids.clone(),
                positions: m9_pos.clone(),
                lanes: m9_lanes.clone(),
                capture_taps: false,
                inv_temp: inv_t,
                penalties: pen,
                kv_positions: Vec::new(),
                tree_mask: Vec::new(),
                prev_commit_m: 0,
                hist_lane: 1,
                hist_bump: Vec::new(),
            })?;
        }
        let vp_rows = engine.forward_decode_vp_top_s(&m9_ids, &m9_pos, &m9_lanes, false, inv_t, pen)?;
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
        }
        let mut gpu_pen_logits = engine.gather_full_logits_row(0)?;
        let (ref_probs, _) = build_sampling_probs(&mut gpu_pen_logits, &std::collections::HashMap::new(), &samp_chk.without_penalties());
        let vp_cert = build_vp_top_s_probs(&vp_rows[0], &samp_chk);
        let (certified, max_p_diff, exact_len) = match vp_cert {
            Some((vp_probs, _)) => {
                let mut md = 0.0f32;
                let exact_l = vp_probs.len() == ref_probs.len();
                for (&(id_a, pa), &(id_b, pb)) in vp_probs.iter().zip(ref_probs.iter()) {
                    md = md.max(if id_a == id_b { (pa - pb).abs() } else { 1.0 });
                }
                (true, md, exact_l)
            }
            None => (false, 0.0, false),
        };
        crate::rprintln!(
            "[probe-ergo-gpu] Lever-1 VP-TopS parity (T=0.80, top_p=0.95, rep=1.05): certified={} exact_support={} max_prob_diff={:.2e} (support={})",
            certified,
            exact_len,
            max_p_diff,
            ref_probs.len()
        );
    }

    // 3. Timed decode (M=1, 16 steps) & verify (M=9, 8 steps) benchmark with CUDA graphs warm
    let mut cur_tok = vp1[0][1].to_bits() as i32;
    let mut cur_pos = p_len as i32;
    let mut gen_ids: Vec<u32> = vec![cur_tok as u32];
    for _ in 0..2 {
        let ids = vec![cur_tok];
        let pos = vec![cur_pos];
        let ln = vec![0i32];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: ids.clone(),
                positions: pos.clone(),
                lanes: ln.clone(),
                capture_taps,
                inv_temp: 0.0,
                kv_positions: Vec::new(),
                tree_mask: Vec::new(),
                prev_commit_m: 0,
                hist_lane: 0,
                hist_bump: Vec::new(),
            })?;
        }
        let vp = engine.forward_decode(&ids, &pos, &ln, capture_taps, 0.0)?;
        if let Some(ref dspark) = spec.dspark {
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DsparkCommit { m: 1 })?;
            }
            dspark.commit_taps_async(
                engine.k,
                &engine.xport,
                crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                crate::ergo::gpu::dp(&engine.scratch.row_pos),
                crate::ergo::gpu::dp(&engine.scratch.row_lane),
                1,
                engine.opts.dspark_overlap,
            )?;
        }
        cur_tok = vp[0][1].to_bits() as i32;
        gen_ids.push(cur_tok as u32);
        cur_pos += 1;
    }
    let n_dec = 16usize;
    let t_dec0 = Instant::now();
    for _ in 0..n_dec {
        let ids = vec![cur_tok];
        let pos = vec![cur_pos];
        let ln = vec![0i32];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: ids.clone(),
                positions: pos.clone(),
                lanes: ln.clone(),
                capture_taps,
                inv_temp: 0.0,
                kv_positions: Vec::new(),
                tree_mask: Vec::new(),
                prev_commit_m: 0,
                hist_lane: 0,
                hist_bump: Vec::new(),
            })?;
        }
        let vp = engine.forward_decode(&ids, &pos, &ln, capture_taps, 0.0)?;
        if let Some(ref dspark) = spec.dspark {
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DsparkCommit { m: 1 })?;
            }
            dspark.commit_taps_async(
                engine.k,
                &engine.xport,
                crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                crate::ergo::gpu::dp(&engine.scratch.row_pos),
                crate::ergo::gpu::dp(&engine.scratch.row_lane),
                1,
                engine.opts.dspark_overlap,
            )?;
        }
        cur_tok = vp[0][1].to_bits() as i32;
        gen_ids.push(cur_tok as u32);
        cur_pos += 1;
    }
    let dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0 / (n_dec as f64);

    let n_ver = 8usize;
    let t_ver0 = Instant::now();
    for s in 0..n_ver {
        let base_p = last_pos + 9 + (s as i32) * 9;
        let ids = vec![cur_tok, 11, 12, 13, 14, 15, 16, 17, 18];
        let pos: Vec<i32> = (base_p..base_p + 9).collect();
        let ln = vec![1i32; 9];
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                tokens: ids.clone(),
                positions: pos.clone(),
                lanes: ln.clone(),
                capture_taps,
                inv_temp: 0.0,
                kv_positions: Vec::new(),
                tree_mask: Vec::new(),
                prev_commit_m: 0,
                hist_lane: 1,
                hist_bump: Vec::new(),
            })?;
        }
        let _ = engine.forward_decode(&ids, &pos, &ln, capture_taps, 0.0)?;
    }
    let ver_ms = t_ver0.elapsed().as_secs_f64() * 1000.0 / (n_ver as f64);

    // 3b. Timed 512-token wide prefill throughput on lane 1 (tests TFQ5 FP8/FP16 & MXFP4 wide prefill!)
    let pf_len = 512usize.min(opts.max_seq_len.saturating_sub(32));
    let pf_toks: Vec<i32> = (0..pf_len).map(|i| prompt[i % p_len]).collect();
    let t_pf0 = Instant::now();
    if !peers.is_empty() {
        broadcast_tp_op(&mut peers, &ErgoTpOp::PrefillChunk {
            tokens: pf_toks.clone(),
            start_pos: 0,
            lane_id: 1,
        })?;
    }
    engine.forward_prefill_chunk_with_dspark(&pf_toks, 0, 1, spec.dspark.as_ref())?;
    let pf_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
    let pf_tps = (pf_len as f64) * 1000.0 / pf_ms.max(1e-6);

    crate::rprintln!(
        "[probe-ergo-gpu] TIMING (TP={} pack={} layout={} ep_mir={} tfq5_pf={} dense={} head={} kv={}): M=1 decode={:.2} ms/tok ({:.2} tok/s), M=9 verify={:.2} ms/step, prefill({})={:.1} ms ({:.1} tok/s)",
        world,
        engine.model.pack_kind.as_str(),
        opts.moe_layout.as_str(),
        opts.ep_mirror,
        opts.tfq5_prefill.as_str(),
        opts.dense_dtype.as_str(),
        opts.resolved_head_dtype().as_str(),
        opts.kv_dtype.as_str(),
        dec_ms,
        1000.0 / dec_ms.max(1e-6),
        ver_ms,
        pf_len,
        pf_ms,
        pf_tps
    );

    // 4. Optional Ergo-DSpark CUDA-Graphed draft + verify benchmark (Greedy + Lever 1 VP-TopS Sampled!)
    if let Some(ref dspark) = spec.dspark {
        let mut d_pos = cur_pos as usize;
        let mut d_tok = cur_tok as u32;
        let mut total_draft_ms = 0.0f64;
        let mut total_ver_ms = 0.0f64;
        let mut total_acc = 0usize;
        let mut total_emitted = 0usize;
        let mut g_br_wins = [0usize; 3];
        let rounds = if real_tok.is_some() { 8usize } else { 4usize };
        let mut pending_commit_m = 0usize;

        for r in 0..rounds {
            let td = Instant::now();
            let c_now = std::mem::take(&mut pending_commit_m);
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DsparkDraft {
                    lane_id: 0,
                    anchor_tok: d_tok,
                    ctx_len: d_pos,
                    penalties: ErgoDecodePenalties::NEUTRAL,
                    prev_commit_m: c_now,
                    hist_bump: Vec::new(),
                })?;
            }
            if c_now > 0 {
                dspark.commit_taps_async(
                    engine.k,
                    &engine.xport,
                    crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                    crate::ergo::gpu::dp(&engine.scratch.row_pos),
                    crate::ergo::gpu::dp(&engine.scratch.row_lane),
                    c_now,
                    engine.opts.dspark_overlap,
                )?;
            }
            let prop = dspark.draft_block_with_sampling(
                engine.k,
                &engine.model,
                &engine.xport,
                0,
                d_tok,
                d_pos,
                &engine.opts,
                None,
                ErgoDecodePenalties::NEUTRAL,
                crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                0,
                Some(&mut engine.graphs),
            )?;
            let dt_ms = td.elapsed().as_secs_f64() * 1000.0;
            if r > 0 || rounds == 1 {
                total_draft_ms += dt_ms;
            }

            let (vids, vpos, vkvp, vmsk, vln, use_tree, b_start, c_start) =
                build_verify_tree_batch(d_tok, d_pos, 0, &prop, engine.opts.max_seq_len);
            let tv = Instant::now();
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStep {
                    tokens: vids.clone(),
                    positions: vpos.clone(),
                    lanes: vln.clone(),
                    capture_taps: true,
                    inv_temp: 0.0,
                    kv_positions: vkvp.clone(),
                    tree_mask: vmsk.clone(),
                    prev_commit_m: 0,
                    hist_lane: 0,
                    hist_bump: Vec::new(),
                })?;
            }
            let vp = if use_tree {
                engine.forward_decode_tree(&vids, &vpos, &vkvp, &vln, &vmsk, true, 0.0)?
            } else {
                engine.forward_decode(&vids, &vpos, &vln, true, 0.0)?
            };

            let mut win_br = 0usize;
            let mut step_toks = Vec::with_capacity(10);
            let n_acc = if use_tree {
                let bb = prop.branch_b.as_ref().unwrap();
                let bc = prop.branch_c.as_ref();
                let t0 = vp[0][1].to_bits();
                if t0 == prop.tokens[0] {
                    win_br = 0;
                    step_toks.push(t0);
                    let mut acc = 1usize;
                    for i in 1..prop.tokens.len() {
                        let tp = vp[i][1].to_bits();
                        step_toks.push(tp);
                        if tp == prop.tokens[i] { acc += 1; } else { break; }
                    }
                    if acc == prop.tokens.len() {
                        step_toks.push(vp[prop.tokens.len()][1].to_bits());
                    }
                    acc
                } else if t0 == bb.tokens[0] {
                    win_br = 1;
                    step_toks.push(t0);
                    let mut acc = 1usize;
                    for j in 1..bb.tokens.len() {
                        let tp = vp[b_start + j - 1][1].to_bits();
                        step_toks.push(tp);
                        if tp == bb.tokens[j] { acc += 1; } else { break; }
                    }
                    if acc == bb.tokens.len() {
                        step_toks.push(vp[b_start + bb.tokens.len() - 1][1].to_bits());
                    }
                    acc
                } else if let Some(c_br) = bc.filter(|c| !c.tokens.is_empty() && t0 == c.tokens[0]) {
                    win_br = 2;
                    step_toks.push(t0);
                    let mut acc = 1usize;
                    for j in 1..c_br.tokens.len() {
                        let tp = vp[c_start + j - 1][1].to_bits();
                        step_toks.push(tp);
                        if tp == c_br.tokens[j] { acc += 1; } else { break; }
                    }
                    if acc == c_br.tokens.len() {
                        step_toks.push(vp[c_start + c_br.tokens.len() - 1][1].to_bits());
                    }
                    acc
                } else {
                    step_toks.push(t0);
                    0usize
                }
            } else if !prop.tokens.is_empty() {
                let mut acc = 0usize;
                for (i, &dt) in prop.tokens.iter().enumerate() {
                    let pick = vp[i][1].to_bits();
                    step_toks.push(pick);
                    if pick == dt { acc += 1; } else { break; }
                }
                if acc == prop.tokens.len() {
                    step_toks.push(vp[prop.tokens.len()][1].to_bits());
                }
                acc
            } else {
                step_toks.push(vp[0][1].to_bits());
                0usize
            };

            if (win_br == 1 || win_br == 2) && step_toks.len() > 1 {
                let n_reloc = step_toks.len() - 1;
                let reloc_start = if win_br == 1 { b_start } else { c_start };
                if !peers.is_empty() {
                    broadcast_tp_op(&mut peers, &ErgoTpOp::RelocateBranchB {
                        lane_id: 0,
                        cur_pos: d_pos,
                        b_start: reloc_start,
                        count: n_reloc,
                        relocate_taps: true,
                    })?;
                }
                engine.relocate_branch_b(0, d_pos, reloc_start, n_reloc, true)?;
            }
            let vt_ms = tv.elapsed().as_secs_f64() * 1000.0;
            if r > 0 || rounds == 1 {
                total_ver_ms += vt_ms;
            }
            if n_acc > 0 {
                g_br_wins[win_br] += 1;
            }
            let emitted = step_toks.len();
            gen_ids.extend_from_slice(&step_toks);
            pending_commit_m = emitted;
            d_pos += emitted;
            d_tok = *step_toks.last().unwrap();
            if r > 0 || rounds == 1 {
                total_acc += n_acc;
                total_emitted += emitted;
            }
        }
        let timed_rounds = if rounds > 1 { rounds - 1 } else { 1 };
        let avg_d = total_draft_ms / timed_rounds as f64;
        let avg_v = total_ver_ms / timed_rounds as f64;
        let net_tps = (total_emitted as f64) * 1000.0 / (total_draft_ms + total_ver_ms).max(1e-6);
        crate::rprintln!(
            "[probe-ergo-gpu] DSPARK GREEDY (dtype={}, head={}, top_s={}, tau={:.2}, spectr={}, budget={}, graphed): draft={:.2} ms, verify={:.2} ms, mean_emitted={:.2}/round (acc={:.2}, br={}/{}/{}), net={:.2} tok/s",
            opts.draft_dtype.as_str(),
            opts.draft_head_dtype.as_str(),
            opts.markov_top_s,
            opts.draft_conf_tau,
            if opts.spectr { "on" } else { "off" },
            opts.tree_budget,
            avg_d,
            avg_v,
            total_emitted as f64 / timed_rounds as f64,
            total_acc as f64 / timed_rounds as f64,
            g_br_wins[0],
            g_br_wins[1],
            g_br_wins[2],
            net_tps
        );

        // 5. Lever 1 + Lever 2 Sampled (`T=0.80, top_p=0.95, rep=1.05`) VP-TopS lossless DSpark benchmark!
        let samp = ErgoSamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 2026,
            ..Default::default()
        };
        let pen = samp.decode_penalties();
        let mut init_hist_toks: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
        init_hist_toks.extend_from_slice(&gen_ids);
        if !peers.is_empty() {
            broadcast_tp_op(&mut peers, &ErgoTpOp::HistReset { lane_id: 0, tokens: init_hist_toks.clone() })?;
        }
        engine.hist_reset_lane(0)?;
        engine.hist_bump_lane(0, &init_hist_toks)?;

        let mut s_draft_ms = 0.0f64;
        let mut s_ver_ms = 0.0f64;
        let mut s_acc = 0usize;
        let mut s_emitted = 0usize;
        let mut s_br_wins = [0usize; 3];
        let mut pending_bump: Vec<u32> = Vec::new();
        for r in 0..rounds {
            let scfg = ErgoDraftSampleCfg {
                temperature: samp.temperature,
                top_p: samp.top_p,
                top_k: samp.top_k,
                min_p: samp.min_p,
                seed: samp.seed,
                step_idx: s_emitted,
            };
            let c_now = std::mem::take(&mut pending_commit_m);
            let b_now = std::mem::take(&mut pending_bump);
            let td = Instant::now();
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DsparkDraftSampled {
                    lane_id: 0,
                    anchor_tok: d_tok,
                    ctx_len: d_pos,
                    sample: scfg,
                    penalties: pen,
                    prev_commit_m: c_now,
                    hist_bump: b_now.clone(),
                })?;
            }
            if c_now > 0 {
                dspark.commit_taps_async(
                    engine.k,
                    &engine.xport,
                    crate::ergo::gpu::dp(&engine.scratch.dspark_taps),
                    crate::ergo::gpu::dp(&engine.scratch.row_pos),
                    crate::ergo::gpu::dp(&engine.scratch.row_lane),
                    c_now,
                    engine.opts.dspark_overlap,
                )?;
            }
            if !b_now.is_empty() {
                engine.hist_bump_lane(0, &b_now)?;
            }
            let full_hist_ptr = engine.scratch.full_hist_lane_ptr(0, engine.model.cfg.vocab_size);
            let prop = dspark.draft_block_with_sampling(
                engine.k,
                &engine.model,
                &engine.xport,
                0,
                d_tok,
                d_pos,
                &engine.opts,
                Some(scfg),
                pen,
                crate::ergo::gpu::dp(&engine.scratch.lane_hist),
                full_hist_ptr,
                Some(&mut engine.graphs),
            )?;
            s_draft_ms += td.elapsed().as_secs_f64() * 1000.0;

            let (vids, vpos, vkvp, vmsk, vln, use_tree, b_start, c_start) =
                build_verify_tree_batch(d_tok, d_pos, 0, &prop, engine.opts.max_seq_len);
            let inv_t = 1.0 / samp.temperature;
            let tv = Instant::now();
            if !peers.is_empty() {
                broadcast_tp_op(&mut peers, &ErgoTpOp::DecodeStepVpTopS {
                    tokens: vids.clone(),
                    positions: vpos.clone(),
                    lanes: vln.clone(),
                    capture_taps: true,
                    inv_temp: inv_t,
                    penalties: pen,
                    kv_positions: vkvp.clone(),
                    tree_mask: vmsk.clone(),
                    prev_commit_m: 0,
                    hist_lane: 0,
                    hist_bump: Vec::new(),
                })?;
            }
            let (em, n_acc, win_br) = if use_tree {
                let vp_rows = engine.forward_decode_tree_vp_top_s(&vids, &vpos, &vkvp, &vln, &vmsk, true, inv_t, pen)?;
                spectr_verify_vp_top_s(
                    &prop.tokens,
                    &prop.sparse_probs,
                    prop.branch_b.as_ref(),
                    prop.branch_c.as_ref(),
                    &vp_rows,
                    &samp,
                    r * 8,
                    |row_idx| {
                        if !peers.is_empty() {
                            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        engine.gather_full_logits_row(row_idx)
                    },
                )?
            } else if !prop.tokens.is_empty() {
                let vp_rows = engine.forward_decode_vp_top_s(&vids, &vpos, &vln, true, inv_t, pen)?;
                let (e, a) = leviathan_verify_vp_top_s(
                    &prop.tokens,
                    &prop.sparse_probs,
                    &vp_rows,
                    &samp,
                    r * 8,
                    |row_idx| {
                        if !peers.is_empty() {
                            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: row_idx })?;
                        }
                        engine.gather_full_logits_row(row_idx)
                    },
                )?;
                (e, a, 0usize)
            } else {
                let vp_rows = engine.forward_decode_vp_top_s(&vids, &vpos, &vln, true, inv_t, pen)?;
                let (q_dist, glp) = match build_vp_top_s_probs(&vp_rows[0], &samp) {
                    Some(v) => v,
                    None => {
                        if !peers.is_empty() {
                            broadcast_tp_op(&mut peers, &ErgoTpOp::GatherLogits { row: 0 })?;
                        }
                        let mut full = engine.gather_full_logits_row(0)?;
                        build_sampling_probs(&mut full, &std::collections::HashMap::new(), &samp.without_penalties())
                    }
                };
                let u = super::model::spec::splitmix64_uniform(samp.seed, (r * 8) as u64);
                let mut cdf = 0.0f32;
                let mut ch = *q_dist.last().unwrap();
                for &item in &q_dist {
                    cdf += item.1;
                    if u < cdf { ch = item; break; }
                }
                (vec![(ch.0, glp)], 0usize, 0usize)
            };
            if (win_br == 1 || win_br == 2) && em.len() > 1 {
                let n_reloc = em.len() - 1;
                let reloc_start = if win_br == 1 { b_start } else { c_start };
                if !peers.is_empty() {
                    broadcast_tp_op(&mut peers, &ErgoTpOp::RelocateBranchB {
                        lane_id: 0,
                        cur_pos: d_pos,
                        b_start: reloc_start,
                        count: n_reloc,
                        relocate_taps: true,
                    })?;
                }
                engine.relocate_branch_b(0, d_pos, reloc_start, n_reloc, true)?;
            }
            s_ver_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if n_acc > 0 {
                s_br_wins[win_br.min(2)] += 1;
            }

            let emitted = em.len();
            for &(tid, _) in &em {
                pending_bump.push(tid);
                gen_ids.push(tid);
                d_tok = tid;
            }
            pending_commit_m = emitted;
            d_pos += emitted;
            s_acc += n_acc;
            s_emitted += emitted;
        }
        let s_net = (s_emitted as f64) * 1000.0 / (s_draft_ms + s_ver_ms).max(1e-6);
        crate::rprintln!(
            "[probe-ergo-gpu] DSPARK SAMPLED VP-TopS (T={:.2}, top_p={:.2}, rep={:.2}): draft={:.2} ms, verify={:.2} ms, mean_emitted={:.2}/round (acc={:.2}, br={}/{}/{}), net={:.2} tok/s",
            samp.temperature,
            samp.top_p,
            samp.repetition_penalty,
            s_draft_ms / rounds as f64,
            s_ver_ms / rounds as f64,
            s_emitted as f64 / rounds as f64,
            s_acc as f64 / rounds as f64,
            s_br_wins[0],
            s_br_wins[1],
            s_br_wins[2],
            s_net
        );
    }

    if let Some(ref tok) = real_tok {
        let preview = tok.decode(&gen_ids, false).unwrap_or_default();
        let short: String = preview.chars().take(280).collect();
        crate::rprintln!("[probe-ergo-gpu] SAMPLE OUTPUT ({} toks): {:?}", gen_ids.len(), short);
    }

    if !peers.is_empty() {
        let _ = broadcast_tp_op(&mut peers, &ErgoTpOp::Shutdown);
    }
    Ok(())
}
