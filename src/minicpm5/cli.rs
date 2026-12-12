//! `minicpm5::cli` — CLI subcommands and unified `--serve` entrypoint for `MiniCPM5-15B-A2.5B`:
//!   - `is_minicpm5_pack(path)` — auto-detects any MiniCPM5 checkpoint for `--serve` / `--head`
//!   - `run_serve(args, model_path)` — single-box (`TP=1`) or multi-box (`--tp 2|3|4|6|8`) server
//!     (and automatically integrates with `--exec-mode elastic-pool` for `DP2xTP4`, `DP4xTP2`, `DP8xTP1`!)
//!   - `cmd_gen_synth(out_dir, draft_dir, tfq5)` — `--minicpm5-gen-synth` deterministic synthetic generator
//!   - `cmd_probe_cpu(model_dir, draft_dir)` — `--probe-minicpm5-cpu` CPU-only FP32 oracle verification
//!   - `cmd_probe_gpu(args, model_dir, draft_dir)` — `--probe-minicpm5-gpu` GPU parity + T>0 verify gate (Phase 2)

use super::boot::log_startup_banner;
use super::chat::MiniCpm5Tokenizer;
use super::config::{
    is_minicpm5_dir, MiniCpm5Config, MiniCpm5DwarpConfig, MiniCpm5Options,
    MINICPM5_DWARP_DEFAULT_TAPS,
};
use super::cpu::{
    build_target_probs, leviathan_verify_chain, MiniCpm5CpuKv, MiniCpm5CpuModel,
    MiniCpm5DwarpCpuModel, SamplingParams,
};
use super::gpu::weights::{MiniCpm5DwarpDev, MiniCpm5ModelDev};
use super::model::dwarp::{DwarpLaneReq, MiniCpm5DwarpGpu, MiniCpm5SpecController};
use super::model::forward::{MiniCpm5BatchPenalties, MiniCpm5GpuEngine};
use super::pack::{write_synthetic_minicpm5, write_synthetic_minicpm5_dwarp};
use super::serve::{serve_http, MiniCpm5ServeWorker};
use super::stage_cache;
use super::tp::launch::boot_head;
use super::tp::shard::{MiniCpm5DwarpRank, MiniCpm5Rank};
use super::tp::xport::MiniCpm5Xport;
use anyhow::{ensure, Context, Result};
use cudarc::driver::DevicePtr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub fn is_minicpm5_pack(path: &str) -> bool {
    let p = Path::new(path);
    p.is_dir() && is_minicpm5_dir(p)
}

/// Unified `--serve` entrypoint (`TP=1` solo OR `TP=2|3|4|6|8` cluster head).
pub fn run_serve(args: &[String], model_path: &str) -> Result<()> {
    let model_dir = Path::new(model_path);
    let cfg = MiniCpm5Config::from_dir(model_dir)?;
    let opts = MiniCpm5Options::from_args(args)?;
    let _ = stage_cache::set_mode(&opts.stage_cache)?;
    let _ = crate::kelly_sched::set_from_args(args);
    let _ = crate::thermal::start();

    let world = crate::opt_or_arg(args, "--tp")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let host = crate::arg_value(args, "--host").unwrap_or("0.0.0.0");
    let port: u16 = crate::arg_value(args, "--port").and_then(|s| s.parse().ok()).unwrap_or(8080);
    let bind_addr = format!("{host}:{port}");
    let max_waiting: usize = crate::opt_or_arg(args, "--max-waiting").and_then(|s| s.parse().ok()).unwrap_or(64);
    let think_budget: Option<usize> = crate::opt_or_arg(args, "--think-budget").and_then(|s| s.parse().ok());

    let gen_defaults = cfg.load_gen_defaults(model_dir);
    let default_max_tokens: usize = crate::arg_value(args, "--max-tokens")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(gen_defaults.max_new_tokens)
        .min(opts.max_seq_len);
    let tok = if model_dir.join("tokenizer.json").exists() {
        Arc::new(MiniCpm5Tokenizer::from_dir(model_dir)?)
    } else {
        Arc::new(MiniCpm5Tokenizer::synthetic(cfg.vocab_size))
    };
    let model_name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "openbmb/MiniCPM5-15B-A2.5B".to_string());

    if world >= 2 {
        let head = boot_head(args, model_dir, world, &opts)?;
        // Pin critical serving & HTTP threads to GB10 Cortex-X925 big cores after model load (ST-SERV-008)!
        let _ = crate::cpu_affinity::apply_for_serve(args, &[], "minicpm5");
        log_startup_banner(
            &cfg, &opts, head.engine.model.pack_kind, head.dwarp_cfg.as_ref(), 0, world, Some(&bind_addr),
        );
        let worker = MiniCpm5ServeWorker::spawn(head.engine, head.spec, head.streams, tok, model_name, max_waiting);
        serve_http(
            worker,
            &bind_addr,
            gen_defaults.temperature,
            gen_defaults.top_p,
            default_max_tokens,
            think_budget,
        )
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let _ = crate::l2_pin::init_persisting_l2(&dev);
        let rank = MiniCpm5Rank::new(0, 1, &cfg, opts.moe_layout)?;
        let mut model = MiniCpm5ModelDev::load(&dev, model_dir, &cfg, &rank, &opts)?;
        let (dwarp_gpu, dwarp_cfg, tap_layers) = match opts.draft_path {
            Some(ref dd) if dd.is_dir() => {
                let dc = MiniCpm5DwarpConfig::from_dir(dd)?;
                let drk = MiniCpm5DwarpRank::new(0, 1, &dc)?;
                let ddev = MiniCpm5DwarpDev::load(
                    &dev, dd, &drk, &model.lm_head_local_bf16, opts.draft_dtype, opts.draft_head_dtype,
                )?;
                let taps = dc.target_layer_ids.clone();
                let dgpu = MiniCpm5DwarpGpu::new(&dev, ddev, opts.max_lanes, opts.top_s_loc, 1)?;
                (Some(dgpu), Some(dc), taps)
            }
            _ => (None, None, MINICPM5_DWARP_DEFAULT_TAPS.to_vec()),
        };
        model.lm_head_local_bf16.clear();
        model.lm_head_local_bf16.shrink_to_fit();
        crate::uma_mem::trim(&dev);
        let xport = MiniCpm5Xport::solo(cfg.hidden_size);
        let engine = MiniCpm5GpuEngine::new(&dev, model, xport, opts.clone(), tap_layers)?;
        let spec = MiniCpm5SpecController::new(dwarp_gpu, opts.suffix_draft, opts.max_lanes);
        let _ = crate::cpu_affinity::apply_for_serve(args, &[], "minicpm5");
        log_startup_banner(&cfg, &opts, engine.model.pack_kind, dwarp_cfg.as_ref(), 0, 1, Some(&bind_addr));
        let worker = MiniCpm5ServeWorker::spawn(engine, spec, Vec::new(), tok, model_name, max_waiting);
        serve_http(
            worker,
            &bind_addr,
            gen_defaults.temperature,
            gen_defaults.top_p,
            default_max_tokens,
            think_budget,
        )
    }
}

/// `--minicpm5-gen-synth <out_dir> [draft_out_dir]` — deterministic synthetic `Asym-TFQ5` + `DWarp-v1`.
pub fn cmd_gen_synth(out_dir: &Path, draft_dir: Option<&Path>, tfq5: bool) -> Result<()> {
    let cfg = MiniCpm5Config::synth_gpu();
    write_synthetic_minicpm5(out_dir, &cfg, tfq5, 0xC5_2026_0001)?;
    crate::rprintln!(
        "[minicpm5-gen-synth] wrote synthetic {} target ({}L, H={}, E={}) -> {}",
        if tfq5 { "Asym-TFQ5" } else { "RawBf16" },
        cfg.num_hidden_layers, cfg.hidden_size, cfg.n_routed_experts, out_dir.display()
    );
    if let Some(dd) = draft_dir {
        let dc = MiniCpm5DwarpConfig::synth_for_target(&cfg);
        write_synthetic_minicpm5_dwarp(dd, &dc, 0xC5_2026_D001)?;
        crate::rprintln!(
            "[minicpm5-gen-synth] wrote synthetic DWarp-v1 ({}L, B={}, rank={}) -> {}",
            dc.num_hidden_layers, dc.block_size, dc.markov_rank, dd.display()
        );
    }
    Ok(())
}

/// `--probe-minicpm5-cpu <model_dir> [draft_dir]` — 100% CPU-only oracle verification (ZERO CUDA calls!).
pub fn cmd_probe_cpu(model_dir: &Path, draft_dir: Option<&Path>) -> Result<()> {
    let t0 = Instant::now();
    let model = MiniCpm5CpuModel::load(model_dir)?;
    let dwarp = match draft_dir {
        Some(dd) => Some(MiniCpm5DwarpCpuModel::load(dd)?),
        None => None,
    };
    let taps = dwarp
        .as_ref()
        .map(|d| d.cfg.target_layer_ids.clone())
        .unwrap_or_else(|| {
            if model.cfg.num_hidden_layers >= 26 {
                MINICPM5_DWARP_DEFAULT_TAPS.to_vec()
            } else {
                vec![0, 1, 2, 3, 3]
            }
        });
    let mut kv = MiniCpm5CpuKv::new(model.cfg.num_hidden_layers);
    let prompt = [0u32, 7, 13, 29];
    let mut ctx_taps = Vec::new();
    let mut last_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (lg, tp) = model.step_with_taps(tok, pos, &mut kv, &taps);
        ctx_taps.push(tp);
        last_logits = lg;
    }
    let greedy_p = build_target_probs(&last_logits, &SamplingParams::greedy());
    let next_tok = greedy_p[0].0;
    crate::rprintln!(
        "[probe-minicpm5-cpu] pack={} loaded+4-tok forward in {:.2}s: next_tok={} max_logit={:.4}",
        model.pack_kind.as_str(),
        t0.elapsed().as_secs_f64(),
        next_tok,
        last_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    );
    if let Some(ref dw) = dwarp {
        let h = model.cfg.hidden_size;
        let b = dw.cfg.block_size.min(8);
        let a_emb = &model.embed[(next_tok as usize) * h..(next_tok as usize + 1) * h];
        let m_id = dw.cfg.mask_token_id as usize;
        let m_emb = &model.embed[m_id * h..(m_id + 1) * h];
        let pos_blk: Vec<usize> = (0..b).map(|s| prompt.len() + s).collect();
        let depths: Vec<usize> = (0..b).collect();
        let intra = vec![0xFFFFu16; b];
        let fin = dw.forward_block(
            &ctx_taps, prompt.len(), a_emb, m_emb, &pos_blk, &depths, &intra,
            1.0, 0.95, None, None, None, None,
        );
        let cand_ids: Vec<u32> = (0..16).collect();
        let base_vals = vec![0.0f32; 16];
        let (sc, conf_l) = dw.score_candidates(&fin[0], next_tok, &cand_ids, &base_vals);
        crate::rprintln!(
            "[probe-minicpm5-cpu] DWarp-v1 B={} forward OK: slot0_conf={:.4} top_cand_score={:.4}",
            b,
            1.0 / (1.0 + (-conf_l).exp()),
            sc.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        );
    }
    Ok(())
}

/// `--probe-minicpm5-gpu <model_dir> [draft_dir]` — Phase 2 GPU parity gate (CPU vs GPU BF16/FP8/SealKV + T>0 verify!).
pub fn cmd_probe_gpu(args: &[String], model_dir: &Path, draft_dir: Option<&Path>) -> Result<()> {
    let mut opts = MiniCpm5Options::from_args(args)?;
    if let Some(dd) = draft_dir {
        opts.draft_path = Some(dd.to_path_buf());
    }
    let cfg = MiniCpm5Config::from_dir(model_dir)?;
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let rank = MiniCpm5Rank::new(0, 1, &cfg, opts.moe_layout)?;
    let mut model = MiniCpm5ModelDev::load(&dev, model_dir, &cfg, &rank, &opts)?;
    let (dw_gpu, tap_layers) = match opts.draft_path {
        Some(ref dd) if dd.is_dir() => {
            let dc = MiniCpm5DwarpConfig::from_dir(dd)?;
            let drk = MiniCpm5DwarpRank::new(0, 1, &dc)?;
            let ddev = MiniCpm5DwarpDev::load(
                &dev, dd, &drk, &model.lm_head_local_bf16, opts.draft_dtype, opts.draft_head_dtype,
            )?;
            let taps = dc.target_layer_ids.clone();
            (Some(MiniCpm5DwarpGpu::new(&dev, ddev, opts.max_lanes, opts.top_s_loc, 1)?), taps)
        }
        _ => (None, MINICPM5_DWARP_DEFAULT_TAPS.to_vec()),
    };
    model.lm_head_local_bf16.clear();
    let mut engine = MiniCpm5GpuEngine::new(&dev, model, MiniCpm5Xport::solo(cfg.hidden_size), opts.clone(), tap_layers)?;
    let mut spec = MiniCpm5SpecController::new(dw_gpu, opts.suffix_draft, opts.max_lanes);

    let prompt = [0i32, 7, 13, 29];
    let lg_gpu = engine.prefill_chunk(&prompt, 0, 0, spec.has_dwarp(), true)?.unwrap();
    if cfg.num_hidden_layers <= 8 {
        let cpu = MiniCpm5CpuModel::load(model_dir)?;
        let mut ckv = MiniCpm5CpuKv::new(cfg.num_hidden_layers);
        let mut lg_cpu = Vec::new();
        for (p, &t) in prompt.iter().enumerate() {
            lg_cpu = cpu.step_with_taps(t as u32, p, &mut ckv, &[]).0;
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_d = 0.0f32;
        for (&a, &b) in lg_cpu.iter().zip(lg_gpu.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_d = max_d.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let c_top = build_target_probs(&lg_cpu, &SamplingParams::greedy())[0].0;
        let g_top = build_target_probs(&lg_gpu, &SamplingParams::greedy())[0].0;
        crate::rprintln!(
            "[probe-minicpm5-gpu] CPU-vs-GPU prefill parity: cos={cos:.6} max_diff={max_d:.4} top1=(cpu={c_top}, gpu={g_top})"
        );
        ensure!(cos > 0.99, "CPU-vs-GPU prefill parity failed: cos={cos:.6}");
    }
    if let Some(ref mut dw) = spec.dwarp {
        dw.commit_taps(*engine.d_taps_bf16.device_ptr(), &[0, 1, 2, 3], &[0, 0, 0, 0])?;
    }
    let p0 = build_target_probs(&lg_gpu, &SamplingParams::greedy());
    let anchor = p0[0].0;
    let pen = MiniCpm5BatchPenalties::none(opts.max_lanes);

    // Verify BOTH T=0 and T=1.0 sampled fast paths (incl. CUDA-graph capture + replay)!
    if let Some(ref mut dw) = spec.dwarp {
        for &(label, temp) in &[("T=0.0", 0.0f32), ("T=1.0", 1.0f32)] {
            let mut fb_cnt = 0usize;
            for rep in 0..2 {
                let req = DwarpLaneReq {
                    lane_id: 0, anchor_tok: anchor, anchor_pos: prompt.len(), block_len: 8,
                    temp, top_p: 0.95, top_k: 0, min_p: 0.0,
                    rep_pen: 1.0, freq_pen: 0.0, pres_pen: 0.0, rng_seed: 42 + rep as u64,
                    edit_toks: Vec::new(), commit_toks: Vec::new(), intra_mask: Vec::new(),
                    custom_pos: Vec::new(), custom_depths: Vec::new(),
                };
                let out = &dw.draft_batch(engine.model.embed_ptr(), &engine.xport, &engine.opts, &[req])?[0];
                let mut toks = vec![anchor as i32];
                toks.extend(out.drafts.iter().map(|&d| d as i32));
                let pos: Vec<i32> = (0..toks.len()).map(|i| (prompt.len() + i) as i32).collect();
                let lanes = vec![0i32; toks.len()];
                let inv_t = vec![if temp > 0.0 { 1.0 / temp } else { 0.0 }; toks.len()];
                let vp = engine.decode_verify_vp_top_s(&toks, &pos, &lanes, true, &inv_t, &pen, None, None)?;
                let sp = SamplingParams { temperature: temp, top_p: 0.95, ..SamplingParams::default() };
                let mut tp_rows = Vec::with_capacity(vp.len());
                for (r, row) in vp.iter().enumerate() {
                    if let Some(p) = row.try_build_exact_probs(&sp) {
                        tp_rows.push(p);
                    } else {
                        fb_cnt += 1;
                        tp_rows.push(build_target_probs(&engine.gather_full_logits_row(r)?, &sp));
                    }
                }
                let (acc, emitted) = leviathan_verify_chain(&tp_rows, &out.drafts, &out.sparse_dists, temp <= 0.0, 99)?;
                ensure!(!emitted.is_empty());
                for &tid in &emitted {
                    ensure!((tid as usize) < cfg.vocab_size, "emitted OOB token {tid} >= {}", cfg.vocab_size);
                }
                if rep == 1 {
                    crate::rprintln!(
                        "[probe-minicpm5-gpu] {label} (2x graph replay) drafted={} accepted={} emitted={:?} vp_fallbacks={fb_cnt}",
                        out.drafts.len(), acc, emitted
                    );
                }
            }
        }
    }
    Ok(())
}
