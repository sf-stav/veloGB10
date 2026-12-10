//! Inkling-2 serving: the serve shell skeleton (leg T1). The chat surface is real (the pack's template through the shared tokenizer and
//! jinja, reasoning effort as a name or a number, image splice points, token-level reasoning and tool-call parsing with the engine's
//! catalogue hardening, OpenAI response shapes, `/metrics`); the model behind it is not: `forward::NotBuilt` answers every chat
//! request with a clear error. The integration leg implements `forward::Forward` on the GPU model and passes it to `serve_with`.
//!
//! Flags: the same as the other families', read from the command line (`--model-dir`, `--host`, `--port`, `--max-seq-len`,
//! `--max-batch`, `--max-tokens`, `--prefix-cache`, `--mtp`, `--reasoning-effort`, `--model-name`, `--tp`); no new option.
//! An option this skeleton cannot serve as asked boots anyway on the nearest thing that works, with one notice line
//! (AGENTS 1b-bis item 8): lanes above the cap, `--tp` above 1, `--mtp` other than off.
//!
//! The mode hook: `src/cli/serve.rs` routes an Inkling-2 pack here (`is_inkling2_pack`) BEFORE `exl3_serve::is_exl3_pack`, which would
//! otherwise claim an EXL3 Inkling-2 pack for the Flash-Next trunk.
//!
//! Map: `forward.rs` the seam to the model, `output.rs` token ids to OpenAI shapes, `http.rs` the router, `metrics.rs` the `/metrics` rows.

pub mod forward;
pub mod http;
pub mod metrics;
pub mod output;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};

use self::forward::{Forward, NotBuilt};
use super::config::Inkling2Config;
use crate::tokenizer::QwenTokenizer;

/// Default concurrent lanes when `--max-batch` is omitted (THE POSTURE: 4 users), and the ceiling this shell accepts.
pub const DEFAULT_LANES: usize = 4;
pub const MAX_LANES: usize = 16;
/// The context served when `--max-seq-len` is omitted (THE POSTURE), capped by the model's trained window.
pub const DEFAULT_CTX: usize = 262_144;

pub fn is_inkling2_pack(dir: &str) -> bool { Inkling2Config::is_inkling2_dir(Path::new(dir)) }

/// `--prefix-cache`: ON unless the operator says otherwise.
pub fn prefix_cache_on(v: Option<&str>) -> bool { !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("off" | "0" | "false" | "no")) }

/// The trained window: `max_position_embeddings` or `model_max_length` at the top of `config.json` or under `text_config`.
/// Stock Inkling-2-Mini packs declare `text_config.model_max_length = 1048576` (1M context).
pub fn trained_window(dir: &Path) -> Option<usize> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    v.get("max_position_embeddings")
        .or_else(|| v.pointer("/text_config/max_position_embeddings"))
        .or_else(|| v.get("model_max_length"))
        .or_else(|| v.pointer("/text_config/model_max_length"))
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
}

/// Sampler defaults from the pack's `generation_config.json` (temperature 1.0 on the stock pack; top_p 1.0 / top_k 0 when absent).
pub fn default_sampling(dir: &Path) -> (f32, f32, usize) {
    let v: Option<serde_json::Value> = std::fs::read_to_string(dir.join("generation_config.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
    let g = |k: &str| v.as_ref().and_then(|v| v.get(k)).and_then(|x| x.as_f64());
    (g("temperature").unwrap_or(1.0) as f32, g("top_p").unwrap_or(1.0) as f32, g("top_k").unwrap_or(0.0) as usize)
}

pub struct Setup {
    pub settings: http::Settings,
    pub lanes: usize,
    pub lanes_requested: usize,
    pub prefix_on: bool,
    pub port: u16,
    pub mtp: String,
    pub draft_dir: Option<std::path::PathBuf>,
    pub kv_fp8: bool,
    pub attn_dtype: crate::inkling2::gpu::k1::AttnDtype,
    pub copy_span_on: bool,
    pub history_drafts_on: bool,
    pub tp: usize,
    /// one line per option that was mapped to something that works (printed by `run` as notices)
    pub notices: Vec<String>,
}

/// Resolve FP8 KV cache mode from `--kv-cache`: explicit `fp8` turns it ON; `bf16`/`fp16` keeps FP16;
/// omitted / `auto` auto-selects FP8 when FP16 KV + weights for the requested `(tp, lanes, max_seq_len)`
/// would exceed the per-box unified memory envelope (e.g. Inkling-2-Small 4x1M on TP=4).
pub fn resolve_kv_fp8(args: &[String], dir: &Path, tp: usize, lanes: usize, max_seq_len: usize, notices: &mut Vec<String>) -> bool {
    let raw = crate::opt_or_arg(args, "--kv-cache").map(|s| s.trim().to_ascii_lowercase());
    match raw.as_deref() {
        Some("fp8" | "fp8_e4m3" | "e4m3") => true,
        Some("bf16" | "fp16" | "f16") => false,
        // An explicit lazy KV pool on one box sizes the FP16 KV itself (lanes share the pool), so `auto` keeps FP16.
        _ if tp <= 1 && crate::kv_vmm::requested_mode() == Some(crate::kv_vmm::Mode::Lazy) => false,
        _ => {
            // Estimate per-rank FP16 KV + weight bytes for full-attention layers
            if let Ok(pack) = super::pack::Inkling2Pack::open(dir) {
                let n_full = (0..pack.cfg.visits()).filter(|&slot| {
                    let l = if slot < pack.cfg.layers { slot } else { pack.cfg.loop_start + (slot - pack.cfg.layers) % pack.cfg.loop_len() };
                    !pack.cfg.is_sliding[l]
                }).count();
                let cap = max_seq_len.max(16).next_power_of_two();
                let nkv_rank = (pack.cfg.kv_heads / tp.max(1)).max(1);
                let kv_fp16_gb = (lanes * n_full * cap * nkv_rank * 128 * 4) as f64 / 1e9;
                let est_w_gb = if pack.is_tfq5() {
                    154.0 / tp.max(1) as f64 + 6.5
                } else if pack.is_exl3() {
                    274.0 / tp.max(1) as f64
                } else if pack.cfg.hidden >= 4096 {
                    394.0 / tp.max(1) as f64 + 4.5
                } else {
                    28.0 / tp.max(1) as f64
                };
                if est_w_gb + kv_fp16_gb > 88.0 {
                    notices.push(format!(
                        "--kv-cache auto -> fp8: FP16 KV ({kv_fp16_gb:.1} GB/rank) + weights ({est_w_gb:.1} GB/rank) would exceed box RAM; using FP8 E4M3 KV cache (~{:.1} GB/rank)",
                        kv_fp16_gb * 0.52
                    ));
                    return true;
                }
            }
            false
        }
    }
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let mut notices = Vec::new();
    let lanes_requested: usize = arg("--max-batch").map(|s| s.parse()).transpose().context("--max-batch")?.unwrap_or(DEFAULT_LANES);
    let window = trained_window(dir).unwrap_or(DEFAULT_CTX);
    let asked_ctx: usize = arg("--max-seq-len").map(|s| s.parse()).transpose().context("--max-seq-len")?.unwrap_or(DEFAULT_CTX);
    let max_seq_len = asked_ctx.min(window);
    if max_seq_len != asked_ctx { notices.push(format!("--max-seq-len {asked_ctx}: the model's trained window is {window}; serving {max_seq_len}")); }
    let tp_asked: usize = arg("--tp").and_then(|s| s.parse().ok()).unwrap_or(1);
    // S-INK2-TP2 + Velo-Fabric TP3/TP6/TP8: TP1 / TP2 / TP3 / TP4 / TP6 / TP8; another count boots on the nearest one below it (AGENTS 1b-bis item 8)
    let tp = match tp_asked { 0 | 1 => 1, 2 => 2, 3 => 3, 4 | 5 => 4, 6 | 7 => 6, _ => 8 };
    if tp != tp_asked.max(1) { notices.push(format!("--tp {tp_asked}: the Inkling-2 model splits over 1, 2, 3, 4, 6 or 8 GB10s; serving TP={tp}")); }
    let lane_limit = if tp == 1 && crate::kv_vmm::requested_mode() == Some(crate::kv_vmm::Mode::Lazy) { 8 } else { MAX_LANES };
    let lanes = lanes_requested.clamp(1, lane_limit);
    if lanes != lanes_requested {
        notices.push(format!("--max-batch {lanes_requested}: the Inkling-2 server runs at most {lane_limit} requests at once; booting with {lanes} lanes, further requests wait in the queue (none is rejected)"));
    }
    let mtp = crate::opts::lookup("mtp").and_then(crate::opts::get).or_else(|| arg("--mtp")).unwrap_or_else(|| "auto".into());
    let spec_src = crate::arg_value(args, "--spec-source").map(|s| s.trim().to_ascii_lowercase());
    let draft_dir = crate::arg_value(args, "--draft-dir")
        .map(str::to_string)
        .or_else(|| crate::opt_or_arg(args, "--draft-dir"))
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let dwarp_opts = parse_dwarp_opts(args, &mtp, dir)?;
    let spec_disabled = matches!(mtp.as_str(), "off" | "0" | "false" | "none")
        || matches!(spec_src.as_deref(), Some("none" | "plain" | "off"));
    if !spec_disabled && dwarp_opts.is_none() && draft_dir.is_none() && !dir.join("mtp.safetensors").exists() {
        notices.push(format!("--mtp {mtp}: this pack has no mtp.safetensors (and no --draft-dir); decoding is plain (no speculation)"));
    }
    if let Some(dw) = dwarp_opts {
        notices.push(format!(
            "--spec-source dwarp --draft-dir {}: DWarp-v1 drafter active (max_drafts={}, shortlist={}, edit={}, dtype={:?}, tree={:?}; 100% lossless target verify)",
            dw.dir.display(), dw.max_drafts,
            if dw.shortlist == 0 { "full".to_string() } else { format!("top-{}", dw.shortlist) },
            if dw.edit { "on" } else { "off" }, dw.dtype, dw.tree
        ));
        if dw.tree != crate::inkling2::mtp::dwarp::DwarpTreeMode::Off {
            notices.push("--inkling2-dwarp-tree: Phase-3 Pass-2 pivot-tree target verify is held pending Phase 1/2 checkpoint benchmarks; running Pass-1 linear chain with pivot_p telemetry".into());
        }
    }
    let kv_fp8 = resolve_kv_fp8(args, dir, tp, lanes, max_seq_len, &mut notices);
    let attn_dtype = if args.iter().any(|a| a == "--inkling2-attn-fp8") {
        crate::inkling2::gpu::k1::AttnDtype::Fp8
    } else {
        match crate::opt_or_arg(args, "--inkling2-attn-dtype").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("bf12") => crate::inkling2::gpu::k1::AttnDtype::Bf12,
            Some("bf16") => crate::inkling2::gpu::k1::AttnDtype::Bf16,
            Some("fp8") => crate::inkling2::gpu::k1::AttnDtype::Fp8,
            Some(other) => anyhow::bail!("--inkling2-attn-dtype {other}: expected bf12 (default, lossless 0-ULP), bf16, or fp8"),
        }
    };
    let copy_span_on = !matches!(
        crate::opts::lookup("copy-span")
            .and_then(crate::opts::get)
            .or_else(|| arg("--copy-span"))
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = copy_span_on && !matches!(
        crate::opt_or_arg(args, "--history-drafts").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let (temperature, top_p, top_k) = default_sampling(dir);
    let loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    let settings = http::Settings {
        model_name: crate::server::resolve_model_name(arg("--model-name").as_deref(), arg("--served-model-name").as_deref(), model_dir),
        max_seq_len,
        default_max_tokens: arg("--max-tokens").and_then(|s| s.parse().ok()),
        temperature, top_p, top_k,
        effort: arg("--reasoning-effort"),
        image_max_tokens: arg("--image-max-tokens").and_then(|s| s.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(crate::inkling2::vision::preproc::DEFAULT_MAX_TOKENS),
        loop_detect,
    };
    if arg("--image-max-edge").is_some() {
        notices.push("--image-max-edge: the Inkling-2 server does not resize by edge (its reference preprocessing has no resize); it caps the LM tokens per image with --image-max-tokens instead".into());
    }
    Ok(Setup { settings, lanes, lanes_requested, prefix_on: prefix_cache_on(arg("--prefix-cache").as_deref()), port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000), mtp, draft_dir, kv_fp8, attn_dtype, copy_span_on, history_drafts_on, tp, notices })
}

/// Serve `app` on `listener` until the server stops. (Tests call this with their own listener.)
pub async fn serve_on(listener: tokio::net::TcpListener, app: Arc<http::App>) -> Result<()> {
    crate::kv_vmm::bind_notice();
    axum::serve(listener, http::router(app)).tcp_nodelay(true).await.context("axum serve")
}

/// The entry of `--server --model-dir <Inkling-2 pack>` (one dispatch line in `src/cli/serve.rs`): the skeleton, no model.
pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("inkling2"));
    crate::family_defaults::record_family("inkling2", su.tp, vec![
        crate::family_defaults::resolved("max-batch", su.lanes.to_string()),
        crate::family_defaults::resolved("kv-cache", if su.kv_fp8 { "fp8" } else { "f16" }),
        crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
    ]);
    let pack_probe = super::pack::Inkling2Pack::open(Path::new(model_dir));
    let Ok(pack_info) = pack_probe else {
        crate::boot_report::notice("this Inkling-2 pack is not a supported NVFP4/MXFP8, EXL3 mul1, or VeloQ1 (TFQ5) layout: serving the chat surface with the not-built error");
        return serve_with(args, model_dir, Arc::new(NotBuilt));
    };
    let is_exl3 = pack_info.is_exl3();
    let is_tfq5 = pack_info.is_tfq5();
    let is_small_nvfp4 = !is_exl3 && !is_tfq5 && pack_info.cfg.hidden >= 4096;
    drop(pack_info);
    crate::inkling2::model::set_kv_fp8(su.kv_fp8);
    crate::inkling2::model::set_attn_dtype(su.attn_dtype);
    let head_bf12 = crate::inkling2::gpu::head::set_lm_head_dtype_from_args(args)?;
    let mr_tc_mode = crate::inkling2::tp::kern::set_mr_tc_from_args(args)?;
    let adamoe_mass = crate::inkling2::gpu::moe::set_adamoe_from_args(args)?;
    let tail_skip = crate::inkling2::gpu::moe::set_tail_skip_from_args(args)?;
    let mx8_to_nv4 = crate::inkling2::gpu::moe::set_mxfp8_to_nvfp4_from_args(args)?;
    let mtp_graph = crate::inkling2::mtp::gpu::set_mtp_graph_from_args(args)?;
    let ragged_budget = crate::inkling2::mtp::serve::set_ragged_budget_from_args(args)?;
    let suffix_draft = crate::inkling2::mtp::serve::set_suffix_drafter_from_args(args)?;
    let stage_mode = crate::inkling2::stage_cache::set_mode_from_args(args)?;
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    let wfd_mode = crate::inkling2::model::set_wfd_from_args(args)?;
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?} --inkling2-wfd {wfd_mode:?}: Wave 7 Kelly-Stall + Sarathi-Serve + Pass-1 WFD active (100% lossless)"
    ));
    if stage_mode != crate::inkling2::stage_cache::StageCacheMode::Off {
        crate::boot_report::notice(&format!("--inkling2-stage-cache {stage_mode:?}: post-repack flat binary NVMe weight cache active (~5.1 GB/s warm stream)"));
    }
    match su.attn_dtype {
        crate::inkling2::gpu::k1::AttnDtype::Bf12 => crate::boot_report::notice("--inkling2-attn-dtype bf12: attention QKV/Wo projections packed in lossless 0-ULP B32 bf12 (-25% DRAM/VRAM, +35% effective BW)"),
        crate::inkling2::gpu::k1::AttnDtype::Bf16 => crate::boot_report::notice("--inkling2-attn-dtype bf16: attention QKV/Wo projections in raw BF16"),
        crate::inkling2::gpu::k1::AttnDtype::Fp8 => crate::boot_report::notice("--inkling2-attn-dtype fp8: attention QKV/Wo projections quantized to per-row FP8 E4M3 (opt-in, ~2x less attention weight traffic)"),
    }
    if head_bf12 {
        crate::boot_report::notice("--lm-head-dtype bf12: LM head unembed packed in lossless 0-ULP B32 bf12 (-25% VRAM/BW)");
    }
    match mr_tc_mode {
        crate::inkling2::tp::kern::MrTcMode::Auto => crate::boot_report::notice("--inkling2-mr-tc auto: CUDA-core 0-ULP exact 6Q verify on short c1, auto-switching to Blackwell 2-pass FP16 Tensor-Core MMA on c16 (lanes > 2) & long context (pos >= 1024)"),
        crate::inkling2::tp::kern::MrTcMode::On => crate::boot_report::notice("--inkling2-mr-tc on: Blackwell 2-pass FP16 Tensor-Core 6Q multi-row verify attention forced on"),
        crate::inkling2::tp::kern::MrTcMode::Off => crate::boot_report::notice("--inkling2-mr-tc off: CUDA-core 6Q multi-row verify attention (0-ULP reference mode)"),
    }
    if adamoe_mass < 0.9999 {
        crate::boot_report::notice(&format!("--moe-prune adamoe --adamoe-mass {adamoe_mass:.3}: OPT-IN dynamic tail-expert pruning active (min 4 experts/token; changes outputs)"));
    }
    if tail_skip > 0.0 {
        crate::boot_report::notice(&format!("--inkling2-tail-skip {tail_skip:.3}: OPT-IN router tail-skip active (skips ranks 6..8 with weight <= {tail_skip:.3} of top-8 sum, keeps ranks 1..5 & renormalizes; changes outputs)"));
    }
    if mx8_to_nv4 {
        crate::boot_report::notice("--inkling2-mxfp8-to-nvfp4: OPT-IN load-time MXFP8 -> NVFP4 (4/6-MSE) transcode active on MXFP8 expert layers (-50% weight VRAM/BW on those layers; changes outputs)");
    }
    if su.history_drafts_on {
        crate::boot_report::notice("--history-drafts on: cross-request CopyRecord output history ring active (100% lossless exact target verify)");
    }
    if mtp_graph {
        crate::boot_report::notice("--mtp-graph on: CUDA-graphed MtpDev::draft_multi + batched MtpCommitBatch active (100% lossless)");
    }
    if ragged_budget {
        crate::boot_report::notice("--ragged-spec-budget on: C12 optimal greedy confidence prefix allocation across multi-user lanes (P <= 48, 100% lossless)");
    }
    if suffix_draft {
        crate::boot_report::notice("--suffix-drafter on: C5 free Grace-CPU suffix extension on greedy neural drafts inside 16-row MMA tile (100% lossless)");
    }
    if su.kv_fp8 {
        crate::boot_report::notice("--kv-cache fp8: Inkling-2 target + drafter KV caches stored in per-(head, slot) FP8 E4M3 (~48% KV memory savings)");
    }
    let tc = args.iter().any(|a| a == "--inkling2-decode-attn-tc");
    let act = crate::inkling2::actq::set_mode_from_args_for_pack(args, is_small_nvfp4)?;
    if act == crate::inkling2::actq::ExpertAct::Native && !is_exl3 && !is_tfq5 {
        metrics::set(&metrics::EXPERT_ACT_NATIVE, 1);
        if is_small_nvfp4 && !args.iter().any(|a| a == "--inkling2-expert-act" || a.starts_with("--inkling2-expert-act=")) {
            crate::boot_report::notice("--inkling2-expert-act auto -> native: native NVFP4/MXFP8 W4A4/W8A8 expert Tensor Core path enabled for Inkling-2-Small");
        }
    }
    if crate::inkling2::tp::xport::set_wire_bf16_from_args(args)? {
        crate::boot_report::notice("--inkling2-wire-bf16 on: neural activation all-reduces (wo/mo/drafter) use dual-rail BF16-wire PDL + C35 2-RTT Direct RS+AG (sampler/accept/logits remain exact FP32)");
    }
    let _ = crate::inkling2::actq::set_aux_overlap_from_args(args)?;
    if crate::inkling2::model::set_ulysses_wire_from_args(args)? {
        metrics::set(&metrics::ULYSSES_WIRE_BF16, 1);
        crate::boot_report::notice("--inkling2-ulysses-wire bf16: DeepSpeed-Ulysses SP attention ships Q/K/V and ungated attention outputs in BF16 (r/s/kd/vd stay FP32; -47% Ulysses wire, deterministic cross-rank)");
    }
    // S7 opt-in: single-pass f16 prefill attention (changes outputs; default off: the exact two-pass kernel)
    let sp = args.iter().any(|a| a == "--inkling2-attn-single-pass");
    if sp {
        crate::boot_report::notice("--inkling2-attn-single-pass: prefill chunks use the single-pass f16 attention (Q and P rounded once to f16: faster long-context prefill, outputs differ slightly from the exact default)");
    }
    let spec = spec_opts(args, &su.mtp, Path::new(model_dir));
    crate::metrics::kv_pool_init(su.lanes, su.settings.max_seq_len); // per-lane KV telemetry (velogb10_kv_lane_positions_*)
    let fwd = if su.tp >= 2 {
        // S-INK2-TP2: this box is the head (rank 0); the nodes run `--node` (zero-config)
        crate::kv_vmm::note_tp_role();
        let boot = crate::inkling2::tp::launch::boot_head(args, Path::new(model_dir), su.tp)?;
        crate::boot_report::notice(&format!("inkling2 TP={}: {}", boot.world, boot.describe));
        crate::inkling2::model::serve::GpuForward::start_model(boot.model, Some(boot.pending_tp), Path::new(model_dir), su.lanes, su.settings.max_seq_len, tc, su.prefix_on, sp, spec, su.settings.image_max_tokens, su.copy_span_on, su.history_drafts_on)?
    } else {
        crate::inkling2::model::serve::GpuForward::start(Path::new(model_dir), su.lanes, su.settings.max_seq_len, tc, su.prefix_on, sp, spec, su.settings.image_max_tokens, su.copy_span_on, su.history_drafts_on)?
    };
    serve_with(args, model_dir, Arc::new(fwd))
}

/// Strictly opt-in DWarp-v1 options: activated via `--spec-source dwarp --draft-dir <dir>`
/// (or `--draft-dir <dwarp_dir>` when `--spec-source` is unset/auto and `<dir>` contains
/// `dwarp.safetensors` / `dwarp_nvfp4.safetensors`).
pub fn parse_dwarp_opts(args: &[String], mtp: &str, model_dir: &Path) -> Result<Option<crate::inkling2::mtp::dwarp::DwarpOpts>> {
    use crate::inkling2::mtp::dwarp::{DwarpDtype, DwarpOpts, DwarpTreeMode};
    if matches!(mtp, "off" | "0" | "false" | "none") {
        return Ok(None);
    }
    let spec_src = crate::arg_value(args, "--spec-source").map(|s| s.trim().to_ascii_lowercase());
    if matches!(spec_src.as_deref(), Some("none" | "plain" | "off" | "mtp" | "dspark" | "dflash" | "dflash2" | "df2" | "dflash2-rq" | "df2rq" | "dflash2-tree" | "df2-tree")) {
        return Ok(None);
    }
    let dtype = match crate::opt_or_arg(args, "--inkling2-dwarp-dtype") {
        None => DwarpDtype::Auto,
        Some(s) => DwarpDtype::parse(&s)?,
    };
    let has_dwarp = |d: &Path| d.join("dwarp.safetensors").exists() || d.join("dwarp_nvfp4.safetensors").exists();
    let resolve_auto = || -> Result<std::path::PathBuf> {
        let sub_nv4 = model_dir.join("dwarp_v1_nvfp4");
        let sub = model_dir.join("dwarp_v1");
        if dtype == DwarpDtype::Nvfp4 && sub_nv4.join("dwarp_nvfp4.safetensors").exists() {
            Ok(sub_nv4)
        } else if has_dwarp(&sub) {
            Ok(sub)
        } else if has_dwarp(&sub_nv4) {
            Ok(sub_nv4)
        } else if has_dwarp(model_dir) {
            Ok(model_dir.to_path_buf())
        } else {
            anyhow::bail!(
                "DWarp-v1: neither {}, {}, nor {} contains dwarp.safetensors or dwarp_nvfp4.safetensors (pass --spec-source dwarp --draft-dir <dir>)",
                sub.display(), sub_nv4.display(), model_dir.display()
            )
        }
    };
    let raw_draft = crate::arg_value(args, "--draft-dir")
        .map(str::to_string)
        .or_else(|| crate::opt_or_arg(args, "--draft-dir"))
        .filter(|s| !s.is_empty());
    let explicit_dwarp = matches!(spec_src.as_deref(), Some("dwarp" | "dwarp-v1")) || mtp.eq_ignore_ascii_case("dwarp");
    let dir = if explicit_dwarp {
        if let Some(s) = raw_draft {
            if s.eq_ignore_ascii_case("auto") {
                resolve_auto()?
            } else {
                let p = std::path::PathBuf::from(s);
                if p.is_file() { p.parent().unwrap_or(Path::new(".")).to_path_buf() } else { p }
            }
        } else {
            resolve_auto()?
        }
    } else if let Some(s) = raw_draft {
        // Unset / auto `--spec-source` + `--draft-dir <dir>`: auto-detect DWarp when DWarp weights are present
        let p = std::path::PathBuf::from(&s);
        let cand = if p.is_file() { p.parent().unwrap_or(Path::new(".")).to_path_buf() } else { p };
        if has_dwarp(&cand) {
            cand
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };
    let max_drafts = crate::opt_or_arg(args, "--inkling2-dwarp-max-drafts")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(15)
        .clamp(1, 15);
    let shortlist = match crate::opt_or_arg(args, "--inkling2-dwarp-shortlist").as_deref() {
        None => 64,
        Some(s) => {
            let v: usize = s.parse().with_context(|| format!("--inkling2-dwarp-shortlist {s}"))?;
            anyhow::ensure!(v == 0 || v == 64 || v == 128, "--inkling2-dwarp-shortlist {v}: expected 0, 64, or 128");
            v
        }
    };
    let edit = match crate::opt_or_arg(args, "--inkling2-dwarp-edit").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("on" | "1" | "true") => true,
        Some("off" | "0" | "false") => false,
        Some(other) => anyhow::bail!("--inkling2-dwarp-edit {other}: expected on or off"),
    };
    let tree = match crate::opt_or_arg(args, "--inkling2-dwarp-tree") {
        None => DwarpTreeMode::Off,
        Some(s) => DwarpTreeMode::parse(&s)?,
    };
    Ok(Some(DwarpOpts { dir, max_drafts, shortlist, edit, dtype, tree }))
}

/// S6 + DFlash2 + DWarp-v1: speculation options from `--mtp` + `--spec-source` + `--draft-dir`.
/// Default (`--mtp auto|on` without `--spec-source dwarp` or `--draft-dir`) stays 100% stock `mtp.safetensors` (`DSpark`).
pub fn spec_opts(args: &[String], mtp: &str, dir: &Path) -> Option<crate::inkling2::mtp::serve::SpecOpts> {
    if matches!(mtp, "off" | "0" | "false" | "none") { return None; }
    let spec_src = crate::arg_value(args, "--spec-source").map(|s| s.trim().to_ascii_lowercase());
    if matches!(spec_src.as_deref(), Some("none" | "plain" | "off")) {
        return None;
    }
    if let Ok(Some(dw)) = parse_dwarp_opts(args, mtp, dir) {
        let md = dw.max_drafts;
        return Some(crate::inkling2::mtp::serve::SpecOpts {
            force: matches!(mtp, "on" | "1" | "true" | "dwarp")
                || matches!(spec_src.as_deref(), Some("dwarp" | "dwarp-v1")),
            max_drafts: md,
            draft_dir: None,
            dwarp: Some(dw),
        });
    }
    let force_bundled = matches!(spec_src.as_deref(), Some("mtp" | "dspark"));
    let draft_dir = if force_bundled {
        None
    } else {
        crate::arg_value(args, "--draft-dir")
            .map(str::to_string)
            .or_else(|| crate::opt_or_arg(args, "--draft-dir"))
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
    };
    if draft_dir.is_none() && !dir.join("mtp.safetensors").exists() { return None; }
    let md = crate::arg_value(args, "--inkling2-mtp-max-drafts").and_then(|s| s.parse::<usize>().ok()).unwrap_or(7).clamp(1, 7);
    Some(crate::inkling2::mtp::serve::SpecOpts { force: matches!(mtp, "on" | "1" | "true"), max_drafts: md, draft_dir, dwarp: None })
}

/// The same with a forward plugged in (the integration leg's entry).
pub fn serve_with(args: &[String], model_dir: &str, forward: Arc<dyn Forward>) -> Result<()> {
    let dir = Path::new(model_dir);
    let tok = Arc::new(QwenTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).context("tokenizer.json")?);
    let su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("inkling2"));
    crate::family_defaults::record_family("inkling2", su.tp, vec![
        crate::family_defaults::resolved("max-batch", su.lanes.to_string()),
        crate::family_defaults::resolved("kv-cache", if su.kv_fp8 { "fp8" } else { "f16" }),
        crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
    ]);
    for n in &su.notices { crate::boot_report::notice(n); }
    if forward.name() == "not-built" {
        crate::boot_report::notice("the Inkling-2 forward is not built yet: this server answers the chat surface (template, reasoning and tool-call parsing, /metrics) but every chat request gets a clear error until the model is plugged in");
        metrics::set(&metrics::NOT_BUILT, 1);
    }
    if tok.template_meta.is_none() {
        crate::boot_report::notice("the pack's chat template did not compile: requests would render with the legacy fallback, which is wrong for this model; fix the template (see the WARNING above)");
    }
    metrics::mark_start();
    metrics::set(&metrics::SERVING, 1);
    metrics::set(&metrics::LANES, su.lanes as u64);
    metrics::set(&metrics::LANES_REQUESTED, su.lanes_requested as u64);
    metrics::set(&metrics::PREFIX_ON, su.prefix_on as u64);
    crate::metrics::set_max_batch_requested(su.lanes_requested);
    crate::tool_scrub::boot_notice();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    let (lanes, ctx, model, port, prefix_on, mtp, tp, kv_fp8) = (su.lanes, su.settings.max_seq_len, su.settings.model_name.clone(), su.port, su.prefix_on, su.mtp.clone(), su.tp, su.kv_fp8);
    let otel_sink = crate::otel::sink_from_args(args, &model, Some(tp.max(1) as u32))?;
    let app = Arc::new(http::App { settings: su.settings, tok, forward, created, otel: otel_sink.clone() });
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5, 18, 19], "inkling2")?;
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().context("tokio runtime")?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let listener = crate::server::http_listen(port).await;
        let url = listener.local_addr().map_or_else(|_| format!("http://0.0.0.0:{port}"), |a| format!("http://{a}"));
        let sp = spec_opts(args, &mtp, dir);
        let spec_label_owned: String;
        let spec_label: &str = match &sp {
            Some(o) if o.dwarp.is_some() => {
                let dw = o.dwarp.as_ref().unwrap();
                spec_label_owned = format!(
                    "dwarp-v1 (B=16 {} {:?})",
                    if dw.shortlist == 0 { "full".to_string() } else { format!("top-{}", dw.shortlist) },
                    dw.dtype
                );
                &spec_label_owned
            }
            Some(o) if o.draft_dir.is_some() => "dflash2 (--draft-dir)",
            Some(_) => "dspark (bundled FP8 drafter)",
            None => "plain",
        };
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "inkling2", model: &model, tp: tp.max(1) as u32, ctx, batch: lanes,
            kv: if kv_fp8 { "fp8" } else { "fp16" },
            prefix: if prefix_on { "on" } else { "off" },
            mtp: if sp.is_some() { "on" } else if mtp == "off" { "off" } else { "none" },
            spec: spec_label, port, url,
        });
        serve_on(listener, app).await
    })
}
