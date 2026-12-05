//! `ling32::serve` — OpenAI-compatible HTTP/SSE server for `inclusionAI/Ling-3.2-air`
//! (both ModelOpt MXFP8+NVFP4 and Stock block-128 FP8 packs, TP=1/2/3/4/6/8 over Velo-Fabric).

pub mod forward;
pub mod http;
pub mod metrics;
pub mod output;

use self::forward::Forward;
use super::config::Ling32Config;
use crate::tokenizer::QwenTokenizer;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;

pub const DEFAULT_LANES: usize = 4;
pub const MAX_LANES: usize = 16;
pub const DEFAULT_CTX: usize = 262_144;

pub fn is_ling32_pack(dir: &str) -> bool {
    Ling32Config::is_ling32_dir(Path::new(dir))
}

pub fn prefix_cache_on(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("off" | "0" | "false" | "no"))
}

/// Parse WP08 `--loop-detect <on|off>`, `--loop-window <N>`, `--loop-min-reps <R>` (default `Some((300, 3))`).
pub fn parse_loop_detect(args: &[String]) -> Result<Option<(usize, usize)>> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let loop_detect_s = crate::opts::lookup("loop-detect")
        .and_then(crate::opts::get)
        .or_else(|| arg("--loop-detect"))
        .unwrap_or_else(|| "on".into())
        .trim()
        .to_ascii_lowercase();
    match loop_detect_s.as_str() {
        "on" | "1" | "true" | "yes" | "" => {
            let w: usize = crate::opts::lookup("loop-window")
                .and_then(crate::opts::get)
                .or_else(|| arg("--loop-window"))
                .map(|s| s.parse().context("--loop-window must be an integer"))
                .transpose()?
                .unwrap_or(300);
            let r: usize = crate::opts::lookup("loop-min-reps")
                .and_then(crate::opts::get)
                .or_else(|| arg("--loop-min-reps"))
                .map(|s| s.parse().context("--loop-min-reps must be an integer"))
                .transpose()?
                .unwrap_or(3);
            anyhow::ensure!(w > 1, "--loop-window must be > 1");
            anyhow::ensure!(r > 1 && r < w, "--loop-min-reps must be > 1 and < --loop-window");
            Ok(Some((w, r)))
        }
        "off" | "0" | "false" | "no" => Ok(None),
        other => anyhow::bail!("--loop-detect must be on or off (got '{other}')"),
    }
}

pub fn default_sampling(dir: &Path) -> (f32, f32, usize) {
    let v: Option<serde_json::Value> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let g = |k: &str| v.as_ref().and_then(|v| v.get(k)).and_then(|x| x.as_f64());
    // Official Ling-3.2-air defaults: temperature=1.0, top_p=0.95, top_k=20
    (g("temperature").unwrap_or(1.0) as f32, g("top_p").unwrap_or(0.95) as f32, g("top_k").unwrap_or(20.0) as usize)
}

pub struct Setup {
    pub settings: http::Settings,
    pub lanes: usize,
    pub prefix_on: bool,
    pub copy_span_on: bool,
    pub suffix_drafter_on: bool,
    pub history_drafts_on: bool,
    pub kv_mode: super::model::KvMode,
    pub kv_parallel: super::model::KvParallelMode,
    pub sparse_kv_mode: super::model::SparseKvMode,
    pub hydragen_attn: bool,
    pub port: u16,
    pub mtp_depth: usize,
    pub tp: usize,
    pub notices: Vec<String>,
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let cfg = Ling32Config::load(dir)?;
    let mut notices = Vec::new();
    let lanes_req: usize = arg("--max-batch").map(|s| s.parse()).transpose().context("--max-batch")?.unwrap_or(DEFAULT_LANES);
    let lanes = lanes_req.clamp(1, MAX_LANES);
    if lanes != lanes_req {
        notices.push(format!("--max-batch {lanes_req}: Ling-3.2 server caps concurrent lanes at {MAX_LANES}; serving {lanes}"));
    }
    let window = cfg.max_position_embeddings;
    let asked_ctx: usize = arg("--max-seq-len").map(|s| s.parse()).transpose().context("--max-seq-len")?.unwrap_or(DEFAULT_CTX);
    let max_seq_len = asked_ctx.min(window);
    if max_seq_len != asked_ctx {
        notices.push(format!("--max-seq-len {asked_ctx}: trained window is {window}; serving {max_seq_len}"));
    }
    let tp_asked: usize = arg("--tp").and_then(|s| s.parse().ok()).unwrap_or(1);
    let tp = match tp_asked { 0 | 1 => 1, 2 => 2, 3 => 3, 4 | 5 => 4, 6 | 7 => 6, _ => 8 };
    if tp != tp_asked.max(1) {
        notices.push(format!("--tp {tp_asked}: Ling-3.2 supports TP=1/2/3/4/6/8; serving TP={tp}"));
    }
    let mtp_s = crate::opts::lookup("mtp")
        .and_then(crate::opts::get)
        .or_else(|| arg("--mtp"))
        .unwrap_or_else(|| "auto".into());
    let mtp_depth = if matches!(mtp_s.as_str(), "off" | "0" | "false" | "none") || cfg.num_nextn_predict_layers == 0 {
        0
    } else {
        // NextN v2: DDS calibrated early-stop safely supports higher max depth (stops at 1-2 on hard tokens,
        // extends to 5-8 on easy spans instead of locking at depth 2!).
        let def_d = if tp >= 4 { 6 } else { 4 };
        arg("--mtp-depth").and_then(|s| s.parse::<usize>().ok()).unwrap_or(def_d).clamp(1, 8)
    };
    let copy_span_on = !matches!(
        crate::opts::lookup("copy-span")
            .and_then(crate::opts::get)
            .or_else(|| arg("--copy-span"))
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let suffix_drafter_on = !matches!(
        crate::opt_or_arg(args, "--suffix-drafter").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = !matches!(
        crate::opt_or_arg(args, "--history-drafts").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let kv_mode_s = arg("--kv-cache")
        .or_else(|| crate::opts::lookup("kv-cache").and_then(crate::opts::get))
        .unwrap_or_else(|| "auto".into())
        .trim()
        .to_ascii_lowercase();
    let kv_mode = match kv_mode_s.as_str() {
        "fp8" | "e4m3" => super::model::KvMode::Fp8,
        "f16" | "bf16" | "fp16" => super::model::KvMode::Bf16,
        "nvfp4" | "fp4" | "e2m1" => super::model::KvMode::Nvfp4,
        "bf12" | "auto" | "" => super::model::KvMode::Bf12,
        _ => super::model::KvMode::Bf12,
    };
    let kv_parallel_s = arg("--kv-parallel")
        .or_else(|| crate::opts::lookup("kv-parallel").and_then(crate::opts::get))
        .unwrap_or_else(|| "auto".into());
    let kv_parallel = super::model::KvParallelMode::parse(&kv_parallel_s);
    let sparse_kv_s = arg("--self-spec-sparse-kv")
        .or_else(|| crate::opts::lookup("self-spec-sparse-kv").and_then(crate::opts::get))
        .unwrap_or_else(|| "auto".into());
    let sparse_kv_mode = super::model::SparseKvMode::parse(&sparse_kv_s);
    let hydragen_attn = !matches!(
        arg("--hydragen-attn")
            .or_else(|| crate::opts::lookup("hydragen-attn").and_then(crate::opts::get))
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    // WP08 streaming loop detector: ON by default at (300, 3) (`--loop-detect on|off`, `--loop-window`, `--loop-min-reps`).
    let loop_detect = parse_loop_detect(args)?;
    let (temperature, top_p, top_k) = default_sampling(dir);
    let settings = http::Settings {
        model_name: crate::server::resolve_model_name(arg("--model-name").as_deref(), arg("--served-model-name").as_deref(), model_dir),
        max_seq_len,
        default_max_tokens: arg("--max-tokens").and_then(|s| s.parse().ok()),
        temperature,
        top_p,
        top_k,
        eos_ids: cfg.eos_token_ids,
        image_token_id: cfg.image_token_id,
        image_max_tokens: arg("--image-max-tokens")
            .and_then(|s| s.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(super::vision::preproc::DEFAULT_MAX_TOKENS),
        loop_detect,
    };
    Ok(Setup {
        settings,
        lanes,
        prefix_on: prefix_cache_on(arg("--prefix-cache").as_deref()),
        copy_span_on,
        suffix_drafter_on,
        history_drafts_on,
        kv_mode,
        kv_parallel,
        sparse_kv_mode,
        hydragen_attn,
        port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000),
        mtp_depth,
        tp,
        notices,
    })
}

pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("ling32"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family("ling32", su.tp, vec![
        crate::family_defaults::resolved("max-batch", su.lanes.to_string()),
        crate::family_defaults::resolved("kv-cache", su.kv_mode.label()),
        crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
    ]);
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?}: Wave 7 Kelly-Stall admission/prefill + Sarathi-Serve chunking active (100% lossless)"
    ));
    let dir = Path::new(model_dir);
    let fwd = if su.tp >= 2 {
        let mut boot = super::tp::launch::boot_head(args, dir, su.tp)?;
        boot.model.kv_mode = su.kv_mode;
        boot.model.kv_parallel = su.kv_parallel;
        boot.model.resolve_helix(su.settings.max_seq_len);
        boot.model.sparse_kv_mode = su.sparse_kv_mode;
        boot.model.hydragen_attn = su.hydragen_attn;
        crate::boot_report::notice(&format!(
            "ling32 TP={}: {}; kv={} kv-parallel={}",
            boot.world,
            boot.describe,
            boot.model.kv_mode.label(),
            if boot.model.helix_on() { "helix(16-striped, 1/W KV)" } else { "heads" }
        ));
        super::model::serve::GpuForward::start_model_with_opts(
            boot.model, dir, su.lanes, su.settings.max_seq_len, su.prefix_on, su.mtp_depth,
            su.copy_span_on, su.suffix_drafter_on, su.history_drafts_on,
        )?
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let mut model = super::model::GpuModel::load_rank(dir, &dev, None)?;
        model.kv_mode = su.kv_mode;
        model.kv_parallel = su.kv_parallel;
        model.resolve_helix(su.settings.max_seq_len);
        model.sparse_kv_mode = su.sparse_kv_mode;
        model.hydragen_attn = su.hydragen_attn;
        super::model::serve::GpuForward::start_model_with_opts(
            model, dir, su.lanes, su.settings.max_seq_len, su.prefix_on, su.mtp_depth,
            su.copy_span_on, su.suffix_drafter_on, su.history_drafts_on,
        )?
    };
    serve_with(args, model_dir, Arc::new(fwd))
}

pub fn serve_with(args: &[String], model_dir: &str, forward: Arc<dyn Forward>) -> Result<()> {
    let dir = Path::new(model_dir);
    let tok = Arc::new(QwenTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).context("tokenizer.json")?);
    let su = setup(args, model_dir)?;
    for n in &su.notices {
        crate::boot_report::notice(n);
    }
    metrics::mark_start();
    metrics::set(&metrics::SERVING, 1);
    metrics::set(&metrics::LANES, su.lanes as u64);
    metrics::set(&metrics::PREFIX_ON, su.prefix_on as u64);
    crate::tool_scrub::boot_notice();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let (lanes, ctx, model, port, prefix_on, kv_mode, mtp_depth, tp) = (
        su.lanes,
        su.settings.max_seq_len,
        su.settings.model_name.clone(),
        su.port,
        su.prefix_on,
        su.kv_mode,
        su.mtp_depth,
        su.tp,
    );
    let otel_sink = crate::otel::sink_from_args(args, &model, Some(tp.max(1) as u32))?;
    let app = Arc::new(http::App { settings: su.settings, tok, forward, created, otel: otel_sink.clone() });
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5, 18, 19], "ling32")?;
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().context("tokio runtime")?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let listener = crate::server::http_listen(port).await;
        let url = listener.local_addr().map_or_else(|_| format!("http://0.0.0.0:{port}"), |a| format!("http://{a}"));
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "ling32",
            model: &model,
            tp: tp.max(1) as u32,
            ctx,
            batch: lanes,
            kv: kv_mode.serving_label(),
            prefix: if prefix_on { "on" } else { "off" },
            mtp: if mtp_depth > 0 { "on" } else { "off" },
            spec: if mtp_depth > 0 { "mtp-l42" } else { "plain" },
            port,
            url,
        });
        crate::kv_vmm::bind_notice();
        axum::serve(listener, http::router(app)).tcp_nodelay(true).await.context("axum serve")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_detect_cli_parsing_contract() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_loop_detect(&s(&[])).unwrap(), Some((300, 3)));
        assert_eq!(parse_loop_detect(&s(&["--loop-detect", "off"])).unwrap(), None);
        assert_eq!(
            parse_loop_detect(&s(&["--loop-detect", "on", "--loop-window", "120", "--loop-min-reps", "4"])).unwrap(),
            Some((120, 4))
        );
        assert!(parse_loop_detect(&s(&["--loop-detect", "bogus"])).is_err());
        assert!(parse_loop_detect(&s(&["--loop-window", "1"])).is_err());
        assert!(parse_loop_detect(&s(&["--loop-min-reps", "1"])).is_err());
    }
}
