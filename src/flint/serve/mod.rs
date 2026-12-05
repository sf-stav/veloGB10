//! `flint::serve` — OpenAI-compatible HTTP/SSE server for `RecursiveSI/flint-v1.1-nvfp4` and
//! `RecursiveSI/flint-v1.1` (lossless `bf12` / `bf16` / `nvfp4`), supporting `TP = 1, 2, 3, 4, 6, 8`
//! over Velo-Fabric RDMA.

pub mod forward;
pub mod http;
pub mod metrics;
pub mod output;

use self::forward::Forward;
use super::config::{FlintConfig, PackFormat};
use super::gpu::weights::StockWeightMode;
use crate::tokenizer::{QwenTokenizer, ThinkingMode};
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;

pub const DEFAULT_LANES: usize = 4;
pub const MAX_LANES: usize = 16;
pub const DEFAULT_CTX_NVFP4: usize = 65_536;
pub const DEFAULT_CTX_STOCK: usize = 32_768;

pub fn is_flint_pack(dir: &str) -> bool {
    FlintConfig::is_flint_dir(Path::new(dir))
}

pub fn prefix_cache_on(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("off" | "0" | "false" | "no"))
}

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
    // Official RecursiveSI/flint-v1.1 defaults: temperature=1.0, top_p=0.95, top_k=20
    (
        g("temperature").unwrap_or(1.0) as f32,
        g("top_p").unwrap_or(0.95) as f32,
        g("top_k").unwrap_or(20.0) as usize,
    )
}

pub struct Setup {
    pub settings: http::Settings,
    pub lanes: usize,
    pub prefix_on: bool,
    pub spec_on: bool,
    pub copy_span_on: bool,
    pub copy_prefill_on: bool,
    pub suffix_drafter_on: bool,
    pub history_drafts_on: bool,
    pub kv_mode: super::model::KvMode,
    pub stock_mode: StockWeightMode,
    pub draft_dir: Option<std::path::PathBuf>,
    pub df2_weight_mode: StockWeightMode,
    pub stage_cache: bool,
    pub port: u16,
    pub tp: usize,
    pub notices: Vec<String>,
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let cfg = FlintConfig::load(dir)?;
    let mut notices = Vec::new();

    let lanes_req: usize = arg("--max-batch")
        .map(|s| s.parse())
        .transpose()
        .context("--max-batch")?
        .unwrap_or(DEFAULT_LANES);
    let lanes = lanes_req.clamp(1, MAX_LANES);
    if lanes != lanes_req {
        notices.push(format!("--max-batch {lanes_req}: Flint server caps concurrent lanes at {MAX_LANES}; serving {lanes}"));
    }

    let tp_asked: usize = arg("--tp").and_then(|s| s.parse().ok()).unwrap_or(1);
    let tp = match tp_asked { 0 | 1 => 1, 2 => 2, 3 => 3, 4 | 5 => 4, 6 | 7 => 6, _ => 8 };
    if tp != tp_asked.max(1) {
        notices.push(format!("--tp {tp_asked}: Flint supports TP=1/2/3/4/6/8; serving TP={tp}"));
    }

    let stock_mode = StockWeightMode::parse(arg("--flint-stock-weights").as_deref())?;
    let df2_weight_mode = StockWeightMode::parse(arg("--flint-df2-weights").as_deref())?;
    let def_ctx = if cfg.pack_format != PackFormat::StockBf16 || tp >= 2 {
        DEFAULT_CTX_NVFP4
    } else {
        DEFAULT_CTX_STOCK
    };
    let window = cfg.max_position_embeddings;
    let asked_ctx: usize = arg("--max-seq-len")
        .map(|s| s.parse())
        .transpose()
        .context("--max-seq-len")?
        .unwrap_or(def_ctx);
    let max_seq_len = asked_ctx.min(window);
    if max_seq_len != asked_ctx {
        notices.push(format!("--max-seq-len {asked_ctx}: trained window is {window}; serving {max_seq_len}"));
    }

    let mtp_s = crate::opts::lookup("mtp")
        .and_then(crate::opts::get)
        .or_else(|| arg("--mtp"))
        .unwrap_or_else(|| "auto".into());
    let spec_on = !matches!(mtp_s.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "none");
    let spec_src = crate::opt_or_arg(args, "--spec-source").map(|s| s.trim().to_ascii_lowercase());
    let draft_dir = if spec_on && !matches!(spec_src.as_deref(), Some("mtp" | "off" | "none")) {
        crate::opt_or_arg(args, "--draft-dir")
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from)
    } else {
        None
    };

    let copy_span_on = spec_on && !matches!(
        crate::opts::lookup("copy-span")
            .and_then(crate::opts::get)
            .or_else(|| arg("--copy-span"))
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let copy_prefill_on = copy_span_on && matches!(
        crate::opt_or_arg(args, "--copy-span-prefill").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        None | Some("on" | "1" | "true" | "yes" | "auto")
    );
    let suffix_drafter_on = spec_on && !matches!(
        crate::opt_or_arg(args, "--suffix-drafter").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = spec_on && !matches!(
        crate::opt_or_arg(args, "--history-drafts").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );

    let kv_s = arg("--kv-cache")
        .or_else(|| crate::opts::lookup("kv-cache").and_then(crate::opts::get));
    let kv_mode = super::model::KvMode::parse(kv_s.as_deref())?;

    let thinking_mode = match arg("--thinking").as_deref() {
        Some(s) => ThinkingMode::parse(s).ok_or_else(|| anyhow::anyhow!("--thinking: expected auto|on|off, got {s:?}"))?,
        None => ThinkingMode::Auto,
    };

    let stage_cache = !matches!(
        arg("--stage-cache").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );

    let loop_detect = parse_loop_detect(args)?;
    let (temperature, top_p, top_k) = default_sampling(dir);
    let settings = http::Settings {
        model_name: crate::server::resolve_model_name(
            arg("--model-name").as_deref(),
            arg("--served-model-name").as_deref(),
            model_dir,
        ),
        max_seq_len,
        default_max_tokens: arg("--max-tokens").and_then(|s| s.parse().ok()),
        temperature,
        top_p,
        top_k,
        eos_ids: cfg.eos_token_ids,
        thinking_mode,
        loop_detect,
    };

    Ok(Setup {
        settings,
        lanes,
        prefix_on: prefix_cache_on(arg("--prefix-cache").as_deref()),
        spec_on,
        copy_span_on,
        copy_prefill_on,
        suffix_drafter_on,
        history_drafts_on,
        kv_mode,
        stock_mode,
        draft_dir,
        df2_weight_mode,
        stage_cache,
        port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000),
        tp,
        notices,
    })
}

pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("flint"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family("flint", su.tp, vec![
        crate::family_defaults::resolved("max-batch", su.lanes.to_string()),
        crate::family_defaults::resolved("kv-cache", su.kv_mode.label()),
        crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
        crate::family_defaults::resolved("stock-weights", su.stock_mode.label()),
    ]);
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?}: Kelly-Stall admission/prefill + Sarathi-Serve chunking active (100% lossless)"
    ));

    let dir = Path::new(model_dir);
    let fwd = if su.tp >= 2 {
        let mut boot = super::tp::launch::boot_head(args, dir, su.tp, su.stock_mode, su.stage_cache)?;
        boot.model.kv_mode = su.kv_mode;
        let df2 = match su.draft_dir.as_deref() {
            Some(dd) => {
                let d = super::dflash2::FlintDFlash2::load(dd, &boot.model, su.df2_weight_mode)?;
                boot.model.tap_layers = d.geom.tap_layers.clone();
                crate::tel::set_boot(su.tp, d.block);
                metrics::set(&metrics::DFLASH2_ENGAGED, 1);
                metrics::set(&metrics::DFLASH2_BLOCK, d.block as u64);
                Some(d)
            }
            None => {
                crate::tel::set_boot(su.tp, 0);
                None
            }
        };
        crate::boot_report::notice(&format!(
            "flint TP={}: {}; kv={}",
            boot.world,
            boot.describe,
            boot.model.kv_mode.label(),
        ));
        super::model::serve::GpuForward::start_model_with_opts(
            boot.model,
            df2,
            dir,
            su.lanes,
            su.settings.max_seq_len,
            su.prefix_on,
            su.spec_on,
            su.copy_span_on,
            su.copy_prefill_on,
            su.suffix_drafter_on,
            su.history_drafts_on,
        )?
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let mut model = super::model::GpuModel::load_rank_opts(dir, &dev, None, su.stock_mode, su.stage_cache)?;
        model.kv_mode = su.kv_mode;
        let df2 = match su.draft_dir.as_deref() {
            Some(dd) => {
                let d = super::dflash2::FlintDFlash2::load(dd, &model, su.df2_weight_mode)?;
                model.tap_layers = d.geom.tap_layers.clone();
                crate::tel::set_boot(1, d.block);
                metrics::set(&metrics::DFLASH2_ENGAGED, 1);
                metrics::set(&metrics::DFLASH2_BLOCK, d.block as u64);
                Some(d)
            }
            None => {
                crate::tel::set_boot(1, 0);
                None
            }
        };
        super::model::serve::GpuForward::start_model_with_opts(
            model,
            df2,
            dir,
            su.lanes,
            su.settings.max_seq_len,
            su.prefix_on,
            su.spec_on,
            su.copy_span_on,
            su.copy_prefill_on,
            su.suffix_drafter_on,
            su.history_drafts_on,
        )?
    };
    serve_with(args, model_dir, Arc::new(fwd))
}

pub fn serve_with(args: &[String], model_dir: &str, forward: Arc<dyn Forward>) -> Result<()> {
    let dir = Path::new(model_dir);
    let tok = Arc::new(
        QwenTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).context("tokenizer.json")?,
    );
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
    let has_df2 = su.draft_dir.is_some();
    let (lanes, ctx, model, port, prefix_on, kv_mode, spec_on, tp) = (
        su.lanes,
        su.settings.max_seq_len,
        su.settings.model_name.clone(),
        su.port,
        su.prefix_on,
        su.kv_mode,
        su.spec_on,
        su.tp,
    );
    let otel_sink = crate::otel::sink_from_args(args, &model, Some(tp.max(1) as u32))?;
    let app = Arc::new(http::App {
        settings: su.settings,
        tok,
        forward,
        created,
        otel: otel_sink.clone(),
    });
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5, 18, 19], "flint")?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("tokio runtime")?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let listener = crate::server::http_listen(port).await;
        let url = listener
            .local_addr()
            .map_or_else(|_| format!("http://0.0.0.0:{port}"), |a| format!("http://{a}"));
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "flint",
            model: &model,
            tp: tp.max(1) as u32,
            ctx,
            batch: lanes,
            kv: kv_mode.label(),
            prefix: if prefix_on { "on" } else { "off" },
            mtp: if spec_on { "on" } else { "off" },
            spec: if has_df2 { "dflash2+copyspan" } else if spec_on { "copyspan+suffix" } else { "plain" },
            port,
            url,
        });
        crate::kv_vmm::bind_notice();
        axum::serve(listener, http::router(app)).tcp_nodelay(true).await.context("axum serve")
    })
}
