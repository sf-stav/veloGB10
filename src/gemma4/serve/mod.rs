//! `gemma4::serve` — Production OpenAI-compatible HTTP server & CLI setup for the Gemma 4 family
//! (`--server --model-dir <gemma4 pack> [--tp 1|2|3|4|6|8] [--draft-dir <DFlash/DFlash2>]`).
//!
//! Features:
//! - Routes before `is_exl3_pack` in `src/cli/serve.rs` so EXL3 Gemma 4 packs (`igor255/*`) are
//!   served natively by the Gemma 4 engine.
//! - Multi-lane concurrent batching (`--max-batch 1..=16`) over contiguous `KvPool` + CUDA Graphs.
//! - SSE streaming (`stream: true`) via `StreamParser` emitting OpenAI `reasoning_content`,
//!   `tool_calls`, and `content` deltas cleanly without leaking control tags.
//! - Head-only 550M Vision Tower encoding + bidirectional vision span attention.
//! - Config-driven DFlash / DFlash2 block-diffusion speculative decoding with vocab-parallel
//!   acceptance & Prometheus acceptance metrics.
//! - Exact prefix-cache snapshots (`--prefix-cache on`, default on) synced across TP peers.

use crate::copy_span::{CopySpan, CopySpanCfg};
use crate::gemma4::chat::parse::{parse_full, ParseEvent, StreamParser};
use crate::gemma4::chat::request::{prepare_request, prompt_opens_thought, render_template};
use crate::gemma4::chat::special::{BOI_ID, EOI_ID, IMAGE_ID};
use crate::gemma4::config::Gemma4Config;
use crate::gemma4::gpu::dp;
use crate::gemma4::model::{G4KvMode, G4Model, G4Work, KvSnapshot, Seg, TapTarget};
use crate::gemma4::spec::{accept_greedy, DFlashDrafter, SpecOpts};
use crate::gemma4::tp::{Op, SampleParams};
use crate::gemma4::vision::{decode_and_prepare_image, splice_image_tokens, VisionTower, DEFAULT_VISUAL_BUDGET};
use crate::tokenizer::QwenTokenizer;
use anyhow::{Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::wrappers::ReceiverStream;

pub const DEFAULT_LANES: usize = 4;
pub const MAX_LANES: usize = 16;
pub const DEFAULT_CTX: usize = 262_144;
/// Deterministic prefix-cache budget (mirrored in `tp::launch::node_loop` so all ranks evict in exact lockstep):
/// cap both entry count and total cached prefix tokens so 128K/192K prefill benchmarks neither blow up host RAM
/// nor spend extra TTFT copying multi-GiB KV snapshots.
pub const PREFIX_CACHE_MAX_ENTRIES: usize = 16;
pub const PREFIX_CACHE_MAX_TOKENS: usize = 65_536;

pub static REQUESTS_TOTAL: AtomicU64 = AtomicU64::new(0);
pub static TOKENS_GENERATED: AtomicU64 = AtomicU64::new(0);
pub static VELO_FABRIC_WORLD: AtomicU64 = AtomicU64::new(1);
pub static VELO_FABRIC_DUAL_RAIL: AtomicU64 = AtomicU64::new(0);
pub static GRAPH_CAPTURES: AtomicU64 = AtomicU64::new(0);
pub static GRAPH_REPLAYS: AtomicU64 = AtomicU64::new(0);
pub static SPEC_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static SPEC_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPY_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static COPY_DRAFTED: AtomicU64 = AtomicU64::new(0);
pub static COPY_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static COPY_PREFILL_STEPS: AtomicU64 = AtomicU64::new(0);
pub static COPY_PREFILL_ACCEPTED: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_HITS: AtomicU64 = AtomicU64::new(0);

pub fn is_gemma4_pack(dir: &str) -> bool {
    Gemma4Config::is_gemma4_dir(Path::new(dir))
}

pub fn prefix_cache_on(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("off" | "0" | "false" | "no"))
}

pub fn default_sampling(dir: &Path) -> (f32, f32, usize) {
    let v: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let g = |k: &str| v.as_ref().and_then(|x| x.get(k)).and_then(Value::as_f64);
    (g("temperature").unwrap_or(1.0) as f32, g("top_p").unwrap_or(0.95) as f32, g("top_k").unwrap_or(64.0) as usize)
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub model_name: String,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub image_max_tokens: usize,
    pub default_thinking: bool,
    pub loop_detect: Option<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOpts {
    pub enabled: bool,
    pub min_n: usize,
    pub max_w: usize,
    pub start_w: usize,
    pub yield_gate: bool,
    pub prefill_asked: bool,
    pub prefill_on: bool,
    pub prefill_max_rows: usize,
    pub prefill_min_run: usize,
    pub prefill_priced: bool,
    pub lanes_on: bool,
}

impl CopyOpts {
    pub fn resolve(args: &[String], is_moe: bool) -> Self {
        let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
        let opt_set = |name: &'static str| crate::opts::lookup(name).and_then(crate::opts::get);
        let get_str = |name: &'static str, flag: &str| arg(flag).or_else(|| opt_set(name));
        let get_usize = |name: &'static str, flag: &str| {
            get_str(name, flag).and_then(|s| s.parse::<usize>().ok())
        };

        let raw_cs = get_str("copy-span", "--copy-span");
        let enabled = !matches!(raw_cs.as_deref(), Some("0" | "off" | "false" | "no"));

        let min_n = get_usize("copy-span-min-n", "--copy-span-min-n")
            .unwrap_or(crate::copy_span::DEFAULT_MIN_N)
            .clamp(1, 1024);

        let default_max_w = if is_moe { 15 } else { 31 };
        let max_w = get_usize("copy-span-max-w", "--copy-span-max-w")
            .unwrap_or(default_max_w)
            .clamp(1, 31);

        let default_start_w = if is_moe { 4 } else { 8 };
        let start_w = get_usize("copy-span-start-w", "--copy-span-start-w")
            .unwrap_or(default_start_w)
            .clamp(1, max_w);

        let yield_gate = matches!(
            get_str("copy-span-yield-gate", "--copy-span-yield-gate").as_deref(),
            Some("1" | "on" | "true" | "yes")
        );

        let prefill_raw = get_str("copy-span-prefill", "--copy-span-prefill");
        let prefill_bare = args.iter().enumerate().any(|(i, a)| {
            a == "--copy-span-prefill"
                && args.get(i + 1).map_or(true, |nx| nx.starts_with("--"))
        });
        let prefill_asked = prefill_bare
            || matches!(prefill_raw.as_deref(), Some("1" | "on" | "true" | "yes"));
        let prefill_on = enabled && prefill_asked;

        let prefill_max_rows = get_usize("copy-span-prefill-max-rows", "--copy-span-prefill-max-rows")
            .unwrap_or(crate::copy_prefill::CPV_MAX_ROWS_DEFAULT)
            .clamp(32, 2048);
        let prefill_min_run = get_usize("copy-span-prefill-min-run", "--copy-span-prefill-min-run")
            .unwrap_or(0);
        let prefill_priced = !matches!(
            get_str("copy-span-prefill-price", "--copy-span-prefill-price").as_deref(),
            Some("0" | "off" | "false" | "no")
        );

        let raw_lanes = get_str("copy-span-lanes", "--copy-span-lanes");
        let lanes_on = enabled
            && match raw_lanes.as_deref() {
                Some("1" | "on" | "true" | "yes") => true,
                Some("0" | "off" | "false" | "no") => false,
                _ => !is_moe,
            };

        Self {
            enabled,
            min_n,
            max_w,
            start_w,
            yield_gate,
            prefill_asked,
            prefill_on,
            prefill_max_rows,
            prefill_min_run,
            prefill_priced,
            lanes_on,
        }
    }

    pub fn describe(&self) -> String {
        if !self.enabled {
            return "copy-span: OFF (--copy-span off)".into();
        }
        let t2 = if self.prefill_on {
            format!(
                "Tier 2 prefill stretch ON (32/160/512..{} rows, min_run={}, ECHOPRICE={})",
                self.prefill_max_rows,
                self.prefill_min_run,
                if self.prefill_priced { "on" } else { "off" }
            )
        } else {
            "Tier 2 prefill stretch OFF (pass --copy-span-prefill on)".into()
        };
        format!(
            "copy-span: Tier 1 ON (min_n={}, start_w={}, max_w={}, lanes={}, yield_gate={}); {t2}",
            self.min_n,
            self.start_w,
            self.max_w,
            if self.lanes_on { "on" } else { "off" },
            if self.yield_gate { "on" } else { "off" },
        )
    }
}

pub struct Setup {
    pub settings: Settings,
    pub lanes: usize,
    pub lanes_requested: usize,
    pub prefix_on: bool,
    pub kv_mode: G4KvMode,
    pub suffix_drafter_on: bool,
    pub history_drafts_on: bool,
    pub host: String,
    pub port: u16,
    pub tp: usize,
    pub spec: Option<SpecOpts>,
    pub copy: CopyOpts,
    pub notices: Vec<String>,
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let cfg = Gemma4Config::load(dir)?;
    let mut notices = Vec::new();

    let tp_asked: usize = arg("--tp").and_then(|s| s.parse().ok()).unwrap_or(1);
    let tp = match tp_asked { 0 | 1 => 1, 2 => 2, 3 => 3, 4 | 5 => 4, 6 | 7 => 6, _ => 8 };
    if tp != tp_asked.max(1) {
        notices.push(format!("--tp {tp_asked}: Gemma 4 Velo-Fabric supports TP1/2/3/4/6/8; serving TP={tp}"));
    }

    let default_lanes = if tp >= 2 { 8 } else { DEFAULT_LANES };
    let lanes_requested: usize = arg("--max-batch").map(|s| s.parse()).transpose().context("--max-batch")?.unwrap_or(default_lanes);
    let lanes = lanes_requested.clamp(1, MAX_LANES);
    if lanes != lanes_requested {
        notices.push(format!("--max-batch {lanes_requested}: Gemma 4 server runs at most {MAX_LANES} lanes; booting with {lanes} (extra requests queue)"));
    }

    let window = cfg.text.max_position_embeddings;
    let default_ctx = if tp == 1 { 65_536usize.min(window) } else { DEFAULT_CTX.min(window) };
    let asked_ctx: usize = arg("--max-seq-len").map(|s| s.parse()).transpose().context("--max-seq-len")?.unwrap_or(default_ctx);
    let max_seq_len = asked_ctx.min(window);
    if max_seq_len != asked_ctx {
        notices.push(format!("--max-seq-len {asked_ctx}: trained context is {window}; serving {max_seq_len}"));
    }

    let mtp = crate::opts::lookup("mtp").and_then(crate::opts::get).or_else(|| arg("--mtp")).unwrap_or_else(|| "auto".into());
    let draft_dir = crate::opts::lookup("draft-dir").and_then(crate::opts::get).or_else(|| arg("--draft-dir"));
    let block_override = arg("--df2-block").and_then(|s| s.parse::<usize>().ok());
    let spec = if matches!(mtp.as_str(), "off" | "0" | "false" | "none") {
        None
    } else if let Some(dd) = draft_dir {
        match SpecOpts::resolve(Path::new(&dd), block_override) {
            Ok(s) => Some(s),
            Err(e) => {
                notices.push(format!("--draft-dir {dd}: could not load DFlash/DFlash2 config ({e:#}); serving plain decode"));
                None
            }
        }
    } else {
        None
    };

    let (temperature, top_p, top_k) = default_sampling(dir);
    let default_thinking = !matches!(
        crate::opt_or_arg(args, "--reasoning-effort").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("none" | "off" | "no_think" | "0" | "false")
    );
    let loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    let settings = Settings {
        model_name: crate::server::resolve_model_name(arg("--model-name").as_deref(), arg("--served-model-name").as_deref(), model_dir),
        max_seq_len,
        default_max_tokens: arg("--max-tokens").and_then(|s| s.parse().ok()),
        temperature,
        top_p,
        top_k,
        image_max_tokens: arg("--image-max-tokens").and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or(DEFAULT_VISUAL_BUDGET),
        default_thinking,
        loop_detect,
    };

    let copy = CopyOpts::resolve(args, cfg.text.enable_moe_block);
    notices.push(copy.describe());
    let kv_mode = arg("--kv-cache")
        .or_else(|| crate::opts::lookup("kv-cache").and_then(crate::opts::get))
        .map(|s| G4KvMode::parse(&s))
        .unwrap_or(G4KvMode::Bf12);
    let suffix_drafter_on = !matches!(
        crate::opt_or_arg(args, "--suffix-drafter").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = !matches!(
        crate::opt_or_arg(args, "--history-drafts").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    );

    Ok(Setup {
        settings,
        lanes,
        lanes_requested,
        prefix_on: prefix_cache_on(arg("--prefix-cache").as_deref()),
        kv_mode,
        suffix_drafter_on,
        history_drafts_on,
        host: arg("--host").unwrap_or_else(|| "0.0.0.0".into()),
        port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000),
        tp,
        spec,
        copy,
        notices,
    })
}

fn hash_prefix(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in ids {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct AppState {
    settings: Settings,
    cfg: Gemma4Config,
    tok: Arc<QwenTokenizer>,
    template: String,
    created: i64,
    tx: tokio::sync::mpsc::Sender<WorkReq>,
    worker_alive: Arc<AtomicBool>,
    otel: Option<Arc<crate::otel::OtelSink>>,
    think_markers: Option<crate::think_budget::Markers>,
}

/// Flips `worker_alive` to false on normal exit OR panic unwind so `/health` immediately returns 503.
struct WorkerAliveGuard(Arc<AtomicBool>);
impl Drop for WorkerAliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Cancels a lane immediately when the HTTP response future or stream task is dropped.
struct CancelGuard(Arc<AtomicBool>, bool);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.1 {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

enum TokenMsg {
    Token(u32),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        spec_drafted: usize,
        spec_accepted: usize,
    },
    Err(String),
}

struct WorkReq {
    req_id: u64,
    kind: &'static str,
    stream: bool,
    prompt_ids: Vec<u32>,
    spans: Vec<u32>,
    image_urls: Vec<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: u64,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<crate::json_schema::SchemaMask>>,
    arrived: std::time::Instant,
    cancel: Arc<AtomicBool>,
    out_tx: tokio::sync::mpsc::UnboundedSender<TokenMsg>,
}

#[inline]
fn g4_has_penalties(req: &WorkReq) -> bool {
    crate::sampler::penalties_active(req.repetition_penalty, req.frequency_penalty, req.presence_penalty)
}

fn g4_apply_penalties(
    model: &G4Model,
    ws: &mut G4Work,
    sp: &crate::sampler::SparsePenalties,
) -> Result<()> {
    if let Some(tp) = &model.tp {
        tp.announce(Op::ApplyPenalties {
            rows: sp.rows,
            entries: sp.entries.clone(),
            rep: sp.rep.clone(),
            freq: sp.freq.clone(),
            pres: sp.pres.clone(),
        })?;
    }
    model.apply_penalties_sparse(ws, sp.rows, &sp.entries, &sp.rep, &sp.freq, &sp.pres)
}

fn g4_apply_schema_mask(
    model: &G4Model,
    ws: &mut G4Work,
    rows: usize,
    words: &[u32],
    nw: usize,
    flags: &[i32],
) -> Result<()> {
    if let Some(tp) = &model.tp {
        tp.announce(Op::ApplySchemaMask {
            rows,
            words: words.to_vec(),
            nw,
            flags: flags.to_vec(),
        })?;
    }
    model.apply_schema_mask(ws, rows, words, nw, flags)
}

struct PrefillLane {
    req: WorkReq,
    t_start: std::time::Instant,
    p0: usize,
    prefix_hit: bool,
    img_feats_global: Vec<(usize, Vec<f32>)>,
}

struct ActiveLane {
    req: WorkReq,
    t_start: std::time::Instant,
    t_first: std::time::Instant,
    gen_count: usize,
    spec_steps: usize,
    spec_drafted: usize,
    spec_accepted: usize,
    copy_rounds: usize,
    copy_drafted: usize,
    copy_accepted: usize,
    cpv_steps: usize,
    cpv_rung: usize,
    copy: Option<CopySpan>,
    gen_toks: Vec<u32>,
    prefix_hit: bool,
    step: u64,
    last_tok: u32,
    reprobe: crate::mtp_reprobe::ReProbe,
    spec_ema_ms: f64,
    spec_ema_tok: f64,
    spec_ema_n: usize,
    seed_plain_probe: bool,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<crate::json_schema::SchemaTracker>,
}

fn g4_flush_copy_rec(al: &mut ActiveLane, copy_rec: Option<&mut crate::copy_record::CopyRecord>) {
    if let Some(rec) = copy_rec {
        if let Some(cs) = al.copy.as_mut() {
            cs.flush_record(rec);
        }
        rec.add_reply(&al.req.prompt_ids, &al.gen_toks);
    }
}

fn g4_build_ctx_tail(prompt: &[u32], gen_toks: &[u32], cur_tok: u32) -> Vec<u32> {
    let g_len = gen_toks.len();
    let p_keep = 32_768usize.saturating_sub(g_len).min(prompt.len());
    let p_start = prompt.len() - p_keep;
    let mut ctx_tail = Vec::with_capacity(p_keep + g_len + 1);
    ctx_tail.extend_from_slice(&prompt[p_start..]);
    ctx_tail.extend_from_slice(gen_toks);
    if ctx_tail.last().copied() != Some(cur_tok) {
        ctx_tail.push(cur_tok);
    }
    ctx_tail
}

impl ActiveLane {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.req.cancel.load(Ordering::Relaxed) || self.req.out_tx.is_closed()
    }

    fn send_done(&self, finish_reason: &'static str) {
        let _ = self.req.out_tx.send(TokenMsg::Done {
            finish_reason,
            prompt_tokens: self.req.prompt_ids.len(),
            completion_tokens: self.gen_count,
            spec_drafted: self.spec_drafted,
            spec_accepted: self.spec_accepted,
        });
    }
}

/// Spawn the single-threaded GPU model worker (TP1 or Velo-Fabric TP2/3/4/6/8 head) and bind Axum HTTP.
pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let st_cfg = crate::boot_report::Stage::begin("config");
    let mut su = setup(args, model_dir)?;
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("gemma4"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family("gemma4", su.tp, vec![
        crate::family_defaults::resolved("max-batch", su.lanes.to_string()),
        crate::family_defaults::resolved("kv-cache", su.kv_mode.label()),
        crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
    ]);
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?} --kv-cache {}: Wave 7 Kelly-Stall + non-blocking Sarathi chunked prefill active",
        su.kv_mode.label()
    ));
    let dir = Path::new(model_dir);
    let cfg = Gemma4Config::load(dir)?;
    st_cfg.ok_detail(Some(&format!("gemma4 {}L, TP={}", cfg.text.num_hidden_layers, su.tp)));
    for n in &su.notices {
        crate::boot_report::notice(n);
    }

    let st_tok = crate::boot_report::Stage::begin("tokenizer");
    let tok = Arc::new(QwenTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).context("tokenizer.json")?);
    let template = std::fs::read_to_string(dir.join("chat_template.jinja")).context("read chat_template.jinja")?;
    st_tok.ok_detail(Some(&format!("vocab {}", cfg.text.vocab_size)));

    let st_w = crate::boot_report::Stage::begin("weights");
    let (mut model, drafter, describe) = if su.tp >= 2 {
        let boot = crate::gemma4::tp::launch::boot_head(args, dir, su.tp, su.spec.as_ref())?;
        VELO_FABRIC_WORLD.store(boot.world as u64, Ordering::Relaxed);
        VELO_FABRIC_DUAL_RAIL.store(u64::from(boot.model.tp.as_ref().map_or(false, |t| t.x.dual_on())), Ordering::Relaxed);
        st_w.ok_detail(Some(&format!("TP={} ({})", boot.world, boot.describe)));
        (boot.model, boot.drafter, boot.describe)
    } else {
        let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
        let m = G4Model::load_rank(dir, &dev, None)?;
        st_w.ok_detail(Some(&format!("TP=1 ({})", m.cfg.summary())));
        let d = match &su.spec {
            Some(sp) => {
                let st_d = crate::boot_report::Stage::begin("drafter");
                let dr = DFlashDrafter::load_with_target(&sp.draft_dir, &dev, 0, 1, Some(&m))?;
                st_d.ok_detail(Some(&sp.cfg.describe()));
                Some(dr)
            }
            None => None,
        };
        (m, d, "TP1".into())
    };
    let _ = describe;

    let vision = if cfg.vision.is_some() {
        let st_v = crate::boot_report::Stage::begin("vision");
        let v = VisionTower::load(dir, &model.dev, &cfg)?;
        if let Some(ref vt) = v {
            st_v.ok_detail(Some(&format!("550M ViT {}L on head", vt.layers.len())));
        } else {
            st_v.ok_detail(Some("no vision weights in pack"));
        }
        v
    } else {
        None
    };

    // Allocate workspace, KV pool, and DFlash state SYNCHRONOUSLY before printing SERVING!
    let st_kv = crate::boot_report::Stage::begin("kv");
    model.kv_mode = su.kv_mode;
    if su.tp == 1 {
        let (fit_lanes, fit_ctx, notice) = model.fit_kv_budget(su.lanes, su.settings.max_seq_len);
        if let Some(msg) = notice {
            crate::boot_report::notice(&msg);
        }
        su.lanes = fit_lanes;
        su.settings.max_seq_len = fit_ctx;
    }
    let max_seq_len = su.settings.max_seq_len;
    let max_lanes = su.lanes;
    let mut ws = model.new_work().context("allocate Gemma 4 activation workspace")?;
    let mut kv = model.new_kv_pool(max_lanes, max_seq_len).context("allocate Gemma 4 dual KV pool")?;
    let kv_gb = model.kv_pool_bytes(max_lanes, max_seq_len) as f64 / (1u64 << 30) as f64;
    let mut dflash = match drafter {
        Some(d) => {
            let dw = d.new_work(ws.max_rows).context("allocate DFlash workspace")?;
            let dkv = d.new_kv_pool(max_lanes).context("allocate DFlash KV ring pool")?;
            Some((d, dw, dkv))
        }
        None => None,
    };
    let n_sl = model.cfg.text.layer_types.iter().filter(|&&t| t == crate::gemma4::config::LayerType::Sliding).count();
    let n_gl = model.cfg.text.num_hidden_layers.saturating_sub(n_sl);
    st_kv.ok_detail(Some(&format!("{max_lanes} lanes × {max_seq_len} ctx = {kv_gb:.2} GiB ({n_sl} sliding + {n_gl} global)")));

    let prefix_on = su.prefix_on;
    let img_budget = su.settings.image_max_tokens;
    let active_block = su.spec.as_ref().map(|s| s.active_block).unwrap_or(1);
    let copy_opts = su.copy;
    let suffix_drafter_on = su.suffix_drafter_on;
    let mut copy_rec = if copy_opts.enabled && su.history_drafts_on {
        let tok_bytes = std::fs::read(dir.join("tokenizer.json")).unwrap_or_default();
        let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, cfg.text.vocab_size as u32);
        Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
    } else {
        None
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel::<WorkReq>(128);
    let worker_alive = Arc::new(AtomicBool::new(true));
    let worker_alive_t = worker_alive.clone();
    crate::uma_mem::trim(&model.dev);
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5, 18, 19], "gemma4")?;

    std::thread::Builder::new()
        .name("gemma4-gpu-worker".into())
        .spawn(move || {
            let _alive_guard = WorkerAliveGuard(worker_alive_t);
            // Pin GPU worker off hot Cluster 1 zone0 cores (15..19) and RDMA proxy cores.
            crate::net::pin_thread(5);
            if let Err(e) = model.k.bind_ctx() {
                crate::reprintln!("[gemma4-worker] CUDA context bind failed: {e:#}");
                return;
            }
            crate::copy_prefill::set_max_rows(copy_opts.prefill_max_rows);
            crate::copy_prefill::set_min_run(copy_opts.prefill_min_run);
            crate::copy_prefill::set_priced(copy_opts.prefill_priced);
            crate::copy_prefill::set_state(if copy_opts.prefill_on {
                crate::copy_prefill::State::On
            } else if copy_opts.prefill_asked && !copy_opts.enabled {
                crate::copy_prefill::State::OffNoCopySpan
            } else {
                crate::copy_prefill::State::NotAsked
            });
            let mut copy_cfg = CopySpanCfg::new(copy_opts.min_n);
            copy_cfg.start_w = copy_opts.start_w;
            if copy_opts.yield_gate && dflash.is_some() {
                copy_cfg.yield_w = copy_opts.max_w;
            }
            let mut cpv_price = crate::copy_prefill::Price::default();
            let reprobe_on = crate::opts::var(crate::opt!("mtp-reprobe")).map_or(true, |v| v != "off");
            let reprobe_cfg = if crate::opts::var(crate::opt!("mtp-reprobe-drill")).is_ok() {
                crate::mtp_reprobe::ReProbeCfg::drill()
            } else {
                crate::mtp_reprobe::ReProbeCfg::default()
            };
            let mut engine_ema_plain = 0.0f64;
            let eos = model.cfg.text.eos_token_ids.clone();
            let mut active: Vec<Option<ActiveLane>> = (0..max_lanes).map(|_| None).collect();
            let mut prefilling: Vec<Option<PrefillLane>> = (0..max_lanes).map(|_| None).collect();
            let mut pending: std::collections::VecDeque<WorkReq> = std::collections::VecDeque::new();
            let mut rx_closed = false;
            if model.tp.is_some() {
                crate::kv_vmm::note_tp_role();
            }
            let mut prefix_pool: crate::prefix_pool::Pool<(u64, u64, KvSnapshot)> =
                crate::prefix_pool::Pool::new(crate::prefix_pool::cap_bytes_from_opts(8));

            let log_done = |al: &ActiveLane, fr: &str| {
                let total_s = al.t_start.elapsed().as_secs_f64();
                let ttft_s = al.t_first.duration_since(al.t_start).as_secs_f64();
                let dec_s = al.t_first.elapsed().as_secs_f64().max(1e-6);
                let dec_tps = if al.gen_count > 1 { (al.gen_count - 1) as f64 / dec_s } else { 0.0 };
                let spec_s = if al.spec_steps > 0 {
                    let rate = (al.spec_accepted as f64) / (al.spec_drafted.max(1) as f64) * 100.0;
                    let avg = (al.spec_accepted + al.spec_steps) as f64 / al.spec_steps as f64;
                    format!(" spec={avg:.2} tok/step ({rate:.0}% acc)")
                } else {
                    String::new()
                };
                let copy_s = if al.copy_rounds > 0 || al.cpv_steps > 0 {
                    let rate = (al.copy_accepted as f64) / (al.copy_drafted.max(1) as f64) * 100.0;
                    let cpv_tag = if al.cpv_steps > 0 { format!(", {} cpv", al.cpv_steps) } else { String::new() };
                    format!(" copy={}/{} ({rate:.0}% acc{cpv_tag})", al.copy_accepted, al.copy_drafted)
                } else {
                    String::new()
                };
                let pfx_s = if al.prefix_hit { " prefix=hit" } else { "" };
                crate::rprintln!(
                    "[gemma4] req #{} {} stream={} prompt={} gen={} ttft={:.2}s decode={:.1} tok/s total={:.2}s{spec_s}{copy_s}{pfx_s} finish={fr}",
                    al.req.req_id, al.req.kind, al.req.stream, al.req.prompt_ids.len(), al.gen_count, ttft_s, dec_tps, total_s
                );
            };

            loop {
                // 1. Drain newly arrived requests into `pending` (blocking only when completely idle)
                let has_work = active.iter().any(Option::is_some)
                    || prefilling.iter().any(Option::is_some)
                    || !pending.is_empty();
                if !has_work {
                    if rx_closed { break; }
                    match rx.blocking_recv() {
                        Some(r) => pending.push_back(r),
                        None => break,
                    }
                }
                while !rx_closed {
                    match rx.try_recv() {
                        Ok(r) => pending.push_back(r),
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => { rx_closed = true; break; }
                    }
                }
                crate::thermal::pace();
                if !prefix_pool.is_empty() {
                    let deficit = crate::prefix_pool::uma_pressure_deficit_live();
                    if deficit > 0 {
                        let evicted = prefix_pool.evict_for_pressure(deficit);
                        if !evicted.is_empty() {
                            let keys: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
                            drop(evicted);
                            if let Some(tp) = &model.tp {
                                let _ = tp.announce(Op::SnapEvict { keys });
                            }
                            crate::uma_mem::trim(&model.dev);
                        }
                    }
                }

                // 2. Admit queued requests into free lanes (Wave 7 C42: Kelly-Stall priority vs FIFO)
                let sched_pol = crate::kelly_sched::sched_policy();
                let chunk_mode = crate::kelly_sched::chunked_prefill_mode();
                let now = std::time::Instant::now();
                while !pending.is_empty() {
                    let Some(lane) = (0..max_lanes).find(|&i| active[i].is_none() && prefilling[i].is_none()) else {
                        break;
                    };
                    let Some(pick) = crate::kelly_sched::pick_admission_idx(
                        pending.len(),
                        sched_pol,
                        now,
                        |i| (pending[i].prompt_ids.len(), pending[i].arrived),
                    ) else { break };
                    let mut req = pending.remove(pick).unwrap();
                    if req.cancel.load(Ordering::Relaxed) || req.out_tx.is_closed() {
                        crate::rprintln!("[gemma4] req #{} {} cancelled before prefill", req.req_id, req.kind);
                        continue;
                    }
                    let t_start = std::time::Instant::now();
                    let mut prefix_hit = false;
                    let admit_res = (|| -> Result<Option<(usize, Vec<(usize, Vec<f32>)>)>> {
                        let mut img_feats_global: Vec<(usize, Vec<f32>)> = Vec::new();
                        if !req.image_urls.is_empty() {
                            let vt = vision.as_ref().context("image input provided but vision tower is not loaded")?;
                            let vc = model.cfg.vision.as_ref().context("missing vision_config")?;
                            let mut preps = Vec::with_capacity(req.image_urls.len());
                            for u in &req.image_urls {
                                preps.push(decode_and_prepare_image(u, vc, img_budget)?);
                            }
                            let counts: Vec<usize> = preps.iter().map(|p| p.grid.num_soft_tokens()).collect();
                            let (exp_ids, exp_spans, splices) = splice_image_tokens(
                                &req.prompt_ids, &counts, BOI_ID, IMAGE_ID, EOI_ID,
                            )?;
                            req.prompt_ids = exp_ids;
                            req.spans = exp_spans;
                            for (p, (r0, _)) in preps.iter().zip(splices) {
                                if req.cancel.load(Ordering::Relaxed) || req.out_tx.is_closed() {
                                    return Ok(None);
                                }
                                let f = vt.encode(p)?;
                                img_feats_global.push((r0, f));
                            }
                        }

                        // Cross-lane VL-safe prefix pool lookup (cost-weighted PFXPOOL3 + image-URL digest)
                        let img_refs: Vec<&[u8]> = req.image_urls.iter().map(|s| s.as_bytes()).collect();
                        let img_digest = crate::prefix_pool::hash_vl_tag(&img_refs);
                        let mut p0 = 0usize;
                        kv.pos[lane] = 0;
                        if let Some((_, _, dkv)) = dflash.as_mut() { dkv.ctx_len[lane] = 0; }
                        if prefix_on && req.prompt_ids.len() >= 64 {
                            let end = req.prompt_ids.len() - 1;
                            if let Some((idx, plen)) = prefix_pool.lookup_matching(&req.prompt_ids, end, |&(_, d, _)| d == img_digest) {
                                prefix_pool.touch(idx);
                                let (key, _, snap) = &prefix_pool.get(idx).unwrap().buf;
                                let key = *key;
                                if let Some(tp) = &model.tp { tp.announce(Op::SnapRestore { lane, key })?; }
                                kv.restore_snapshot(&model.dev, lane, snap)?;
                                if let (Some((d, _, dkv)), Some(ds)) = (dflash.as_mut(), snap.dflash.as_ref()) {
                                    dkv.restore_snapshot(&d.dev, lane, ds)?;
                                }
                                p0 = plen;
                                prefix_hit = true;
                                PREFIX_HITS.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Ok(Some((p0, img_feats_global)))
                    })();
                    match admit_res {
                        Ok(None) => crate::rprintln!("[gemma4] req #{} {} cancelled during admit", req.req_id, req.kind),
                        Ok(Some((p0, img_feats_global))) => {
                            prefilling[lane] = Some(PrefillLane { req, t_start, p0, prefix_hit, img_feats_global });
                        }
                        Err(e) => {
                            crate::reprintln!("[gemma4] req #{} admit ERROR: {e:#}", req.req_id);
                            let _ = req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                        }
                    }
                }

                // 2b. Non-blocking chunked prefill: run ONE chunk of the highest-priority prefilling lane!
                // Wave 7 C42 Kelly-Stall lane pick + C32a Sarathi adaptive chunk (2048 solo -> 256/128 under active decode)!
                let n_dec_now = active.iter().filter(|a| a.is_some()).count();
                let pf_cands: Vec<(usize, usize, f64)> = prefilling
                    .iter()
                    .enumerate()
                    .filter_map(|(i, o)| o.as_ref().map(|pf| {
                        (i, pf.req.prompt_ids.len().saturating_sub(pf.p0), now.saturating_duration_since(pf.req.arrived).as_secs_f64())
                    }))
                    .collect();
                let mut pf_elapsed_ms = 0.0f64;
                if let Some(lane) = crate::kelly_sched::pick_prefill_lane(&pf_cands, sched_pol) {
                    let t_pf_chunk = std::time::Instant::now();
                    let mut pf = prefilling[lane].take().unwrap();
                    if pf.req.cancel.load(Ordering::Relaxed) || pf.req.out_tx.is_closed() {
                        crate::rprintln!("[gemma4] req #{} {} cancelled during prefill", pf.req.req_id, pf.req.kind);
                    } else {
                        let chunk_sz = crate::kelly_sched::prefill_chunk_size(chunk_mode, ws.max_rows, 512, n_dec_now);
                        let p0 = pf.p0;
                        let m = pf.req.prompt_ids.len().saturating_sub(p0).min(chunk_sz).max(1);
                        let is_last = p0 + m >= pf.req.prompt_ids.len();
                        let step_res = (|| -> Result<Option<u32>> {
                            let out = if is_last { vec![m - 1] } else { vec![] };
                            let sp_slice = if pf.req.spans.len() == pf.req.prompt_ids.len() {
                                pf.req.spans[p0..p0 + m].to_vec()
                            } else {
                                vec![]
                            };
                            let chunk_imgs: Vec<(usize, Vec<f32>)> = pf.img_feats_global
                                .iter()
                                .filter(|(r0, _)| *r0 >= p0 && *r0 < p0 + m)
                                .map(|(r0, f)| (r0 - p0, f.clone()))
                                .collect();
                            let want_taps = dflash.as_ref().map_or(false, |(d, _, _)| {
                                p0 + m > pf.req.prompt_ids.len().saturating_sub(d.cfg.sliding_window)
                            });
                            if let Some(tp) = &model.tp {
                                tp.announce(Op::Forward {
                                    segs: vec![(lane, p0, m)],
                                    ids: pf.req.prompt_ids[p0..p0 + m].to_vec(),
                                    spans: sp_slice.clone(),
                                    out: out.clone(),
                                    img: chunk_imgs.clone(),
                                    taps: want_taps,
                                })?;
                            }
                            let taps = if want_taps {
                                dflash.as_ref().map(|(d, dw, _)| TapTarget {
                                    layer_ids: &d.cfg.target_layer_ids,
                                    dst_ptr: dp(&dw.taps_bf16),
                                })
                            } else {
                                None
                            };
                            model.forward(
                                &mut ws, &mut kv, &[Seg { lane, p0, m }],
                                &pf.req.prompt_ids[p0..p0 + m], &sp_slice, &out, &chunk_imgs, taps,
                            )?;
                            kv.pos[lane] = p0 + m;
                            if want_taps {
                                if let Some((d, dw, dkv)) = dflash.as_mut() {
                                    if let Some(tp) = &model.tp { tp.announce(Op::DFlashIngest { lane, n_rows: m, pos0: p0 })?; }
                                    d.ingest_taps(&model, &mut ws, dw, dkv, lane, m, p0)?;
                                }
                            }
                            pf.p0 = p0 + m;
                            if !is_last {
                                return Ok(None);
                            }
                            let first_samp = [SampleParams {
                                temperature: pf.req.temperature,
                                top_p: pf.req.top_p,
                                min_p: pf.req.min_p,
                                top_k: pf.req.top_k,
                                seed: pf.req.seed,
                            }];
                            if let Some(sm) = pf.req.schema.as_ref() {
                                let tr = crate::json_schema::SchemaTracker::new(sm.clone());
                                if let Some((words, flags, nw)) = crate::json_schema::pack_row_bitsets(
                                    &[tr.allowed_bitset()],
                                    model.cfg.text.vocab_size,
                                ) {
                                    g4_apply_schema_mask(&model, &mut ws, 1, &words, nw, &flags)?;
                                }
                            }
                            if let Some(tp) = &model.tp {
                                let prev = tp.last.borrow().clone();
                                tp.announce(Op::Sample { params: first_samp.to_vec(), check: prev })?;
                            }
                            let picked = model.sample(&mut ws, &first_samp)?;
                            if let Some(tp) = &model.tp { *tp.last.borrow_mut() = picked.clone(); }
                            Ok(Some(picked[0]))
                        })();

                        match step_res {
                            Ok(None) => {
                                prefilling[lane] = Some(pf);
                            }
                            Ok(Some(first_tok)) => {
                                let mut req = pf.req;
                                let mut think_budget = req.think_budget.take();
                                let first_tok = crate::think_budget::filter_tok(&mut think_budget, first_tok);
                                let mut schema = req.schema.clone().map(crate::json_schema::SchemaTracker::new);
                                let first_schema_done = schema.as_mut().map_or(false, |st| {
                                    !matches!(st.step(first_tok), crate::json_schema::SchemaStep::Continue)
                                });
                                let t_start = pf.t_start;
                                let prefix_hit = pf.prefix_hit;
                                let t_first = std::time::Instant::now();
                                TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                let send_ok = req.out_tx.send(TokenMsg::Token(first_tok)).is_ok();
                                if prefix_on && prefix_pool.on() && req.prompt_ids.len() >= 64 && kv.pos[lane] <= PREFIX_CACHE_MAX_TOKENS {
                                    let snap_len = req.prompt_ids.len() - 1;
                                    let img_refs: Vec<&[u8]> = req.image_urls.iter().map(|s| s.as_bytes()).collect();
                                    let img_digest = crate::prefix_pool::hash_vl_tag(&img_refs);
                                    let key = hash_prefix(&req.prompt_ids[..snap_len]) ^ img_digest;
                                    let already = prefix_pool
                                        .lookup_matching(&req.prompt_ids[..snap_len], snap_len, |&(k, d, _)| k == key && d == img_digest)
                                        .is_some();
                                    if !already {
                                        if let Ok(mut snap) = kv.save_snapshot(&model.dev, lane) {
                                            if let Some((d, _, dkv)) = dflash.as_ref() {
                                                if let Ok(ds) = dkv.save_snapshot(&d.dev, lane) {
                                                    snap.dflash = Some(ds);
                                                }
                                            }
                                            let sbytes = snap.bytes();
                                            if let Some(evicted) = prefix_pool.make_room(sbytes, snap_len) {
                                                let mut ev_keys: Vec<u64> = evicted.iter().map(|e| e.buf.0).collect();
                                                while prefix_pool.len() >= PREFIX_CACHE_MAX_ENTRIES {
                                                    let popped = prefix_pool.pop_lru();
                                                    if popped.is_empty() { break; }
                                                    ev_keys.extend(popped.iter().map(|e| e.buf.0));
                                                }
                                                drop(evicted);
                                                if !ev_keys.is_empty() {
                                                    if let Some(tp) = &model.tp {
                                                        let _ = tp.announce(Op::SnapEvict { keys: ev_keys });
                                                    }
                                                }
                                                if let Some(tp) = &model.tp {
                                                    let _ = tp.announce(Op::SnapSave { lane, key });
                                                }
                                                let replaced = prefix_pool.insert(req.prompt_ids[..snap_len].to_vec(), sbytes, (key, img_digest, snap));
                                                if !replaced.is_empty() {
                                                    let rk: Vec<u64> = replaced.iter().map(|e| e.buf.0).collect();
                                                    drop(replaced);
                                                    if let Some(tp) = &model.tp {
                                                        let _ = tp.announce(Op::SnapEvict { keys: rk });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let copy = if copy_opts.enabled {
                                    if let Some(rec) = copy_rec.as_mut() {
                                        rec.add_prompt(&req.prompt_ids);
                                    }
                                    let mut init_ctx = Vec::with_capacity(req.prompt_ids.len() + 1);
                                    init_ctx.extend_from_slice(&req.prompt_ids);
                                    init_ctx.push(first_tok);
                                    Some(CopySpan::new(&init_ctx, copy_cfg))
                                } else {
                                    None
                                };
                                let mut al = ActiveLane {
                                    req,
                                    t_start,
                                    t_first,
                                    gen_count: 1,
                                    spec_steps: 0,
                                    spec_drafted: 0,
                                    spec_accepted: 0,
                                    copy_rounds: 0,
                                    copy_drafted: 0,
                                    copy_accepted: 0,
                                    cpv_steps: 0,
                                    cpv_rung: 0,
                                    copy,
                                    gen_toks: vec![first_tok],
                                    prefix_hit,
                                    step: 1,
                                    last_tok: first_tok,
                                    reprobe: crate::mtp_reprobe::ReProbe::new(&reprobe_cfg),
                                    spec_ema_ms: 0.0,
                                    spec_ema_tok: 0.0,
                                    spec_ema_n: 0,
                                    seed_plain_probe: false,
                                    think_budget,
                                    schema,
                                };
                                if !send_ok || al.is_cancelled() {
                                    g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                    log_done(&al, "cancelled");
                                } else if first_schema_done || eos.contains(&first_tok) || 1 >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                    let fr = if first_schema_done || eos.contains(&first_tok) { "stop" } else { "length" };
                                    g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                    log_done(&al, fr);
                                    al.send_done(fr);
                                } else {
                                    active[lane] = Some(al);
                                }
                            }
                            Err(e) => {
                                crate::reprintln!("[gemma4] req #{} prefill ERROR: {e:#}", pf.req.req_id);
                                let _ = pf.req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                            }
                        }
                    }
                    pf_elapsed_ms = t_pf_chunk.elapsed().as_secs_f64() * 1000.0;
                }

                // Multi-lane decode fairness burst (matching Ling-3.2): when a long-context prefill
                // chunk took >= 150 ms alongside active decoders, grant up to 6 time-bounded decode
                // rounds (<= pf_elapsed_ms) before taking the next prefill chunk!
                let max_decode_rounds: usize = if pf_elapsed_ms >= 150.0 { 6 } else { 1 };
                let t_dec_burst = std::time::Instant::now();
                for dec_round in 0..max_decode_rounds {
                    if dec_round > 0 {
                        if t_dec_burst.elapsed().as_secs_f64() * 1000.0 >= pf_elapsed_ms {
                            break;
                        }
                        while !rx_closed {
                            match rx.try_recv() {
                                Ok(r) => pending.push_back(r),
                                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => { rx_closed = true; break; }
                            }
                        }
                    }

                // Reap any active lanes whose client disconnected or hit Stop before launching GPU work
                for slot in active.iter_mut() {
                    if let Some(al) = slot.as_ref() {
                        if al.is_cancelled() {
                            let mut al = slot.take().unwrap();
                            g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                            log_done(&al, "cancelled");
                        }
                    }
                }

                // 3. Step all active lanes together!
                let live_lanes: Vec<usize> = active.iter().enumerate().filter_map(|(i, a)| a.as_ref().map(|_| i)).collect();
                if live_lanes.is_empty() { break; }

                // Lone-lane speculative cascade:
                //   Tier 2: COPYPF1 + ECHOPRICE prefill-width copy stretch (32/160/512..max_rows, 0-copy rollback)
                //   Tier 1: WIDEVERIFY1 CUDA-graphed decode copy round (1..=31 tokens, 100% decode bit-exact)
                //   Neural: DFlash / DFlash2 block-diffusion speculative step (coupled Gumbel-Max lossless)
                if live_lanes.len() == 1 {
                    let lane = live_lanes[0];
                    let pos0 = kv.pos[lane];
                    let (anchor, samp0, depth_cap, has_images, lane_has_pen) = {
                        let al = active[lane].as_ref().unwrap();
                        let rem_gen = al.req.max_tokens.saturating_sub(al.gen_count);
                        let cap = if al.schema.is_some() {
                            0
                        } else {
                            crate::think_budget::clamp_drafts(
                                rem_gen.saturating_sub(1).min(max_seq_len.saturating_sub(pos0 + 2)),
                                al.think_budget.as_ref(),
                            )
                        };
                        (
                            al.last_tok,
                            SampleParams {
                                temperature: al.req.temperature,
                                top_p: al.req.top_p,
                                min_p: al.req.min_p,
                                top_k: al.req.top_k,
                                seed: al.req.seed.wrapping_add(al.step),
                            },
                            cap,
                            !al.req.image_urls.is_empty(),
                            g4_has_penalties(&al.req),
                        )
                    };
                    let dflash_synced = dflash
                        .as_ref()
                        .map_or(false, |(_, _, dkv)| dkv.ctx_len[lane] == pos0);

                    // ---- Tier 2: COPYPF1 + ECHOPRICE prefill-width copy stretch ----
                    if copy_opts.prefill_on && depth_cap > 0 && !lane_has_pen {
                        let cpv_plan = active[lane].as_ref().unwrap().copy.as_ref().and_then(|cs| {
                            if cs.cursor().is_none() {
                                return None;
                            }
                            let top_cap = crate::copy_prefill::schedule_top(ws.max_rows, copy_opts.prefill_max_rows);
                            let src_left = cs.cursor_left();
                            let run = cs.cursor_run();
                            let lane_rung = active[lane].as_ref().unwrap().cpv_rung;
                            let want = crate::copy_prefill::expected_want(run, cs.copy_len_hist());
                            let (picked_rung, pays) = if copy_opts.prefill_priced {
                                crate::copy_prefill::priced_pick(&cpv_price, lane_rung, want, |g| {
                                    crate::copy_prefill::offered_len(g, top_cap, ws.max_rows, src_left, depth_cap)
                                })
                            } else {
                                (lane_rung, true)
                            };
                            let offer_n = crate::copy_prefill::offered_len(
                                picked_rung,
                                top_cap,
                                ws.max_rows,
                                src_left,
                                depth_cap,
                            );
                            let facts = crate::copy_prefill::Facts {
                                on: true,
                                solo: true,
                                plain_step: false,
                                cursor_live: true,
                                in_prefill: false,
                                penalized: false,
                                logprobs: false,
                                image: has_images,
                                tap_ok: true,
                                scratch_ok: true,
                                n: offer_n,
                                run,
                                min_run: copy_opts.prefill_min_run,
                                pays,
                            };
                            Some((picked_rung, crate::copy_prefill::decide(&facts)))
                        });

                        if let Some((picked_rung, dec)) = cpv_plan {
                            match dec {
                                crate::copy_prefill::Decision::Skip(sk) => {
                                    crate::copy_prefill::count_skip(sk);
                                }
                                crate::copy_prefill::Decision::NotApplicable => {}
                                crate::copy_prefill::Decision::Take(n_offer) => {
                                    let prop = active[lane]
                                        .as_mut()
                                        .unwrap()
                                        .copy
                                        .as_mut()
                                        .and_then(|cs| cs.propose_span(n_offer));
                                    if let Some(prop) = prop {
                                        let n_drafted = prop.tokens.len();
                                        let mut verify_toks = Vec::with_capacity(n_drafted + 1);
                                        verify_toks.push(anchor);
                                        verify_toks.extend_from_slice(&prop.tokens);
                                        let t_cpv = std::time::Instant::now();
                                        let cpv_res = (|| -> Result<(Vec<u32>, usize, usize)> {
                                            if let Some(tp) = &model.tp {
                                                let prev = tp.last.borrow().clone();
                                                tp.announce(Op::CopyPrefillVerify {
                                                    lane,
                                                    pos0,
                                                    ids: verify_toks.clone(),
                                                    samp0,
                                                    taps: dflash_synced,
                                                    check: prev,
                                                })?;
                                                crate::copy_prefill::count_tp_lockstep();
                                            }
                                            let taps = if dflash_synced {
                                                dflash.as_ref().map(|(d, dw, _)| TapTarget {
                                                    layer_ids: &d.cfg.target_layer_ids,
                                                    dst_ptr: dp(&dw.taps_bf16),
                                                })
                                            } else {
                                                None
                                            };
                                            let (n_acc, bonus, judged) = model.copy_prefill_verify(
                                                &mut ws, &mut kv, lane, pos0, &verify_toks, samp0, taps,
                                            )?;
                                            if let Some(tp) = &model.tp {
                                                *tp.last.borrow_mut() = vec![bonus];
                                            }
                                            let n_commit = n_acc + 1;
                                            if dflash_synced {
                                                if let Some((d, dw, dkv)) = dflash.as_mut() {
                                                    if let Some(tp) = &model.tp {
                                                        tp.announce(Op::DFlashIngest { lane, n_rows: n_commit, pos0 })?;
                                                    }
                                                    d.ingest_taps(&model, &mut ws, dw, dkv, lane, n_commit, pos0)?;
                                                }
                                            }
                                            let mut emitted = prop.tokens[..n_acc].to_vec();
                                            emitted.push(bonus);
                                            Ok((emitted, n_acc, judged))
                                        })();
                                        match cpv_res {
                                            Ok((emitted, n_acc, judged)) => {
                                                let ms = t_cpv.elapsed().as_secs_f64() * 1000.0;
                                                cpv_price.note_stretch(picked_rung, ms);
                                                crate::copy_prefill::count_step(
                                                    n_drafted,
                                                    n_acc,
                                                    emitted.len(),
                                                    0,
                                                    judged,
                                                    ms,
                                                );
                                                COPY_PREFILL_STEPS.fetch_add(1, Ordering::Relaxed);
                                                COPY_PREFILL_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                                COPY_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                                COPY_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                                SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                                SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                                let mut finished: Option<&'static str> = None;
                                                let al = active[lane].as_mut().unwrap();
                                                let mut emitted = emitted;
                                                if al.think_budget.is_some() {
                                                    for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                                }
                                                al.spec_steps += 1;
                                                al.spec_drafted += n_drafted;
                                                al.spec_accepted += n_acc;
                                                al.cpv_steps += 1;
                                                al.copy_drafted += n_drafted;
                                                al.copy_accepted += n_acc;
                                                if let Some(cs) = al.copy.as_mut() {
                                                    cs.commit(Some(&prop), n_acc, &emitted);
                                                    let full = n_acc == n_drafted && cs.cursor().is_some();
                                                    al.cpv_rung = crate::copy_prefill::next_rung(picked_rung, full);
                                                }
                                                al.gen_toks.extend_from_slice(&emitted);
                                                for tok in emitted {
                                                    if al.is_cancelled() {
                                                        finished = Some("cancelled");
                                                        break;
                                                    }
                                                    TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                                    if al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                                        finished = Some("cancelled");
                                                        break;
                                                    }
                                                    al.gen_count += 1;
                                                    al.step += 1;
                                                    al.last_tok = tok;
                                                    if eos.contains(&tok) {
                                                        finished = Some("stop");
                                                        break;
                                                    }
                                                    if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                                        finished = Some("length");
                                                        break;
                                                    }
                                                }
                                                if let Some(fr) = finished {
                                                    let mut al = active[lane].take().unwrap();
                                                    g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                                    log_done(&al, fr);
                                                    if fr != "cancelled" {
                                                        al.send_done(fr);
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                if let Some(al) = active[lane].take() {
                                                    crate::reprintln!("[gemma4] req #{} copy-prefill ERROR: {e:#}", al.req.req_id);
                                                    let _ = al.req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // ---- Tier 1: WIDEVERIFY1 CUDA-graphed decode copy round (1..=31 tokens, bit-exact) ----
                    if copy_opts.enabled && depth_cap > 0 {
                        let prop = active[lane]
                            .as_mut()
                            .unwrap()
                            .copy
                            .as_mut()
                            .and_then(|cs| cs.propose_with(copy_opts.max_w.min(depth_cap), copy_rec.as_mut()));
                        if let Some(prop) = prop {
                            let n_drafted = prop.tokens.len();
                            let b = n_drafted + 1;
                            let mut verify_toks = Vec::with_capacity(b);
                            verify_toks.push(anchor);
                            verify_toks.extend_from_slice(&prop.tokens);
                            let t_cr = std::time::Instant::now();
                            let copy_res = (|| -> Result<(Vec<u32>, usize)> {
                                let ver_params: Vec<SampleParams> = (0..b)
                                    .map(|j| SampleParams {
                                        temperature: samp0.temperature,
                                        top_p: samp0.top_p,
                                        min_p: samp0.min_p,
                                        top_k: samp0.top_k,
                                        seed: samp0.seed.wrapping_add(j as u64),
                                    })
                                    .collect();
                                let pen_opt = {
                                    let al = active[lane].as_ref().unwrap();
                                    crate::sampler::build_sparse_penalties(&[(
                                        &al.gen_toks,
                                        &verify_toks,
                                        al.req.repetition_penalty,
                                        al.req.frequency_penalty,
                                        al.req.presence_penalty,
                                    )])
                                };
                                let taps = if dflash_synced {
                                    dflash.as_ref().map(|(d, dw, _)| TapTarget {
                                        layer_ids: &d.cfg.target_layer_ids,
                                        dst_ptr: dp(&dw.taps_bf16),
                                    })
                                } else {
                                    None
                                };
                                if pen_opt.is_none() {
                                    if let Some(tp) = &model.tp {
                                        let prev = tp.last.borrow().clone();
                                        tp.announce(Op::VerifyAndSample {
                                            segs: vec![(lane, verify_toks.clone(), pos0)],
                                            graph: true,
                                            taps: dflash_synced,
                                            params: ver_params.clone(),
                                            ingest_copy: Some((lane, pos0)),
                                            check: prev,
                                        })?;
                                    }
                                    model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, taps)?;
                                } else {
                                    if let Some(tp) = &model.tp {
                                        tp.announce(Op::Verify {
                                            segs: vec![(lane, verify_toks.clone(), pos0)],
                                            graph: true,
                                            taps: dflash_synced,
                                        })?;
                                    }
                                    model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, taps)?;
                                    g4_apply_penalties(&model, &mut ws, pen_opt.as_ref().unwrap())?;
                                    if let Some(tp) = &model.tp {
                                        let prev = tp.last.borrow().clone();
                                        tp.announce(Op::Sample { params: ver_params.clone(), check: prev })?;
                                    }
                                }
                                GRAPH_CAPTURES.store(ws.graphs.captures, Ordering::Relaxed);
                                GRAPH_REPLAYS.store(ws.graphs.replays, Ordering::Relaxed);
                                let target_draws = model.sample(&mut ws, &ver_params)?;
                                if let Some(tp) = &model.tp {
                                    *tp.last.borrow_mut() = target_draws.clone();
                                }

                                let (n_acc, bonus) = accept_greedy(&prop.tokens, &target_draws);
                                let n_commit = n_acc + 1;
                                kv.pos[lane] = pos0 + n_commit;
                                if dflash_synced {
                                    if let Some((d, dw, dkv)) = dflash.as_mut() {
                                        if pen_opt.is_some() {
                                            if let Some(tp) = &model.tp {
                                                tp.announce(Op::DFlashIngest { lane, n_rows: n_commit, pos0 })?;
                                            }
                                        }
                                        d.ingest_taps(&model, &mut ws, dw, dkv, lane, n_commit, pos0)?;
                                    }
                                }
                                let mut emitted = prop.tokens[..n_acc].to_vec();
                                emitted.push(bonus);
                                Ok((emitted, n_acc))
                            })();

                            match copy_res {
                                Ok((emitted, n_acc)) => {
                                    let ms = t_cr.elapsed().as_secs_f64() * 1000.0;
                                    if n_acc == n_drafted && n_drafted == copy_opts.max_w {
                                        cpv_price.note_copy_round(ms, copy_opts.max_w);
                                    }
                                    COPY_ROUNDS.fetch_add(1, Ordering::Relaxed);
                                    COPY_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                    COPY_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                    SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                    SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                    let mut finished: Option<&'static str> = None;
                                    let al = active[lane].as_mut().unwrap();
                                    let mut emitted = emitted;
                                    if al.think_budget.is_some() {
                                        for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                    }
                                    al.spec_steps += 1;
                                    al.spec_drafted += n_drafted;
                                    al.spec_accepted += n_acc;
                                    al.copy_rounds += 1;
                                    al.copy_drafted += n_drafted;
                                    al.copy_accepted += n_acc;
                                    if let Some(cs) = al.copy.as_mut() {
                                        cs.commit(Some(&prop), n_acc, &emitted);
                                        if cs.cursor().is_none() {
                                            al.cpv_rung = 0;
                                        }
                                    }
                                    al.gen_toks.extend_from_slice(&emitted);
                                    for tok in emitted {
                                        if al.is_cancelled() {
                                            finished = Some("cancelled");
                                            break;
                                        }
                                        TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                        if al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                            finished = Some("cancelled");
                                            break;
                                        }
                                        al.gen_count += 1;
                                        al.step += 1;
                                        al.last_tok = tok;
                                        if eos.contains(&tok) {
                                            finished = Some("stop");
                                            break;
                                        }
                                        if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                            finished = Some("length");
                                            break;
                                        }
                                    }
                                    if let Some(fr) = finished {
                                        let mut al = active[lane].take().unwrap();
                                        g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                        log_done(&al, fr);
                                        if fr != "cancelled" {
                                            al.send_done(fr);
                                        }
                                    }
                                }
                                Err(e) => {
                                    if let Some(al) = active[lane].take() {
                                        crate::reprintln!("[gemma4] req #{} copy-span ERROR: {e:#}", al.req.req_id);
                                        let _ = al.req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                                    }
                                }
                            }
                            continue;
                        }
                    }

                    // ---- Neural DFlash / DFlash2 speculative path ----
                    let reprobe_allows_spec = {
                        let al = active[lane].as_ref().unwrap();
                        !reprobe_on
                            || (al.reprobe.phase != crate::mtp_reprobe::Phase::Off
                                && !al.reprobe.confirm_pending
                                && !al.seed_plain_probe)
                    };
                    let use_spec = dflash_synced
                        && reprobe_allows_spec
                        && depth_cap > 0
                        && pos0 + active_block < max_seq_len;

                    if use_spec {
                        let b_draft = active_block.min(depth_cap + 1).min(max_seq_len - pos0 - 1).max(2);
                        // Coupled Gumbel-Max verify guarantees 100% bit-exactness to plain decode at ALL
                        // temperatures (T == 0 and T > 0), so suffix extension works losslessly at T > 0 too.
                        let suffix_tail_opt = if suffix_drafter_on {
                            let al = active[lane].as_ref().unwrap();
                            Some(g4_build_ctx_tail(&al.req.prompt_ids, &al.gen_toks, anchor))
                        } else {
                            None
                        };
                        let t_spec = std::time::Instant::now();
                        let caps_before = ws.graphs.captures + dflash.as_ref().map_or(0, |(_, dw, _)| dw.graphs.captures);

                        let spec_step = (|| -> Result<(Vec<u32>, usize, usize)> {
                            let (d, dw, dkv) = dflash.as_mut().unwrap();
                            // Fused 1-RPC `Op::DFlashRound` fast path (eliminates 3 TCP RPCs/round on TP2..8!):
                            // used whenever C5 greedy suffix extension cannot extend and no sparse penalties are active.
                            let can_fuse_round = (suffix_tail_opt.is_none() || b_draft >= 16) && !lane_has_pen;
                            if can_fuse_round {
                                if let Some(tp) = &model.tp {
                                    let prev = tp.last.borrow().clone();
                                    tp.announce(Op::DFlashRound {
                                        lanes: vec![(lane, anchor, pos0, samp0)],
                                        block_size: b_draft,
                                        check: prev,
                                    })?;
                                }
                                let drafted = d.draft_block(&model, &mut ws, dw, dkv, lane, anchor, pos0, b_draft, samp0)?;
                                let n_drafted = drafted.len();
                                let b = n_drafted + 1;
                                let mut verify_toks = Vec::with_capacity(b);
                                verify_toks.push(anchor);
                                verify_toks.extend_from_slice(&drafted);
                                let taps = TapTarget { layer_ids: &d.cfg.target_layer_ids, dst_ptr: dp(&dw.taps_bf16) };
                                model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, Some(taps))?;
                                GRAPH_CAPTURES.store(ws.graphs.captures + dw.graphs.captures, Ordering::Relaxed);
                                GRAPH_REPLAYS.store(ws.graphs.replays + dw.graphs.replays, Ordering::Relaxed);
                                let ver_params: Vec<SampleParams> = (0..b)
                                    .map(|j| SampleParams {
                                        temperature: samp0.temperature,
                                        top_p: samp0.top_p,
                                        min_p: samp0.min_p,
                                        top_k: samp0.top_k,
                                        seed: samp0.seed.wrapping_add(j as u64),
                                    })
                                    .collect();
                                let target_draws = model.sample(&mut ws, &ver_params)?;
                                if let Some(tp) = &model.tp { *tp.last.borrow_mut() = target_draws.clone(); }
                                let (n_acc, bonus) = accept_greedy(&drafted, &target_draws);
                                SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                let n_commit = n_acc + 1;
                                kv.pos[lane] = pos0 + n_commit;
                                d.ingest_taps(&model, &mut ws, dw, dkv, lane, n_commit, pos0)?;
                                let mut emitted = drafted[..n_acc].to_vec();
                                emitted.push(bonus);
                                return Ok((emitted, n_drafted, n_acc));
                            }

                            if let Some(tp) = &model.tp {
                                tp.announce(Op::DFlashDraft { lane, anchor, pos: pos0, block_size: b_draft, samp: samp0 })?;
                            }
                            let mut drafted = d.draft_block(&model, &mut ws, dw, dkv, lane, anchor, pos0, b_draft, samp0)?;
                            // Wave 6 (C5): Free Grace-CPU suffix extension on greedy DFlash2 drafts inside ONE 16-row MMA tile!
                            if let Some(ref ctx_tail) = suffix_tail_opt {
                                if !drafted.is_empty() && drafted.len() < 15 {
                                    let room = depth_cap.min(max_seq_len.saturating_sub(pos0 + 2));
                                    let max_ext = (15 - drafted.len()).min(room.saturating_sub(drafted.len())).min(8);
                                    if max_ext > 0 {
                                        let ext = crate::suffix_draft::extend_greedy_draft(ctx_tail, &drafted, max_ext, copy_rec.as_ref());
                                        if !ext.is_empty() {
                                            drafted.extend_from_slice(&ext);
                                        }
                                    }
                                }
                            }
                            let n_drafted = drafted.len();
                            let b = n_drafted + 1;
                            let mut verify_toks = Vec::with_capacity(b);
                            verify_toks.push(anchor);
                            verify_toks.extend_from_slice(&drafted);

                            let ver_params: Vec<SampleParams> = (0..b)
                                .map(|j| SampleParams {
                                    temperature: samp0.temperature,
                                    top_p: samp0.top_p,
                                    min_p: samp0.min_p,
                                    top_k: samp0.top_k,
                                    seed: samp0.seed.wrapping_add(j as u64),
                                })
                                .collect();
                            let pen_opt = {
                                let al = active[lane].as_ref().unwrap();
                                crate::sampler::build_sparse_penalties(&[(
                                    &al.gen_toks,
                                    &verify_toks,
                                    al.req.repetition_penalty,
                                    al.req.frequency_penalty,
                                    al.req.presence_penalty,
                                )])
                            };
                            let taps = TapTarget { layer_ids: &d.cfg.target_layer_ids, dst_ptr: dp(&dw.taps_bf16) };
                            if pen_opt.is_none() {
                                if let Some(tp) = &model.tp {
                                    let prev = tp.last.borrow().clone();
                                    tp.announce(Op::VerifyAndSample {
                                        segs: vec![(lane, verify_toks.clone(), pos0)],
                                        graph: true,
                                        taps: true,
                                        params: ver_params.clone(),
                                        ingest_copy: Some((lane, pos0)),
                                        check: prev,
                                    })?;
                                }
                                model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, Some(taps))?;
                            } else {
                                if let Some(tp) = &model.tp {
                                    tp.announce(Op::Verify {
                                        segs: vec![(lane, verify_toks.clone(), pos0)],
                                        graph: true,
                                        taps: true,
                                    })?;
                                }
                                model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, Some(taps))?;
                                g4_apply_penalties(&model, &mut ws, pen_opt.as_ref().unwrap())?;
                                if let Some(tp) = &model.tp {
                                    let prev = tp.last.borrow().clone();
                                    tp.announce(Op::Sample { params: ver_params.clone(), check: prev })?;
                                }
                            }
                            GRAPH_CAPTURES.store(ws.graphs.captures + dw.graphs.captures, Ordering::Relaxed);
                            GRAPH_REPLAYS.store(ws.graphs.replays + dw.graphs.replays, Ordering::Relaxed);
                            let target_draws = model.sample(&mut ws, &ver_params)?;
                            if let Some(tp) = &model.tp { *tp.last.borrow_mut() = target_draws.clone(); }

                            let (n_acc, bonus) = accept_greedy(&drafted, &target_draws);
                            SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                            SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);

                            let n_commit = n_acc + 1;
                            kv.pos[lane] = pos0 + n_commit;
                            if pen_opt.is_some() {
                                if let Some(tp) = &model.tp {
                                    tp.announce(Op::DFlashIngest { lane, n_rows: n_commit, pos0 })?;
                                }
                            }
                            d.ingest_taps(&model, &mut ws, dw, dkv, lane, n_commit, pos0)?;

                            let mut emitted = drafted[..n_acc].to_vec();
                            emitted.push(bonus);
                            Ok((emitted, n_drafted, n_acc))
                        })();

                        match spec_step {
                            Ok((emitted, n_drafted, n_acc)) => {
                                let spec_ms = t_spec.elapsed().as_secs_f64() * 1e3;
                                let caps_after = ws.graphs.captures + dflash.as_ref().map_or(0, |(_, dw, _)| dw.graphs.captures);
                                let spec_captured = caps_after > caps_before;
                                let mut finished: Option<&'static str> = None;
                                let al = active[lane].as_mut().unwrap();
                                let mut emitted = emitted;
                                if al.think_budget.is_some() {
                                    for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                }
                                al.spec_steps += 1;
                                al.spec_drafted += n_drafted;
                                al.spec_accepted += n_acc;
                                al.cpv_rung = 0;
                                if reprobe_on {
                                    crate::mtp_reprobe::blend_cost_ema(
                                        &mut al.spec_ema_ms,
                                        &mut al.spec_ema_tok,
                                        &mut al.spec_ema_n,
                                        spec_ms,
                                        emitted.len() as f64,
                                        spec_captured,
                                        reprobe_cfg.probe_warmup,
                                        reprobe_cfg.ema_w,
                                    );
                                    if !spec_captured {
                                        if engine_ema_plain <= 0.0 && al.spec_ema_n >= reprobe_cfg.warmup {
                                            al.seed_plain_probe = true;
                                        } else {
                                            let cost = if al.spec_ema_tok > 0.0 { al.spec_ema_ms / al.spec_ema_tok } else { 0.0 };
                                            match al.reprobe.observe_round(cost, engine_ema_plain, &reprobe_cfg) {
                                                crate::mtp_reprobe::RoundVerdict::Continue
                                                | crate::mtp_reprobe::RoundVerdict::ConfirmControl => {}
                                                crate::mtp_reprobe::RoundVerdict::Off => {
                                                    al.reprobe.went_off(0, false, &reprobe_cfg);
                                                }
                                                crate::mtp_reprobe::RoundVerdict::ProbeFailed => {
                                                    al.reprobe.went_off(0, true, &reprobe_cfg);
                                                }
                                                crate::mtp_reprobe::RoundVerdict::ProbeSucceeded => {
                                                    al.reprobe.probe_ok(&reprobe_cfg);
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(cs) = al.copy.as_mut() {
                                    cs.commit(None, 0, &emitted);
                                    cs.note_neural_round(emitted.len());
                                }
                                al.gen_toks.extend_from_slice(&emitted);
                                for tok in emitted {
                                    if al.is_cancelled() {
                                        finished = Some("cancelled");
                                        break;
                                    }
                                    TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                    if al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                        finished = Some("cancelled");
                                        break;
                                    }
                                    al.gen_count += 1;
                                    al.step += 1;
                                    al.last_tok = tok;
                                    if let Some(st) = al.schema.as_mut() {
                                        match st.step(tok) {
                                            crate::json_schema::SchemaStep::Continue => {}
                                            crate::json_schema::SchemaStep::Complete => {
                                                finished = Some("stop");
                                                break;
                                            }
                                            crate::json_schema::SchemaStep::Invalid => {
                                                crate::reprintln!("[gemma4] req #{} json_schema dead-end on token {tok}", al.req.req_id);
                                                finished = Some("stop");
                                                break;
                                            }
                                        }
                                    }
                                    if eos.contains(&tok) {
                                        finished = Some("stop");
                                        break;
                                    }
                                    if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                        finished = Some("length");
                                        break;
                                    }
                                }
                                if let Some(fr) = finished {
                                    let mut al = active[lane].take().unwrap();
                                    g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                    log_done(&al, fr);
                                    if fr != "cancelled" {
                                        al.send_done(fr);
                                    }
                                }
                            }
                            Err(e) => {
                                if let Some(al) = active[lane].take() {
                                    crate::reprintln!("[gemma4] req #{} spec step ERROR: {e:#}", al.req.req_id);
                                    let _ = al.req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                                }
                            }
                        }
                        continue;
                    }

                    // ---- Wave 6 (C5): Standalone Grace-CPU suffix drafter (6-gram local + 8-gram CopyRecord) when DFlash is absent ----
                    // Coupled Gumbel-Max verify makes this 100% bit-exact to plain decode at both T == 0 and T > 0.
                    let suffix_allowed = !dflash_synced;
                    if suffix_drafter_on && suffix_allowed && depth_cap > 0 {
                        let max_ext = 8usize.min(depth_cap).min(max_seq_len.saturating_sub(pos0 + 2));
                        if max_ext > 0 {
                            let ctx_tail = {
                                let al = active[lane].as_ref().unwrap();
                                g4_build_ctx_tail(&al.req.prompt_ids, &al.gen_toks, anchor)
                            };
                            let q_start = ctx_tail.len().saturating_sub(crate::suffix_draft::MAX_SUFFIX_N);
                            let mut s_drafts = crate::suffix_draft::extend_from_ctx(
                                &ctx_tail,
                                &ctx_tail[q_start..],
                                crate::suffix_draft::DEFAULT_MIN_CTX_N,
                                max_ext,
                            );
                            if s_drafts.is_empty() {
                                if let Some(rec) = copy_rec.as_ref() {
                                    let m = rec.ids.longest(&ctx_tail[q_start..]);
                                    if m.len >= crate::copy_record::KEY_LEN {
                                        s_drafts = rec.ids.copy(m.at, max_ext);
                                    }
                                }
                            }
                            if !s_drafts.is_empty() {
                                let n_drafted = s_drafts.len();
                                let b = n_drafted + 1;
                                let mut verify_toks = Vec::with_capacity(b);
                                verify_toks.push(anchor);
                                verify_toks.extend_from_slice(&s_drafts);
                                let suf_res = (|| -> Result<(Vec<u32>, usize)> {
                                    let ver_params: Vec<SampleParams> = (0..b)
                                        .map(|j| SampleParams {
                                            temperature: samp0.temperature,
                                            top_p: samp0.top_p,
                                            min_p: samp0.min_p,
                                            top_k: samp0.top_k,
                                            seed: samp0.seed.wrapping_add(j as u64),
                                        })
                                        .collect();
                                    let pen_opt = {
                                        let al = active[lane].as_ref().unwrap();
                                        crate::sampler::build_sparse_penalties(&[(
                                            &al.gen_toks,
                                            &verify_toks,
                                            al.req.repetition_penalty,
                                            al.req.frequency_penalty,
                                            al.req.presence_penalty,
                                        )])
                                    };
                                    let taps = if dflash_synced {
                                        dflash.as_ref().map(|(d, dw, _)| TapTarget {
                                            layer_ids: &d.cfg.target_layer_ids,
                                            dst_ptr: dp(&dw.taps_bf16),
                                        })
                                    } else {
                                        None
                                    };
                                    if pen_opt.is_none() {
                                        if let Some(tp) = &model.tp {
                                            let prev = tp.last.borrow().clone();
                                            tp.announce(Op::VerifyAndSample {
                                                segs: vec![(lane, verify_toks.clone(), pos0)],
                                                graph: true,
                                                taps: dflash_synced,
                                                params: ver_params.clone(),
                                                ingest_copy: Some((lane, pos0)),
                                                check: prev,
                                            })?;
                                        }
                                        model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, taps)?;
                                    } else {
                                        if let Some(tp) = &model.tp {
                                            tp.announce(Op::Verify {
                                                segs: vec![(lane, verify_toks.clone(), pos0)],
                                                graph: true,
                                                taps: dflash_synced,
                                            })?;
                                        }
                                        model.verify_lanes(&mut ws, &mut kv, &[(lane, &verify_toks)], true, taps)?;
                                        g4_apply_penalties(&model, &mut ws, pen_opt.as_ref().unwrap())?;
                                        if let Some(tp) = &model.tp {
                                            let prev = tp.last.borrow().clone();
                                            tp.announce(Op::Sample { params: ver_params.clone(), check: prev })?;
                                        }
                                    }
                                    GRAPH_CAPTURES.store(ws.graphs.captures, Ordering::Relaxed);
                                    GRAPH_REPLAYS.store(ws.graphs.replays, Ordering::Relaxed);
                                    let target_draws = model.sample(&mut ws, &ver_params)?;
                                    if let Some(tp) = &model.tp { *tp.last.borrow_mut() = target_draws.clone(); }
                                    let (n_acc, bonus) = accept_greedy(&s_drafts, &target_draws);
                                    let n_commit = n_acc + 1;
                                    kv.pos[lane] = pos0 + n_commit;
                                    if dflash_synced {
                                        if let Some((d, dw, dkv)) = dflash.as_mut() {
                                            if pen_opt.is_some() {
                                                if let Some(tp) = &model.tp {
                                                    tp.announce(Op::DFlashIngest { lane, n_rows: n_commit, pos0 })?;
                                                }
                                            }
                                            d.ingest_taps(&model, &mut ws, dw, dkv, lane, n_commit, pos0)?;
                                        }
                                    }
                                    let mut emitted = s_drafts[..n_acc].to_vec();
                                    emitted.push(bonus);
                                    Ok((emitted, n_acc))
                                })();
                                match suf_res {
                                    Ok((emitted, n_acc)) => {
                                        COPY_ROUNDS.fetch_add(1, Ordering::Relaxed);
                                        COPY_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                        COPY_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                        SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                        SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                        let mut finished: Option<&'static str> = None;
                                        let al = active[lane].as_mut().unwrap();
                                        let mut emitted = emitted;
                                        if al.think_budget.is_some() {
                                            for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                        }
                                        al.spec_steps += 1;
                                        al.spec_drafted += n_drafted;
                                        al.spec_accepted += n_acc;
                                        al.copy_rounds += 1;
                                        al.copy_drafted += n_drafted;
                                        al.copy_accepted += n_acc;
                                        if let Some(cs) = al.copy.as_mut() {
                                            cs.commit(None, 0, &emitted);
                                        }
                                        al.gen_toks.extend_from_slice(&emitted);
                                        for tok in emitted {
                                            if al.is_cancelled() {
                                                finished = Some("cancelled");
                                                break;
                                            }
                                            TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                            if al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                                finished = Some("cancelled");
                                                break;
                                            }
                                            al.gen_count += 1;
                                            al.step += 1;
                                            al.last_tok = tok;
                                            if eos.contains(&tok) {
                                                finished = Some("stop");
                                                break;
                                            }
                                            if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                                finished = Some("length");
                                                break;
                                            }
                                        }
                                        if let Some(fr) = finished {
                                            let mut al = active[lane].take().unwrap();
                                            g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                            log_done(&al, fr);
                                            if fr != "cancelled" {
                                                al.send_done(fr);
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        if let Some(al) = active[lane].take() {
                                            crate::reprintln!("[gemma4] req #{} suffix-draft ERROR: {e:#}", al.req.req_id);
                                            let _ = al.req.out_tx.send(TokenMsg::Err(format!("{e:#}")));
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }

                // ---- Multi-lane Batched DFlash / DFlash2 (`2..=16` concurrent lanes packed into <= 32 rows!) ----
                // Packs `L` active lanes x `b_per = (32 / L).min(active_block)` (`2x16`, `3..4x8`, `5..8x4`,
                // `9..16x2`) into ONE fused `Op::DFlashRound` (1 CUDA-Graphed batched draft + 1 CUDA-Graphed
                // target verify + 1-RTT all_gather_bytes sample + 1 sharded batched tap ingest)!
                let any_live_pen = live_lanes.iter().any(|&l| g4_has_penalties(&active[l].as_ref().unwrap().req));
                let any_live_schema = live_lanes.iter().any(|&l| active[l].as_ref().unwrap().schema.is_some());
                let multi_dflash_b = if live_lanes.len() >= 2 && dflash.is_some() && !any_live_schema && !(model.tp.is_some() && any_live_pen) {
                    let b_per = (32 / live_lanes.len()).min(active_block);
                    if b_per >= 2 {
                        let (_, _, dkv) = dflash.as_ref().unwrap();
                        let all_ready = live_lanes.iter().all(|&l| {
                            let al = active[l].as_ref().unwrap();
                            let pos0 = kv.pos[l];
                            let rem_gen = al.req.max_tokens.saturating_sub(al.gen_count);
                            let tb_ok = crate::think_budget::clamp_drafts(b_per - 1, al.think_budget.as_ref()) + 1 >= b_per;
                            dkv.ctx_len[l] == pos0 && rem_gen >= 2 && pos0 + b_per < max_seq_len && tb_ok
                        });
                        if all_ready { Some(b_per) } else { None }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(b_per) = multi_dflash_b {
                    let lane_specs: Vec<(usize, u32, usize, SampleParams)> = live_lanes
                        .iter()
                        .map(|&l| {
                            let al = active[l].as_ref().unwrap();
                            (
                                l,
                                al.last_tok,
                                kv.pos[l],
                                SampleParams {
                                    temperature: al.req.temperature,
                                    top_p: al.req.top_p,
                                    min_p: al.req.min_p,
                                    top_k: al.req.top_k,
                                    seed: al.req.seed.wrapping_add(al.step),
                                },
                            )
                        })
                        .collect();

                    let multi_res = (|| -> Result<Vec<(Vec<u32>, usize, usize)>> {
                        let (d, dw, dkv) = dflash.as_mut().unwrap();
                        if let Some(tp) = &model.tp {
                            let prev = tp.last.borrow().clone();
                            tp.announce(Op::DFlashRound {
                                lanes: lane_specs.clone(),
                                block_size: b_per,
                                check: prev,
                            })?;
                        }
                        let drafted_per = d.draft_lanes(&model, &mut ws, dw, dkv, &lane_specs, b_per)?;
                        let mut verify_owned: Vec<(usize, Vec<u32>, usize)> = Vec::with_capacity(lane_specs.len());
                        let mut ver_params: Vec<SampleParams> = Vec::with_capacity(lane_specs.len() * b_per);
                        for ((lane, anchor, pos0, samp0), drafted) in lane_specs.iter().zip(&drafted_per) {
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
                        model.verify_lanes(&mut ws, &mut kv, &sv, true, Some(taps))?;
                        if any_live_pen {
                            let pen_segs: Vec<(&[u32], &[u32], f32, f32, f32)> = verify_owned
                                .iter()
                                .map(|(l, vt, _)| {
                                    let al = active[*l].as_ref().unwrap();
                                    (al.gen_toks.as_slice(), vt.as_slice(), al.req.repetition_penalty, al.req.frequency_penalty, al.req.presence_penalty)
                                })
                                .collect();
                            if let Some(sp) = crate::sampler::build_sparse_penalties(&pen_segs) {
                                model.apply_penalties_sparse(&mut ws, sp.rows, &sp.entries, &sp.rep, &sp.freq, &sp.pres)?;
                            }
                        }
                        GRAPH_CAPTURES.store(ws.graphs.captures + dw.graphs.captures, Ordering::Relaxed);
                        GRAPH_REPLAYS.store(ws.graphs.replays + dw.graphs.replays, Ordering::Relaxed);
                        let target_draws = model.sample(&mut ws, &ver_params)?;
                        if let Some(tp) = &model.tp { *tp.last.borrow_mut() = target_draws.clone(); }

                        let mut ingest_spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(lane_specs.len());
                        let mut out_per: Vec<(Vec<u32>, usize, usize)> = Vec::with_capacity(lane_specs.len());
                        let mut row_off = 0usize;
                        for ((lane, _, pos0), drafted) in verify_owned.iter().zip(&drafted_per) {
                            let n_drafted = drafted.len();
                            let cnt = 1 + n_drafted;
                            let (n_acc, bonus) = accept_greedy(drafted, &target_draws[row_off..row_off + cnt]);
                            SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                            SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                            let n_commit = n_acc + 1;
                            kv.pos[*lane] = *pos0 + n_commit;
                            ingest_spans.push((*lane, row_off, n_commit, *pos0));
                            let mut em = drafted[..n_acc].to_vec();
                            em.push(bonus);
                            out_per.push((em, n_drafted, n_acc));
                            row_off += cnt;
                        }
                        d.ingest_taps_batch(&model, &mut ws, dw, dkv, &ingest_spans)?;
                        Ok(out_per)
                    })();

                    match multi_res {
                        Ok(per_lane) => {
                            for (&lane, (emitted, n_drafted, n_acc)) in live_lanes.iter().zip(per_lane) {
                                let mut finished: Option<&'static str> = None;
                                if let Some(al) = active[lane].as_mut() {
                                    let mut emitted = emitted;
                                    if al.think_budget.is_some() {
                                        for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                    }
                                    al.spec_steps += 1;
                                    al.spec_drafted += n_drafted;
                                    al.spec_accepted += n_acc;
                                    al.cpv_rung = 0;
                                    if let Some(cs) = al.copy.as_mut() {
                                        cs.commit(None, 0, &emitted);
                                        cs.note_neural_round(emitted.len());
                                    }
                                    al.gen_toks.extend_from_slice(&emitted);
                                    for tok in emitted {
                                        TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                        if al.is_cancelled() || al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                            finished = Some("cancelled");
                                            break;
                                        }
                                        al.gen_count += 1;
                                        al.step += 1;
                                        al.last_tok = tok;
                                        if eos.contains(&tok) {
                                            finished = Some("stop");
                                            break;
                                        } else if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                            finished = Some("length");
                                            break;
                                        }
                                    }
                                }
                                if let Some(fr) = finished {
                                    if let Some(mut al) = active[lane].take() {
                                        g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                        log_done(&al, fr);
                                        if fr != "cancelled" { al.send_done(fr); }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e:#}");
                            for &lane in &live_lanes {
                                if let Some(al) = active[lane].take() {
                                    crate::reprintln!("[gemma4] req #{} multi-dflash ERROR: {msg}", al.req.req_id);
                                    let _ = al.req.out_tx.send(TokenMsg::Err(msg.clone()));
                                }
                            }
                        }
                    }
                    continue;
                }

                // Multi-lane batched decode step (1 token/lane, OR packed multi-lane Tier-1 copy verify
                // within the 32-row CUDA-Graphed verify budget when `copy_opts.lanes_on` is active!)
                let mut lane_props: Vec<Option<crate::copy_span::Proposal>> = vec![None; live_lanes.len()];
                if live_lanes.len() >= 2 && copy_opts.lanes_on {
                    let spare = 32usize.saturating_sub(live_lanes.len());
                    if spare > 0 {
                        let copying: Vec<usize> = live_lanes
                            .iter()
                            .enumerate()
                            .filter(|(_, &l)| {
                                let al = active[l].as_ref().unwrap();
                                let pos0 = kv.pos[l];
                                let cap = if al.schema.is_some() {
                                    0
                                } else {
                                    crate::think_budget::clamp_drafts(
                                        al.req.max_tokens.saturating_sub(al.gen_count).saturating_sub(1)
                                            .min(max_seq_len.saturating_sub(pos0 + 2)),
                                        al.think_budget.as_ref(),
                                    )
                                };
                                cap > 0 && al.copy.as_ref().is_some_and(|cs| cs.peek(copy_opts.max_w.min(cap)).is_some())
                            })
                            .map(|(idx, _)| idx)
                            .collect();
                        if !copying.is_empty() {
                            let per_lane = (spare / copying.len()).max(1);
                            let mut rem_rows = spare;
                            for idx in copying {
                                if rem_rows == 0 { break; }
                                let l = live_lanes[idx];
                                let pos0 = kv.pos[l];
                                let al = active[l].as_mut().unwrap();
                                let cap = if al.schema.is_some() {
                                    0
                                } else {
                                    crate::think_budget::clamp_drafts(
                                        al.req.max_tokens.saturating_sub(al.gen_count).saturating_sub(1)
                                            .min(max_seq_len.saturating_sub(pos0 + 2)),
                                        al.think_budget.as_ref(),
                                    )
                                };
                                let w = copy_opts.max_w.min(cap).min(per_lane).min(rem_rows);
                                if let Some(p) = al.copy.as_mut().and_then(|cs| cs.propose_with(w, copy_rec.as_mut())) {
                                    rem_rows = rem_rows.saturating_sub(p.tokens.len());
                                    lane_props[idx] = Some(p);
                                }
                            }
                        }
                    }
                }
                let any_packed_copy = lane_props.iter().any(Option::is_some);
                let solo_plain_taps = live_lanes.len() == 1
                    && dflash.as_ref().map_or(false, |(_, _, dkv)| dkv.ctx_len[live_lanes[0]] == kv.pos[live_lanes[0]]);
                let t_plain = std::time::Instant::now();
                let plain_caps_before = ws.graphs.captures;

                let step_res = (|| -> Result<Vec<Vec<u32>>> {
                    let mut wire_segs: Vec<(usize, Vec<u32>, usize)> = Vec::with_capacity(live_lanes.len());
                    let mut step_params: Vec<SampleParams> = Vec::new();
                    for (idx, &l) in live_lanes.iter().enumerate() {
                        let a = active[l].as_ref().unwrap();
                        let pos0 = kv.pos[l];
                        let mut toks = Vec::with_capacity(1 + lane_props[idx].as_ref().map_or(0, |p| p.tokens.len()));
                        toks.push(a.last_tok);
                        if let Some(p) = &lane_props[idx] {
                            toks.extend_from_slice(&p.tokens);
                        }
                        for j in 0..toks.len() {
                            step_params.push(SampleParams {
                                temperature: a.req.temperature,
                                top_p: a.req.top_p,
                                min_p: a.req.min_p,
                                top_k: a.req.top_k,
                                seed: a.req.seed.wrapping_add(a.step).wrapping_add(j as u64),
                            });
                        }
                        wire_segs.push((l, toks, pos0));
                    }
                    let pen_opt = if any_live_pen {
                        let pen_segs: Vec<(&[u32], &[u32], f32, f32, f32)> = wire_segs
                            .iter()
                            .map(|(l, vt, _)| {
                                let al = active[*l].as_ref().unwrap();
                                (al.gen_toks.as_slice(), vt.as_slice(), al.req.repetition_penalty, al.req.frequency_penalty, al.req.presence_penalty)
                            })
                            .collect();
                        crate::sampler::build_sparse_penalties(&pen_segs)
                    } else {
                        None
                    };
                    let schema_opt = if any_live_schema {
                        let mut row_masks: Vec<Option<Arc<Vec<u32>>>> = Vec::with_capacity(step_params.len());
                        for (l, toks, _) in &wire_segs {
                            let b = active[*l].as_ref().unwrap().schema.as_ref().and_then(|s| s.allowed_bitset());
                            for _ in 0..toks.len() {
                                row_masks.push(b.clone());
                            }
                        }
                        crate::json_schema::pack_row_bitsets(&row_masks, model.cfg.text.vocab_size)
                    } else {
                        None
                    };
                    let need_unfused = pen_opt.is_some() || schema_opt.is_some();
                    let ingest_copy = if solo_plain_taps && !need_unfused { Some((live_lanes[0], wire_segs[0].2)) } else { None };
                    let slice_segs: Vec<(usize, &[u32])> = wire_segs.iter().map(|(l, v, _)| (*l, &v[..])).collect();
                    let taps = if solo_plain_taps {
                        dflash.as_ref().map(|(d, dw, _)| TapTarget {
                            layer_ids: &d.cfg.target_layer_ids,
                            dst_ptr: dp(&dw.taps_bf16),
                        })
                    } else {
                        None
                    };
                    if !need_unfused {
                        if let Some(tp) = &model.tp {
                            let prev = tp.last.borrow().clone();
                            tp.announce(Op::VerifyAndSample {
                                segs: wire_segs.clone(),
                                graph: true,
                                taps: solo_plain_taps,
                                params: step_params.clone(),
                                ingest_copy,
                                check: prev,
                            })?;
                        }
                        model.verify_lanes(&mut ws, &mut kv, &slice_segs, true, taps)?;
                    } else {
                        if let Some(tp) = &model.tp {
                            tp.announce(Op::Verify {
                                segs: wire_segs.clone(),
                                graph: true,
                                taps: solo_plain_taps,
                            })?;
                        }
                        model.verify_lanes(&mut ws, &mut kv, &slice_segs, true, taps)?;
                        if let Some(sp) = pen_opt.as_ref() {
                            g4_apply_penalties(&model, &mut ws, sp)?;
                        }
                        if let Some((words, flags, nw)) = schema_opt.as_ref() {
                            g4_apply_schema_mask(&model, &mut ws, step_params.len(), words, *nw, flags)?;
                        }
                        if let Some(tp) = &model.tp {
                            let prev = tp.last.borrow().clone();
                            tp.announce(Op::Sample { params: step_params.clone(), check: prev })?;
                        }
                    }
                    GRAPH_CAPTURES.store(ws.graphs.captures, Ordering::Relaxed);
                    GRAPH_REPLAYS.store(ws.graphs.replays, Ordering::Relaxed);

                    let picked = model.sample(&mut ws, &step_params)?;
                    if let Some(tp) = &model.tp {
                        *tp.last.borrow_mut() = picked.clone();
                        if solo_plain_taps && need_unfused {
                            tp.announce(Op::DFlashIngest { lane: live_lanes[0], n_rows: 1, pos0: wire_segs[0].2 })?;
                        }
                    }

                    if solo_plain_taps {
                        let l = live_lanes[0];
                        let pos0 = wire_segs[0].2;
                        if let Some((d, dw, dkv)) = dflash.as_mut() {
                            d.ingest_taps(&model, &mut ws, dw, dkv, l, 1, pos0)?;
                        }
                    }

                    let mut off = 0usize;
                    let mut per_lane_emitted = Vec::with_capacity(live_lanes.len());
                    for (idx, &(l, ref toks, pos0)) in wire_segs.iter().enumerate() {
                        let cnt = toks.len();
                        let draws = &picked[off..off + cnt];
                        off += cnt;
                        if let Some(p) = &lane_props[idx] {
                            let (n_acc, bonus) = accept_greedy(&p.tokens, draws);
                            kv.pos[l] = pos0 + n_acc + 1;
                            let mut em = p.tokens[..n_acc].to_vec();
                            em.push(bonus);
                            per_lane_emitted.push(em);
                        } else {
                            per_lane_emitted.push(vec![draws[0]]);
                        }
                    }
                    let _ = any_packed_copy;
                    Ok(per_lane_emitted)
                })();

                match step_res {
                    Ok(emitted_per_lane) => {
                        let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
                        let plain_captured = ws.graphs.captures > plain_caps_before;
                        if live_lanes.len() == 1 && !any_packed_copy && !plain_captured && plain_ms > 0.0 {
                            engine_ema_plain = if engine_ema_plain <= 0.0 {
                                plain_ms
                            } else {
                                0.75 * engine_ema_plain + 0.25 * plain_ms
                            };
                            if reprobe_on {
                                if let Some(al) = active[live_lanes[0]].as_mut() {
                                    if al.seed_plain_probe {
                                        al.seed_plain_probe = false;
                                    } else if al.reprobe.confirm_pending {
                                        al.reprobe.confirm_sample(plain_ms);
                                        let cost = if al.spec_ema_tok > 0.0 { al.spec_ema_ms / al.spec_ema_tok } else { 0.0 };
                                        let pref = al.reprobe.plain_reference(engine_ema_plain);
                                        if reprobe_cfg.drill_force || crate::mtp_reprobe::ReProbe::trips(cost, pref, &reprobe_cfg) {
                                            al.reprobe.went_off(0, false, &reprobe_cfg);
                                        } else {
                                            al.reprobe.confirm_pending = false;
                                            al.reprobe.confirm_plain = 0.0;
                                        }
                                    } else if al.reprobe.phase == crate::mtp_reprobe::Phase::Off {
                                        if al.reprobe.observe_plain(plain_ms, &reprobe_cfg) == crate::mtp_reprobe::PlainVerdict::ProbeDue {
                                            al.reprobe.armed_for_probe();
                                            al.spec_ema_ms = 0.0;
                                            al.spec_ema_tok = 0.0;
                                            al.spec_ema_n = 0;
                                        }
                                    }
                                }
                            }
                        }
                        for (idx, (&lane, mut emitted)) in live_lanes.iter().zip(emitted_per_lane).enumerate() {
                            let mut finished: Option<&'static str> = None;
                            if let Some(al) = active[lane].as_mut() {
                                if al.think_budget.is_some() {
                                    for t in &mut emitted { *t = crate::think_budget::filter_tok(&mut al.think_budget, *t); }
                                }
                                if let Some(prop) = lane_props[idx].as_ref() {
                                    let n_drafted = prop.tokens.len();
                                    let n_acc = emitted.len().saturating_sub(1);
                                    COPY_ROUNDS.fetch_add(1, Ordering::Relaxed);
                                    COPY_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                    COPY_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                    SPEC_DRAFTED.fetch_add(n_drafted as u64, Ordering::Relaxed);
                                    SPEC_ACCEPTED.fetch_add(n_acc as u64, Ordering::Relaxed);
                                    al.spec_steps += 1;
                                    al.spec_drafted += n_drafted;
                                    al.spec_accepted += n_acc;
                                    al.copy_rounds += 1;
                                    al.copy_drafted += n_drafted;
                                    al.copy_accepted += n_acc;
                                    if let Some(cs) = al.copy.as_mut() {
                                        cs.commit(Some(prop), n_acc, &emitted);
                                        if cs.cursor().is_none() {
                                            al.cpv_rung = 0;
                                        }
                                    }
                                } else if let Some(cs) = al.copy.as_mut() {
                                    cs.commit_follow(&emitted);
                                    if cs.cursor().is_none() {
                                        al.cpv_rung = 0;
                                    }
                                }
                                al.gen_toks.extend_from_slice(&emitted);
                                for tok in emitted {
                                    TOKENS_GENERATED.fetch_add(1, Ordering::Relaxed);
                                    if al.is_cancelled() || al.req.out_tx.send(TokenMsg::Token(tok)).is_err() {
                                        finished = Some("cancelled");
                                        break;
                                    }
                                    al.gen_count += 1;
                                    al.step += 1;
                                    al.last_tok = tok;
                                    if let Some(st) = al.schema.as_mut() {
                                        match st.step(tok) {
                                            crate::json_schema::SchemaStep::Continue => {}
                                            crate::json_schema::SchemaStep::Complete => {
                                                finished = Some("stop");
                                                break;
                                            }
                                            crate::json_schema::SchemaStep::Invalid => {
                                                crate::reprintln!("[gemma4] req #{} json_schema dead-end on token {tok}", al.req.req_id);
                                                finished = Some("stop");
                                                break;
                                            }
                                        }
                                    }
                                    if eos.contains(&tok) {
                                        finished = Some("stop");
                                        break;
                                    } else if al.gen_count >= al.req.max_tokens || kv.pos[lane] + 1 >= max_seq_len {
                                        finished = Some("length");
                                        break;
                                    }
                                }
                            }
                            if let Some(fr) = finished {
                                if let Some(mut al) = active[lane].take() {
                                    g4_flush_copy_rec(&mut al, copy_rec.as_mut());
                                    log_done(&al, fr);
                                    if fr != "cancelled" {
                                        al.send_done(fr);
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for &lane in &live_lanes {
                            if let Some(al) = active[lane].take() {
                                crate::reprintln!("[gemma4] req #{} decode ERROR: {msg}", al.req.req_id);
                                let _ = al.req.out_tx.send(TokenMsg::Err(msg.clone()));
                            }
                        }
                    }
                }
                } // end `for dec_round in 0..max_decode_rounds`
            }
            if let Some(tp) = &model.tp { let _ = tp.announce(Op::Shutdown); }
        })
        .context("spawn gemma4 worker")?;

    let created = unix_now();
    crate::tool_scrub::boot_notice();
    let otel_sink = crate::otel::sink_from_args(args, &su.settings.model_name, Some(su.tp as u32))?;
    let think_markers = crate::think_budget::Markers::from_pair(
        |s| tok.encode(s, false).ok(),
        crate::gemma4::chat::special::THOUGHT_OPEN,
        crate::gemma4::chat::special::CHANNEL_CLOSE,
        crate::think_budget::reasoning_cfg(),
    );
    let state = Arc::new(AppState {
        settings: su.settings.clone(),
        cfg,
        tok,
        template,
        created,
        tx,
        worker_alive,
        otel: otel_sink.clone(),
        think_markers,
    });

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let addr = crate::server::http_bind_addr(su.port)
            .unwrap_or_else(|_| format!("{}:{}", su.host, su.port).parse().unwrap_or_else(|_| std::net::SocketAddr::from(([0, 0, 0, 0], su.port))));
        let listener = tokio::net::TcpListener::bind(addr).await.with_context(|| format!("bind {addr}"))?;
        let spec_label = match (su.spec.is_some(), su.copy.enabled, su.copy.prefill_on) {
            (true, true, true) => "dflash+copy+cpv",
            (true, true, false) => "dflash+copy",
            (true, false, _) => "dflash",
            (false, true, true) => "copy+cpv",
            (false, true, false) => "copy",
            (false, false, _) => "plain",
        };
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "gemma4",
            model: &su.settings.model_name,
            tp: su.tp as u32,
            ctx: su.settings.max_seq_len,
            batch: su.lanes,
            kv: su.kv_mode.label(),
            prefix: if su.prefix_on { "on" } else { "off" },
            mtp: if su.spec.is_some() { "on" } else { "off" },
            spec: spec_label,
            port: su.port,
            url: format!("http://{addr}"),
        });
        crate::kv_vmm::bind_notice();
        axum::serve(listener, router(state)).tcp_nodelay(true).await.context("axum serve")
    })
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn resolve_req_seed(body: &Value, req_id: u64, temperature: f32) -> u64 {
    if let Some(s) = body.get("seed").and_then(Value::as_u64) {
        return s;
    }
    if temperature <= 0.0 {
        return 0;
    }
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos() as u64);
    ns ^ req_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Parse OpenAI `"stop"` field (`"str"` or `["a", "b", ...]`), ignoring empty entries.
fn parse_stop_seqs(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => out.push(s.clone()),
        Some(Value::Array(arr)) => {
            for v in arr {
                if let Some(s) = v.as_str() {
                    if !s.is_empty() && !out.iter().any(|e| e == s) {
                        out.push(s.to_string());
                        if out.len() >= 16 {
                            break;
                        }
                    }
                }
            }
        }
        _ => {}
    }
    out
}

/// Zero-overhead, UTF-8-safe incremental stop-sequence matcher with prefix-only holdback:
/// emits text immediately when no suffix matches a stop-string prefix, and truncates
/// strictly before the earliest matched stop string even when split across token boundaries.
struct StopMatcher {
    stops: Vec<String>,
    buf: String,
    max_hold: usize,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        let max_hold = stops.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
        Self { stops, buf: String::new(), max_hold }
    }

    fn push(&mut self, piece: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (piece.to_string(), None);
        }
        if !piece.is_empty() {
            self.buf.push_str(piece);
        }
        if self.buf.is_empty() {
            return (String::new(), None);
        }
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                match best {
                    None => best = Some((pos, s.as_str())),
                    Some((bp, bs)) if pos < bp || (pos == bp && s.len() > bs.len()) => {
                        best = Some((pos, s.as_str()));
                    }
                    _ => {}
                }
            }
        }
        if let Some((pos, matched)) = best {
            let emit = self.buf[..pos].to_string();
            let hit = matched.to_string();
            self.buf.clear();
            return (emit, Some(hit));
        }
        let min_start = self.buf.len().saturating_sub(self.max_hold);
        let mut keep_from = self.buf.len();
        for (i, _) in self.buf.char_indices() {
            if i < min_start {
                continue;
            }
            let tail = &self.buf[i..];
            if self.stops.iter().any(|s| s.starts_with(tail)) {
                keep_from = i;
                break;
            }
        }
        let emit = self.buf[..keep_from].to_string();
        self.buf.drain(..keep_from);
        (emit, None)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

fn sse_bytes(payload: &str) -> Bytes {
    Bytes::from(format!("data: {payload}\n\n"))
}

fn sse_response(rx: tokio::sync::mpsc::Receiver<Result<Bytes, Infallible>>) -> Response {
    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    resp.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut().insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

fn build_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    spec_drafted: usize,
    spec_accepted: usize,
) -> Value {
    let mut details = serde_json::Map::new();
    details.insert("reasoning_tokens".into(), json!(reasoning_tokens));
    let mut u = serde_json::Map::new();
    u.insert("prompt_tokens".into(), json!(prompt_tokens));
    u.insert("completion_tokens".into(), json!(completion_tokens));
    u.insert("total_tokens".into(), json!(prompt_tokens + completion_tokens));
    if spec_drafted > 0 {
        let rejected = spec_drafted.saturating_sub(spec_accepted);
        details.insert("accepted_prediction_tokens".into(), json!(spec_accepted));
        details.insert("rejected_prediction_tokens".into(), json!(rejected));
        u.insert("accepted_prediction_tokens".into(), json!(spec_accepted));
        u.insert("rejected_prediction_tokens".into(), json!(rejected));
    }
    u.insert("completion_tokens_details".into(), Value::Object(details));
    Value::Object(u)
}

/// O(1) incremental token-to-UTF-8 decoder that preserves Gemma 4 control tokens (`<|channel>`,
/// `<channel|>`, `<|tool_call>`, `<|"|>`, etc.) and handles split multi-byte UTF-8 byte fallback
/// tokens without re-decoding the entire generation history on every step.
struct IncDecoder {
    anchor: Option<(u32, String)>,
    pending: Vec<u32>,
}

impl IncDecoder {
    fn new() -> Self {
        Self { anchor: None, pending: Vec::new() }
    }

    fn push(&mut self, tok: &QwenTokenizer, id: u32) -> String {
        self.pending.push(id);
        let decoded = if let Some((a_id, ref a_str)) = self.anchor {
            let mut buf = Vec::with_capacity(1 + self.pending.len());
            buf.push(a_id);
            buf.extend_from_slice(&self.pending);
            match tok.decode(&buf, false) {
                Ok(s) if s.starts_with(a_str.as_str()) => s[a_str.len()..].to_string(),
                Ok(s) => s,
                Err(_) => return String::new(),
            }
        } else {
            tok.decode(&self.pending, false).unwrap_or_default()
        };
        if decoded.ends_with('\u{FFFD}') && self.pending.len() < 6 {
            return String::new();
        }
        let last_id = *self.pending.last().unwrap();
        let last_str = tok.decode(&[last_id], false).unwrap_or_default();
        self.anchor = Some((last_id, last_str));
        self.pending.clear();
        decoded
    }

    fn flush(&mut self, tok: &QwenTokenizer) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = if let Some((a_id, ref a_str)) = self.anchor {
            let mut buf = Vec::with_capacity(1 + self.pending.len());
            buf.push(a_id);
            buf.extend_from_slice(&self.pending);
            match tok.decode(&buf, false) {
                Ok(s) if s.starts_with(a_str.as_str()) => s[a_str.len()..].to_string(),
                Ok(s) => s,
                Err(_) => String::new(),
            }
        } else {
            tok.decode(&self.pending, false).unwrap_or_default()
        };
        self.pending.clear();
        out
    }
}

fn router(state: Arc<AppState>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/health", get(health))
            .route("/metrics", get(metrics))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/tokenize", post(tokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/detokenize", post(detokenize))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat_completions)),
    )
    .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    crate::server::health_response(st.worker_alive.load(Ordering::Relaxed))
}

fn model_card(st: &AppState) -> Value {
    crate::server::model_card(
        &st.settings.model_name,
        st.created,
        "google-gemma4",
        st.settings.max_seq_len,
    )
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    crate::server::models_list_response(model_card(&st))
}

async fn model_one(State(st): State<Arc<AppState>>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &st.settings.model_name, model_card(&st))
}

async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let alive = st.worker_alive.load(Ordering::Relaxed);
    let mut body = crate::metrics::render(alive);
    let rows: [(&str, &str, &str, u64); 12] = [
        ("velogb10_gemma4_requests_total", "Total Gemma-4 HTTP inference requests.", "counter", REQUESTS_TOTAL.load(Ordering::Relaxed)),
        ("velogb10_gemma4_tokens_generated_total", "Total generated tokens on Gemma-4.", "counter", TOKENS_GENERATED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_graph_captures", "Total Gemma-4 CUDA graph captures.", "counter", GRAPH_CAPTURES.load(Ordering::Relaxed)),
        ("velogb10_gemma4_graph_replays", "Total Gemma-4 CUDA graph replays.", "counter", GRAPH_REPLAYS.load(Ordering::Relaxed)),
        ("velogb10_gemma4_spec_drafted_total", "Total Gemma-4 DFlash drafted tokens.", "counter", SPEC_DRAFTED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_spec_accepted_total", "Total Gemma-4 DFlash accepted tokens.", "counter", SPEC_ACCEPTED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_copy_rounds_total", "Total Gemma-4 copy-span rounds.", "counter", COPY_ROUNDS.load(Ordering::Relaxed)),
        ("velogb10_gemma4_copy_drafted_total", "Total Gemma-4 copy-span drafted tokens.", "counter", COPY_DRAFTED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_copy_accepted_total", "Total Gemma-4 copy-span accepted tokens.", "counter", COPY_ACCEPTED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_copy_prefill_steps_total", "Total Gemma-4 copy-prefill verify steps.", "counter", COPY_PREFILL_STEPS.load(Ordering::Relaxed)),
        ("velogb10_gemma4_copy_prefill_accepted_total", "Total Gemma-4 copy-prefill accepted tokens.", "counter", COPY_PREFILL_ACCEPTED.load(Ordering::Relaxed)),
        ("velogb10_gemma4_prefix_cache_hits_total", "Total Gemma-4 prefix cache hits.", "counter", PREFIX_HITS.load(Ordering::Relaxed)),
    ];
    for (name, help, kind, val) in rows {
        body.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {val}\n"));
    }
    if VELO_FABRIC_WORLD.load(Ordering::Relaxed) <= 1 {
        body.push_str(&format!(
            "# HELP velogb10_gemma4_tp_world Active Gemma-4 TP world size.\n# TYPE velogb10_gemma4_tp_world gauge\nvelogb10_gemma4_tp_world {}\n",
            VELO_FABRIC_WORLD.load(Ordering::Relaxed)
        ));
    }
    crate::copy_prefill::metrics_append(&mut body);
    crate::server::metrics_response(body)
}

async fn tokenize(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let text = body.get("prompt").or_else(|| body.get("text")).and_then(Value::as_str).unwrap_or("");
    let add_special = body.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    let ids = st.tok.encode(text, add_special).unwrap_or_default();
    Json(json!({ "tokens": ids, "count": ids.len(), "max_model_len": st.settings.max_seq_len }))
}

async fn detokenize(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let ids: Vec<u32> = body.get("tokens").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
        .unwrap_or_default();
    let skip = body.get("skip_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    let text = st.tok.decode(&ids, skip).unwrap_or_default();
    Json(json!({ "model": st.settings.model_name, "prompt": text, "text": text }))
}

/// Encode a raw `/v1/completions` prompt for Gemma 4.
///
/// Gemma 4's `tokenizer.json` ships an empty `TemplateProcessing` post-processor, so
/// `tok.encode(prompt, true)` does NOT prepend `<bos>` (`bos_token_id = 2`), even though
/// Gemma 4 relies on `<bos>` as its position-0 attention sink (and `chat_template.jinja`
/// always emits `<bos>` at index 0). Prepending `bos_id` once here — while avoiding a
/// double `<bos>` if the caller already started `prompt` with `<bos>` — restores full
/// completion quality on all Gemma 4 models.
fn encode_completion_prompt(tok: &QwenTokenizer, prompt: &str, bos_id: u32) -> Result<Vec<u32>> {
    let mut ids = tok.encode(prompt, true)?;
    if !ids.is_empty() && ids[0] != bos_id {
        ids.insert(0, bos_id);
    }
    Ok(ids)
}

async fn completions(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let req_id = REQUESTS_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("");
    let echo = body.get("echo").and_then(Value::as_bool).unwrap_or(false);
    let prompt_ids = match encode_completion_prompt(&st.tok, prompt, st.cfg.text.bos_token_id) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => return (StatusCode::BAD_REQUEST, Json(json!({"error": "empty prompt"}))).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e:#}")}))).into_response(),
    };
    if prompt_ids.len() >= st.settings.max_seq_len {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("prompt length {} exceeds max_seq_len {}", prompt_ids.len(), st.settings.max_seq_len), "type": "invalid_request_error", "code": "context_length_exceeded"}})),
        ).into_response();
    }
    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).map(|x| x as usize)
        .or(st.settings.default_max_tokens).unwrap_or(256);
    let temperature = body.get("temperature").and_then(Value::as_f64).map(|x| x as f32).unwrap_or(st.settings.temperature);
    let top_p = body.get("top_p").and_then(Value::as_f64).map(|x| (x as f32).clamp(0.0, 1.0)).unwrap_or(st.settings.top_p);
    let top_k = body.get("top_k").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(st.settings.top_k);
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = match crate::sampler::parse_min_p_and_penalties(&body) {
        Ok(v) => v,
        Err(msg) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": msg, "type": "invalid_request_error"}}))).into_response(),
    };
    let think_budget = match crate::think_budget::parse_value(body.get("thinking_token_budget")) {
        Ok(Some(b)) => match st.think_markers.clone() {
            Some(m) => {
                crate::metrics::think_budget_applied();
                Some(crate::think_budget::ThinkBudget::new(b, m, &prompt_ids))
            }
            None => {
                crate::think_budget::note_unsupported(Some(b), "Gemma-4");
                None
            }
        },
        Ok(None) => None,
        Err(msg) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": msg, "type": "invalid_request_error"}}))).into_response(),
    };
    let req_schema = crate::json_schema::compile_request_schema(
        body.get("response_format"),
        &st.tok,
        false,
        None,
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let seed = resolve_req_seed(&body, req_id, temperature);
    let stops = parse_stop_seqs(&body);
    let loop_cfg = st.settings.loop_detect;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);

    let cancel = Arc::new(AtomicBool::new(false));
    let (out_tx, mut out_rx) = tokio::sync::mpsc::unbounded_channel::<TokenMsg>();
    let prompt_len_init = prompt_ids.len();
    let req = WorkReq {
        req_id, kind: "cmpl", stream, prompt_ids, spans: vec![], image_urls: vec![],
        max_tokens, temperature, top_p, min_p, top_k, repetition_penalty, frequency_penalty, presence_penalty,
        seed, think_budget, schema: req_schema.mask, arrived: std::time::Instant::now(), cancel: cancel.clone(), out_tx,
    };
    if st.tx.send(req).await.is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "worker stopped"}))).into_response();
    }

    let created = unix_now();
    let cid = format!("cmpl-g4-{req_id}-{created}");

    if stream {
        let model_name = st.settings.model_name.clone();
        let tok = st.tok.clone();
        let eos_ids = st.cfg.text.eos_token_ids.clone();
        let echo_prefix = if echo && !prompt.is_empty() { Some(prompt.to_string()) } else { None };
        let (btx, brx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(256);
        tokio::spawn(async move {
            let mut guard = CancelGuard(cancel.clone(), true);
            if let Some(ep) = echo_prefix {
                let chunk = json!({
                    "id": cid, "object": "text_completion", "created": created, "model": model_name,
                    "choices": [{ "index": 0, "text": ep, "finish_reason": Value::Null }]
                }).to_string();
                if btx.send(Ok(sse_bytes(&chunk))).await.is_err() { return; }
            }
            let mut dec = IncDecoder::new();
            let mut stop_matcher = StopMatcher::new(stops);
            let mut loop_det = loop_cfg.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut finish_reason = "stop";
            let mut stop_reason: Option<&'static str> = None;
            let mut hit_stop = false;
            let mut prompt_tokens = prompt_len_init;
            let mut completion_tokens = 0usize;
            let mut spec_drafted = 0usize;
            let mut spec_accepted = 0usize;

            loop {
                let next = tokio::select! {
                    msg = tokio::time::timeout(Duration::from_secs(15), out_rx.recv()) => match msg {
                        Ok(m) => m,
                        Err(_) => {
                            if btx.send(Ok(Bytes::from_static(b": keep-alive\n\n"))).await.is_err() {
                                return;
                            }
                            continue;
                        }
                    },
                    _ = btx.closed() => return,
                };
                let Some(msg) = next else { break };
                match msg {
                    TokenMsg::Token(t) => {
                        if eos_ids.contains(&t) { continue; }
                        completion_tokens += 1;
                        let raw_piece = dec.push(&tok, t);
                        let (piece, matched) = stop_matcher.push(&raw_piece);
                        if !piece.is_empty() {
                            let chunk = json!({
                                "id": cid, "object": "text_completion", "created": created, "model": model_name,
                                "choices": [{ "index": 0, "text": piece, "finish_reason": Value::Null }]
                            }).to_string();
                            if btx.send(Ok(sse_bytes(&chunk))).await.is_err() { return; }
                        }
                        if matched.is_some() {
                            hit_stop = true;
                            finish_reason = "stop";
                            cancel.store(true, Ordering::SeqCst);
                            break;
                        }
                        if let Some(d) = loop_det.as_mut() {
                            if d.feed(t) {
                                let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                                crate::boot_report::warn(&format!(
                                    "gemma4 loop_detected (req #{req_id}): stopped after {} tokens (period={period})",
                                    d.total()
                                ));
                                finish_reason = "stop";
                                stop_reason = Some("loop_detected");
                                cancel.store(true, Ordering::SeqCst);
                                break;
                            }
                        }
                    }
                    TokenMsg::Done { finish_reason: fr, prompt_tokens: pt, completion_tokens: ct, spec_drafted: sd, spec_accepted: sa } => {
                        finish_reason = fr;
                        prompt_tokens = pt;
                        completion_tokens = ct;
                        spec_drafted = sd;
                        spec_accepted = sa;
                        break;
                    }
                    TokenMsg::Err(e) => {
                        let _ = btx.send(Ok(sse_bytes(&json!({"error": {"message": e, "type": "server_error"}}).to_string()))).await;
                        let _ = btx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        guard.1 = false;
                        return;
                    }
                }
            }
            if !hit_stop {
                let raw_tail = dec.flush(&tok);
                let (p1, matched) = stop_matcher.push(&raw_tail);
                if matched.is_some() {
                    hit_stop = true;
                    finish_reason = "stop";
                }
                let mut tail = p1;
                if !hit_stop {
                    tail.push_str(&stop_matcher.flush());
                }
                if !tail.is_empty() {
                    let chunk = json!({
                        "id": cid, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{ "index": 0, "text": tail, "finish_reason": Value::Null }]
                    }).to_string();
                    let _ = btx.send(Ok(sse_bytes(&chunk))).await;
                }
            }
            let mut end_choice = serde_json::Map::new();
            end_choice.insert("index".into(), json!(0));
            end_choice.insert("text".into(), json!(""));
            end_choice.insert("finish_reason".into(), json!(finish_reason));
            if let Some(sr) = stop_reason {
                end_choice.insert("stop_reason".into(), json!(sr));
            }
            let end_chunk = json!({
                "id": cid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [Value::Object(end_choice)]
            }).to_string();
            let _ = btx.send(Ok(sse_bytes(&end_chunk))).await;
            if include_usage {
                let usage_chunk = json!({
                    "id": cid, "object": "text_completion", "created": created, "model": model_name,
                    "choices": [],
                    "usage": build_usage_json(prompt_tokens, completion_tokens, 0, spec_drafted, spec_accepted),
                }).to_string();
                let _ = btx.send(Ok(sse_bytes(&usage_chunk))).await;
            }
            let _ = btx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            guard.1 = false;
        });
        let mut resp = sse_response(brx);
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        return resp;
    }

    let mut guard = CancelGuard(cancel.clone(), true);
    let mut dec = IncDecoder::new();
    let mut stop_matcher = StopMatcher::new(stops);
    let mut loop_det = loop_cfg.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let mut text = if echo { prompt.to_string() } else { String::new() };
    let mut finish_reason = "stop";
    let mut stop_reason: Option<&'static str> = None;
    let mut hit_stop = false;
    let mut prompt_tokens = prompt_len_init;
    let mut completion_tokens = 0usize;
    let mut gen_count = 0usize;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;
    while let Some(msg) = out_rx.recv().await {
        match msg {
            TokenMsg::Token(t) => {
                if st.cfg.text.eos_token_ids.contains(&t) { continue; }
                gen_count += 1;
                let raw_piece = dec.push(&st.tok, t);
                let (piece, matched) = stop_matcher.push(&raw_piece);
                text.push_str(&piece);
                if matched.is_some() {
                    hit_stop = true;
                    finish_reason = "stop";
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(t) {
                        let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!(
                            "gemma4 loop_detected (req #{req_id}): stopped after {} tokens (period={period})",
                            d.total()
                        ));
                        finish_reason = "stop";
                        stop_reason = Some("loop_detected");
                        cancel.store(true, Ordering::SeqCst);
                        break;
                    }
                }
            }
            TokenMsg::Done { finish_reason: fr, prompt_tokens: pt, completion_tokens: ct, spec_drafted: sd, spec_accepted: sa } => {
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                spec_drafted = sd;
                spec_accepted = sa;
                break;
            }
            TokenMsg::Err(e) => {
                guard.1 = false;
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
            }
        }
    }
    guard.1 = false;
    if !hit_stop {
        let raw_tail = dec.flush(&st.tok);
        let (p1, matched) = stop_matcher.push(&raw_tail);
        text.push_str(&p1);
        if matched.is_some() {
            finish_reason = "stop";
        } else {
            text.push_str(&stop_matcher.flush());
        }
    }
    let mut choice = serde_json::Map::new();
    choice.insert("index".into(), json!(0));
    choice.insert("text".into(), json!(text));
    choice.insert("finish_reason".into(), json!(finish_reason));
    if let Some(sr) = stop_reason {
        choice.insert("stop_reason".into(), json!(sr));
    }
    Json(json!({
        "id": cid,
        "object": "text_completion",
        "created": created,
        "model": st.settings.model_name,
        "choices": [Value::Object(choice)],
        "usage": build_usage_json(prompt_tokens, completion_tokens.max(gen_count), 0, spec_drafted, spec_accepted),
    })).into_response()
}

fn scrub_g4_events(sc: Option<&mut crate::tool_scrub::Scrubber>, evs: Vec<ParseEvent>) -> Vec<ParseEvent> {
    let Some(sc) = sc else { return evs };
    let mut out = Vec::with_capacity(evs.len());
    for ev in evs {
        match ev {
            ParseEvent::Reasoning(r) => {
                let s = sc.push_reasoning(&r).into_owned();
                if !s.is_empty() { out.push(ParseEvent::Reasoning(s)); }
            }
            ParseEvent::Content(c) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(ParseEvent::Reasoning(r)); }
                let s = sc.push_content(&c).into_owned();
                if !s.is_empty() { out.push(ParseEvent::Content(s)); }
            }
            ParseEvent::ToolCall(mut tc) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(ParseEvent::Reasoning(r)); }
                let c = sc.finish_content("");
                if !c.is_empty() { out.push(ParseEvent::Content(c)); }
                tc.arguments_json = sc.scrub_full(&tc.arguments_json).into_owned();
                out.push(ParseEvent::ToolCall(tc));
            }
        }
    }
    out
}

fn scrub_g4_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<ParseEvent> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() { out.push(ParseEvent::Reasoning(r)); }
    let c = sc.finish_content("");
    if !c.is_empty() { out.push(ParseEvent::Content(c)); }
    out
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let req_id = REQUESTS_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let prep = match prepare_request(&body, st.settings.default_thinking) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}))).into_response(),
    };
    let rendered = match render_template(&st.template, &prep, true) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}))).into_response(),
    };
    let starts_in_thought = prompt_opens_thought(&rendered);
    let prompt_ids = match st.tok.encode(&rendered, false) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "empty prompt", "type": "invalid_request_error"}}))).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": format!("tokenize: {e:#}"), "type": "server_error"}}))).into_response(),
    };
    if prompt_ids.len() >= st.settings.max_seq_len {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("prompt length {} exceeds max_seq_len {}", prompt_ids.len(), st.settings.max_seq_len), "type": "invalid_request_error", "code": "context_length_exceeded"}})),
        ).into_response();
    }
    let max_tokens = body.get("max_tokens").or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64).map(|x| x as usize)
        .or(st.settings.default_max_tokens)
        .unwrap_or(4096);
    let temperature = body.get("temperature").and_then(Value::as_f64).map(|x| x as f32).unwrap_or(st.settings.temperature);
    let top_p = body.get("top_p").and_then(Value::as_f64).map(|x| (x as f32).clamp(0.0, 1.0)).unwrap_or(st.settings.top_p);
    let top_k = body.get("top_k").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(st.settings.top_k);
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = match crate::sampler::parse_min_p_and_penalties(&body) {
        Ok(v) => v,
        Err(msg) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": msg, "type": "invalid_request_error"}}))).into_response(),
    };
    let think_budget = match crate::think_budget::parse_value(body.get("thinking_token_budget")) {
        Ok(Some(b)) => match st.think_markers.clone() {
            Some(m) => {
                crate::metrics::think_budget_applied();
                Some(crate::think_budget::ThinkBudget::new(b, m, &prompt_ids))
            }
            None => {
                crate::think_budget::note_unsupported(Some(b), "Gemma-4");
                None
            }
        },
        Ok(None) => None,
        Err(msg) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": msg, "type": "invalid_request_error"}}))).into_response(),
    };
    let req_schema = crate::json_schema::compile_request_schema(
        body.get("response_format"),
        &st.tok,
        starts_in_thought,
        st.think_markers.as_ref().and_then(|m| (m.end.len() == 1).then(|| m.end[0])),
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let seed = resolve_req_seed(&body, req_id, temperature);
    let stops = parse_stop_seqs(&body);
    let loop_cfg = st.settings.loop_detect;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    let image_urls: Vec<String> = prep.images.iter().map(|i| i.url.clone()).collect();
    let prompt_len_init = prompt_ids.len();

    let created = unix_now();
    let cid = format!("chatcmpl-g4-{req_id}-{created}");
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(body.get("messages")));
    let trace_turn = if crate::tool_trace::has_tool_context(&body) {
        crate::tool_trace::capture(
            &rendered,
            json!({
                "family": "gemma4", "model": st.settings.model_name, "stream": stream,
                "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
            }),
        )
    } else {
        None
    };
    let otel_req = if stream {
        st.otel.as_ref().map(|sink| {
            let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
            sink.open_from_json(sid, &body, &cid).1
        })
    } else {
        None
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let (out_tx, mut out_rx) = tokio::sync::mpsc::unbounded_channel::<TokenMsg>();
    let req = WorkReq {
        req_id,
        kind: "chat",
        stream,
        prompt_ids,
        spans: vec![],
        image_urls,
        max_tokens,
        temperature,
        top_p,
        min_p,
        top_k,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        seed,
        think_budget,
        schema: req_schema.mask,
        arrived: std::time::Instant::now(),
        cancel: cancel.clone(),
        out_tx,
    };
    if st.tx.send(req).await.is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "gemma4 worker stopped", "type": "server_error"}}))).into_response();
    }

    if stream {
        let model_name = st.settings.model_name.clone();
        let tok = st.tok.clone();
        let eos_ids = st.cfg.text.eos_token_ids.clone();
        let (btx, brx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(512);
        tokio::spawn(async move {
            let mut guard = CancelGuard(cancel.clone(), true);
            let mut parser = StreamParser::new(starts_in_thought);
            let mut dec = IncDecoder::new();
            let mut stop_matcher = StopMatcher::new(stops);
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut raw_trace = String::new();
            let mut trace_content = String::new();
            let mut trace_calls: Vec<crate::tokenizer::ToolCall> = Vec::new();
            let mut loop_det = loop_cfg.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut tc_idx = 0usize;
            let mut saw_tool = false;
            let mut role_sent = false;
            let mut reasoning_tokens = 0usize;
            let mut prompt_tokens = prompt_len_init;
            let mut completion_tokens = 0usize;
            let mut spec_drafted = 0usize;
            let mut spec_accepted = 0usize;
            let mut finish_reason = "stop";
            let mut stop_reason: Option<&'static str> = None;
            let mut hit_stop = false;

            let role_chunk_str = json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": Value::Null }]
            }).to_string();
            if let Some(ot) = otel_req.as_ref() {
                ot.start(&role_chunk_str);
            }

            let emit_events = |evs: Vec<ParseEvent>, tc_idx: &mut usize, saw_tool: &mut bool, cid: &str, created: i64, model_name: &str| -> Vec<String> {
                let mut chunks = Vec::new();
                for ev in evs {
                    let delta = match ev {
                        ParseEvent::Reasoning(r) => json!({ "reasoning_content": r }),
                        ParseEvent::Content(c) => json!({ "content": c }),
                        ParseEvent::ToolCall(tc) => {
                            *saw_tool = true;
                            let idx = *tc_idx;
                            *tc_idx += 1;
                            json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "id": format!("call_g4_{idx}"),
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments_json }
                                }]
                            })
                        }
                    };
                    chunks.push(json!({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }]
                    }).to_string());
                }
                chunks
            };

            loop {
                let next = tokio::select! {
                    msg = tokio::time::timeout(Duration::from_secs(15), out_rx.recv()) => match msg {
                        Ok(m) => m,
                        Err(_) => {
                            if btx.send(Ok(Bytes::from_static(b": keep-alive\n\n"))).await.is_err() {
                                return;
                            }
                            continue;
                        }
                    },
                    _ = btx.closed() => return,
                };
                let Some(msg) = next else { break };
                match msg {
                    TokenMsg::Token(t) => {
                        if eos_ids.contains(&t) { continue; }
                        completion_tokens += 1;
                        if !role_sent {
                            role_sent = true;
                            if btx.send(Ok(sse_bytes(&role_chunk_str))).await.is_err() { return; }
                        }
                        let raw_piece = dec.push(&tok, t);
                        if trace_turn.is_some() { raw_trace.push_str(&raw_piece); }
                        let (piece, matched) = stop_matcher.push(&raw_piece);
                        let was_in_thought = parser.is_in_thought();
                        if !piece.is_empty() {
                            let evs = parser.push(&piece);
                            if trace_turn.is_some() {
                                for e in &evs {
                                    match e {
                                        ParseEvent::Content(c) => trace_content.push_str(c),
                                        ParseEvent::ToolCall(tc) => trace_calls.push(crate::tokenizer::ToolCall {
                                            id: format!("call_g4_{}", trace_calls.len()),
                                            kind: "function".into(),
                                            function: crate::tokenizer::FunctionCall { name: tc.name.clone(), arguments: tc.arguments_json.clone() },
                                        }),
                                        ParseEvent::Reasoning(_) => {}
                                    }
                                }
                            }
                            let emitted_reasoning = evs.iter().any(|e| matches!(e, ParseEvent::Reasoning(_)));
                            if was_in_thought || emitted_reasoning || parser.is_in_thought() {
                                reasoning_tokens += 1;
                            }
                            let served = scrub_g4_events(scrubber.as_mut(), evs);
                            for s in emit_events(served, &mut tc_idx, &mut saw_tool, &cid, created, &model_name) {
                                if let Some(ot) = otel_req.as_ref() { ot.delta(&s); }
                                if btx.send(Ok(sse_bytes(&s))).await.is_err() { return; }
                            }
                        } else if was_in_thought {
                            reasoning_tokens += 1;
                        }
                        if matched.is_some() {
                            hit_stop = true;
                            finish_reason = "stop";
                            cancel.store(true, Ordering::SeqCst);
                            break;
                        }
                        if let Some(d) = loop_det.as_mut() {
                            if d.feed(t) {
                                let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                                crate::boot_report::warn(&format!(
                                    "gemma4 loop_detected (req #{req_id}): stopped after {} tokens (period={period})",
                                    d.total()
                                ));
                                finish_reason = "stop";
                                stop_reason = Some("loop_detected");
                                cancel.store(true, Ordering::SeqCst);
                                break;
                            }
                        }
                    }
                    TokenMsg::Done { finish_reason: fr, prompt_tokens: pt, completion_tokens: ct, spec_drafted: sd, spec_accepted: sa } => {
                        finish_reason = if saw_tool { "tool_calls" } else { fr };
                        prompt_tokens = pt;
                        completion_tokens = ct;
                        spec_drafted = sd;
                        spec_accepted = sa;
                        break;
                    }
                    TokenMsg::Err(e) => {
                        let _ = btx.send(Ok(sse_bytes(&json!({"error": {"message": e, "type": "server_error"}}).to_string()))).await;
                        let _ = btx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        guard.1 = false;
                        return;
                    }
                }
            }
            if !role_sent {
                let _ = btx.send(Ok(sse_bytes(&role_chunk_str))).await;
            }
            if !hit_stop {
                let rem_raw = dec.flush(&tok);
                if trace_turn.is_some() { raw_trace.push_str(&rem_raw); }
                let (p1, matched) = stop_matcher.push(&rem_raw);
                if matched.is_some() {
                    hit_stop = true;
                    finish_reason = "stop";
                }
                let mut rem = p1;
                if !hit_stop {
                    rem.push_str(&stop_matcher.flush());
                }
                if !rem.is_empty() {
                    let evs = parser.push(&rem);
                    if trace_turn.is_some() {
                        for e in &evs {
                            match e {
                                ParseEvent::Content(c) => trace_content.push_str(c),
                                ParseEvent::ToolCall(tc) => trace_calls.push(crate::tokenizer::ToolCall {
                                    id: format!("call_g4_{}", trace_calls.len()),
                                    kind: "function".into(),
                                    function: crate::tokenizer::FunctionCall { name: tc.name.clone(), arguments: tc.arguments_json.clone() },
                                }),
                                ParseEvent::Reasoning(_) => {}
                            }
                        }
                    }
                    let served = scrub_g4_events(scrubber.as_mut(), evs);
                    for s in emit_events(served, &mut tc_idx, &mut saw_tool, &cid, created, &model_name) {
                        if let Some(ot) = otel_req.as_ref() { ot.delta(&s); }
                        let _ = btx.send(Ok(sse_bytes(&s))).await;
                    }
                }
            }
            let raw_tail = parser.finish();
            if trace_turn.is_some() {
                for e in &raw_tail {
                    match e {
                        ParseEvent::Content(c) => trace_content.push_str(c),
                        ParseEvent::ToolCall(tc) => trace_calls.push(crate::tokenizer::ToolCall {
                            id: format!("call_g4_{}", trace_calls.len()),
                            kind: "function".into(),
                            function: crate::tokenizer::FunctionCall { name: tc.name.clone(), arguments: tc.arguments_json.clone() },
                        }),
                        ParseEvent::Reasoning(_) => {}
                    }
                }
            }
            let mut tail = scrub_g4_events(scrubber.as_mut(), raw_tail);
            tail.extend(scrub_g4_tail(scrubber.as_mut()));
            for s in emit_events(tail, &mut tc_idx, &mut saw_tool, &cid, created, &model_name) {
                if let Some(ot) = otel_req.as_ref() { ot.delta(&s); }
                let _ = btx.send(Ok(sse_bytes(&s))).await;
            }
            if saw_tool && stop_reason.is_none() { finish_reason = "tool_calls"; }
            if let Some(turn) = trace_turn.as_ref() {
                crate::tool_trace::log(turn, &raw_trace, &raw_trace, Some(&trace_content), &trace_calls, finish_reason);
            }
            let mut end_choice = serde_json::Map::new();
            end_choice.insert("index".into(), json!(0));
            end_choice.insert("delta".into(), json!({}));
            end_choice.insert("finish_reason".into(), json!(finish_reason));
            if let Some(sr) = stop_reason {
                end_choice.insert("stop_reason".into(), json!(sr));
            }
            let end_chunk = json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [Value::Object(end_choice)]
            }).to_string();
            if let Some(ot) = otel_req.as_ref() { ot.end(&end_chunk); }
            let _ = btx.send(Ok(sse_bytes(&end_chunk))).await;
            if include_usage {
                let usage_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": build_usage_json(
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens.min(completion_tokens),
                        spec_drafted,
                        spec_accepted,
                    ),
                }).to_string();
                let _ = btx.send(Ok(sse_bytes(&usage_chunk))).await;
            }
            let _ = btx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            guard.1 = false;
        });
        let mut resp = sse_response(brx);
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        return resp;
    }

    // Non-streaming completion
    let mut guard = CancelGuard(cancel.clone(), true);
    let mut dec = IncDecoder::new();
    let mut stop_matcher = StopMatcher::new(stops);
    let mut loop_det = loop_cfg.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let mut raw_text = String::new();
    let mut gen_count = 0usize;
    let mut finish_reason = "stop";
    let mut stop_reason: Option<&'static str> = None;
    let mut hit_stop = false;
    let mut prompt_tokens = prompt_len_init;
    let mut completion_tokens = 0usize;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;
    while let Some(msg) = out_rx.recv().await {
        match msg {
            TokenMsg::Token(t) => {
                if st.cfg.text.eos_token_ids.contains(&t) { continue; }
                gen_count += 1;
                let raw_piece = dec.push(&st.tok, t);
                let (piece, matched) = stop_matcher.push(&raw_piece);
                raw_text.push_str(&piece);
                if matched.is_some() {
                    hit_stop = true;
                    finish_reason = "stop";
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(t) {
                        let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!(
                            "gemma4 loop_detected (req #{req_id}): stopped after {} tokens (period={period})",
                            d.total()
                        ));
                        finish_reason = "stop";
                        stop_reason = Some("loop_detected");
                        cancel.store(true, Ordering::SeqCst);
                        break;
                    }
                }
            }
            TokenMsg::Done { finish_reason: fr, prompt_tokens: pt, completion_tokens: ct, spec_drafted: sd, spec_accepted: sa } => {
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                spec_drafted = sd;
                spec_accepted = sa;
                break;
            }
            TokenMsg::Err(e) => {
                guard.1 = false;
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e, "type": "server_error"}}))).into_response();
            }
        }
    }
    guard.1 = false;
    if !hit_stop {
        let raw_tail = dec.flush(&st.tok);
        let (p1, matched) = stop_matcher.push(&raw_tail);
        raw_text.push_str(&p1);
        if matched.is_some() {
            finish_reason = "stop";
        } else {
            raw_text.push_str(&stop_matcher.flush());
        }
    }

    let (mut reasoning, mut content, mut tool_calls) = parse_full(&raw_text, starts_in_thought);
    if !tool_calls.is_empty() && stop_reason.is_none() { finish_reason = "tool_calls"; }
    if let Some(turn) = trace_turn.as_ref() {
        let calls: Vec<crate::tokenizer::ToolCall> = tool_calls.iter().enumerate().map(|(i, tc)| crate::tokenizer::ToolCall {
            id: format!("call_g4_{i}"),
            kind: "function".into(),
            function: crate::tokenizer::FunctionCall { name: tc.name.clone(), arguments: tc.arguments_json.clone() },
        }).collect();
        crate::tool_trace::log(turn, &raw_text, &raw_text, Some(&content), &calls, finish_reason);
    }
    if let Some(msgs) = scrub_msgs.as_ref() {
        let sc = crate::tool_scrub::Scrubber::new(scrub_mode, msgs);
        reasoning = sc.scrub_full(&reasoning).into_owned();
        content = sc.scrub_full(&content).into_owned();
        for tc in &mut tool_calls {
            tc.arguments_json = sc.scrub_full(&tc.arguments_json).into_owned();
        }
    }
    let reasoning_tokens = if reasoning.is_empty() {
        0
    } else {
        st.tok.encode(&reasoning, false).map(|v| v.len()).unwrap_or(0)
    };
    let final_ct = completion_tokens.max(gen_count);

    let mut msg = serde_json::Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert("content".into(), if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) });
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".into(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        let tcs: Vec<Value> = tool_calls.iter().enumerate().map(|(i, tc)| {
            json!({
                "id": format!("call_g4_{i}"),
                "type": "function",
                "function": { "name": tc.name, "arguments": tc.arguments_json }
            })
        }).collect();
        msg.insert("tool_calls".into(), Value::Array(tcs));
    }

    let mut choice = serde_json::Map::new();
    choice.insert("index".into(), json!(0));
    choice.insert("message".into(), Value::Object(msg));
    choice.insert("finish_reason".into(), json!(finish_reason));
    if let Some(sr) = stop_reason {
        choice.insert("stop_reason".into(), json!(sr));
    }

    let mut resp = Json(json!({
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": st.settings.model_name,
        "choices": [Value::Object(choice)],
        "usage": build_usage_json(
            prompt_tokens,
            final_ct,
            reasoning_tokens.min(final_ct),
            spec_drafted,
            spec_accepted,
        ),
    })).into_response();
    crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_stop_seqs_and_utf8_stop_matcher() {
        assert!(parse_stop_seqs(&json!({})).is_empty());
        assert!(parse_stop_seqs(&json!({"stop": ""})).is_empty());
        assert_eq!(parse_stop_seqs(&json!({"stop": "END"})), vec!["END"]);
        assert_eq!(
            parse_stop_seqs(&json!({"stop": ["", "END", "END", "STOP"]})),
            vec!["END", "STOP"]
        );

        // Split across token boundaries: "fooE" + "NDbar" with stop = "END"
        let mut m = StopMatcher::new(vec!["END".into()]);
        assert_eq!(m.push("fooE"), ("foo".into(), None));
        assert_eq!(m.push("NDbar"), ("".into(), Some("END".into())));

        // Overlapping prefix: stop = "aab", input = "aa" + "ab"
        let mut m2 = StopMatcher::new(vec!["aab".into()]);
        assert_eq!(m2.push("aa"), ("".into(), None));
        assert_eq!(m2.push("ab"), ("a".into(), Some("aab".into())));

        // Multi-byte UTF-8 boundary safety: stop = "éé"
        let mut m3 = StopMatcher::new(vec!["éé".into()]);
        assert_eq!(m3.push("hé"), ("h".into(), None));
        assert_eq!(m3.push("llo"), ("éllo".into(), None));
        assert_eq!(m3.flush(), "");

        // Zero holdback when suffix doesn't match any stop prefix
        let mut m4 = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(m4.push("hello world"), ("hello world".into(), None));
        assert_eq!(m4.push("ST"), ("".into(), None));
        assert_eq!(m4.flush(), "ST");

        // Earliest match wins among multiple stops
        let mut m5 = StopMatcher::new(vec!["World".into(), "lo".into()]);
        assert_eq!(m5.push("Hello World"), ("Hel".into(), Some("lo".into())));
    }

    #[test]
    fn setup_defaults_lanes_reasoning_and_loop_detect() {
        let model_dir = "/path/to/models/gemma-4-31B-it-NVFP4-RedHatAI";
        if !Path::new(model_dir).join("config.json").is_file() {
            return;
        }
        let s1 = setup(&["gb10".into(), "--tp".into(), "1".into()], model_dir).unwrap();
        assert_eq!(s1.lanes, 4);
        assert!(s1.settings.default_thinking);
        assert_eq!(s1.settings.loop_detect, Some((300, 3)));
        assert_eq!(s1.kv_mode, G4KvMode::Bf12);

        let s8 = setup(
            &[
                "gb10".into(),
                "--tp".into(), "8".into(),
                "--reasoning-effort".into(), "no_think".into(),
                "--loop-detect".into(), "off".into(),
            ],
            model_dir,
        ).unwrap();
        assert_eq!(s8.lanes, 8);
        assert!(!s8.settings.default_thinking);
        assert_eq!(s8.settings.loop_detect, None);
    }

    #[test]
    fn copy_opts_defaults_and_overrides() {
        let dense = CopyOpts::resolve(&[], false);
        assert!(dense.enabled && dense.max_w == 31 && dense.start_w == 8 && dense.lanes_on && !dense.prefill_on);

        let moe = CopyOpts::resolve(&[], true);
        assert!(moe.enabled && moe.max_w == 15 && moe.start_w == 4 && !moe.lanes_on && !moe.prefill_on);

        let args: Vec<String> = [
            "gb10", "--copy-span", "on", "--copy-span-min-n", "12", "--copy-span-max-w", "24",
            "--copy-span-start-w", "6", "--copy-span-prefill", "on", "--copy-span-prefill-max-rows", "1024",
            "--copy-span-lanes", "on",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let custom = CopyOpts::resolve(&args, true);
        assert!(custom.enabled && custom.min_n == 12 && custom.max_w == 24 && custom.start_w == 6);
        assert!(custom.prefill_on && custom.prefill_max_rows == 1024 && custom.lanes_on);

        let off_args: Vec<String> = ["gb10", "--copy-span", "off", "--copy-span-prefill", "on"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let off = CopyOpts::resolve(&off_args, false);
        assert!(!off.enabled && !off.prefill_on && !off.lanes_on);
    }

    #[test]
    fn copy_tier1_to_tier2_cursor_promotion_and_rollback() {
        // Synthetic prompt containing a 600-token unique block, followed by a 16-token prefix of that block
        let block: Vec<u32> = (1000..1600).collect();
        let mut init_ctx = block.clone();
        init_ctx.extend_from_slice(&[9999, 9998]); // separator
        init_ctx.extend_from_slice(&block[..16]); // 16-token match ending in anchor = block[15]

        let mut cfg = CopySpanCfg::new(16);
        cfg.start_w = 8;
        let mut cs = CopySpan::new(&init_ctx, cfg);

        // Tier 1 Search proposal: proposes 8 tokens (`start_w = 8`) starting at block[16]
        let p1 = cs.propose(31).expect("tier-1 search hit");
        assert_eq!(p1.tokens, block[16..24]);
        // Model accepts all 8 + bonus = block[24] -> cursor becomes live at block[25]
        let mut em1 = p1.tokens.clone();
        em1.push(block[24]);
        cs.commit(Some(&p1), 8, &em1);
        assert!(cs.cursor().is_some());
        assert_eq!(cs.cursor_run(), 9);
        assert!(cs.cursor_left() >= 500);

        // Tier 2 stretch offer via copy_prefill::offered_len + propose_span
        let offer = crate::copy_prefill::offered_len(1, 512, 2048, cs.cursor_left(), 1000);
        assert_eq!(offer, 159); // CPV_RUNGS[1] - 1 = 159 copied tokens (+1 anchor = 160 rows!)
        let p2 = cs.propose_span(offer).expect("tier-2 stretch proposal");
        assert_eq!(p2.tokens, block[25..25 + 159]);
        // Simulate disagreement at token 40 (model emits 77777 instead of block[25+40])
        let mut em2 = p2.tokens[..40].to_vec();
        em2.push(77777);
        cs.commit(Some(&p2), 40, &em2);
        // Cursor drops cleanly on mismatch and history records ended copy length (9 + 40 = 49)
        assert!(cs.cursor().is_none());
        assert_eq!(cs.copy_len_hist(), 49.0);
    }

    #[test]
    fn completion_prompt_prepends_bos_once() {
        let model_dir = [
            "/path/to/models/gemma-4-31B-it-NVFP4-RedHatAI",
            "/path/to/models/gemma-4-26B-A4B-it-NVFP4-RedHatAI",
        ]
        .into_iter()
        .find(|d| Path::new(d).join("tokenizer.json").is_file());
        let Some(dir) = model_dir else { return };
        let tok = QwenTokenizer::from_file(&format!("{dir}/tokenizer.json")).expect("load gemma4 tokenizer");
        let bos = crate::gemma4::chat::special::BOS_ID;
        let ids = encode_completion_prompt(&tok, "The capital of France is", bos).unwrap();
        assert_eq!(ids.first().copied(), Some(bos), "raw /v1/completions prompt must start with <bos>");
        assert!(ids.len() >= 6);
        let ids_explicit = encode_completion_prompt(&tok, "<bos>The capital of France is", bos).unwrap();
        assert_eq!(ids_explicit, ids, "explicit <bos> must not be duplicated");
        let empty = encode_completion_prompt(&tok, "", bos).unwrap();
        assert!(empty.is_empty());
    }
}
