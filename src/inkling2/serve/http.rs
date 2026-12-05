//! The Inkling-2 HTTP surface: `/v1/chat/completions` (streamed and not), `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, `/health`, `/metrics`.
//!
//! Why not the shared `server::create_router` handler: that handler splits `<think>` text and finds `<tool_call` markup in the decoded
//! string; this model frames reasoning and calls with control TOKENS (`<|content_thinking|>`, `<|content_invoke_tool_json|>`), which
//! decode to nothing. Serving it through the shared parser would return the control-free text as one answer: a reply that looks fine
//! and has silently lost its reasoning and its calls. So this family parses by token id (`chat::parse`) behind its own router, as
//! DeepSeek-V4.1 does, and reuses the shared listener, boot report, logger and metrics.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::Value;
use tokio::sync::mpsc;

use super::super::chat::request::{self, ApiError, Defaults, Rendered};
use super::forward::{Forward, ForwardError, Job};
use super::metrics as m;
use super::output::{self as o, Assembler, Delta};
use crate::tokenizer::QwenTokenizer;

/// What the boot resolved.
pub struct Settings {
    pub model_name: String,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    /// the pack's `generation_config.json` (temperature 1.0; top_p / top_k when it has them)
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub effort: Option<String>,
    /// `--image-max-tokens`: the per-image LM token cap (above it an image is downscaled)
    pub image_max_tokens: usize,
    /// WP08 `--loop-detect`: `Some((window, min_reps))` (default `Some((300, 3))`) or `None` when disabled.
    pub loop_detect: Option<(usize, usize)>,
}

pub struct App {
    pub settings: Settings,
    pub tok: Arc<QwenTokenizer>,
    pub forward: Arc<dyn Forward>,
    pub created: i64,
    pub otel: Option<Arc<crate::otel::OtelSink>>,
}

pub fn router(app: Arc<App>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(completions))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/health", get(health))
            .route("/metrics", get(metrics)),
    )
    .with_state(app)
}

fn json_response(status: u16, body: String) -> Response {
    crate::server::json_response(status, body)
}
fn api_error(e: &ApiError) -> Response { json_response(e.status, e.json()) }
fn model_json(a: &App) -> Value {
    crate::server::model_card(&a.settings.model_name, a.created, "velogb10", a.settings.max_seq_len)
}

async fn models(State(a): State<Arc<App>>) -> Response {
    crate::server::models_list_response(model_json(&a))
}
async fn model_one(State(a): State<Arc<App>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    crate::server::model_one_response(&id, &a.settings.model_name, model_json(&a))
}

/// The shared server's error body for the tokenizer routes.
fn tok_bad(msg: String) -> Response {
    json_response(400, serde_json::json!({"error": {"message": msg, "type": "invalid_request_error", "code": "invalid_request_error"}}).to_string())
}

/// The `model` field the tokenizer routes require: it must name the served model.
fn tok_model(a: &App, v: &Value) -> Result<String, Response> {
    let Some(model) = v.get("model").and_then(|x| x.as_str()) else {
        return Err(tok_bad("'model' is required and must name the served model (see GET /v1/models)".into()));
    };
    if model != a.settings.model_name {
        return Err(tok_bad(format!("model '{model}' not found. Available: {}", a.settings.model_name)));
    }
    Ok(model.to_string())
}

/// `POST /v1/tokenize`, matching the shared server and DeepSeek-V4.1: `prompt` (text or token ids) or `messages`
/// (rendered by Inkling-2's chat template, with `tools` / `reasoning_effort` / `chat_template_kwargs` and image
/// expansion when vision is enabled, so `count` equals the `prompt_tokens` of the same chat request);
/// `add_special_tokens` (default true), `truncate_prompt_tokens` (keeps the LAST n). Answers `{tokens, count, max_model_len}`.
async fn tokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) { Ok(v) => v, Err(e) => return tok_bad(format!("body is not JSON: {e}")) };
    if let Err(r) = tok_model(&a, &v) { return r; }
    let add_special = match v.get("add_special_tokens") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return tok_bad("'add_special_tokens' must be a boolean".into()),
    };
    let truncate: Option<usize> = match v.get("truncate_prompt_tokens") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_u64() { Some(x @ 1..) => Some(x as usize), _ => return tok_bad("'truncate_prompt_tokens' must be an integer >= 1".into()) },
        Some(_) => return tok_bad("'truncate_prompt_tokens' must be an integer >= 1".into()),
    };
    let has_prompt = v.get("prompt").map_or(false, |x| !x.is_null());
    let has_messages = v.get("messages").map_or(false, |x| !x.is_null());
    if has_prompt && has_messages { return tok_bad("provide exactly one of 'prompt' or 'messages'".into()); }
    let a2 = a.clone();
    let mut tokens: Vec<u32> = if has_messages {
        let r = tokio::task::spawn_blocking(move || -> Result<Vec<u32>, ApiError> {
            // max_seq_len: 0 defers the context-length check until after truncate_prompt_tokens below.
            let d = Defaults { effort: a2.settings.effort.clone(), max_seq_len: 0 };
            let mut rendered = request::render(&v, &d, &a2.tok)?;
            if rendered.n_images > 0 && a2.forward.vision() {
                crate::inkling2::vision::serve::prepare(&mut rendered, a2.settings.image_max_tokens, 0)?;
            }
            Ok(rendered.prompt_ids)
        }).await;
        match r {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return api_error(&e),
            Err(_) => return tok_bad("tokenization panicked".into()),
        }
    } else {
        match v.get("prompt") {
            Some(Value::String(t)) if t.is_empty() => Vec::new(),
            Some(Value::String(t)) => {
                let text = t.clone();
                match tokio::task::spawn_blocking(move || a2.tok.encode(&text, add_special)).await {
                    Ok(Ok(x)) => x,
                    Ok(Err(e)) => return tok_bad(format!("tokenization failed: {e}")),
                    Err(_) => return tok_bad("tokenization panicked".into()),
                }
            }
            Some(Value::Array(items)) => {
                let vocab = a.tok.vocab_size();
                let mut ids = Vec::with_capacity(items.len());
                for it in items {
                    match it.as_u64() {
                        Some(id) if (id as usize) < vocab => ids.push(id as u32),
                        _ => return tok_bad(format!("'prompt' ids must be integers in [0, {vocab}) (got {it})")),
                    }
                }
                ids
            }
            _ => return tok_bad("'prompt' must be a string or a list of token ids, or use 'messages'".into()),
        }
    };
    if let Some(n) = truncate { if tokens.len() > n { tokens.drain(..tokens.len() - n); } }
    if tokens.len() >= a.settings.max_seq_len {
        return json_response(400, serde_json::json!({"error": {
            "message": format!("This model's maximum context length is {} tokens, but the prompt came to {} tokens. Shorten the input, or pass truncate_prompt_tokens to keep the last n tokens.", a.settings.max_seq_len, tokens.len()),
            "type": "invalid_request_error", "code": "context_length_exceeded"
        }}).to_string());
    }
    let count = tokens.len();
    json_response(200, serde_json::json!({"tokens": tokens, "count": count, "max_model_len": a.settings.max_seq_len}).to_string())
}

/// `POST /v1/detokenize`: `{model, tokens, skip_special_tokens?}` -> `{model, prompt}`.
async fn detokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) { Ok(v) => v, Err(e) => return tok_bad(format!("body is not JSON: {e}")) };
    let model = match tok_model(&a, &v) { Ok(m) => m, Err(r) => return r };
    let Some(items) = v.get("tokens").and_then(|x| x.as_array()) else { return tok_bad("'tokens' is required and must be a list of token ids".into()) };
    let vocab = a.tok.vocab_size();
    let mut ids: Vec<u32> = Vec::with_capacity(items.len());
    for it in items {
        match it.as_u64() {
            Some(id) if (id as usize) < vocab => ids.push(id as u32),
            _ => return tok_bad(format!("'tokens' ids must be integers in [0, {vocab}) (got {it})")),
        }
    }
    let skip = match v.get("skip_special_tokens") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return tok_bad("'skip_special_tokens' must be a boolean".into()),
    };
    let a2 = a.clone();
    match tokio::task::spawn_blocking(move || a2.tok.decode(&ids, skip)).await {
        Ok(Ok(p)) => json_response(200, serde_json::json!({"model": model, "prompt": p}).to_string()),
        Ok(Err(e)) => tok_bad(format!("detokenization failed: {e}")),
        Err(_) => tok_bad("detokenization panicked".into()),
    }
}
async fn health(State(a): State<Arc<App>>) -> Response {
    crate::server::health_response(a.forward.alive())
}
async fn metrics(State(a): State<Arc<App>>) -> Response {
    crate::server::metrics_response(m::render_all(a.forward.alive()))
}

fn num(v: Option<&Value>, what: &str) -> Result<Option<f64>, ApiError> {
    match v { None | Some(Value::Null) => Ok(None), Some(x) => x.as_f64().map(Some).ok_or_else(|| ApiError::bad(format!("'{what}' must be a number"))) }
}

fn parse_stops(v: Option<&Value>) -> Result<Vec<String>, ApiError> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] }),
        Some(Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for it in a {
                let s = it.as_str().ok_or_else(|| ApiError::bad("'stop' entries must be strings"))?;
                if !s.is_empty() { out.push(s.to_string()); }
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::bad("'stop' must be a string or a list of strings")),
    }
}

struct Plan {
    rendered: Rendered,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: Option<u64>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<crate::json_schema::SchemaMask>>,
    schema_enforced: bool,
    schema_unenforced: bool,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
    scrub_mode: crate::tool_scrub::Mode,
    scrub_msgs: Option<Vec<crate::tokenizer::ChatMessage>>,
    trace: Option<crate::tool_trace::Turn>,
    otel_req: Option<crate::otel::OtelRequest>,
}

fn plan(body: &str, header_sid: Option<&str>, cid: &str, a: &App) -> Result<Plan, ApiError> {
    let v: Value = serde_json::from_str(body).map_err(|e| ApiError::bad(format!("the request body is not valid JSON ({e})")))?;
    if !v.is_object() { return Err(ApiError::bad("the request body must be a JSON object")); }
    let d = Defaults { effort: a.settings.effort.clone(), max_seq_len: a.settings.max_seq_len };
    let mut rendered = request::render(&v, &d, &a.tok)?;
    if a.forward.vision() {
        crate::inkling2::vision::serve::prepare(&mut rendered, a.settings.image_max_tokens, a.settings.max_seq_len)?;
    } else if rendered.n_images > 0 && a.forward.name() != "not-built" {
        // a model without its vision tower must not answer about an image it never saw
        return Err(ApiError::bad("this server's vision tower did not load at boot (see its log): image requests cannot be served; send text only").code("vision_unavailable"));
    }
    let room = a.settings.max_seq_len.saturating_sub(rendered.prompt_ids.len());
    let asked = num(v.get("max_completion_tokens"), "max_completion_tokens")?.or(num(v.get("max_tokens"), "max_tokens")?).map(|x| x as usize)
        .or(a.settings.default_max_tokens).unwrap_or(usize::MAX);
    if asked == 0 { return Err(ApiError::bad("'max_tokens' must be at least 1")); }
    let temperature = num(v.get("temperature"), "temperature")?.map_or(a.settings.temperature, |x| x as f32);
    let top_p = num(v.get("top_p"), "top_p")?.map_or(a.settings.top_p, |x| x as f32);
    if !(temperature >= 0.0) || !(top_p > 0.0 && top_p <= 1.0) { return Err(ApiError::bad("'temperature' must be >= 0 and 'top_p' in (0, 1]")); }
    let top_k = num(v.get("top_k"), "top_k")?.map_or(a.settings.top_k, |x| if x <= 0.0 { 0 } else { x as usize });
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) =
        crate::sampler::parse_min_p_and_penalties(&v).map_err(ApiError::bad)?;
    let think_budget = match crate::think_budget::parse_value(v.get("thinking_token_budget")).map_err(ApiError::bad)? {
        Some(b) => {
            if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                crate::metrics::think_budget_applied();
                Some(crate::think_budget::ThinkBudget::new(b, m, &rendered.prompt_ids))
            } else {
                crate::think_budget::note_unsupported(Some(b), "Inkling-2");
                None
            }
        }
        None => None,
    };
    let needs_defer = rendered.prompt_ids.last().copied() != Some(super::super::chat::special::CONTENT_TEXT);
    let req_schema = crate::json_schema::compile_request_schema(
        v.get("response_format"),
        &a.tok,
        needs_defer,
        Some(super::super::chat::special::CONTENT_TEXT),
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema = req_schema.mask;
    let seed = num(v.get("seed"), "seed")?.map(|x| x as u64);
    let stops = parse_stops(v.get("stop"))?;
    let stream = matches!(v.get("stream"), Some(Value::Bool(true)));
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|x| x.as_bool()).unwrap_or(true);
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace = if crate::tool_trace::has_tool_context(&v) {
        crate::tool_trace::capture(
            &rendered.prompt_text,
            serde_json::json!({
                "family": "inkling2", "model": a.settings.model_name, "stream": stream,
                "temperature": temperature, "top_p": top_p, "min_p": min_p, "top_k": top_k, "seed": seed,
                "tools_offered": rendered.tools_offered,
            }),
        )
    } else {
        None
    };
    let otel_req = if stream {
        a.otel.as_ref().map(|sink| sink.open_from_json(header_sid, &v, cid).1)
    } else {
        None
    };
    Ok(Plan {
        rendered, max_new: asked.min(room), temperature, top_p, min_p, top_k,
        repetition_penalty, frequency_penalty, presence_penalty, seed, think_budget,
        schema, schema_enforced, schema_unenforced, stops, stream, include_usage,
        scrub_mode, scrub_msgs, trace, otel_req,
    })
}

struct TextPlan {
    prompt_ids: Vec<u32>,
    echo_text: Option<String>,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: Option<u64>,
    think_budget: Option<crate::think_budget::ThinkBudget>,
    schema: Option<Arc<crate::json_schema::SchemaMask>>,
    schema_enforced: bool,
    schema_unenforced: bool,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
}

fn plan_completion(body: &str, a: &App) -> Result<TextPlan, ApiError> {
    let v: Value = serde_json::from_str(body).map_err(|e| ApiError::bad(format!("the request body is not valid JSON ({e})")))?;
    if !v.is_object() { return Err(ApiError::bad("the request body must be a JSON object")); }
    let echo = matches!(v.get("echo"), Some(Value::Bool(true)));
    let (prompt_ids, echo_text) = match v.get("prompt") {
        Some(Value::String(s)) => {
            let ids = a.tok.encode(s, true).map_err(|e| ApiError::bad(format!("tokenizer: {e:#}")))?;
            (ids, echo.then(|| s.clone()))
        }
        Some(Value::Array(items)) => {
            let vocab = a.tok.vocab_size();
            let mut ids = Vec::with_capacity(items.len());
            for it in items {
                match it.as_u64() {
                    Some(id) if (id as usize) < vocab => ids.push(id as u32),
                    _ => return Err(ApiError::bad(format!("'prompt' ids must be integers in [0, {vocab})"))),
                }
            }
            let et = if echo { Some(a.tok.decode(&ids, false).unwrap_or_default()) } else { None };
            (ids, et)
        }
        _ => return Err(ApiError::bad("'prompt' must be a string or a list of token ids")),
    };
    if prompt_ids.is_empty() { return Err(ApiError::bad("the prompt is empty")); }
    if prompt_ids.len() + 1 > a.settings.max_seq_len {
        return Err(ApiError::bad(format!(
            "this model's context is {} tokens; the prompt has {} (no room to generate)",
            a.settings.max_seq_len, prompt_ids.len()
        )).code("context_length_exceeded"));
    }
    let room = a.settings.max_seq_len.saturating_sub(prompt_ids.len());
    let asked = num(v.get("max_tokens"), "max_tokens")?.map(|x| x as usize).or(a.settings.default_max_tokens).unwrap_or(16);
    if asked == 0 { return Err(ApiError::bad("'max_tokens' must be at least 1")); }
    let temperature = num(v.get("temperature"), "temperature")?.map_or(a.settings.temperature, |x| x as f32);
    let top_p = num(v.get("top_p"), "top_p")?.map_or(a.settings.top_p, |x| x as f32);
    if !(temperature >= 0.0) || !(top_p > 0.0 && top_p <= 1.0) { return Err(ApiError::bad("'temperature' must be >= 0 and 'top_p' in (0, 1]")); }
    let top_k = num(v.get("top_k"), "top_k")?.map_or(a.settings.top_k, |x| if x <= 0.0 { 0 } else { x as usize });
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) =
        crate::sampler::parse_min_p_and_penalties(&v).map_err(ApiError::bad)?;
    let think_budget = match crate::think_budget::parse_value(v.get("thinking_token_budget")).map_err(ApiError::bad)? {
        Some(b) => {
            if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                crate::metrics::think_budget_applied();
                Some(crate::think_budget::ThinkBudget::new(b, m, &prompt_ids))
            } else {
                crate::think_budget::note_unsupported(Some(b), "Inkling-2");
                None
            }
        }
        None => None,
    };
    let req_schema = crate::json_schema::compile_request_schema(v.get("response_format"), &a.tok, false, None);
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema = req_schema.mask;
    let seed = num(v.get("seed"), "seed")?.map(|x| x as u64);
    let stops = parse_stops(v.get("stop"))?;
    let stream = matches!(v.get("stream"), Some(Value::Bool(true)));
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|x| x.as_bool()).unwrap_or(true);
    Ok(TextPlan {
        prompt_ids, echo_text, max_new: asked.min(room), temperature, top_p, min_p, top_k,
        repetition_penalty, frequency_penalty, presence_penalty, seed, think_budget,
        schema, schema_enforced, schema_unenforced, stops, stream, include_usage,
    })
}

fn count_request(p: &Plan) {
    m::add(&m::PROMPT_TOKENS, p.rendered.prompt_ids.len() as u64);
    m::add(&m::IMAGES, p.rendered.n_images as u64);
    if p.rendered.tools_offered { m::inc(&m::TOOL_REQS); }
    if p.rendered.choice_unenforced { m::inc(&m::CHOICE_UNENFORCED); }
    let e = &p.rendered.effort;
    m::inc(match (&e.value, &e.mapped) { (None, _) => &m::EFFORT_DEFAULT, (_, Some(_)) => &m::EFFORT_MAPPED, (Some(serde_json::Value::Number(_)), _) => &m::EFFORT_NUMERIC, _ => &m::EFFORT_NAMED });
    if let Some(line) = &e.mapped { crate::dprintln!("[inkling2] {line}"); }
}

fn forward_error(e: &anyhow::Error) -> Response {
    match e.downcast_ref::<ForwardError>() {
        Some(fe) if fe.code == "model_not_built" => {
            m::inc(&m::REQ_NOT_BUILT);
            json_response(501, serde_json::json!({"error": {"message": fe.message, "type": "not_implemented_error", "param": null, "code": fe.code}}).to_string())
        }
        _ => { m::inc(&m::REQ_ENGINE_ERR); json_response(500, serde_json::json!({"error": {"message": format!("{e:#}"), "type": "server_error", "param": null, "code": null}}).to_string()) }
    }
}

enum Msg { Frame(String), Err(anyhow::Error), End }

fn spawn_sse_stream(mut rx: mpsc::UnboundedReceiver<Msg>, first: Option<Msg>) -> Response {
    let (btx, brx) = mpsc::channel::<Result<String, Infallible>>(256);
    tokio::spawn(async move {
        let mut pending = first;
        loop {
            let msg = if let Some(m) = pending.take() {
                m
            } else {
                match tokio::time::timeout(std::time::Duration::from_secs(15), rx.recv()).await {
                    Ok(Some(m)) => m,
                    Ok(None) => break,
                    Err(_) => {
                        if btx.send(Ok(": keep-alive\n\n".to_string())).await.is_err() { break; }
                        continue;
                    }
                }
            };
            match msg {
                Msg::Frame(s) => { if btx.send(Ok(s)).await.is_err() { break; } }
                Msg::Err(e) => {
                    let err_frame = format!(
                        "data: {}\n\n",
                        serde_json::json!({"error": {"message": format!("{e:#}"), "type": "server_error", "code": "engine_error"}})
                    );
                    let _ = btx.send(Ok(err_frame)).await;
                    let _ = btx.send(Ok(o::DONE.to_string())).await;
                    break;
                }
                Msg::End => break,
            }
        }
    });
    let mut r = Response::new(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(brx)));
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    r
}

fn scrub_deltas(sc: Option<&mut crate::tool_scrub::Scrubber>, ds: Vec<Delta>) -> Vec<Delta> {
    let Some(sc) = sc else { return ds };
    let mut out = Vec::with_capacity(ds.len());
    for d in ds {
        match d {
            Delta::Reasoning(t) => {
                let s = sc.push_reasoning(&t).into_owned();
                if !s.is_empty() { out.push(Delta::Reasoning(s)); }
            }
            Delta::Content(t) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(Delta::Reasoning(r)); }
                let s = sc.push_content(&t).into_owned();
                if !s.is_empty() { out.push(Delta::Content(s)); }
            }
            Delta::Call { index, id, name, arguments } => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(Delta::Reasoning(r)); }
                let c = sc.finish_content("");
                if !c.is_empty() { out.push(Delta::Content(c)); }
                let arguments = sc.scrub_full(&arguments).into_owned();
                out.push(Delta::Call { index, id, name, arguments });
            }
        }
    }
    out
}

fn scrub_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<Delta> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() { out.push(Delta::Reasoning(r)); }
    let c = sc.finish_content("");
    if !c.is_empty() { out.push(Delta::Content(c)); }
    out
}

fn log_tool_trace(turn: Option<&crate::tool_trace::Turn>, raw_bytes: &[u8], raw_deltas: &[Delta], finish: &str) {
    let Some(turn) = turn else { return };
    let raw = String::from_utf8_lossy(raw_bytes);
    let mut content = String::new();
    let mut calls = Vec::new();
    for d in raw_deltas {
        match d {
            Delta::Content(s) => content.push_str(s),
            Delta::Call { id, name, arguments, .. } => calls.push(crate::tokenizer::ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::tokenizer::FunctionCall { name: name.clone(), arguments: arguments.clone() },
            }),
            Delta::Reasoning(_) => {}
        }
    }
    crate::tool_trace::log(turn, &raw, &raw, Some(&content), &calls, finish);
}

async fn chat(State(a): State<Arc<App>>, headers: axum::http::HeaderMap, body: String) -> Response {
    let (cid, created, model) = (format!("chatcmpl-{:x}", rand_id()), a.created, a.settings.model_name.clone());
    let header_sid = headers.get("x-session-id").and_then(|h| h.to_str().ok()).map(str::to_string);
    let a2 = a.clone();
    let cid_plan = cid.clone();
    let p = match tokio::task::spawn_blocking(move || plan(&body, header_sid.as_deref(), &cid_plan, &a2)).await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => { m::inc(&m::REQ_BAD); return api_error(&e); }
        Err(_) => { m::inc(&m::REQ_BAD); return api_error(&ApiError::bad("request preparation panicked")); }
    };
    count_request(&p);
    let (tx, mut rx) = mpsc::unbounded_channel::<Msg>();
    let stream = p.stream;
    let schema_enforced = p.schema_enforced;
    let schema_unenforced = p.schema_unenforced;
    let is_stub = a.forward.name() == "not-built";
    let a3 = a.clone();
    let (cid2, model2) = (cid.clone(), model.clone());
    tokio::task::spawn_blocking(move || run(a3, p, tx, cid2, created, model2));
    if !stream {
        let mut text = None;
        while let Some(msg) = rx.recv().await {
            match msg { Msg::Frame(s) => text = Some(s), Msg::Err(e) => return forward_error(&e), Msg::End => break }
        }
        m::inc(&m::NON_STREAMED);
        let mut r = json_response(200, text.unwrap_or_default());
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        return r;
    }
    if is_stub {
        let first = match rx.recv().await { Some(Msg::Err(e)) => return forward_error(&e), Some(x) => x, None => Msg::End };
        m::inc(&m::STREAMED);
        let mut r = spawn_sse_stream(rx, Some(first));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        return r;
    }
    m::inc(&m::STREAMED);
    let mut r = spawn_sse_stream(rx, None);
    crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
    r
}

async fn completions(State(a): State<Arc<App>>, body: String) -> Response {
    let a2 = a.clone();
    let p = match tokio::task::spawn_blocking(move || plan_completion(&body, &a2)).await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => { m::inc(&m::REQ_BAD); return api_error(&e); }
        Err(_) => { m::inc(&m::REQ_BAD); return api_error(&ApiError::bad("request preparation panicked")); }
    };
    m::add(&m::PROMPT_TOKENS, p.prompt_ids.len() as u64);
    let (cid, created, model) = (format!("cmpl-{:x}", rand_id()), a.created, a.settings.model_name.clone());
    let (tx, mut rx) = mpsc::unbounded_channel::<Msg>();
    let stream = p.stream;
    let schema_enforced = p.schema_enforced;
    let schema_unenforced = p.schema_unenforced;
    let is_stub = a.forward.name() == "not-built";
    let a3 = a.clone();
    tokio::task::spawn_blocking(move || run_completion(a3, p, tx, cid, created, model));
    if !stream {
        let mut text = None;
        while let Some(msg) = rx.recv().await {
            match msg { Msg::Frame(s) => text = Some(s), Msg::Err(e) => return forward_error(&e), Msg::End => break }
        }
        m::inc(&m::NON_STREAMED);
        let mut r = json_response(200, text.unwrap_or_default());
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        return r;
    }
    if is_stub {
        let first = match rx.recv().await { Some(Msg::Err(e)) => return forward_error(&e), Some(x) => x, None => Msg::End };
        m::inc(&m::STREAMED);
        let mut r = spawn_sse_stream(rx, Some(first));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        return r;
    }
    m::inc(&m::STREAMED);
    let mut r = spawn_sse_stream(rx, None);
    crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
    r
}

fn rand_id() -> u64 {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    n ^ (std::process::id() as u64).rotate_left(32)
}

/// The blocking part of a chat request: the forward drives the assembler + WP08 LoopDetector; frames go to the response.
fn run(a: Arc<App>, p: Plan, tx: mpsc::UnboundedSender<Msg>, cid: String, created: i64, model: String) {
    let mut asm = Assembler::with_stops(&a.tok, p.rendered.catalogue.clone(), p.rendered.parse.clone(), p.stops.clone());
    let mut scrubber = p.scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(p.scrub_mode, m));
    let trace_on = p.trace.is_some();
    let mut raw_bytes = Vec::new();
    let mut trace_deltas = Vec::new();
    let mut loop_det = a.settings.loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let mut looped = false;
    let cached_tok = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut job = Job::from_rendered(&p.rendered, p.max_new, p.temperature, p.top_p, p.top_k, p.seed);
    job.min_p = p.min_p;
    job.repetition_penalty = p.repetition_penalty;
    job.frequency_penalty = p.frequency_penalty;
    job.presence_penalty = p.presence_penalty;
    job.think_budget = p.think_budget.clone();
    job.schema = p.schema.clone();
    job.cached_tokens = Some(cached_tok.clone());
    let prompt_n = p.rendered.prompt_ids.len();
    let mut all: Vec<Delta> = Vec::new();
    let mut sent_role = false;
    let mut bad: Option<anyhow::Error> = None;
    let streaming = p.stream;
    let otel_req = p.otel_req;
    if streaming {
        if let Some(ot) = otel_req.as_ref() {
            ot.start(crate::otel::sse_json(&o::role_chunk(&cid, created, &model)));
        }
    }
    let mut emit = |id: u32| -> bool {
        if trace_on {
            raw_bytes.extend_from_slice(&a.tok.token_bytes(id, false));
        }
        match asm.push(id) {
            Err(e) => { bad = Some(e.into()); false }
            Ok(ds) => {
                if trace_on {
                    trace_deltas.extend(ds.iter().cloned());
                }
                let served = scrub_deltas(scrubber.as_mut(), ds);
                for d in served {
                    if streaming {
                        if !sent_role { sent_role = true; if tx.send(Msg::Frame(o::role_chunk(&cid, created, &model))).is_err() { return false; } }
                        let frame = o::delta_chunk(&cid, created, &model, &d);
                        if let Some(ot) = otel_req.as_ref() { ot.delta(crate::otel::sse_json(&frame)); }
                        if tx.send(Msg::Frame(frame)).is_err() { return false; }
                    } else { all.push(d); }
                }
                if asm.stopped() || asm.parser_done() {
                    return false;
                }
                if !o::is_structural(id) {
                    if let Some(det) = loop_det.as_mut() {
                        if det.feed(id) {
                            let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!(
                                "inkling2 loop_detected ({cid}): stopped after {} tokens (period={period})",
                                det.total()
                            ));
                            looped = true;
                            return false;
                        }
                    }
                }
                true
            }
        }
    };
    let res = a.forward.generate(&job, &mut emit);
    drop(emit);
    if let Some(e) = bad { m::inc(&m::REQ_ENGINE_ERR); asm.abort(); let _ = tx.send(Msg::Err(e)); return; }
    let raw_end = match res { Ok(e) => e, Err(e) => { let _ = tx.send(Msg::Err(e)); return; } };
    let end = if looped { super::forward::End::LoopDetected } else if asm.stopped() { super::forward::End::Stop } else { raw_end };
    let raw_tail = asm.finish(end);
    if trace_on {
        trace_deltas.extend(raw_tail.iter().cloned());
    }
    let mut tail = scrub_deltas(scrubber.as_mut(), raw_tail);
    tail.extend(scrub_tail(scrubber.as_mut()));
    o::count_stats(asm.stats());
    let completion = asm.tokens;
    let reasoning_tokens = asm.reasoning_tokens;
    m::add(&m::GEN_TOKENS, completion as u64);
    let calls = asm.calls();
    let fr = o::finish_reason(end, calls);
    log_tool_trace(p.trace.as_ref(), &raw_bytes, &trace_deltas, fr);
    m::inc(match fr { "tool_calls" => &m::FINISH_TOOLS, "length" => &m::FINISH_LENGTH, _ => &m::FINISH_STOP });
    m::inc(&m::REQ_OK);
    let cached_n = cached_tok.load(std::sync::atomic::Ordering::Relaxed);
    if streaming {
        if !sent_role { let _ = tx.send(Msg::Frame(o::role_chunk(&cid, created, &model))); }
        for d in tail {
            let frame = o::delta_chunk(&cid, created, &model, &d);
            if let Some(ot) = otel_req.as_ref() { ot.delta(crate::otel::sse_json(&frame)); }
            let _ = tx.send(Msg::Frame(frame));
        }
        let fin = o::finish_chunk(&cid, created, &model, end, calls);
        if let Some(ot) = otel_req.as_ref() { ot.end(crate::otel::sse_json(&fin)); }
        let _ = tx.send(Msg::Frame(fin));
        if p.include_usage { let _ = tx.send(Msg::Frame(o::usage_chunk_full(&cid, created, &model, prompt_n, completion, reasoning_tokens, cached_n))); }
        let _ = tx.send(Msg::Frame(o::DONE.to_string()));
    } else {
        all.extend(tail);
        let _ = tx.send(Msg::Frame(o::chat_json_full(&cid, created, &model, &all, end, prompt_n, completion, reasoning_tokens, cached_n).to_string()));
    }
    let _ = tx.send(Msg::End);
}

fn run_completion(a: Arc<App>, p: TextPlan, tx: mpsc::UnboundedSender<Msg>, cid: String, created: i64, model: String) {
    let mut dec = a.tok.stream_decoder();
    let mut matcher = o::TextStopMatcher::new(p.stops.clone());
    let mut loop_det = a.settings.loop_detect.map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
    let mut looped = false;
    let mut tokens = 0usize;
    let mut full_text = p.echo_text.clone().unwrap_or_default();
    let mut echo_pending = p.echo_text.clone();
    let streaming = p.stream;
    let prompt_n = p.prompt_ids.len();
    let job = Job {
        prompt: &p.prompt_ids,
        image_splices: &[],
        vision: None,
        max_new: p.max_new,
        temperature: p.temperature,
        top_p: p.top_p,
        min_p: p.min_p,
        top_k: p.top_k,
        repetition_penalty: p.repetition_penalty,
        frequency_penalty: p.frequency_penalty,
        presence_penalty: p.presence_penalty,
        seed: p.seed,
        think_budget: p.think_budget.clone(),
        schema: p.schema.clone(),
        cached_tokens: None,
    };
    let mut emit = |id: u32| -> bool {
        tokens += 1;
        if o::is_structural(id) {
            return id != super::super::chat::special::EOS;
        }
        let piece = dec.push(id);
        let out = matcher.push(&piece);
        if !out.is_empty() {
            if streaming {
                if let Some(e) = echo_pending.take() {
                    if tx.send(Msg::Frame(o::text_delta_chunk(&cid, created, &model, &e))).is_err() { return false; }
                }
                if tx.send(Msg::Frame(o::text_delta_chunk(&cid, created, &model, &out))).is_err() { return false; }
            } else {
                full_text.push_str(&out);
            }
        }
        if matcher.stopped { return false; }
        if let Some(det) = loop_det.as_mut() {
            if det.feed(id) {
                let period = det.fundamental_period().or_else(|| det.period()).unwrap_or(0);
                crate::boot_report::warn(&format!(
                    "inkling2 completions loop_detected ({cid}): stopped after {} tokens (period={period})",
                    det.total()
                ));
                looped = true;
                return false;
            }
        }
        true
    };
    let res = a.forward.generate(&job, &mut emit);
    drop(emit);
    let raw_end = match res { Ok(e) => e, Err(e) => { let _ = tx.send(Msg::Err(e)); return; } };
    let end = if looped { super::forward::End::LoopDetected } else if matcher.stopped { super::forward::End::Stop } else { raw_end };
    let tail = matcher.finish();
    m::add(&m::GEN_TOKENS, tokens as u64);
    m::inc(if end == super::forward::End::Length { &m::FINISH_LENGTH } else { &m::FINISH_STOP });
    m::inc(&m::REQ_OK);
    if streaming {
        if let Some(e) = echo_pending.take() { let _ = tx.send(Msg::Frame(o::text_delta_chunk(&cid, created, &model, &e))); }
        if !tail.is_empty() { let _ = tx.send(Msg::Frame(o::text_delta_chunk(&cid, created, &model, &tail))); }
        let _ = tx.send(Msg::Frame(o::text_finish_chunk(&cid, created, &model, end)));
        if p.include_usage { let _ = tx.send(Msg::Frame(o::text_usage_chunk(&cid, created, &model, prompt_n, tokens))); }
        let _ = tx.send(Msg::Frame(o::DONE.to_string()));
    } else {
        full_text.push_str(&tail);
        let _ = tx.send(Msg::Frame(o::text_completion_json(&cid, created, &model, &full_text, end, prompt_n, tokens).to_string()));
    }
    let _ = tx.send(Msg::End);
}
