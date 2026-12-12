//! `minicpm5::serve::http` — Full OpenAI-compatible axum HTTP server for `MiniCPM5-15B-A2.5B`:
//!   - `POST /v1/chat/completions` (streaming SSE + non-streaming, `reasoning_content`, XML `tool_calls`,
//!     `enable_thinking`, full OpenAI sampling params: `temperature`, `top_p`, `top_k`, `min_p`,
//!     `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop`)
//!   - `POST /v1/completions` (streaming + non-streaming + `echo`)
//!   - `GET  /v1/models` and `GET /v1/models/:id`
//!   - `POST /v1/tokenize` and `POST /v1/detokenize`
//!   - `GET  /health` (real worker liveness -> HTTP 503 if dead)
//!   - `GET  /metrics` (`velogb10_minicpm5_*` Prometheus exposition)

use super::engine::{MiniCpm5GenRequest, MiniCpm5ServeWorker, MiniCpm5StreamEvent};
use super::metrics as m;
use crate::minicpm5::chat::{render_chat_prompt, MiniCpm5ChatMessage, MiniCpm5ToolCall};
use crate::minicpm5::cpu::SamplingParams;
use anyhow::{Context, Result};
use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct AppState {
    worker: MiniCpm5ServeWorker,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
}

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn api_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({
        "error": { "message": msg.into(), "type": "invalid_request_error", "code": status.as_u16() }
    }))).into_response()
}

pub fn serve_http(
    worker: MiniCpm5ServeWorker,
    bind_addr: &str,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(4)
        .build()
        .context("build minicpm5 tokio runtime")?;

    let state = AppState {
        worker,
        default_temp,
        default_top_p,
        default_max_tokens,
        default_think_budget,
    };

    let app = Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_models))
        .route("/v1/models/:id", get(handle_model_by_id))
        .route("/v1/tokenize", post(handle_tokenize))
        .route("/v1/detokenize", post(handle_detokenize))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .with_state(state);

    let addr = bind_addr.to_string();
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        // ST-SERV-006: TCP_NODELAY prevents 40ms Nagle stalls on streaming SSE deltas!
        axum::serve(listener, app).tcp_nodelay(true).await.context("minicpm5 axum serve")
    })
}

async fn handle_health() -> Response {
    if m::WORKER_ALIVE.load(Ordering::Relaxed) {
        (StatusCode::OK, Json(json!({"status": "ok", "family": "minicpm5"}))).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "unhealthy"}))).into_response()
    }
}

async fn handle_metrics() -> impl IntoResponse {
    (StatusCode::OK, m::render_prometheus())
}

async fn handle_models(State(st): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.worker.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "openbmb",
            "max_model_len": st.worker.max_seq_len
        }]
    }))
}

async fn handle_model_by_id(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    if id == st.worker.model_name {
        Json(json!({
            "id": st.worker.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "openbmb",
            "max_model_len": st.worker.max_seq_len
        })).into_response()
    } else {
        api_err(StatusCode::NOT_FOUND, format!("model `{id}` not found"))
    }
}

async fn handle_tokenize(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let text = body.get("prompt").or_else(|| body.get("text")).and_then(|x| x.as_str()).unwrap_or("");
    let add_sp = body.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tokenizer.encode(text, add_sp) {
        Ok(ids) => Json(json!({ "tokens": ids, "count": ids.len() })).into_response(),
        Err(e) => api_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn handle_detokenize(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let ids: Vec<u32> = body.get("tokens")
        .and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect())
        .unwrap_or_default();
    let skip = body.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tokenizer.decode(&ids, skip) {
        Ok(text) => Json(json!({ "text": text })).into_response(),
        Err(e) => api_err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

fn parse_sampling(body: &Value, st: &AppState) -> (SamplingParams, usize, u64, Vec<String>) {
    let temp = body.get("temperature").and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(st.default_temp);
    let top_p = body.get("top_p").and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(st.default_top_p);
    let top_k = body.get("top_k").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let min_p = body.get("min_p").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
    let rep_pen = body.get("repetition_penalty").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
    let freq_pen = body.get("frequency_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
    let pres_pen = body.get("presence_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
    let max_tokens = body.get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .map(|v| v as usize)
        .unwrap_or(st.default_max_tokens);
    let seed = body.get("seed").and_then(|x| x.as_u64())
        .unwrap_or_else(|| unix_secs().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ REQ_SEQ.load(Ordering::Relaxed));
    let mut stops = Vec::new();
    if let Some(sv) = body.get("stop") {
        if let Some(s) = sv.as_str() {
            stops.push(s.to_string());
        } else if let Some(arr) = sv.as_array() {
            for x in arr {
                if let Some(s) = x.as_str() { stops.push(s.to_string()); }
            }
        }
    }
    (
        SamplingParams {
            temperature: temp.max(0.0),
            top_p: top_p.clamp(0.01, 1.0),
            top_k,
            min_p: min_p.clamp(0.0, 1.0),
            rep_penalty: rep_pen.max(0.1),
            freq_penalty: freq_pen,
            pres_penalty: pres_pen,
        },
        max_tokens.max(1),
        seed,
        stops,
    )
}

fn format_tool_calls_json(calls: &[MiniCpm5ToolCall]) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            json!({
                "index": i,
                "id": tc.id,
                "type": "function",
                "function": { "name": tc.name, "arguments": tc.arguments }
            })
        })
        .collect()
}

async fn handle_chat_completions(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let Some(msgs_val) = body.get("messages").and_then(|x| x.as_array()) else {
        return api_err(StatusCode::BAD_REQUEST, "missing `messages` array");
    };
    let mut messages = Vec::with_capacity(msgs_val.len());
    for mv in msgs_val {
        let role = mv.get("role").and_then(|x| x.as_str()).unwrap_or("user").to_string();
        let content = match mv.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut s = String::new();
                for p in parts {
                    if p.get("type").and_then(|x| x.as_str()) == Some("image_url") {
                        return api_err(StatusCode::BAD_REQUEST, "MiniCPM5-15B-A2.5B is text-only (no image_url support)");
                    }
                    if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        s.push_str(t);
                    }
                }
                s
            }
            _ => String::new(),
        };
        let reasoning_content = mv.get("reasoning_content").and_then(|x| x.as_str()).map(|s| s.to_string());
        let tool_calls = mv.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        messages.push(MiniCpm5ChatMessage { role, content, reasoning_content, tool_calls });
    }
    let tools = body.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
    let enable_thinking = body.get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool())
        .or_else(|| body.get("enable_thinking").and_then(|x| x.as_bool()))
        .unwrap_or(true);
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);

    let prompt = render_chat_prompt(&messages, &tools, enable_thinking, true);
    // ST-SERV-006: Offload large prompts (>= 16 KiB) to spawn_blocking so tokio never stalls active SSE streams!
    let prompt_ids = if prompt.len() >= 16_384 {
        let tok_c = st.worker.tokenizer.clone();
        match tokio::task::spawn_blocking(move || tok_c.encode(&prompt, false)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
            Err(e) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("tokenize task failed: {e}")),
        }
    } else {
        match st.worker.tokenizer.encode(&prompt, false) {
            Ok(ids) => ids,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
        }
    };

    let (sampling, max_tokens, seed, stop_strings) = parse_sampling(&body, &st);
    let req_id = format!("chatcmpl-mc5-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let cancelled = Arc::new(AtomicBool::new(false));
    let req = MiniCpm5GenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        max_tokens,
        sampling,
        seed,
        stop_strings,
        is_chat: true,
        prompt_started_in_think: enable_thinking,
        think_budget: st.default_think_budget,
        cancelled: cancelled.clone(),
    };

    let mut rx = match st.worker.submit(req) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")),
    };
    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        let s = async_stream::stream! {
            let _cancel_on_drop = CancelGuard(cancelled);
            loop {
                match rx.recv().await {
                    Some(MiniCpm5StreamEvent::Delta(d)) => {
                        let mut delta = serde_json::Map::new();
                        if !d.reasoning.is_empty() { delta.insert("reasoning_content".into(), json!(d.reasoning)); }
                        if !d.content.is_empty() { delta.insert("content".into(), json!(d.content)); }
                        if !d.tool_calls.is_empty() { delta.insert("tool_calls".into(), Value::Array(format_tool_calls_json(&d.tool_calls))); }
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": null }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                    Some(MiniCpm5StreamEvent::Done { finish_reason, prompt_tokens, completion_tokens }) => {
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens
                            }
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::Error(msg)) => {
                        yield Ok::<Event, Infallible>(Event::default().data(json!({"error": msg}).to_string()));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::RawText(_)) => {}
                    None => break,
                }
            }
        };
        Sse::new(s).keep_alive(KeepAlive::default()).into_response()
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                MiniCpm5StreamEvent::Delta(d) => {
                    reasoning.push_str(&d.reasoning);
                    content.push_str(&d.content);
                    tool_calls.extend(d.tool_calls);
                }
                MiniCpm5StreamEvent::Done { finish_reason: fr, prompt_tokens: pt, completion_tokens: ct } => {
                    finish_reason = if !tool_calls.is_empty() && fr == "stop" { "tool_calls".into() } else { fr };
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    break;
                }
                MiniCpm5StreamEvent::Error(msg) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, msg),
                MiniCpm5StreamEvent::RawText(_) => {}
            }
        }
        let mut msg = json!({ "role": "assistant", "content": content });
        if !reasoning.is_empty() { msg["reasoning_content"] = json!(reasoning); }
        if !tool_calls.is_empty() { msg["tool_calls"] = Value::Array(format_tool_calls_json(&tool_calls)); }
        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "message": msg, "finish_reason": finish_reason }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        })).into_response()
    }
}

async fn handle_completions(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let prompt_str = body.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let echo = body.get("echo").and_then(|x| x.as_bool()).unwrap_or(false);
    let prompt_ids = if prompt_str.len() >= 16_384 {
        let tok_c = st.worker.tokenizer.clone();
        let p_owned = prompt_str.to_string();
        match tokio::task::spawn_blocking(move || tok_c.encode(&p_owned, true)).await {
            Ok(Ok(ids)) => ids,
            Ok(Err(e)) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
            Err(e) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("tokenize task failed: {e}")),
        }
    } else {
        match st.worker.tokenizer.encode(prompt_str, true) {
            Ok(ids) => ids,
            Err(e) => return api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e:#}")),
        }
    };
    let (sampling, max_tokens, seed, stop_strings) = parse_sampling(&body, &st);
    let req_id = format!("cmpl-mc5-{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed));
    let cancelled = Arc::new(AtomicBool::new(false));
    let req = MiniCpm5GenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        max_tokens,
        sampling,
        seed,
        stop_strings,
        is_chat: false,
        prompt_started_in_think: false,
        think_budget: None,
        cancelled: cancelled.clone(),
    };
    let mut rx = match st.worker.submit(req) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")),
    };
    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        let s = async_stream::stream! {
            let _cancel_on_drop = CancelGuard(cancelled);
            loop {
                match rx.recv().await {
                    Some(MiniCpm5StreamEvent::RawText(t)) => {
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": t, "finish_reason": null }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    }
                    Some(MiniCpm5StreamEvent::Done { finish_reason, prompt_tokens, completion_tokens }) => {
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }],
                            "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens }
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                        break;
                    }
                    Some(MiniCpm5StreamEvent::Error(msg)) => {
                        yield Ok::<Event, Infallible>(Event::default().data(json!({"error": msg}).to_string()));
                        break;
                    }
                    _ => break,
                }
            }
        };
        Sse::new(s).keep_alive(KeepAlive::default()).into_response()
    } else {
        let mut text = if echo { prompt_str.to_string() } else { String::new() };
        let mut finish_reason = "stop".to_string();
        let mut pt = 0usize;
        let mut ct = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                MiniCpm5StreamEvent::RawText(t) => text.push_str(&t),
                MiniCpm5StreamEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens } => {
                    finish_reason = fr; pt = prompt_tokens; ct = completion_tokens; break;
                }
                MiniCpm5StreamEvent::Error(msg) => return api_err(StatusCode::INTERNAL_SERVER_ERROR, msg),
                _ => {}
            }
        }
        Json(json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{ "index": 0, "text": text, "finish_reason": finish_reason }],
            "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct }
        })).into_response()
    }
}

struct CancelGuard(Arc<AtomicBool>);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
