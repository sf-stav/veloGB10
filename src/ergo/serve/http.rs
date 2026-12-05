//! `ergo::serve::http` — Full Wave A OpenAI-compatible axum HTTP server for `Amazon-FMR/Ergo`:
//!   - `POST /v1/chat/completions` (streaming SSE + non-streaming, reasoning_content, tool_calls,
//!     `enable_thinking`, `response_format` json_object/json_schema, HTTP 400 on multimodal input)
//!   - `POST /v1/completions` (streaming + non-streaming + `echo` support)
//!   - `GET  /v1/models` and `GET /v1/models/:id`
//!   - `POST /v1/tokenize` and `POST /v1/detokenize`
//!   - `GET  /health` (real worker liveness check -> HTTP 503 if worker died!)
//!   - `GET  /metrics` (full `crate::metrics::render` + `velogb10_ergo_*` Prometheus exposition)

use super::engine::{ErgoGenRequest, ErgoSamplingParams, ErgoServeWorker, ErgoStreamEvent};
use super::metrics as m;
use crate::ergo::chat::{render_chat_prompt, ErgoChatMessage, ErgoToolDef};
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
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

struct SseDropGuard {
    req_id: String,
    cancelled: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    started: Instant,
    chunks_sent: Arc<AtomicU64>,
}

impl Drop for SseDropGuard {
    fn drop(&mut self) {
        if !self.done.load(Ordering::Relaxed) {
            self.cancelled.store(true, Ordering::Relaxed);
            crate::rprintln!(
                "[ergo-req] SSE_DROP id={} chunks_sent={} elapsed={:.2}s (HTTP client closed stream before [DONE])",
                self.req_id,
                self.chunks_sent.load(Ordering::Relaxed),
                self.started.elapsed().as_secs_f64()
            );
        }
    }
}

#[derive(Clone)]
struct AppState {
    worker: ErgoServeWorker,
    default_temp: f32,
    default_top_p: f32,
    default_max_tokens: usize,
    default_think_budget: Option<usize>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn api_err(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": msg.into(),
            "type": "invalid_request_error",
            "code": status.as_u16()
        }
    });
    (status, Json(body)).into_response()
}

/// Start the Ergo axum HTTP server on `bind_addr` (e.g. `0.0.0.0:8080`).
pub fn serve_http(
    worker: ErgoServeWorker,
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
        .context("build ergo tokio runtime")?;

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
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        axum::serve(listener, app).await.context("ergo axum serve")
    })
}

async fn handle_health() -> Response {
    if m::is_worker_alive() {
        (StatusCode::OK, Json(json!({ "status": "ok", "family": "ergo" }))).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "unhealthy", "reason": "ergo worker dead" })),
        )
            .into_response()
    }
}

async fn handle_metrics() -> Response {
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        m::render_full(),
    )
        .into_response()
}

async fn handle_models(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.worker.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "Amazon-FMR",
            "max_model_len": st.worker.max_seq_len
        }]
    }))
}

async fn handle_model_by_id(State(st): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    if id == st.worker.model_name || id == "ergo" || id == "default" {
        Json(json!({
            "id": st.worker.model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "Amazon-FMR",
            "max_model_len": st.worker.max_seq_len
        }))
        .into_response()
    } else {
        api_err(StatusCode::NOT_FOUND, format!("model '{id}' not found"))
    }
}

async fn handle_tokenize(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let text = match body.get("prompt").or_else(|| body.get("text")).and_then(|x| x.as_str()) {
        Some(s) => s,
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing 'prompt' or 'text' string");
        }
    };
    let add_bos = body.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match st.worker.tok.encode(text, add_bos) {
        Ok(ids) => Json(json!({
            "tokens": ids,
            "count": ids.len(),
            "max_model_len": st.worker.max_seq_len
        }))
        .into_response(),
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            api_err(StatusCode::BAD_REQUEST, format!("tokenize failed: {e}"))
        }
    }
}

async fn handle_detokenize(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let arr = match body.get("tokens").and_then(|x| x.as_array()) {
        Some(a) => a,
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing 'tokens' array");
        }
    };
    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
    let skip_special = body.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(true);
    match st.worker.tok.decode(&ids, skip_special) {
        Ok(text) => Json(json!({ "prompt": text, "text": text })).into_response(),
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            api_err(StatusCode::BAD_REQUEST, format!("detokenize failed: {e}"))
        }
    }
}

fn parse_sampling(body: &Value, st: &AppState) -> ErgoSamplingParams {
    let mut stop_strings = Vec::new();
    if let Some(s) = body.get("stop") {
        if let Some(one) = s.as_str() {
            stop_strings.push(one.to_string());
        } else if let Some(arr) = s.as_array() {
            for item in arr {
                if let Some(one) = item.as_str() {
                    stop_strings.push(one.to_string());
                }
            }
        }
    }
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or(st.default_max_tokens)
        .min(st.worker.max_seq_len);

    ErgoSamplingParams {
        temperature: body.get("temperature").and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(st.default_temp),
        top_p: body.get("top_p").and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(st.default_top_p),
        top_k: body.get("top_k").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
        min_p: body.get("min_p").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
        repetition_penalty: body.get("repetition_penalty").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        frequency_penalty: body.get("frequency_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
        presence_penalty: body.get("presence_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
        max_tokens,
        seed: body.get("seed").and_then(|x| x.as_u64()).unwrap_or(42),
        stop_strings,
        logprobs: body.get("logprobs").and_then(|x| x.as_bool()).unwrap_or(false),
        top_logprobs: body.get("top_logprobs").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
        think_budget: body
            .get("think_budget")
            .and_then(|x| x.as_u64())
            .map(|n| n as usize)
            .or(st.default_think_budget),
        loop_detect: body.get("loop_detect").and_then(|x| x.as_bool()).unwrap_or(true),
    }
}

async fn handle_chat_completions(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    if !m::is_worker_alive() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker unavailable");
    }
    let raw_msgs = match body.get("messages").and_then(|x| x.as_array()) {
        Some(a) if !a.is_empty() => a,
        _ => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing non-empty 'messages' array");
        }
    };

    let mut messages = Vec::with_capacity(raw_msgs.len());
    for v in raw_msgs {
        match ErgoChatMessage::from_openai_json(v) {
            Ok(msg) => messages.push(msg),
            Err(e) => {
                m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
                return api_err(StatusCode::BAD_REQUEST, format!("{e}"));
            }
        }
    }

    // Handle OpenAI response_format (json_object / json_schema) gracefully with guidance + metric
    if let Some(rf) = body.get("response_format") {
        let rtype = rf.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if rtype == "json_object" || rtype == "json_schema" {
            m::REQ_JSON_SCHEMA.fetch_add(1, Ordering::Relaxed);
            let schema_hint = if rtype == "json_schema" {
                format!(
                    "Respond ONLY with valid JSON conforming to this schema: {}",
                    rf.get("json_schema").unwrap_or(&json!({}))
                )
            } else {
                "Respond ONLY with a valid JSON object.".to_string()
            };
            messages.insert(
                0,
                ErgoChatMessage {
                    role: "system".into(),
                    content: schema_hint,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                },
            );
        }
    }

    let mut tools: Vec<ErgoToolDef> = Vec::new();
    if let Some(tarr) = body.get("tools").and_then(|x| x.as_array()) {
        for tv in tarr {
            if let Ok(td) = serde_json::from_value::<ErgoToolDef>(tv.clone()) {
                tools.push(td);
            }
        }
    }

    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| body.get("enable_thinking"))
        .and_then(|x| x.as_bool())
        .unwrap_or(true);

    let rendered = match render_chat_prompt(&st.worker.tok, &messages, &tools, true, enable_thinking) {
        Ok(r) => r,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("template render failed: {e}"));
        }
    };

    let raw_max_toks = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|x| x.as_u64());
    let sampling = parse_sampling(&body, &st);
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-ergo-{}-{seq}", unix_secs());
    let pt = rendered.token_ids.len();
    crate::rprintln!(
        "[ergo-req] START id={} stream={} pt={} max_tokens={} (client={:?} def={} cap={}) T={:.2} top_p={:.2} top_k={} min_p={:.3} rep={:.2} freq={:.2} pres={:.2} think_budget={:?} loop_detect={} enable_thinking={} tools={} stops={:?}",
        req_id,
        stream,
        pt,
        sampling.max_tokens,
        raw_max_toks,
        st.default_max_tokens,
        st.worker.max_seq_len,
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        sampling.min_p,
        sampling.repetition_penalty,
        sampling.frequency_penalty,
        sampling.presence_penalty,
        sampling.think_budget,
        sampling.loop_detect,
        enable_thinking,
        tools.len(),
        sampling.stop_strings
    );
    let (ev_tx, ev_rx) = mpsc::channel::<ErgoStreamEvent>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let req = ErgoGenRequest {
        req_id: req_id.clone(),
        prompt_ids: rendered.token_ids,
        starts_in_reasoning: rendered.starts_in_reasoning,
        is_raw_completion: false,
        sampling,
        tx: ev_tx,
        cancelled: cancelled.clone(),
        arrived: started,
    };

    if st.worker.tx.try_send(req).is_err() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker queue full");
    }

    let model = st.worker.model_name.clone();
    let created = unix_secs();

    if stream {
        m::REQ_STREAMED.fetch_add(1, Ordering::Relaxed);
        let (ax_tx, mut ax_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let done_flag = Arc::new(AtomicBool::new(false));
        let chunks_sent = Arc::new(AtomicU64::new(0));
        let req_id_bg = req_id.clone();
        let done_bg = done_flag.clone();
        let chunks_bg = chunks_sent.clone();
        let cancelled_bg = cancelled.clone();
        tokio::task::spawn_blocking(move || {
            while let Ok(ev) = ev_rx.recv() {
                let chunk = match ev {
                    ErgoStreamEvent::Reasoning(s) => json!({
                        "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{ "index": 0, "delta": { "reasoning_content": s }, "finish_reason": null }]
                    }),
                    ErgoStreamEvent::Content(s) => json!({
                        "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{ "index": 0, "delta": { "content": s }, "finish_reason": null }]
                    }),
                    ErgoStreamEvent::ToolCall(tc) => json!({
                        "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tc.index,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                }]
                            },
                            "finish_reason": null
                        }]
                    }),
                    ErgoStreamEvent::Logprob(_) => continue,
                    ErgoStreamEvent::Done { finish_reason, prompt_tokens, completion_tokens } => {
                        let done_chunk = json!({
                            "id": req_id_bg, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens
                            }
                        });
                        done_bg.store(true, Ordering::Relaxed);
                        let _ = ax_tx.send(Ok(Event::default().data(done_chunk.to_string())));
                        let _ = ax_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    ErgoStreamEvent::Error(e) => {
                        done_bg.store(true, Ordering::Relaxed);
                        let _ = ax_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                        break;
                    }
                };
                if ax_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                    cancelled_bg.store(true, Ordering::Relaxed);
                    crate::rprintln!(
                        "[ergo-req] SSE_SEND_ERR id={} chunks_sent={} elapsed={:.2}s",
                        req_id_bg,
                        chunks_bg.load(Ordering::Relaxed),
                        started.elapsed().as_secs_f64()
                    );
                    break;
                }
                chunks_bg.fetch_add(1, Ordering::Relaxed);
            }
        });
        let guard = SseDropGuard {
            req_id,
            cancelled,
            done: done_flag,
            started,
            chunks_sent,
        };
        let s = async_stream::stream! {
            let _guard = guard;
            while let Some(item) = ax_rx.recv().await {
                yield item;
            }
        };
        Sse::new(s).keep_alive(KeepAlive::default()).into_response()
    } else {
        m::REQ_NONSTREAMED.fetch_add(1, Ordering::Relaxed);
        let res = tokio::task::spawn_blocking(move || {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls = Vec::new();
            let mut finish_reason = "stop";
            let mut pt = 0usize;
            let mut ct = 0usize;
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    ErgoStreamEvent::Reasoning(s) => reasoning.push_str(&s),
                    ErgoStreamEvent::Content(s) => content.push_str(&s),
                    ErgoStreamEvent::ToolCall(tc) => tool_calls.push(tc),
                    ErgoStreamEvent::Logprob(_) => {}
                    ErgoStreamEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens } => {
                        finish_reason = fr;
                        pt = prompt_tokens;
                        ct = completion_tokens;
                        break;
                    }
                    ErgoStreamEvent::Error(e) => return Err(e),
                }
            }
            Ok((reasoning, content, tool_calls, finish_reason, pt, ct))
        })
        .await;

        match res {
            Ok(Ok((reasoning, content, tool_calls, finish_reason, pt, ct))) => {
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(
                        tool_calls
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                })
                            })
                            .collect(),
                    );
                }
                Json(json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct
                    }
                }))
                .into_response()
            }
            Ok(Err(e)) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker join: {e}")),
        }
    }
}

async fn handle_completions(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    if !m::is_worker_alive() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker unavailable");
    }
    let prompt_str = match body.get("prompt").and_then(|x| x.as_str()) {
        Some(s) => s.to_string(),
        None => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, "missing string 'prompt'");
        }
    };
    let echo = body.get("echo").and_then(|x| x.as_bool()).unwrap_or(false);
    let prompt_ids = match st.worker.tok.encode(&prompt_str, st.worker.tok.add_bos_token) {
        Ok(ids) => ids,
        Err(e) => {
            m::REQ_BAD.fetch_add(1, Ordering::Relaxed);
            return api_err(StatusCode::BAD_REQUEST, format!("encode prompt failed: {e}"));
        }
    };

    let sampling = parse_sampling(&body, &st);
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("cmpl-ergo-{}-{seq}", unix_secs());
    crate::rprintln!(
        "[ergo-req] START id={} raw_completion=true pt={} max_tokens={} T={:.2} top_p={:.2}",
        req_id,
        prompt_ids.len(),
        sampling.max_tokens,
        sampling.temperature,
        sampling.top_p
    );
    let (ev_tx, ev_rx) = mpsc::channel::<ErgoStreamEvent>();
    let req = ErgoGenRequest {
        req_id: req_id.clone(),
        prompt_ids,
        starts_in_reasoning: false,
        is_raw_completion: true,
        sampling,
        tx: ev_tx,
        cancelled: Arc::new(AtomicBool::new(false)),
        arrived: Instant::now(),
    };
    if st.worker.tx.try_send(req).is_err() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "ergo worker queue full");
    }

    let model = st.worker.model_name.clone();
    let created = unix_secs();

    let res = tokio::task::spawn_blocking(move || {
        let mut text = if echo { prompt_str } else { String::new() };
        let mut fr = "stop";
        let mut pt = 0usize;
        let mut ct = 0usize;
        while let Ok(ev) = ev_rx.recv() {
            match ev {
                ErgoStreamEvent::Content(s) | ErgoStreamEvent::Reasoning(s) => text.push_str(&s),
                ErgoStreamEvent::Done { finish_reason, prompt_tokens, completion_tokens } => {
                    fr = finish_reason;
                    pt = prompt_tokens;
                    ct = completion_tokens;
                    break;
                }
                ErgoStreamEvent::Error(e) => return Err(e),
                _ => {}
            }
        }
        Ok((text, fr, pt, ct))
    })
    .await;

    match res {
        Ok(Ok((text, fr, pt, ct))) => Json(json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": fr
            }],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct
            }
        }))
        .into_response(),
        Ok(Err(e)) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker join: {e}")),
    }
}
