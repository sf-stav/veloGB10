//! Ling-3.2 OpenAI HTTP/SSE router: `/v1/chat/completions`, `/v1/models`, `/v1/tokenize`,
//! `/v1/detokenize`, `/health`, `/metrics`.

use super::forward::{End, Forward, Job};
use super::metrics as m;
use super::output::{self as o, Assembler};
use crate::ling32::chat::request::{self, ApiError, Defaults};
use crate::tokenizer::QwenTokenizer;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::Value;
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct Settings {
    pub model_name: String,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub eos_ids: Vec<u32>,
    pub image_token_id: u32,
    pub image_max_tokens: usize,
    /// WP08 streaming loop detector `(window, min_reps)` (default `Some((300, 3))`; `None` if `--loop-detect off`).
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

fn json_resp(status: u16, body: String) -> Response {
    crate::server::json_response(status, body)
}

fn model_json(a: &App) -> Value {
    crate::server::model_card(&a.settings.model_name, a.created, "velogb10", a.settings.max_seq_len)
}

async fn health(State(a): State<Arc<App>>) -> Response {
    crate::server::health_response(a.forward.alive())
}
async fn metrics(State(a): State<Arc<App>>) -> Response {
    crate::server::metrics_response(m::render_all(a.forward.alive()))
}

fn parse_stops(v: Option<&Value>) -> Result<Vec<String>, ApiError> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] }),
        Some(Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for it in a {
                let s = it.as_str().ok_or_else(|| ApiError::bad("'stop' entries must be strings"))?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::bad("'stop' must be a string or a list of strings")),
    }
}
async fn models(State(a): State<Arc<App>>) -> Response {
    crate::server::models_list_response(model_json(&a))
}
async fn model_one(State(a): State<Arc<App>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    crate::server::model_one_response(&id, &a.settings.model_name, model_json(&a))
}

async fn tokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let a2 = a.clone();
    if v.get("messages").is_some() {
        let res = tokio::task::spawn_blocking(move || -> Result<Vec<u32>, ApiError> {
            let d = Defaults { max_seq_len: 0, image_token_id: a2.settings.image_token_id };
            let mut ren = request::render(&v, &d, &a2.tok)?;
            if ren.n_images > 0 && a2.forward.vision() {
                crate::ling32::vision::serve::prepare(&mut ren, a2.settings.image_token_id, a2.settings.image_max_tokens, 0)?;
            }
            Ok(ren.prompt_ids)
        })
        .await;
        match res {
            Ok(Ok(ids)) => json_resp(200, serde_json::json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len}).to_string()),
            Ok(Err(e)) => json_resp(e.status, e.json()),
            Err(_) => json_resp(500, ApiError::bad("tokenize failed").json()),
        }
    } else if let Some(p) = v.get("prompt").and_then(|x| x.as_str()) {
        let s = p.to_string();
        let add_special = v.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(true);
        match tokio::task::spawn_blocking(move || a2.tok.encode(&s, add_special)).await {
            Ok(Ok(ids)) => json_resp(200, serde_json::json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len}).to_string()),
            _ => json_resp(400, ApiError::bad("tokenization failed").json()),
        }
    } else {
        json_resp(400, ApiError::bad("provide 'messages' or 'prompt'").json())
    }
}

async fn detokenize(State(a): State<Arc<App>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let Some(arr) = v.get("tokens").and_then(|x| x.as_array()) else {
        return json_resp(400, ApiError::bad("'tokens' array required").json());
    };
    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
    let skip = v.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(false);
    match a.tok.decode(&ids, skip) {
        Ok(text) => json_resp(200, serde_json::json!({"model": a.settings.model_name, "prompt": text}).to_string()),
        Err(e) => json_resp(400, ApiError::bad(format!("detokenize failed: {e}")).json()),
    }
}

fn scrub_deltas(sc: Option<&mut crate::tool_scrub::Scrubber>, ds: Vec<o::Delta>) -> Vec<o::Delta> {
    let Some(sc) = sc else { return ds };
    let mut out = Vec::with_capacity(ds.len());
    for d in ds {
        match d {
            o::Delta::Reasoning(t) => {
                let s = sc.push_reasoning(&t).into_owned();
                if !s.is_empty() { out.push(o::Delta::Reasoning(s)); }
            }
            o::Delta::Content(t) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
                let s = sc.push_content(&t).into_owned();
                if !s.is_empty() { out.push(o::Delta::Content(s)); }
            }
            o::Delta::Call { index, id, name, arguments } => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
                let c = sc.finish_content("");
                if !c.is_empty() { out.push(o::Delta::Content(c)); }
                let arguments = sc.scrub_full(&arguments).into_owned();
                out.push(o::Delta::Call { index, id, name, arguments });
            }
        }
    }
    out
}

fn scrub_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<o::Delta> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() { out.push(o::Delta::Reasoning(r)); }
    let c = sc.finish_content("");
    if !c.is_empty() { out.push(o::Delta::Content(c)); }
    out
}

fn log_tool_trace(turn: Option<&crate::tool_trace::Turn>, raw_bytes: &[u8], raw_deltas: &[o::Delta], finish: &str) {
    let Some(turn) = turn else { return };
    let raw = String::from_utf8_lossy(raw_bytes);
    let after = raw.rsplit_once("</think>").map_or(raw.as_ref(), |x| x.1);
    let mut content = String::new();
    let mut calls = Vec::new();
    for d in raw_deltas {
        match d {
            o::Delta::Content(s) => content.push_str(s),
            o::Delta::Call { id, name, arguments, .. } => calls.push(crate::tokenizer::ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::tokenizer::FunctionCall { name: name.clone(), arguments: arguments.clone() },
            }),
            o::Delta::Reasoning(_) => {}
        }
    }
    crate::tool_trace::log(turn, &raw, after, Some(&content), &calls, finish);
}

async fn chat(State(a): State<Arc<App>>, headers: axum::http::HeaderMap, body: String) -> Response {
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = v.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
    let temperature = v.get("temperature").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(a.settings.temperature);
    let top_p = v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(a.settings.top_p);
    let top_k = v.get("top_k").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(a.settings.top_k);
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = match crate::sampler::parse_min_p_and_penalties(&v) {
        Ok(p) => p,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let think_budget_cap = match crate::think_budget::parse_value(v.get("thinking_token_budget")) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let seed = v.get("seed").and_then(|x| x.as_u64());
    let stops = match parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return json_resp(e.status, e.json()),
    };
    let req_max = v
        .get("max_completion_tokens")
        .or_else(|| v.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .or(a.settings.default_max_tokens);
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&v);
    let otel_req = if stream {
        a.otel.as_ref().map(|sink| {
            let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
            sink.open_from_json(sid, &v, &req_id).1
        })
    } else {
        None
    };

    let rf_val = v.get("response_format").cloned();
    let a_prep = a.clone();
    let rendered = match tokio::task::spawn_blocking(move || -> Result<request::Rendered, ApiError> {
        let d = Defaults { max_seq_len: a_prep.settings.max_seq_len, image_token_id: a_prep.settings.image_token_id };
        let mut r = request::render(&v, &d, &a_prep.tok)?;
        if r.n_images > 0 {
            if !a_prep.forward.vision() {
                return Err(ApiError::bad("this Ling-3.2 server has no vision tower loaded").code("vision_unavailable"));
            }
            crate::ling32::vision::serve::prepare(
                &mut r,
                a_prep.settings.image_token_id,
                a_prep.settings.image_max_tokens,
                a_prep.settings.max_seq_len,
            )?;
        }
        Ok(r)
    })
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return json_resp(e.status, e.json()),
        Err(_) => return json_resp(500, ApiError::bad("request render panicked").json()),
    };

    let prompt_tokens = rendered.prompt_ids.len();
    let room = a.settings.max_seq_len.saturating_sub(prompt_tokens).max(1);
    let max_new = req_max.unwrap_or(room).min(room);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let model_name = a.settings.model_name.clone();
    let trace_turn = if trace_ctx {
        crate::tool_trace::capture(
            &rendered.prompt_text,
            serde_json::json!({
                "family": "ling32", "model": model_name, "stream": stream,
                "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
                "thinking": rendered.enable_thinking, "tools_offered": rendered.tools_offered,
            }),
        )
    } else {
        None
    };

    let defer_tok = if rendered.enable_thinking {
        crate::think_budget::Markers::from_encoder(|s| a.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg())
            .and_then(|m| (m.end.len() == 1).then(|| m.end[0]))
    } else {
        None
    };
    let req_schema = crate::json_schema::compile_request_schema(
        rf_val.as_ref(),
        &a.tok,
        rendered.enable_thinking,
        defer_tok,
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema_mask = req_schema.mask;

    if !stream {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
            let mut asm = Assembler::with_stops(
                &a2.tok,
                rendered.enable_thinking,
                rendered.tools_offered,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
                stops,
            );
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut raw_bytes = Vec::new();
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut deltas = Vec::new();
            let mut job = Job::from_rendered(&rendered, max_new, temperature, top_p, top_k, seed);
            job.min_p = min_p;
            job.repetition_penalty = repetition_penalty;
            job.frequency_penalty = frequency_penalty;
            job.presence_penalty = presence_penalty;
            job.schema = schema_mask;
            if let Some(b) = think_budget_cap {
                if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a2.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                    crate::metrics::think_budget_applied();
                    job.think_budget = Some(crate::think_budget::ThinkBudget::new(b, m, &rendered.prompt_ids));
                } else {
                    crate::think_budget::note_unsupported(Some(b), "Ling-3.2");
                }
            }
            let (end, spec) = a2.forward.generate_stats(&job, &mut |id| {
                if trace_turn.is_some() {
                    raw_bytes.extend_from_slice(&a2.tok.token_bytes(id, false));
                }
                deltas.extend(asm.push(id));
                if asm.stopped() {
                    return false;
                }
                if !a2.settings.eos_ids.contains(&id) {
                    if let Some(d) = loop_det.as_mut() {
                        if d.feed(id) {
                            let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!(
                                "ling32 loop_detected ({req_id}): stopped after {} tokens (period={period})",
                                d.total()
                            ));
                            looped = true;
                            return false;
                        }
                    }
                }
                true
            })?;
            let end = if looped { End::LoopDetected } else if asm.stopped() { End::Stop } else { end };
            deltas.extend(asm.finish());
            log_tool_trace(trace_turn.as_ref(), &raw_bytes, &deltas, o::finish_reason(end, asm.calls()));
            let mut served = scrub_deltas(scrubber.as_mut(), deltas);
            served.extend(scrub_tail(scrubber.as_mut()));
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            Ok(o::chat_json_with_spec(&req_id, created, &model_name, &served, end, prompt_tokens, asm.tokens, spec))
        })
        .await;
        match res {
            Ok(Ok(j)) => {
                let mut r = json_resp(200, j.to_string());
                crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
                r
            }
            Ok(Err(e)) => json_resp(500, ApiError::bad(format!("{e:#}")).json()),
            Err(_) => json_resp(500, ApiError::bad("generation panicked").json()),
        }
    } else {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let a2 = a.clone();
        let role = o::role_chunk(&req_id, created, &model_name);
        if let Some(ot) = otel_req.as_ref() {
            ot.start(crate::otel::sse_json(&role));
        }
        let _ = tx.try_send(role);
        tokio::task::spawn_blocking(move || {
            let mut asm = Assembler::with_stops(
                &a2.tok,
                rendered.enable_thinking,
                rendered.tools_offered,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
                stops,
            );
            let mut scrubber = scrub_msgs.as_ref().map(|m| crate::tool_scrub::Scrubber::new(scrub_mode, m));
            let mut raw_bytes = Vec::new();
            let mut trace_deltas = Vec::new();
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut job = Job::from_rendered(&rendered, max_new, temperature, top_p, top_k, seed);
            job.min_p = min_p;
            job.repetition_penalty = repetition_penalty;
            job.frequency_penalty = frequency_penalty;
            job.presence_penalty = presence_penalty;
            job.schema = schema_mask;
            if let Some(b) = think_budget_cap {
                if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a2.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                    crate::metrics::think_budget_applied();
                    job.think_budget = Some(crate::think_budget::ThinkBudget::new(b, m, &rendered.prompt_ids));
                } else {
                    crate::think_budget::note_unsupported(Some(b), "Ling-3.2");
                }
            }
            let (end, spec) = match a2.forward.generate_stats(&job, &mut |id| {
                if trace_turn.is_some() {
                    raw_bytes.extend_from_slice(&a2.tok.token_bytes(id, false));
                }
                let raw_ds = asm.push(id);
                if trace_turn.is_some() {
                    trace_deltas.extend(raw_ds.iter().cloned());
                }
                for d in scrub_deltas(scrubber.as_mut(), raw_ds) {
                    let frame = o::delta_chunk(&req_id, created, &model_name, &d);
                    if let Some(ot) = otel_req.as_ref() {
                        ot.delta(crate::otel::sse_json(&frame));
                    }
                    if tx.blocking_send(frame).is_err() {
                        return false;
                    }
                }
                if asm.stopped() {
                    return false;
                }
                if !a2.settings.eos_ids.contains(&id) {
                    if let Some(d) = loop_det.as_mut() {
                        if d.feed(id) {
                            let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                            crate::boot_report::warn(&format!(
                                "ling32 loop_detected ({req_id}): stopped after {} tokens (period={period})",
                                d.total()
                            ));
                            looped = true;
                            return false;
                        }
                    }
                }
                true
            }) {
                Ok(v) => v,
                Err(e) => {
                    crate::boot_report::warn(&format!("ling32 stream generate error ({req_id}): {e:#}"));
                    (End::Stop, Default::default())
                }
            };
            let end = if looped { End::LoopDetected } else if asm.stopped() { End::Stop } else { end };
            let raw_fin = asm.finish();
            if trace_turn.is_some() {
                trace_deltas.extend(raw_fin.iter().cloned());
            }
            let mut fin_ds = scrub_deltas(scrubber.as_mut(), raw_fin);
            fin_ds.extend(scrub_tail(scrubber.as_mut()));
            for d in fin_ds {
                let frame = o::delta_chunk(&req_id, created, &model_name, &d);
                if let Some(ot) = otel_req.as_ref() {
                    ot.delta(crate::otel::sse_json(&frame));
                }
                let _ = tx.blocking_send(frame);
            }
            log_tool_trace(trace_turn.as_ref(), &raw_bytes, &trace_deltas, o::finish_reason(end, asm.calls()));
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            let fin = o::finish_chunk(&req_id, created, &model_name, end, asm.calls());
            if let Some(ot) = otel_req.as_ref() {
                ot.end(crate::otel::sse_json(&fin));
            }
            let _ = tx.blocking_send(fin);
            if include_usage {
                let _ = tx.blocking_send(o::usage_chunk_with_spec(&req_id, created, &model_name, prompt_tokens, asm.tokens, spec));
            }
            let _ = tx.blocking_send(o::DONE.to_string());
        });

        let body_stream = async_stream::stream! {
            while let Some(chunk) = rx.recv().await {
                yield Ok::<_, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}

async fn completions(State(a): State<Arc<App>>, body: String) -> Response {
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    if !v.is_object() {
        return json_resp(400, ApiError::bad("request body must be a JSON object").json());
    }
    let echo = matches!(v.get("echo"), Some(Value::Bool(true)));
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = v.pointer("/stream_options/include_usage").and_then(|x| x.as_bool()).unwrap_or(false);
    let temperature = v.get("temperature").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(a.settings.temperature);
    let top_p = v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(a.settings.top_p);
    let top_k = v.get("top_k").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(a.settings.top_k);
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = match crate::sampler::parse_min_p_and_penalties(&v) {
        Ok(p) => p,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let think_budget_cap = match crate::think_budget::parse_value(v.get("thinking_token_budget")) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let seed = v.get("seed").and_then(|x| x.as_u64());
    let stops = match parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(e) => return json_resp(e.status, e.json()),
    };
    let req_max = v
        .get("max_tokens")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .or(a.settings.default_max_tokens)
        .unwrap_or(16);
    if req_max == 0 {
        return json_resp(400, ApiError::bad("'max_tokens' must be at least 1").json());
    }
    let (prompt_ids, echo_text) = match v.get("prompt") {
        Some(Value::String(s)) => match a.tok.encode(s, true) {
            Ok(ids) => (ids, echo.then(|| s.clone())),
            Err(e) => return json_resp(400, ApiError::bad(format!("tokenizer: {e:#}")).json()),
        },
        Some(Value::Array(items)) => {
            let vocab = a.tok.vocab_size();
            let mut ids = Vec::with_capacity(items.len());
            for it in items {
                match it.as_u64() {
                    Some(id) if (id as usize) < vocab => ids.push(id as u32),
                    _ => return json_resp(400, ApiError::bad(format!("'prompt' ids must be integers in [0, {vocab})")).json()),
                }
            }
            let et = if echo { Some(a.tok.decode(&ids, false).unwrap_or_default()) } else { None };
            (ids, et)
        }
        _ => return json_resp(400, ApiError::bad("'prompt' must be a string or a list of token ids").json()),
    };
    if prompt_ids.is_empty() {
        return json_resp(400, ApiError::bad("the prompt is empty").json());
    }
    if prompt_ids.len() + 1 > a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad(format!(
                "prompt of {} tokens exceeds max_seq_len {}",
                prompt_ids.len(),
                a.settings.max_seq_len
            ))
            .code("context_length_exceeded")
            .json(),
        );
    }
    let prompt_tokens = prompt_ids.len();
    let max_new = req_max.min(a.settings.max_seq_len.saturating_sub(prompt_tokens).max(1));
    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let model_name = a.settings.model_name.clone();

    let req_schema = crate::json_schema::compile_request_schema(
        v.get("response_format"),
        &a.tok,
        false,
        None,
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();
    let schema_mask = req_schema.mask;

    if !stream {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
            let mut dec = a2.tok.stream_decoder();
            let mut matcher = o::StopMatcher::new(stops);
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut tokens = 0usize;
            let mut full_text = echo_text.unwrap_or_default();
            let think_budget = think_budget_cap.and_then(|b| {
                if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a2.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                    crate::metrics::think_budget_applied();
                    Some(crate::think_budget::ThinkBudget::new(b, m, &prompt_ids))
                } else {
                    crate::think_budget::note_unsupported(Some(b), "Ling-3.2");
                    None
                }
            });
            let job = Job {
                prompt: &prompt_ids,
                vision: None,
                max_new,
                temperature,
                top_p,
                min_p,
                top_k,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
                think_budget,
                schema: schema_mask,
            };
            let (end, spec) = a2.forward.generate_stats(&job, &mut |id| {
                tokens += 1;
                if a2.settings.eos_ids.contains(&id) {
                    return false;
                }
                let piece = dec.push(id);
                let out = matcher.push(&piece);
                if !out.is_empty() {
                    full_text.push_str(&out);
                }
                if matcher.stopped {
                    return false;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(id) {
                        let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!(
                            "ling32 completions loop_detected ({req_id}): stopped after {} tokens (period={period})",
                            d.total()
                        ));
                        looped = true;
                        return false;
                    }
                }
                true
            })?;
            let end = if looped { End::LoopDetected } else if matcher.stopped { End::Stop } else { end };
            full_text.push_str(&matcher.finish());
            m::add(&m::TOKENS_OUT, tokens as u64);
            Ok(o::text_completion_json(&req_id, created, &model_name, &full_text, end, prompt_tokens, tokens, spec))
        })
        .await;
        match res {
            Ok(Ok(j)) => {
                let mut r = json_resp(200, j.to_string());
                crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
                r
            }
            Ok(Err(e)) => json_resp(500, ApiError::bad(format!("{e:#}")).json()),
            Err(_) => json_resp(500, ApiError::bad("generation panicked").json()),
        }
    } else {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let a2 = a.clone();
        tokio::task::spawn_blocking(move || {
            let mut dec = a2.tok.stream_decoder();
            let mut matcher = o::StopMatcher::new(stops);
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut tokens = 0usize;
            let mut echo_pending = echo_text;
            let think_budget = think_budget_cap.and_then(|b| {
                if let Some(m) = crate::think_budget::Markers::from_encoder(|s| a2.tok.encode(s, false).ok(), crate::think_budget::reasoning_cfg()) {
                    crate::metrics::think_budget_applied();
                    Some(crate::think_budget::ThinkBudget::new(b, m, &prompt_ids))
                } else {
                    crate::think_budget::note_unsupported(Some(b), "Ling-3.2");
                    None
                }
            });
            let job = Job {
                prompt: &prompt_ids,
                vision: None,
                max_new,
                temperature,
                top_p,
                min_p,
                top_k,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
                think_budget,
                schema: schema_mask,
            };
            let (end, spec) = match a2.forward.generate_stats(&job, &mut |id| {
                tokens += 1;
                if a2.settings.eos_ids.contains(&id) {
                    return false;
                }
                let piece = dec.push(id);
                let out = matcher.push(&piece);
                if !out.is_empty() {
                    if let Some(e) = echo_pending.take() {
                        if tx.blocking_send(o::text_delta_chunk(&req_id, created, &model_name, &e)).is_err() {
                            return false;
                        }
                    }
                    if tx.blocking_send(o::text_delta_chunk(&req_id, created, &model_name, &out)).is_err() {
                        return false;
                    }
                }
                if matcher.stopped {
                    return false;
                }
                if let Some(d) = loop_det.as_mut() {
                    if d.feed(id) {
                        let period = d.fundamental_period().or_else(|| d.period()).unwrap_or(0);
                        crate::boot_report::warn(&format!(
                            "ling32 completions loop_detected ({req_id}): stopped after {} tokens (period={period})",
                            d.total()
                        ));
                        looped = true;
                        return false;
                    }
                }
                true
            }) {
                Ok(v) => v,
                Err(e) => {
                    crate::boot_report::warn(&format!("ling32 completions stream error ({req_id}): {e:#}"));
                    (End::Stop, Default::default())
                }
            };
            let end = if looped { End::LoopDetected } else if matcher.stopped { End::Stop } else { end };
            if let Some(e) = echo_pending.take() {
                let _ = tx.blocking_send(o::text_delta_chunk(&req_id, created, &model_name, &e));
            }
            let tail = matcher.finish();
            if !tail.is_empty() {
                let _ = tx.blocking_send(o::text_delta_chunk(&req_id, created, &model_name, &tail));
            }
            m::add(&m::TOKENS_OUT, tokens as u64);
            let _ = tx.blocking_send(o::text_finish_chunk(&req_id, created, &model_name, end));
            if include_usage {
                let _ = tx.blocking_send(o::text_usage_chunk(&req_id, created, &model_name, prompt_tokens, tokens, spec));
            }
            let _ = tx.blocking_send(o::DONE.to_string());
        });

        let body_stream = async_stream::stream! {
            while let Some(chunk) = rx.recv().await {
                yield Ok::<_, Infallible>(chunk);
            }
        };
        let mut r = Response::new(Body::from_stream(body_stream));
        r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        crate::json_schema::attach_schema_header(&mut r, schema_enforced, schema_unenforced);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct LivenessStub {
        alive: Arc<AtomicBool>,
    }
    impl Forward for LivenessStub {
        fn name(&self) -> &'static str { "liveness-stub" }
        fn alive(&self) -> bool { self.alive.load(Ordering::Relaxed) }
        fn generate(&self, _job: &Job<'_>, _emit: &mut dyn FnMut(u32) -> bool) -> anyhow::Result<End> {
            Ok(End::Stop)
        }
    }

    #[test]
    fn parse_stops_validates_string_array_and_rejects_bad_types() {
        assert_eq!(parse_stops(None).unwrap(), Vec::<String>::new());
        assert_eq!(parse_stops(Some(&serde_json::json!("END"))).unwrap(), vec!["END"]);
        assert_eq!(parse_stops(Some(&serde_json::json!(["a", "", "b"]))).unwrap(), vec!["a", "b"]);
        assert!(parse_stops(Some(&serde_json::json!(123))).is_err());
        assert!(parse_stops(Some(&serde_json::json!([123]))).is_err());
    }

    #[test]
    fn metrics_render_all_includes_prometheus_metadata_and_liveness() {
        let up = m::render_all(true);
        assert!(up.contains("# HELP velogb10_engine_alive"));
        assert!(up.contains("velogb10_engine_alive 1\n"));
        assert!(up.contains("# HELP velogb10_ling32_requests_total"));
        assert!(up.contains("# TYPE velogb10_ling32_requests_total counter"));
        let down = m::render_all(false);
        assert!(down.contains("velogb10_engine_alive 0\n"));
    }

    #[test]
    fn forward_alive_contract_tracks_atomic_flag() {
        let flag = Arc::new(AtomicBool::new(true));
        let fwd = LivenessStub { alive: flag.clone() };
        assert!(fwd.alive());
        flag.store(false, Ordering::SeqCst);
        assert!(!fwd.alive());
    }
}
