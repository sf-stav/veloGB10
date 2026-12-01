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
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/v1/models/*id", get(model_one))
        .route("/v1/tokenize", post(tokenize))
        .route("/v1/detokenize", post(detokenize))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .layer(
            tower_http::cors::CorsLayer::new()
                .allow_origin(tower_http::cors::Any)
                .allow_methods(tower_http::cors::Any)
                .allow_headers(tower_http::cors::Any),
        )
        .layer(axum::extract::DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(app)
}

fn json_resp(status: u16, body: String) -> Response {
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn model_json(a: &App) -> Value {
    serde_json::json!({
        "id": a.settings.model_name,
        "object": "model",
        "created": a.created,
        "owned_by": "velogb10",
        "max_model_len": a.settings.max_seq_len
    })
}

async fn health() -> Response {
    json_resp(200, serde_json::json!({"status": "ok"}).to_string())
}
async fn metrics() -> Response {
    let mut r = Response::new(Body::from(m::render()));
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; version=0.0.4"));
    r
}
async fn models(State(a): State<Arc<App>>) -> Response {
    json_resp(200, serde_json::json!({"object": "list", "data": [model_json(&a)]}).to_string())
}
async fn model_one(State(a): State<Arc<App>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    if id == a.settings.model_name {
        return json_resp(200, model_json(&a).to_string());
    }
    json_resp(404, ApiError::bad(format!("model '{id}' not found")).json())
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

async fn chat(State(a): State<Arc<App>>, body: String) -> Response {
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
    let seed = v.get("seed").and_then(|x| x.as_u64());
    let req_max = v
        .get("max_completion_tokens")
        .or_else(|| v.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .or(a.settings.default_max_tokens);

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
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let model_name = a.settings.model_name.clone();

    if !stream {
        let a2 = a.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
            let mut asm = Assembler::new(
                &a2.tok,
                rendered.enable_thinking,
                rendered.tools_offered,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
            );
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let mut deltas = Vec::new();
            let job = Job::from_rendered(&rendered, max_new, temperature, top_p, top_k, seed);
            let (end, spec) = a2.forward.generate_stats(&job, &mut |id| {
                deltas.extend(asm.push(id));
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
            let end = if looped { End::LoopDetected } else { end };
            deltas.extend(asm.finish());
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            Ok(o::chat_json_with_spec(&req_id, created, &model_name, &deltas, end, prompt_tokens, asm.tokens, spec))
        })
        .await;
        match res {
            Ok(Ok(j)) => json_resp(200, j.to_string()),
            Ok(Err(e)) => json_resp(500, ApiError::bad(format!("{e:#}")).json()),
            Err(_) => json_resp(500, ApiError::bad("generation panicked").json()),
        }
    } else {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let a2 = a.clone();
        let _ = tx.try_send(o::role_chunk(&req_id, created, &model_name));
        tokio::task::spawn_blocking(move || {
            let mut asm = Assembler::new(
                &a2.tok,
                rendered.enable_thinking,
                rendered.tools_offered,
                rendered.catalogue.clone(),
                rendered.max_calls,
                a2.settings.eos_ids.clone(),
            );
            let mut loop_det = a2
                .settings
                .loop_detect
                .map(|(w, r)| crate::loop_detect::LoopDetector::for_stop_on_loop(w, r));
            let mut looped = false;
            let job = Job::from_rendered(&rendered, max_new, temperature, top_p, top_k, seed);
            let (end, spec) = match a2.forward.generate_stats(&job, &mut |id| {
                for d in asm.push(id) {
                    if tx.blocking_send(o::delta_chunk(&req_id, created, &model_name, &d)).is_err() {
                        return false;
                    }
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
            let end = if looped { End::LoopDetected } else { end };
            for d in asm.finish() {
                let _ = tx.blocking_send(o::delta_chunk(&req_id, created, &model_name, &d));
            }
            m::add(&m::TOKENS_OUT, asm.tokens as u64);
            let _ = tx.blocking_send(o::finish_chunk(&req_id, created, &model_name, end, asm.calls()));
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
        r
    }
}
