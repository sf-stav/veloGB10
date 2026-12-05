//! Shared operational HTTP shell reused across all 6 serving model families
//! (`EXL3/FP4L`, `Naive-N0.5`, `DeepSeek-V4.1`, `Gemma-4`, `Ling-3.2`, `Inkling-2`).
//!
//! Family-specific chat/token/tool parsers remain separate (zero abstraction penalty and
//! token-exact control framing per family), while operational endpoints, liveness semantics,
//! Prometheus framing, model-card routes, copy-record management, CORS, and body limits are
//! owned here so all 6 servers expose one uniform contract.

use axum::{
    body::Body,
    extract::DefaultBodyLimit,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use tower_http::cors::{Any, CorsLayer};

use super::admin::{copy_record_delete, copy_record_get};

/// Uniform JSON response helper (`application/json` content-type).
pub fn json_response(status: u16, body: String) -> Response {
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

/// Uniform `/health` response: 200 `{"status":"ok","telemetry":...}` when the worker is alive,
/// 503 `{"status":"dead","telemetry":...}` once dead (matches supervisor / `tp4_launch.sh` contract).
pub fn health_response(alive: bool) -> Response {
    if alive {
        Json(serde_json::json!({
            "status": "ok",
            "telemetry": crate::tel::snapshot_json(),
        }))
        .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "dead",
                "telemetry": crate::tel::snapshot_json(),
            })),
        )
            .into_response()
    }
}

/// Uniform Prometheus `/metrics` response (`text/plain; version=0.0.4; charset=utf-8`).
pub fn metrics_response(body: String) -> Response {
    let mut r = Response::new(Body::from(body));
    r.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    r
}

/// Canonical OpenAI model card entry (`GET /v1/models` and `GET /v1/models/{id}`).
pub fn model_card(id: &str, created: i64, owned_by: &str, max_model_len: usize) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": owned_by,
        "max_model_len": max_model_len,
    })
}

/// Uniform `GET /v1/models` list envelope.
pub fn models_list_response(card: serde_json::Value) -> Response {
    json_response(
        200,
        serde_json::json!({
            "object": "list",
            "data": [card],
        })
        .to_string(),
    )
}

/// Uniform `GET /v1/models/*id` response: 200 model card when `requested_id == served_id`, else 404.
pub fn model_one_response(requested_id: &str, served_id: &str, card: serde_json::Value) -> Response {
    if requested_id == served_id {
        return json_response(200, card.to_string());
    }
    let mut r = Response::new(Body::from(format!(
        "Model '{requested_id}' not found. Available: {served_id}"
    )));
    *r.status_mut() = StatusCode::NOT_FOUND;
    r
}

/// Attach shared operational routes (`/v1/copy-record`), permissive CORS, and the 128 MiB body
/// limit (accommodating base64-encoded multimodal payloads) to a family router before `.with_state`.
pub fn apply_common_shell<S>(router: Router<S>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router
        .route("/v1/copy-record", get(copy_record_get).delete(copy_record_delete))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn health_response_alive_and_dead_contract() {
        let ok = health_response(true);
        assert_eq!(ok.status(), StatusCode::OK);
        let ok_body = to_bytes(ok.into_body(), 64 * 1024).await.unwrap();
        let ok_v: serde_json::Value = serde_json::from_slice(&ok_body).unwrap();
        assert_eq!(ok_v["status"], "ok");
        assert!(ok_v.get("telemetry").is_some());

        let dead = health_response(false);
        assert_eq!(dead.status(), StatusCode::SERVICE_UNAVAILABLE);
        let dead_body = to_bytes(dead.into_body(), 64 * 1024).await.unwrap();
        let dead_v: serde_json::Value = serde_json::from_slice(&dead_body).unwrap();
        assert_eq!(dead_v["status"], "dead");
        assert!(dead_v.get("telemetry").is_some());
    }

    #[tokio::test]
    async fn model_routes_and_metrics_contract() {
        let card = model_card("org/my-model", 1700000000, "velogb10", 131072);
        let list = models_list_response(card.clone());
        assert_eq!(list.status(), StatusCode::OK);
        let list_v: serde_json::Value =
            serde_json::from_slice(&to_bytes(list.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(list_v["object"], "list");
        assert_eq!(list_v["data"][0]["id"], "org/my-model");
        assert_eq!(list_v["data"][0]["max_model_len"], 131072);

        let hit = model_one_response("org/my-model", "org/my-model", card.clone());
        assert_eq!(hit.status(), StatusCode::OK);
        let miss = model_one_response("wrong/id", "org/my-model", card);
        assert_eq!(miss.status(), StatusCode::NOT_FOUND);
        let miss_txt = String::from_utf8(to_bytes(miss.into_body(), 64 * 1024).await.unwrap().to_vec()).unwrap();
        assert!(miss_txt.contains("not found") && miss_txt.contains("org/my-model"), "{miss_txt}");

        let m = metrics_response("velogb10_up 1\n".into());
        assert_eq!(m.status(), StatusCode::OK);
        assert_eq!(
            m.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("text/plain; version=0.0.4; charset=utf-8")
        );
    }
}
