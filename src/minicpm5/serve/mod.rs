//! `minicpm5::serve` — Continuous-batching multi-lane serving engine (`max_lanes = 32`),
//! first-class `T > 0` lossless Leviathan & Pivot-Tree verification, OpenAI axum HTTP server,
//! and Prometheus `velogb10_minicpm5_*` metrics exposition.

pub mod engine;
pub mod http;
pub mod metrics;

pub use engine::{MiniCpm5GenRequest, MiniCpm5ServeWorker, MiniCpm5StreamEvent};
pub use http::serve_http;
