//! `ergo::serve` — Production OpenAI-compatible HTTP server and continuous-batching worker
//! engine for `Amazon-FMR/Ergo` + `Amazon-FMR/Ergo-dspark`, built to full Wave A + Wave B
//! cross-family parity (`CROSS_FAMILY_PARITY_CATALOGUE_AND_GOVERNANCE_2026-12-01.md`).

pub mod engine;
pub mod http;
pub mod metrics;

pub use engine::{ErgoGenRequest, ErgoGenResponse, ErgoServeWorker, ErgoStreamEvent};
pub use http::serve_http;
