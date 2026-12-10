//! `kimi31` — `moonshotai/Kimi-K3.1-Pro` (`kimi_k31` / `kimi_linear`, ~2.8T total / 93 layers:
//! 69 KDA + 24 Gated NoPE MLA with DSA Lightning Indexer + Block AttnRes (`block=12`) +
//! Latent MoE (`7168 -> 3584 -> 896 experts top-16 -> 7168`) + SiTU-GLU + MoonViT).
//!
//! Primary target: `wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` (`k6-compact` / `k8-compact` / `original`
//! multi-core EXL3 MCG `0xCBAC1FED`, ~85.2 GiB/Spark on TP=8).
//! Secondary targets: `bullix/kimi-k3.1-pro-exl3-1.0bpw` (EXL3 MUL1 `0x83DCD12D`, fits TP=4/8 for bring-up),
//! native MXFP4 checkpoints (e.g. `vllm/Kimi-K3.1-Pro-pruned75` smoke tests).
//!
//! Designed for a `--head` with a large NVMe staging volume shipping per-rank TP=8 shards to
//! `.11`–`.17` over Velo-Fabric (`TpBranch::Kimi31`, `row_bytes = 7168 * 4`).

pub mod boot;
pub mod chat;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod dspark;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod serve;
pub mod tfq5;
pub mod tok;
pub mod tp;
pub mod vision;
