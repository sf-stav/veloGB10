//! `flint` — RecursiveSI Flint 1.1 (`FlintForCausalLM`, `model_type: "flint"`, 39.8B total / ~2.5B active MoE).
//!
//! Supports BOTH official checkpoints behind one unified architecture, Velo-Fabric `TP=1/2/3/4/6/8`
//! RDMA transport, zero-config per-rank shard shipping, O_DIRECT NVMe stage caching (`--stage-cache`),
//! CUDA-Graphed `M=1..=16` decode & speculative verify across BOTH `temperature == 0` AND `temperature > 0`
//! (exact lossless Leviathan rejection sampling with full OpenAI penalties, `top_k`, `top_p`, `min_p`,
//! `thinking_token_budget`, and `<think>`-aware JSON Schema FSM logit masking):
//!   1. `RecursiveSI/flint-v1.1-nvfp4`: Native QAT+OPD ModelOpt `W4A16_NVFP4` (~22.9 GB; E2M1 + F8_E4M3
//!      block-16 + F32 `weight_scale_2`, BF16 embeddings/norms/sinks/routers).
//!   2. `RecursiveSI/flint-v1.1`: Lossless Stock BF16 (~79.6 GB on disk -> ~59.7 GB on GPU via 0-ULP
//!      `crate::bf12::b32_pack_bf12` 12-bit exponent-window packing, or raw B32 BF16 via `--flint-stock-weights bf16`).

pub mod boot;
pub mod chat;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod dflash2;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod serve;
pub mod tfq5;
pub mod tp;
