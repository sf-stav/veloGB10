//! `ling32` — `inclusionAI/Ling-3.2-air` (`bailing_moe_v3_vl`, 124B total / 5.5B active hybrid KDA + Gated MLA MoE VL).
//!
//! Supports BOTH weight formats behind one unified architecture, Velo-Fabric TP=1/2/3/4/6/8 transport,
//! per-rank shard shipping, bundled Layer-42 MTP speculative decoding, full `qwen3_moe_vit` + `linear_proj`
//! vision with 3D M-RoPE (`mrope_section = [8, 12, 12]`), and proper `<think>` + `<tool_call>`/`<arg_key>`/`<arg_value>` outputs:
//!   * Primary target: `timbuksu/Ling-3.2-Air-NVFP4` (ModelOpt `MIXED_PRECISION`: MXFP8 dense/attn/shared + stacked 3D NVFP4 routed experts + BF16)
//!   * Secondary target: Stock `inclusionAI/Ling-3.2-air` (block-128×128 E4M3 FP8 + F32 `weight_scale_inv` + BF16)
//!
//! Discipline: isolated family tree (zero modifications to other model families' code); no env-var knobs
//! (CLI flags only, AGENTS §7); no raw `println!`/`eprintln!` (uses `boot_report` / `dprintln!` so `logq` stays clean).

pub mod chat;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod serve;
pub mod tp;
pub mod vision;
