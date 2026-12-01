//! `gemma4` — the Google Gemma 4 family (`model_type: "gemma4"` / `"gemma4_text"`) as a
//! self-contained model family built natively on Velo-Fabric (`TP1 / TP2 / TP3 / TP4 / TP6 / TP8`)
//! and 2–8 bit EXL3 (`mul1`) + BF16 kernels.
//!
//! Priority target: `google/gemma-4-31B-it` (`igor255/gemma-4-31b-it-exl3-sc` `SC_4.00bpw_H5_V6`
//! and `SC_5.00bpw_H6_V6`, 60L dense, 50 sliding `HD=256` + 10 global `HD=512` `k_eq_v`, 550M V6
//! EXL3 vision tower, 256K context, DFlash/DFlash2 block-diffusion drafter).
//! Config & `HeadPlan` also accommodate `Gemma-4-26B-A4B-it` (MoE, 2 global KV heads).
//!
//! # Module map
//! - [`config`]: `Gemma4Config`, `TextConfig`, `VisionConfig`, `QuantConfig`, layer schedule, RoPE params.
//! - [`pack`]: Safetensors pack census, EXL3 (`mul1`, 2..=8 + fractional bits) & BF16 tensor loading & CPU dequant.
//! - [`cpu`]: Exact FP32 CPU reference forward (sandwich norms, `v_norm`, `k_eq_v`, p-RoPE, GeGLU, softcap, vision mask, taps).
//! - [`chat`]: Gemma 4 special tokens, OpenAI request → template adapter, streaming `<|channel>thought` & `<|tool_call>` parser.
//! - [`tp`]: Velo-Fabric TP (`TP1/2/3/4/6/8`), heterogeneous `HeadPlan`, `ShardSpecPlan`/`dist::ship`, `G4Xport`, head/node launch.
//! - [`gpu`]: `gpu_gemma4` PTX module loader (`sm_121a`, PDL, `KERNEL_BUILD_ID` handshake) and kernel launch wrappers.
//! - [`model`]: GPU model, dual KV cache (sliding ring + global 256K), CUDA-Graph decode/verify, SP/Ulysses prefill, prefix snapshots.
//! - [`spec`]: Config-driven DFlash / DFlash2 block-diffusion drafter (`z-lab/DFlash` & `RedHatAI/dflash2`) with vocab-parallel accept.
//! - [`vision`]: 550M ViT (dynamic aspect-ratio 48px grid, 2D RoPE, 3×3 pooling, V6 EXL3 GEMMs).
//! - [`serve`]: OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/detokenize`, `/metrics`).

pub mod boot;
pub mod chat;
pub mod config;
pub mod cpu;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod probe;
pub mod serve;
pub mod spec;
pub mod tp;
pub mod vision;
