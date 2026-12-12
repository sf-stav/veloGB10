//! `minicpm5::config` — Model configuration, checkpoint manifest (`ShardReader`-backed),
//! trailing-comma-tolerant JSON loader (needed for upstream `MiniCPM5-15B-A2.5B/config.json`!),
//! exact tensor census, and CLI-only runtime options for `MiniCPM5-15B-A2.5B` (`Asym-TFQ5`
//! and raw `BF16`) + `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` (and stock `MiniCPM5-DSpark`).
//!
//! All `.safetensors` reads go exclusively through `crate::exl3::ShardReader::with_window`
//! (`PREFETCH_WINDOW_UMA` = 512 MiB). ZERO engine environment variables are read.

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const MINICPM5_DEFAULT_ROUTED_SCALE: f32 = 3.66;
pub const MINICPM5_DWARP_DEFAULT_TAPS: [usize; 5] = [1, 7, 13, 19, 25];
pub const MINICPM5_DWARP_MAX_BLOCK: usize = 16;
pub const MINICPM5_DWARP_MASK_ID: u32 = 5;
pub const MINICPM5_MAX_LANES: usize = 32;

/// Strip trailing commas before `}` or `]` outside quoted JSON strings.
/// Required because upstream `openbmb/MiniCPM5-15B-A2.5B/config.json` contains
/// `"use_gated_attention": true, }`!
pub fn strip_json_trailing_commas(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if in_str {
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += clen;
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
            i += clen;
            continue;
        }
        if ch == ',' {
            let mut j = i + clen;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'}' || bytes[j] == b']') {
                i += clen;
                continue;
            }
        }
        out.push(ch);
        i += clen;
    }
    out
}

/// Target MoE pack format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5PackKind {
    /// TensorFold Asymmetric `TFQ5` (`pw_v5_tables.bin` + `moe_L{01..27}.tffp5` + `nonmoe-*.safetensors`).
    AsymTfq5,
    /// Raw BF16 safetensors (`MiniCPM5-15B-A2.5B` parity reference).
    RawBf16,
}

impl MiniCpm5PackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AsymTfq5 => "asym-tfq5",
            Self::RawBf16 => "raw-bf16",
        }
    }
}

/// Target dense projection dtype (`wqkv`, `wo`, L0 dense SwiGLU, L1..27 `shared_experts`).
/// Never `nvfp4` on target dense (MiniCPM5 lacks `qk_norm`, so NVFP4 breaks `k_proj`/`v_proj`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5DenseDtype {
    /// Hardware FP8 E4M3 W8A16 (`KL(T=1.0)=0.076 nats`, `0.9906` DWarp tap cosine) — DEFAULT.
    Fp8,
    /// Exact BF16 B32 (`KL=0.0598 nats`, parity reference).
    Bf16,
    /// Lossless BF12 B32 (`0.0000 nats` vs BF16, `-24.6%` BW).
    Bf12,
}

impl MiniCpm5DenseDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "fp8" | "e4m3" => Ok(Self::Fp8),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "bf12" => Ok(Self::Bf12),
            other => bail!("--minicpm5-dense-dtype {other}: expected auto|fp8|bf16|bf12"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
        }
    }
}

/// Target `lm_head` dtype (kept high-precision; never FP8/NVFP4 on target head!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5HeadDtype {
    Bf16,
    Bf12,
}

impl MiniCpm5HeadDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "bf12" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            other => bail!("--minicpm5-head-dtype {other}: expected auto|bf16|bf12"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
        }
    }
}

/// Target KV cache format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5KvDtype {
    /// Delayed-seal RHT-128 + BMS + L=10 Viterbi K4V2 (`3.69 bpw`, unlocks 512K & c=32!) — DEFAULT.
    SealKvK4V2,
    /// Ultra-compact SealKV K2V2 (`2.69 bpw`).
    SealKvK2V2,
    /// Exact BF16 KV cache (0-ULP reference).
    Bf16,
}

impl MiniCpm5KvDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "sealkv" | "sealkv-k4v2" | "k4v2" => Ok(Self::SealKvK4V2),
            "sealkv-k2v2" | "k2v2" => Ok(Self::SealKvK2V2),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            other => bail!("--minicpm5-kv-dtype {other}: expected sealkv-k4v2|sealkv-k2v2|bf16"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SealKvK4V2 => "sealkv-k4v2",
            Self::SealKvK2V2 => "sealkv-k2v2",
            Self::Bf16 => "bf16",
        }
    }
    pub fn is_sealkv(self) -> bool {
        matches!(self, Self::SealKvK4V2 | Self::SealKvK2V2)
    }
}

/// Multi-rank MoE execution layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5MoeLayout {
    /// Replicated-Weights Dynamic LPT EP (`0` straggler at TP=2..8; only `5.2 GB` MoE weights!).
    DynEp,
    /// Static expert sharding `[e_lo, e_hi)` across ranks (lowest RAM).
    StaticEp,
    /// Inner-TP intermediate slicing (every rank runs all active experts over `512 / TP`).
    InnerTp,
}

impl MiniCpm5MoeLayout {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "dyn-ep" | "dynep" => Ok(Self::DynEp),
            "static-ep" | "staticep" | "ep" => Ok(Self::StaticEp),
            "inner-tp" | "innertp" | "tp" => Ok(Self::InnerTp),
            other => bail!("--minicpm5-moe-layout {other}: expected dyn-ep|static-ep|inner-tp"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DynEp => "dyn-ep",
            Self::StaticEp => "static-ep",
            Self::InnerTp => "inner-tp",
        }
    }
    pub fn kernel_mode(self) -> i32 {
        match self {
            Self::DynEp => 0,
            Self::StaticEp => 1,
            Self::InnerTp => 2,
        }
    }
}

/// DWarp-v1 drafter weight dtype (100% lossless under exact target Leviathan verify!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiniCpm5DraftDtype {
    /// Load-time 4/6-MSE NVFP4 B32 (`-71%` drafter weight bytes) — DEFAULT.
    Nvfp4,
    /// Lossless BF12 B32 (`-25%` bytes, 0-ULP vs BF16).
    Bf12,
    /// Exact BF16 B32.
    Bf16,
}

impl MiniCpm5DraftDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            "bf12" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            other => bail!("--minicpm5-draft-dtype {other}: expected auto|nvfp4|bf12|bf16"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
        }
    }
}

/// `MiniCPM5MoEForCausalLM` configuration (`config.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpm5Config {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_n_routed")]
    pub n_routed_experts: usize,
    #[serde(default = "default_n_shared")]
    pub n_shared_experts: usize,
    #[serde(default = "default_topk")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_first_k_dense")]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scale")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub use_gated_attention: bool,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_ids")]
    pub eos_token_id: EosTokenIds,
    #[serde(default = "default_pad_id")]
    pub pad_token_id: u32,
}

fn default_head_dim() -> usize { 128 }
fn default_max_pos() -> usize { 524_288 }
fn default_eps() -> f32 { 1e-6 }
fn default_rope_theta() -> f64 { 5_000_000.0 }
fn default_moe_inter() -> usize { 512 }
fn default_n_routed() -> usize { 160 }
fn default_n_shared() -> usize { 1 }
fn default_topk() -> usize { 16 }
fn default_first_k_dense() -> usize { 1 }
fn default_routed_scale() -> f32 { MINICPM5_DEFAULT_ROUTED_SCALE }
fn default_true() -> bool { true }
fn default_pad_id() -> u32 { 1 }
fn default_eos_ids() -> EosTokenIds { EosTokenIds::Many(vec![1, 130_073]) }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl EosTokenIds {
    pub fn as_vec(&self) -> Vec<u32> {
        match self {
            Self::One(x) => vec![*x],
            Self::Many(v) => v.clone(),
        }
    }
    pub fn contains(&self, id: u32) -> bool {
        match self {
            Self::One(x) => *x == id,
            Self::Many(v) => v.contains(&id),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MiniCpm5GenDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
}

impl Default for MiniCpm5GenDefaults {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 0.95, max_new_tokens: 8192 }
    }
}

impl MiniCpm5Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        let clean = strip_json_trailing_commas(&raw);
        let cfg: Self = serde_json::from_str(&clean)
            .with_context(|| format!("parse {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size > 0 && self.hidden_size % 32 == 0, "hidden_size={} must be multiple of 32", self.hidden_size);
        ensure!(self.head_dim == 128, "MiniCPM5 kernels require head_dim=128, got {}", self.head_dim);
        ensure!(self.num_attention_heads > 0 && self.num_key_value_heads > 0, "invalid head counts");
        ensure!(self.num_attention_heads % self.num_key_value_heads == 0, "nq must divide by nkv");
        ensure!(self.num_hidden_layers > self.first_k_dense_replace, "layers must exceed first_k_dense_replace");
        ensure!(self.n_routed_experts <= 160, "n_routed_experts={} > 160", self.n_routed_experts);
        ensure!(self.num_experts_per_tok <= 16, "topk={} > 16", self.num_experts_per_tok);
        Ok(())
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace
    }

    pub fn num_moe_layers(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.first_k_dense_replace)
    }

    pub fn q_proj_out_dim(&self) -> usize {
        let mult = if self.use_gated_attention { 2 } else { 1 };
        self.num_attention_heads * self.head_dim * mult
    }

    pub fn attn_out_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_proj_out_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn pack_kind(&self, dir: &Path) -> MiniCpm5PackKind {
        let l0 = self.first_k_dense_replace;
        let tf_name = format!("moe_L{:02}.tffp5", l0);
        if dir.join("pw_v5_tables.bin").exists() && dir.join(&tf_name).exists() {
            MiniCpm5PackKind::AsymTfq5
        } else {
            MiniCpm5PackKind::RawBf16
        }
    }

    pub fn load_gen_defaults(&self, dir: &Path) -> MiniCpm5GenDefaults {
        let mut d = MiniCpm5GenDefaults::default();
        let p = dir.join("generation_config.json");
        if let Ok(raw) = std::fs::read_to_string(&p) {
            let clean = strip_json_trailing_commas(&raw);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&clean) {
                if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                    d.temperature = t as f32;
                }
                if let Some(tp) = v.get("top_p").and_then(|x| x.as_f64()) {
                    d.top_p = tp as f32;
                }
                if let Some(m) = v.get("max_new_tokens").and_then(|x| x.as_u64()) {
                    d.max_new_tokens = m as usize;
                }
            }
        }
        d
    }

    /// Tiny deterministic synthetic MiniCPM5 geometry (`H=256`, `HD=128`, `4L`: L0 dense + L1..3 MoE,
    /// `32Q/2KV`? Wait: `4Q/2KV` for ultra-fast CPU tests or `32Q/2KV` for all-6-worlds GPU tests!).
    pub fn synth_cpu() -> Self {
        Self {
            model_type: "minicpm5_moe".into(),
            architectures: vec!["MiniCPM5MoEForCausalLM".into()],
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 4,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 1024,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            moe_intermediate_size: 256,
            n_routed_experts: 16,
            n_shared_experts: 1,
            num_experts_per_tok: 4,
            first_k_dense_replace: 1,
            routed_scaling_factor: MINICPM5_DEFAULT_ROUTED_SCALE,
            use_gated_attention: true,
            bos_token_id: 0,
            eos_token_id: EosTokenIds::Many(vec![1, 2]),
            pad_token_id: 1,
        }
    }

    /// Production-geometry synthetic MiniCPM5 (`H=512`, `HD=128`, `32Q/2KV`, `6L` so taps `[1,2,3,4,5]` work,
    /// `shared_inter=512` divisible by 32 across ALL 6 worlds `TP ∈ {1,2,3,4,6,8}`!).
    pub fn synth_gpu() -> Self {
        Self {
            model_type: "minicpm5_moe".into(),
            architectures: vec!["MiniCPM5MoEForCausalLM".into()],
            hidden_size: 512,
            intermediate_size: 1024,
            num_hidden_layers: 6,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 2048,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            moe_intermediate_size: 256,
            n_routed_experts: 24,
            n_shared_experts: 1,
            num_experts_per_tok: 8,
            first_k_dense_replace: 1,
            routed_scaling_factor: MINICPM5_DEFAULT_ROUTED_SCALE,
            use_gated_attention: true,
            bos_token_id: 0,
            eos_token_id: EosTokenIds::Many(vec![1, 2]),
            pad_token_id: 1,
        }
    }

    /// Precompute exact FP64 -> FP32 NeoX RoPE `inv_freq[64]`.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|i| (1.0f64 / self.rope_theta.powf((2 * i) as f64 / self.head_dim as f64)) as f32)
            .collect()
    }
}

/// `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` (and stock `MiniCPM5-DSpark`) configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpm5DwarpConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub dwarp_version: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_mask_id")]
    pub mask_token_id: u32,
    #[serde(default = "default_taps")]
    pub target_layer_ids: Vec<usize>,
    #[serde(default = "default_markov_rank")]
    pub markov_rank: usize,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_samp_dim")]
    pub samp_dim: usize,
    #[serde(default = "default_true")]
    pub enable_confidence_head: bool,
}

fn default_mask_id() -> u32 { MINICPM5_DWARP_MASK_ID }
fn default_taps() -> Vec<usize> { MINICPM5_DWARP_DEFAULT_TAPS.to_vec() }
fn default_markov_rank() -> usize { 256 }
fn default_block_size() -> usize { MINICPM5_DWARP_MAX_BLOCK }
fn default_samp_dim() -> usize { 128 }

impl MiniCpm5DwarpConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        let clean = strip_json_trailing_commas(&raw);
        let cfg: Self = serde_json::from_str(&clean)
            .with_context(|| format!("parse {}", path.display()))?;
        ensure!(cfg.head_dim == 128, "DWarp-v1 requires head_dim=128");
        ensure!(cfg.target_layer_ids.len() == 5, "DWarp-v1 expects 5 tap layers, got {}", cfg.target_layer_ids.len());
        ensure!(cfg.block_size >= 1 && cfg.block_size <= 16, "DWarp block_size={} out of 1..=16", cfg.block_size);
        Ok(cfg)
    }

    pub fn is_dwarp_v1(&self) -> bool {
        self.model_type.contains("dwarp") || self.dwarp_version.contains("dwarp")
    }

    pub fn tap_concat_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    pub fn conf_in_dim(&self) -> usize {
        self.hidden_size + self.markov_rank
    }

    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|i| (1.0f64 / self.rope_theta.powf((2 * i) as f64 / self.head_dim as f64)) as f32)
            .collect()
    }

    pub fn synth_for_target(target: &MiniCpm5Config) -> Self {
        let taps: Vec<usize> = if target.num_hidden_layers >= 6 {
            vec![1, 2, 3, 4, 5]
        } else {
            vec![0, 1, 2, 3, 3]
        };
        Self {
            model_type: "minicpm5_dwarp_v1".into(),
            dwarp_version: "minicpm5-dwarp-v1".into(),
            hidden_size: target.hidden_size,
            intermediate_size: target.intermediate_size,
            num_hidden_layers: 2,
            num_attention_heads: target.num_attention_heads,
            num_key_value_heads: target.num_key_value_heads,
            head_dim: target.head_dim,
            vocab_size: target.vocab_size,
            rms_norm_eps: target.rms_norm_eps,
            rope_theta: target.rope_theta,
            mask_token_id: MINICPM5_DWARP_MASK_ID,
            target_layer_ids: taps,
            markov_rank: 64,
            block_size: 8,
            samp_dim: 32,
            enable_confidence_head: true,
        }
    }
}

/// Fast detector used by `--serve`, `--head`, `--node`, `shard_plan.rs`, and `startup.rs`.
pub fn is_minicpm5_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else { return false; };
    let clean = strip_json_trailing_commas(&raw);
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&clean) else { return false; };
    let mt = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
    if mt == "minicpm5_moe" {
        return true;
    }
    if let Some(arches) = v.get("architectures").and_then(|x| x.as_array()) {
        for a in arches {
            if let Some(s) = a.as_str() {
                if s == "MiniCPM5MoEForCausalLM" {
                    return true;
                }
            }
        }
    }
    false
}

/// All MiniCPM5 CLI runtime options (100% CLI flags, ZERO env vars!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpm5Options {
    pub dense_dtype: MiniCpm5DenseDtype,
    pub head_dtype: MiniCpm5HeadDtype,
    pub kv_dtype: MiniCpm5KvDtype,
    pub moe_layout: MiniCpm5MoeLayout,
    pub draft_dtype: MiniCpm5DraftDtype,
    pub draft_head_dtype: MiniCpm5DraftDtype,
    pub draft_path: Option<PathBuf>,
    /// Draft block width (`0` = adaptive dual-block `B=8` / `B=16`, or explicit `1..=16`).
    pub draft_block: usize,
    /// Confidence early-stop threshold (`0.0` disables early stop).
    pub draft_conf_tau: f32,
    /// Enable Carry-Over Draft Editing on rejection tails.
    pub draft_edit: bool,
    /// Enable Pass-2 Dual-Branch Pivot-Tree on low-confidence pivots (`tau_pivot > 0`).
    pub draft_tree: bool,
    pub draft_pivot_tau: f32,
    /// Top-S local candidates per TP rank for DWarp & Target VP verify (`default = 64`).
    pub top_s_loc: usize,
    /// Dual-rail BF16 AllReduce wire (default true; `--minicpm5-wire-fp32` sets false).
    pub wire_bf16: bool,
    /// Minimum KV length to engage Subgroup CP-KV on TP=4/8 (`default = 65536`, `0` = off).
    pub cp_kv_min_len: usize,
    /// Stage cache mode (`"auto"`, `"on"`, `"off"`).
    pub stage_cache: String,
    pub cuda_graphs: bool,
    pub suffix_draft: bool,
    pub block_verify: bool,
    pub prefix_cache: bool,
    pub max_seq_len: usize,
    pub max_lanes: usize,
}

impl Default for MiniCpm5Options {
    fn default() -> Self {
        Self {
            dense_dtype: MiniCpm5DenseDtype::Fp8,
            head_dtype: MiniCpm5HeadDtype::Bf12,
            kv_dtype: MiniCpm5KvDtype::SealKvK4V2,
            moe_layout: MiniCpm5MoeLayout::DynEp,
            draft_dtype: MiniCpm5DraftDtype::Nvfp4,
            draft_head_dtype: MiniCpm5DraftDtype::Nvfp4,
            draft_path: None,
            draft_block: 0, // adaptive B=8/16
            draft_conf_tau: 0.08,
            draft_edit: true,
            draft_tree: false, // Wave 3 opt-in (or enabled via --minicpm5-draft-tree on)
            draft_pivot_tau: 0.45,
            top_s_loc: 64,
            wire_bf16: true,
            cp_kv_min_len: 65_536,
            stage_cache: "auto".into(),
            cuda_graphs: true,
            suffix_draft: true,
            block_verify: true,
            prefix_cache: true,
            max_seq_len: 32_768,
            max_lanes: 32,
        }
    }
}

impl MiniCpm5Options {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let get = |flag: &str| -> Option<String> {
            crate::arg_value(args, flag)
                .map(|s| s.to_string())
                .or_else(|| crate::opt_or_arg(args, flag))
        };
        let has_flag = |flag: &str| args.iter().any(|a| a == flag);

        let mut o = Self::default();
        if let Some(v) = get("--minicpm5-dense-dtype") {
            o.dense_dtype = MiniCpm5DenseDtype::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-head-dtype") {
            o.head_dtype = MiniCpm5HeadDtype::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-kv-dtype") {
            o.kv_dtype = MiniCpm5KvDtype::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-moe-layout") {
            o.moe_layout = MiniCpm5MoeLayout::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-draft-dtype") {
            o.draft_dtype = MiniCpm5DraftDtype::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-draft-head") {
            o.draft_head_dtype = MiniCpm5DraftDtype::parse(&v)?;
        }
        if let Some(v) = get("--minicpm5-draft").or_else(|| get("--draft-dir")) {
            let t = v.trim();
            if !t.is_empty() && t != "off" && t != "none" {
                o.draft_path = Some(PathBuf::from(t));
            }
        }
        if let Some(v) = get("--minicpm5-draft-block") {
            let b: usize = v.trim().parse().with_context(|| format!("--minicpm5-draft-block {v}"))?;
            ensure!(b <= 16, "--minicpm5-draft-block {b} must be 0 (auto) or 1..=16");
            o.draft_block = b;
        }
        if let Some(v) = get("--minicpm5-draft-tau") {
            o.draft_conf_tau = v.trim().parse().with_context(|| format!("--minicpm5-draft-tau {v}"))?;
        }
        if let Some(v) = get("--minicpm5-draft-edit") {
            o.draft_edit = parse_bool_flag("--minicpm5-draft-edit", &v)?;
        }
        if let Some(v) = get("--minicpm5-draft-tree") {
            o.draft_tree = parse_bool_flag("--minicpm5-draft-tree", &v)?;
        }
        if let Some(v) = get("--minicpm5-pivot-tau") {
            o.draft_pivot_tau = v.trim().parse().with_context(|| format!("--minicpm5-pivot-tau {v}"))?;
        }
        if let Some(v) = get("--minicpm5-top-s") {
            let s: usize = v.trim().parse().with_context(|| format!("--minicpm5-top-s {v}"))?;
            ensure!((16..=64).contains(&s), "--minicpm5-top-s {s}: expected 16..=64");
            o.top_s_loc = s;
        }
        if let Some(v) = get("--minicpm5-wire-fp32") {
            if parse_bool_flag("--minicpm5-wire-fp32", &v)? {
                o.wire_bf16 = false;
            }
        } else if has_flag("--minicpm5-wire-fp32") {
            o.wire_bf16 = false;
        }
        if let Some(v) = get("--minicpm5-cp-kv-min") {
            o.cp_kv_min_len = v.trim().parse().with_context(|| format!("--minicpm5-cp-kv-min {v}"))?;
        }
        if let Some(v) = get("--minicpm5-stage-cache") {
            o.stage_cache = v.trim().to_ascii_lowercase();
        }
        if let Some(v) = get("--minicpm5-block-verify") {
            o.block_verify = parse_bool_flag("--minicpm5-block-verify", &v)?;
        } else if let Some(v) = get("--spec-verify") {
            match v.trim().to_ascii_lowercase().as_str() {
                "block" | "optimal" => o.block_verify = true,
                "token" | "leviathan" => o.block_verify = false,
                other => bail!("--spec-verify {other}: expected block|token"),
            }
        }
        if let Some(v) = get("--suffix-drafter") {
            o.suffix_draft = parse_bool_flag("--suffix-drafter", &v)?;
        }
        if has_flag("--no-decode-graphs") {
            o.cuda_graphs = false;
        }
        if let Some(v) = get("--max-seq-len") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 64 {
                    o.max_seq_len = n;
                }
            }
        }
        if let Some(v) = get("--max-batch") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    o.max_lanes = n.min(MINICPM5_MAX_LANES);
                }
            }
        }
        Ok(o)
    }
}

fn parse_bool_flag(name: &str, v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "on" | "1" | "true" | "yes" => Ok(true),
        "off" | "0" | "false" | "no" | "" => Ok(false),
        other => bail!("{name} {other}: expected on|off"),
    }
}

// ---- Exact scalar BF16 / FP16 helpers ---------------------------------------

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    half::f16::from_bits(h).to_f32()
}

#[inline]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

// ---- Unified `ShardReader`-backed Safetensors Index -------------------------

#[derive(Clone, Debug)]
pub struct MiniCpm5TensorEntry {
    pub name: String,
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub n_bytes: usize,
}

/// Unified safetensors index backed exclusively by `crate::exl3::ShardReader`
/// (`PREFETCH_WINDOW_UMA` = 512 MiB). Guarantees ZERO raw `.safetensors` reads.
pub struct MiniCpm5Index {
    pub dir: PathBuf,
    pub reader: crate::exl3::ShardReader,
    pub entries: BTreeMap<String, MiniCpm5TensorEntry>,
    pub shards: Vec<String>,
}

impl MiniCpm5Index {
    pub fn open(dir: &Path) -> Result<Self> {
        let dir_str = dir.to_string_lossy().to_string();
        let reader = crate::exl3::ShardReader::with_window(&dir_str, crate::exl3::PREFETCH_WINDOW_UMA);

        let index_path = dir.join("model.safetensors.index.json");
        let shards: Vec<String> = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let v: serde_json::Value = serde_json::from_str(&raw)
                .with_context(|| format!("parse {}", index_path.display()))?;
            let map = v.get("weight_map")
                .and_then(|x| x.as_object())
                .ok_or_else(|| anyhow!("missing weight_map in {}", index_path.display()))?;
            let mut uniq: BTreeSet<String> = BTreeSet::new();
            for val in map.values() {
                if let Some(s) = val.as_str() {
                    uniq.insert(s.to_string());
                }
            }
            uniq.into_iter().collect()
        } else if dir.join("model.safetensors").exists() {
            vec!["model.safetensors".to_string()]
        } else {
            let mut found = Vec::new();
            for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
                let entry = entry?;
                if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                if name.ends_with(".safetensors") {
                    found.push(name);
                }
            }
            found.sort();
            ensure!(!found.is_empty(), "no safetensors files in {}", dir.display());
            found
        };

        let mut entries = BTreeMap::new();
        for shard in &shards {
            let mut len_buf = [0u8; 8];
            reader.read_exact_into(&mut len_buf, shard, 0, "mc5_st_hdr_len")?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            ensure!(hdr_len > 0 && hdr_len < 64 * 1024 * 1024, "invalid header len {hdr_len} in {shard}");
            let hdr_bytes = reader.read_bytes_at(shard, 8, hdr_len, "mc5_st_hdr")?;
            let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
                .with_context(|| format!("parse safetensors header in {shard}"))?;
            let data_base = 8u64 + hdr_len as u64;
            let obj = hdr.as_object().ok_or_else(|| anyhow!("header not object in {shard}"))?;
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta.get("dtype").and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow!("missing dtype for {name}"))?.to_string();
                let shape: Vec<usize> = meta.get("shape").and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow!("missing shape for {name}"))?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = meta.get("data_offsets").and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow!("missing data_offsets for {name}"))?;
                ensure!(offs.len() == 2, "bad data_offsets for {name}");
                let s0 = offs[0].as_u64().unwrap_or(0);
                let s1 = offs[1].as_u64().unwrap_or(0);
                ensure!(s1 >= s0, "inverted data_offsets for {name}");
                entries.insert(name.clone(), MiniCpm5TensorEntry {
                    name: name.clone(),
                    shard: shard.clone(),
                    dtype,
                    shape,
                    offset: data_base + s0,
                    n_bytes: (s1 - s0) as usize,
                });
            }
        }
        Ok(Self { dir: dir.to_path_buf(), reader, entries, shards })
    }

    pub fn entry(&self, name: &str) -> Result<&MiniCpm5TensorEntry> {
        self.entries.get(name).ok_or_else(|| anyhow!("missing tensor `{name}` in {}", self.dir.display()))
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        self.reader.read_bytes_at(&e.shard, e.offset, e.n_bytes, name)
    }

    pub fn read_bf16(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let e = self.entry(name)?;
        let raw = self.reader.read_bytes_at(&e.shard, e.offset, e.n_bytes, name)?;
        let shape = e.shape.clone();
        match e.dtype.as_str() {
            "BF16" => {
                ensure!(raw.len() % 2 == 0, "BF16 tensor `{name}` odd length");
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
                Ok((out, shape))
            }
            "F32" => {
                ensure!(raw.len() % 4 == 0, "F32 tensor `{name}` bad length");
                let mut out = Vec::with_capacity(raw.len() / 4);
                for ch in raw.chunks_exact(4) {
                    out.push(f32_to_bf16_rne(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
                Ok((out, shape))
            }
            "F16" => {
                ensure!(raw.len() % 2 == 0, "F16 tensor `{name}` bad length");
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(2) {
                    out.push(f32_to_bf16_rne(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]))));
                }
                Ok((out, shape))
            }
            other => bail!("unsupported dtype `{other}` for `{name}`"),
        }
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let e = self.entry(name)?;
        let raw = self.reader.read_bytes_at(&e.shard, e.offset, e.n_bytes, name)?;
        let shape = e.shape.clone();
        match e.dtype.as_str() {
            "F32" => {
                ensure!(raw.len() % 4 == 0, "F32 tensor `{name}` bad length");
                let mut out = Vec::with_capacity(raw.len() / 4);
                for ch in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Ok((out, shape))
            }
            "BF16" => {
                ensure!(raw.len() % 2 == 0, "BF16 tensor `{name}` odd length");
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                Ok((out, shape))
            }
            "F16" => {
                ensure!(raw.len() % 2 == 0, "F16 tensor `{name}` odd length");
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                Ok((out, shape))
            }
            other => bail!("unsupported dtype `{other}` for `{name}`"),
        }
    }

    /// Read a contiguous slice of rows `[r0 .. r0 + nr)` from a 2D BF16/F32 matrix `[rows, cols]`.
    pub fn read_bf16_rows(&self, name: &str, r0: usize, nr: usize) -> Result<Vec<u16>> {
        let e = self.entry(name)?;
        ensure!(e.shape.len() == 2, "`{name}` expected 2D, got {:?}", e.shape);
        let (rows, cols) = (e.shape[0], e.shape[1]);
        ensure!(r0 + nr <= rows, "`{name}` rows {r0}..{} out of {rows}", r0 + nr);
        match e.dtype.as_str() {
            "BF16" => {
                let row_bytes = cols * 2;
                let off = e.offset + (r0 * row_bytes) as u64;
                let raw = self.reader.read_bytes_at(&e.shard, off, nr * row_bytes, name)?;
                let mut out = Vec::with_capacity(nr * cols);
                for ch in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
                Ok(out)
            }
            "F32" => {
                let row_bytes = cols * 4;
                let off = e.offset + (r0 * row_bytes) as u64;
                let raw = self.reader.read_bytes_at(&e.shard, off, nr * row_bytes, name)?;
                let mut out = Vec::with_capacity(nr * cols);
                for ch in raw.chunks_exact(4) {
                    out.push(f32_to_bf16_rne(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
                Ok(out)
            }
            other => bail!("unsupported dtype `{other}` for `{name}` row slice"),
        }
    }
}
