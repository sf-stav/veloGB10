//! `ergo::config` — Model configuration, checkpoint manifest (`ShardReader`-backed),
//! exact tensor inventory census, and runtime options for `Amazon-FMR/Ergo` and
//! `Amazon-FMR/Ergo-dspark`.
//!
//! All checkpoint tensor reads go through `crate::exl3::ShardReader::with_window(dir, PREFETCH_WINDOW_UMA)`
//! so page cache stays strictly bounded on GB10 UMA. Zero engine env vars are read.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Default Amazon-FMR/Ergo routed scaling factor (`sqrt(8)`).
pub const ERGO_DEFAULT_ROUTED_SCALE: f32 = 2.828_427_124_746_190_3;
/// Exact tensor count of the full 64-layer Amazon-FMR/Ergo checkpoint (65 shards, 625,993,710,592 B).
pub const ERGO_FULL_TENSOR_COUNT: usize = 1_275;
/// Exact non-MoE safetensors count of the full 64-layer TensorFold/Ergo-TFQ-Balanced checkpoint (`1,275 - 63*4`).
pub const ERGO_TFQ5_NONMOE_TENSOR_COUNT: usize = 1_023;
/// Exact tensor count of Amazon-FMR/Ergo-dspark (5 layers x 11 + 7 globals).
pub const ERGO_DSPARK_TENSOR_COUNT: usize = 62;

/// MoE expert weight pack format for `Amazon-FMR/Ergo` checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoPackKind {
    /// Official `Amazon-FMR/Ergo` OCP MXFP4 safetensors (`1,275` safetensors entries).
    Mxfp4Native,
    /// TensorFold `TFQ5` (`pw_v5_tables.bin` + `moe_L{01..63}.tffp5` + `1,023` non-MoE safetensors).
    Tfq5,
}

impl ErgoPackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4Native => "mxfp4",
            Self::Tfq5 => "tfq5",
        }
    }
}

/// Wide-prefill Tensor Core path for `TensorFold/Ergo-TFQ-Balanced` (`M > 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoTfq5Prefill {
    /// Blackwell native `mma.m16n8k32.e4m3.e4m3` (`2x` TC throughput, default!).
    Fp8,
    /// Reference `mma.m16n8k16.f16.f16` wide prefill path.
    Fp16,
}

impl ErgoTfq5Prefill {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "fp8" | "e4m3" | "auto" => Ok(Self::Fp8),
            "fp16" | "f16" => Ok(Self::Fp16),
            other => bail!("--ergo-tfq5-prefill {other}: expected fp8 (default) or fp16"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp16 => "fp16",
        }
    }
}
/// Default 0-indexed trunk layers tapped for Ergo-dspark conditioning (`[1, 16, 31, 46, 61]`).
pub const ERGO_DSPARK_DEFAULT_TAPS: [usize; 5] = [1, 16, 31, 46, 61];
/// Default EOS token IDs from `Amazon-FMR/Ergo/generation_config.json` (`<eos>`=1, `<ctrl100>`=248).
pub const ERGO_DEFAULT_EOS_IDS: [u32; 2] = [1, 248];
/// Default BOS token ID (`<bos>`=2).
pub const ERGO_DEFAULT_BOS_ID: u32 = 2;

/// Dense weight quantization / packing mode for Ergo (`wqkv`, `wo`, layer-0 FFN, shared expert, `output`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoDenseDtype {
    /// Lossless 12-bit B32 (`-25%` memory & BW, 0-ULP exact to BF16). Default!
    Bf12,
    /// Exact 16-bit BF16 B32.
    Bf16,
    /// Opt-in block-32 MXFP8 W8A8 TC (`-50%` dense weight BW).
    Mxfp8,
    /// Opt-in 4/6-MSE NVFP4 W4A16 TC (`-72%` dense weight BW).
    Nvfp4,
}

impl ErgoDenseDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf12" | "auto" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            "mxfp8" | "fp8" => Ok(Self::Mxfp8),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("--ergo-dense-dtype {other}: expected bf12 (default), bf16, mxfp8, or nvfp4"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

/// KV cache storage dtype for Ergo attention (48 local SWA-512 + 16 global layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoKvDtype {
    /// Compact 12-bit per-head exponent-coded KV (`-24.6%` BW, 15 contiguous exponents). Default!
    Bf12,
    /// Exact BF16 KV.
    Bf16,
    /// Per-head FP8 E4M3 KV (`-50%` footprint for 256K–1M contexts).
    Fp8,
    /// SealKV `K4V2` (`3.69 bpw` eff. on 16 global layers + L2-pinned `BF12` on 48 SWA-512 layers):
    /// `[BF16 Sink-128 | Sealed B=16 RHT-128 + BMS + L=10 Trellis | BF16 Tail-Ring-4096]`.
    SealKvK4V2,
    /// SealKV `K2V2` (`2.69 bpw` eff. on 16 global layers + L2-pinned `BF12` on 48 SWA-512 layers).
    SealKvK2V2,
}

impl ErgoKvDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf12" | "auto" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "sealkv" | "sealkv-k4v2" | "k4v2" => Ok(Self::SealKvK4V2),
            "sealkv-k2v2" | "k2v2" => Ok(Self::SealKvK2V2),
            other => bail!(
                "--ergo-kv-dtype {other}: expected bf12 (default), bf16, fp8, sealkv (sealkv-k4v2), or sealkv-k2v2"
            ),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::SealKvK4V2 => "sealkv-k4v2",
            Self::SealKvK2V2 => "sealkv-k2v2",
        }
    }
    #[inline]
    pub fn is_sealkv(self) -> bool {
        matches!(self, Self::SealKvK4V2 | Self::SealKvK2V2)
    }
}

/// MoE sharding layout across multi-node TP ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoMoeLayout {
    /// Inner-TP: every rank holds all 256 experts sliced along `moe_intermediate_size=4096`
    /// (`512`/rank @ TP=8). Zero straggler skew (+35–44% over EP at decode/verify). Default!
    InnerTp,
    /// Expert-Parallel: experts partitioned across ranks (`32`/rank @ TP=8). Opt-in.
    Ep,
}

impl ErgoMoeLayout {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "inner-tp" | "inner_tp" | "tp" | "auto" => Ok(Self::InnerTp),
            "ep" | "expert-parallel" => Ok(Self::Ep),
            other => bail!("--ergo-moe-layout {other}: expected inner-tp (default) or ep"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InnerTp => "inner-tp",
            Self::Ep => "ep",
        }
    }
}

/// Weight dtype for `Amazon-FMR/Ergo-dspark` draft backbone layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoDraftDtype {
    /// Load-time 4/6-MSE NVFP4 (`3.55x` BW reduction on draft layers). Default!
    Nvfp4,
    /// Lossless BF12 B32.
    Bf12,
    /// Exact BF16 B32.
    Bf16,
}

impl ErgoDraftDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvfp4" | "auto" => Ok(Self::Nvfp4),
            "bf12" => Ok(Self::Bf12),
            "bf16" => Ok(Self::Bf16),
            other => bail!("--ergo-draft-dtype {other}: expected nvfp4 (default), bf12, or bf16"),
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

/// Dedicated `draft_output` (`output.weight`) format for `Amazon-FMR/Ergo-dspark`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErgoDraftHeadDtype {
    /// Selects `mxfp8` (`277 MB/rank` @ TP=8, zero outlier crush) when per-rank UMA headroom allows, else borrows `target.output` (`bf12`).
    #[default]
    Auto,
    /// Borrow `target.output` directly (`0` extra VRAM, lossless `bf12`).
    Bf12,
    /// Dedicated coalesced B32 `MXFP8` `draft_output` (`~1.1 ms/round` @ TP=8, full `UE8M0` dynamic range).
    Mxfp8,
    /// Dedicated per-row `gs_row` `NVFP4 B32` `draft_output` (`151 MB/rank` @ TP=8, `~0.71 ms/round`).
    Nvfp4,
}

impl ErgoDraftHeadDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "bf12" => Ok(Self::Bf12),
            "mxfp8" | "fp8" => Ok(Self::Mxfp8),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => bail!("--ergo-draft-head {other}: expected auto (default), bf12, mxfp8, or nvfp4"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf12 => "bf12",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

/// Parsed runtime options for Ergo (populated exclusively from registered CLI options / argv).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoOptions {
    pub dense_dtype: ErgoDenseDtype,
    /// Optional explicit override for `output.weight` (`lm_head`).
    /// `None` (`--ergo-head-dtype auto`) protects `output.weight` in lossless `bf12`
    /// even when `--ergo-dense-dtype nvfp4` is selected, and otherwise matches `dense_dtype`.
    pub head_dtype: Option<ErgoDenseDtype>,
    pub kv_dtype: ErgoKvDtype,
    pub moe_layout: ErgoMoeLayout,
    pub draft_dtype: ErgoDraftDtype,
    #[serde(default)]
    pub draft_head_dtype: ErgoDraftHeadDtype,
    pub draft_path: Option<PathBuf>,
    /// Confidence-head cumulative survival threshold (`<= 0.0` disables dynamic truncation).
    pub draft_conf_tau: f32,
    /// Top-S shortlist size per vocab shard for L2-resident Markov step (`0` = full vocab).
    pub markov_top_s: usize,
    /// Minimum prompt tokens to activate Ulysses/Sequence-Parallel prefill across TP ranks.
    pub ulysses_min_tokens: usize,
    /// Opt-in router tail-skip pruning ratio (`0.0` = exact top-8, default).
    pub tail_skip_ratio: f32,
    /// Stage cache mode (`auto|on|off`).
    pub stage_cache: String,
    /// TensorFold TFQ5 wide-prefill TC path (`fp8` default or `fp16`).
    #[serde(default = "default_tfq5_prefill")]
    pub tfq5_prefill: ErgoTfq5Prefill,
    /// Buddy-Mirrored EP expert count per rank per layer (`0` = pure EP, `12..24` = Mirrored EP).
    #[serde(default)]
    pub ep_mirror: usize,
    /// Enable fixed-budget SpecTr lossless multi-branch tree verification at `temperature > 0`.
    #[serde(default)]
    pub spectr: bool,
    /// Hard total verify row budget `B_max` (`0` = linear-only, or `5..=12`, default `7`).
    #[serde(default = "default_tree_budget")]
    pub tree_budget: usize,
    /// Enable CUDA graph capture for decode/verify steps.
    pub cuda_graphs: bool,
    /// Enable side-stream overlap of DSpark commit KV projection.
    pub dspark_overlap: bool,
    /// Enable suffix-draft + copy-span acceleration alongside DSpark.
    pub suffix_draft: bool,
    /// Maximum sequence length allocation for global KV layers.
    pub max_seq_len: usize,
    /// Maximum concurrent request lanes.
    pub max_lanes: usize,
}

fn default_tfq5_prefill() -> ErgoTfq5Prefill {
    ErgoTfq5Prefill::Fp8
}

fn default_tree_budget() -> usize {
    7
}

impl Default for ErgoOptions {
    fn default() -> Self {
        Self {
            dense_dtype: ErgoDenseDtype::Bf12,
            head_dtype: None,
            kv_dtype: ErgoKvDtype::Bf12,
            moe_layout: ErgoMoeLayout::InnerTp,
            draft_dtype: ErgoDraftDtype::Nvfp4,
            draft_head_dtype: ErgoDraftHeadDtype::Auto,
            draft_path: None,
            draft_conf_tau: 0.20,
            markov_top_s: 256,
            ulysses_min_tokens: 512,
            tail_skip_ratio: 0.0,
            stage_cache: "auto".to_string(),
            tfq5_prefill: ErgoTfq5Prefill::Fp8,
            ep_mirror: 0,
            spectr: false,
            tree_budget: 7,
            cuda_graphs: true,
            dspark_overlap: true,
            suffix_draft: true,
            max_seq_len: 32_768,
            max_lanes: 4,
        }
    }
}

impl ErgoOptions {
    /// Effective dtype for `output.weight` (`lm_head`): `auto` protects `output.weight`
    /// in lossless `bf12` when `--ergo-dense-dtype nvfp4` is selected, else matches `dense_dtype`.
    #[inline]
    pub fn resolved_head_dtype(&self) -> ErgoDenseDtype {
        match self.head_dtype {
            Some(dt) => dt,
            None => match self.dense_dtype {
                ErgoDenseDtype::Nvfp4 => ErgoDenseDtype::Bf12,
                other => other,
            },
        }
    }

    /// Read options from explicit `args` slice first (crucial for unit tests and peer replay),
    /// falling back to the global `crate::opts` registry (CLI + config file values).
    pub fn from_args(args: &[String]) -> Result<Self> {
        let get = |flag: &str| -> Option<String> {
            crate::arg_value(args, flag)
                .map(|s| s.to_string())
                .or_else(|| crate::opt_or_arg(args, flag))
        };
        let mut o = Self::default();
        if let Some(v) = get("--ergo-dense-dtype") {
            o.dense_dtype = ErgoDenseDtype::parse(&v)?;
        }
        if let Some(v) = get("--ergo-head-dtype") {
            let trimmed = v.trim().to_ascii_lowercase();
            if trimmed.is_empty() || trimmed == "auto" {
                o.head_dtype = None;
            } else {
                o.head_dtype = Some(ErgoDenseDtype::parse(&trimmed)?);
            }
        }
        if let Some(v) = get("--ergo-kv-dtype") {
            o.kv_dtype = ErgoKvDtype::parse(&v)?;
        }
        if let Some(v) = get("--ergo-moe-layout") {
            o.moe_layout = ErgoMoeLayout::parse(&v)?;
        }
        if let Some(v) = get("--ergo-draft-dtype") {
            o.draft_dtype = ErgoDraftDtype::parse(&v)?;
        }
        if let Some(v) = get("--ergo-draft-head") {
            o.draft_head_dtype = ErgoDraftHeadDtype::parse(&v)?;
        }
        if let Some(v) = get("--ergo-draft").or_else(|| get("--draft-dir")) {
            let trimmed = v.trim();
            if !trimmed.is_empty() && trimmed != "off" && trimmed != "none" {
                o.draft_path = Some(PathBuf::from(trimmed));
            }
        }
        if let Some(v) = get("--ergo-draft-tau") {
            o.draft_conf_tau = v.trim().parse::<f32>()
                .with_context(|| format!("--ergo-draft-tau {v}: invalid float"))?;
        }
        if let Some(v) = get("--ergo-markov-top-s") {
            o.markov_top_s = v.trim().parse::<usize>()
                .with_context(|| format!("--ergo-markov-top-s {v}: invalid integer"))?;
        }
        if let Some(v) = get("--ergo-ulysses-min") {
            o.ulysses_min_tokens = v.trim().parse::<usize>()
                .with_context(|| format!("--ergo-ulysses-min {v}: invalid integer"))?;
        }
        if let Some(v) = get("--ergo-tail-skip") {
            o.tail_skip_ratio = v.trim().parse::<f32>()
                .with_context(|| format!("--ergo-tail-skip {v}: invalid float"))?;
            ensure!((0.0..1.0).contains(&o.tail_skip_ratio), "--ergo-tail-skip must be in [0.0, 1.0)");
        }
        if let Some(v) = get("--ergo-stage-cache") {
            o.stage_cache = v.trim().to_ascii_lowercase();
        }
        if let Some(v) = get("--ergo-tfq5-prefill") {
            o.tfq5_prefill = ErgoTfq5Prefill::parse(&v)?;
        }
        if let Some(v) = get("--ergo-ep-mirror") {
            o.ep_mirror = v.trim().parse::<usize>()
                .with_context(|| format!("--ergo-ep-mirror {v}: invalid integer"))?;
        }
        if let Some(v) = get("--ergo-spectr") {
            match v.trim().to_ascii_lowercase().as_str() {
                "on" | "1" | "true" => o.spectr = true,
                "off" | "0" | "false" | "" => o.spectr = false,
                other => bail!("--ergo-spectr {other}: expected on or off"),
            }
        }
        if let Some(v) = get("--ergo-tree-budget") {
            let b = v.trim().parse::<usize>()
                .with_context(|| format!("--ergo-tree-budget {v}: invalid integer"))?;
            ensure!(b == 0 || (5..=12).contains(&b), "--ergo-tree-budget {b}: expected 0 (linear) or 5..=12");
            o.tree_budget = b;
        }
        if let Some(v) = get("--max-seq-len") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 64 {
                    o.max_seq_len = n;
                }
            }
        }
        if let Some(v) = get("--max-lanes") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    o.max_lanes = n;
                }
            }
        }
        Ok(o)
    }
}

/// Complete HuggingFace `config.json` schema for `Amazon-FMR/Ergo` (`ErgoForCausalLM`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_global_every")]
    pub global_attention_every_n_layers: usize,
    #[serde(default)]
    pub global_attention_scale: Option<f32>,
    #[serde(default = "default_local_window")]
    pub local_attention_window: usize,
    #[serde(default = "default_num_dense_blocks")]
    pub num_dense_blocks: usize,
    #[serde(default = "default_first_dense_inter")]
    pub first_dense_intermediate_size: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_shared_inter")]
    pub shared_intermediate_size: usize,
    #[serde(default = "default_routing_method")]
    pub moe_routing_method: String,
    #[serde(default = "default_lb_strategy")]
    pub moe_load_balance_strategy: String,
    #[serde(default = "default_routed_scale")]
    pub moe_routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub moe_expert_output_rms_norm: bool,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_one")]
    pub eos_token_id: EosTokenIds,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    pub fn as_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(v) => v.clone(),
        }
    }
}

fn default_model_type() -> String { "ergo".to_string() }
fn default_head_dim() -> usize { 128 }
fn default_max_pos() -> usize { 1_048_576 }
fn default_rms_eps() -> f32 { 1e-12 }
fn default_rope_theta() -> f32 { 1_000_000.0 }
fn default_global_every() -> usize { 4 }
fn default_local_window() -> usize { 512 }
fn default_num_dense_blocks() -> usize { 1 }
fn default_first_dense_inter() -> usize { 32_768 }
fn default_num_experts() -> usize { 256 }
fn default_top_k() -> usize { 8 }
fn default_moe_inter() -> usize { 4_096 }
fn default_shared_inter() -> usize { 8_192 }
fn default_routing_method() -> String { "sigmoid_topk".to_string() }
fn default_lb_strategy() -> String { "deepseek".to_string() }
fn default_routed_scale() -> f32 { ERGO_DEFAULT_ROUTED_SCALE }
fn default_true() -> bool { true }
fn default_bos() -> u32 { ERGO_DEFAULT_BOS_ID }
fn default_eos_one() -> EosTokenIds { EosTokenIds::Multiple(ERGO_DEFAULT_EOS_IDS.to_vec()) }

/// Sampling defaults parsed from optional `generation_config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoGenDefaults {
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
}

impl Default for ErgoGenDefaults {
    fn default() -> Self {
        Self {
            bos_token_id: ERGO_DEFAULT_BOS_ID,
            eos_token_ids: ERGO_DEFAULT_EOS_IDS.to_vec(),
            temperature: 1.0,
            top_p: 0.99,
            max_new_tokens: 131_072,
        }
    }
}

impl ErgoConfig {
    /// Production Amazon-FMR/Ergo 1.1T / 55B active configuration.
    pub fn full_1t() -> Self {
        Self {
            model_type: "ergo".to_string(),
            architectures: vec!["ErgoForCausalLM".to_string()],
            hidden_size: 8_192,
            num_hidden_layers: 64,
            num_attention_heads: 64,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 262_144,
            max_position_embeddings: 1_048_576,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            global_attention_every_n_layers: 4,
            global_attention_scale: None,
            local_attention_window: 512,
            num_dense_blocks: 1,
            first_dense_intermediate_size: 32_768,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 4_096,
            shared_intermediate_size: 8_192,
            moe_routing_method: "sigmoid_topk".to_string(),
            moe_load_balance_strategy: "deepseek".to_string(),
            moe_routed_scaling_factor: ERGO_DEFAULT_ROUTED_SCALE,
            moe_expert_output_rms_norm: true,
            bos_token_id: ERGO_DEFAULT_BOS_ID,
            eos_token_id: EosTokenIds::Multiple(ERGO_DEFAULT_EOS_IDS.to_vec()),
            tie_word_embeddings: false,
        }
    }

    /// Tiny valid Ergo configuration (4 layers: 1 dense + 3 MoE, local+global, 8 experts top-2)
    /// for fast deterministic CPU unit tests.
    pub fn tiny_test() -> Self {
        Self {
            model_type: "ergo".to_string(),
            architectures: vec!["ErgoForCausalLM".to_string()],
            hidden_size: 128,
            num_hidden_layers: 4,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 512,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            global_attention_every_n_layers: 4,
            global_attention_scale: None,
            local_attention_window: 16,
            num_dense_blocks: 1,
            first_dense_intermediate_size: 256,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 64,
            shared_intermediate_size: 128,
            moe_routing_method: "sigmoid_topk".to_string(),
            moe_load_balance_strategy: "deepseek".to_string(),
            moe_routed_scaling_factor: ERGO_DEFAULT_ROUTED_SCALE,
            moe_expert_output_rms_norm: true,
            bos_token_id: ERGO_DEFAULT_BOS_ID,
            eos_token_id: EosTokenIds::Multiple(ERGO_DEFAULT_EOS_IDS.to_vec()),
            tie_word_embeddings: false,
        }
    }

    /// Production-geometry `HD=128` synthetic configuration (`H=256`, `8Q/8KV`, `4L`, `24E top-4`,
    /// `inter=768`, `V=768`) compatible with ALL GPU kernels (`HD=128`) AND all 6 TP worlds
    /// `{1, 2, 3, 4, 6, 8}` in both `inner-tp` and `ep` layouts (`--ergo-gen-synth`).
    pub fn synth_gpu() -> Self {
        Self {
            model_type: "ergo".to_string(),
            architectures: vec!["ErgoForCausalLM".to_string()],
            hidden_size: 256,
            num_hidden_layers: 4,
            num_attention_heads: 8,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 768,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            global_attention_every_n_layers: 4,
            global_attention_scale: None,
            local_attention_window: 16,
            num_dense_blocks: 1,
            first_dense_intermediate_size: 768,
            num_experts: 24,
            num_experts_per_tok: 4,
            moe_intermediate_size: 768,
            shared_intermediate_size: 768,
            moe_routing_method: "sigmoid_topk".to_string(),
            moe_load_balance_strategy: "deepseek".to_string(),
            moe_routed_scaling_factor: ERGO_DEFAULT_ROUTED_SCALE,
            moe_expert_output_rms_norm: true,
            bos_token_id: ERGO_DEFAULT_BOS_ID,
            eos_token_id: EosTokenIds::Multiple(ERGO_DEFAULT_EOS_IDS.to_vec()),
            tie_word_embeddings: false,
        }
    }

    /// Production-geometry `HD=128` synthetic config for `TFQ5` (`128`-block aligned across ALL 6 TP worlds
    /// `{1, 2, 3, 4, 6, 8}`: `hidden_size = 256` = `2 x 128`, `moe_intermediate_size = 1024` = `8 x 128`).
    pub fn synth_gpu_tfq5() -> Self {
        let mut c = Self::synth_gpu();
        c.moe_intermediate_size = 1024;
        c.shared_intermediate_size = 768;
        c
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("read {}", p.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", p.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load_gen_defaults(&self, dir: &Path) -> ErgoGenDefaults {
        let mut d = ErgoGenDefaults {
            bos_token_id: self.bos_token_id,
            eos_token_ids: self.eos_token_id.as_vec(),
            ..Default::default()
        };
        let gp = dir.join("generation_config.json");
        if let Ok(raw) = std::fs::read_to_string(&gp) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                    d.temperature = t as f32;
                }
                if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
                    d.top_p = p as f32;
                }
                if let Some(m) = v.get("max_new_tokens").and_then(|x| x.as_u64()) {
                    d.max_new_tokens = m as usize;
                }
                if let Some(eos) = v.get("eos_token_id") {
                    if let Some(arr) = eos.as_array() {
                        let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
                        if !ids.is_empty() {
                            d.eos_token_ids = ids;
                        }
                    } else if let Some(id) = eos.as_u64() {
                        d.eos_token_ids = vec![id as u32];
                    }
                }
            }
        }
        // Defensive guard AFTER parsing `generation_config.json`: ensure `<ctrl100>` (`248`) is ALWAYS
        // present as a turn-stop ID on both direct and shard-shipped boots!
        if !d.eos_token_ids.contains(&248) && self.vocab_size > 248 {
            d.eos_token_ids.push(248);
        }
        d
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size >= 64 && self.hidden_size % 32 == 0,
            "Ergo hidden_size {} must be >= 64 and divisible by 32", self.hidden_size);
        ensure!(self.num_hidden_layers >= 1, "Ergo num_hidden_layers must be >= 1");
        ensure!(self.num_attention_heads >= self.num_key_value_heads
            && self.num_key_value_heads >= 1
            && self.num_attention_heads % self.num_key_value_heads == 0,
            "Ergo invalid GQA heads: {}/{}", self.num_attention_heads, self.num_key_value_heads);
        ensure!(self.head_dim >= 16 && self.head_dim % 2 == 0,
            "Ergo head_dim {} must be even and >= 16", self.head_dim);
        ensure!(self.num_dense_blocks <= self.num_hidden_layers,
            "Ergo num_dense_blocks {} > layers {}", self.num_dense_blocks, self.num_hidden_layers);
        if self.num_hidden_layers > self.num_dense_blocks {
            ensure!(self.moe_intermediate_size % 32 == 0 && self.moe_intermediate_size > 0,
                "Ergo moe_intermediate_size {} must be a positive multiple of 32", self.moe_intermediate_size);
            ensure!(self.num_experts >= self.num_experts_per_tok && self.num_experts_per_tok >= 1,
                "Ergo invalid MoE experts {}/{}", self.num_experts, self.num_experts_per_tok);
        }
        Ok(())
    }

    #[inline]
    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.num_dense_blocks
    }

    /// Global + NoPE iff `(l + 1) % global_attention_every_n_layers == 0` (`3, 7, ..., 63`).
    #[inline]
    pub fn is_global_layer(&self, l: usize) -> bool {
        self.global_attention_every_n_layers > 0 && (l + 1) % self.global_attention_every_n_layers == 0
    }

    #[inline]
    pub fn apply_rope(&self, l: usize) -> bool {
        !self.is_global_layer(l)
    }

    /// Sliding window size (`0` = full causal global layer; `512` = local SWA layer).
    #[inline]
    pub fn sliding_window(&self, l: usize) -> usize {
        if self.is_global_layer(l) { 0 } else { self.local_attention_window }
    }

    #[inline]
    pub fn attn_scale(&self, l: usize) -> f32 {
        if self.is_global_layer(l) {
            if let Some(s) = self.global_attention_scale {
                return s;
            }
        }
        1.0f32 / (self.head_dim as f32).sqrt()
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }

    #[inline]
    pub fn gqa_group(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Exact parameter count (total, active_per_token) for startup census display.
    pub fn param_counts(&self) -> (u64, u64) {
        let h = self.hidden_size as u64;
        let v = self.vocab_size as u64;
        let qkv = self.qkv_dim() as u64;
        let qd = self.q_dim() as u64;
        let hd = self.head_dim as u64;
        let mut total = v * h + h + v * h; // tok_emb + final norm + output
        let mut active = total;
        for l in 0..self.num_hidden_layers {
            let attn = qkv * h + h * qd + 2 * hd + 6 * h;
            total += attn;
            active += attn;
            if self.is_dense_layer(l) {
                let d_ffn = 2 * (self.first_dense_intermediate_size as u64) * h;
                total += d_ffn;
                active += d_ffn;
            } else {
                let e = self.num_experts as u64;
                let k = self.num_experts_per_tok as u64;
                let mi = self.moe_intermediate_size as u64;
                let si = self.shared_intermediate_size as u64;
                let router = h * e + e;
                let shared = 2 * si * h + h;
                let routed_one = 2 * mi * h + h;
                total += router + shared + e * routed_one;
                active += router + shared + k * routed_one;
            }
        }
        (total, active)
    }

    /// Exact expected safetensors count for this configuration (`1,275` MXFP4, `1,023` TFQ5).
    pub fn expected_tensor_count(&self) -> usize {
        self.expected_tensor_count_for_kind(ErgoPackKind::Mxfp4Native)
    }

    pub fn expected_tensor_count_for_kind(&self, kind: ErgoPackKind) -> usize {
        let dense_n = self.num_dense_blocks;
        let moe_n = self.num_hidden_layers - dense_n;
        let moe_st = match kind {
            ErgoPackKind::Mxfp4Native => 20,
            ErgoPackKind::Tfq5 => 16,
        };
        3 + dense_n * 12 + moe_n * moe_st
    }
}

/// Auto-detect whether `dir` is native OCP MXFP4 (`Amazon-FMR/Ergo`) or TensorFold `TFQ5`
/// (`TensorFold/Ergo-TFQ-Balanced`, including shipped peer directories containing `pw_v5_tables.bin`).
pub fn detect_ergo_pack_kind(dir: &Path, cfg: &ErgoConfig) -> Result<ErgoPackKind> {
    if dir.join("pw_v5_tables.bin").is_file() {
        if cfg.num_hidden_layers > cfg.num_dense_blocks {
            let direct_tffp5 = crate::ergo::tfq5::tfq5_layer_path(dir, cfg.num_dense_blocks).is_file();
            let shipped_seg = dir
                .join(format!("seg/L{:02}.safetensors", cfg.num_dense_blocks))
                .is_file();
            ensure!(
                direct_tffp5 || shipped_seg,
                "TFQ5 codebook pw_v5_tables.bin found in {}, but neither moe_L{:02}.tffp5 nor seg/L{:02}.safetensors exists",
                dir.display(),
                cfg.num_dense_blocks,
                cfg.num_dense_blocks
            );
        }
        return Ok(ErgoPackKind::Tfq5);
    }
    Ok(ErgoPackKind::Mxfp4Native)
}

/// Detection predicate for `src/startup.rs` and `src/tp.rs`: true iff `dir/config.json`
/// declares `model_type == "ergo"` or `architectures` contains `"ErgoForCausalLM"`.
pub fn is_ergo_dir(dir: &Path) -> bool {
    let p = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return false };
    if v.get("model_type").and_then(|x| x.as_str()) == Some("ergo") {
        return true;
    }
    if let Some(archs) = v.get("architectures").and_then(|x| x.as_array()) {
        if archs.iter().any(|a| a.as_str() == Some("ErgoForCausalLM")) {
            return true;
        }
    }
    false
}

/// Complete HuggingFace `config.json` schema for `Amazon-FMR/Ergo-dspark` (`DSparkDraftModel`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoDsparkConfig {
    #[serde(default = "default_dspark_type")]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_dspark_h")]
    pub hidden_size: usize,
    #[serde(default = "default_dspark_i")]
    pub intermediate_size: usize,
    #[serde(default = "default_dspark_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_dspark_q")]
    pub num_attention_heads: usize,
    #[serde(default = "default_dspark_kv")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_dspark_vocab")]
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_dspark_swa")]
    pub sliding_window: usize,
    #[serde(default = "default_dspark_block")]
    pub block_size: usize,
    #[serde(default = "default_dspark_mask")]
    pub mask_token_id: u32,
    #[serde(default = "default_dspark_rank")]
    pub markov_rank: usize,
    #[serde(default = "default_dspark_taps")]
    pub target_layer_ids: Vec<usize>,
    /// Qwen3 / Ergo uses plain `w * x` RMSNorm (false); set true only if zero-centered `(1+w)*x`.
    #[serde(default)]
    pub zero_centered_norm: bool,
}

fn default_dspark_type() -> String { "dspark_draft".to_string() }
fn default_dspark_h() -> usize { 8_192 }
fn default_dspark_i() -> usize { 16_384 }
fn default_dspark_layers() -> usize { 5 }
fn default_dspark_q() -> usize { 64 }
fn default_dspark_kv() -> usize { 8 }
fn default_dspark_vocab() -> usize { 262_144 }
fn default_dspark_swa() -> usize { 32_768 }
fn default_dspark_block() -> usize { 8 }
fn default_dspark_mask() -> u32 { 4 }
fn default_dspark_rank() -> usize { 256 }
fn default_dspark_taps() -> Vec<usize> { ERGO_DSPARK_DEFAULT_TAPS.to_vec() }

impl Default for ErgoDsparkConfig {
    fn default() -> Self {
        Self {
            model_type: default_dspark_type(),
            architectures: vec!["DSparkDraftModel".to_string()],
            hidden_size: 8_192,
            intermediate_size: 16_384,
            num_hidden_layers: 5,
            num_attention_heads: 64,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 262_144,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            sliding_window: 32_768,
            block_size: 8,
            mask_token_id: 4,
            markov_rank: 256,
            target_layer_ids: ERGO_DSPARK_DEFAULT_TAPS.to_vec(),
            zero_centered_norm: false,
        }
    }
}

impl ErgoDsparkConfig {
    /// Tiny matching DSpark config for `ErgoConfig::tiny_test()` (2 draft layers, block_size=4).
    pub fn tiny_test() -> Self {
        Self {
            model_type: "dspark_draft".to_string(),
            architectures: vec!["DSparkDraftModel".to_string()],
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 512,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            sliding_window: 64,
            block_size: 4,
            mask_token_id: 4,
            markov_rank: 32,
            target_layer_ids: vec![0, 1, 2, 3],
            zero_centered_norm: false,
        }
    }

    /// Production-geometry `HD=128` synthetic DSpark config matching `ErgoConfig::synth_gpu()`
    /// across all 6 TP worlds `{1, 2, 3, 4, 6, 8}`.
    pub fn synth_gpu() -> Self {
        Self {
            model_type: "dspark_draft".to_string(),
            architectures: vec!["DSparkDraftModel".to_string()],
            hidden_size: 256,
            intermediate_size: 768,
            num_hidden_layers: 2,
            num_attention_heads: 8,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 768,
            rms_norm_eps: 1e-12,
            rope_theta: 1_000_000.0,
            sliding_window: 64,
            block_size: 4,
            mask_token_id: 4,
            markov_rank: 32,
            target_layer_ids: vec![0, 1, 2, 3],
            zero_centered_norm: false,
        }
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("read {}", p.display()))?;
        let mut v: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", p.display()))?;
        // HF Amazon-FMR/Ergo-dspark stores nested `dflash_config` (or `dspark_config`):
        // `{ block_size, mask_token_id, markov_rank, target_layer_ids }` alongside top-level
        // fields — hoist nested fields cleanly if present.
        for nested in ["dflash_config", "dspark_config"] {
            if let Some(sub) = v.get(nested).cloned() {
                if let (Some(dst), Some(src)) = (v.as_object_mut(), sub.as_object()) {
                    for (k, val) in src {
                        dst.entry(k.clone()).or_insert_with(|| val.clone());
                    }
                }
            }
        }
        let cfg: Self = serde_json::from_value(v)
            .with_context(|| format!("decode ErgoDsparkConfig from {}", p.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size >= 64 && self.hidden_size % 32 == 0, "DSpark hidden_size invalid");
        ensure!(self.num_hidden_layers >= 1, "DSpark num_hidden_layers must be >= 1");
        ensure!(self.block_size >= 2 && self.block_size <= 16, "DSpark block_size {} out of [2, 16]", self.block_size);
        ensure!(!self.target_layer_ids.is_empty(), "DSpark target_layer_ids empty");
        Ok(())
    }

    pub fn tap_concat_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    pub fn conf_in_dim(&self) -> usize {
        self.hidden_size + self.markov_rank
    }

    pub fn expected_tensor_count(&self) -> usize {
        7 + self.num_hidden_layers * 11
    }
}

pub fn is_ergo_dspark_dir(dir: &Path) -> bool {
    let p = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return false };
    if v.get("model_type").and_then(|x| x.as_str()) == Some("dspark_draft") {
        return true;
    }
    if let Some(archs) = v.get("architectures").and_then(|x| x.as_array()) {
        if archs.iter().any(|a| a.as_str() == Some("DSparkDraftModel")) {
            return true;
        }
    }
    false
}

/// Exact expected tensor name + (dtype, shape) safetensors inventory for an `ErgoConfig` (native MXFP4).
pub fn expected_ergo_inventory(cfg: &ErgoConfig) -> Vec<(String, &'static str, Vec<usize>)> {
    expected_ergo_inventory_for_kind(cfg, ErgoPackKind::Mxfp4Native)
}

/// Exact expected safetensors inventory for `ErgoConfig` + `ErgoPackKind` (`1,275` MXFP4 vs `1,023` TFQ5).
pub fn expected_ergo_inventory_for_kind(
    cfg: &ErgoConfig,
    kind: ErgoPackKind,
) -> Vec<(String, &'static str, Vec<usize>)> {
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let qkv = cfg.qkv_dim();
    let qd = cfg.q_dim();
    let hd = cfg.head_dim;
    let mut out = Vec::with_capacity(cfg.expected_tensor_count_for_kind(kind));
    out.push(("tok_embeddings.weight".into(), "F32", vec![v, h]));
    out.push(("norm.weight".into(), "F32", vec![h]));
    out.push(("output.weight".into(), "BF16", vec![v, h]));
    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        out.push((format!("{p}.attention_norm.weight"), "F32", vec![h]));
        out.push((format!("{p}.post_attention_norm.weight"), "F32", vec![h]));
        out.push((format!("{p}.post_attention_residual.scale"), "F32", vec![h]));
        out.push((format!("{p}.ffn_norm.weight"), "F32", vec![h]));
        out.push((format!("{p}.post_ffn_norm.weight"), "F32", vec![h]));
        out.push((format!("{p}.post_ffn_residual.scale"), "F32", vec![h]));
        out.push((format!("{p}.attention.wqkv.weight"), "BF16", vec![qkv, h]));
        out.push((format!("{p}.attention.wo.weight"), "BF16", vec![h, qd]));
        out.push((format!("{p}.attention.q_norm.weight"), "F32", vec![hd]));
        out.push((format!("{p}.attention.k_norm.weight"), "F32", vec![hd]));
        if cfg.is_dense_layer(l) {
            let di = cfg.first_dense_intermediate_size;
            out.push((format!("{p}.feed_forward.up.weight"), "BF16", vec![di, h]));
            out.push((format!("{p}.feed_forward.down.weight"), "BF16", vec![h, di]));
        } else {
            let e = cfg.num_experts;
            let mi = cfg.moe_intermediate_size;
            let si = cfg.shared_intermediate_size;
            // Note: gate_kernel is [H, E], shared_up_proj is [H, si], shared_down_proj is [si, H]!
            out.push((format!("{p}.feed_forward.gate_kernel"), "BF16", vec![h, e]));
            out.push((format!("{p}.feed_forward.router_bias"), "F32", vec![e]));
            if kind == ErgoPackKind::Mxfp4Native {
                out.push((format!("{p}.feed_forward.up_proj"), "U8", vec![e, mi, h / 2]));
                out.push((format!("{p}.feed_forward.up_proj_scale"), "U8", vec![e, mi, h / 32]));
                out.push((format!("{p}.feed_forward.down_proj"), "U8", vec![e, h, mi / 2]));
                out.push((format!("{p}.feed_forward.down_proj_scale"), "U8", vec![e, h, mi / 32]));
            }
            out.push((format!("{p}.feed_forward.expert_output_norm.scale"), "F32", vec![e, h]));
            out.push((format!("{p}.feed_forward.shared_up_proj"), "BF16", vec![h, si]));
            out.push((format!("{p}.feed_forward.shared_down_proj"), "BF16", vec![si, h]));
            out.push((format!("{p}.feed_forward.shared_expert_output_norm.scale"), "F32", vec![h]));
        }
    }
    out
}

/// Exact expected 62-tensor inventory for `ErgoDsparkConfig`.
pub fn expected_dspark_inventory(cfg: &ErgoDsparkConfig) -> Vec<(String, &'static str, Vec<usize>)> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.num_attention_heads * cfg.head_dim;
    let kvd = cfg.num_key_value_heads * cfg.head_dim;
    let hd = cfg.head_dim;
    let mut out = Vec::with_capacity(cfg.expected_tensor_count());
    out.push(("fc.weight".into(), "BF16", vec![h, cfg.tap_concat_dim()]));
    out.push(("hidden_norm.weight".into(), "BF16", vec![h]));
    out.push(("norm.weight".into(), "BF16", vec![h]));
    out.push(("markov_head.markov_w1.weight".into(), "BF16", vec![cfg.vocab_size, cfg.markov_rank]));
    out.push(("markov_head.markov_w2.weight".into(), "BF16", vec![cfg.vocab_size, cfg.markov_rank]));
    out.push(("confidence_head.proj.weight".into(), "BF16", vec![1, cfg.conf_in_dim()]));
    out.push(("confidence_head.proj.bias".into(), "BF16", vec![1]));
    for i in 0..cfg.num_hidden_layers {
        let lp = format!("layers.{i}");
        out.push((format!("{lp}.self_attn.q_proj.weight"), "BF16", vec![qd, h]));
        out.push((format!("{lp}.self_attn.k_proj.weight"), "BF16", vec![kvd, h]));
        out.push((format!("{lp}.self_attn.v_proj.weight"), "BF16", vec![kvd, h]));
        out.push((format!("{lp}.self_attn.o_proj.weight"), "BF16", vec![h, qd]));
        out.push((format!("{lp}.self_attn.q_norm.weight"), "BF16", vec![hd]));
        out.push((format!("{lp}.self_attn.k_norm.weight"), "BF16", vec![hd]));
        out.push((format!("{lp}.input_layernorm.weight"), "BF16", vec![h]));
        out.push((format!("{lp}.post_attention_layernorm.weight"), "BF16", vec![h]));
        out.push((format!("{lp}.mlp.gate_proj.weight"), "BF16", vec![inter, h]));
        out.push((format!("{lp}.mlp.up_proj.weight"), "BF16", vec![inter, h]));
        out.push((format!("{lp}.mlp.down_proj.weight"), "BF16", vec![h, inter]));
    }
    out
}

/// Metadata for a single tensor in a safetensors directory.
#[derive(Clone, Debug)]
pub struct ErgoTensorEntry {
    pub name: String,
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte offset inside `shard` (header_len + 8 + data_offsets[0]).
    pub offset: u64,
    pub n_bytes: usize,
}

/// Unified safetensors index backed exclusively by `crate::exl3::ShardReader`
/// (`PREFETCH_WINDOW_UMA` = 512 MiB). Guarantees ZERO raw `.safetensors` file reads.
pub struct ErgoIndex {
    pub dir: PathBuf,
    pub reader: crate::exl3::ShardReader,
    pub entries: BTreeMap<String, ErgoTensorEntry>,
    pub shards: Vec<String>,
}

impl ErgoIndex {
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
                .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", index_path.display()))?;
            let mut uniq: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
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
            ensure!(!found.is_empty(), "no safetensors files found in {}", dir.display());
            found
        };

        let mut entries = BTreeMap::new();
        for shard in &shards {
            let mut len_buf = [0u8; 8];
            reader.read_exact_into(&mut len_buf, shard, 0, "safetensors_hdr_len")?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            ensure!(hdr_len > 0 && hdr_len < 64 * 1024 * 1024, "invalid header len {hdr_len} in {shard}");
            let hdr_bytes = reader.read_bytes_at(shard, 8, hdr_len, "safetensors_hdr")?;
            let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
                .with_context(|| format!("parse safetensors header in {shard}"))?;
            let data_base = 8u64 + hdr_len as u64;
            let obj = hdr.as_object()
                .ok_or_else(|| anyhow::anyhow!("header not object in {shard}"))?;
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta.get("dtype").and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for {name}"))?.to_string();
                let shape: Vec<usize> = meta.get("shape").and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow::anyhow!("missing shape for {name}"))?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = meta.get("data_offsets").and_then(|x| x.as_array())
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for {name}"))?;
                ensure!(offs.len() == 2, "bad data_offsets for {name}");
                let s0 = offs[0].as_u64().unwrap_or(0);
                let s1 = offs[1].as_u64().unwrap_or(0);
                ensure!(s1 >= s0, "inverted data_offsets for {name}");
                entries.insert(name.clone(), ErgoTensorEntry {
                    name: name.clone(),
                    shard: shard.clone(),
                    dtype,
                    shape,
                    offset: data_base + s0,
                    n_bytes: (s1 - s0) as usize,
                });
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            reader,
            entries,
            shards,
        })
    }

    pub fn get(&self, name: &str) -> Result<&ErgoTensorEntry> {
        self.entries.get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor '{name}' in {}", self.dir.display()))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn read_u16_exact(&self, name: &str) -> Result<Vec<u16>> {
        let e = self.get(name)?;
        ensure!(e.n_bytes % 2 == 0, "u16 tensor {name} bytes {} % 2 != 0", e.n_bytes);
        self.reader.read_u16_at_u64(&e.shard, e.offset, e.n_bytes, name)
    }

    pub fn read_u32_exact(&self, name: &str) -> Result<Vec<u32>> {
        let e = self.get(name)?;
        ensure!(e.n_bytes % 4 == 0, "u32 tensor {name} bytes {} % 4 != 0", e.n_bytes);
        let mut v = vec![0u32; e.n_bytes / 4];
        self.reader.read_exact_into(bytemuck::cast_slice_mut(&mut v), &e.shard, e.offset, name)?;
        Ok(v)
    }

    /// Verify every expected tensor exists with matching dtype and shape (auto-detects MXFP4 vs TFQ5!).
    pub fn verify_ergo_census(&self, cfg: &ErgoConfig) -> Result<()> {
        let kind = detect_ergo_pack_kind(&self.dir, cfg)?;
        self.verify_ergo_census_for_kind(cfg, kind)
    }

    pub fn verify_ergo_census_for_kind(&self, cfg: &ErgoConfig, kind: ErgoPackKind) -> Result<()> {
        let inv = expected_ergo_inventory_for_kind(cfg, kind);
        for (name, dtype, shape) in &inv {
            let e = self.get(name)?;
            ensure!(e.dtype == *dtype, "tensor {name}: dtype {} != expected {dtype}", e.dtype);
            ensure!(e.shape == *shape, "tensor {name}: shape {:?} != expected {:?}", e.shape, shape);
        }
        if kind == ErgoPackKind::Tfq5 {
            let _ = crate::ergo::tfq5::Tfq5Tables::load(&self.dir)?;
            for l in cfg.num_dense_blocks..cfg.num_hidden_layers {
                let p = crate::ergo::tfq5::tfq5_layer_path(&self.dir, l);
                if p.is_file() {
                    let r = crate::ergo::tfq5::Tfq5LayerReader::open(&p)?;
                    r.verify_matches_cfg(cfg)?;
                }
            }
        }
        Ok(())
    }

    pub fn verify_dspark_census(&self, cfg: &ErgoDsparkConfig) -> Result<()> {
        let inv = expected_dspark_inventory(cfg);
        for (name, dtype, shape) in &inv {
            let e = self.get(name)?;
            ensure!(e.dtype == *dtype, "dspark tensor {name}: dtype {} != expected {dtype}", e.dtype);
            ensure!(e.shape == *shape, "dspark tensor {name}: shape {:?} != expected {:?}", e.shape, shape);
        }
        Ok(())
    }

    /// Read raw bytes of tensor `name` (or byte slice `[byte_off .. byte_off + byte_len)`).
    pub fn read_raw_slice(&self, name: &str, byte_off: u64, byte_len: usize) -> Result<Vec<u8>> {
        let e = self.get(name)?;
        ensure!(byte_off + byte_len as u64 <= e.n_bytes as u64,
            "tensor {name}: slice [{byte_off}..+{byte_len}] exceeds {} B", e.n_bytes);
        self.reader.read_bytes_at(&e.shard, e.offset + byte_off, byte_len, name)
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.get(name)?;
        self.reader.read_bytes_at(&e.shard, e.offset, e.n_bytes, name)
    }

    /// Read tensor as FP32 (supports native F32 and BF16 conversion).
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.get(name)?;
        match e.dtype.as_str() {
            "F32" => {
                ensure!(e.n_bytes % 4 == 0, "F32 tensor {name} bytes {} % 4 != 0", e.n_bytes);
                let mut v = vec![0.0f32; e.n_bytes / 4];
                self.reader.read_exact_into(bytemuck::cast_slice_mut(&mut v), &e.shard, e.offset, name)?;
                Ok(v)
            }
            "BF16" => {
                let u = self.reader.read_u16_at_u64(&e.shard, e.offset, e.n_bytes, name)?;
                Ok(u.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect())
            }
            other => bail!("read_f32({name}): unsupported dtype {other}"),
        }
    }

    /// Read a contiguous slice of rows `[row0 .. row0 + n_rows)` of a 2D/3D tensor as F32.
    pub fn read_f32_rows(&self, name: &str, row0: usize, n_rows: usize) -> Result<Vec<f32>> {
        let e = self.get(name)?;
        ensure!(!e.shape.is_empty() && row0 + n_rows <= e.shape[0],
            "read_f32_rows({name}): rows {row0}..+{} out of {:?}", n_rows, e.shape);
        let row_elems: usize = e.shape[1..].iter().product();
        match e.dtype.as_str() {
            "F32" => {
                let mut v = vec![0.0f32; n_rows * row_elems];
                let off = e.offset + (row0 * row_elems * 4) as u64;
                self.reader.read_exact_into(bytemuck::cast_slice_mut(&mut v), &e.shard, off, name)?;
                Ok(v)
            }
            "BF16" => {
                let off = e.offset + (row0 * row_elems * 2) as u64;
                let u = self.reader.read_u16_at_u64(&e.shard, off, n_rows * row_elems * 2, name)?;
                Ok(u.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect())
            }
            other => bail!("read_f32_rows({name}): unsupported dtype {other}"),
        }
    }

    /// Read tensor as raw BF16 u16 words (converting F32 -> BF16 RNE if needed).
    pub fn read_bf16(&self, name: &str) -> Result<Vec<u16>> {
        let e = self.get(name)?;
        match e.dtype.as_str() {
            "BF16" => self.reader.read_u16_at_u64(&e.shard, e.offset, e.n_bytes, name),
            "F32" => {
                let f = self.read_f32(name)?;
                Ok(f.into_iter().map(f32_to_bf16_rne).collect())
            }
            other => bail!("read_bf16({name}): unsupported dtype {other}"),
        }
    }

    /// Read rows `[row0 .. row0 + n_rows)` as raw BF16 u16 words.
    pub fn read_bf16_rows(&self, name: &str, row0: usize, n_rows: usize) -> Result<Vec<u16>> {
        let e = self.get(name)?;
        ensure!(!e.shape.is_empty() && row0 + n_rows <= e.shape[0],
            "read_bf16_rows({name}): rows {row0}..+{} out of {:?}", n_rows, e.shape);
        let row_elems: usize = e.shape[1..].iter().product();
        match e.dtype.as_str() {
            "BF16" => {
                let off = e.offset + (row0 * row_elems * 2) as u64;
                self.reader.read_u16_at_u64(&e.shard, off, n_rows * row_elems * 2, name)
            }
            "F32" => {
                let f = self.read_f32_rows(name, row0, n_rows)?;
                Ok(f.into_iter().map(f32_to_bf16_rne).collect())
            }
            other => bail!("read_bf16_rows({name}): unsupported dtype {other}"),
        }
    }

    pub fn evict_all(&self) {
        self.reader.evict_all();
    }
}

/// Exact IEEE round-to-nearest-even FP32 -> BF16 conversion.
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}
