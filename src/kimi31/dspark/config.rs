//! `kimi31::dspark::config` — Configuration parser for `Inferact/Kimi-K3.1-Pro-DSpark`
//! (BF16) and `darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6` (EXL3-K6 `mul1`).

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct RopeParamsRaw {
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
}

fn default_rope_theta() -> f32 {
    10000.0
}

#[derive(Debug, Clone, Deserialize)]
struct TransformerLayerConfigRaw {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default = "default_vocab")]
    vocab_size: usize,
    #[serde(default)]
    rope_parameters: Option<RopeParamsRaw>,
    #[serde(default)]
    rope_theta: Option<f32>,
}

fn default_rms_eps() -> f32 {
    1e-5
}

fn default_vocab() -> usize {
    163840
}

#[derive(Debug, Clone, Deserialize)]
struct DsparkConfigRaw {
    #[serde(default)]
    aux_hidden_state_layer_ids: Vec<usize>,
    #[serde(default = "default_block_size")]
    block_size: usize,
    #[serde(default = "default_mask_token")]
    mask_token_id: u32,
    #[serde(default = "default_markov_rank")]
    markov_rank: usize,
    #[serde(default = "default_markov_type")]
    markov_head_type: String,
    #[serde(default = "default_true")]
    enable_confidence_head: bool,
    #[serde(default = "default_true")]
    confidence_head_with_markov: bool,
    #[serde(default = "default_true")]
    sample_from_anchor: bool,
    #[serde(default)]
    sliding_window_non_causal: bool,
    #[serde(default)]
    draft_vocab_size: Option<usize>,
    transformer_layer_config: TransformerLayerConfigRaw,
}

fn default_block_size() -> usize {
    7
}
fn default_mask_token() -> u32 {
    163839
}
fn default_markov_rank() -> usize {
    512
}
fn default_markov_type() -> String {
    "vanilla".into()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub struct DsparkConfig {
    /// Target layer IDs as stored in HF config (1-based post-layer tap indices:
    /// `[76, 80, 84, 88, 92]` means capture after 0-based target layers `75, 79, 83, 87, 91`).
    pub aux_hidden_state_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub enable_confidence_head: bool,
    pub confidence_head_with_markov: bool,
    pub sample_from_anchor: bool,
    pub is_causal: bool,
    pub sliding_window: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
}

impl DsparkConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("read DSpark config {}", path.display()))?;
        let raw: DsparkConfigRaw = serde_json::from_str(&text)
            .with_context(|| format!("parse DSpark config {}", path.display()))?;
        let tl = &raw.transformer_layer_config;

        ensure!(!raw.aux_hidden_state_layer_ids.is_empty(), "DSpark config missing aux_hidden_state_layer_ids");
        ensure!(raw.block_size >= 1 && raw.block_size <= 15, "DSpark block_size {} out of 1..=15", raw.block_size);
        ensure!(raw.markov_head_type == "vanilla", "unsupported DSpark markov_head_type '{}'", raw.markov_head_type);
        ensure!(raw.sample_from_anchor, "DSpark requires sample_from_anchor=true");
        ensure!(tl.head_dim == 64, "DSpark head_dim {} != 64", tl.head_dim);

        let all_sliding = !tl.layer_types.is_empty()
            && tl.layer_types.iter().all(|t| t == "sliding_attention");
        let is_causal = match tl.is_causal {
            Some(c) => c,
            None => all_sliding && !raw.sliding_window_non_causal,
        };
        let sliding_window = tl.sliding_window.unwrap_or(2048);
        let rope_theta = tl
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(tl.rope_theta)
            .unwrap_or(10000.0);
        let draft_vocab_size = raw.draft_vocab_size.unwrap_or(tl.vocab_size);
        ensure!(
            draft_vocab_size == tl.vocab_size,
            "DSpark pruned draft_vocab_size ({draft_vocab_size} != {}) not yet supported",
            tl.vocab_size
        );

        Ok(Self {
            aux_hidden_state_layer_ids: raw.aux_hidden_state_layer_ids,
            block_size: raw.block_size,
            mask_token_id: raw.mask_token_id,
            markov_rank: raw.markov_rank,
            markov_head_type: raw.markov_head_type,
            enable_confidence_head: raw.enable_confidence_head,
            confidence_head_with_markov: raw.confidence_head_with_markov,
            sample_from_anchor: raw.sample_from_anchor,
            is_causal,
            sliding_window,
            hidden_size: tl.hidden_size,
            intermediate_size: tl.intermediate_size,
            num_hidden_layers: tl.num_hidden_layers,
            num_attention_heads: tl.num_attention_heads,
            num_key_value_heads: tl.num_key_value_heads,
            head_dim: tl.head_dim,
            rms_norm_eps: tl.rms_norm_eps,
            rope_theta,
            vocab_size: tl.vocab_size,
            draft_vocab_size,
        })
    }

    /// Return the 0-based tap slot (`0..n_taps`) if target layer `layer_idx` (0-based)
    /// should capture its post-MLP `partial_block + delta` into the DSpark taps buffer.
    /// Matches vLLM `KimiK3Model.forward`: `if (layer_idx + 1) in aux_hidden_state_layers`.
    #[inline]
    pub fn tap_slot_for_target_layer(&self, layer_idx: usize) -> Option<usize> {
        let key = layer_idx + 1;
        self.aux_hidden_state_layer_ids.iter().position(|&id| id == key)
    }

    #[inline]
    pub fn n_taps(&self) -> usize {
        self.aux_hidden_state_layer_ids.len()
    }
}
