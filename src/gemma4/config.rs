//! `gemma4::config` — architecture and quantization configuration parsed from `config.json`
//! (plus optional `quantization_config.json` and `generation_config.json`).
//!
//! Covers `Gemma-4-31B-it` (dense, 60L, 50 sliding + 10 global, 550M ViT) and carries the
//! MoE fields (`enable_moe_block`, `num_experts`, `top_k_experts`, `moe_intermediate_size`)
//! needed for `Gemma-4-26B-A4B-it` without requiring config refactoring later.

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

/// Per-layer attention type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerType {
    Sliding,
    Full,
}

/// RoPE configuration for a given attention type (sliding or full).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    pub theta: f64,
    /// Fraction of `head_dim` rotated (`1.0` for full RoPE, `0.25` for Gemma 4 proportional RoPE).
    pub partial_rotary_factor: f64,
    pub proportional: bool,
}

impl RopeParams {
    /// Number of rotary channels (`rotary_dim <= head_dim`, even).
    #[inline]
    pub fn rotary_dim(self, head_dim: usize) -> usize {
        let d = ((head_dim as f64) * self.partial_rotary_factor).round() as usize;
        (d.min(head_dim)) & !1
    }
}

/// Text backbone configuration (`text_config` in multimodal packs, or top-level in text-only packs).
#[derive(Clone, Debug)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: Option<f32>,
    pub attention_k_eq_v: bool,
    pub tie_word_embeddings: bool,
    pub num_kv_shared_layers: usize,
    pub hidden_size_per_layer_input: usize,
    pub bidirectional_vision_attn: bool,
    pub layer_types: Vec<LayerType>,
    pub sliding_rope: RopeParams,
    pub full_rope: RopeParams,
    // MoE fields (false/0 on 31B dense; populated on 26B-A4B MoE)
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    // Token IDs
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

impl TextConfig {
    #[inline]
    pub fn layer_type(&self, layer: usize) -> LayerType {
        self.layer_types[layer]
    }

    #[inline]
    pub fn is_global(&self, layer: usize) -> bool {
        self.layer_types[layer] == LayerType::Full
    }

    #[inline]
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        if self.is_global(layer) { self.global_head_dim } else { self.head_dim }
    }

    #[inline]
    pub fn layer_kv_heads(&self, layer: usize) -> usize {
        if self.is_global(layer) { self.num_global_key_value_heads } else { self.num_key_value_heads }
    }

    #[inline]
    pub fn layer_has_v_proj(&self, layer: usize) -> bool {
        !(self.is_global(layer) && self.attention_k_eq_v)
    }

    #[inline]
    pub fn layer_rope(&self, layer: usize) -> RopeParams {
        if self.is_global(layer) { self.full_rope } else { self.sliding_rope }
    }

    pub fn num_sliding_layers(&self) -> usize {
        self.layer_types.iter().filter(|&&t| t == LayerType::Sliding).count()
    }

    pub fn num_full_layers(&self) -> usize {
        self.layer_types.iter().filter(|&&t| t == LayerType::Full).count()
    }

    /// Dense index within the sliding (0..num_sliding) or global (0..num_full) KV pool.
    pub fn kv_pool_index(&self, layer: usize) -> usize {
        let want = self.layer_types[layer];
        self.layer_types[..layer].iter().filter(|&&t| t == want).count()
    }

    /// Input embedding scale (`sqrt(hidden_size)`).
    #[inline]
    pub fn embed_scale(&self) -> f32 {
        (self.hidden_size as f32).sqrt()
    }
}

/// Vision tower configuration (`vision_config` — 550M ViT on 31B & 26B-A4B).
#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub default_output_length: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub standardize: bool,
    pub use_clipped_linears: bool,
}

impl VisionConfig {
    /// Image height and width must be multiples of `patch_size * pooling_kernel_size` (16 * 3 = 48).
    #[inline]
    pub const fn grid_multiple(&self) -> usize {
        self.patch_size * self.pooling_kernel_size
    }
}

/// Quantization summary from `config.json` / `quantization_config.json`.
#[derive(Clone, Debug, Default)]
pub struct QuantConfig {
    pub quant_method: String,
    pub codebook: String,
    pub version: String,
    pub bits: Option<f64>,
    pub head_bits: Option<usize>,
    pub vision_bits: Option<usize>,
}

impl QuantConfig {
    pub fn is_exl3(&self) -> bool {
        self.quant_method.eq_ignore_ascii_case("exl3")
    }
    pub fn is_nvfp4(&self) -> bool {
        self.quant_method.eq_ignore_ascii_case("nvfp4")
            || self.quant_method.eq_ignore_ascii_case("modelopt")
            || self.quant_method.eq_ignore_ascii_case("compressed-tensors")
    }
}

/// Top-level Gemma 4 configuration.
#[derive(Clone, Debug)]
pub struct Gemma4Config {
    pub model_type: String,
    pub text: TextConfig,
    pub vision: Option<VisionConfig>,
    pub quant: Option<QuantConfig>,
    pub top_tie_word_embeddings: bool,
    pub boi_token_id: u32,
    pub image_token_id: u32,
    pub eoi_token_id: u32,
    pub vision_soft_tokens_per_image: usize,
}

impl Gemma4Config {
    /// Fast detection of a Gemma 4 pack directory (checked BEFORE `is_exl3_pack` in `cli/serve.rs`).
    pub fn is_gemma4_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        let Ok(txt) = std::fs::read_to_string(&p) else { return false };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else { return false };
        is_gemma4_value(&v)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let v: Value = serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?;
        let qc_file = std::fs::read_to_string(dir.join("quantization_config.json"))
            .or_else(|_| std::fs::read_to_string(dir.join("hf_quant_config.json")))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok());
        let gen_file = std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok());
        Self::from_json(&v, qc_file.as_ref(), gen_file.as_ref())
    }

    pub fn from_json(v: &Value, qc_file: Option<&Value>, gen_file: Option<&Value>) -> Result<Self> {
        ensure!(is_gemma4_value(v), "config.json is not a Gemma 4 model (model_type={:?})", v.get("model_type"));
        let model_type = v.get("model_type").and_then(Value::as_str).unwrap_or("gemma4").to_string();
        let tc = v.get("text_config").filter(|x| x.is_object()).unwrap_or(v);

        let u = |obj: &Value, k: &str| -> Result<usize> {
            obj.get(k).and_then(Value::as_u64).map(|x| x as usize)
                .with_context(|| format!("gemma4 config: missing integer '{k}'"))
        };
        let u_opt = |obj: &Value, k: &str, d: usize| -> usize {
            obj.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d)
        };

        let hidden_size = u(tc, "hidden_size")?;
        let intermediate_size = u(tc, "intermediate_size")?;
        let num_hidden_layers = u(tc, "num_hidden_layers")?;
        let num_attention_heads = u(tc, "num_attention_heads")?;
        let num_key_value_heads = u(tc, "num_key_value_heads")?;
        let num_global_key_value_heads = u_opt(tc, "num_global_key_value_heads", num_key_value_heads);
        let head_dim = u(tc, "head_dim")?;
        let global_head_dim = u_opt(tc, "global_head_dim", head_dim);
        let vocab_size = u(tc, "vocab_size")?;
        let max_position_embeddings = u_opt(tc, "max_position_embeddings", 262_144);
        let sliding_window = u_opt(tc, "sliding_window", 1024);
        let rms_norm_eps = tc.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
        let final_logit_softcapping = tc.get("final_logit_softcapping").and_then(Value::as_f64).map(|x| x as f32);
        let attention_k_eq_v = tc.get("attention_k_eq_v").and_then(Value::as_bool).unwrap_or(false);
        let tie_word_embeddings = tc.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(true);
        let top_tie_word_embeddings = v.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(tie_word_embeddings);
        let num_kv_shared_layers = u_opt(tc, "num_kv_shared_layers", 0);
        let hidden_size_per_layer_input = u_opt(tc, "hidden_size_per_layer_input", 0);
        let bidirectional_vision_attn = matches!(
            tc.get("use_bidirectional_attention").and_then(Value::as_str),
            Some("vision" | "all")
        ) || tc.get("use_bidirectional_attention").and_then(Value::as_bool).unwrap_or(false);

        let layer_types = parse_layer_types(tc, num_hidden_layers)?;
        let (sliding_rope, full_rope) = parse_rope_params(tc);

        let enable_moe_block = tc.get("enable_moe_block").and_then(Value::as_bool).unwrap_or(false);
        let num_experts = u_opt(tc, "num_experts", 0);
        let top_k_experts = u_opt(tc, "top_k_experts", 0);
        let moe_intermediate_size = tc.get("moe_intermediate_size")
            .or_else(|| tc.get("expert_intermediate_size"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);

        let bos_token_id = tc.get("bos_token_id").and_then(Value::as_u64).unwrap_or(2) as u32;
        let pad_token_id = tc.get("pad_token_id").and_then(Value::as_u64).unwrap_or(0) as u32;
        // Union of eos_token_id from generation_config, top-level config, and text_config (AGENTS §3).
        let mut eos_token_ids = Vec::new();
        for src in [gen_file, Some(v), Some(tc)] {
            if let Some(obj) = src {
                collect_eos(obj.get("eos_token_id"), &mut eos_token_ids);
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.extend_from_slice(&[1, 106]);
        }

        ensure!(num_attention_heads % num_key_value_heads == 0,
                "gemma4 config: Q heads {num_attention_heads} not divisible by sliding KV heads {num_key_value_heads}");
        ensure!(num_attention_heads % num_global_key_value_heads == 0,
                "gemma4 config: Q heads {num_attention_heads} not divisible by global KV heads {num_global_key_value_heads}");

        let text = TextConfig {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            rms_norm_eps,
            final_logit_softcapping,
            attention_k_eq_v,
            tie_word_embeddings,
            num_kv_shared_layers,
            hidden_size_per_layer_input,
            bidirectional_vision_attn,
            layer_types,
            sliding_rope,
            full_rope,
            enable_moe_block,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
            bos_token_id,
            pad_token_id,
            eos_token_ids,
        };

        let vision = v.get("vision_config").filter(|x| x.is_object()).map(parse_vision_config).transpose()?;
        let quant = qc_file.or_else(|| v.get("quantization_config")).filter(|x| x.is_object()).map(parse_quant_config);

        let boi_token_id = v.get("boi_token_id").and_then(Value::as_u64).unwrap_or(255_999) as u32;
        let image_token_id = v.get("image_token_id").and_then(Value::as_u64).unwrap_or(258_880) as u32;
        let eoi_token_id = v.get("eoi_token_id").and_then(Value::as_u64).unwrap_or(258_882) as u32;
        let vision_soft_tokens_per_image = v.get("vision_soft_tokens_per_image")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(280);

        Ok(Self {
            model_type,
            text,
            vision,
            quant,
            top_tie_word_embeddings,
            boi_token_id,
            image_token_id,
            eoi_token_id,
            vision_soft_tokens_per_image,
        })
    }

    pub fn summary(&self) -> String {
        let t = &self.text;
        let kind = if t.enable_moe_block {
            format!("MoE {}E top-{} (moe_I={})", t.num_experts, t.top_k_experts, t.moe_intermediate_size)
        } else {
            format!("dense (I={})", t.intermediate_size)
        };
        let q = match &self.quant {
            Some(qc) if qc.is_exl3() => format!(
                "EXL3 {} bpw (codebook={}, head={}b, vision={}b)",
                qc.bits.map_or("?".into(), |b| format!("{b:.2}")),
                qc.codebook,
                qc.head_bits.map_or("?".into(), |b| b.to_string()),
                qc.vision_bits.map_or("bf16".into(), |b| b.to_string()),
            ),
            Some(qc) if qc.is_nvfp4() => {
                if qc.codebook.is_empty() {
                    format!("NVFP4 ({})", qc.quant_method)
                } else {
                    format!("NVFP4 ({}, {})", qc.quant_method, qc.codebook)
                }
            }
            Some(qc) if !qc.quant_method.is_empty() => qc.quant_method.clone(),
            _ => "bf16".into(),
        };
        let vis = match &self.vision {
            Some(v) => format!(", ViT {}L H={} p={} pool={}×{}", v.num_hidden_layers, v.hidden_size, v.patch_size, v.pooling_kernel_size, v.pooling_kernel_size),
            None => String::new(),
        };
        format!(
            "gemma4 {kind}, {}L ({} sliding HD={} KV={} + {} global HD={} KV={} k_eq_v={}), H={}, V={}, ctx={}, {q}{vis}",
            t.num_hidden_layers, t.num_sliding_layers(), t.head_dim, t.num_key_value_heads,
            t.num_full_layers(), t.global_head_dim, t.num_global_key_value_heads, t.attention_k_eq_v,
            t.hidden_size, t.vocab_size, t.max_position_embeddings,
        )
    }
}

pub fn is_gemma4_value(v: &Value) -> bool {
    if let Some(mt) = v.get("model_type").and_then(Value::as_str) {
        if matches!(mt, "gemma4" | "gemma4_text") {
            return true;
        }
    }
    if let Some(archs) = v.get("architectures").and_then(Value::as_array) {
        if archs.iter().any(|a| matches!(a.as_str(), Some("Gemma4ForConditionalGeneration" | "Gemma4ForCausalLM"))) {
            return true;
        }
    }
    false
}

fn collect_eos(v: Option<&Value>, out: &mut Vec<u32>) {
    let Some(v) = v else { return };
    if let Some(n) = v.as_u64() {
        let id = n as u32;
        if !out.contains(&id) { out.push(id); }
    } else if let Some(arr) = v.as_array() {
        for x in arr {
            if let Some(n) = x.as_u64() {
                let id = n as u32;
                if !out.contains(&id) { out.push(id); }
            }
        }
    }
}

fn parse_layer_types(tc: &Value, n_layers: usize) -> Result<Vec<LayerType>> {
    if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
        ensure!(arr.len() == n_layers, "gemma4 config: layer_types len {} != num_hidden_layers {}", arr.len(), n_layers);
        arr.iter().enumerate().map(|(i, x)| match x.as_str() {
            Some("sliding_attention") => Ok(LayerType::Sliding),
            Some("full_attention") => Ok(LayerType::Full),
            other => bail!("gemma4 config: layer_types[{i}] = {other:?}"),
        }).collect()
    } else {
        // Default 5:1 Gemma 4 schedule (every 6th layer is full global attention)
        Ok((0..n_layers).map(|i| if (i + 1) % 6 == 0 { LayerType::Full } else { LayerType::Sliding }).collect())
    }
}

fn parse_rope_params(tc: &Value) -> (RopeParams, RopeParams) {
    let default_sliding = RopeParams { theta: 10_000.0, partial_rotary_factor: 1.0, proportional: false };
    let default_full = RopeParams { theta: 1_000_000.0, partial_rotary_factor: 0.25, proportional: true };
    let Some(rp) = tc.get("rope_parameters").and_then(Value::as_object) else {
        return (default_sliding, default_full);
    };
    let read = |key: &str, def: RopeParams| -> RopeParams {
        let Some(sub) = rp.get(key).and_then(Value::as_object) else { return def };
        let theta = sub.get("rope_theta").and_then(Value::as_f64).unwrap_or(def.theta);
        let partial = sub.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(def.partial_rotary_factor);
        let prop = matches!(sub.get("rope_type").and_then(Value::as_str), Some("proportional"));
        RopeParams { theta, partial_rotary_factor: partial, proportional: prop }
    };
    (read("sliding_attention", default_sliding), read("full_attention", default_full))
}

fn parse_vision_config(vc: &Value) -> Result<VisionConfig> {
    let u = |k: &str, d: usize| vc.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
    let rope_theta = vc.pointer("/rope_parameters/rope_theta").and_then(Value::as_f64).unwrap_or(100.0);
    Ok(VisionConfig {
        hidden_size: u("hidden_size", 1152),
        intermediate_size: u("intermediate_size", 4304),
        num_hidden_layers: u("num_hidden_layers", 27),
        num_attention_heads: u("num_attention_heads", 16),
        num_key_value_heads: u("num_key_value_heads", 16),
        head_dim: u("head_dim", 72),
        patch_size: u("patch_size", 16),
        pooling_kernel_size: u("pooling_kernel_size", 3),
        position_embedding_size: u("position_embedding_size", 10240),
        default_output_length: u("default_output_length", 280),
        rms_norm_eps: vc.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
        rope_theta,
        standardize: vc.get("standardize").and_then(Value::as_bool).unwrap_or(true),
        use_clipped_linears: vc.get("use_clipped_linears").and_then(Value::as_bool).unwrap_or(false),
    })
}

fn parse_quant_config(qc: &Value) -> QuantConfig {
    let mut quant_method = qc.get("quant_method").and_then(Value::as_str).unwrap_or("").to_string();
    let mut codebook = qc.get("codebook").and_then(Value::as_str).unwrap_or("").to_string();
    // Handle NVIDIA ModelOpt `hf_quant_config.json` (`producer.name = "modelopt"`, `quantization.quant_algo = "NVFP4"`)
    if quant_method.is_empty() {
        if let Some(prod) = qc.pointer("/producer/name").and_then(Value::as_str) {
            quant_method = prod.to_string();
        } else if let Some(fmt) = qc.get("format").and_then(Value::as_str) {
            if fmt.contains("nvfp4") {
                quant_method = "compressed-tensors".to_string();
            }
        }
    }
    if codebook.is_empty() {
        if let Some(algo) = qc.pointer("/quantization/quant_algo").and_then(Value::as_str) {
            codebook = algo.to_string();
        } else if let Some(fmt) = qc.get("format").and_then(Value::as_str) {
            codebook = fmt.to_string();
        }
    }
    QuantConfig {
        quant_method,
        codebook,
        version: qc.get("version").and_then(Value::as_str).unwrap_or("").to_string(),
        bits: qc.get("bits").and_then(Value::as_f64),
        head_bits: qc.get("head_bits").and_then(Value::as_u64).map(|x| x as usize),
        vision_bits: qc.get("vision_bits").and_then(Value::as_u64).map(|x| x as usize),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_31b_json() -> Value {
        let mut lt = Vec::new();
        for i in 0..60 {
            lt.push(if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" });
        }
        serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "tie_word_embeddings": false,
            "eos_token_id": [1, 106],
            "boi_token_id": 255999,
            "image_token_id": 258880,
            "eoi_token_id": 258882,
            "vision_soft_tokens_per_image": 280,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 5376,
                "intermediate_size": 21504,
                "num_hidden_layers": 60,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "vocab_size": 262144,
                "max_position_embeddings": 262144,
                "sliding_window": 1024,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "attention_k_eq_v": true,
                "tie_word_embeddings": true,
                "use_bidirectional_attention": "vision",
                "layer_types": lt,
                "rope_parameters": {
                    "full_attention": { "partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional" },
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
                }
            },
            "vision_config": {
                "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
                "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 72,
                "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240,
                "standardize": true, "rope_parameters": { "rope_theta": 100.0, "rope_type": "default" }
            },
            "quantization_config": {
                "quant_method": "exl3", "version": "1.6.6", "bits": 4.0,
                "head_bits": 5, "vision_bits": 6, "codebook": "mul1"
            }
        })
    }

    #[test]
    fn parses_gemma4_31b_exl3_sc_config_exact() {
        let gen = serde_json::json!({"eos_token_id": [1, 106, 50]});
        let cfg = Gemma4Config::from_json(&sample_31b_json(), None, Some(&gen)).unwrap();
        assert_eq!(cfg.text.hidden_size, 5376);
        assert_eq!(cfg.text.intermediate_size, 21504);
        assert_eq!(cfg.text.num_sliding_layers(), 50);
        assert_eq!(cfg.text.num_full_layers(), 10);
        assert!(cfg.text.is_global(5));
        assert!(!cfg.text.is_global(4));
        assert!(!cfg.text.layer_has_v_proj(5));
        assert!(cfg.text.layer_has_v_proj(4));
        assert_eq!(cfg.text.layer_head_dim(5), 512);
        assert_eq!(cfg.text.layer_head_dim(4), 256);
        assert_eq!(cfg.text.layer_kv_heads(5), 4);
        assert_eq!(cfg.text.layer_kv_heads(4), 16);
        assert_eq!(cfg.text.full_rope.rotary_dim(512), 128);
        assert_eq!(cfg.text.sliding_rope.rotary_dim(256), 256);
        assert_eq!(cfg.text.kv_pool_index(5), 0);
        assert_eq!(cfg.text.kv_pool_index(11), 1);
        assert_eq!(cfg.text.kv_pool_index(6), 5);
        assert_eq!(cfg.text.eos_token_ids, vec![1, 106, 50]);
        assert!(cfg.text.bidirectional_vision_attn);
        assert_eq!(cfg.vision.as_ref().unwrap().grid_multiple(), 48);
        assert!(cfg.quant.as_ref().unwrap().is_exl3());
    }
}
