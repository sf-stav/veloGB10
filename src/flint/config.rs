//! Configuration parser and validation for `FlintForCausalLM` (`model_type: "flint"`).

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PackFormat {
    /// `RecursiveSI/flint-v1.1-nvfp4` (`quant_method: "modelopt"`, `quant_algo: "W4A16_NVFP4"`).
    ModelOptNvfp4,
    /// `RecursiveSI/flint-v1.1` (lossless stock BF16 checkpoint, served as 0-ULP `bf12` or raw `bf16`).
    StockBf16,
    /// `Flint-v1.1-Asym-TFQ5-3.0bpw` (`PWV5` v5 + `TFP5` v5 3-matrix SwiGLU `2.5/3.0/3.5 bpw` MoE + lossless `BF16` non-MoE).
    AsymTfq5,
}

impl PackFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelOptNvfp4 => "modelopt-w4a16-nvfp4",
            Self::StockBf16 => "stock-bf16-lossless",
            Self::AsymTfq5 => "asym-tfq5-3.0bpw",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerAttnKind {
    Full,
    Sliding,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlintConfig {
    pub pack_format: PackFormat,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub use_sliding_window: bool,
    pub layer_attn: Vec<LayerAttnKind>,
    pub no_rope_layers: BTreeSet<usize>,
    pub mlp_only_layers: BTreeSet<usize>,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub learnable_sinks: bool,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

pub fn is_flint_value(v: &Value) -> bool {
    if v.get("model_type").and_then(Value::as_str) == Some("flint") {
        return true;
    }
    if let Some(archs) = v.get("architectures").and_then(Value::as_array) {
        if archs.iter().any(|a| a.as_str() == Some("FlintForCausalLM")) {
            return true;
        }
    }
    false
}

fn collect_eos_ids(v: Option<&Value>, set: &mut BTreeSet<u32>) {
    let Some(e) = v else { return };
    if let Some(n) = e.as_u64() {
        set.insert(n as u32);
    } else if let Some(arr) = e.as_array() {
        for x in arr {
            if let Some(n) = x.as_u64() {
                set.insert(n as u32);
            }
        }
    }
}

impl FlintConfig {
    pub fn is_flint_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        let Ok(raw) = std::fs::read_to_string(p) else { return false };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else { return false };
        is_flint_value(&v)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_p = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_p)
            .with_context(|| format!("read {}", cfg_p.display()))?;
        let v: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", cfg_p.display()))?;
        let gen_v: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let tok_v: Option<Value> = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let hfq_v: Option<Value> = std::fs::read_to_string(dir.join("hf_quant_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let mut cfg = Self::from_values(&v, gen_v.as_ref(), tok_v.as_ref(), hfq_v.as_ref())?;
        if crate::flint::tfq5::is_asym_tfq5_dir(dir) {
            cfg.pack_format = PackFormat::AsymTfq5;
        }
        Ok(cfg)
    }

    pub fn from_values(
        v: &Value,
        gen_v: Option<&Value>,
        tok_v: Option<&Value>,
        hfq_v: Option<&Value>,
    ) -> Result<Self> {
        ensure!(
            is_flint_value(v),
            "config.json is not a Flint model (model_type={:?})",
            v.get("model_type")
        );
        let u = |k: &str, def: usize| -> usize {
            v.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(def)
        };
        let b = |k: &str, def: bool| -> bool {
            v.get(k).and_then(Value::as_bool).unwrap_or(def)
        };

        let vocab_size = u("vocab_size", 150_144);
        let hidden_size = u("hidden_size", 2048);
        let intermediate_size = u("intermediate_size", 6144);
        let num_hidden_layers = u("num_hidden_layers", 49);
        let num_attention_heads = u("num_attention_heads", 32);
        let num_key_value_heads = u("num_key_value_heads", 4);
        let head_dim = u("head_dim", 128);
        let max_position_embeddings = u("max_position_embeddings", 262_144);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta = v
            .pointer("/rope_parameters/rope_theta")
            .or_else(|| v.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0);

        let use_sliding_window = b("use_sliding_window", true);
        let sliding_window = if use_sliding_window {
            u("sliding_window", 513)
        } else {
            0
        };

        let mut layer_attn = Vec::with_capacity(num_hidden_layers);
        if let Some(arr) = v.get("layer_types").and_then(Value::as_array) {
            ensure!(
                arr.len() == num_hidden_layers,
                "layer_types len {} != num_hidden_layers {}",
                arr.len(),
                num_hidden_layers
            );
            for (i, it) in arr.iter().enumerate() {
                match it.as_str() {
                    Some("sliding_attention") if use_sliding_window && sliding_window > 0 => {
                        layer_attn.push(LayerAttnKind::Sliding);
                    }
                    Some("full_attention") | Some("sliding_attention") => {
                        layer_attn.push(LayerAttnKind::Full);
                    }
                    other => bail!("layer_types[{i}] unsupported value {other:?}"),
                }
            }
        } else {
            layer_attn.resize(num_hidden_layers, LayerAttnKind::Full);
        }

        let mut no_rope_layers = BTreeSet::new();
        if let Some(arr) = v.get("no_rope_layer_indices").and_then(Value::as_array) {
            for x in arr {
                if let Some(idx) = x.as_u64() {
                    no_rope_layers.insert(idx as usize);
                }
            }
        }

        let mut mlp_only_layers = BTreeSet::new();
        if let Some(arr) = v.get("mlp_only_layers").and_then(Value::as_array) {
            for x in arr {
                if let Some(idx) = x.as_u64() {
                    mlp_only_layers.insert(idx as usize);
                }
            }
        }

        let moe_intermediate_size = u("moe_intermediate_size", 512);
        let shared_expert_intermediate_size = u("shared_expert_intermediate_size", 1024);
        let num_experts = u("num_experts", u("num_local_experts", 256));
        let num_experts_per_tok = u("num_experts_per_tok", 6);
        let norm_topk_prob = b("norm_topk_prob", true);
        let learnable_sinks = v
            .get("softmax_type")
            .and_then(Value::as_str)
            .map_or(true, |s| s == "learnable")
            || b("attention_sink", true);

        let qalgo = v
            .pointer("/quantization_config/quant_algo")
            .or_else(|| hfq_v.and_then(|h| h.pointer("/quantization/quant_algo")))
            .and_then(Value::as_str);
        let qmethod = v
            .pointer("/quantization_config/quant_method")
            .or_else(|| hfq_v.and_then(|h| h.pointer("/quantization/quant_method")))
            .and_then(Value::as_str);
        let pack_format = if matches!(qalgo, Some("W4A16_NVFP4" | "NVFP4"))
            || qmethod == Some("modelopt")
        {
            PackFormat::ModelOptNvfp4
        } else {
            PackFormat::StockBf16
        };

        let bos_token_id = v.get("bos_token_id").and_then(Value::as_u64).unwrap_or(150_000) as u32;
        let pad_token_id = v.get("pad_token_id").and_then(Value::as_u64).unwrap_or(150_001) as u32;

        // AGENTS.md §3: Stop tokens = UNION of generation_config.eos_token_id, tokenizer_config.eos, and config.json.
        let mut eos_set = BTreeSet::new();
        collect_eos_ids(v.get("eos_token_id"), &mut eos_set);
        if let Some(gv) = gen_v {
            collect_eos_ids(gv.get("eos_token_id"), &mut eos_set);
        }
        if let Some(tv) = tok_v {
            if let Some(s) = tv.get("eos_token").and_then(Value::as_str) {
                if let Some(dec) = tv.get("added_tokens_decoder").and_then(Value::as_object) {
                    for (id_s, entry) in dec {
                        if entry.get("content").and_then(Value::as_str) == Some(s) {
                            if let Ok(id) = id_s.parse::<u32>() {
                                eos_set.insert(id);
                            }
                        }
                    }
                }
            }
        }
        if eos_set.is_empty() {
            for id in [150_001u32, 150_003, 150_005, 150_018] {
                eos_set.insert(id);
            }
        }

        ensure!(head_dim == 128, "Flint head_dim must be 128 (got {head_dim})");
        ensure!(
            num_attention_heads % num_key_value_heads == 0,
            "Q heads {num_attention_heads} not divisible by KV heads {num_key_value_heads}"
        );
        ensure!(hidden_size % 128 == 0, "hidden_size {hidden_size} must be a multiple of 128");

        Ok(Self {
            pack_format,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            use_sliding_window,
            layer_attn,
            no_rope_layers,
            mlp_only_layers,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            learnable_sinks,
            bos_token_id,
            pad_token_id,
            eos_token_ids: eos_set.into_iter().collect(),
        })
    }

    #[inline]
    pub fn is_dense_layer(&self, layer: usize) -> bool {
        self.mlp_only_layers.contains(&layer)
    }

    #[inline]
    pub fn is_sliding_layer(&self, layer: usize) -> bool {
        self.layer_attn.get(layer).copied() == Some(LayerAttnKind::Sliding)
    }

    #[inline]
    pub fn skip_rope(&self, layer: usize) -> bool {
        self.no_rope_layers.contains(&layer)
    }

    #[inline]
    pub fn gqa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    pub fn num_full_layers(&self) -> usize {
        self.layer_attn.iter().filter(|&&k| k == LayerAttnKind::Full).count()
    }

    pub fn num_sliding_layers(&self) -> usize {
        self.layer_attn.iter().filter(|&&k| k == LayerAttnKind::Sliding).count()
    }

    pub fn inv_freq_64(&self) -> [f32; 64] {
        let mut out = [0.0f32; 64];
        for (j, slot) in out.iter_mut().enumerate() {
            let exp = (2 * j) as f64 / (self.head_dim as f64);
            *slot = (1.0f64 / self.rope_theta.powf(exp)) as f32;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_flint_v1_1_config_both_formats() {
        let mut layer_types = vec!["sliding_attention"; 49];
        for &l in &[0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48] {
            layer_types[l] = "full_attention";
        }
        let stock = json!({
            "architectures": ["FlintForCausalLM"],
            "model_type": "flint",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 49,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 262144,
            "sliding_window": 513,
            "use_sliding_window": true,
            "layer_types": layer_types,
            "mlp_only_layers": [0, 1],
            "no_rope_layer_indices": [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48],
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 1024,
            "num_experts": 256,
            "num_experts_per_tok": 6,
            "softmax_type": "learnable",
            "vocab_size": 150144,
            "eos_token_id": [150001, 150003, 150005, 150018]
        });
        let cfg = FlintConfig::from_values(&stock, None, None, None).unwrap();
        assert_eq!(cfg.pack_format, PackFormat::StockBf16);
        assert_eq!(cfg.num_full_layers(), 14);
        assert_eq!(cfg.num_sliding_layers(), 35);
        assert!(cfg.is_dense_layer(0) && cfg.is_dense_layer(1) && !cfg.is_dense_layer(2));
        assert!(cfg.skip_rope(0) && cfg.skip_rope(5) && !cfg.skip_rope(2));
        assert_eq!(cfg.eos_token_ids, vec![150001, 150003, 150005, 150018]);

        let mut nvfp4 = stock;
        nvfp4["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4"});
        let cfg4 = FlintConfig::from_values(&nvfp4, None, None, None).unwrap();
        assert_eq!(cfg4.pack_format, PackFormat::ModelOptNvfp4);
    }
}
