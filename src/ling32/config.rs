//! `Ling32Config` — parses and validates `config.json` for `inclusionAI/Ling-3.2-air`
//! (`model_type: "bailing_moe_v3_vl"`, text sub-config `bailing_hybrid`, vision sub-config `qwen3_moe_vit`),
//! covering both the primary ModelOpt MIXED_PRECISION (`timbuksu/Ling-3.2-Air-NVFP4`) and secondary
//! Stock block-128 FP8 (`inclusionAI/Ling-3.2-air`) checkpoints.

use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

/// Detected checkpoint weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    /// Primary target: ModelOpt `MIXED_PRECISION` (`timbuksu/Ling-3.2-Air-NVFP4`) —
    /// MXFP8 (`group_size=32`, E4M3 + UE8M0) dense/KDA/MLA/shared + stacked 3D NVFP4 routed experts + BF16 rest.
    ModelOptMixed,
    /// Secondary target: Stock `inclusionAI/Ling-3.2-air` —
    /// block-128×128 E4M3 FP8 + F32 `weight_scale_inv` + BF16 rest.
    StockFp8B128,
}

impl PackFormat {
    pub fn name(self) -> &'static str {
        match self {
            PackFormat::ModelOptMixed => "modelopt-mx8-nv4",
            PackFormat::StockFp8B128 => "stock-fp8-b128",
        }
    }
}

/// Vision tower configuration (`qwen3_moe_vit` + external 2-layer `linear_proj`).
#[derive(Clone, Debug, PartialEq)]
pub struct Ling32VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub disable_merger_proj: bool,
}

impl Ling32VisionConfig {
    pub fn merged_dim(&self) -> usize {
        if self.disable_merger_proj {
            self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
        } else {
            self.out_hidden_size
        }
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d);
        Ok(Self {
            depth: u("depth", 27),
            hidden_size: u("hidden_size", 1152),
            intermediate_size: u("intermediate_size", 4304),
            num_heads: u("num_heads", 16),
            in_channels: u("in_channels", 3),
            patch_size: u("patch_size", 16),
            spatial_merge_size: u("spatial_merge_size", 2),
            temporal_patch_size: u("temporal_patch_size", 2),
            out_hidden_size: u("out_hidden_size", 4608),
            num_position_embeddings: u("num_position_embeddings", 2304),
            disable_merger_proj: v.get("disable_merger_proj").and_then(|x| x.as_bool()).unwrap_or(true),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Ling32Config {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub first_k_dense_replace: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,

    // Attention geometry (shared 32 heads across KDA & MLA)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub layer_group_size: usize,
    pub short_conv_kernel_size: usize,
    pub no_kda_lora: bool,
    pub kda_safe_gate: bool,
    pub kda_lower_bound: f32,
    pub head_wise_attn_gate: bool,

    // RoPE / M-RoPE
    pub rope_theta: f64,
    pub rope_interleave: bool,
    pub mrope_section: [usize; 3],
    pub rms_norm_eps: f32,

    // MoE geometry
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub moe_router_enable_expert_bias: bool,
    pub norm_topk_prob: bool,
    pub expert_swiglu_limit_list: Vec<f32>,
    pub share_expert_swiglu_limit_list: Vec<f32>,

    // MTP
    pub num_nextn_predict_layers: usize,

    // Special token IDs
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,

    // Vision & quantization
    pub vision: Option<Ling32VisionConfig>,
    pub pack_format: PackFormat,
    pub fp8_block_size: [usize; 2],
}

fn u_req(v: &Value, k: &str) -> Result<usize> {
    v.get(k)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .with_context(|| format!("ling32 config: missing integer `{k}`"))
}
fn u_opt(v: &Value, k: &str, d: usize) -> usize {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
}
fn f_opt(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}
fn b_opt(v: &Value, k: &str, d: bool) -> bool {
    v.get(k).and_then(|x| x.as_bool()).unwrap_or(d)
}
fn f32_vec(v: &Value, k: &str) -> Vec<f32> {
    v.get(k)
        .and_then(|x| x.as_array())
        .map(|a| a.iter().map(|e| e.as_f64().unwrap_or(0.0) as f32).collect())
        .unwrap_or_default()
}

impl Ling32Config {
    /// True when `dir/config.json` identifies the `bailing_moe_v3_vl` / `bailing_hybrid` family.
    pub fn is_ling32_dir(dir: &Path) -> bool {
        let Ok(raw) = std::fs::read(dir.join("config.json")) else { return false };
        let Ok(v) = serde_json::from_slice::<Value>(&raw) else { return false };
        let mt = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        let tmt = v.pointer("/text_config/model_type").and_then(|x| x.as_str()).unwrap_or("");
        mt == "bailing_moe_v3_vl" || mt == "bailing_hybrid" || tmt == "bailing_hybrid"
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let raw = std::fs::read(dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", dir.display()))?;
        let root: Value = serde_json::from_slice(&raw).context("parse ling32 config.json")?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let mt = root.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        let t = root.get("text_config").unwrap_or(root);
        let tmt = t.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        ensure!(
            mt == "bailing_moe_v3_vl" || mt == "bailing_hybrid" || tmt == "bailing_hybrid",
            "ling32 config: unsupported model_type={mt:?} text_config.model_type={tmt:?}"
        );

        let qc = root.get("quantization_config");
        let pack_format = match qc {
            Some(q) => {
                let algo = q.get("quant_algo").and_then(|x| x.as_str()).unwrap_or("");
                let method = q.get("quant_method").and_then(|x| x.as_str()).unwrap_or("");
                if algo == "MIXED_PRECISION" || method == "modelopt" {
                    PackFormat::ModelOptMixed
                } else if method == "fp8" {
                    PackFormat::StockFp8B128
                } else {
                    // Fallback: inspect quantized_layers presence (ModelOpt) vs weight_block_size (stock FP8)
                    if q.get("quantized_layers").is_some() {
                        PackFormat::ModelOptMixed
                    } else {
                        PackFormat::StockFp8B128
                    }
                }
            }
            None => PackFormat::StockFp8B128,
        };

        let fp8_block_size = qc
            .and_then(|q| q.get("weight_block_size"))
            .and_then(|a| a.as_array())
            .filter(|a| a.len() == 2)
            .map(|a| [a[0].as_u64().unwrap_or(128) as usize, a[1].as_u64().unwrap_or(128) as usize])
            .unwrap_or([128, 128]);

        let mrope_src = t.get("mrope_section").or_else(|| root.get("mrope_section"));
        let mrope_section = mrope_src
            .and_then(|a| a.as_array())
            .filter(|a| a.len() == 3)
            .map(|a| [
                a[0].as_u64().unwrap_or(8) as usize,
                a[1].as_u64().unwrap_or(12) as usize,
                a[2].as_u64().unwrap_or(12) as usize,
            ])
            .unwrap_or([8, 12, 12]);

        let eos_token_ids: Vec<u32> = match t.get("eos_token_id").or_else(|| root.get("eos_token_id")) {
            Some(Value::Number(n)) => {
                let id = n.as_u64().unwrap_or(156895) as u32;
                let mut v = vec![id];
                if !v.contains(&156892) { v.push(156892); }
                v
            }
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|y| y as u32)).collect(),
            _ => vec![156895, 156892],
        };

        let vision = root.get("vision_config").map(Ling32VisionConfig::from_json).transpose()?;
        let gated_gran = t.get("gated_attention_proj_granularity_type").and_then(|x| x.as_str());

        let cfg = Self {
            num_hidden_layers: u_req(t, "num_hidden_layers")?,
            hidden_size: u_req(t, "hidden_size")?,
            intermediate_size: u_opt(t, "intermediate_size", 6144),
            moe_intermediate_size: u_opt(t, "moe_intermediate_size", 768),
            moe_shared_expert_intermediate_size: u_opt(t, "moe_shared_expert_intermediate_size", 768),
            first_k_dense_replace: u_opt(t, "first_k_dense_replace", 2),
            vocab_size: u_req(t, "vocab_size")?,
            max_position_embeddings: u_opt(t, "max_position_embeddings", 262_144),

            num_attention_heads: u_opt(t, "num_attention_heads", 32),
            num_key_value_heads: u_opt(t, "num_key_value_heads", 32),
            head_dim: u_opt(t, "head_dim", 128),
            q_lora_rank: t.get("q_lora_rank").and_then(|x| x.as_u64()).map(|x| x as usize),
            kv_lora_rank: u_opt(t, "kv_lora_rank", 512),
            qk_nope_head_dim: u_opt(t, "qk_nope_head_dim", 128),
            qk_rope_head_dim: u_opt(t, "qk_rope_head_dim", 64),
            v_head_dim: u_opt(t, "v_head_dim", 128),
            layer_group_size: u_opt(t, "layer_group_size", 6),
            short_conv_kernel_size: u_opt(t, "short_conv_kernel_size", 4),
            no_kda_lora: b_opt(t, "no_kda_lora", true),
            kda_safe_gate: b_opt(t, "kda_safe_gate", true),
            kda_lower_bound: f_opt(t, "kda_lower_bound", -5.0) as f32,
            head_wise_attn_gate: gated_gran == Some("head_wise"),

            rope_theta: f_opt(t, "rope_theta", 6_000_000.0),
            rope_interleave: b_opt(t, "rope_interleave", true),
            mrope_section,
            rms_norm_eps: f_opt(t, "rms_norm_eps", 1e-6) as f32,

            num_experts: u_opt(t, "num_experts", 512),
            num_experts_per_tok: u_opt(t, "num_experts_per_tok", 8),
            n_group: u_opt(t, "n_group", 8),
            topk_group: u_opt(t, "topk_group", 4),
            routed_scaling_factor: f_opt(t, "routed_scaling_factor", 2.5) as f32,
            moe_router_enable_expert_bias: b_opt(t, "moe_router_enable_expert_bias", true),
            norm_topk_prob: b_opt(t, "norm_topk_prob", true),
            expert_swiglu_limit_list: f32_vec(t, "expert_swiglu_limit_list"),
            share_expert_swiglu_limit_list: f32_vec(t, "share_expert_swiglu_limit_list"),

            num_nextn_predict_layers: u_opt(t, "num_nextn_predict_layers", 1),

            eos_token_ids,
            pad_token_id: u_opt(t, "pad_token_id", 156892) as u32,
            image_token_id: root.get("image_token_id").or_else(|| t.get("image_patch_token")).and_then(|x| x.as_u64()).unwrap_or(157157) as u32,
            video_token_id: root.get("video_token_id").or_else(|| t.get("video_patch_token")).and_then(|x| x.as_u64()).unwrap_or(156909) as u32,
            vision_start_token_id: root.get("vision_start_token_id").or_else(|| t.get("image_start_token")).and_then(|x| x.as_u64()).unwrap_or(157158) as u32,
            vision_end_token_id: root.get("vision_end_token_id").and_then(|x| x.as_u64()).unwrap_or(157159) as u32,

            vision,
            pack_format,
            fp8_block_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_hidden_layers > 0, "num_hidden_layers == 0");
        ensure!(self.hidden_size % 64 == 0, "hidden_size {} not multiple of 64", self.hidden_size);
        ensure!(self.moe_intermediate_size % 64 == 0, "moe_intermediate_size {} not multiple of 64", self.moe_intermediate_size);
        ensure!(self.layer_group_size >= 1, "layer_group_size == 0");
        ensure!(self.num_experts % self.n_group == 0, "num_experts {} not divisible by n_group {}", self.num_experts, self.n_group);
        ensure!(self.qk_rope_head_dim == 64, "expected qk_rope_head_dim == 64 (got {})", self.qk_rope_head_dim);
        ensure!(
            self.mrope_section.iter().sum::<usize>() * 2 == self.qk_rope_head_dim,
            "mrope_section {:?} sum*2 != qk_rope_head_dim {}",
            self.mrope_section, self.qk_rope_head_dim
        );
        ensure!(self.short_conv_kernel_size == 4, "expected short_conv_kernel_size == 4");
        ensure!(self.no_kda_lora, "only no_kda_lora=true (Ling-3.2-air) is supported");
        ensure!(self.q_lora_rank.is_none(), "only q_lora_rank=null (Ling-3.2-air) is supported");
        Ok(())
    }

    /// True if layer `l` (0..num_hidden_layers) is Gated MLA; false if KDA.
    /// Layer 42 (MTP) is always Gated MLA.
    pub fn is_mla_layer(&self, l: usize) -> bool {
        if l >= self.num_hidden_layers {
            return true; // MTP NextN layer is Gated MLA
        }
        (l + 1) % self.layer_group_size == 0
    }

    /// True if layer `l` uses sparse MoE (layers >= first_k_dense_replace, incl. MTP).
    pub fn is_moe_layer(&self, l: usize) -> bool {
        l >= self.first_k_dense_replace
    }

    /// Number of KDA layers in the trunk.
    pub fn num_kda_layers(&self) -> usize {
        (0..self.num_hidden_layers).filter(|&l| !self.is_mla_layer(l)).count()
    }

    /// Number of MLA layers in the trunk.
    pub fn num_mla_layers(&self) -> usize {
        (0..self.num_hidden_layers).filter(|&l| self.is_mla_layer(l)).count()
    }

    /// Index within the KDA layer table [0..num_kda_layers) if layer `l` is KDA.
    pub fn kda_slot(&self, l: usize) -> Option<usize> {
        if self.is_mla_layer(l) { return None; }
        Some((0..l).filter(|&i| !self.is_mla_layer(i)).count())
    }

    /// Index within the MLA layer table [0..num_mla_layers) if trunk layer `l` is MLA.
    pub fn mla_slot(&self, l: usize) -> Option<usize> {
        if l >= self.num_hidden_layers || !self.is_mla_layer(l) { return None; }
        Some((0..l).filter(|&i| self.is_mla_layer(i)).count())
    }

    pub fn qk_head_dim(&self) -> usize { self.qk_nope_head_dim + self.qk_rope_head_dim }

    pub fn expert_swiglu_limit(&self, l: usize) -> f32 {
        self.expert_swiglu_limit_list.get(l).copied().unwrap_or(0.0)
    }

    pub fn shared_swiglu_limit(&self, l: usize) -> f32 {
        self.share_expert_swiglu_limit_list.get(l).copied().unwrap_or(0.0)
    }

    /// Canonical Ling-3.2-air config (42 layers: 35 KDA + 7 MLA, 512 experts top-8, 256K ctx).
    pub fn stock_ling32_air(pack_format: PackFormat) -> Self {
        let mut expert_lim = vec![0.0f32; 42];
        for l in 35..42 { expert_lim[l] = 4.0; }
        let mut shared_lim = vec![0.0f32; 42];
        for l in 34..40 { shared_lim[l] = 5.0; }
        for l in 40..42 { shared_lim[l] = 7.0; }
        Self {
            num_hidden_layers: 42,
            hidden_size: 2560,
            intermediate_size: 6144,
            moe_intermediate_size: 768,
            moe_shared_expert_intermediate_size: 768,
            first_k_dense_replace: 2,
            vocab_size: 157_184,
            max_position_embeddings: 262_144,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            head_dim: 128,
            q_lora_rank: None,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            layer_group_size: 6,
            short_conv_kernel_size: 4,
            no_kda_lora: true,
            kda_safe_gate: true,
            kda_lower_bound: -5.0,
            head_wise_attn_gate: true,
            rope_theta: 6_000_000.0,
            rope_interleave: true,
            mrope_section: [8, 12, 12],
            rms_norm_eps: 1e-6,
            num_experts: 512,
            num_experts_per_tok: 8,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            moe_router_enable_expert_bias: true,
            norm_topk_prob: true,
            expert_swiglu_limit_list: expert_lim,
            share_expert_swiglu_limit_list: shared_lim,
            num_nextn_predict_layers: 1,
            eos_token_ids: vec![156895, 156892],
            pad_token_id: 156892,
            image_token_id: 157157,
            video_token_id: 156909,
            vision_start_token_id: 157158,
            vision_end_token_id: 157159,
            vision: Some(Ling32VisionConfig {
                depth: 27,
                hidden_size: 1152,
                intermediate_size: 4304,
                num_heads: 16,
                in_channels: 3,
                patch_size: 16,
                spatial_merge_size: 2,
                temporal_patch_size: 2,
                out_hidden_size: 4608,
                num_position_embeddings: 2304,
                disable_merger_proj: true,
            }),
            pack_format,
            fp8_block_size: [128, 128],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_and_timbuksu_config_parse() {
        let stock = serde_json::json!({
            "model_type": "bailing_moe_v3_vl",
            "image_token_id": 157157,
            "vision_start_token_id": 157158,
            "vision_end_token_id": 157159,
            "text_config": {
                "model_type": "bailing_hybrid",
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "intermediate_size": 6144,
                "moe_intermediate_size": 768,
                "moe_shared_expert_intermediate_size": 768,
                "first_k_dense_replace": 2,
                "vocab_size": 157184,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "num_experts": 512,
                "num_experts_per_tok": 8,
                "n_group": 8,
                "topk_group": 4,
                "layer_group_size": 6,
                "mrope_section": [8, 12, 12],
                "gated_attention_proj_granularity_type": "head_wise",
                "no_kda_lora": true,
                "kda_safe_gate": true,
                "kda_lower_bound": -5.0,
                "num_nextn_predict_layers": 1
            },
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "weight_block_size": [128, 128]
            }
        });
        let c = Ling32Config::from_json(&stock).unwrap();
        assert_eq!(c.pack_format, PackFormat::StockFp8B128);
        assert_eq!(c.num_kda_layers(), 35);
        assert_eq!(c.num_mla_layers(), 7);
        assert!(c.is_mla_layer(5) && c.is_mla_layer(41) && c.is_mla_layer(42));
        assert!(!c.is_mla_layer(0) && !c.is_mla_layer(40));
        assert!(!c.is_moe_layer(0) && !c.is_moe_layer(1) && c.is_moe_layer(2));

        let mut tim = stock.clone();
        tim["quantization_config"] = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {}
        });
        let ct = Ling32Config::from_json(&tim).unwrap();
        assert_eq!(ct.pack_format, PackFormat::ModelOptMixed);
    }
}
