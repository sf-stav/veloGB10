//! `kimi31::config` — Typed configuration parser for `moonshotai/Kimi-K3.1-Pro` (`kimi_k31` / `kimi_linear`),
//! including multi-core EXL3 (`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` via `cuteafd-mc.json`),
//! standard ExLlamaV3 `mul1` (`bullix/kimi-k3.1-pro-exl3-1.0bpw`), and native MXFP4 checkpoints.

use crate::exl3::Codebook;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Multi-core view selection for `wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` (`cuteafd-mc.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreView {
    /// Default on MC packs for TP=8 GB10: 6-bit EXL3 MCG core + 2-bit routed experts (~681.4 GiB total / ~85.2 GiB/rank).
    K6Compact,
    /// 8-bit EXL3 MCG core + 2-bit routed experts (~693.9 GiB total / ~86.7 GiB/rank).
    K8Compact,
    /// Source-native BF16 core + 2-bit routed experts (~743.9 GiB total / ~93.0 GiB/rank).
    Original,
}

impl CoreView {
    pub fn as_str(self) -> &'static str {
        match self {
            CoreView::K6Compact => "k6-compact",
            CoreView::K8Compact => "k8-compact",
            CoreView::Original => "original",
        }
    }

    pub fn from_str_opt(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "k6" | "k6-compact" | "auto" => Ok(CoreView::K6Compact),
            "k8" | "k8-compact" => Ok(CoreView::K8Compact),
            "original" | "bf16" => Ok(CoreView::Original),
            other => bail!("unknown --kimi-core-view '{other}' (expected k6-compact, k8-compact, or original)"),
        }
    }

    pub fn config_filename(self) -> &'static str {
        match self {
            CoreView::K6Compact => "config.k6.json",
            CoreView::K8Compact => "config.k8.json",
            CoreView::Original => "config.json",
        }
    }

    pub fn index_filename(self) -> &'static str {
        match self {
            CoreView::K6Compact => "model.k6.safetensors.index.json",
            CoreView::K8Compact => "model.k8.safetensors.index.json",
            CoreView::Original => "model.safetensors.index.json",
        }
    }

    pub fn quant_meta_filename(self) -> &'static str {
        match self {
            CoreView::K6Compact => "quantize_config.k6.json",
            CoreView::K8Compact => "quantize_config.k8.json",
            CoreView::Original => "quantize_config.json",
        }
    }
}

/// Lossless BF12 (`16b -> 12b`, exact 0-ULP, -25% DRAM/VRAM) packing mode for BF16 linear weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KimiBf16PackMode {
    /// Pack eligible BF16 dense projections (`K % 32 == 0, N >= 128, K >= 128`) as lossless 0-ULP `Bf12`.
    Auto,
    /// Force lossless `Bf12` whenever `K % 32 == 0`.
    Bf12,
    /// Keep raw BF16 row-major weights (0-ULP reference / debugging).
    Bf16,
}

impl KimiBf16PackMode {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("bf12") | Some("lossless") => Ok(Self::Bf12),
            Some("bf16") | Some("bfloat16") | Some("off") => Ok(Self::Bf16),
            Some(other) => bail!("unknown --kimi-bf16-pack '{other}' (expected auto, bf12, or bf16)"),
        }
    }

    pub fn from_opts() -> Result<Self> {
        Self::parse(crate::opts::get(crate::opt!("kimi-bf16-pack")).as_deref())
    }

    pub fn from_args(args: &[String]) -> Result<Self> {
        Self::parse(crate::opt_or_arg(args, "--kimi-bf16-pack").as_deref())
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "bf12-auto",
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
        }
    }
}

/// Packing dtype for `lm_head` (`auto` -> lossless 0-ULP `bf12`, saving 25% DRAM on every token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KimiHeadDtype {
    Auto,
    Bf12,
    Bf16,
}

impl KimiHeadDtype {
    pub fn parse(s: Option<&str>) -> Result<Self> {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("bf12") | Some("lossless") => Ok(Self::Bf12),
            Some("bf16") | Some("bfloat16") => Ok(Self::Bf16),
            Some(other) => bail!("unknown --kimi-head-dtype '{other}' (expected auto, bf12, or bf16)"),
        }
    }

    pub fn from_opts() -> Result<Self> {
        Self::parse(crate::opts::get(crate::opt!("kimi-head-dtype")).as_deref())
    }

    pub fn from_args(args: &[String]) -> Result<Self> {
        Self::parse(crate::opt_or_arg(args, "--kimi-head-dtype").as_deref())
    }

    pub fn use_bf12(self) -> bool {
        !matches!(self, Self::Bf16)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "bf12-auto",
            Self::Bf12 => "bf12",
            Self::Bf16 => "bf16",
        }
    }
}

/// Detected checkpoint quantization family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kimi31PackFormat {
    /// Standard ExLlamaV3 trellis (`trellis` + `suh` + `svh` + `mcg`/`mul1`) + retained BF16 tensors.
    Exl3 { codebook: Codebook, multi_core: bool, view: CoreView },
    /// Variable-rate Asymmetric `TFQ5` (`PWV5` + `moe_L{01..92}.tffp5`) + `CHALICE-NVFP4` / Gold `BF16` dense core.
    AsymTfq5,
    /// Native compressed-tensors MXFP4 routed experts + BF16 dense/attention (stock / pruned75).
    Mxfp4,
}

impl Kimi31PackFormat {
    pub fn label(self) -> String {
        match self {
            Kimi31PackFormat::Exl3 { codebook, multi_core, view } => {
                if multi_core {
                    format!("exl3-{}-{}", codebook.as_str(), view.as_str())
                } else {
                    format!("exl3-{}", codebook.as_str())
                }
            }
            Kimi31PackFormat::AsymTfq5 => "asym-tfq5-chalice".into(),
            Kimi31PackFormat::Mxfp4 => "mxfp4-bf16".into(),
        }
    }

    pub fn codebook(self) -> Option<Codebook> {
        match self {
            Kimi31PackFormat::Exl3 { codebook, .. } => Some(codebook),
            Kimi31PackFormat::AsymTfq5 | Kimi31PackFormat::Mxfp4 => None,
        }
    }

    pub fn is_tfq5(self) -> bool {
        matches!(self, Kimi31PackFormat::AsymTfq5)
    }
}

/// MoonViT (`moonvit_v2` / `patchmergerv2`) vision sub-configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct MoonViTConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub qkv_hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub merge_kernel: [usize; 2],
    pub init_pos_h: usize,
    pub init_pos_w: usize,
    pub init_pos_t: usize,
    pub text_hidden_size: usize,
    pub projector_ln_eps: f32,
}

/// Kimi-K3.1 DSA Lightning Indexer configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct DsaConfig {
    /// 0-based layer indices that use DSA/NoPE-MLA (converted from 1-based HF `dsa_layers`).
    pub dsa_layers: HashSet<usize>,
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_num_heads: usize,
    pub index_rope_dim: usize,
    pub index_skip_topk_offset: usize,
}

/// Kimi-K3.1 KDA linear attention configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct KdaConfig {
    /// 0-based layer indices that use KDA (converted from 1-based HF `kda_layers`).
    pub kda_layers: HashSet<usize>,
    pub num_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub gate_lower_bound: f32,
    pub use_full_rank_gate: bool,
}

/// Complete typed configuration for `moonshotai/Kimi-K3.1-Pro`.
#[derive(Clone, Debug)]
pub struct Kimi31Config {
    pub pack_format: Kimi31PackFormat,
    pub config_path: PathBuf,
    pub index_path: PathBuf,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub first_k_dense_replace: usize,
    // SiTU-GLU activation
    pub hidden_act: String,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    // Block Attention Residuals (AttnRes)
    pub attn_res_block_size: usize,
    // Latent MoE
    pub num_experts: usize,
    pub num_experts_per_token: usize,
    pub num_shared_experts: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub latent_moe_use_norm: bool,
    pub moe_renormalize: bool,
    pub routed_scaling_factor: f32,
    // MLA / DSA
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub mla_use_nope: bool,
    pub mla_use_output_gate: bool,
    pub kda: KdaConfig,
    pub dsa: DsaConfig,
    // Special tokens
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub media_placeholder_token_id: u32,
    // Vision
    pub vision: Option<MoonViTConfig>,
}

impl Kimi31Config {
    /// True when `dir/config.json` identifies the `kimi_k31` / `kimi_linear` family.
    pub fn is_kimi31_dir(dir: &Path) -> bool {
        let Ok(txt) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            return false;
        };
        let mt = v.get("model_type").and_then(Value::as_str).unwrap_or("");
        let tmt = v
            .get("text_config")
            .and_then(|t| t.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        mt == "kimi_k31" || tmt == "kimi_linear"
    }

    /// True if this directory is a multi-core (`cuteafd-mc.json`) EXL3 pack.
    pub fn is_multi_core_dir(dir: &Path) -> bool {
        dir.join("cuteafd-mc.json").is_file()
    }

    /// Resolve the best available `CoreView` for a directory (respects requested view when present).
    pub fn resolve_view(dir: &Path, requested: Option<CoreView>) -> CoreView {
        if !Self::is_multi_core_dir(dir) {
            return CoreView::Original;
        }
        if let Some(v) = requested {
            if dir.join(v.index_filename()).is_file() && dir.join(v.config_filename()).is_file() {
                return v;
            }
        }
        // Default preference on GB10 TP=8: k6-compact -> k8-compact -> original
        for cand in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Original] {
            if dir.join(cand.index_filename()).is_file() && dir.join(cand.config_filename()).is_file() {
                return cand;
            }
        }
        CoreView::Original
    }

    /// Load configuration from a model directory (or shard directory containing `config*.json`).
    pub fn load(dir: &Path, requested_view: Option<CoreView>) -> Result<Self> {
        let multi_core = Self::is_multi_core_dir(dir);
        let view = Self::resolve_view(dir, requested_view);
        let config_path = if multi_core && dir.join(view.config_filename()).is_file() {
            dir.join(view.config_filename())
        } else {
            dir.join("config.json")
        };
        let index_path = if multi_core && dir.join(view.index_filename()).is_file() {
            dir.join(view.index_filename())
        } else {
            dir.join("model.safetensors.index.json")
        };

        let raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let root: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", config_path.display()))?;
        Self::from_json(dir, &root, config_path, index_path, multi_core, view)
    }

    pub fn from_json(
        dir: &Path,
        root: &Value,
        config_path: PathBuf,
        index_path: PathBuf,
        multi_core: bool,
        view: CoreView,
    ) -> Result<Self> {
        let mt = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        let t = root.get("text_config").unwrap_or(root);
        let tmt = t.get("model_type").and_then(Value::as_str).unwrap_or("");
        ensure!(
            mt == "kimi_k31" || tmt == "kimi_linear",
            "not a Kimi-K3.1 config (model_type={mt:?}, text.model_type={tmt:?})"
        );

        let pack_format = detect_pack_format(dir, root, t, multi_core, view)?;

        let u = |obj: &Value, k: &str, def: usize| -> usize {
            obj.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(def)
        };
        let f = |obj: &Value, k: &str, def: f32| -> f32 {
            obj.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(def)
        };
        let b = |obj: &Value, k: &str, def: bool| -> bool {
            obj.get(k).and_then(Value::as_bool).unwrap_or(def)
        };

        let num_hidden_layers = u(t, "num_hidden_layers", 93);
        let hidden_size = u(t, "hidden_size", 7168);
        let num_attention_heads = u(t, "num_attention_heads", 96);

        // Parse 1-based HF layer lists into 0-based indices
        let parse_1based = |arr: Option<&Value>| -> HashSet<usize> {
            arr.and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .filter(|&x| x >= 1)
                        .map(|x| (x - 1) as usize)
                        .collect()
                })
                .unwrap_or_default()
        };

        let lac = t.get("linear_attn_config").unwrap_or(&Value::Null);
        let mut kda_layers = parse_1based(lac.get("kda_layers"));
        let dc = t.get("dsa_config").unwrap_or(&Value::Null);
        let mut dsa_layers = parse_1based(dc.get("dsa_layers"));
        if dsa_layers.is_empty() {
            dsa_layers = parse_1based(lac.get("full_attn_layers"));
        }
        if kda_layers.is_empty() && dsa_layers.is_empty() {
            // Canonical 3:1 KDA:DSA fallback (93 layers: DSA at 0-based 3,7,11,...,91,92)
            for l in 0..num_hidden_layers {
                if (l + 1) % 4 == 0 || l + 1 == num_hidden_layers {
                    dsa_layers.insert(l);
                } else {
                    kda_layers.insert(l);
                }
            }
        }

        let kda = KdaConfig {
            kda_layers,
            num_heads: u(lac, "num_heads", num_attention_heads),
            head_dim: u(lac, "head_dim", 128),
            short_conv_kernel_size: u(lac, "short_conv_kernel_size", 4),
            gate_lower_bound: f(lac, "gate_lower_bound", -5.0),
            use_full_rank_gate: b(lac, "use_full_rank_gate", true),
        };

        let dsa = DsaConfig {
            dsa_layers,
            index_topk: u(dc, "index_topk", 2048),
            index_head_dim: u(dc, "index_head_dim", 128),
            index_num_heads: u(dc, "index_num_heads", 32),
            index_rope_dim: u(dc, "index_rope_dim", 0),
            index_skip_topk_offset: u(dc, "index_skip_topk_offset", 1),
        };

        let vision = root.get("vision_config").and_then(|vc| {
            if vc.is_null() {
                return None;
            }
            let mk = vc
                .get("merge_kernel_size")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .map(|a| [a[0].as_u64().unwrap_or(2) as usize, a[1].as_u64().unwrap_or(2) as usize])
                .unwrap_or([2, 2]);
            Some(MoonViTConfig {
                depth: u(vc, "vt_num_hidden_layers", 27),
                hidden_size: u(vc, "vt_hidden_size", 1024),
                qkv_hidden_size: u(vc, "qkv_hidden_size", 1536),
                intermediate_size: u(vc, "vt_intermediate_size", 4096),
                num_heads: u(vc, "vt_num_attention_heads", 12),
                patch_size: u(vc, "patch_size", 14),
                merge_kernel: mk,
                init_pos_h: u(vc, "init_pos_emb_height", 64),
                init_pos_w: u(vc, "init_pos_emb_width", 64),
                init_pos_t: u(vc, "init_pos_emb_time", 4),
                text_hidden_size: u(vc, "text_hidden_size", hidden_size),
                projector_ln_eps: f(vc, "projector_ln_eps", 1e-5),
            })
        });

        let cfg = Self {
            pack_format,
            config_path,
            index_path,
            vocab_size: u(t, "vocab_size", 163_840),
            hidden_size,
            intermediate_size: u(t, "intermediate_size", 33_792),
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: u(t, "num_key_value_heads", num_attention_heads),
            head_dim: u(t, "head_dim", 128),
            rms_norm_eps: f(t, "rms_norm_eps", 1e-5),
            max_position_embeddings: u(t, "max_position_embeddings", 1_048_576),
            first_k_dense_replace: u(t, "first_k_dense_replace", 1),
            hidden_act: t
                .get("hidden_act")
                .and_then(Value::as_str)
                .unwrap_or("situ")
                .to_string(),
            situ_beta: f(t, "activation_situ_beta", 4.0),
            situ_linear_beta: f(t, "activation_situ_linear_beta", 25.0),
            attn_res_block_size: u(t, "attn_res_block_size", 12),
            num_experts: u(t, "num_experts", 896),
            num_experts_per_token: u(t, "num_experts_per_token", 16),
            num_shared_experts: u(t, "num_shared_experts", 2),
            moe_intermediate_size: u(t, "moe_intermediate_size", 3072),
            routed_expert_hidden_size: u(t, "routed_expert_hidden_size", 3584),
            latent_moe_use_norm: b(t, "latent_moe_use_norm", true),
            moe_renormalize: b(t, "moe_renormalize", true),
            routed_scaling_factor: f(t, "routed_scaling_factor", 1.0),
            q_lora_rank: u(t, "q_lora_rank", 1536),
            kv_lora_rank: u(t, "kv_lora_rank", 512),
            qk_nope_head_dim: u(t, "qk_nope_head_dim", 128),
            qk_rope_head_dim: u(t, "qk_rope_head_dim", 64),
            v_head_dim: u(t, "v_head_dim", 128),
            mla_use_nope: b(t, "mla_use_nope", true),
            mla_use_output_gate: b(t, "mla_use_output_gate", true),
            kda,
            dsa,
            bos_token_id: u(root, "bos_token_id", u(t, "bos_token_id", 163_584)) as u32,
            eos_token_id: u(root, "eos_token_id", u(t, "eos_token_id", 163_586)) as u32,
            pad_token_id: u(root, "pad_token_id", u(t, "pad_token_id", 163_839)) as u32,
            media_placeholder_token_id: u(root, "media_placeholder_token_id", 163_605) as u32,
            vision,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_hidden_layers > 0, "num_hidden_layers must be > 0");
        ensure!(self.hidden_size % 128 == 0, "hidden_size {} must be a multiple of 128", self.hidden_size);
        ensure!(self.routed_expert_hidden_size % 128 == 0, "routed_expert_hidden_size must be a multiple of 128");
        ensure!(self.moe_intermediate_size % 128 == 0, "moe_intermediate_size must be a multiple of 128");
        ensure!(self.kv_lora_rank == 512, "only kv_lora_rank=512 supported (got {})", self.kv_lora_rank);
        ensure!(self.qk_nope_head_dim == 128 && self.qk_rope_head_dim == 64 && self.v_head_dim == 128);
        ensure!(self.attn_res_block_size > 0, "attn_res_block_size must be > 0");
        ensure!(
            self.kda.kda_layers.len() + self.dsa.dsa_layers.len() == self.num_hidden_layers,
            "kda ({}) + dsa ({}) != num_hidden_layers ({})",
            self.kda.kda_layers.len(),
            self.dsa.dsa_layers.len(),
            self.num_hidden_layers
        );
        for l in 0..self.num_hidden_layers {
            let is_k = self.kda.kda_layers.contains(&l);
            let is_d = self.dsa.dsa_layers.contains(&l);
            ensure!(is_k ^ is_d, "layer {l} must be exclusively KDA or DSA");
        }
        Ok(())
    }

    pub fn is_dsa(&self, layer: usize) -> bool {
        self.dsa.dsa_layers.contains(&layer)
    }

    pub fn is_kda(&self, layer: usize) -> bool {
        self.kda.kda_layers.contains(&layer)
    }

    pub fn is_moe(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.num_shared_experts
    }

    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Number of committed Block AttnRes summary slots (`ceil(num_hidden_layers / attn_res_block_size)` = 8).
    pub fn num_residual_blocks(&self) -> usize {
        (self.num_hidden_layers + self.attn_res_block_size - 1) / self.attn_res_block_size
    }

    /// Number of KDA layers strictly before `layer` (for indexing KDA state array).
    pub fn kda_slot(&self, layer: usize) -> Option<usize> {
        if !self.is_kda(layer) {
            return None;
        }
        Some((0..layer).filter(|&l| self.is_kda(l)).count())
    }

    /// Number of DSA layers strictly before `layer` (for indexing DSA KV/indexer caches).
    pub fn dsa_slot(&self, layer: usize) -> Option<usize> {
        if !self.is_dsa(layer) {
            return None;
        }
        Some((0..layer).filter(|&l| self.is_dsa(l)).count())
    }

    /// Canonical `moonshotai/Kimi-K3.1-Pro` configuration (for unit tests and synthetic oracles).
    pub fn canonical_pro(fmt: Kimi31PackFormat) -> Self {
        let mut kda_layers = HashSet::new();
        let mut dsa_layers = HashSet::new();
        for l in 0..93 {
            if (l + 1) % 4 == 0 || l == 92 {
                dsa_layers.insert(l);
            } else {
                kda_layers.insert(l);
            }
        }
        Self {
            pack_format: fmt,
            config_path: PathBuf::from("config.k6.json"),
            index_path: PathBuf::from("model.k6.safetensors.index.json"),
            vocab_size: 163_840,
            hidden_size: 7168,
            intermediate_size: 33_792,
            num_hidden_layers: 93,
            num_attention_heads: 96,
            num_key_value_heads: 96,
            head_dim: 128,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 1_048_576,
            first_k_dense_replace: 1,
            hidden_act: "situ".into(),
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            attn_res_block_size: 12,
            num_experts: 896,
            num_experts_per_token: 16,
            num_shared_experts: 2,
            moe_intermediate_size: 3072,
            routed_expert_hidden_size: 3584,
            latent_moe_use_norm: true,
            moe_renormalize: true,
            routed_scaling_factor: 1.0,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            mla_use_nope: true,
            mla_use_output_gate: true,
            kda: KdaConfig {
                kda_layers,
                num_heads: 96,
                head_dim: 128,
                short_conv_kernel_size: 4,
                gate_lower_bound: -5.0,
                use_full_rank_gate: true,
            },
            dsa: DsaConfig {
                dsa_layers,
                index_topk: 2048,
                index_head_dim: 128,
                index_num_heads: 32,
                index_rope_dim: 0,
                index_skip_topk_offset: 1,
            },
            bos_token_id: 163_584,
            eos_token_id: 163_586,
            pad_token_id: 163_839,
            media_placeholder_token_id: 163_605,
            vision: Some(MoonViTConfig {
                depth: 27,
                hidden_size: 1024,
                qkv_hidden_size: 1536,
                intermediate_size: 4096,
                num_heads: 12,
                patch_size: 14,
                merge_kernel: [2, 2],
                init_pos_h: 64,
                init_pos_w: 64,
                init_pos_t: 4,
                text_hidden_size: 7168,
                projector_ln_eps: 1e-5,
            }),
        }
    }
}

fn detect_pack_format(
    dir: &Path,
    root: &Value,
    t: &Value,
    multi_core: bool,
    view: CoreView,
) -> Result<Kimi31PackFormat> {
    let qc = root.get("quantization_config").or_else(|| t.get("quantization_config"));
    let qm = qc.and_then(|q| q.get("quant_method")).and_then(Value::as_str).unwrap_or("");
    let fmt_s = qc.and_then(|q| q.get("format")).and_then(Value::as_str).unwrap_or("");

    if qm == "asym_tfq5_chalice_v1"
        || (dir.join("pw_v5_tables.bin").is_file() && dir.join("moe_L01.tffp5").is_file())
    {
        return Ok(Kimi31PackFormat::AsymTfq5);
    }

    if qm == "exl3" || fmt_s == "exl3" || multi_core || dir.join("quantization_config.json").is_file() {
        // Reject Flare's custom `exl3-v1` (lut_e4m3) loudly with actionable guidance.
        if dir.join("exl3-manifest.json").is_file() {
            bail!(
                "detected `exl3-manifest.json` (`exl3-v1` lut_e4m3 format) in {}; use standard ExLlamaV3 (MCG/MUL1) \
                 such as `wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` or `bullix/kimi-k3.1-pro-exl3-1.0bpw`",
                dir.display()
            );
        }
        // Determine codebook: explicit in quantization_config / config, or sniff index keys (`.mcg` vs `.mul1`).
        let mut cb = qc
            .and_then(|q| q.get("codebook"))
            .and_then(Value::as_str)
            .and_then(Codebook::from_name);
        if cb.is_none() {
            if let Ok(qraw) = std::fs::read_to_string(dir.join("quantization_config.json")) {
                if let Ok(qv) = serde_json::from_str::<Value>(&qraw) {
                    cb = qv.get("codebook").and_then(Value::as_str).and_then(Codebook::from_name);
                }
            }
        }
        if cb.is_none() {
            // Sniff the view's safetensors index for `.mcg` vs `.mul1` markers
            let idx_p = if multi_core { dir.join(view.index_filename()) } else { dir.join("model.safetensors.index.json") };
            if let Ok(iraw) = std::fs::read_to_string(&idx_p) {
                if iraw.contains(".mcg\"") {
                    cb = Some(Codebook::Mcg);
                } else if iraw.contains(".mul1\"") {
                    cb = Some(Codebook::Mul1);
                }
            }
        }
        let codebook = cb.unwrap_or(if multi_core { Codebook::Mcg } else { Codebook::Mul1 });
        return Ok(Kimi31PackFormat::Exl3 { codebook, multi_core, view });
    }

    if fmt_s.contains("mxfp4") || qm == "compressed-tensors" || qc.and_then(|q| q.get("config_groups")).is_some() {
        return Ok(Kimi31PackFormat::Mxfp4);
    }

    Ok(Kimi31PackFormat::Mxfp4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_pro_geometry_invariants() {
        let cfg = Kimi31Config::canonical_pro(Kimi31PackFormat::Exl3 {
            codebook: Codebook::Mcg,
            multi_core: true,
            view: CoreView::K6Compact,
        });
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.kda.kda_layers.len(), 69);
        assert_eq!(cfg.dsa.dsa_layers.len(), 24);
        assert!(cfg.is_kda(0) && !cfg.is_moe(0));
        assert!(cfg.is_kda(1) && cfg.is_moe(1));
        assert!(cfg.is_dsa(3) && cfg.is_dsa(91) && cfg.is_dsa(92));
        assert_eq!(cfg.num_residual_blocks(), 8);
        assert_eq!(cfg.shared_intermediate_size(), 6144);
        assert_eq!(cfg.qk_head_dim(), 192);
        assert_eq!(cfg.dsa_slot(3), Some(0));
        assert_eq!(cfg.dsa_slot(92), Some(23));
        assert_eq!(cfg.kda_slot(0), Some(0));
        assert_eq!(cfg.kda_slot(90), Some(68));
    }

    #[test]
    fn parses_wrldsuksgo2mars_k6_json() {
        let j = serde_json::json!({
            "model_type": "kimi_k31",
            "bos_token_id": 163584,
            "eos_token_id": 163586,
            "pad_token_id": 163839,
            "media_placeholder_token_id": 163605,
            "quantization_config": {"quant_method": "exl3", "bits": 2.0, "core_bits": 6},
            "text_config": {
                "model_type": "kimi_linear",
                "hidden_size": 7168,
                "intermediate_size": 33792,
                "num_hidden_layers": 93,
                "num_attention_heads": 96,
                "num_key_value_heads": 96,
                "attn_res_block_size": 12,
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "routed_expert_hidden_size": 3584,
                "moe_intermediate_size": 3072,
                "num_experts": 896,
                "num_experts_per_token": 16,
                "num_shared_experts": 2,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "mla_use_nope": true,
                "mla_use_output_gate": true
            }
        });
        let tmp = std::env::temp_dir().join("k31_cfg_test_nonexistent");
        let cfg = Kimi31Config::from_json(
            &tmp,
            &j,
            tmp.join("config.k6.json"),
            tmp.join("model.k6.safetensors.index.json"),
            true,
            CoreView::K6Compact,
        )
        .unwrap();
        assert_eq!(
            cfg.pack_format,
            Kimi31PackFormat::Exl3 {
                codebook: Codebook::Mcg,
                multi_core: true,
                view: CoreView::K6Compact
            }
        );
        assert_eq!(cfg.hidden_size, 7168);
        assert_eq!(cfg.num_experts, 896);
        assert_eq!(cfg.situ_beta, 4.0);
        assert_eq!(cfg.situ_linear_beta, 25.0);
    }
}
