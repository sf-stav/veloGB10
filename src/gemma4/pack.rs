//! `gemma4::pack` — safetensors pack reader, EXL3 (2–8 bit + fractional `mul1`) & BF16 weight
//! descriptor, census, and exact host-side EXL3 trellis dequantizer for CPU reference verification.
//!
//! Handles both:
//! - Sensitivity-calibrated EXL3 packs (`igor255/gemma-4-31b-it-exl3-sc`: non-uniform 2–7 bit
//!   text linears, untied H5/H6 EXL3 `lm_head`, V6 EXL3 550M vision tower `.linear.*`);
//! - Unquantized BF16/F16/F32 packs (including tied `embed_tokens` == `lm_head`).

use super::config::Gemma4Config;
use crate::exl3::decode_trellis_host;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Parsed safetensors entry inside a pack directory.
#[derive(Clone, Debug)]
pub struct StTensor {
    pub file: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub byte_len: u64,
}

/// EXL3 width encoding matching `kernels/gpu_gemma4/10_exl3_dense.cuh` and `gpu_dsv41`.
/// - `2..=8`: integer bits per weight (`trellis.shape[2] == 16 * K`)
/// - `17/18/19`: fractional `1.5 / 2.5 / 3.5` (`16 + KA`, `trellis.shape[2] == 8 * (2*KA + 1)`)
pub fn exl3_bits_code(trellis_dim2: usize) -> Result<i32> {
    match trellis_dim2 {
        32 => Ok(2),
        48 => Ok(3),
        64 => Ok(4),
        80 => Ok(5),
        96 => Ok(6),
        112 => Ok(7),
        128 => Ok(8),
        24 => Ok(17), // 1.5 bpw
        40 => Ok(18), // 2.5 bpw
        56 => Ok(19), // 3.5 bpw
        other => bail!("gemma4 EXL3: unsupported trellis dim2 = {other} (expected 16*K for K in 2..=8, or 24/40/56)"),
    }
}

/// Human-readable bit label for a `bits_code` (e.g., `"4b"`, `"2.5b"`).
pub fn bits_label(code: i32) -> String {
    match code {
        2..=8 => format!("{code}b"),
        17 => "1.5b".into(),
        18 => "2.5b".into(),
        19 => "3.5b".into(),
        x => format!("?({x})"),
    }
}

/// One linear weight in a Gemma 4 pack: EXL3 (`trellis + suh + svh + mul1`),
/// NVFP4 (`compressed-tensors` `weight_packed` or `modelopt` U8 `weight` + E4M3 `weight_scale` + global scale),
/// or plain BF16/F16/F32 (`weight`).
#[derive(Clone, Debug)]
pub enum LinearRef {
    Exl3 {
        prefix: String,
        trellis: StTensor,
        suh: StTensor,
        svh: StTensor,
        mul1: StTensor,
        bits_code: i32,
        /// Logical `[out, in]` dimensions (`svh.len()`, `suh.len()`).
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
        prefix: String,
        /// Packed E2M1 nibbles `U8 [out, in/2]` (low nibble = even k).
        weight: StTensor,
        /// Per-16-element `F8_E4M3 [out, in/16]` block scales.
        weight_scale: StTensor,
        /// Effective weight multiplier: `weight_scale_2` (ModelOpt) or `1.0 / weight_global_scale` (compressed-tensors).
        w_gs: f32,
        /// Activation pre-multiplier before E2M1/E4M3 quantization (`x_q = q * s / x_gs`):
        /// `input_global_scale` (compressed-tensors) or `1.0 / input_scale` (ModelOpt), default `1.0`.
        x_gs: f32,
        out_dim: usize,
        in_dim: usize,
    },
    Plain {
        name: String,
        weight: StTensor,
        out_dim: usize,
        in_dim: usize,
    },
}

impl LinearRef {
    pub fn out_dim(&self) -> usize {
        match self {
            LinearRef::Exl3 { out_dim, .. }
            | LinearRef::Nvfp4 { out_dim, .. }
            | LinearRef::Plain { out_dim, .. } => *out_dim,
        }
    }
    pub fn in_dim(&self) -> usize {
        match self {
            LinearRef::Exl3 { in_dim, .. }
            | LinearRef::Nvfp4 { in_dim, .. }
            | LinearRef::Plain { in_dim, .. } => *in_dim,
        }
    }
    pub fn bits_code(&self) -> Option<i32> {
        match self { LinearRef::Exl3 { bits_code, .. } => Some(*bits_code), _ => None }
    }
    pub fn is_nvfp4(&self) -> bool {
        matches!(self, LinearRef::Nvfp4 { .. })
    }
    pub fn is_plain(&self) -> bool {
        matches!(self, LinearRef::Plain { .. })
    }
    pub fn name(&self) -> &str {
        match self {
            LinearRef::Exl3 { prefix, .. } | LinearRef::Nvfp4 { prefix, .. } => prefix,
            LinearRef::Plain { name, .. } => name,
        }
    }
}

/// Census statistics for a Gemma 4 pack (printed at boot and checked by `--probe-gemma4-pack`).
#[derive(Clone, Debug, Default)]
pub struct PackCensus {
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub text_exl3_bits: BTreeMap<i32, usize>,
    pub text_nvfp4: usize,
    pub text_plain: usize,
    pub vision_exl3_bits: BTreeMap<i32, usize>,
    pub vision_plain: usize,
    pub head_bits: Option<i32>,
    pub head_nvfp4: bool,
    pub untied_lm_head: bool,
    pub has_vision: bool,
    pub mixed_qkv_layers: usize,
    pub mixed_gate_up_layers: usize,
}

/// Indexed directory of safetensors shards for a Gemma 4 pack.
pub struct Gemma4Pack {
    pub dir: PathBuf,
    pub cfg: Gemma4Config,
    pub tensors: BTreeMap<String, StTensor>,
    /// Persistent-fd + io_uring shard streamer (UMA-bounded 512 MiB window).
    reader: crate::exl3::ShardReader,
}

impl Gemma4Pack {
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = Gemma4Config::load(dir)?;
        if let Some(q) = &cfg.quant {
            if q.is_exl3() {
                ensure!(
                    q.codebook.is_empty() || q.codebook == "mul1",
                    "gemma4 pack {}: EXL3 codebook={:?} — only \"mul1\" is implemented (refusing to mis-decode)",
                    dir.display(), q.codebook
                );
            }
        }
        let mut st_files = Vec::new();
        // Prefer model.safetensors.index.json when present (covers shipped per-rank seg/*.safetensors too!)
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&idx_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(wm) = v.get("weight_map").and_then(|x| x.as_object()) {
                        let mut uniq = std::collections::BTreeSet::new();
                        for f in wm.values().filter_map(|x| x.as_str()) {
                            let p = dir.join(f);
                            if p.is_file() { uniq.insert(p); }
                        }
                        st_files.extend(uniq);
                    }
                }
            }
        }
        if st_files.is_empty() {
            for ent in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
                let p = ent?.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    st_files.push(p);
                }
            }
            st_files.sort();
        }
        ensure!(!st_files.is_empty(), "gemma4 pack {}: no *.safetensors files found", dir.display());

        let mut tensors = BTreeMap::new();
        for f in st_files {
            read_safetensors_header(&f, &mut tensors)?;
        }
        let reader = crate::exl3::ShardReader::with_window("", crate::exl3::PREFETCH_WINDOW_UMA);
        Ok(Self { dir: dir.to_path_buf(), cfg, tensors, reader })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<&StTensor> {
        self.tensors.get(name).with_context(|| format!("gemma4 pack: missing tensor '{name}'"))
    }

    /// Stop background shard prefetch threads and evict Linux page cache for all opened shards.
    pub fn evict_page_cache(&self) {
        self.reader.evict_all();
    }

    /// Read a single scalar F32 tensor (accepts both 0-D `[]` and 1-D `[1]` shapes).
    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let t = self.tensor(name)?;
        ensure!(
            t.dtype == "F32" && t.byte_len == 4,
            "gemma4 pack: {name}: expected scalar F32 (4 B), got {} {:?} ({} B)",
            t.dtype, t.shape, t.byte_len
        );
        let mut raw = [0u8; 4];
        self.read_exact_into(t, &mut raw)?;
        Ok(f32::from_le_bytes(raw))
    }

    /// Resolve a linear module by prefix (e.g. `model.language_model.layers.0.self_attn.q_proj`):
    /// 1. EXL3 (`<prefix>.{trellis,suh,svh,mul1}`)
    /// 2. Compressed-Tensors NVFP4 (`<prefix>.{weight_packed,weight_scale,weight_global_scale[,input_global_scale]}`)
    /// 3. NVIDIA ModelOpt NVFP4 (`<prefix>.{weight(U8),weight_scale,weight_scale_2[,input_scale]}`)
    /// 4. Plain BF16 / F16 / F32 (`<prefix>.weight`)
    pub fn linear(&self, prefix: &str) -> Result<LinearRef> {
        let tr_name = format!("{prefix}.trellis");
        if let Some(tr) = self.tensors.get(&tr_name) {
            let suh = self.tensor(&format!("{prefix}.suh"))?.clone();
            let svh = self.tensor(&format!("{prefix}.svh"))?.clone();
            let mul1 = self.tensor(&format!("{prefix}.mul1"))?.clone();
            ensure!(tr.shape.len() == 3, "{tr_name}: expected 3D trellis, got {:?}", tr.shape);
            let bits_code = exl3_bits_code(tr.shape[2])?;
            let in_dim = suh.shape[0];
            let out_dim = svh.shape[0];
            ensure!(tr.shape[0] * 16 == in_dim && tr.shape[1] * 16 == out_dim,
                    "{prefix}: trellis {:?} does not match suh[{in_dim}] / svh[{out_dim}]", tr.shape);
            return Ok(LinearRef::Exl3 {
                prefix: prefix.to_string(),
                trellis: tr.clone(),
                suh,
                svh,
                mul1,
                bits_code,
                out_dim,
                in_dim,
            });
        }
        // Compressed-Tensors NVFP4 (`RedHatAI/gemma-4-31B-it-NVFP4`):
        // dequant = e2m1(weight_packed) * e4m3(weight_scale) / weight_global_scale
        // act quant pre-scale = input_global_scale
        let wp_name = format!("{prefix}.weight_packed");
        if let Some(wp) = self.tensors.get(&wp_name) {
            ensure!(wp.dtype == "U8" && wp.shape.len() == 2, "{wp_name}: expected 2D U8, got {} {:?}", wp.dtype, wp.shape);
            let out_dim = wp.shape[0];
            let in_dim = wp.shape[1] * 2;
            let ws = self.tensor(&format!("{prefix}.weight_scale"))?.clone();
            ensure!(
                ws.dtype == "F8_E4M3" && ws.shape == [out_dim, in_dim / 16],
                "{prefix}.weight_scale: expected F8_E4M3 [{out_dim}, {}], got {} {:?}",
                in_dim / 16, ws.dtype, ws.shape
            );
            let wgs_raw = self.read_scalar_f32(&format!("{prefix}.weight_global_scale"))?;
            ensure!(wgs_raw.is_finite() && wgs_raw > 0.0, "{prefix}.weight_global_scale={wgs_raw}");
            let igs_name = format!("{prefix}.input_global_scale");
            let x_gs = if self.tensors.contains_key(&igs_name) {
                let v = self.read_scalar_f32(&igs_name)?;
                ensure!(v.is_finite() && v > 0.0, "{igs_name}={v}");
                v
            } else {
                1.0
            };
            return Ok(LinearRef::Nvfp4 {
                prefix: prefix.to_string(),
                weight: wp.clone(),
                weight_scale: ws,
                w_gs: 1.0 / wgs_raw,
                x_gs,
                out_dim,
                in_dim,
            });
        }
        let w_name = format!("{prefix}.weight");
        let w = self.tensor(&w_name)?.clone();
        ensure!(w.shape.len() == 2, "{w_name}: expected 2D weight, got {:?}", w.shape);
        // NVIDIA ModelOpt NVFP4 (`nvidia/Gemma-4-31B-IT-NVFP4`):
        // dequant = e2m1(weight) * e4m3(weight_scale) * weight_scale_2
        // act quant pre-scale = 1.0 / input_scale
        if w.dtype == "U8" {
            let out_dim = w.shape[0];
            let in_dim = w.shape[1] * 2;
            let ws = self.tensor(&format!("{prefix}.weight_scale"))?.clone();
            ensure!(
                ws.dtype == "F8_E4M3" && ws.shape == [out_dim, in_dim / 16],
                "{prefix}.weight_scale: expected F8_E4M3 [{out_dim}, {}], got {} {:?}",
                in_dim / 16, ws.dtype, ws.shape
            );
            let w_gs = self.read_scalar_f32(&format!("{prefix}.weight_scale_2"))?;
            ensure!(w_gs.is_finite() && w_gs > 0.0, "{prefix}.weight_scale_2={w_gs}");
            let is_name = format!("{prefix}.input_scale");
            let x_gs = if self.tensors.contains_key(&is_name) {
                let v = self.read_scalar_f32(&is_name)?;
                ensure!(v.is_finite() && v > 0.0, "{is_name}={v}");
                1.0 / v
            } else {
                1.0
            };
            return Ok(LinearRef::Nvfp4 {
                prefix: prefix.to_string(),
                weight: w,
                weight_scale: ws,
                w_gs,
                x_gs,
                out_dim,
                in_dim,
            });
        }
        Ok(LinearRef::Plain {
            name: w_name,
            out_dim: w.shape[0],
            in_dim: w.shape[1],
            weight: w,
        })
    }

    /// Resolve the LM head: untied `lm_head` (EXL3, NVFP4, or plain) if present, else tied `embed_tokens`.
    pub fn lm_head(&self) -> Result<LinearRef> {
        if self.tensors.contains_key("lm_head.trellis")
            || self.tensors.contains_key("lm_head.weight_packed")
            || self.tensors.contains_key("lm_head.weight")
        {
            return self.linear("lm_head");
        }
        let emb_prefix = self.embed_prefix()?;
        self.linear(&emb_prefix)
    }

    /// Resolve embedding prefix (`model.language_model.embed_tokens` in multimodal packs, else `model.embed_tokens`).
    pub fn embed_prefix(&self) -> Result<String> {
        for cand in ["model.language_model.embed_tokens", "model.embed_tokens"] {
            if self.tensors.contains_key(&format!("{cand}.weight")) {
                return Ok(cand.to_string());
            }
        }
        bail!("gemma4 pack: neither model.language_model.embed_tokens.weight nor model.embed_tokens.weight found")
    }

    /// Resolve layer prefix (`model.language_model.layers.{l}` or `model.layers.{l}`).
    pub fn layer_prefix(&self, layer: usize) -> String {
        if self.tensors.contains_key("model.language_model.norm.weight") {
            format!("model.language_model.layers.{layer}")
        } else {
            format!("model.layers.{layer}")
        }
    }

    pub fn final_norm_name(&self) -> &'static str {
        if self.tensors.contains_key("model.language_model.norm.weight") {
            "model.language_model.norm.weight"
        } else {
            "model.norm.weight"
        }
    }

    /// Vision linear prefix helper: Gemma 4 ViT wraps linears in `.linear.*` (EXL3/BF16) or direct `.weight`.
    pub fn vision_linear(&self, prefix: &str) -> Result<LinearRef> {
        let nested = format!("{prefix}.linear");
        if self.tensors.contains_key(&format!("{nested}.trellis"))
            || self.tensors.contains_key(&format!("{nested}.weight_packed"))
            || self.tensors.contains_key(&format!("{nested}.weight"))
        {
            return self.linear(&nested);
        }
        self.linear(prefix)
    }

    /// Run a complete structural census verifying every expected tensor of the model.
    pub fn census(&self) -> Result<PackCensus> {
        let mut c = PackCensus {
            total_tensors: self.tensors.len(),
            total_bytes: self.tensors.values().map(|t| t.byte_len).sum(),
            untied_lm_head: self.tensors.contains_key("lm_head.trellis")
                || self.tensors.contains_key("lm_head.weight_packed")
                || self.tensors.contains_key("lm_head.weight"),
            has_vision: self.cfg.vision.is_some()
                && self.tensors.contains_key("model.vision_tower.patch_embedder.position_embedding_table"),
            ..Default::default()
        };
        let _ = self.embed_prefix()?;
        let _ = self.tensor(self.final_norm_name())?;
        let head = self.lm_head()?;
        c.head_bits = head.bits_code();
        c.head_nvfp4 = head.is_nvfp4();

        fn count_text(c: &mut PackCensus, r: &LinearRef) {
            match r {
                LinearRef::Exl3 { bits_code, .. } => *c.text_exl3_bits.entry(*bits_code).or_default() += 1,
                LinearRef::Nvfp4 { .. } => c.text_nvfp4 += 1,
                LinearRef::Plain { .. } => c.text_plain += 1,
            }
        }

        for l in 0..self.cfg.text.num_hidden_layers {
            let lp = self.layer_prefix(l);
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "layer_scalar",
            ] {
                let _ = self.tensor(&format!("{lp}.{norm}"))?;
            }
            let q = self.linear(&format!("{lp}.self_attn.q_proj"))?;
            let k = self.linear(&format!("{lp}.self_attn.k_proj"))?;
            let o = self.linear(&format!("{lp}.self_attn.o_proj"))?;
            let v = if self.cfg.text.layer_has_v_proj(l) {
                Some(self.linear(&format!("{lp}.self_attn.v_proj"))?)
            } else {
                None
            };
            for r in [&q, &k, &o] { count_text(&mut c, r); }
            if let Some(vr) = &v {
                count_text(&mut c, vr);
                if q.bits_code() != k.bits_code() || q.bits_code() != vr.bits_code() {
                    c.mixed_qkv_layers += 1;
                }
            } else if q.bits_code() != k.bits_code() {
                c.mixed_qkv_layers += 1;
            }
            let g = self.linear(&format!("{lp}.mlp.gate_proj"))?;
            let u = self.linear(&format!("{lp}.mlp.up_proj"))?;
            let d = self.linear(&format!("{lp}.mlp.down_proj"))?;
            for r in [&g, &u, &d] { count_text(&mut c, r); }
            if g.bits_code() != u.bits_code() {
                c.mixed_gate_up_layers += 1;
            }
            if self.cfg.text.enable_moe_block {
                for extra in [
                    "post_feedforward_layernorm_1.weight",
                    "pre_feedforward_layernorm_2.weight",
                    "post_feedforward_layernorm_2.weight",
                    "router.proj.weight",
                    "router.scale",
                    "router.per_expert_scale",
                ] {
                    let _ = self.tensor(&format!("{lp}.{extra}"))?;
                }
                // Count experts from header metadata (avoids 11,520 scalar pread syscalls during census!)
                for e in 0..self.cfg.text.num_experts {
                    for proj in ["gate_proj", "up_proj", "down_proj"] {
                        let ep = format!("{lp}.experts.{e}.{proj}");
                        if let Some(tr) = self.tensors.get(&format!("{ep}.trellis")) {
                            let bc = exl3_bits_code(tr.shape[2])?;
                            *c.text_exl3_bits.entry(bc).or_default() += 1;
                        } else if self.tensors.contains_key(&format!("{ep}.weight_packed")) {
                            c.text_nvfp4 += 1;
                        } else if let Some(w) = self.tensors.get(&format!("{ep}.weight")) {
                            if w.dtype == "U8" {
                                c.text_nvfp4 += 1;
                            } else {
                                c.text_plain += 1;
                            }
                        } else {
                            // Shipped per-rank MoE packs only contain local experts [e0..e1) — skip absent experts!
                        }
                    }
                }
            }
        }

        if let Some(vc) = &self.cfg.vision {
            if c.has_vision {
                let mut count_vis = |r: &LinearRef| match r {
                    LinearRef::Exl3 { bits_code, .. } => *c.vision_exl3_bits.entry(*bits_code).or_default() += 1,
                    _ => c.vision_plain += 1,
                };
                count_vis(&self.linear("model.vision_tower.patch_embedder.input_proj")?);
                count_vis(&self.linear("model.embed_vision.embedding_projection")?);
                for l in 0..vc.num_hidden_layers {
                    let vp = format!("model.vision_tower.encoder.layers.{l}");
                    for proj in [
                        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                    ] {
                        count_vis(&self.vision_linear(&format!("{vp}.{proj}"))?);
                    }
                }
            }
        }
        Ok(c)
    }

    /// Read raw bytes of a tensor from its safetensors shard via persistent `ShardReader` (io_uring streamed).
    pub fn read_raw(&self, t: &StTensor) -> Result<Vec<u8>> {
        let fname = t.file.to_string_lossy();
        self.reader.read_bytes_at(&fname, t.data_offset, t.byte_len as usize, &fname)
    }

    /// Read raw bytes of a tensor directly into a fixed-length caller slice `dst`.
    pub fn read_exact_into(&self, t: &StTensor, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() as u64 == t.byte_len,
            "gemma4 pack: read_exact_into {} @{}: dst len {} != byte_len {}",
            t.file.display(), t.data_offset, dst.len(), t.byte_len
        );
        let fname = t.file.to_string_lossy();
        self.reader.read_exact_into(dst, &fname, t.data_offset, &fname)
    }

    /// Read raw bytes of a tensor into a reusable `Vec<u8>` buffer `dst`.
    pub fn read_raw_into(&self, t: &StTensor, dst: &mut Vec<u8>) -> Result<()> {
        let fname = t.file.to_string_lossy();
        self.reader.read_bytes_into(dst, &fname, t.data_offset, t.byte_len as usize, &fname)
    }

    /// Direct aligned little-endian u16 read (BF16 / F16 / I16 tensors), avoiding the intermediate
    /// `Vec<u8>` + byte conversion pass.
    pub fn read_u16(&self, t: &StTensor) -> Result<Vec<u16>> {
        let fname = t.file.to_string_lossy();
        self.reader.read_u16_at_u64(&fname, t.data_offset, t.byte_len as usize, &fname)
    }

    /// Read a BF16 / F16 / F32 tensor as `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        self.tensor_to_f32(t)
    }

    pub fn tensor_to_f32(&self, t: &StTensor) -> Result<Vec<f32>> {
        let raw = self.read_raw(t)?;
        bytes_to_f32(&raw, &t.dtype)
    }

    /// Dequantize a `LinearRef` (EXL3, NVFP4, or plain BF16/F16/F32) into row-major
    /// `[out_dim][in_dim]` `f32` for CPU oracle verification.
    pub fn dequant_linear_f32(&self, lin: &LinearRef) -> Result<Vec<f32>> {
        match lin {
            LinearRef::Plain { weight, .. } => self.tensor_to_f32(weight),
            LinearRef::Exl3 { trellis, suh, svh, bits_code, out_dim, in_dim, .. } => {
                let tr_u16 = self.read_u16(trellis)?;
                let suh_f = self.tensor_to_f32(suh)?;
                let svh_f = self.tensor_to_f32(svh)?;
                dequant_exl3_matrix(&tr_u16, &suh_f, &svh_f, *bits_code, *in_dim, *out_dim)
            }
            LinearRef::Nvfp4 { weight, weight_scale, w_gs, out_dim, in_dim, .. } => {
                let qw = self.read_raw(weight)?;
                let sc = self.read_raw(weight_scale)?;
                Ok(dequant_nvfp4_matrix(&qw, &sc, *w_gs, *out_dim, *in_dim))
            }
        }
    }
}

/// Exact CPU NVFP4 matrix reconstruction: `W[out, in] = E2M1(q) * E4M3(s) * w_gs`.
pub fn dequant_nvfp4_matrix(qw: &[u8], sc: &[u8], w_gs: f32, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let kh = in_dim / 2;
    let kb = in_dim / 16;
    let mut w = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let byte = qw[r * kh + c / 2];
            let q = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
            let s = crate::fp4l::pack::e4m3(sc[r * kb + c / 16]);
            w[r * in_dim + c] = crate::fp4l::pack::E2M1[q as usize] * s * w_gs;
        }
    }
    w
}

/// Orthonormal 128-point Walsh-Hadamard transform (exact match to `g4_had128` / `d41x_had128`).
pub fn hadamard_128_f32(v: &mut [f32]) {
    debug_assert_eq!(v.len(), 128);
    let mut len = 1usize;
    while len < 128 {
        for base in (0..128).step_by(len * 2) {
            for j in 0..len {
                let a = v[base + j];
                let b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
        len *= 2;
    }
    const INV_SQRT_128: f32 = 0.08838834764831845;
    for x in v.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

/// Exact CPU EXL3 matrix reconstruction: `W[out, in]` from trellis `[in/16, out/16, dim2]`,
/// `suh[in]`, `svh[out]`, matching `src/exl3.rs` and `11_exl3_decode.cuh` bit-for-bit.
///
/// Recall EXL3 forward is `y = svh * H128(W_raw^T * H128(x * suh))`, so the effective dense
/// matrix row-major `[out][in]` is `diag(svh) * H128 * W_raw^T * H128 * diag(suh)`.
pub fn dequant_exl3_matrix(
    trellis_u16: &[u16],
    suh: &[f32],
    svh: &[f32],
    bits_code: i32,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    ensure!(in_dim % 128 == 0 && out_dim % 128 == 0,
            "dequant_exl3_matrix: dims ({out_dim}, {in_dim}) must be 128-aligned");
    let kt = in_dim / 16;
    let nt = out_dim / 16;
    let (k2, tile_u16) = match bits_code {
        2..=8 => ((bits_code * 2) as usize, (16 * bits_code) as usize),
        17 => (3usize, 24usize),
        18 => (5usize, 40usize),
        19 => (7usize, 56usize),
        x => bail!("dequant_exl3_matrix: invalid bits_code {x}"),
    };
    ensure!(trellis_u16.len() == kt * nt * tile_u16,
            "dequant_exl3_matrix: trellis u16 len {} != {}", trellis_u16.len(), kt * nt * tile_u16);

    // 1. Decode all 16x16 trellis tiles via `crate::exl3::decode_trellis_host`: returns [in_dim, out_dim] fp16 bits.
    let tr_i16: Vec<i16> = trellis_u16.iter().map(|&u| u as i16).collect();
    let w_in_out = decode_trellis_host(&tr_i16, kt, nt, k2);
    // Transpose to row-major [out_dim, in_dim] f32
    let mut w = vec![0.0f32; out_dim * in_dim];
    for r in 0..in_dim {
        for c in 0..out_dim {
            w[c * in_dim + r] = f16::from_bits(w_in_out[r * out_dim + c]).to_f32();
        }
    }
    // 2. Apply input-side H128 * diag(suh) along rows (in_dim).
    for o in 0..out_dim {
        let row = &mut w[o * in_dim..(o + 1) * in_dim];
        for blk in 0..(in_dim / 128) {
            hadamard_128_f32(&mut row[blk * 128..(blk + 1) * 128]);
        }
        for i in 0..in_dim {
            row[i] *= suh[i];
        }
    }
    // 3. Apply output-side diag(svh) * H128 along columns (out_dim).
    let mut col = [0.0f32; 128];
    for i in 0..in_dim {
        for blk in 0..(out_dim / 128) {
            for j in 0..128 {
                col[j] = w[(blk * 128 + j) * in_dim + i];
            }
            hadamard_128_f32(&mut col);
            for j in 0..128 {
                w[(blk * 128 + j) * in_dim + i] = col[j] * svh[blk * 128 + j];
            }
        }
    }
    Ok(w)
}

fn read_safetensors_header(path: &Path, out: &mut BTreeMap<String, StTensor>) -> Result<()> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)?;
    let hlen = u64::from_le_bytes(lb) as usize;
    ensure!(hlen > 0 && hlen <= 64 * 1024 * 1024, "{}: bad safetensors header len {hlen}", path.display());
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb)?;
    let base = 8u64 + hlen as u64;
    let v: serde_json::Value = serde_json::from_slice(&hb)?;
    let obj = v.as_object().context("safetensors header not an object")?;
    for (name, val) in obj {
        if name == "__metadata__" { continue; }
        let dtype = val.get("dtype").and_then(|x| x.as_str()).context("missing dtype")?.to_string();
        let shape: Vec<usize> = val.get("shape").and_then(|x| x.as_array()).context("missing shape")?
            .iter().map(|x| x.as_u64().context("shape dim").map(|u| u as usize)).collect::<Result<_>>()?;
        let offs = val.get("data_offsets").and_then(|x| x.as_array()).context("missing data_offsets")?;
        ensure!(offs.len() == 2, "{name}: data_offsets len != 2");
        let a = offs[0].as_u64().context("data_offsets[0]")?;
        let b = offs[1].as_u64().context("data_offsets[1]")?;
        out.insert(name.clone(), StTensor {
            file: path.to_path_buf(),
            dtype,
            shape,
            data_offset: base + a,
            byte_len: b - a,
        });
    }
    Ok(())
}

pub fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

pub fn bytes_to_f32(b: &[u8], dtype: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        "BF16" => Ok(b.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()),
        "F16" => Ok(b.chunks_exact(2).map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()),
        other => bail!("gemma4 pack: cannot convert dtype {other} to f32"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_code_covers_all_2_to_8_and_fractional_widths() {
        for k in 2..=8i32 {
            assert_eq!(exl3_bits_code((k * 16) as usize).unwrap(), k);
        }
        assert_eq!(exl3_bits_code(24).unwrap(), 17);
        assert_eq!(exl3_bits_code(40).unwrap(), 18);
        assert_eq!(exl3_bits_code(56).unwrap(), 19);
        assert!(exl3_bits_code(16).is_err());
    }

    #[test]
    fn dequant_exl3_matches_forward_hadamard_identity_for_2_to_7_bits() {
        // Verify that y = W_dequant @ x matches y = svh * H128(W_raw^T * H128(x * suh)) across K=2..=7!
        let (in_dim, out_dim) = (128usize, 128usize);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i * 19 + 7) % 53) as f32 * 0.03 - 0.7).collect();
        let suh: Vec<f32> = (0..in_dim).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 } * (0.5 + (i % 7) as f32 * 0.1)).collect();
        let svh: Vec<f32> = (0..out_dim).map(|i| if i % 5 == 0 { -1.0 } else { 1.0 } * (0.8 + (i % 5) as f32 * 0.05)).collect();

        for bits in 2..=7i32 {
            let tile_u16 = (bits * 16) as usize;
            let tr: Vec<u16> = (0..64 * tile_u16)
                .map(|i| ((i as u32).wrapping_mul(2654435761) >> 16) as u16)
                .collect();
            let w_eff = dequant_exl3_matrix(&tr, &suh, &svh, bits, in_dim, out_dim).unwrap();
            let mut y_mat = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for i in 0..in_dim { acc += w_eff[o * in_dim + i] * x[i]; }
                y_mat[o] = acc;
            }
            // Compute via EXL3 forward: xh = H128(x * suh), yraw = W_raw^T @ xh, y = svh * H128(yraw)
            let mut xh: Vec<f32> = x.iter().zip(&suh).map(|(a, s)| a * s).collect();
            hadamard_128_f32(&mut xh);
            let tr_i16: Vec<i16> = tr.iter().map(|&u| u as i16).collect();
            let w_raw = decode_trellis_host(&tr_i16, 8, 8, (bits * 2) as usize);
            let mut yraw = vec![0.0f32; out_dim];
            for r in 0..in_dim {
                for c in 0..out_dim {
                    yraw[c] += f16::from_bits(w_raw[r * out_dim + c]).to_f32() * xh[r];
                }
            }
            hadamard_128_f32(&mut yraw);
            let y_fwd: Vec<f32> = yraw.iter().zip(&svh).map(|(a, s)| a * s).collect();
            let max_diff = y_mat.iter().zip(&y_fwd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "EXL3 K={bits}: max_diff={max_diff}");
        }
    }
}
