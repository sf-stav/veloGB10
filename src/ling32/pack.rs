//! `ling32::pack` — safetensors reader, tensor census, exact host dequantizers, and SM121a weight layout
//! permutations for BOTH:
//!   * Primary: `timbuksu/Ling-3.2-Air-NVFP4` (ModelOpt MXFP8 dense/attn/shared + stacked 3D NVFP4 routed experts)
//!   * Secondary: Stock `inclusionAI/Ling-3.2-air` (block-128×128 E4M3 FP8 + F32 `weight_scale_inv`)
//!
//! Uses `crate::fp4l::pack::StDir` read-only for safetensors header indexing and aligned reads.

use super::config::{Ling32Config, PackFormat};
use crate::fp4l::pack::{e4m3, Dt, StDir, E2M1};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Tensor classification for census & memory budgeting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorClass {
    EmbedLmHead,
    KdaAttn,
    MlaAttn,
    DenseMlp,
    SharedExpert,
    RoutedExperts,
    Router,
    Norms,
    Mtp,
    Vision,
}

impl TensorClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::EmbedLmHead => "embed+lm_head",
            Self::KdaAttn => "kda_attn",
            Self::MlaAttn => "mla_attn",
            Self::DenseMlp => "dense_mlp",
            Self::SharedExpert => "shared_expert",
            Self::RoutedExperts => "routed_experts",
            Self::Router => "router",
            Self::Norms => "norms",
            Self::Mtp => "mtp_l42",
            Self::Vision => "vision",
        }
    }
}

pub fn classify_tensor(name: &str, cfg: &Ling32Config) -> TensorClass {
    if name.starts_with("model.visual.") || name.starts_with("linear_proj.") {
        return TensorClass::Vision;
    }
    if name.starts_with("model.word_embeddings") || name.starts_with("lm_head") {
        return TensorClass::EmbedLmHead;
    }
    if name == "model.norm.weight" {
        return TensorClass::Norms;
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((ls, tail)) = rest.split_once('.') {
            if let Ok(l) = ls.parse::<usize>() {
                if l >= cfg.num_hidden_layers {
                    return TensorClass::Mtp;
                }
                if tail.contains("layernorm") || tail.ends_with("_norm.weight") || tail == "attention.o_norm.weight" {
                    return TensorClass::Norms;
                }
                if tail.starts_with("attention.") {
                    return if cfg.is_mla_layer(l) { TensorClass::MlaAttn } else { TensorClass::KdaAttn };
                }
                if tail.starts_with("mlp.gate.") {
                    return TensorClass::Router;
                }
                if tail.starts_with("mlp.shared_experts.") {
                    return TensorClass::SharedExpert;
                }
                if tail.starts_with("mlp.experts.") {
                    return TensorClass::RoutedExperts;
                }
                if tail.starts_with("mlp.") {
                    return TensorClass::DenseMlp;
                }
            }
        }
    }
    TensorClass::Norms
}

/// Opened Ling-3.2 checkpoint directory (whole pack or presliced TP shard dir).
pub struct Ling32Pack {
    pub st: StDir,
    pub cfg: Ling32Config,
    pub presliced: bool,
}

impl Ling32Pack {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut cfg = Ling32Config::load(dir)?;
        let st = StDir::open(dir).with_context(|| format!("open safetensors in {}", dir.display()))?;
        // Cross-check pack format against actual tensors (authoritative even if config.json omitted quantization_config).
        if st.t.contains_key("model.layers.2.mlp.experts.gate_proj.weight_scale_2") {
            cfg.pack_format = PackFormat::ModelOptMixed;
        } else if st.t.contains_key("model.layers.2.mlp.experts.0.gate_proj.weight_scale_inv")
            || st.t.contains_key("model.layers.0.attention.q_proj.weight_scale_inv")
        {
            cfg.pack_format = PackFormat::StockFp8B128;
        }
        let presliced = dir.join(crate::shard_plan::SHARD_FILE).is_file();
        Ok(Self { st, cfg, presliced })
    }

    pub fn has_vision(&self) -> bool {
        self.st.t.contains_key("model.visual.patch_embed.proj.weight")
            && self.st.t.contains_key("linear_proj.0.weight")
    }

    pub fn has_mtp(&self) -> bool {
        let l = self.cfg.num_hidden_layers;
        self.st.t.contains_key(&format!("model.layers.{l}.eh_proj.weight"))
    }

    /// Census of bytes per tensor class.
    pub fn census(&self) -> BTreeMap<TensorClass, (usize, u64)> {
        let mut out: BTreeMap<TensorClass, (usize, u64)> = BTreeMap::new();
        for (name, r) in &self.st.t {
            let cls = classify_tensor(name, &self.cfg);
            let e = out.entry(cls).or_default();
            e.0 += 1;
            e.1 += r.len as u64;
        }
        out
    }

    /// Read a BF16 or F32 tensor as host `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.st.plain_f32(name)
    }

    /// Read a BF16 tensor as raw `Vec<u16>` (converting F32/F16 if needed).
    pub fn read_bf16_u16(&self, name: &str) -> Result<Vec<u16>> {
        let r = self.st.get(name)?;
        match r.dtype {
            Dt::Bf16 => self.st.read_u16(name),
            Dt::F32 => {
                let raw = self.st.raw(name)?;
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| half::bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                    .collect())
            }
            Dt::F16 => {
                let raw = self.st.raw(name)?;
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| half::bf16::from_f32(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).to_bits())
                    .collect())
            }
            other => bail!("ling32 pack: read_bf16_u16({name}) unexpected dtype {other:?}"),
        }
    }

    /// Read a linear projection `prefix` (`weight` + optional `weight_scale` / `weight_scale_inv`) and dequantize to f32 `[N, K]`.
    pub fn read_linear_f32(&self, prefix: &str) -> Result<(Vec<f32>, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let wr = self.st.get(&wname)?;
        ensure!(wr.shape.len() == 2, "{wname}: expected 2D, got {:?}", wr.shape);
        let (n, k) = (wr.shape[0], wr.shape[1]);
        match wr.dtype {
            Dt::Bf16 | Dt::F16 | Dt::F32 => Ok((self.read_f32(&wname)?, n, k)),
            Dt::F8e4m3 => {
                let wbytes = self.st.raw(&wname)?;
                let s_mx = format!("{prefix}.weight_scale");
                let s_inv = format!("{prefix}.weight_scale_inv");
                if self.st.has(&s_mx) {
                    let sbytes = self.st.raw(&s_mx)?;
                    Ok((dequant_mxfp8(&wbytes, &sbytes, n, k)?, n, k))
                } else if self.st.has(&s_inv) {
                    let scales = self.st.plain_f32(&s_inv)?;
                    Ok((dequant_fp8_b128(&wbytes, &scales, n, k, self.cfg.fp8_block_size)?, n, k))
                } else {
                    bail!("ling32 pack: FP8 weight {wname} has neither .weight_scale nor .weight_scale_inv")
                }
            }
            other => bail!("ling32 pack: unsupported linear dtype {other:?} for {wname}"),
        }
    }

    /// Read one routed expert projection (`gate_proj`/`up_proj`/`down_proj`) as f32 `[N, K]` for CPU oracle.
    pub fn read_expert_f32(&self, layer: usize, expert: usize, proj: &str) -> Result<(Vec<f32>, usize, usize)> {
        match self.cfg.pack_format {
            PackFormat::ModelOptMixed => {
                let base = format!("model.layers.{layer}.mlp.experts.{proj}");
                let wname = format!("{base}.weight");
                let sname = format!("{base}.weight_scale");
                let wr = self.st.get(&wname)?;
                let gs = self.read_f32(&format!("{base}.weight_scale_2"))?;
                ensure!(wr.shape.len() == 3, "{wname}: expected 3D [E, N, K/2]");
                let (e_cnt, n, k2) = (wr.shape[0], wr.shape[1], wr.shape[2]);
                let k = k2 * 2;
                ensure!(expert < e_cnt, "{base}: expert {expert} >= {e_cnt}");
                let w_row_bytes = (n * k2) as u64;
                let s_row_bytes = (n * (k / 16)) as u64;
                let w_slice = self.st.raw_range(&wname, expert as u64 * w_row_bytes, (expert as u64 + 1) * w_row_bytes)?;
                let s_slice = self.st.raw_range(&sname, expert as u64 * s_row_bytes, (expert as u64 + 1) * s_row_bytes)?;
                let g = if gs.len() == 1 { gs[0] } else { gs[expert] };
                Ok((dequant_nvfp4(&w_slice, &s_slice, g, n, k)?, n, k))
            }
            PackFormat::StockFp8B128 => {
                let prefix = format!("model.layers.{layer}.mlp.experts.{expert}.{proj}");
                self.read_linear_f32(&prefix)
            }
        }
    }
}

// =============================================================================
// Exact host dequantizers (for CPU oracle & unit tests)
// =============================================================================

#[inline]
pub fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 0 { f32::from_bits(1u32 << 22) } else { f32::from_bits((b as u32) << 23) }
}

/// Dequantize MXFP8 (F8_E4M3 codes `[N, K]` + UE8M0 scales `[N, K/32]`) to f32 `[N, K]`.
pub fn dequant_mxfp8(codes: &[u8], scales: &[u8], n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(k % 32 == 0 && codes.len() == n * k && scales.len() == n * (k / 32), "dequant_mxfp8 shape mismatch [{n}][{k}]");
    let mut out = vec![0.0f32; n * k];
    let k32 = k / 32;
    for r in 0..n {
        for g in 0..k32 {
            let sc = ue8m0_to_f32(scales[r * k32 + g]);
            let base = r * k + g * 32;
            for j in 0..32 {
                out[base + j] = e4m3(codes[base + j]) * sc;
            }
        }
    }
    Ok(out)
}

/// Dequantize ModelOpt NVFP4 (U8 packed nibbles `[N, K/2]` + F8_E4M3 scales `[N, K/16]` + F32 `weight_scale_2`) to f32 `[N, K]`.
pub fn dequant_nvfp4(codes: &[u8], scales: &[u8], scale2: f32, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(k % 16 == 0 && codes.len() == n * (k / 2) && scales.len() == n * (k / 16), "dequant_nvfp4 shape mismatch [{n}][{k}]");
    let mut out = vec![0.0f32; n * k];
    let k2 = k / 2;
    let k16 = k / 16;
    for r in 0..n {
        for g in 0..k16 {
            let sc = e4m3(scales[r * k16 + g]) * scale2;
            let dst = r * k + g * 16;
            let src = r * k2 + g * 8;
            for j in 0..8 {
                let b = codes[src + j];
                out[dst + 2 * j] = E2M1[(b & 0x0F) as usize] * sc;
                out[dst + 2 * j + 1] = E2M1[(b >> 4) as usize] * sc;
            }
        }
    }
    Ok(out)
}

/// Dequantize Stock block-128×128 FP8 (F8_E4M3 codes `[N, K]` + F32 `weight_scale_inv [ceil(N/bn), ceil(K/bk)]`).
pub fn dequant_fp8_b128(codes: &[u8], scales: &[f32], n: usize, k: usize, block: [usize; 2]) -> Result<Vec<f32>> {
    let (bn, bk) = (block[0], block[1]);
    let sn = n.div_ceil(bn);
    let sk = k.div_ceil(bk);
    ensure!(codes.len() == n * k && scales.len() == sn * sk, "dequant_fp8_b128 shape mismatch [{n}][{k}] scales {}", scales.len());
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        let sr = (r / bn) * sk;
        for c in 0..k {
            let sc = scales[sr + c / bk];
            out[r * k + c] = e4m3(codes[r * k + c]) * sc;
        }
    }
    Ok(out)
}

// =============================================================================
// SM121a host-side weight permutations (pure byte permutations, zero value change)
// =============================================================================

/// Combine separate `gate_proj` `[NI, rb]` and `up_proj` `[NI, rb]` into tile-interleaved `[2*NI, rb]`:
/// in every 16-row tile `t`, rows 0..7 = gate `8t..8t+7`, rows 8..15 = up `8t..8t+7`.
pub fn pair_gate_up_tiles(gate: &[u8], up: &[u8], ni: usize, row_bytes: usize) -> Vec<u8> {
    assert!(ni % 8 == 0 && gate.len() == ni * row_bytes && up.len() == ni * row_bytes);
    let mut out = vec![0u8; 2 * ni * row_bytes];
    for t in 0..(ni / 8) {
        let g_src = t * 8 * row_bytes;
        let dst = t * 16 * row_bytes;
        out[dst..dst + 8 * row_bytes].copy_from_slice(&gate[g_src..g_src + 8 * row_bytes]);
        out[dst + 8 * row_bytes..dst + 16 * row_bytes].copy_from_slice(&up[g_src..g_src + 8 * row_bytes]);
    }
    out
}

/// NVFP4 "F128" (+ optional 64-k half-block + optional 32-k quarter-block for balanced TP8 NI=96) layout.
pub fn nv4_frag_into(codes: &[u8], scales: &[u8], n: usize, k: usize, w: &mut [u8], sc: &mut [u8]) {
    assert!(n % 16 == 0 && k % 32 == 0 && codes.len() == n * k / 2 && scales.len() == n * k / 16
            && w.len() == codes.len() && sc.len() == scales.len());
    let (kb, has_64, has_32, k2, k16) = (k / 128, ((k & 64) != 0) as usize, ((k & 32) != 0) as usize, k / 2, k / 16);
    let w_stride = kb * 1024 + has_64 * 512 + has_32 * 256;
    let s_stride = kb * 128 + has_64 * 64 + has_32 * 32;
    for t in 0..(n / 16) {
        let tw = t * w_stride;
        let ts = t * s_stride;
        for h in 0..2 {
            for gid in 0..8 {
                let row = 16 * t + 8 * h + gid;
                for b in 0..kb {
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        for s2 in 0..2 {
                            let o = tw + b * 1024 + h * 512 + lane * 16 + s2 * 8;
                            let i = row * k2 + 64 * b + 32 * s2 + 8 * tig;
                            w[o..o + 8].copy_from_slice(&codes[i..i + 8]);
                            sc[ts + b * 128 + lane * 4 + 2 * h + s2] = scales[row * k16 + 8 * b + 4 * s2 + tig];
                        }
                    }
                }
                let mut woff = kb * 1024;
                let mut soff = kb * 128;
                let mut k_byte = kb * 64;
                let mut k_grp = kb * 8;
                if has_64 != 0 {
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let o = tw + woff + h * 256 + lane * 8;
                        let i = row * k2 + k_byte + 8 * tig;
                        w[o..o + 8].copy_from_slice(&codes[i..i + 8]);
                        sc[ts + soff + lane * 2 + h] = scales[row * k16 + k_grp + tig];
                    }
                    woff += 512;
                    soff += 64;
                    k_byte += 32;
                    k_grp += 4;
                }
                if has_32 != 0 {
                    // 32 nibbles = 16 bytes/row: lane (gid, tig) gets 4 bytes = {k=2t..2t+1, 8+2t..9+2t, 16+2t..17+2t, 24+2t..25+2t}
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let o = tw + woff + h * 128 + lane * 4;
                        let base = row * k2 + k_byte;
                        w[o]     = codes[base + tig];
                        w[o + 1] = codes[base + 4 + tig];
                        w[o + 2] = codes[base + 8 + tig];
                        w[o + 3] = codes[base + 12 + tig];
                    }
                    sc[ts + soff + gid * 4 + h * 2]     = scales[row * k16 + k_grp];
                    sc[ts + soff + gid * 4 + h * 2 + 1] = scales[row * k16 + k_grp + 1];
                }
            }
        }
    }
}

/// MXFP8 "F64" (+ optional 32-k half-block for balanced TP8 NI=96) layout for `ling32_mx8_gemm` & `ling32_mx8_gu_swiglu`.
pub fn mx8_frag_into(codes: &[u8], scales: &[u8], n: usize, k: usize, w: &mut [u8], sc: &mut [u8]) {
    assert!(n % 16 == 0 && k % 32 == 0 && codes.len() == n * k && scales.len() == n * k / 32
            && w.len() == codes.len() && sc.len() == scales.len());
    let kb = k / 64;
    let has_32 = ((k & 32) != 0) as usize;
    let w_stride = kb * 1024 + has_32 * 512;
    let s_stride = kb * 32 + has_32 * 16;
    for t in 0..(n / 16) {
        let tw = t * w_stride;
        let ts = t * s_stride;
        for rr in 0..16 {
            let row = 16 * t + rr;
            let (h, gid) = (rr >> 3, rr & 7);
            let src = &codes[row * k..(row + 1) * k];
            let ssrc = &scales[row * (k / 32)..(row + 1) * (k / 32)];
            for b in 0..kb {
                for gs in 0..2 {
                    for tig in 0..4 {
                        let o = tw + b * 1024 + h * 512 + (gid * 4 + tig) * 16 + gs * 8;
                        let i = 64 * b + 32 * gs + 8 * tig;
                        w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                    }
                    sc[ts + b * 32 + (gid >> 1) * 8 + h * 4 + (gid & 1) * 2 + gs] = ssrc[2 * b + gs];
                }
            }
            if has_32 != 0 {
                for tig in 0..4 {
                    let o = tw + kb * 1024 + h * 256 + (gid * 4 + tig) * 8;
                    let i = 64 * kb + 8 * tig;
                    w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                }
                sc[ts + kb * 32 + (gid >> 1) * 4 + h * 2 + (gid & 1)] = ssrc[2 * kb];
            }
        }
    }
}

/// Stock block-128×128 FP8 "F128_B128" layout for `ling32_fp8_b128_*`:
/// Per 16-row tile `t`, per 128-k block `b`, 2 sub-blocks of 64-k (`sub = 0, 1`), matching `l32_fp8_b128_k128`.
pub fn fp8_b128_frag_into(codes: &[u8], n: usize, k: usize, w: &mut [u8]) {
    assert!(n % 16 == 0 && k % 128 == 0 && codes.len() == n * k && w.len() == codes.len());
    let kb = k / 128;
    for t in 0..(n / 16) {
        for rr in 0..16 {
            let row = 16 * t + rr;
            let (h, gid) = (rr >> 3, rr & 7);
            let src = &codes[row * k..(row + 1) * k];
            for b in 0..kb {
                for sub in 0..2 {
                    for gs in 0..2 {
                        for tig in 0..4 {
                            let o = (t * kb + b) * 2048 + sub * 1024 + h * 512 + (gid * 4 + tig) * 16 + gs * 8;
                            let i = b * 128 + sub * 64 + gs * 32 + tig * 8;
                            w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                        }
                    }
                }
            }
        }
    }
}

/// BF16 "B32" layout for `ling32_bf16_gemm` (pads N up to a multiple of 16).
pub fn bf16_frag(bits: &[u16], n: usize, k: usize) -> Vec<u16> {
    assert!(k % 32 == 0 && bits.len() == n * k);
    let (nt, g) = (n.div_ceil(16), k / 32);
    let mut w = vec![0u16; nt * 16 * k];
    for t in 0..nt {
        for rr in 0..16 {
            let row = 16 * t + rr;
            if row >= n { break; }
            let (h, gid) = (rr >> 3, rr & 7);
            let src = &bits[row * k..(row + 1) * k];
            for gg in 0..g {
                for tig in 0..4 {
                    let o = ((t * g + gg) * 2 + h) * 256 + (gid * 4 + tig) * 8;
                    let i = 32 * gg + 8 * tig;
                    w[o..o + 8].copy_from_slice(&src[i..i + 8]);
                }
            }
        }
    }
    w
}

/// Slice columns `[c0, c1)` of a 2D row-major byte matrix `[rows, row_bytes]`.
pub fn slice_byte_cols(src: &[u8], rows: usize, row_bytes: usize, c0: usize, c1: usize) -> Vec<u8> {
    assert!(c0 <= c1 && c1 <= row_bytes && src.len() == rows * row_bytes);
    let w = c1 - c0;
    let mut out = Vec::with_capacity(rows * w);
    for r in 0..rows {
        out.extend_from_slice(&src[r * row_bytes + c0..r * row_bytes + c1]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_preserve_exact_multiset() {
        let (n, k) = (32, 128);
        let c: Vec<u8> = (0..n * k).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let s: Vec<u8> = (0..n * k / 32).map(|i| ((i * 13 + 120) & 0xFF) as u8).collect();
        let (mut wm, mut sm) = (vec![0u8; c.len()], vec![0u8; s.len()]);
        mx8_frag_into(&c, &s, n, k, &mut wm, &mut sm);
        let (mut ca, mut cb) = (c.clone(), wm.clone());
        ca.sort_unstable(); cb.sort_unstable();
        assert_eq!(ca, cb);

        let mut wf = vec![0u8; c.len()];
        fp8_b128_frag_into(&c, n, k, &mut wf);
        let mut cf = wf.clone();
        cf.sort_unstable();
        assert_eq!(ca, cf);

        // NVFP4 including 64-k half-block (e.g. TP8 inner width 64 or 192)
        for &kk in &[64usize, 128, 192, 384, 768] {
            let cn: Vec<u8> = (0..n * kk / 2).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
            let sn: Vec<u8> = (0..n * kk / 16).map(|i| ((i * 5 + 0x38) & 0xFF) as u8).collect();
            let (mut wn, mut scn) = (vec![0u8; cn.len()], vec![0u8; sn.len()]);
            nv4_frag_into(&cn, &sn, n, kk, &mut wn, &mut scn);
            let (mut a, mut b) = (cn.clone(), wn);
            a.sort_unstable(); b.sort_unstable();
            assert_eq!(a, b, "nv4 k={kk}");
        }
    }

    #[test]
    fn dequant_formats_agree_with_reference_values() {
        // MXFP8: code 0x38 = 1.0 in E4M3, scale 128 = 2^1 = 2.0 -> 2.0
        let codes = vec![0x38u8; 32];
        let scales = vec![128u8; 1];
        let d = dequant_mxfp8(&codes, &scales, 1, 32).unwrap();
        assert!(d.iter().all(|&x| (x - 2.0).abs() < 1e-6));

        // NVFP4: nibble 0x2 = 1.0, nibble 0xA = -1.0 -> packed byte 0xA2, scale 0x38 (1.0), scale2 = 0.5 -> +0.5, -0.5
        let ncodes = vec![0xA2u8; 8];
        let nscales = vec![0x38u8; 1];
        let nd = dequant_nvfp4(&ncodes, &nscales, 0.5, 1, 16).unwrap();
        assert!((nd[0] - 0.5).abs() < 1e-6 && (nd[1] + 0.5).abs() < 1e-6);

        // FP8 block-128: code 0x38 = 1.0, scale_inv = 0.25 -> 0.25
        let fcodes = vec![0x38u8; 128 * 128];
        let fscales = vec![0.25f32; 1];
        let fd = dequant_fp8_b128(&fcodes, &fscales, 128, 128, [128, 128]).unwrap();
        assert!(fd.iter().all(|&x| (x - 0.25).abs() < 1e-6));
    }

    #[test]
    fn pair_gate_up_tiles_interleaves_8row_halves() {
        let g: Vec<u8> = (0..16).collect();
        let u: Vec<u8> = (100..116).collect();
        let p = pair_gate_up_tiles(&g, &u, 16, 1);
        assert_eq!(&p[0..8], &(0..8).collect::<Vec<u8>>()[..]);
        assert_eq!(&p[8..16], &(100..108).collect::<Vec<u8>>()[..]);
        assert_eq!(&p[16..24], &(8..16).collect::<Vec<u8>>()[..]);
        assert_eq!(&p[24..32], &(108..116).collect::<Vec<u8>>()[..]);
    }
}
