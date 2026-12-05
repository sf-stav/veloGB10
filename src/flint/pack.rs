//! `flint::pack` — `ShardReader`-backed safetensors reader (`StDir`), tensor census, exact FP32
//! dequantizers, and SM121a host-side byte permutations for BOTH:
//!   - `RecursiveSI/flint-v1.1-nvfp4` (`ModelOptNvfp4`: `U8 [N, K/2]` + `F8_E4M3 [N, K/16]` + `F32 weight_scale_2`)
//!   - `RecursiveSI/flint-v1.1` (`StockBf16`: lossless `Bf12B32` via `crate::bf12::b32_pack_bf12` or raw `B32` `Bf16`)

use super::config::{FlintConfig, PackFormat};
use crate::fp4l::pack::{e4m3, Dt, StDir, E2M1};
use crate::io::ShardReader;
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorClass {
    EmbedLmHead,
    Attn,
    DenseMlp,
    SharedExpert,
    RoutedExperts,
    Router,
    NormsAndSinks,
}

impl TensorClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::EmbedLmHead => "embed+lm_head",
            Self::Attn => "self_attn",
            Self::DenseMlp => "dense_mlp",
            Self::SharedExpert => "shared_expert",
            Self::RoutedExperts => "routed_experts",
            Self::Router => "router",
            Self::NormsAndSinks => "norms+sinks",
        }
    }
}

pub fn classify_tensor(name: &str) -> TensorClass {
    if name.starts_with("model.embed_tokens") || name.starts_with("lm_head") {
        return TensorClass::EmbedLmHead;
    }
    if name == "model.norm.weight" {
        return TensorClass::NormsAndSinks;
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((_ls, tail)) = rest.split_once('.') {
            if tail.contains("layernorm")
                || tail.ends_with("_norm.weight")
                || tail.ends_with("softmax_offset")
            {
                return TensorClass::NormsAndSinks;
            }
            if tail.starts_with("self_attn.") {
                return TensorClass::Attn;
            }
            if tail.starts_with("mlp.gate.") {
                return TensorClass::Router;
            }
            if tail.starts_with("mlp.shared_expert.") {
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
    TensorClass::NormsAndSinks
}

pub struct FlintPack {
    pub dir: std::path::PathBuf,
    pub st: StDir,
    pub cfg: FlintConfig,
    pub presliced: bool,
}

impl FlintPack {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut cfg = FlintConfig::load(dir)?;
        let st = StDir::open(dir).with_context(|| format!("open safetensors in {}", dir.display()))?;
        let _: &ShardReader = &st.reader;
        // Authoritative tensor-presence detection (even if quantization_config was stripped on a shard):
        if crate::flint::tfq5::is_asym_tfq5_dir(dir) {
            cfg.pack_format = PackFormat::AsymTfq5;
        } else if st.t.contains_key("lm_head.weight_scale_2")
            || st.t.contains_key("model.layers.0.self_attn.q_proj.weight_scale_2")
        {
            cfg.pack_format = PackFormat::ModelOptNvfp4;
        } else {
            cfg.pack_format = PackFormat::StockBf16;
        }
        let presliced = dir.join(crate::shard_plan::SHARD_FILE).is_file();
        Ok(Self { dir: dir.to_path_buf(), st, cfg, presliced })
    }

    pub fn census(&self) -> BTreeMap<TensorClass, (usize, u64)> {
        let mut out: BTreeMap<TensorClass, (usize, u64)> = BTreeMap::new();
        for (name, r) in &self.st.t {
            let cls = classify_tensor(name);
            let e = out.entry(cls).or_default();
            e.0 += 1;
            e.1 += r.len as u64;
        }
        if self.cfg.pack_format == PackFormat::AsymTfq5 {
            for l in 0..self.cfg.num_hidden_layers {
                if !self.cfg.is_dense_layer(l) {
                    let p = crate::flint::tfq5::tfq5_layer_path(&self.dir, l);
                    if let Ok(md) = std::fs::metadata(&p) {
                        let e = out.entry(TensorClass::RoutedExperts).or_default();
                        e.0 += self.cfg.num_experts * 3;
                        e.1 += md.len();
                    }
                }
            }
        }
        out
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.st.plain_f32(name)
    }

    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let v = self.st.plain_f32(name)?;
        ensure!(!v.is_empty(), "{name}: empty scalar tensor");
        Ok(v[0])
    }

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
                    .map(|c| {
                        half::bf16::from_f32(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).to_bits()
                    })
                    .collect())
            }
            other => bail!("flint pack: read_bf16_u16({name}) unexpected dtype {other:?}"),
        }
    }

    /// Read raw NVFP4 `(codes [N, K/2], scales [N, K/16], gs, N, K)` for `prefix`.
    pub fn read_nvfp4_raw(&self, prefix: &str) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale");
        let gsname = format!("{prefix}.weight_scale_2");
        let wr = self.st.get(&wname)?;
        ensure!(wr.dtype == Dt::U8 && wr.shape.len() == 2, "{wname}: expected U8 2D, got {:?} {:?}", wr.dtype, wr.shape);
        let (n, k2) = (wr.shape[0], wr.shape[1]);
        let k = k2 * 2;
        let sr = self.st.get(&sname)?;
        ensure!(
            sr.dtype == Dt::F8e4m3 && sr.shape == [n, k / 16],
            "{sname}: expected F8_E4M3 [{n}, {}], got {:?} {:?}",
            k / 16,
            sr.dtype,
            sr.shape
        );
        let codes = self.st.raw(&wname)?;
        let scales = self.st.raw(&sname)?;
        let gs = self.read_scalar_f32(&gsname)?;
        Ok((codes, scales, gs, n, k))
    }

    /// Read any linear projection `prefix` (either `ModelOptNvfp4` or `StockBf16`) and dequantize to `f32 [N, K]`.
    pub fn read_linear_f32(&self, prefix: &str) -> Result<(Vec<f32>, usize, usize)> {
        let wname = format!("{prefix}.weight");
        let wr = self.st.get(&wname)?;
        ensure!(wr.shape.len() == 2, "{wname}: expected 2D, got {:?}", wr.shape);
        match wr.dtype {
            Dt::Bf16 | Dt::F16 | Dt::F32 => {
                let (n, k) = (wr.shape[0], wr.shape[1]);
                Ok((self.read_f32(&wname)?, n, k))
            }
            Dt::U8 => {
                let (codes, scales, gs, n, k) = self.read_nvfp4_raw(prefix)?;
                Ok((dequant_nvfp4(&codes, &scales, gs, n, k)?, n, k))
            }
            other => bail!("flint pack: unsupported linear dtype {other:?} for {wname}"),
        }
    }
}

pub fn dequant_nvfp4(codes: &[u8], scales: &[u8], scale2: f32, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(
        k % 16 == 0 && codes.len() == n * (k / 2) && scales.len() == n * (k / 16),
        "dequant_nvfp4 shape mismatch [{n}][{k}]"
    );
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

/// Interleave `gate` `[NI, row_len]` and `up` `[NI, row_len]` into 16-row tiles `[2*NI, row_len]`:
/// rows `0..7` = `gate[8t..8t+7]`, rows `8..15` = `up[8t..8t+7]`.
pub fn pair_gate_up_tiles<T: Copy + Default>(gate: &[T], up: &[T], ni: usize, row_len: usize) -> Vec<T> {
    assert!(ni % 8 == 0 && gate.len() == ni * row_len && up.len() == ni * row_len);
    let mut out = vec![T::default(); 2 * ni * row_len];
    for t in 0..(ni / 8) {
        let src = t * 8 * row_len;
        let dst = t * 16 * row_len;
        out[dst..dst + 8 * row_len].copy_from_slice(&gate[src..src + 8 * row_len]);
        out[dst + 8 * row_len..dst + 16 * row_len].copy_from_slice(&up[src..src + 8 * row_len]);
    }
    out
}

/// NVFP4 "F128" (+ optional 64-k half-block for TP3/TP6 `shared_expert.down_proj`) MMA fragment permutation.
pub fn nv4_frag_into(codes: &[u8], scales: &[u8], n: usize, k: usize, w: &mut [u8], sc: &mut [u8]) {
    assert!(
        n % 16 == 0
            && k % 64 == 0
            && codes.len() == n * k / 2
            && scales.len() == n * k / 16
            && w.len() == codes.len()
            && sc.len() == scales.len()
    );
    let (kb, has_64, k2, k16) = (k / 128, ((k & 64) != 0) as usize, k / 2, k / 16);
    let w_stride = kb * 1024 + has_64 * 512;
    let s_stride = kb * 128 + has_64 * 64;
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
                            sc[ts + b * 128 + lane * 4 + 2 * h + s2] =
                                scales[row * k16 + 8 * b + 4 * s2 + tig];
                        }
                    }
                }
                if has_64 != 0 {
                    let woff = kb * 1024;
                    let soff = kb * 128;
                    let k_byte = kb * 64;
                    let k_grp = kb * 8;
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let o = tw + woff + h * 256 + lane * 8;
                        let i = row * k2 + k_byte + 8 * tig;
                        w[o..o + 8].copy_from_slice(&codes[i..i + 8]);
                        sc[ts + soff + lane * 2 + h] = scales[row * k16 + k_grp + tig];
                    }
                }
            }
        }
    }
}

/// Raw B32 BF16 permutation (`1024 B` per `16 x 32` tile) matching `flint_bf16_b32_*`.
pub fn b32_pack_bf16(bits: &[u16], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(bits.len(), n * k);
    assert_eq!(k % 32, 0);
    let nt = n.div_ceil(16);
    let g_cnt = k / 32;
    let mut out = vec![0u8; nt * g_cnt * 1024];
    for t in 0..nt {
        for g in 0..g_cnt {
            let base = (t * g_cnt + g) * 1024;
            for h in 0..2 {
                for gid in 0..8 {
                    let row = t * 16 + h * 8 + gid;
                    for tig in 0..4 {
                        let lane = gid * 4 + tig;
                        let dst = base + h * 512 + lane * 16;
                        if row < n {
                            let src = row * k + g * 32 + tig * 8;
                            for j in 0..8 {
                                let b = bits[src + j].to_le_bytes();
                                out[dst + 2 * j] = b[0];
                                out[dst + 2 * j + 1] = b[1];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Slice rows `[r0, r1)` of a 2D `[N, cols]` array.
pub fn slice_rows<T: Copy>(src: &[T], cols: usize, r0: usize, r1: usize) -> Vec<T> {
    src[r0 * cols..r1 * cols].to_vec()
}

/// Slice columns `[c0, c1)` of a 2D `[rows, cols]` array.
pub fn slice_cols_2d<T: Copy + Default>(src: &[T], rows: usize, cols: usize, c0: usize, c1: usize) -> Vec<T> {
    let w = c1 - c0;
    let mut out = vec![T::default(); rows * w];
    for r in 0..rows {
        out[r * w..(r + 1) * w].copy_from_slice(&src[r * cols + c0..r * cols + c1]);
    }
    out
}
