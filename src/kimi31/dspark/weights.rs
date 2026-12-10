//! `kimi31::dspark::weights` — Polymorphic BF16 + EXL3-K6 (`mul1`) TP-sharded weight loader
//! for `Inferact/Kimi-K3.1-Pro-DSpark` and `darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6`.

use super::config::DsparkConfig;
use crate::exl3::Codebook;
use crate::flint::pack::nv4_frag_into;
use crate::kimi31::gpu::vmm::WeightBuf;
use crate::kimi31::gpu::weights::LinearWeight;
use crate::kimi31::tp::shard::Rank;
use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    off: u64,
    len: usize,
}

struct SingleSafetensors {
    file: File,
    data_base: u64,
    tensors: HashMap<String, TensorMeta>,
}

impl SingleSafetensors {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hlen_buf = [0u8; 8];
        file.read_exact(&mut hlen_buf)?;
        let hlen = u64::from_le_bytes(hlen_buf) as usize;
        let mut hbuf = vec![0u8; hlen];
        file.read_exact(&mut hbuf)?;
        let v: serde_json::Value = serde_json::from_slice(&hbuf)
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let obj = v.as_object().ok_or_else(|| anyhow!("safetensors header not an object"))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, mv) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = mv.get("dtype").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let shape: Vec<usize> = mv
                .get("shape")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|n| n.as_u64().map(|u| u as usize)).collect())
                .unwrap_or_default();
            let offs = mv
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow!("missing data_offsets for {k}"))?;
            let o0 = offs[0].as_u64().unwrap_or(0);
            let o1 = offs[1].as_u64().unwrap_or(0);
            tensors.insert(k.clone(), TensorMeta { dtype, shape, off: o0, len: (o1 - o0) as usize });
        }
        Ok(Self { file, data_base: 8 + hlen as u64, tensors })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors.get(name).ok_or_else(|| anyhow!("DSpark safetensors missing tensor '{name}'"))
    }

    fn read_range(&mut self, name: &str, byte_off: u64, byte_len: usize) -> Result<Vec<u8>> {
        let m = self.meta(name)?;
        ensure!(
            byte_off + (byte_len as u64) <= m.len as u64,
            "tensor '{name}' read [{byte_off}..+{byte_len}] out of bounds ({})",
            m.len
        );
        self.file.seek(SeekFrom::Start(self.data_base + m.off + byte_off))?;
        let mut buf = vec![0u8; byte_len];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_all(&mut self, name: &str) -> Result<Vec<u8>> {
        let len = self.meta(name)?.len;
        self.read_range(name, 0, len)
    }
}

fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn load_bf16_vec(st: &mut SingleSafetensors, dev: &Arc<CudaDevice>, name: &str) -> Result<CudaSlice<u16>> {
    let raw = st.read_all(name)?;
    Ok(dev.htod_sync_copy(&bytes_to_u16(&raw))?)
}

fn load_bf16_scalar_f32(st: &mut SingleSafetensors, name: &str) -> Result<f32> {
    let dtype = st.meta(name)?.dtype.clone();
    let raw = st.read_all(name)?;
    if dtype == "F32" {
        ensure!(raw.len() == 4, "{name}: expected 4 bytes F32");
        Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    } else if dtype == "BF16" {
        ensure!(raw.len() == 2, "{name}: expected 2 bytes BF16");
        let bits = u16::from_le_bytes([raw[0], raw[1]]);
        Ok(f32::from_bits((bits as u32) << 16))
    } else {
        anyhow::bail!("{name}: unsupported scalar dtype {dtype}");
    }
}

/// Polymorphic loader for one DSpark linear projection (ModelOpt NVFP4 `.weight/.weight_scale/.weight_scale_2`,
/// EXL3-K6 `.trellis/.suh/.svh/.mul1`, or BF16 `.weight`), with optional row (`out`) or column (`in`) TP sharding.
fn load_linear(
    st: &mut SingleSafetensors,
    dev: &Arc<CudaDevice>,
    prefix: &str,
    row_range: Option<(usize, usize)>,
    col_range: Option<(usize, usize)>,
) -> Result<LinearWeight> {
    let w_key = format!("{prefix}.weight");
    let ws_key = format!("{prefix}.weight_scale");
    let ws2_key = format!("{prefix}.weight_scale_2");
    if st.has(&w_key) && st.has(&ws_key) && st.has(&ws2_key) {
        let (disk_n, disk_k) = {
            let mw = st.meta(&w_key)?;
            ensure!(mw.shape.len() == 2 && mw.dtype == "U8", "{w_key}: expected 2D U8 NVFP4");
            let ms = st.meta(&ws_key)?;
            ensure!(
                ms.shape == [mw.shape[0], mw.shape[1] / 8],
                "{ws_key}: shape {:?} != [{}, {}]",
                ms.shape,
                mw.shape[0],
                mw.shape[1] / 8
            );
            (mw.shape[0], mw.shape[1] * 2)
        };
        let (r0, r1) = row_range.unwrap_or((0, disk_n));
        let (c0, c1) = col_range.unwrap_or((0, disk_k));
        let want_n = r1 - r0;
        let want_k = c1 - c0;
        ensure!(
            want_n % 16 == 0 && want_k % 64 == 0 && c0 % 16 == 0 && c1 % 16 == 0,
            "{prefix}: NVFP4 slice must satisfy N%16==0, K%64==0, c%16==0 (got rows {r0}..{r1}, cols {c0}..{c1})"
        );
        let disk_k2 = disk_k / 2;
        let disk_k16 = disk_k / 16;
        let want_k2 = want_k / 2;
        let want_k16 = want_k / 16;
        let codes = if c0 == 0 && c1 == disk_k {
            st.read_range(&w_key, (r0 * disk_k2) as u64, want_n * disk_k2)?
        } else {
            let raw = st.read_range(&w_key, (r0 * disk_k2) as u64, want_n * disk_k2)?;
            let mut out = vec![0u8; want_n * want_k2];
            let c0_b = c0 / 2;
            let c1_b = c1 / 2;
            for r in 0..want_n {
                out[r * want_k2..(r + 1) * want_k2]
                    .copy_from_slice(&raw[r * disk_k2 + c0_b..r * disk_k2 + c1_b]);
            }
            out
        };
        let scales = if c0 == 0 && c1 == disk_k {
            st.read_range(&ws_key, (r0 * disk_k16) as u64, want_n * disk_k16)?
        } else {
            let raw = st.read_range(&ws_key, (r0 * disk_k16) as u64, want_n * disk_k16)?;
            let mut out = vec![0u8; want_n * want_k16];
            let c0_s = c0 / 16;
            let c1_s = c1 / 16;
            for r in 0..want_n {
                out[r * want_k16..(r + 1) * want_k16]
                    .copy_from_slice(&raw[r * disk_k16 + c0_s..r * disk_k16 + c1_s]);
            }
            out
        };
        let gs = load_bf16_scalar_f32(st, &ws2_key)?;
        ensure!(gs.is_finite() && gs > 0.0, "{ws2_key}: invalid weight_scale_2={gs}");
        let mut w_frag = vec![0u8; codes.len()];
        let mut s_frag = vec![0u8; scales.len()];
        nv4_frag_into(&codes, &scales, want_n, want_k, &mut w_frag, &mut s_frag);
        return Ok(LinearWeight::Nvfp4 {
            w: WeightBuf::upload(dev, None, &w_frag)?,
            s: dev.htod_sync_copy(&s_frag)?,
            gs,
            in_features: want_k,
            out_features: want_n,
        });
    }

    let tr_key = format!("{prefix}.trellis");
    if st.has(&tr_key) {
        let suh_key = format!("{prefix}.suh");
        let svh_key = format!("{prefix}.svh");
        let codebook = if st.has(&format!("{prefix}.mcg")) {
            Codebook::Mcg
        } else {
            Codebook::Mul1
        };
        let (disk_k, disk_n, words_u16) = {
            let m = st.meta(&tr_key)?;
            ensure!(m.shape.len() == 3, "{tr_key}: expected 3D trellis");
            (m.shape[0] * 16, m.shape[1] * 16, m.shape[2])
        };
        let bits = words_u16 / 16;
        let words_u32 = words_u16 / 2;
        let (c0, c1) = col_range.unwrap_or((0, disk_k));
        let (r0, r1) = row_range.unwrap_or((0, disk_n));
        let want_k = c1 - c0;
        let want_n = r1 - r0;
        ensure!(
            c0 % 128 == 0 && c1 % 128 == 0 && r0 % 128 == 0 && r1 % 128 == 0,
            "{prefix}: EXL3 slice must be 128-aligned (cols {c0}..{c1}, rows {r0}..{r1})"
        );
        let kb0 = c0 / 16;
        let kb1 = c1 / 16;
        let nb0 = r0 / 16;
        let nb1 = r1 / 16;
        let disk_nb = disk_n / 16;
        let tile_bytes = (words_u16 * 2) as u64;

        let tr_u32 = if kb0 == 0 && kb1 == disk_k / 16 && nb0 == 0 && nb1 == disk_nb {
            bytes_to_u32(&st.read_all(&tr_key)?)
        } else if nb0 == 0 && nb1 == disk_nb {
            let off = ((kb0 * disk_nb) as u64) * tile_bytes;
            let len = (kb1 - kb0) * disk_nb * (tile_bytes as usize);
            bytes_to_u32(&st.read_range(&tr_key, off, len)?)
        } else {
            let mut out = vec![0u32; (kb1 - kb0) * (nb1 - nb0) * words_u32];
            let span_bytes = (nb1 - nb0) * (tile_bytes as usize);
            for kb in kb0..kb1 {
                let off = ((kb * disk_nb + nb0) as u64) * tile_bytes;
                let row_raw = st.read_range(&tr_key, off, span_bytes)?;
                let dst = (kb - kb0) * (nb1 - nb0) * words_u32;
                for (j, chunk) in row_raw.chunks_exact(4).enumerate() {
                    out[dst + j] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            out
        };
        let suh_raw = st.read_range(&suh_key, (c0 * 2) as u64, want_k * 2)?;
        let svh_raw = st.read_range(&svh_key, (r0 * 2) as u64, want_n * 2)?;
        return Ok(LinearWeight::Exl3 {
            trellis: dev.htod_sync_copy(&tr_u32)?,
            suh: dev.htod_sync_copy(&bytes_to_u16(&suh_raw))?,
            svh: dev.htod_sync_copy(&bytes_to_u16(&svh_raw))?,
            in_features: want_k,
            out_features: want_n,
            bits,
            codebook,
        });
    }

    let w_key = format!("{prefix}.weight");
    let (disk_n, disk_k) = {
        let m = st.meta(&w_key)?;
        ensure!(m.shape.len() == 2 && m.dtype == "BF16", "{w_key}: expected 2D BF16");
        (m.shape[0], m.shape[1])
    };
    let (r0, r1) = row_range.unwrap_or((0, disk_n));
    let (c0, c1) = col_range.unwrap_or((0, disk_k));
    let want_n = r1 - r0;
    let want_k = c1 - c0;

    let w_u16 = if c0 == 0 && c1 == disk_k {
        let raw = st.read_range(&w_key, (r0 * disk_k * 2) as u64, want_n * disk_k * 2)?;
        bytes_to_u16(&raw)
    } else {
        // Column slice: read row range once and extract [c0..c1] per row
        let raw = st.read_range(&w_key, (r0 * disk_k * 2) as u64, want_n * disk_k * 2)?;
        let full = bytes_to_u16(&raw);
        let mut out = vec![0u16; want_n * want_k];
        for r in 0..want_n {
            out[r * want_k..(r + 1) * want_k]
                .copy_from_slice(&full[r * disk_k + c0..r * disk_k + c1]);
        }
        out
    };
    Ok(LinearWeight::Bf16 {
        weight: dev.htod_sync_copy(&w_u16)?,
        in_features: want_k,
        out_features: want_n,
    })
}

pub struct DsparkLayerWeights {
    pub input_layernorm: CudaSlice<u16>,          // [H]
    pub post_attention_layernorm: CudaSlice<u16>, // [H]
    pub q_norm: CudaSlice<u16>,                   // [64]
    pub k_norm: CudaSlice<u16>,                   // [64]
    pub q_proj: LinearWeight,                     // [q_local * 64, H]
    pub k_proj: LinearWeight,                     // [kv_local * 64, H]
    pub v_proj: LinearWeight,                     // [kv_local * 64, H]
    pub o_proj: LinearWeight,                     // [H, q_local * 64]
    pub gate_proj: LinearWeight,                  // [inter_local, H]
    pub up_proj: LinearWeight,                    // [inter_local, H]
    pub down_proj: LinearWeight,                  // [H, inter_local]
}

pub struct DsparkWeights {
    pub cfg: DsparkConfig,
    pub q_heads_local: usize,
    pub kv_heads_local: usize,
    pub inter_local: usize,
    pub fc_in_start: usize,
    pub fc_in_local: usize,
    pub is_exl3: bool,
    pub is_nvfp4: bool,
    pub fc: LinearWeight,                  // [H, (n_taps * H) / world] (col-sharded!)
    pub hidden_norm: CudaSlice<u16>,       // [H]
    pub norm: CudaSlice<u16>,              // [H]
    pub layers: Vec<DsparkLayerWeights>,   // 5 layers
    pub markov_w1: CudaSlice<u16>,         // [V, R] BF16 (replicated)
    pub markov_w2: LinearWeight,           // [v_local, R] BF16 or EXL3 (row-sharded matching rank.v0..v1!)
    /// Temporary full `[V, R]` BF16 `markov_w2` loaded on rank 0 before one-shot GPU quantization
    /// to row-wise scaled FP8 E4M3 (`markov_w2_full_fp8`, `83.9 MB` = `2x` smaller than `167.8 MB` BF16).
    pub markov_w2_full_bf16: Option<CudaSlice<u16>>,
    /// Row-wise scaled OCP FP8 E4M3 `markov_w2` `[V, R]` on rank 0 (`83.9 MB` vs `167.8 MB` BF16).
    pub markov_w2_full_fp8: Option<CudaSlice<u8>>,
    /// Per-row FP32 dequant scales `[V]` (`amax / 448.0`) for `markov_w2_full_fp8`.
    pub markov_w2_full_scale: Option<CudaSlice<f32>>,
    pub conf_w: Option<CudaSlice<u16>>,    // [H + R] BF16
    pub conf_b: f32,
}

impl DsparkWeights {
    pub fn load(dir: &Path, dev: &Arc<CudaDevice>, rank: &Rank) -> Result<Self> {
        let cfg = DsparkConfig::load(dir)?;
        let w = rank.world;
        let r = rank.rank;
        ensure!(cfg.num_attention_heads % w == 0, "DSpark q_heads {} % world {} != 0", cfg.num_attention_heads, w);
        ensure!(cfg.num_key_value_heads % w == 0, "DSpark kv_heads {} % world {} != 0", cfg.num_key_value_heads, w);
        ensure!(cfg.intermediate_size % w == 0, "DSpark inter {} % world {} != 0", cfg.intermediate_size, w);
        let fc_in_total = cfg.n_taps() * cfg.hidden_size;
        ensure!(fc_in_total % w == 0, "DSpark fc_in {} % world {} != 0", fc_in_total, w);

        let q_heads_local = cfg.num_attention_heads / w;
        let kv_heads_local = cfg.num_key_value_heads / w;
        let inter_local = cfg.intermediate_size / w;
        let fc_in_local = fc_in_total / w;
        let fc_in_start = r * fc_in_local;

        let q0 = r * q_heads_local * cfg.head_dim;
        let q1 = q0 + q_heads_local * cfg.head_dim;
        let kv0 = r * kv_heads_local * cfg.head_dim;
        let kv1 = kv0 + kv_heads_local * cfg.head_dim;
        let m0 = r * inter_local;
        let m1 = m0 + inter_local;

        let st_path = dir.join("model.safetensors");
        let mut st = SingleSafetensors::open(&st_path)?;
        let is_exl3 = st.has("fc.trellis");
        let is_nvfp4 = st.has("fc.weight_scale_2");

        let fc = load_linear(&mut st, dev, "fc", None, Some((fc_in_start, fc_in_start + fc_in_local)))?;
        let hidden_norm = load_bf16_vec(&mut st, dev, "hidden_norm.weight")?;
        let norm = load_bf16_vec(&mut st, dev, "norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(DsparkLayerWeights {
                input_layernorm: load_bf16_vec(&mut st, dev, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: load_bf16_vec(&mut st, dev, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: load_bf16_vec(&mut st, dev, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16_vec(&mut st, dev, &format!("{p}.self_attn.k_norm.weight"))?,
                q_proj: load_linear(&mut st, dev, &format!("{p}.self_attn.q_proj"), Some((q0, q1)), None)?,
                k_proj: load_linear(&mut st, dev, &format!("{p}.self_attn.k_proj"), Some((kv0, kv1)), None)?,
                v_proj: load_linear(&mut st, dev, &format!("{p}.self_attn.v_proj"), Some((kv0, kv1)), None)?,
                o_proj: load_linear(&mut st, dev, &format!("{p}.self_attn.o_proj"), None, Some((q0, q1)))?,
                gate_proj: load_linear(&mut st, dev, &format!("{p}.mlp.gate_proj"), Some((m0, m1)), None)?,
                up_proj: load_linear(&mut st, dev, &format!("{p}.mlp.up_proj"), Some((m0, m1)), None)?,
                down_proj: load_linear(&mut st, dev, &format!("{p}.mlp.down_proj"), None, Some((m0, m1)))?,
            });
        }

        let markov_w1 = load_bf16_vec(&mut st, dev, "markov_head.markov_w1.weight")?;
        let markov_w2 = load_linear(&mut st, dev, "markov_head.markov_w2", Some((rank.v0, rank.v1)), None)?;
        let markov_w2_full_bf16 = if rank.rank == 0 && st.has("markov_head.markov_w2.weight") {
            Some(load_bf16_vec(&mut st, dev, "markov_head.markov_w2.weight")?)
        } else {
            None
        };
        let (conf_w, conf_b) = if cfg.enable_confidence_head && st.has("confidence_head.proj.weight") {
            let cw = load_bf16_vec(&mut st, dev, "confidence_head.proj.weight")?;
            let cb = if st.has("confidence_head.proj.bias") {
                load_bf16_scalar_f32(&mut st, "confidence_head.proj.bias")?
            } else {
                0.0f32
            };
            (Some(cw), cb)
        } else {
            (None, 0.0f32)
        };

        // Drop clean page-cache pages on UMA before serving starts
        crate::cluster::evict_dir_page_cache(dir);
        crate::dsv41::tp::mem::trim(dev);

        Ok(Self {
            cfg,
            q_heads_local,
            kv_heads_local,
            inter_local,
            fc_in_start,
            fc_in_local,
            is_exl3,
            is_nvfp4,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2,
            markov_w2_full_bf16,
            markov_w2_full_fp8: None,
            markov_w2_full_scale: None,
            conf_w,
            conf_b,
        })
    }

    /// Load a row slice `[v0, v1)` of `markov_head.markov_w2` (used on rank 0 at startup to
    /// materialize EXL3-K6 `markov_w2` into `[V, R]` BF16 for zero-RDMA Shortlist Markov).
    pub fn load_markov_w2_slice(
        dir: &Path,
        dev: &Arc<CudaDevice>,
        v0: usize,
        v1: usize,
    ) -> Result<LinearWeight> {
        let st_path = dir.join("model.safetensors");
        let mut st = SingleSafetensors::open(&st_path)?;
        load_linear(&mut st, dev, "markov_head.markov_w2", Some((v0, v1)), None)
    }
}
