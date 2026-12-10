//! `kimi31::pack` — Multi-core-aware safetensors directory reader & tensor inventory verifier.
//!
//! Supports:
//!   - `wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` (`model.k6.safetensors.index.json` /
//!     `model.k8.safetensors.index.json` / `model.safetensors.index.json` via `CoreView`)
//!   - `bullix/kimi-k3.1-pro-exl3-1.0bpw` (`model.safetensors.index.json`, `mul1`)
//!   - Native MXFP4 packs (`model.safetensors.index.json`, `weight_packed` + `weight_scale`)
//!   - Pre-shipped per-rank shard directories (`gb10_shard.json` + local `model.safetensors.index.json`).

use super::config::{CoreView, Kimi31Config};
use crate::exl3::{Codebook, ShardReader};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// UMA-friendly 512 MiB prefetch window (matches `exl3::PREFETCH_WINDOW_UMA` / PR #54).
const KIMI31_PREFETCH_WINDOW_UMA: u64 = 512 << 20;

/// Metadata for a single tensor in a safetensors shard.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub file: PathBuf,
    pub shard_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub data_len: u64,
}

/// Detected per-linear storage kind inside a Kimi-K3.1 checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearStorage {
    Exl3 { codebook: Codebook, bits: usize },
    Nvfp4,
    Bf16,
    Mxfp4,
}

/// Indexed Kimi-K3.1 checkpoint directory (bound to one selected `CoreView`),
/// backed by `ShardReader` (`io_uring` / cached FDs + `POSIX_FADV_DONTNEED` UMA page-cache control).
pub struct Kimi31Pack {
    pub dir: PathBuf,
    pub cfg: Kimi31Config,
    pub tensors: HashMap<String, TensorInfo>,
    pub shard_files: Vec<PathBuf>,
    reader: ShardReader,
}

impl Kimi31Pack {
    pub fn open(dir: &Path, requested_view: Option<CoreView>) -> Result<Self> {
        let cfg = Kimi31Config::load(dir, requested_view)?;
        let shard_files = discover_shard_files(dir, &cfg.index_path)?;
        ensure!(!shard_files.is_empty(), "no safetensors shards found for {}", dir.display());

        let mut tensors = HashMap::new();
        for sf in &shard_files {
            read_safetensors_header(dir, sf, &mut tensors)?;
        }
        if cfg.pack_format.is_tfq5() {
            ensure!(
                dir.join("pw_v5_tables.bin").is_file(),
                "kimi31 AsymTfq5 pack missing pw_v5_tables.bin in {}",
                dir.display()
            );
            ensure!(
                dir.join("moe_L01.tffp5").is_file(),
                "kimi31 AsymTfq5 pack missing moe_L01.tffp5 in {}",
                dir.display()
            );
        }
        let reader = ShardReader::with_window(&dir.to_string_lossy(), KIMI31_PREFETCH_WINDOW_UMA);
        Ok(Self {
            dir: dir.to_path_buf(),
            cfg,
            tensors,
            shard_files,
            reader,
        })
    }

    /// Release Linux page-cache pages held by already-read shards (keeps UMA MemAvailable clean).
    pub fn evict_cache(&self) {
        self.reader.evict_all();
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("kimi31 pack missing tensor '{name}'"))
    }

    /// Detect how linear projection `prefix` (e.g. `language_model.model.layers.1.self_attn.q_proj`) is stored.
    pub fn linear_storage(&self, prefix: &str) -> Result<LinearStorage> {
        let tr = format!("{prefix}.trellis");
        if let Some(ti) = self.tensors.get(&tr) {
            ensure!(ti.shape.len() == 3, "{tr}: expected 3D [kb, nb, 16*bits], got {:?}", ti.shape);
            let words = ti.shape[2];
            ensure!(words % 16 == 0, "{tr}: last dim {words} must be 16*bits");
            let bits = words / 16;
            let codebook = if self.has(&format!("{prefix}.mcg")) {
                Codebook::Mcg
            } else if self.has(&format!("{prefix}.mul1")) {
                Codebook::Mul1
            } else {
                self.cfg.pack_format.codebook().unwrap_or(Codebook::Mcg)
            };
            return Ok(LinearStorage::Exl3 { codebook, bits });
        }
        if self.has(&format!("{prefix}.weight"))
            && self.has(&format!("{prefix}.weight_scale"))
            && self.has(&format!("{prefix}.weight_scale_2"))
        {
            return Ok(LinearStorage::Nvfp4);
        }
        if self.has(&format!("{prefix}.weight_packed")) && self.has(&format!("{prefix}.weight_scale")) {
            return Ok(LinearStorage::Mxfp4);
        }
        if self.has(&format!("{prefix}.weight")) {
            return Ok(LinearStorage::Bf16);
        }
        bail!("kimi31 pack: projection '{prefix}' has neither .trellis, ModelOpt NVFP4, .weight_packed, nor .weight")
    }

    /// Read raw tensor bytes from disk via `ShardReader` (cached FDs + UMA page-cache window).
    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        self.reader
            .read_bytes_at(&ti.shard_name, ti.data_offset, ti.data_len as usize, name)
    }

    /// Read a byte sub-range of a tensor via `ShardReader` without loading the whole tensor into RAM.
    pub fn read_raw_range(&self, name: &str, rel_off: u64, len: usize) -> Result<Vec<u8>> {
        let ti = self.info(name)?;
        ensure!(
            rel_off + (len as u64) <= ti.data_len,
            "read_raw_range {name}: {rel_off}+{len} > {}",
            ti.data_len
        );
        self.reader
            .read_bytes_at(&ti.shard_name, ti.data_offset + rel_off, len, name)
    }

    /// Read a BF16/F16/U16 tensor as raw `Vec<u16>` bit patterns.
    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let raw = self.read_raw(name)?;
        ensure!(raw.len() % 2 == 0, "read_u16 {name}: odd byte length {}", raw.len());
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Read a 1D/ND BF16 or F32 tensor as `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.info(name)?;
        let raw = self.read_raw(name)?;
        match ti.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => bail!("read_f32({name}): unsupported dtype {other}"),
        }
    }

    /// Total payload bytes across all indexed tensors for the selected view.
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.data_len).sum()
    }

    /// Census summary for `--probe-kimi31-pack`.
    pub fn census_report(&self) -> String {
        let mut by_dtype: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for ti in self.tensors.values() {
            let e = by_dtype.entry(ti.dtype.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += ti.data_len;
        }
        let gib = self.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let mut out = format!(
            "KIMI31_PACK_OK dir={} format={} layers={} (kda={} dsa={}) hidden={} experts={} topk={} attn_res_blk={} shards={} tensors={} payload={:.2} GiB\n",
            self.dir.display(),
            self.cfg.pack_format.label(),
            self.cfg.num_hidden_layers,
            self.cfg.kda.kda_layers.len(),
            self.cfg.dsa.dsa_layers.len(),
            self.cfg.hidden_size,
            self.cfg.num_experts,
            self.cfg.num_experts_per_token,
            self.cfg.attn_res_block_size,
            self.shard_files.len(),
            self.tensors.len(),
            gib
        );
        for (dt, (cnt, bytes)) in by_dtype {
            out.push_str(&format!(
                "  dtype={dt:6} count={cnt:7} bytes={:.2} GiB\n",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        if self.cfg.pack_format.is_tfq5() {
            let mut n_tfp5 = 0usize;
            let mut tfp5_bytes = 0u64;
            for l in 1..self.cfg.num_hidden_layers {
                let p = super::tfq5::tfq5_layer_path(&self.dir, l);
                if let Ok(md) = std::fs::metadata(&p) {
                    n_tfp5 += 1;
                    tfp5_bytes += md.len();
                }
            }
            out.push_str(&format!(
                "  tfq5_layers={n_tfp5} bytes={:.2} GiB (pw_v5_tables.bin present)\n",
                tfp5_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        out
    }
}

/// Discover the exact safetensors files referenced by `index_path` (critical for multi-core packs so we
/// only index the selected core view's shards, never colliding across `original`/`k6`/`k8`!).
pub fn discover_shard_files(dir: &Path, index_path: &Path) -> Result<Vec<PathBuf>> {
    if index_path.is_file() {
        let raw = std::fs::read_to_string(index_path)
            .with_context(|| format!("reading {}", index_path.display()))?;
        let v: Value = serde_json::from_str(&raw)?;
        let wm = v
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("{}: missing weight_map", index_path.display()))?;
        let mut names: BTreeMap<String, ()> = BTreeMap::new();
        for val in wm.values() {
            if let Some(s) = val.as_str() {
                names.insert(s.to_string(), ());
            }
        }
        let mut files = Vec::with_capacity(names.len());
        for name in names.keys() {
            let p = dir.join(name);
            ensure!(p.is_file(), "index {} references missing shard {}", index_path.display(), p.display());
            files.push(p);
        }
        return Ok(files);
    }

    // Fallback: single-file or unindexed directory
    let mut files = Vec::new();
    for ent in std::fs::read_dir(dir)? {
        let p = ent?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

/// Parse just the JSON header of one `.safetensors` file (zero payload reads).
pub fn read_safetensors_header(dir: &Path, path: &Path, out: &mut HashMap<String, TensorInfo>) -> Result<()> {
    let shard_name = path
        .strip_prefix(dir)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned();
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    ensure!(hdr_len < 512 * 1024 * 1024, "absurd safetensors header len {hdr_len} in {}", path.display());
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)?;
    let hdr: Value = serde_json::from_slice(&hdr_bytes)?;
    let obj = hdr.as_object().ok_or_else(|| anyhow::anyhow!("non-object header in {}", path.display()))?;
    let base_off = 8u64 + hdr_len;
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v.get("dtype").and_then(Value::as_str).unwrap_or("U8").to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow::anyhow!("missing data_offsets for {k}"))?;
        let s = offs[0].as_u64().unwrap_or(0);
        let e = offs[1].as_u64().unwrap_or(0);
        out.insert(
            k.clone(),
            TensorInfo {
                file: path.to_path_buf(),
                shard_name: shard_name.clone(),
                dtype,
                shape,
                data_offset: base_off + s,
                data_len: e.saturating_sub(s),
            },
        );
    }
    Ok(())
}

/// Byte size of one element of a safetensors dtype string.
pub fn dtype_bytes(dt: &str) -> usize {
    match dt {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        _ => 1,
    }
}
