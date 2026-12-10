//! qwen4_exp (Qwen3.8-Flash-Next) PLE — the hashed n-gram embedding table.
//!
//! The PLE layer looks up, for every token, `ngram_heads` rows of a 320M-row table, indexed by
//! hashes of the token's 2-gram and 3-gram contexts (the current token plus the 1–2 preceding ones,
//! with an EOS-resets-the-context rule). This module owns everything that is NOT a GPU kernel:
//!
//!   * the hash (`PleHash`): splitmix64-seeded per-position multipliers, the per-head prime vocab
//!     sizes and offsets, and the EOS context rule — a line-by-line transcription of
//!     `Qwen4ExpTextNGramEmbedding` (modeling_qwen4_exp.py). The device kernel `ple_hash_b`
//!     computes the same ids from the same tables; this host version is the reference for it AND
//!     the producer of row ids when the table is offloaded to SSD;
//!   * the on-disk table produced by `--quantize` (`ple_ngram_nvfp4.bin` + `.json`, see
//!     `quant::quantize_ple_rows`): 96-B NVFP4 row records, one reciprocal global scale per source
//!     shard;
//!   * the SSD reader (`PleSsd`): `pread` of the requested records, fanned out over threads, into
//!     a host staging buffer the GPU dequantizes. Random 96-B reads: 16 per decode token, N*16 per
//!     prefill chunk — the NVMe page cache keeps the hot rows.

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::Path;

const MASK64: u128 = (1u128 << 64) - 1;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let mut v = v.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// `_build_layer_multipliers`: one odd multiplier per n-gram position, bounded so token*mult never
/// exceeds i64::MAX (the reference multiplies in int64 and never wraps — see the assert below).
pub fn layer_multipliers(unigram_vocab: u64, ngram_size: usize, ple_layer_index: u64, seed: u64) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size).map(|i| {
        let v = ((base_seed as u128 + (SPLITMIX_GAMMA as u128) * (i as u128 + 1)) & MASK64) as u64;
        (2 * (splitmix64(v) % half_bound) + 1) as i64
    }).collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 { return false; }
    if v % 2 == 0 { return v == 2; }
    let mut d = 3u64;
    while d * d <= v { if v % d == 0 { return false; } d += 2; }
    true
}

/// `_find_nth_prime_after(start, count)`: the count-th prime strictly greater than `start`.
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count { p += 1; while !is_prime(p) { p += 1; } }
    p
}

/// The n-gram hash tables for one PLE layer.
#[derive(Clone, Debug)]
pub struct PleHash {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<i64>,     // [ngram_size]
    pub head_vocab: Vec<i64>,      // [ngram_heads]
    pub head_offset: Vec<i64>,     // [ngram_heads]
    pub total_rows: usize,         // padded to the config divisor
    pub eos: i32,
}

impl PleHash {
    pub fn new(cfg: &crate::qwen::Config) -> Self {
        let ngram_size = cfg.ple_ngram_size;
        let heads = cfg.ple_heads();
        let mut head_vocab = Vec::with_capacity(heads);
        let mut head_offset = Vec::with_capacity(heads);
        let mut total = 0u64;
        // Primes are consecutive: p_{k+1} = next prime after p_k, so walk once instead of k times.
        let mut p = cfg.ple_vocab_base as u64 - 1;
        for _ in 0..heads {
            p = nth_prime_after(p, 1);
            head_vocab.push(p as i64);
            head_offset.push(total as i64);
            total += p;
        }
        let div = cfg.ple_vocab_divisor as u64;
        let total_rows = (total.div_ceil(div) * div) as usize;
        Self {
            ngram_size, heads_per_ngram: cfg.ple_heads_per_ngram,
            multipliers: layer_multipliers(cfg.vocab_size as u64, ngram_size, 0, cfg.ple_seed),
            head_vocab, head_offset, total_rows, eos: cfg.eos_token_id as i32,
        }
    }

    pub fn ngram_heads(&self) -> usize { self.head_vocab.len() }

    /// The i64 table the device kernel reads: [multipliers | head_vocab | head_offset].
    pub fn device_table(&self) -> Vec<i64> {
        let mut t = self.multipliers.clone();
        t.extend_from_slice(&self.head_vocab);
        t.extend_from_slice(&self.head_offset);
        t
    }

    /// Row ids for one token. `ctx` is the token's context OLDEST FIRST, `ngram_size` long, ending
    /// with the token itself (`ctx[ngram_size-1]`); missing history is EOS. The EOS rule of
    /// `_shift_right_ignore_eos`: the token `p` positions back is replaced by EOS if any token in
    /// positions [i-p, i-1] is EOS (an EOS resets the n-gram context of everything after it).
    pub fn row_ids(&self, ctx: &[i32], out: &mut [i64]) {
        let n = self.ngram_size;
        debug_assert_eq!(ctx.len(), n);
        debug_assert_eq!(out.len(), self.ngram_heads());
        // shifted[p] = token p back (EOS-normalized)
        let mut shifted = [0i64; 8];
        shifted[0] = ctx[n - 1] as i64;
        let mut blocked = false;
        for p in 1..n {
            let t = ctx[n - 1 - p];
            if t == self.eos { blocked = true; }
            shifted[p] = if blocked { self.eos as i64 } else { t as i64 };
        }
        for ng in 2..=n {
            let start = (ng - 2) * self.heads_per_ngram;
            let mut mixed: i64 = shifted[0].wrapping_mul(self.multipliers[0]);
            for p in 1..ng { mixed ^= shifted[p].wrapping_mul(self.multipliers[p]); }
            for j in 0..self.heads_per_ngram {
                let h = start + j;
                out[h] = mixed.rem_euclid(self.head_vocab[h]) + self.head_offset[h];
            }
        }
    }
}

/// `ple_ngram_nvfp4.json` — the quantizer's table sidecar.
#[derive(Clone, Debug)]
pub struct PleTableMeta {
    pub file: std::path::PathBuf,
    pub dim: usize,
    pub record_bytes: usize,
    pub num_shards: usize,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub shard_global_scales: Vec<f32>,
}

impl PleTableMeta {
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let p = model_dir.join("ple_ngram_nvfp4.json");
        let raw = std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("{}: {e} (quantize with `pletable:nvfp4`)", p.display()))?;
        let j: serde_json::Value = serde_json::from_str(&raw)?;
        anyhow::ensure!(j["format"].as_str() == Some("ple-rows-nvfp4-v1"), "unknown PLE table format {:?}", j["format"]);
        anyhow::ensure!(j["complete"].as_bool() == Some(true), "PLE table is marked INCOMPLETE (smoke-run artifact?)");
        let scales: Vec<f32> = j["shard_global_scales"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let m = Self {
            file: model_dir.join(j["file"].as_str().unwrap_or("ple_ngram_nvfp4.bin")),
            dim: j["dim"].as_u64().unwrap() as usize,
            record_bytes: j["record_bytes"].as_u64().unwrap() as usize,
            num_shards: j["num_shards"].as_u64().unwrap() as usize,
            rows_per_shard: j["rows_per_shard"].as_u64().unwrap() as usize,
            total_rows: j["total_rows"].as_u64().unwrap() as usize,
            shard_global_scales: scales,
        };
        anyhow::ensure!(m.shard_global_scales.len() == m.num_shards, "PLE sidecar: scale count != shard count");
        let exp_rb = crate::quant::ple_nvfp4_rec_bytes(m.dim);
        anyhow::ensure!(m.dim > 0 && m.dim % crate::quant::BLOCK == 0 && m.record_bytes == exp_rb && m.record_bytes <= 128,
                        "PLE sidecar geometry {}x{} unsupported (expected {}x{exp_rb})", m.dim, m.record_bytes, m.dim);
        let len = std::fs::metadata(&m.file)?.len();
        anyhow::ensure!(len == (m.total_rows * m.record_bytes) as u64,
                        "{}: {len} bytes, expected {}", m.file.display(), m.total_rows * m.record_bytes);
        Ok(m)
    }
}

/// Raw BF16 sharded PLE metadata discovered directly from `model.safetensors.index.json`
/// (`model.language_model.layers.{ple_layer}.ple.ple_embedding.shard_{0..N-1}.weight`), enabling
/// zero-conversion boot of raw Hugging Face BF16 `qwen4_moe` / `qwen4_exp` checkpoints.
#[derive(Clone, Debug)]
pub struct PleBf16ShardLoc {
    pub file: std::path::PathBuf,
    pub byte_offset: u64,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct PleBf16Meta {
    pub dim: usize,
    pub record_bytes: usize,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub shards: Vec<PleBf16ShardLoc>,
    pub is_fp8: bool,
    pub fp8_scale: f32,
}

impl PleBf16Meta {
    pub fn discover(model_dir: &Path, ple_layer: usize) -> anyhow::Result<Option<Self>> {
        use std::io::Read;
        use std::os::unix::fs::FileExt;
        let idx_path = model_dir.join("model.safetensors.index.json");
        if !idx_path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&idx_path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let Some(wm) = v.get("weight_map").and_then(|x| x.as_object()) else { return Ok(None); };
        let prefix_ng = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_");
        let prefix_direct = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.shard_");
        let mut by_idx: Vec<(usize, String, String)> = Vec::new();
        for (k, fv) in wm {
            if let Some(rest) = k.strip_prefix(&prefix_ng).or_else(|| k.strip_prefix(&prefix_direct)) {
                if let Some(num_s) = rest.strip_suffix(".weight") {
                    if let (Ok(idx), Some(fname)) = (num_s.parse::<usize>(), fv.as_str()) {
                        by_idx.push((idx, k.clone(), fname.to_string()));
                    }
                }
            }
        }
        if by_idx.is_empty() {
            return Ok(None);
        }
        by_idx.sort_by_key(|x| x.0);
        // Cache parsed headers per safetensors file so we read each file header at most once.
        let mut hdr_cache: HashMap<String, (u64, serde_json::Value)> = HashMap::new();
        fn ensure_hdr(hdr_cache: &mut HashMap<String, (u64, serde_json::Value)>, model_dir: &Path, fname: &str) -> anyhow::Result<()> {
            use std::io::Read;
            if !hdr_cache.contains_key(fname) {
                let p = model_dir.join(fname);
                let mut f = std::fs::File::open(&p)?;
                let mut lenb = [0u8; 8];
                f.read_exact(&mut lenb)?;
                let hlen = u64::from_le_bytes(lenb);
                anyhow::ensure!(hlen > 0 && hlen <= (1 << 28), "{}: bad safetensors header length {hlen}", p.display());
                let mut hbuf = vec![0u8; hlen as usize];
                f.read_exact(&mut hbuf)?;
                let hj: serde_json::Value = serde_json::from_slice(&hbuf)?;
                hdr_cache.insert(fname.to_string(), (8 + hlen, hj));
            }
            Ok(())
        }
        let mut shards = Vec::with_capacity(by_idx.len());
        let mut dim = 0usize;
        let mut rows_per_shard = 0usize;
        let mut total_rows = 0usize;
        let mut is_fp8: Option<bool> = None;
        for (expected, (idx, tname, fname)) in by_idx.into_iter().enumerate() {
            anyhow::ensure!(idx == expected, "PLE shards non-contiguous: expected {expected}, got {idx}");
            ensure_hdr(&mut hdr_cache, model_dir, &fname)?;
            let (data_base, hj) = &hdr_cache[&fname];
            let meta = hj.get(&tname).ok_or_else(|| anyhow::anyhow!("{fname}: missing header entry {tname}"))?;
            let dtype = meta["dtype"].as_str().unwrap_or("");
            let elem_bytes = match dtype {
                "BF16" => {
                    anyhow::ensure!(is_fp8 != Some(true), "{tname}: mixed BF16/FP8 PLE shards");
                    is_fp8 = Some(false);
                    2usize
                }
                "F8_E4M3" => {
                    anyhow::ensure!(is_fp8 != Some(false), "{tname}: mixed BF16/FP8 PLE shards");
                    is_fp8 = Some(true);
                    1usize
                }
                other => anyhow::bail!("{tname}: expected BF16 or F8_E4M3 PLE shard, got {other}"),
            };
            let shape = meta["shape"].as_array().ok_or_else(|| anyhow::anyhow!("{tname}: missing shape"))?;
            anyhow::ensure!(shape.len() == 2, "{tname}: expected 2D shape");
            let r = shape[0].as_u64().unwrap() as usize;
            let d = shape[1].as_u64().unwrap() as usize;
            let offs = meta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{tname}: missing data_offsets"))?;
            let off0 = offs[0].as_u64().unwrap();
            let off1 = offs[1].as_u64().unwrap();
            anyhow::ensure!((off1 - off0) as usize == r * d * elem_bytes, "{tname}: byte len mismatch");
            if dim == 0 {
                dim = d;
                rows_per_shard = r;
            } else {
                anyhow::ensure!(d == dim && r == rows_per_shard, "{tname}: inconsistent shard shape [{r}, {d}] vs [{rows_per_shard}, {dim}]");
            }
            total_rows += r;
            shards.push(PleBf16ShardLoc { file: model_dir.join(&fname), byte_offset: data_base + off0, rows: r });
        }
        let fp8 = is_fp8.unwrap_or(false);
        let fp8_scale = if fp8 {
            let skey = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale");
            let sfname = wm.get(&skey).and_then(|x| x.as_str())
                .ok_or_else(|| anyhow::anyhow!("FP8 PLE shards found but missing {skey} in weight_map"))?;
            ensure_hdr(&mut hdr_cache, model_dir, sfname)?;
            let (sbase, shj) = &hdr_cache[sfname];
            let smeta = shj.get(&skey).ok_or_else(|| anyhow::anyhow!("{sfname}: missing {skey}"))?;
            let sdt = smeta["dtype"].as_str().unwrap_or("");
            let soffs = smeta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{skey}: missing data_offsets"))?;
            let so0 = soffs[0].as_u64().unwrap();
            let so1 = soffs[1].as_u64().unwrap();
            let blen = (so1 - so0) as usize;
            let mut sb = vec![0u8; blen];
            std::fs::File::open(model_dir.join(sfname))?.read_exact_at(&mut sb, sbase + so0)?;
            let s = match sdt {
                "F32" if blen >= 4 => f32::from_le_bytes(sb[..4].try_into().unwrap()),
                "BF16" if blen >= 2 => half::bf16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                "F16" if blen >= 2 => half::f16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                other => anyhow::bail!("{skey}: unsupported dtype {other} ({blen} bytes)"),
            };
            anyhow::ensure!(s.is_finite() && s > 0.0, "{skey}: invalid fp8 scale {s}");
            s
        } else {
            1.0f32
        };
        let record_bytes = if fp8 { dim } else { dim * 2 };
        Ok(Some(Self { dim, record_bytes, rows_per_shard, total_rows, shards, is_fp8: fp8, fp8_scale }))
    }
}

/// SSD-resident raw BF16 sharded PLE reader (zero conversion needed for raw HF checkpoints).
pub struct PleBf16Ssd {
    files: Vec<std::fs::File>,
    /// When staged to local NVMe (`ple_cache`), holds the flat concatenated table + `flock(LOCK_SH)`.
    staged: Option<crate::ple_cache::StagedPleFile>,
    pub meta: PleBf16Meta,
    threads: usize,
    cache: parking_lot::Mutex<HashMap<i64, Vec<u8>>>,
    cache_cap: usize,
    pub stats: parking_lot::Mutex<PleSsdStats>,
}

impl PleBf16Ssd {
    pub fn open(meta: PleBf16Meta) -> anyhow::Result<Self> {
        let ranges: Vec<crate::ple_cache::ByteRangeSrc> = meta
            .shards
            .iter()
            .map(|s| crate::ple_cache::ByteRangeSrc {
                path: s.file.clone(),
                offset: s.byte_offset,
                len: (s.rows * meta.record_bytes) as u64,
            })
            .collect();
        let tag = if meta.is_fp8 { "qwen4-fp8" } else { "qwen4-bf16" };
        let staged = crate::ple_cache::stage_byte_ranges(
            tag,
            &ranges,
            &[
                meta.total_rows as u64,
                meta.dim as u64,
                meta.record_bytes as u64,
                meta.is_fp8 as u64,
            ],
        )?;
        let files = if staged.is_some() {
            Vec::new()
        } else {
            let mut v = Vec::with_capacity(meta.shards.len());
            for s in &meta.shards {
                v.push(std::fs::File::open(&s.file)?);
            }
            v
        };
        let threads = crate::opts::var(crate::opt!("ple-ssd-threads")).ok().and_then(|v| v.parse().ok()).unwrap_or(32usize).max(1);
        let cache_cap = crate::opts::var(crate::opt!("ple-ssd-cache-rows")).ok().and_then(|v| v.parse().ok()).unwrap_or(1usize << 17);
        Ok(Self {
            files, staged, meta, threads,
            cache: parking_lot::Mutex::new(HashMap::new()),
            cache_cap,
            stats: parking_lot::Mutex::new(PleSsdStats::default()),
        })
    }

    /// Path of the local NVMe staged flat file when active, or `None` when reading directly from shards.
    pub fn staged_path(&self) -> Option<&Path> {
        self.staged.as_ref().map(|s| s.path.as_path())
    }

    pub fn gather(&self, rows: &[i64], out: &mut [u8]) -> anyhow::Result<()> {
        let rb = self.meta.record_bytes;
        assert_eq!(out.len(), rows.len() * rb);
        let t0 = std::time::Instant::now();
        let mut hits = 0u64;
        let mut misses: Vec<(usize, i64)> = Vec::new();
        {
            let c = self.cache.lock();
            for (i, &r) in rows.iter().enumerate() {
                if let Some(rec) = c.get(&r) { out[i * rb..(i + 1) * rb].copy_from_slice(rec); hits += 1; }
                else { misses.push((i, r)); }
            }
        }
        if !misses.is_empty() {
            let total = self.meta.total_rows as i64;
            let rps = self.meta.rows_per_shard as i64;
            for &(_, r) in &misses { anyhow::ensure!(r >= 0 && r < total, "PLE BF16 row {r} out of range [0,{total})"); }
            let nthr = self.threads.min(misses.len());
            let per = misses.len().div_ceil(nthr);
            let files = &self.files;
            let staged_file = self.staged.as_ref().map(|s| &s.file);
            let shards = &self.meta.shards;
            let out_ptr = out.as_mut_ptr() as usize;
            let res: Vec<std::io::Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = misses.chunks(per).map(|chunk| {
                    sc.spawn(move || -> std::io::Result<()> {
                        use std::os::unix::io::AsRawFd;
                        if let Some(flat) = staged_file {
                            for &(_, r) in chunk {
                                unsafe { libc::posix_fadvise(flat.as_raw_fd(), r * rb as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                            }
                            for &(i, r) in chunk {
                                let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                                flat.read_exact_at(dst, r as u64 * rb as u64)?;
                            }
                        } else {
                            for &(_, r) in chunk {
                                let sidx = (r / rps) as usize;
                                let off = shards[sidx].byte_offset + ((r % rps) as u64) * (rb as u64);
                                unsafe { libc::posix_fadvise(files[sidx].as_raw_fd(), off as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                            }
                            for &(i, r) in chunk {
                                let sidx = (r / rps) as usize;
                                let off = shards[sidx].byte_offset + ((r % rps) as u64) * (rb as u64);
                                let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                                files[sidx].read_exact_at(dst, off)?;
                            }
                        }
                        Ok(())
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().expect("ple bf16 ssd thread")).collect()
            });
            for r in res { r?; }
            let mut c = self.cache.lock();
            if c.len() + misses.len() > self.cache_cap { c.clear(); }
            for &(i, r) in &misses {
                c.insert(r, out[i * rb..(i + 1) * rb].to_vec());
            }
        }
        let mut s = self.stats.lock();
        s.gathers += 1; s.rows += rows.len() as u64; s.cache_hits += hits;
        s.read_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }
}

/// SSD-resident PLE table: records are read on demand with `pread`. The file stays on disk; the
/// OS page cache is the only caching layer (the hot n-grams of a conversation are a few MB).
pub struct PleSsd {
    file: std::fs::File,
    /// Actual backing file path (local NVMe staged cache path when auto-staged from NAS/HDD, else `meta.file`).
    pub backing_path: std::path::PathBuf,
    pub meta: PleTableMeta,
    /// Reads in flight per gather: one thread per `rows_per_thread` records.
    threads: usize,
    /// Optional application-level cache of the last records (row -> record, first `record_bytes` valid).
    cache: parking_lot::Mutex<HashMap<i64, [u8; 128]>>,
    cache_cap: usize,
    pub stats: parking_lot::Mutex<PleSsdStats>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct PleSsdStats { pub gathers: u64, pub rows: u64, pub cache_hits: u64, pub read_ns: u64 }

impl PleSsd {
    pub fn open(meta: PleTableMeta) -> anyhow::Result<Self> {
        let total_bytes = (meta.total_rows * meta.record_bytes) as u64;
        let staged = crate::ple_cache::stage_single_file(
            "qwen4-nvfp4",
            &meta.file,
            total_bytes,
            &[meta.total_rows as u64, meta.dim as u64, meta.record_bytes as u64],
        )?;
        let (file, backing_path) = match staged {
            Some(s) => (s.file, s.path),
            None => (std::fs::File::open(&meta.file)?, meta.file.clone()),
        };
        let threads = crate::opts::var(crate::opt!("ple-ssd-threads")).ok().and_then(|v| v.parse().ok()).unwrap_or(32usize).max(1);
        let cache_cap = crate::opts::var(crate::opt!("ple-ssd-cache-rows")).ok().and_then(|v| v.parse().ok()).unwrap_or(1usize << 18);
        Ok(Self { file, backing_path, meta, threads, cache: parking_lot::Mutex::new(HashMap::new()), cache_cap,
                  stats: parking_lot::Mutex::new(PleSsdStats::default()) })
    }

    /// Read the records for `rows` into `out` (`rows.len() * meta.record_bytes` bytes), in order.
    pub fn gather(&self, rows: &[i64], out: &mut [u8]) -> anyhow::Result<()> {
        let rb = self.meta.record_bytes;
        assert_eq!(out.len(), rows.len() * rb);
        let t0 = std::time::Instant::now();
        let mut hits = 0u64;
        // 1. cache pass: fill what we have, collect the misses.
        let mut misses: Vec<(usize, i64)> = Vec::new();
        {
            let c = self.cache.lock();
            for (i, &r) in rows.iter().enumerate() {
                if let Some(rec) = c.get(&r) { out[i * rb..(i + 1) * rb].copy_from_slice(&rec[..rb]); hits += 1; }
                else { misses.push((i, r)); }
            }
        }
        // 2. pread the misses, fanned out over threads (each thread owns disjoint output rows).
        if !misses.is_empty() {
            let total = self.meta.total_rows as i64;
            for &(_, r) in &misses { anyhow::ensure!(r >= 0 && r < total, "PLE row {r} out of range [0,{total})"); }
            let nthr = self.threads.min(misses.len());
            let per = misses.len().div_ceil(nthr);
            let file = &self.file;
            let out_ptr = out.as_mut_ptr() as usize;
            let res: Vec<std::io::Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = misses.chunks(per).map(|chunk| {
                    sc.spawn(move || -> std::io::Result<()> {
                        use std::os::unix::io::AsRawFd;
                        for &(_, r) in chunk {
                            unsafe { libc::posix_fadvise(file.as_raw_fd(), r * rb as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                        }
                        for &(i, r) in chunk {
                            let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                            file.read_exact_at(dst, r as u64 * rb as u64)?;
                        }
                        Ok(())
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().expect("ple ssd thread")).collect()
            });
            for r in res { r?; }
            let mut c = self.cache.lock();
            if c.len() + misses.len() > self.cache_cap { c.clear(); }
            for &(i, r) in &misses {
                let mut rec = [0u8; 128];
                rec[..rb].copy_from_slice(&out[i * rb..(i + 1) * rb]);
                c.insert(r, rec);
            }
        }
        let mut s = self.stats.lock();
        s.gathers += 1; s.rows += rows.len() as u64; s.cache_hits += hits;
        s.read_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn primes_and_multipliers_match_reference() {
        // Reference values computed with the HF modeling code (sympy.nextprime chain from 19_999_999).
        assert_eq!(nth_prime_after(19_999_999, 1), 20_000_003);
        assert!(is_prime(20_000_003));
        // Exactly the `layer_multipliers` / `ngram_heads_vocab_sizes` buffers stored in the
        // Qwen3.8-Flash-Next checkpoints.
        let m = layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(m, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        let mut p = 19_999_999u64; let mut primes = Vec::new();
        for _ in 0..16 { p = nth_prime_after(p, 1); primes.push(p); }
        assert_eq!(primes, vec![20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]);
        assert_eq!(primes.iter().sum::<u64>(), 320_001_446);
    }

    #[test]
    fn qwen4_35b_a3b_ple_geometry_matches_checkpoint() {
        // Exact Qwen/Qwen4-35B-A3B PLE parameters: 10M base, 16 heads, divisor 512, dim=128 (72-B NVFP4 rec).
        let mut p = 9_999_999u64;
        let mut primes = Vec::new();
        for _ in 0..16 { p = nth_prime_after(p, 1); primes.push(p); }
        assert_eq!(primes[0], 10_000_019);
        assert_eq!(primes[15], 10_000_339);
        let sum: u64 = primes.iter().sum();
        assert_eq!(sum.div_ceil(512) * 512, 160_003_584);
        assert_eq!(160_003_584usize / 128, 1_250_028);
        assert_eq!(crate::quant::ple_nvfp4_rec_bytes(128), 72);
        assert_eq!(crate::quant::ple_nvfp4_rec_bytes(160), 96);
    }

    #[test]
    fn ple_ssd_and_bf16_local_cache_gather_is_bit_identical() {
        let root = std::env::temp_dir().join(format!("gb10_ple_ssd_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache_dir = root.join("ple_cache");
        std::fs::create_dir_all(&root).unwrap();

        // 1. PleSsd (NVFP4 72-B rows): direct vs staged local NVMe cache.
        let nv_file = root.join("ple_ngram_nvfp4.bin");
        let n_rows = 256usize;
        let rb = 72usize;
        let payload: Vec<u8> = (0..(n_rows * rb)).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        std::fs::write(&nv_file, &payload).unwrap();
        let meta = PleTableMeta {
            file: nv_file.clone(),
            dim: 128,
            record_bytes: rb,
            num_shards: 4,
            rows_per_shard: 64,
            total_rows: n_rows,
            shard_global_scales: vec![1.0; 4],
        };
        let query = vec![0i64, 17, 63, 64, 129, 255, 17, 42];
        crate::opts::set(crate::opt!("ple-local-cache"), "off");
        let direct = PleSsd::open(meta.clone()).unwrap();
        assert_eq!(direct.backing_path, nv_file);
        let mut out_direct = vec![0u8; query.len() * rb];
        direct.gather(&query, &mut out_direct).unwrap();

        crate::opts::set(crate::opt!("ple-cache-dir"), &cache_dir.to_string_lossy());
        crate::opts::set(crate::opt!("ple-local-cache"), "on");
        let staged = PleSsd::open(meta.clone()).unwrap();
        assert!(staged.backing_path.starts_with(&cache_dir));
        let mut out_staged = vec![0u8; query.len() * rb];
        staged.gather(&query, &mut out_staged).unwrap();
        assert_eq!(out_direct, out_staged, "PleSsd direct vs local-NVMe staged gather mismatch");

        // 2. PleBf16Ssd (sharded raw BF16): direct vs staged flat local NVMe cache.
        let s0 = root.join("sh0.safetensors");
        let s1 = root.join("sh1.safetensors");
        let bf_rb = 64usize; // dim=32 bf16
        let rps = 32usize;
        let mut f0 = vec![0xAAu8; 48];
        let sh0: Vec<u8> = (0..(rps * bf_rb)).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        f0.extend_from_slice(&sh0);
        std::fs::write(&s0, &f0).unwrap();
        let mut f1 = vec![0xBBu8; 24];
        let sh1: Vec<u8> = (0..(rps * bf_rb)).map(|i| ((i * 23 + 91) & 0xff) as u8).collect();
        f1.extend_from_slice(&sh1);
        std::fs::write(&s1, &f1).unwrap();
        let bmeta = PleBf16Meta {
            dim: 32,
            record_bytes: bf_rb,
            rows_per_shard: rps,
            total_rows: rps * 2,
            shards: vec![
                PleBf16ShardLoc { file: s0, byte_offset: 48, rows: rps },
                PleBf16ShardLoc { file: s1, byte_offset: 24, rows: rps },
            ],
            is_fp8: false,
            fp8_scale: 1.0,
        };
        let bq = vec![0i64, 15, 31, 32, 47, 63, 31];
        crate::opts::set(crate::opt!("ple-local-cache"), "off");
        let b_direct = PleBf16Ssd::open(bmeta.clone()).unwrap();
        assert!(b_direct.staged_path().is_none());
        let mut bo_direct = vec![0u8; bq.len() * bf_rb];
        b_direct.gather(&bq, &mut bo_direct).unwrap();

        crate::opts::set(crate::opt!("ple-local-cache"), "on");
        let b_staged = PleBf16Ssd::open(bmeta.clone()).unwrap();
        assert!(b_staged.staged_path().unwrap().starts_with(&cache_dir));
        let mut bo_staged = vec![0u8; bq.len() * bf_rb];
        b_staged.gather(&bq, &mut bo_staged).unwrap();
        assert_eq!(bo_direct, bo_staged, "PleBf16Ssd direct vs local-NVMe staged gather mismatch");

        crate::opts::set(crate::opt!("ple-local-cache"), "auto");
        let _ = std::fs::remove_dir_all(&root);
    }
}
