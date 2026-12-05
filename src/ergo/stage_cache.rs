//! `ergo::stage_cache` — Streaming Post-Repack Flat Binary NVMe Stage Cache
//! (`--ergo-stage-cache auto|on|off`).
//!
//! Caches each rank's GPU-ready packed tensors (`bf12` / `bf16` / `mxfp8` / `4/6-MSE nvfp4` dense
//! weights + `"mx1"` MXFP4 experts + precomputed `ErgoResidual` curves) in a single sequential
//! trailer-manifest file (`ERGOSTG2`) under `~/.cache/gb10_tp/ergo_stage_v1/`.
//!
//! **Zero extra host RAM on GB10 UMA:** `StageWriter` streams each layer's packed blobs directly
//! to `<path>.stg.tmp` as they are produced, calls `posix_fadvise(POSIX_FADV_DONTNEED)` every
//! 64 MiB so Linux page cache never competes with `MemFree`, appends the checksummed JSON manifest
//! + footer, and atomically renames into place (with a 25 GiB NVMe free-space guard).

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

const STAGE_MAGIC: &[u8; 8] = b"ERGOSTG6";
const STAGE_END: &[u8; 8] = b"ERG4END!";
const STAGE_VER: u32 = 4;
/// Header size (`magic[8] + ver[4] + reserved[4]`).
const HEADER_BYTES: u64 = 16;
/// Periodic page-cache eviction cadence during sequential reads/writes (64 MiB).
const FADVISE_CHUNK: u64 = 64 << 20;
/// Minimum NVMe headroom required after writing a stage cache file (25 GiB).
const MIN_FREE_HEADROOM_BYTES: u64 = 25u64 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageCacheMode {
    Off = 0,
    Auto = 1,
    On = 2,
}

static STAGE_MODE: AtomicU8 = AtomicU8::new(StageCacheMode::Auto as u8);

pub fn mode() -> StageCacheMode {
    match STAGE_MODE.load(Ordering::Relaxed) {
        0 => StageCacheMode::Off,
        2 => StageCacheMode::On,
        _ => StageCacheMode::Auto,
    }
}

pub fn set_mode(s: &str) -> Result<StageCacheMode> {
    let m = match s.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => StageCacheMode::Auto,
        "on" | "1" | "true" => StageCacheMode::On,
        "off" | "0" | "false" => StageCacheMode::Off,
        other => bail!("--ergo-stage-cache {other}: expected auto (default), on, or off"),
    };
    STAGE_MODE.store(m as u8, Ordering::Relaxed);
    Ok(m)
}

/// Key identifying a unique post-repack stage artifact (model dir + dtypes + layout + rank/world).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct StageKey {
    pub model_dir: String,
    pub dense_dtype: String,
    #[serde(default)]
    pub head_dtype: String,
    pub moe_layout: String,
    #[serde(default)]
    pub pack_kind: String,
    #[serde(default)]
    pub ep_mirror: usize,
    pub rank: usize,
    pub world: usize,
    pub num_layers: usize,
    pub kernel_build_id: String,
}

impl StageKey {
    pub fn fingerprint(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }

    pub fn default_path(&self) -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        PathBuf::from(home)
            .join(".cache/gb10_tp/ergo_stage_v1")
            .join(format!(
                "ergo_{:016x}_r{}of{}.stg",
                self.fingerprint(),
                self.rank,
                self.world
            ))
    }
}

/// Metadata manifest stored as a trailer right before `manifest_len(8) + ERG2END!(8)`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageManifest {
    pub version: u32,
    pub key: StageKey,
    pub entries: Vec<StageBlobDesc>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageBlobDesc {
    pub name: String,
    pub byte_len: u64,
    pub checksum: u64,
}

#[inline]
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Check available free bytes on the filesystem containing `dir`.
pub fn available_bytes(dir: &Path) -> u64 {
    let mut probe = if dir.exists() {
        dir.to_path_buf()
    } else {
        dir.parent().unwrap_or_else(|| Path::new("/")).to_path_buf()
    };
    while !probe.exists() {
        match probe.parent() {
            Some(p) => probe = p.to_path_buf(),
            None => break,
        }
    }
    let cpath = match std::ffi::CString::new(probe.to_string_lossy().as_bytes()) {
        Ok(c) => c,
        Err(_) => return 0,
    };
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
    if rc == 0 {
        (st.f_bavail as u64).saturating_mul(st.f_frsize as u64)
    } else {
        0
    }
}

/// Returns true iff writing `need_bytes` leaves at least `MIN_FREE_HEADROOM_BYTES` (25 GiB) free.
pub fn has_nvme_headroom(path: &Path, need_bytes: u64) -> bool {
    let dir = path.parent().unwrap_or_else(|| Path::new("/"));
    available_bytes(dir) >= need_bytes.saturating_add(MIN_FREE_HEADROOM_BYTES)
}

/// Streaming atomic stage writer (0 extra host RAM; writes each blob as packed + fadvise evict).
pub struct StageWriter {
    dst: PathBuf,
    tmp: PathBuf,
    key: StageKey,
    entries: Vec<StageBlobDesc>,
    w: Option<BufWriter<File>>,
    fd: i32,
    written: u64,
    last_evict: u64,
    committed: bool,
}

impl StageWriter {
    pub fn create(path: &Path, key: &StageKey) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("stg.{}.tmp", std::process::id()));
        let file = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let fd = file.as_raw_fd();
        let mut w = BufWriter::with_capacity(4 << 20, file);
        w.write_all(STAGE_MAGIC)?;
        w.write_all(&STAGE_VER.to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?;
        Ok(Self {
            dst: path.to_path_buf(),
            tmp,
            key: key.clone(),
            entries: Vec::new(),
            w: Some(w),
            fd,
            written: HEADER_BYTES,
            last_evict: 0,
            committed: false,
        })
    }

    pub fn write_blob(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let w = self.w.as_mut().expect("StageWriter active");
        w.write_all(data)?;
        self.entries.push(StageBlobDesc {
            name: name.to_string(),
            byte_len: data.len() as u64,
            checksum: fnv1a_64(data),
        });
        self.written += data.len() as u64;
        if self.written - self.last_evict >= FADVISE_CHUNK {
            w.flush()?;
            unsafe {
                libc::posix_fadvise(
                    self.fd,
                    self.last_evict as i64,
                    (self.written - self.last_evict) as i64,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            self.last_evict = self.written;
        }
        Ok(())
    }

    pub fn write_f32_slice(&mut self, name: &str, vals: &[f32]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
        };
        self.write_blob(name, bytes)
    }

    pub fn write_u16_slice(&mut self, name: &str, vals: &[u16]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
        };
        self.write_blob(name, bytes)
    }

    pub fn finish(mut self) -> Result<u64> {
        let manifest = StageManifest {
            version: STAGE_VER,
            key: self.key.clone(),
            entries: std::mem::take(&mut self.entries),
        };
        let hdr_json = serde_json::to_vec(&manifest)?;
        let mut w = self.w.take().expect("StageWriter finish");
        w.write_all(&hdr_json)?;
        w.write_all(&(hdr_json.len() as u64).to_le_bytes())?;
        w.write_all(STAGE_END)?;
        self.written += (hdr_json.len() + 16) as u64;
        w.flush()?;
        unsafe {
            libc::posix_fadvise(self.fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        drop(w);
        fs::rename(&self.tmp, &self.dst)
            .with_context(|| format!("rename {} -> {}", self.tmp.display(), self.dst.display()))?;
        self.committed = true;
        Ok(self.written)
    }
}

impl Drop for StageWriter {
    fn drop(&mut self) {
        if !self.committed {
            let _ = self.w.take();
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// Convenience one-shot atomic writer for tests and small manifests.
pub fn write_stage_file(path: &Path, key: &StageKey, blobs: &[(&str, &[u8])]) -> Result<u64> {
    let mut sw = StageWriter::create(path, key)?;
    for &(name, data) in blobs {
        sw.write_blob(name, data)?;
    }
    sw.finish()
}

/// Sequential stage cache reader with `POSIX_FADV_SEQUENTIAL` + periodic `POSIX_FADV_DONTNEED`.
pub struct StageReader {
    file: File,
    pub manifest: StageManifest,
    cursor: usize,
    bytes_read: u64,
    last_evict: u64,
}

impl StageReader {
    pub fn open(path: &Path, expected_key: &StageKey) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open stage {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(file_len >= HEADER_BYTES + 16, "stage file too small: {}", path.display());

        // Verify header magic + version
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr)?;
        ensure!(&hdr[0..8] == STAGE_MAGIC, "stage magic mismatch in {}", path.display());
        let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        ensure!(ver == STAGE_VER, "stage version {ver} != {STAGE_VER}");

        // Read footer: manifest_len (8 B) + STAGE_END (8 B)
        file.seek(SeekFrom::End(-16))?;
        let mut foot = [0u8; 16];
        file.read_exact(&mut foot)?;
        ensure!(&foot[8..16] == STAGE_END, "stage trailer magic mismatch in {}", path.display());
        let man_len = u64::from_le_bytes(foot[0..8].try_into().unwrap());
        ensure!(
            man_len > 0 && man_len < 64 * 1024 * 1024 && HEADER_BYTES + man_len + 16 <= file_len,
            "invalid stage manifest len {man_len}"
        );

        file.seek(SeekFrom::End(-(16 + man_len as i64)))?;
        let mut man_buf = vec![0u8; man_len as usize];
        file.read_exact(&mut man_buf)?;
        let manifest: StageManifest = serde_json::from_slice(&man_buf)?;
        ensure!(manifest.version == STAGE_VER, "stage manifest version {} != {STAGE_VER}", manifest.version);
        ensure!(&manifest.key == expected_key, "stage key mismatch");

        // Rewind to first blob and enable sequential readahead
        file.seek(SeekFrom::Start(HEADER_BYTES))?;
        let fd = file.as_raw_fd();
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_SEQUENTIAL);
        }
        Ok(Self {
            file,
            manifest,
            cursor: 0,
            bytes_read: HEADER_BYTES,
            last_evict: 0,
        })
    }

    pub fn next_blob(&mut self, expected_name: &str) -> Result<Vec<u8>> {
        ensure!(self.cursor < self.manifest.entries.len(), "stage EOF before {expected_name}");
        let desc = self.manifest.entries[self.cursor].clone();
        ensure!(
            desc.name == expected_name,
            "stage blob order mismatch: got {}, want {expected_name}",
            desc.name
        );
        let mut buf = vec![0u8; desc.byte_len as usize];
        self.file.read_exact(&mut buf)?;
        ensure!(fnv1a_64(&buf) == desc.checksum, "stage checksum mismatch on {expected_name}");
        self.cursor += 1;
        self.bytes_read += desc.byte_len;
        if self.bytes_read - self.last_evict >= FADVISE_CHUNK {
            let fd = self.file.as_raw_fd();
            unsafe {
                libc::posix_fadvise(
                    fd,
                    self.last_evict as i64,
                    (self.bytes_read - self.last_evict) as i64,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            self.last_evict = self.bytes_read;
        }
        Ok(buf)
    }

    pub fn next_f32_vec(&mut self, expected_name: &str) -> Result<Vec<f32>> {
        let bytes = self.next_blob(expected_name)?;
        ensure!(bytes.len() % 4 == 0, "stage f32 blob {expected_name} misaligned");
        let mut out = vec![0.0f32; bytes.len() / 4];
        for (i, ch) in bytes.chunks_exact(4).enumerate() {
            out[i] = f32::from_le_bytes(ch.try_into().unwrap());
        }
        Ok(out)
    }

    pub fn next_u16_vec(&mut self, expected_name: &str) -> Result<Vec<u16>> {
        let bytes = self.next_blob(expected_name)?;
        ensure!(bytes.len() % 2 == 0, "stage u16 blob {expected_name} misaligned");
        let mut out = vec![0u16; bytes.len() / 2];
        for (i, ch) in bytes.chunks_exact(2).enumerate() {
            out[i] = u16::from_le_bytes(ch.try_into().unwrap());
        }
        Ok(out)
    }

    pub fn finish(self) -> Result<()> {
        ensure!(self.cursor == self.manifest.entries.len(), "stage unconsumed blobs remain");
        let fd = self.file.as_raw_fd();
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        Ok(())
    }
}
