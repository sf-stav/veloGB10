//! Cross-family Post-Repack O_DIRECT Flat Binary NVMe Stage Cache (`--stage-cache auto|on|off`).
//!
//! Generalized from `inkling2::stage_cache` so every model family (EXL3/FP4L, Gemma-4, Ling-3.2,
//! Inkling-2) can cache post-slice / post-repack GPU-ready weight slabs in a single sequential
//! flat binary file under `<tp-cache>/stage_v1/` (default `~/.cache/gb10_tp/stage_v1/`):
//! - **Write path**: atomic `.tmp.<pid>` rename, `statvfs` 25 GiB free-headroom guard, periodic
//!   `posix_fadvise(POSIX_FADV_DONTNEED)` so Linux page cache never starves GB10 UMA, 8-byte
//!   magic + format version + JSON envelope (carrying deterministic FNV-1a content fingerprint and
//!   per-blob byte lengths) + raw payload blobs + trailing 8-byte EOF sentinel.
//! - **Read path**: 4 x 16 MiB 4096-byte aligned chunk ring on a background `O_DIRECT` `pread`
//!   thread (~6.6 GB/s NVMe DMA on GB10, zero page-cache copy) with seamless buffered +
//!   `POSIX_FADV_DONTNEED` fallback on filesystems that reject `O_DIRECT` (e.g. tmpfs).
//! - **Failure posture**: never refuse to boot — any miss, fingerprint mismatch, truncated file,
//!   low headroom, or I/O error falls back cleanly to normal pack loading.

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr, DeviceRepr, DeviceSlice, ValidAsZeroBits};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

const STAGE_MAGIC: &[u8; 8] = b"GB10STG1";
const STAGE_END: &[u8; 8] = b"GBSTGEND";
const STAGE_VER: u32 = 1;
/// Minimum NVMe free headroom kept after writing a stage cache file (`25 GiB`).
pub const MIN_FREE_HEADROOM_BYTES: u64 = 25u64 << 30;
const READ_CHUNK_BYTES: usize = 16 << 20;
const READ_RING_SLOTS: usize = 4;
const DIRECT_ALIGN: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageMode {
    Off,
    Auto,
    On,
}

/// Active `--stage-cache` mode (`auto` default, `on` forces rebuild, `off` disables).
pub fn mode() -> StageMode {
    match crate::opts::var(crate::opt!("stage-cache"))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("off" | "0" | "false") => StageMode::Off,
        Some("on" | "1" | "true") => StageMode::On,
        _ => StageMode::Auto,
    }
}

/// Cache directory under `--tp-cache` (defaults to `$HOME/.cache/gb10_tp/stage_v1`).
pub fn cache_dir() -> PathBuf {
    if let Some(root) = crate::opts::lookup("tp-cache").and_then(crate::opts::get) {
        let p = PathBuf::from(root.trim());
        if !p.as_os_str().is_empty() {
            return p.join("stage_v1");
        }
    }
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join(".cache").join("gb10_tp").join("stage_v1")
}

/// Available bytes on the filesystem containing `dir` (walking up until an existing parent).
pub fn free_space_bytes(dir: &Path) -> Option<u64> {
    use std::ffi::CString;
    let mut cur = dir.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            cur = PathBuf::from("/");
            break;
        }
    }
    let c = CString::new(cur.to_string_lossy().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::statvfs(c.as_ptr(), &mut st) };
    if r == 0 {
        Some((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
    } else {
        None
    }
}

/// Whether `dir` has at least `payload_bytes + MIN_FREE_HEADROOM_BYTES` free.
pub fn has_headroom(dir: &Path, payload_bytes: u64) -> bool {
    match free_space_bytes(dir) {
        Some(free) => free >= payload_bytes.saturating_add(MIN_FREE_HEADROOM_BYTES),
        None => true,
    }
}

/// Evict Linux page-cache pages backed by `f` so UMA `MemAvailable` stays clean.
pub fn evict_file_cache(f: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// Deterministic 64-bit FNV-1a content fingerprint over source pack metadata, shard file sizes,
/// family name, rank geometry words, and caller tag (dtype/deal/precision flags).
pub fn compute_fingerprint(dir: &Path, family: &str, rank_words: &[u64], tag: &str) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, &STAGE_VER.to_le_bytes());
    fnv1a_update(&mut h, family.as_bytes());
    fnv1a_update(&mut h, b"|");
    fnv1a_update(&mut h, tag.as_bytes());
    for &w in rank_words {
        fnv1a_update(&mut h, &w.to_le_bytes());
    }
    for name in [
        "config.json",
        "hf_quant_config.json",
        "quant_config.json",
        "exl3.json",
        "gb10_shard.json",
        "model.safetensors.index.json",
    ] {
        if let Ok(bytes) = fs::read(dir.join(name)) {
            fnv1a_update(&mut h, name.as_bytes());
            fnv1a_update(&mut h, &bytes);
        }
    }
    if let Ok(rd) = fs::read_dir(dir) {
        let mut shards: Vec<(String, u64)> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.ends_with(".safetensors") {
                    let len = e.metadata().ok()?.len();
                    Some((name, len))
                } else {
                    None
                }
            })
            .collect();
        shards.sort();
        for (name, len) in shards {
            fnv1a_update(&mut h, name.as_bytes());
            fnv1a_update(&mut h, &len.to_le_bytes());
        }
    }
    format!("{h:016x}")
}

/// Standard flat binary stage file path under [`cache_dir`].
pub fn stage_path(family: &str, world: usize, rank: usize, fp: &str) -> PathBuf {
    cache_dir().join(format!("{family}-w{world}-r{rank}-{fp}.gbstg"))
}

#[derive(Serialize, Deserialize, Debug)]
struct StageEnvelope<M> {
    fmt_ver: u32,
    fingerprint: String,
    blob_lens: Vec<usize>,
    total_payload_bytes: u64,
    meta: M,
}

/// Sequential atomic writer for flat binary stage cache files.
pub struct StageWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    writer: Option<BufWriter<File>>,
    blob_lens: Vec<usize>,
    idx: usize,
    written_bytes: u64,
    scratch: Vec<u8>,
}

impl StageWriter {
    /// Open a new temporary stage file next to `final_path` and write its header envelope.
    /// Returns `Ok(None)` when disk headroom is insufficient (caller treats as non-fatal skip).
    pub fn create<M: Serialize>(
        final_path: &Path,
        fingerprint: &str,
        meta: &M,
        blob_lens: Vec<usize>,
        check_headroom: bool,
    ) -> Result<Option<Self>> {
        let total_payload_bytes: u64 = blob_lens.iter().map(|&n| n as u64).sum();
        let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).with_context(|| format!("stage_cache mkdir {}", parent.display()))?;
        if check_headroom && !has_headroom(parent, total_payload_bytes) {
            return Ok(None);
        }
        let env = StageEnvelope {
            fmt_ver: STAGE_VER,
            fingerprint: fingerprint.to_string(),
            blob_lens: blob_lens.clone(),
            total_payload_bytes,
            meta,
        };
        let hdr_json = serde_json::to_vec(&env).context("stage_cache serialize header")?;
        let tmp_path = final_path.with_extension(format!("gbstg.tmp.{}", std::process::id()));
        let file = File::create(&tmp_path).with_context(|| format!("stage_cache create {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(8 << 20, file);
        writer.write_all(STAGE_MAGIC)?;
        writer.write_all(&STAGE_VER.to_le_bytes())?;
        writer.write_all(&(hdr_json.len() as u64).to_le_bytes())?;
        writer.write_all(&hdr_json)?;
        Ok(Some(Self {
            tmp_path,
            final_path: final_path.to_path_buf(),
            writer: Some(writer),
            blob_lens,
            idx: 0,
            written_bytes: 0,
            scratch: Vec::new(),
        }))
    }

    /// Write the next raw host byte blob (must match `blob_lens[idx]` exactly).
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<()> {
        let expect = *self
            .blob_lens
            .get(self.idx)
            .ok_or_else(|| anyhow::anyhow!("stage_cache writer: blob {} exceeds planned {}", self.idx, self.blob_lens.len()))?;
        ensure!(data.len() == expect, "stage_cache writer: blob {} len {} != planned {}", self.idx, data.len(), expect);
        self.writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("stage_cache writer already closed"))?
            .write_all(data)?;
        self.idx += 1;
        self.written_bytes += data.len() as u64;
        Ok(())
    }

    /// Copy `nbytes` starting at raw device pointer `dev_ptr` to host and stream it to disk.
    pub fn write_raw_device(&mut self, dev: &Arc<CudaDevice>, dev_ptr: u64, nbytes: usize) -> Result<()> {
        let expect = *self
            .blob_lens
            .get(self.idx)
            .ok_or_else(|| anyhow::anyhow!("stage_cache writer: slice {} exceeds planned {}", self.idx, self.blob_lens.len()))?;
        ensure!(nbytes == expect, "stage_cache writer: slice {} bytes {} != planned {}", self.idx, nbytes, expect);
        if nbytes > 0 {
            let grew = nbytes > self.scratch.capacity();
            self.scratch.resize(nbytes, 0);
            #[cfg(target_os = "linux")]
            if grew && nbytes >= (2 << 20) {
                let base = self.scratch.as_ptr() as usize;
                let align = 4096usize;
                let a = (base + align - 1) & !(align - 1);
                let end = (base + self.scratch.capacity()) & !(align - 1);
                if end > a {
                    unsafe {
                        let _ = libc::madvise(a as *mut libc::c_void, end - a, libc::MADV_HUGEPAGE);
                    }
                }
            }
            dev.bind_to_thread()?;
            let r = unsafe { sys::cuMemcpyDtoH_v2(self.scratch.as_mut_ptr() as *mut std::ffi::c_void, dev_ptr, nbytes) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "stage_cache dtoh ({nbytes} B): {r:?}");
            self.writer
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("stage_cache writer already closed"))?
                .write_all(&self.scratch[..nbytes])?;
        }
        self.idx += 1;
        self.written_bytes += nbytes as u64;
        Ok(())
    }

    /// Copy a `CudaSlice<T>` from device to host into a reusable scratch buffer and stream it to disk.
    pub fn write_slice<T>(&mut self, dev: &Arc<CudaDevice>, slice: &CudaSlice<T>) -> Result<()> {
        let nbytes = slice.len() * std::mem::size_of::<T>();
        self.write_raw_device(dev, *slice.device_ptr(), nbytes)
    }

    /// Write trailing sentinel, flush, evict page cache, and atomically publish `final_path`.
    pub fn finish(mut self) -> Result<u64> {
        ensure!(
            self.idx == self.blob_lens.len(),
            "stage_cache writer: finished after {} of {} blobs",
            self.idx,
            self.blob_lens.len()
        );
        let mut w = self
            .writer
            .take()
            .ok_or_else(|| anyhow::anyhow!("stage_cache writer already closed"))?;
        w.write_all(STAGE_END)?;
        w.flush()?;
        let file = w.into_inner().map_err(|e| anyhow::anyhow!("stage_cache flush: {e}"))?;
        evict_file_cache(&file);
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "stage_cache rename {} -> {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        Ok(self.written_bytes)
    }
}

impl Drop for StageWriter {
    fn drop(&mut self) {
        let _ = self.writer.take();
        if self.tmp_path.exists() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> Result<Self> {
        let align = if len >= (2 << 20) { 2 << 20 } else { DIRECT_ALIGN };
        let layout = std::alloc::Layout::from_size_align(len, align)
            .map_err(|e| anyhow::anyhow!("stage_cache aligned layout: {e}"))?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        ensure!(!ptr.is_null(), "stage_cache OOM allocating {len} B aligned buffer");
        #[cfg(target_os = "linux")]
        if len >= (2 << 20) {
            unsafe {
                let _ = libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
            }
        }
        unsafe { std::ptr::write_bytes(ptr, 0, len); }
        Ok(Self { ptr, layout })
    }
    fn as_ptr(&self) -> *const u8 { self.ptr }
    fn as_mut_ptr(&mut self) -> *mut u8 { self.ptr }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout); }
    }
}

/// Pipelined O_DIRECT (with buffered fallback) flat-binary blob reader.
pub struct StageReader {
    full_rx: mpsc::Receiver<Result<(AlignedBuf, usize, usize)>>,
    free_tx: mpsc::SyncSender<AlignedBuf>,
    cur_buf: Option<AlignedBuf>,
    cur_pos: usize,
    cur_end: usize,
    lens: std::vec::IntoIter<usize>,
    reader: Option<std::thread::JoinHandle<()>>,
    pub total_payload_bytes: u64,
    pub used_direct: bool,
}

impl StageReader {
    /// Open and validate a stage cache file against `expected_fp`.
    /// Returns `Ok(None)` on any miss, version/fingerprint mismatch, or corrupt/truncated file.
    pub fn open<M: DeserializeOwned>(path: &Path, expected_fp: &str) -> Result<Option<(M, Self)>> {
        if !path.is_file() {
            return Ok(None);
        }
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len < 28 {
            return Ok(None);
        }
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_err() || &magic != STAGE_MAGIC {
            return Ok(None);
        }
        let mut vb = [0u8; 4];
        if f.read_exact(&mut vb).is_err() || u32::from_le_bytes(vb) != STAGE_VER {
            return Ok(None);
        }
        let mut lb = [0u8; 8];
        if f.read_exact(&mut lb).is_err() {
            return Ok(None);
        }
        let jlen = u64::from_le_bytes(lb) as usize;
        if jlen > (64 << 20) || 20u64 + jlen as u64 + 8 > file_len {
            return Ok(None);
        }
        let mut jbuf = vec![0u8; jlen];
        if f.read_exact(&mut jbuf).is_err() {
            return Ok(None);
        }
        let env: StageEnvelope<M> = match serde_json::from_slice(&jbuf) {
            Ok(e) => e,
            Err(_) => return Ok(None),
        };
        let planned_sum: u64 = env.blob_lens.iter().map(|&n| n as u64).sum();
        let payload_start = 20u64 + jlen as u64;
        let expected_len = payload_start + env.total_payload_bytes + 8;
        if env.fmt_ver != STAGE_VER
            || env.fingerprint != expected_fp
            || planned_sum != env.total_payload_bytes
            || file_len != expected_len
        {
            return Ok(None);
        }
        if f.seek(SeekFrom::Start(file_len - 8)).is_err() {
            return Ok(None);
        }
        let mut end_magic = [0u8; 8];
        if f.read_exact(&mut end_magic).is_err() || &end_magic != STAGE_END {
            return Ok(None);
        }
        f.seek(SeekFrom::Start(payload_start))?;

        #[cfg(target_os = "linux")]
        let (io_file, used_direct) = {
            use std::os::unix::fs::OpenOptionsExt;
            match fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                Ok(df) => (df, true),
                Err(_) => {
                    unsafe {
                        let _ = libc::posix_fadvise(
                            f.as_raw_fd(),
                            payload_start as i64,
                            env.total_payload_bytes as i64,
                            libc::POSIX_FADV_SEQUENTIAL,
                        );
                    }
                    (f, false)
                }
            }
        };
        #[cfg(not(target_os = "linux"))]
        let (io_file, used_direct) = (f, false);

        let chunk_bytes = if env.total_payload_bytes == 0 {
            DIRECT_ALIGN
        } else {
            let want = (env.total_payload_bytes as usize)
                .saturating_add(DIRECT_ALIGN * 2)
                .next_multiple_of(DIRECT_ALIGN);
            want.clamp(DIRECT_ALIGN * 4, READ_CHUNK_BYTES)
        };
        let (full_tx, full_rx) = mpsc::sync_channel::<Result<(AlignedBuf, usize, usize)>>(READ_RING_SLOTS);
        let (free_tx, free_rx) = mpsc::sync_channel::<AlignedBuf>(READ_RING_SLOTS);
        for _ in 0..READ_RING_SLOTS {
            let _ = free_tx.send(AlignedBuf::new(chunk_bytes)?);
        }
        let total_payload = env.total_payload_bytes;
        let reader = std::thread::spawn(move || {
            let fd = io_file.as_raw_fd();
            let aligned_off = if used_direct {
                payload_start & !((DIRECT_ALIGN as u64) - 1)
            } else {
                payload_start
            };
            let mut file_pos = aligned_off;
            let mut skip = (payload_start - aligned_off) as usize;
            let mut rem = total_payload;
            let mut read_so_far = 0u64;
            let mut last_evict = 0u64;
            while rem > 0 {
                let Ok(mut buf) = free_rx.recv() else { return; };
                let need = rem.min((chunk_bytes - skip) as u64) as usize;
                let raw_req = skip + need;
                let req_len = if used_direct {
                    ((raw_req + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1)).min(chunk_bytes)
                } else {
                    raw_req
                };
                let mut got = 0usize;
                while got < raw_req {
                    let n = unsafe {
                        libc::pread(
                            fd,
                            buf.as_mut_ptr().add(got) as *mut libc::c_void,
                            req_len - got,
                            (file_pos + got as u64) as i64,
                        )
                    };
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        let _ = full_tx.send(Err(anyhow::anyhow!(
                            "stage_cache pread ({req_len} B @ {file_pos}, direct={used_direct}): {err}"
                        )));
                        return;
                    }
                    if n == 0 {
                        let _ = full_tx.send(Err(anyhow::anyhow!(
                            "stage_cache unexpected EOF at {file_pos} + {got} (need {raw_req})"
                        )));
                        return;
                    }
                    got += n as usize;
                }
                file_pos += got as u64;
                rem -= need as u64;
                read_so_far += need as u64;
                if !used_direct && read_so_far - last_evict >= (1u64 << 30) {
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let _ = libc::posix_fadvise(
                            fd,
                            0,
                            (payload_start + read_so_far) as i64,
                            libc::POSIX_FADV_DONTNEED,
                        );
                    }
                    last_evict = read_so_far;
                }
                let send_skip = skip;
                skip = 0;
                if full_tx.send(Ok((buf, send_skip, need))).is_err() {
                    return;
                }
            }
            if !used_direct {
                evict_file_cache(&io_file);
            }
        });

        Ok(Some((
            env.meta,
            Self {
                full_rx,
                free_tx,
                cur_buf: None,
                cur_pos: 0,
                cur_end: 0,
                lens: env.blob_lens.into_iter(),
                reader: Some(reader),
                total_payload_bytes: env.total_payload_bytes,
                used_direct,
            },
        )))
    }

    fn refill(&mut self) -> Result<()> {
        if self.cur_pos >= self.cur_end {
            if let Some(old) = self.cur_buf.take() {
                let _ = self.free_tx.send(old);
            }
            let (buf, start, len) = self
                .full_rx
                .recv()
                .map_err(|_| anyhow::anyhow!("stage_cache reader exited early"))??;
            self.cur_buf = Some(buf);
            self.cur_pos = start;
            self.cur_end = start + len;
        }
        Ok(())
    }

    /// Read the next blob into a host `Vec<u8>`.
    pub fn next_vec(&mut self) -> Result<Vec<u8>> {
        let nbytes = self
            .lens
            .next()
            .ok_or_else(|| anyhow::anyhow!("stage_cache reader: blob stream exhausted"))?;
        let mut out = vec![0u8; nbytes];
        let mut off = 0usize;
        while off < nbytes {
            self.refill()?;
            let take = (nbytes - off).min(self.cur_end - self.cur_pos);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.cur_buf.as_ref().unwrap().as_ptr().add(self.cur_pos),
                    out.as_mut_ptr().add(off),
                    take,
                );
            }
            off += take;
            self.cur_pos += take;
        }
        Ok(out)
    }

    /// Peek byte length of the next queued blob without advancing.
    pub fn peek_next_len(&self) -> Option<usize> {
        self.lens.as_slice().first().copied()
    }

    /// Stream the next blob directly into caller-allocated GPU device memory `dst_base` (`expect_bytes`).
    pub fn next_raw_into(&mut self, dev: &Arc<CudaDevice>, dst_base: u64, expect_bytes: usize) -> Result<()> {
        let nbytes = self
            .lens
            .next()
            .ok_or_else(|| anyhow::anyhow!("stage_cache reader: blob stream exhausted"))?;
        ensure!(nbytes == expect_bytes, "stage_cache blob {nbytes} != expected {expect_bytes}");
        if nbytes == 0 {
            return Ok(());
        }
        dev.bind_to_thread()?;
        let mut off = 0usize;
        while off < nbytes {
            self.refill()?;
            let take = (nbytes - off).min(self.cur_end - self.cur_pos);
            let src_ptr = unsafe { self.cur_buf.as_ref().unwrap().as_ptr().add(self.cur_pos) };
            let r = unsafe { sys::cuMemcpyHtoD_v2(dst_base + off as u64, src_ptr as *const std::ffi::c_void, take) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "stage_cache chunk htod ({take} B): {r:?}");
            off += take;
            self.cur_pos += take;
        }
        Ok(())
    }

    /// Stream the next blob directly into a fresh GPU `CudaSlice<T>` via `cuMemcpyHtoD_v2`.
    pub fn next_slice<T: DeviceRepr + ValidAsZeroBits>(&mut self, dev: &Arc<CudaDevice>) -> Result<CudaSlice<T>> {
        let nbytes = self
            .peek_next_len()
            .ok_or_else(|| anyhow::anyhow!("stage_cache reader: blob stream exhausted"))?;
        let elem = std::mem::size_of::<T>();
        ensure!(nbytes % elem == 0, "stage_cache blob {nbytes} not multiple of {elem}");
        let n = nbytes / elem;
        let slice = unsafe { dev.alloc::<T>(n)? };
        self.next_raw_into(dev, *slice.device_ptr(), nbytes)?;
        Ok(slice)
    }

    /// Verify all planned blobs were consumed and cleanly join the background reader thread.
    pub fn finish(mut self) -> Result<()> {
        if let Some(old) = self.cur_buf.take() {
            let _ = self.free_tx.send(old);
        }
        if let Some(rem) = self.lens.next() {
            bail!("stage_cache reader: unconsumed blob ({rem} B) at finish");
        }
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        Ok(())
    }
}

impl Drop for StageReader {
    fn drop(&mut self) {
        if let Some(old) = self.cur_buf.take() {
            let _ = self.free_tx.send(old);
        }
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
    struct DummyMeta {
        layers: usize,
        tag: String,
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("gb10_stage_cache_{tag}_{}_{ns}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn round_trip_multi_blob_and_fingerprint_invalidation() {
        let dir = tmp_dir("rt");
        fs::write(dir.join("config.json"), br#"{"hidden_size":2560}"#).unwrap();
        fs::write(dir.join("model.safetensors"), &[7u8; 64]).unwrap();

        let fp1 = compute_fingerprint(&dir, "gemma4", &[4, 1, 0, 1024], "v1");
        let fp2 = compute_fingerprint(&dir, "gemma4", &[4, 2, 0, 1024], "v1");
        assert_ne!(fp1, fp2, "different rank words must produce different fingerprint");

        // Multi-blob payload spanning > 4096 alignment boundary + an empty blob.
        let b0: Vec<u8> = (0..13_579usize).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
        let b1: Vec<u8> = Vec::new();
        let b2: Vec<u8> = (0..262_144usize).map(|i| (i.wrapping_mul(13) & 0xFF) as u8).collect();
        let meta = DummyMeta { layers: 30, tag: "nvfp4".into() };
        let path = dir.join("test.gbstg");

        let mut w = StageWriter::create(&path, &fp1, &meta, vec![b0.len(), b1.len(), b2.len()], false)
            .unwrap()
            .expect("writer created");
        w.write_bytes(&b0).unwrap();
        w.write_bytes(&b1).unwrap();
        w.write_bytes(&b2).unwrap();
        let written = w.finish().unwrap();
        assert_eq!(written, (b0.len() + b1.len() + b2.len()) as u64);

        // No leftover .tmp files
        let has_tmp = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
        assert!(!has_tmp, "atomic rename should leave no .tmp file");

        // Wrong fingerprint -> clean cache miss
        assert!(StageReader::open::<DummyMeta>(&path, &fp2).unwrap().is_none());

        // Right fingerprint -> byte-exact restore
        let (got_meta, mut rd) = StageReader::open::<DummyMeta>(&path, &fp1).unwrap().expect("cache hit");
        assert_eq!(got_meta, meta);
        assert_eq!(rd.next_vec().unwrap(), b0);
        assert_eq!(rd.next_vec().unwrap(), b1);
        assert_eq!(rd.next_vec().unwrap(), b2);
        rd.finish().unwrap();

        // Corrupting trailing sentinel -> clean cache miss (never panics or returns garbage)
        let mut raw = fs::read(&path).unwrap();
        let n = raw.len();
        raw[n - 1] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(StageReader::open::<DummyMeta>(&path, &fp1).unwrap().is_none());

        // Modifying config.json changes fingerprint
        fs::write(dir.join("config.json"), br#"{"hidden_size":4096}"#).unwrap();
        let fp3 = compute_fingerprint(&dir, "gemma4", &[4, 1, 0, 1024], "v1");
        assert_ne!(fp1, fp3);

        // Headroom guard rejects impossibly large payload
        assert!(!has_headroom(&dir, u64::MAX / 2));

        let _ = fs::remove_dir_all(&dir);
    }
}
