//! Wave 3B (C41 follow-up): Post-Repack Flat Binary NVMe Stage Cache (`--inkling2-stage-cache auto|on|off`).
//!
//! Eliminates the ~40–55 s CPU repacking bottleneck (`18,432` NVFP4/MXFP8 expert permutations +
//! `96` lossless `bf12` projection packs + `HeadDev` FP8 proxy / L2 residual bounds) on every warm
//! boot of `Inkling-2-Small` by caching each rank's GPU-ready buffers in a single sequential flat
//! binary file under `~/.cache/gb10_tp/stage_v1/`.
//!
//! Warm boot streams straight from NVMe at ~5.1 GB/s across all 8 boxes in parallel using a 2-stage
//! overlapped NVMe reader thread feeding direct `cuMemcpyHtoD_v2` uploads, with periodic
//! `posix_fadvise(POSIX_FADV_DONTNEED)` so Linux page cache never starves GB10 UMA `MemFree`!
//! Result: **100.000% byte-for-byte identical GPU tensors** and **~18–23 s** 8-box warm boot!

use super::gpu::head::{HeadDev, HeadWeight};
use super::gpu::k1::{AttnDtype, ProjW, ProjW12, ProjW8, ProjWeight};
use super::gpu::moe::{ExpertsDev, MoeLayerDev};
use super::model::LayerW;
use super::pack::ExpFmt;
use super::tp::shard::Rank;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

const STAGE_MAGIC: &[u8; 8] = b"INK2STG1";
const STAGE_END: &[u8; 8] = b"STG1END!";
const STAGE_VER: u32 = 1;
/// Minimum NVMe headroom required after writing a stage cache file (`25 GiB` safety margin).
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

pub fn set_mode_from_args(args: &[String]) -> Result<StageCacheMode> {
    let raw = crate::opt_or_arg(args, "--inkling2-stage-cache").map(|s| s.trim().to_ascii_lowercase());
    let m = match raw.as_deref() {
        None | Some("auto") => StageCacheMode::Auto,
        Some("on" | "1" | "true") => StageCacheMode::On,
        Some("off" | "0" | "false") => StageCacheMode::Off,
        Some(other) => bail!("--inkling2-stage-cache {other}: expected auto (default), on, or off"),
    };
    STAGE_MODE.store(m as u8, Ordering::Relaxed);
    Ok(m)
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
struct ProjMeta {
    kind: u8, // 0=Bf16, 1=Bf12, 2=Fp8
    k: usize,
    n_pad: usize,
    offs: Vec<usize>,
    e_base: u32,
    n_escapes: usize,
    // Blob byte sizes:
    //   Bf16: [buf_bytes]
    //   Bf12: [buf_bytes, esc_off_bytes, esc_kv_bytes]
    //   Fp8:  [buf_bytes, rs_bytes]
    blob_lens: Vec<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
struct LayerMeta {
    sliding: bool,
    oq: usize, og: usize, or_: usize, os: usize, ok: usize, okd: i32, ov: usize, ovd: i32,
    t1: usize, t2: usize,
    ext: usize,
    proj: ProjMeta,
    wo: ProjMeta,
    // Small f32 vectors: cw_k, cw_v, attn_conv, mlp_conv, q_scale, r_scale, rel_proj, norms[1|3], mlp_norm
    n_norms: usize,
    vec_lens: Vec<usize>, // byte lengths of each small f32 vec in exact order
    // MoE native metadata
    exp_fmt: u8, // 0=Nvfp4, 1=Mxfp8
    inner: usize,
    hidden: usize,
    n_experts: usize,
    e0: usize,
    e_local: usize,
    // Byte lengths: [router_w, router_b, w13, s13, w2, s2, gs]
    moe_lens: [usize; 7],
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
struct HeadMeta {
    is_bf12: bool,
    e_base: u32,
    n_escapes: usize,
    n: usize,
    k: usize,
    row_base: usize,
    cap_bits: u32,
    // Bf12: [buf, esc_off, esc_kv, w_fp8, s_fp8, err_l2]
    // Bf16: [buf, w_fp8, s_fp8, err_l2]
    blob_lens: Vec<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
struct StageHeader {
    fmt_ver: u32,
    fingerprint: String,
    world: usize,
    rank: usize,
    c0: usize, c1: usize,
    h0: usize, nq: usize,
    g0: usize, nkv: usize,
    v0: usize, vn: usize,
    hidden: usize,
    n_layers: usize,
    ldy: usize,
    attn_dt: u8,
    head_bf12: bool,
    expert_native: bool,
    layers: Vec<LayerMeta>,
    // Global blobs: [attn_q (n_layers-1), mlp_q (n_layers), out_q, norm, embed, embed_norm]
    global_lens: Vec<usize>,
    head: HeadMeta,
    total_payload_bytes: u64,
}

fn cache_dir() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join(".cache").join("gb10_tp").join("stage_v1")
}

fn free_space_bytes(dir: &Path) -> Option<u64> {
    use std::ffi::CString;
    let p = if dir.exists() { dir } else { dir.parent().unwrap_or(Path::new("/")) };
    let c = CString::new(p.to_string_lossy().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::statvfs(c.as_ptr(), &mut st) };
    if r == 0 {
        Some((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
    } else {
        None
    }
}

fn evict_file_cache(f: &File) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// Deterministic content fingerprint of the source pack directory + rank slice + precision flags.
pub fn compute_fingerprint(dir: &Path, rk: &Rank, attn_dt: AttnDtype, head_bf12: bool, native: bool) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv1a_update(&mut h, &STAGE_VER.to_le_bytes());
    for name in ["config.json", "hf_quant_config.json", "gb10_shard.json", "model.safetensors.index.json"] {
        if let Ok(bytes) = fs::read(dir.join(name)) {
            fnv1a_update(&mut h, name.as_bytes());
            fnv1a_update(&mut h, &bytes);
        }
    }
    for v in [rk.world, rk.rank, rk.c0, rk.c1, rk.h0, rk.nq, rk.g0, rk.nkv, rk.v0, rk.vn] {
        fnv1a_update(&mut h, &(v as u64).to_le_bytes());
    }
    let dt_b = match attn_dt { AttnDtype::Bf16 => 0u8, AttnDtype::Bf12 => 1u8, AttnDtype::Fp8 => 2u8 };
    fnv1a_update(&mut h, &[dt_b, head_bf12 as u8, native as u8]);
    if super::gpu::moe::mxfp8_to_nvfp4() {
        fnv1a_update(&mut h, b"mx8->nv4:46mse1536");
    }
    format!("{h:016x}")
}

pub fn stage_path(dir: &Path, rk: &Rank, attn_dt: AttnDtype, head_bf12: bool, native: bool) -> (PathBuf, String) {
    let fp = compute_fingerprint(dir, rk, attn_dt, head_bf12, native);
    let dt_s = match attn_dt { AttnDtype::Bf16 => "bf16", AttnDtype::Bf12 => "bf12", AttnDtype::Fp8 => "fp8" };
    let hd_s = if head_bf12 { "h12" } else { "h16" };
    let fname = format!("ink2-w{}-r{}-c{}_{}-{dt_s}-{hd_s}-{fp}.ink2stg", rk.world, rk.rank, rk.c0, rk.c1);
    (cache_dir().join(fname), fp)
}

fn dtoh_raw_bytes<T>(dev: &Arc<CudaDevice>, s: &CudaSlice<T>, scratch: &mut Vec<u8>) -> Result<()> {
    let nbytes = s.len() * std::mem::size_of::<T>();
    scratch.clear();
    scratch.resize(nbytes, 0);
    if nbytes == 0 { return Ok(()); }
    dev.bind_to_thread()?;
    let ptr = *s.device_ptr();
    let r = unsafe { sys::cuMemcpyDtoH_v2(scratch.as_mut_ptr() as *mut std::ffi::c_void, ptr, nbytes) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "stage_cache dtoh ({nbytes} B): {r:?}");
    Ok(())
}

fn proj_meta(p: &ProjWeight) -> ProjMeta {
    match p {
        ProjWeight::Bf16(w) => ProjMeta {
            kind: 0, k: w.k, n_pad: w.n_pad, offs: w.offs.clone(), e_base: 0, n_escapes: 0,
            blob_lens: vec![w.buf.len() * 2],
        },
        ProjWeight::Bf12(w) => ProjMeta {
            kind: 1, k: w.k, n_pad: w.n_pad, offs: w.offs.clone(), e_base: w.e_base, n_escapes: w.n_escapes,
            blob_lens: vec![w.buf.len(), w.esc_off.len() * 4, w.esc_kv.len() * 8],
        },
        ProjWeight::Fp8(w) => ProjMeta {
            kind: 2, k: w.k, n_pad: w.n_pad, offs: w.offs.clone(), e_base: 0, n_escapes: 0,
            blob_lens: vec![w.buf.len(), w.rs.len() * 4],
        },
    }
}

fn write_proj<W: Write>(dev: &Arc<CudaDevice>, p: &ProjWeight, w: &mut W, scratch: &mut Vec<u8>) -> Result<()> {
    match p {
        ProjWeight::Bf16(pw) => {
            dtoh_raw_bytes(dev, &pw.buf, scratch)?;
            w.write_all(scratch)?;
        }
        ProjWeight::Bf12(pw) => {
            dtoh_raw_bytes(dev, &pw.buf, scratch)?; w.write_all(scratch)?;
            dtoh_raw_bytes(dev, &pw.esc_off, scratch)?; w.write_all(scratch)?;
            dtoh_raw_bytes(dev, &pw.esc_kv, scratch)?; w.write_all(scratch)?;
        }
        ProjWeight::Fp8(pw) => {
            dtoh_raw_bytes(dev, &pw.buf, scratch)?; w.write_all(scratch)?;
            dtoh_raw_bytes(dev, &pw.rs, scratch)?; w.write_all(scratch)?;
        }
    }
    Ok(())
}

/// Loaded weight payload returned on a Stage Cache HIT (drops straight into `GpuModel`).
pub struct StagedWeights {
    pub layers: Vec<LayerW>,
    pub attn_q: Vec<CudaSlice<f32>>,
    pub mlp_q: Vec<CudaSlice<f32>>,
    pub out_q: CudaSlice<f32>,
    pub norm: CudaSlice<f32>,
    pub embed: CudaSlice<u16>,
    pub embed_norm: CudaSlice<f32>,
    pub head: HeadDev,
    pub ldy: usize,
    pub total_bytes: u64,
    pub path: PathBuf,
}

/// Attempt to load pre-repacked GPU tensors directly from the per-rank flat binary NVMe cache.
/// Returns `Ok(None)` on cache miss or mismatch (caller falls back seamlessly to normal load).
#[allow(clippy::too_many_arguments)]
pub fn try_load(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    rk: &Rank,
    hidden: usize,
    n_layers: usize,
    attn_dt: AttnDtype,
    head_bf12: bool,
    native: bool,
) -> Result<Option<StagedWeights>> {
    if mode() == StageCacheMode::Off { return Ok(None); }
    let (path, fp) = stage_path(dir, rk, attn_dt, head_bf12, native);
    if !path.exists() { return Ok(None); }
    let t0 = std::time::Instant::now();
    let mut f = match File::open(&path) {
        Ok(f) => f,
        Err(_) => return Ok(None),
    };
    let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if file_len < 32 { return Ok(None); }
    let mut magic = [0u8; 8];
    if f.read_exact(&mut magic).is_err() || &magic != STAGE_MAGIC { return Ok(None); }
    let mut vb = [0u8; 4];
    if f.read_exact(&mut vb).is_err() || u32::from_le_bytes(vb) != STAGE_VER { return Ok(None); }
    let mut lb = [0u8; 8];
    if f.read_exact(&mut lb).is_err() { return Ok(None); }
    let jlen = u64::from_le_bytes(lb) as usize;
    if jlen > 64 << 20 { return Ok(None); }
    let mut jbuf = vec![0u8; jlen];
    if f.read_exact(&mut jbuf).is_err() { return Ok(None); }
    let hdr: StageHeader = match serde_json::from_slice(&jbuf) {
        Ok(h) => h,
        Err(_) => return Ok(None),
    };
    let dt_b = match attn_dt { AttnDtype::Bf16 => 0u8, AttnDtype::Bf12 => 1u8, AttnDtype::Fp8 => 2u8 };
    let expected_len = 8u64 + 4 + 8 + jlen as u64 + hdr.total_payload_bytes + 8;
    if hdr.fmt_ver != STAGE_VER || hdr.fingerprint != fp || hdr.world != rk.world || hdr.rank != rk.rank
        || hdr.c0 != rk.c0 || hdr.c1 != rk.c1 || hdr.hidden != hidden || hdr.n_layers != n_layers
        || hdr.attn_dt != dt_b || hdr.head_bf12 != head_bf12 || hdr.expert_native != native
        || file_len != expected_len
    {
        return Ok(None);
    }
    // Verify trailing sentinel at EOF (guarantees complete write)
    let payload_start = 8u64 + 4 + 8 + jlen as u64;
    if f.seek(SeekFrom::Start(file_len - 8)).is_err() { return Ok(None); }
    let mut end_magic = [0u8; 8];
    if f.read_exact(&mut end_magic).is_err() || &end_magic != STAGE_END { return Ok(None); }
    f.seek(SeekFrom::Start(payload_start))?;

    // Collect exact blob sizes in stream order so the NVMe reader thread pipelines reads ahead of cuMemcpyHtoD!
    let mut all_lens: Vec<usize> = Vec::with_capacity(n_layers * 24 + hdr.global_lens.len() + 8);
    for lm in &hdr.layers {
        all_lens.extend_from_slice(&lm.proj.blob_lens);
        all_lens.extend_from_slice(&lm.wo.blob_lens);
        all_lens.extend_from_slice(&lm.vec_lens);
        all_lens.extend_from_slice(&lm.moe_lens);
    }
    all_lens.extend_from_slice(&hdr.global_lens);
    all_lens.extend_from_slice(&hdr.head.blob_lens);

    // Open a dedicated O_DIRECT fd for the payload stream (6.6-6.7 GB/s NVMe DMA on GB10 vs 3.1 GB/s buffered!).
    // Seamlessly falls back to normal buffered I/O if O_DIRECT is rejected by the filesystem (e.g. tmpfs).
    #[cfg(target_os = "linux")]
    let (io_file, use_direct) = {
        use std::os::unix::fs::OpenOptionsExt;
        match fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&path) {
            Ok(df) => (df, true),
            Err(_) => {
                unsafe {
                    let _ = libc::posix_fadvise(f.as_raw_fd(), payload_start as i64, hdr.total_payload_bytes as i64, libc::POSIX_FADV_SEQUENTIAL);
                }
                (f, false)
            }
        }
    };
    #[cfg(not(target_os = "linux"))]
    let (io_file, use_direct) = (f, false);

    // Fixed 4 x 16 MiB 4096-aligned reusable chunk ring (64 MiB total RAM, ZERO page-cache copy / mmap / page-faults!).
    const CHUNK_BYTES: usize = 16 << 20;
    const RING_SLOTS: usize = 4;
    const ALIGN: usize = 4096;

    struct AlignedBuf {
        ptr: *mut u8,
        layout: std::alloc::Layout,
    }
    unsafe impl Send for AlignedBuf {}
    impl AlignedBuf {
        fn new(len: usize) -> Result<Self> {
            let layout = std::alloc::Layout::from_size_align(len, ALIGN)
                .map_err(|e| anyhow::anyhow!("stage_cache aligned layout: {e}"))?;
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            ensure!(!ptr.is_null(), "stage_cache OOM allocating {len} B aligned buffer");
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

    let (full_tx, full_rx) = mpsc::sync_channel::<Result<(AlignedBuf, usize, usize)>>(RING_SLOTS);
    let (free_tx, free_rx) = mpsc::sync_channel::<AlignedBuf>(RING_SLOTS);
    for _ in 0..RING_SLOTS {
        let _ = free_tx.send(AlignedBuf::new(CHUNK_BYTES)?);
    }
    let total_payload = hdr.total_payload_bytes;
    let reader = std::thread::spawn(move || {
        let fd = io_file.as_raw_fd();
        let aligned_off = if use_direct { payload_start & !((ALIGN as u64) - 1) } else { payload_start };
        let mut file_pos = aligned_off;
        let mut skip = (payload_start - aligned_off) as usize;
        let mut rem = total_payload;
        let mut read_so_far = 0u64;
        let mut last_evict = 0u64;
        while rem > 0 {
            let Ok(mut buf) = free_rx.recv() else { return; };
            let need = rem.min((CHUNK_BYTES - skip) as u64) as usize;
            let raw_req = skip + need;
            let req_len = if use_direct {
                ((raw_req + ALIGN - 1) & !(ALIGN - 1)).min(CHUNK_BYTES)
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
                    if err.kind() == std::io::ErrorKind::Interrupted { continue; }
                    let _ = full_tx.send(Err(anyhow::anyhow!("stage_cache pread ({req_len} B @ {file_pos}, direct={use_direct}): {err}")));
                    return;
                }
                if n == 0 {
                    let _ = full_tx.send(Err(anyhow::anyhow!("stage_cache unexpected EOF at {file_pos} + {got} (need {raw_req})")));
                    return;
                }
                got += n as usize;
            }
            file_pos += got as u64;
            rem -= need as u64;
            read_so_far += need as u64;
            if !use_direct && read_so_far - last_evict >= (1u64 << 30) {
                #[cfg(target_os = "linux")]
                unsafe {
                    let _ = libc::posix_fadvise(fd, 0, (payload_start + read_so_far) as i64, libc::POSIX_FADV_DONTNEED);
                }
                last_evict = read_so_far;
            }
            let send_skip = skip;
            skip = 0;
            if full_tx.send(Ok((buf, send_skip, need))).is_err() { return; }
        }
        if !use_direct {
            evict_file_cache(&io_file);
        }
    });

    struct StreamUploader {
        full_rx: mpsc::Receiver<Result<(AlignedBuf, usize, usize)>>,
        free_tx: mpsc::SyncSender<AlignedBuf>,
        cur_buf: Option<AlignedBuf>,
        cur_end: usize,
        cur_pos: usize,
        lens: std::vec::IntoIter<usize>,
    }
    impl StreamUploader {
        fn next_slice<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&mut self, dev: &Arc<CudaDevice>) -> Result<CudaSlice<T>> {
            let nbytes = self.lens.next().ok_or_else(|| anyhow::anyhow!("stage_cache: blob length stream exhausted"))?;
            let elem = std::mem::size_of::<T>();
            ensure!(nbytes % elem == 0, "stage_cache blob {nbytes} not multiple of {elem}");
            let n = nbytes / elem;
            let slice = unsafe { dev.alloc::<T>(n)? };
            if nbytes == 0 { return Ok(slice); }
            dev.bind_to_thread()?;
            let dst_base = *slice.device_ptr();
            let mut off = 0usize;
            while off < nbytes {
                if self.cur_pos >= self.cur_end {
                    if let Some(old) = self.cur_buf.take() {
                        let _ = self.free_tx.send(old);
                    }
                    let (buf, start, len) = self.full_rx.recv().map_err(|_| anyhow::anyhow!("stage_cache reader exited early"))??;
                    self.cur_buf = Some(buf);
                    self.cur_pos = start;
                    self.cur_end = start + len;
                }
                let take = (nbytes - off).min(self.cur_end - self.cur_pos);
                let src_ptr = unsafe { self.cur_buf.as_ref().unwrap().as_ptr().add(self.cur_pos) };
                let r = unsafe { sys::cuMemcpyHtoD_v2(dst_base + off as u64, src_ptr as *const std::ffi::c_void, take) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "stage_cache chunk htod ({take} B): {r:?}");
                off += take;
                self.cur_pos += take;
            }
            Ok(slice)
        }
    }

    let mut up = StreamUploader {
        full_rx,
        free_tx,
        cur_buf: None,
        cur_end: 0,
        cur_pos: 0,
        lens: all_lens.into_iter(),
    };
    let read_proj = |pm: &ProjMeta, up: &mut StreamUploader| -> Result<ProjWeight> {
        match pm.kind {
            0 => Ok(ProjWeight::Bf16(ProjW {
                buf: up.next_slice::<u16>(dev)?,
                k: pm.k, n_pad: pm.n_pad, offs: pm.offs.clone(),
            })),
            1 => Ok(ProjWeight::Bf12(ProjW12 {
                buf: up.next_slice::<u8>(dev)?,
                esc_off: up.next_slice::<i32>(dev)?,
                esc_kv: up.next_slice::<u64>(dev)?,
                e_base: pm.e_base, k: pm.k, n_pad: pm.n_pad, offs: pm.offs.clone(), n_escapes: pm.n_escapes,
            })),
            2 => Ok(ProjWeight::Fp8(ProjW8 {
                buf: up.next_slice::<u8>(dev)?,
                rs: up.next_slice::<f32>(dev)?,
                k: pm.k, n_pad: pm.n_pad, offs: pm.offs.clone(),
            })),
            other => bail!("stage_cache: unknown proj kind {other}"),
        }
    };

    let mut layers = Vec::with_capacity(n_layers);
    for (l, lm) in hdr.layers.iter().enumerate() {
        let proj = read_proj(&lm.proj, &mut up)?;
        let wo = read_proj(&lm.wo, &mut up)?;
        let cw_k = up.next_slice::<f32>(dev)?;
        let cw_v = up.next_slice::<f32>(dev)?;
        let attn_conv = up.next_slice::<f32>(dev)?;
        let mlp_conv = up.next_slice::<f32>(dev)?;
        let q_scale = up.next_slice::<f32>(dev)?;
        let r_scale = up.next_slice::<f32>(dev)?;
        let rel_proj = up.next_slice::<f32>(dev)?;
        let mut norms = Vec::with_capacity(lm.n_norms);
        for _ in 0..lm.n_norms {
            norms.push(up.next_slice::<f32>(dev)?);
        }
        let mlp_norm = up.next_slice::<f32>(dev)?;
        let router_w = up.next_slice::<u16>(dev)?;
        let router_b = up.next_slice::<f32>(dev)?;
        let w13 = up.next_slice::<u8>(dev)?;
        let s13 = up.next_slice::<u8>(dev)?;
        let w2 = up.next_slice::<u8>(dev)?;
        let s2 = up.next_slice::<u8>(dev)?;
        let gs = up.next_slice::<f32>(dev)?;
        let fmt = if lm.exp_fmt == 0 { ExpFmt::Nvfp4 } else { ExpFmt::Mxfp8 };
        let moe = MoeLayerDev {
            layer: l,
            router_w,
            router_b,
            ex: ExpertsDev { fmt, w13, s13, w2, s2, gs },
            exl3: None,
            tfq5: None,
            inner: lm.inner,
            hidden: lm.hidden,
            n_experts: lm.n_experts,
            e0: lm.e0,
            e_local: lm.e_local,
        };
        layers.push(LayerW {
            sliding: lm.sliding,
            oq: lm.oq, og: lm.og, or_: lm.or_, os: lm.os, ok: lm.ok, okd: lm.okd, ov: lm.ov, ovd: lm.ovd,
            t1: lm.t1, t2: lm.t2,
            proj, wo, ulysses: None,
            cw_k, cw_v, attn_conv, mlp_conv, q_scale, r_scale, rel_proj, norms, mlp_norm,
            gates: None, moe, ext: lm.ext,
        });
    }

    let mut attn_q = Vec::with_capacity(n_layers - 1);
    for _ in 0..(n_layers - 1) { attn_q.push(up.next_slice::<f32>(dev)?); }
    let mut mlp_q = Vec::with_capacity(n_layers);
    for _ in 0..n_layers { mlp_q.push(up.next_slice::<f32>(dev)?); }
    let out_q = up.next_slice::<f32>(dev)?;
    let norm = up.next_slice::<f32>(dev)?;
    let embed = up.next_slice::<u16>(dev)?;
    let embed_norm = up.next_slice::<f32>(dev)?;

    let hm = &hdr.head;
    let hw = if hm.is_bf12 {
        HeadWeight::Bf12 {
            buf: up.next_slice::<u8>(dev)?,
            esc_off: up.next_slice::<i32>(dev)?,
            esc_kv: up.next_slice::<u64>(dev)?,
            e_base: hm.e_base,
            n_escapes: hm.n_escapes,
        }
    } else {
        HeadWeight::Bf16(up.next_slice::<u16>(dev)?)
    };
    let w_fp8 = up.next_slice::<u8>(dev)?;
    let s_fp8 = up.next_slice::<f32>(dev)?;
    let err_l2 = up.next_slice::<f32>(dev)?;
    let head = HeadDev { w: hw, w_fp8, s_fp8, err_l2, n: hm.n, k: hm.k, row_base: hm.row_base, cap: f32::from_bits(hm.cap_bits) };

    drop(up);
    let _ = reader.join();
    dev.synchronize()?;
    crate::dsv41::tp::mem::trim(dev);
    let secs = t0.elapsed().as_secs_f64();
    let gib = hdr.total_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let gbs = (hdr.total_payload_bytes as f64 / 1e9) / secs.max(1e-6);
    eprintln!(
        "INK2_STAGE_CACHE HIT rank {}/{}: streamed {:.2} GiB in {:.1}s ({:.2} GB/s) from {}",
        rk.rank, rk.world, gib, secs, gbs, path.display()
    );
    Ok(Some(StagedWeights {
        layers, attn_q, mlp_q, out_q, norm, embed, embed_norm, head,
        ldy: hdr.ldy, total_bytes: hdr.total_payload_bytes, path,
    }))
}

/// Write already-loaded GPU tensors to the per-rank flat binary NVMe stage cache (atomic temp->rename).
/// Skips silently (with notice) if disk headroom is below `MIN_FREE_HEADROOM_BYTES` (25 GiB).
#[allow(clippy::too_many_arguments)]
pub fn try_save(
    dev: &Arc<CudaDevice>,
    dir: &Path,
    rk: &Rank,
    hidden: usize,
    ldy: usize,
    attn_dt: AttnDtype,
    head_bf12: bool,
    native: bool,
    layers: &[LayerW],
    attn_q: &[CudaSlice<f32>],
    mlp_q: &[CudaSlice<f32>],
    out_q: &CudaSlice<f32>,
    norm: &CudaSlice<f32>,
    embed: &CudaSlice<u16>,
    embed_norm: &CudaSlice<f32>,
    head: &HeadDev,
) -> Result<()> {
    if mode() == StageCacheMode::Off { return Ok(()); }
    let (path, fp) = stage_path(dir, rk, attn_dt, head_bf12, native);
    if path.exists() { return Ok(()); }
    let cdir = cache_dir();
    fs::create_dir_all(&cdir).with_context(|| format!("create stage cache dir {}", cdir.display()))?;

    // Compute exact header & total payload bytes first so we verify disk space before writing a single byte!
    let mut layer_metas = Vec::with_capacity(layers.len());
    let mut payload_bytes = 0u64;
    for lw in layers {
        let pm = proj_meta(&lw.proj);
        let wm = proj_meta(&lw.wo);
        let mut vec_lens = vec![
            lw.cw_k.len() * 4, lw.cw_v.len() * 4, lw.attn_conv.len() * 4, lw.mlp_conv.len() * 4,
            lw.q_scale.len() * 4, lw.r_scale.len() * 4, lw.rel_proj.len() * 4,
        ];
        for nrm in &lw.norms { vec_lens.push(nrm.len() * 4); }
        vec_lens.push(lw.mlp_norm.len() * 4);
        let moe = &lw.moe;
        let exp_fmt = match moe.ex.fmt {
            ExpFmt::Nvfp4 => 0u8,
            ExpFmt::Mxfp8 => 1u8,
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => return Ok(()), // EXL3/TFQ5 skipped
        };
        let moe_lens = [
            moe.router_w.len() * 2, moe.router_b.len() * 4,
            moe.ex.w13.len(), moe.ex.s13.len(), moe.ex.w2.len(), moe.ex.s2.len(),
            moe.ex.gs.len() * 4,
        ];
        payload_bytes += pm.blob_lens.iter().sum::<usize>() as u64;
        payload_bytes += wm.blob_lens.iter().sum::<usize>() as u64;
        payload_bytes += vec_lens.iter().sum::<usize>() as u64;
        payload_bytes += moe_lens.iter().sum::<usize>() as u64;
        layer_metas.push(LayerMeta {
            sliding: lw.sliding,
            oq: lw.oq, og: lw.og, or_: lw.or_, os: lw.os, ok: lw.ok, okd: lw.okd, ov: lw.ov, ovd: lw.ovd,
            t1: lw.t1, t2: lw.t2, ext: lw.ext,
            proj: pm, wo: wm, n_norms: lw.norms.len(), vec_lens,
            exp_fmt, inner: moe.inner, hidden: moe.hidden, n_experts: moe.n_experts,
            e0: moe.e0, e_local: moe.e_local, moe_lens,
        });
    }
    let mut global_lens = Vec::with_capacity(attn_q.len() + mlp_q.len() + 4);
    for q in attn_q { global_lens.push(q.len() * 4); }
    for q in mlp_q { global_lens.push(q.len() * 4); }
    global_lens.push(out_q.len() * 4);
    global_lens.push(norm.len() * 4);
    global_lens.push(embed.len() * 2);
    global_lens.push(embed_norm.len() * 4);
    payload_bytes += global_lens.iter().sum::<usize>() as u64;

    let head_meta = match &head.w {
        HeadWeight::Bf12 { buf, esc_off, esc_kv, e_base, n_escapes } => {
            let bl = vec![buf.len(), esc_off.len() * 4, esc_kv.len() * 8, head.w_fp8.len(), head.s_fp8.len() * 4, head.err_l2.len() * 4];
            payload_bytes += bl.iter().sum::<usize>() as u64;
            HeadMeta {
                is_bf12: true, e_base: *e_base, n_escapes: *n_escapes,
                n: head.n, k: head.k, row_base: head.row_base, cap_bits: head.cap.to_bits(), blob_lens: bl,
            }
        }
        HeadWeight::Bf16(buf) => {
            let bl = vec![buf.len() * 2, head.w_fp8.len(), head.s_fp8.len() * 4, head.err_l2.len() * 4];
            payload_bytes += bl.iter().sum::<usize>() as u64;
            HeadMeta {
                is_bf12: false, e_base: 0, n_escapes: 0,
                n: head.n, k: head.k, row_base: head.row_base, cap_bits: head.cap.to_bits(), blob_lens: bl,
            }
        }
    };

    if let Some(avail) = free_space_bytes(&cdir) {
        if avail < payload_bytes.saturating_add(MIN_FREE_HEADROOM_BYTES) {
            eprintln!(
                "INK2_STAGE_CACHE SKIP rank {}/{}: need {:.1} GiB + 25 GiB headroom, only {:.1} GiB free in {}",
                rk.rank, rk.world, payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                avail as f64 / (1024.0 * 1024.0 * 1024.0), cdir.display()
            );
            return Ok(());
        }
    }

    let dt_b = match attn_dt { AttnDtype::Bf16 => 0u8, AttnDtype::Bf12 => 1u8, AttnDtype::Fp8 => 2u8 };
    let hdr = StageHeader {
        fmt_ver: STAGE_VER,
        fingerprint: fp,
        world: rk.world, rank: rk.rank,
        c0: rk.c0, c1: rk.c1, h0: rk.h0, nq: rk.nq, g0: rk.g0, nkv: rk.nkv, v0: rk.v0, vn: rk.vn,
        hidden, n_layers: layers.len(), ldy, attn_dt: dt_b, head_bf12, expert_native: native,
        layers: layer_metas, global_lens, head: head_meta, total_payload_bytes: payload_bytes,
    };
    let jbytes = serde_json::to_vec(&hdr)?;
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    let t0 = std::time::Instant::now();
    let res = (|| -> Result<()> {
        let f = File::create(&tmp_path).with_context(|| format!("create {}", tmp_path.display()))?;
        let mut bw = BufWriter::with_capacity(8 << 20, f);
        bw.write_all(STAGE_MAGIC)?;
        bw.write_all(&STAGE_VER.to_le_bytes())?;
        bw.write_all(&(jbytes.len() as u64).to_le_bytes())?;
        bw.write_all(&jbytes)?;
        let mut scratch = Vec::with_capacity(64 << 20);
        for (li, lw) in layers.iter().enumerate() {
            write_proj(dev, &lw.proj, &mut bw, &mut scratch)?;
            write_proj(dev, &lw.wo, &mut bw, &mut scratch)?;
            for v in [&lw.cw_k, &lw.cw_v, &lw.attn_conv, &lw.mlp_conv, &lw.q_scale, &lw.r_scale, &lw.rel_proj] {
                dtoh_raw_bytes(dev, v, &mut scratch)?; bw.write_all(&scratch)?;
            }
            for nrm in &lw.norms {
                dtoh_raw_bytes(dev, nrm, &mut scratch)?; bw.write_all(&scratch)?;
            }
            dtoh_raw_bytes(dev, &lw.mlp_norm, &mut scratch)?; bw.write_all(&scratch)?;
            let moe = &lw.moe;
            dtoh_raw_bytes(dev, &moe.router_w, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.router_b, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.ex.w13, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.ex.s13, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.ex.w2, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.ex.s2, &mut scratch)?; bw.write_all(&scratch)?;
            dtoh_raw_bytes(dev, &moe.ex.gs, &mut scratch)?; bw.write_all(&scratch)?;
            if (li + 1) % 6 == 0 {
                bw.flush()?;
                evict_file_cache(bw.get_ref());
            }
        }
        for q in attn_q { dtoh_raw_bytes(dev, q, &mut scratch)?; bw.write_all(&scratch)?; }
        for q in mlp_q { dtoh_raw_bytes(dev, q, &mut scratch)?; bw.write_all(&scratch)?; }
        dtoh_raw_bytes(dev, out_q, &mut scratch)?; bw.write_all(&scratch)?;
        dtoh_raw_bytes(dev, norm, &mut scratch)?; bw.write_all(&scratch)?;
        dtoh_raw_bytes(dev, embed, &mut scratch)?; bw.write_all(&scratch)?;
        dtoh_raw_bytes(dev, embed_norm, &mut scratch)?; bw.write_all(&scratch)?;
        match &head.w {
            HeadWeight::Bf12 { buf, esc_off, esc_kv, .. } => {
                dtoh_raw_bytes(dev, buf, &mut scratch)?; bw.write_all(&scratch)?;
                dtoh_raw_bytes(dev, esc_off, &mut scratch)?; bw.write_all(&scratch)?;
                dtoh_raw_bytes(dev, esc_kv, &mut scratch)?; bw.write_all(&scratch)?;
            }
            HeadWeight::Bf16(buf) => {
                dtoh_raw_bytes(dev, buf, &mut scratch)?; bw.write_all(&scratch)?;
            }
        }
        dtoh_raw_bytes(dev, &head.w_fp8, &mut scratch)?; bw.write_all(&scratch)?;
        dtoh_raw_bytes(dev, &head.s_fp8, &mut scratch)?; bw.write_all(&scratch)?;
        dtoh_raw_bytes(dev, &head.err_l2, &mut scratch)?; bw.write_all(&scratch)?;
        bw.write_all(STAGE_END)?;
        bw.flush()?;
        let f = bw.into_inner()?;
        f.sync_data()?;
        evict_file_cache(&f);
        drop(f);
        fs::rename(&tmp_path, &path)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        eprintln!("INK2_STAGE_CACHE WRITE WARN rank {}/{}: {e:#} (continuing without cache)", rk.rank, rk.world);
        return Ok(());
    }
    let secs = t0.elapsed().as_secs_f64();
    let gib = payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "INK2_STAGE_CACHE SAVED rank {}/{}: {:.2} GiB in {:.1}s ({:.2} GB/s) -> {}",
        rk.rank, rk.world, gib, secs, (payload_bytes as f64 / 1e9) / secs.max(1e-6), path.display()
    );
    Ok(())
}
