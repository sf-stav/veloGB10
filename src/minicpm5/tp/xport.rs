//! `minicpm5::tp::xport` — Velo-Fabric multi-rail RDMA collective transport for `MiniCPM5`
//! (`TP ∈ {1, 2, 3, 4, 6, 8}`), wrapping `crate::dsv41::tp::rdma::RdmaXport` (`TpBranch::MiniCpm5`):
//!   - Dual-rail `BF16` wire AllReduce (`all_reduce_bf16_io_raw` / `all_reduce_raw_b16`) DEFAULT ON
//!   - Fused 1-RTT `AR + ResAdd + RMSNorm` (`all_reduce_ling32_resnorm_raw`)
//!   - 1-RTT `all_gather_bytes_raw` (VP-Top64, DWarp Top-64 shortlist, Subgroup CP-KV)
//!   - `--minicpm5-wire-fp32` escape hatch (`all_reduce_raw` FP32)
//!   - Deterministic CPU-only multi-rank loopback transport (`cpu_loopback_group`) for GPU-free tests!

use anyhow::{anyhow, bail, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;

struct Mc5Event(sys::CUevent);
unsafe impl Send for Mc5Event {}
impl Mc5Event {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "mc5 cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for Mc5Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &Mc5Event) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "mc5 cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "mc5 cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: Mc5Event,
        ev_out: Mc5Event,
    },
    CpuLoop {
        f32_txs: Vec<mpsc::Sender<(usize, Vec<f32>)>>,
        f32_rx: Mutex<mpsc::Receiver<(usize, Vec<f32>)>>,
        u8_txs: Vec<mpsc::Sender<(usize, Vec<u8>)>>,
        u8_rx: Mutex<mpsc::Receiver<(usize, Vec<u8>)>>,
        barrier: Arc<Barrier>,
    },
}

pub struct MiniCpm5Xport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    pub wire_bf16: bool,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for MiniCpm5Xport {}

static MC5_REDUCES: AtomicU64 = AtomicU64::new(0);
static MC5_BYTES: AtomicU64 = AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (MC5_REDUCES.load(Ordering::Relaxed), MC5_BYTES.load(Ordering::Relaxed))
}

impl MiniCpm5Xport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            wire_bf16: true,
            kind: Kind::Solo,
            describe: "TP1 (solo)".into(),
        }
    }

    /// Construct `world` CPU-only loopback transports (zero CUDA calls; deterministic ascending rank sum).
    pub fn cpu_loopback_group(world: usize, hidden: usize, wire_bf16: bool) -> Vec<Self> {
        let mut f32_txs = Vec::with_capacity(world);
        let mut f32_rxs = Vec::with_capacity(world);
        let mut u8_txs = Vec::with_capacity(world);
        let mut u8_rxs = Vec::with_capacity(world);
        for _ in 0..world {
            let (ft, fr) = mpsc::channel();
            f32_txs.push(ft);
            f32_rxs.push(fr);
            let (ut, ur) = mpsc::channel();
            u8_txs.push(ut);
            u8_rxs.push(ur);
        }
        let barrier = Arc::new(Barrier::new(world));
        f32_rxs
            .into_iter()
            .zip(u8_rxs)
            .enumerate()
            .map(|(rank, (f32_rx, u8_rx))| Self {
                rank,
                world,
                hidden,
                wire_bf16,
                kind: Kind::CpuLoop {
                    f32_txs: f32_txs.clone(),
                    f32_rx: Mutex::new(f32_rx),
                    u8_txs: u8_txs.clone(),
                    u8_rx: Mutex::new(u8_rx),
                    barrier: barrier.clone(),
                },
                describe: format!("minicpm5 cpu-loopback rank {rank}/{world}"),
            })
            .collect()
    }

    pub fn attach(
        dev: &Arc<CudaDevice>,
        ctx: crate::tp::TpContext,
        hidden: usize,
        wire_bf16: bool,
    ) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::MiniCpm5,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        // ST-PTX-016: Isolate RDMA transport stream to REMOTE memory sync domain on Blackwell!
        let _ = crate::l2_pin::set_stream_mem_sync_domain(stream.stream, true);
        let ev_in = Mc5Event::new()?;
        let ev_out = Mc5Event::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {} wire={}", rdma.describe, if wire_bf16 { "bf16" } else { "fp32" });
        Ok(Self {
            rank,
            world,
            hidden,
            wire_bf16,
            kind: Kind::Rdma { rdma, stream, ev_in, ev_out },
            describe,
        })
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let code = match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.abort_code(),
            _ => 0,
        };
        ensure!(code == 0, "minicpm5 TP rank {}: Velo-Fabric ABORTED ({code:#x}) at {what}", self.rank);
        Ok(())
    }

    /// Dual-rail BF16 in-place AllReduce (`bf16_ptr`, `n` BF16 elements). Returns `Ok(true)` if
    /// handled directly on the BF16 buffer, or `Ok(false)` if caller should use FP32 `all_reduce_f32`.
    pub fn try_all_reduce_bf16_io(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        bf16_ptr: u64,
        n: usize,
    ) -> Result<bool> {
        if !self.wire_bf16 || n == 0 || self.world <= 1 {
            return Ok(self.world <= 1);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;
                let ok = rdma.all_reduce_bf16_io_raw(raw_stream, stream, bf16_ptr, n)?;
                if ok {
                    MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
                    MC5_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                }
                Ok(ok)
            }
            Kind::CpuLoop { .. } => Ok(false),
        }
    }

    /// ST-TP-018: High-bandwidth Prefill BF16-in/BF16-out AllReduce using pipelined `Q8_128` Direct RS+AG
    /// (`world >= 3`, `n * 2 >= 256 KiB` -> ~4-8x less wire on TP=4..8, zero f32<->bf16 staging!),
    /// with chunked BF16-IO Direct RS+AG / 1-RTT fallback for `world == 2` or small tails.
    pub fn try_all_reduce_bf16_prefill(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        bf16_ptr: u64,
        n: usize,
    ) -> Result<bool> {
        if !self.wire_bf16 || n == 0 || self.world <= 1 {
            return Ok(self.world <= 1);
        }
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;
                // 1. Pipelined RHT32+Q8_128 Direct RS+AG for large wide frames (`world >= 3`, `>= 256 KiB`)
                if self.world >= 3 && n * 2 >= 262_144 {
                    if let Some(q8_chunk) = rdma.wide_bf16_direct_rsag_q8_chunk(n) {
                        let align = 256 * self.world;
                        let min_b = rdma.direct_rsag_min_bytes();
                        let mut off = 0usize;
                        let mut batch: Vec<(u64, usize)> = Vec::with_capacity(8);
                        while off < n {
                            let rem = n - off;
                            if rem >= align && rem * 2 >= min_b {
                                let c = if rem > q8_chunk {
                                    q8_chunk
                                } else {
                                    (rem / align) * align
                                };
                                batch.push((bf16_ptr + (off * 2) as u64, c));
                                off += c;
                            } else {
                                break;
                            }
                        }
                        if !batch.is_empty()
                            && rdma.all_reduce_bf16_rsag_q8_batch_raw(raw_stream, stream, &batch, 0)?
                        {
                            MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
                            MC5_BYTES.fetch_add((off) as u64, Ordering::Relaxed);
                            if off == n {
                                return Ok(true);
                            }
                            let rem = n - off;
                            if rem % 8 == 0
                                && rdma.all_reduce_bf16_io_raw(raw_stream, stream, bf16_ptr + (off * 2) as u64, rem)?
                            {
                                MC5_BYTES.fetch_add((rem * 2) as u64, Ordering::Relaxed);
                                return Ok(true);
                            }
                            // Should never happen when `H = 2048`, since `rem % 8 == 0` and `rem < align`!
                            return Ok(false);
                        }
                    }
                }
                // 2. Chunked native BF16-IO (handles TP=2 and medium prefill chunks with 0 f32<->bf16 bounce!)
                if n % 8 == 0 {
                    let slot_cap = if self.world == 2 {
                        crate::tp_xport::EPOCH_FLOATS * 4
                    } else {
                        SINGLE_CAP_BYTES
                    };
                    let max_elems = ((slot_cap / 2) / 8).max(1) * 8;
                    let mut off = 0usize;
                    while off < n {
                        let c = (n - off).min(max_elems);
                        if !rdma.all_reduce_bf16_io_raw(raw_stream, stream, bf16_ptr + (off * 2) as u64, c)? {
                            // Only safe to fall back if nothing was reduced yet
                            if off == 0 {
                                return Ok(false);
                            }
                            bail!("mc5 try_all_reduce_bf16_prefill partial failure at off={off}/{n}");
                        }
                        off += c;
                    }
                    MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
                    MC5_BYTES.fetch_add((n * 2) as u64, Ordering::Relaxed);
                    return Ok(true);
                }
                Ok(false)
            }
            Kind::CpuLoop { .. } => Ok(false),
        }
    }

    /// ST-TP-004 + ST-TP-011: Consumer-fused 1-RTT BF16 AllReduce + ResidualAdd + exact BF16-rounded RMSNorm
    /// + K22 parallel dual-rail CertiSum + interruptible RDMA-wait L2 weight prefetch (`pf_ptr, pf_bytes`)!
    /// Eliminates 66 kernel launches & 66 DRAM round-trips per decode step on TP=2..8!
    #[allow(clippy::too_many_arguments)]
    pub fn try_all_reduce_resnorm_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        normed_bf16: u64,
        residual_bf16: u64,
        local_bf16: u64,
        w_norm_bf16: u64,
        dim: usize,
        batch: usize,
        eps: f32,
        pf_ptr: u64,
        pf_bytes: u32,
    ) -> Result<bool> {
        if !self.wire_bf16 || self.world <= 1 || batch == 0 {
            return Ok(false);
        }
        match &self.kind {
            Kind::Rdma { rdma, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;
                let ok = rdma.all_reduce_k31_resnorm_raw(
                    raw_stream,
                    normed_bf16,
                    residual_bf16,
                    local_bf16,
                    w_norm_bf16,
                    dim,
                    batch,
                    eps,
                    true, // exact MiniCPM5MoeRMSNorm: bf16(x * inv) * w
                    pf_ptr,
                    pf_bytes,
                )?;
                if ok {
                    MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
                    MC5_BYTES.fetch_add((dim * batch * 2) as u64, Ordering::Relaxed);
                }
                Ok(ok)
            }
            _ => Ok(false),
        }
    }

    /// Canonical FP32-buffer AllReduce (`base` F32 ptr, `n` floats), automatically using
    /// BF16 wire (`all_reduce_raw_b16`) when `self.wire_bf16` is true, and chunking cleanly inside CUDA Graphs!
    pub fn all_reduce_f32(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 || self.world <= 1 {
            return Ok(());
        }
        MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
        MC5_BYTES.fetch_add((n * if self.wire_bf16 { 2 } else { 4 }) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;
                let wide_row = if self.hidden > 0 && n % self.hidden == 0 { Some(self.hidden) } else { None };
                let slot_cap = if self.world == 2 {
                    crate::tp_xport::EPOCH_FLOATS * 4
                } else {
                    SINGLE_CAP_BYTES
                };
                let capturing = if raw_stream.is_null() {
                    false
                } else {
                    let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                    unsafe {
                        sys::cuStreamIsCapturing(raw_stream, &mut st) == sys::CUresult::CUDA_SUCCESS
                            && st == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                    }
                };
                let call_rdma = |st: sys::CUstream, ptr: u64, len: usize, wr: Option<usize>| -> Result<()> {
                    if self.wire_bf16 {
                        rdma.all_reduce_raw_b16(st, stream, ptr, len, wr)
                    } else {
                        rdma.all_reduce_raw(st, stream, ptr, len, wr)
                    }
                };
                if !raw_stream.is_null() && n * 4 > slot_cap {
                    if capturing {
                        let align = if wide_row.is_some() && self.hidden * 4 <= slot_cap { self.hidden } else { 4 };
                        let max_chunk = ((slot_cap / 4) / align).max(1) * align;
                        let mut off = 0usize;
                        while off < n {
                            let len = (n - off).min(max_chunk);
                            let sw = if self.hidden > 0 && len % self.hidden == 0 { Some(self.hidden) } else { None };
                            call_rdma(raw_stream, base + (off * 4) as u64, len, sw)?;
                            off += len;
                        }
                        Ok(())
                    } else {
                        stream_order(raw_stream, stream.stream, ev_in)?;
                        call_rdma(std::ptr::null_mut(), base, n, wide_row)?;
                        stream_order(stream.stream, raw_stream, ev_out)?;
                        Ok(())
                    }
                } else {
                    call_rdma(raw_stream, base, n, wide_row)
                }
            }
            Kind::CpuLoop { .. } => bail!("all_reduce_f32 (GPU ptr) called on CpuLoop; use host_all_reduce_f32"),
        }
    }

    /// 1-RTT GPU AllGather of 16B-aligned per-rank byte spans (`byte_spans[rank] = (off, len)`).
    pub fn all_gather_bytes(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        byte_spans: &[(usize, usize)],
    ) -> Result<()> {
        if self.world <= 1 {
            return Ok(());
        }
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, .. } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;
                let total = rdma.all_gather_bytes_raw(raw_stream, stream, base, byte_spans)?;
                MC5_BYTES.fetch_add(total as u64, Ordering::Relaxed);
                Ok(())
            }
            Kind::CpuLoop { .. } => bail!("all_gather_bytes (GPU ptr) called on CpuLoop"),
        }
    }

    /// Host-buffer canonical FP32 AllReduce (exact BF16 wire simulation when `wire_bf16` is true!).
    pub fn host_all_reduce_f32(&self, buf: &mut [f32]) -> Result<()> {
        if buf.is_empty() || self.world <= 1 {
            return Ok(());
        }
        MC5_REDUCES.fetch_add(1, Ordering::Relaxed);
        MC5_BYTES.fetch_add((buf.len() * if self.wire_bf16 { 2 } else { 4 }) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::CpuLoop { f32_txs, f32_rx, barrier, .. } => {
                let mine: Vec<f32> = if self.wire_bf16 {
                    buf.iter().map(|&v| crate::minicpm5::cpu::bf16_round_f32(v)).collect()
                } else {
                    buf.to_vec()
                };
                for (r, tx) in f32_txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send((self.rank, mine.clone())).map_err(|_| anyhow!("loop peer gone"))?;
                    }
                }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; self.world];
                parts[self.rank] = Some(mine);
                {
                    let rx = f32_rx.lock().unwrap();
                    for _ in 0..(self.world - 1) {
                        let (r, v) = rx.recv().map_err(|_| anyhow!("loop peer gone"))?;
                        parts[r] = Some(v);
                    }
                }
                barrier.wait();
                for i in 0..buf.len() {
                    let mut s = 0.0f32;
                    for p in &parts {
                        s += p.as_ref().unwrap()[i];
                    }
                    buf[i] = s;
                }
                Ok(())
            }
            Kind::Rdma { .. } => bail!("host_all_reduce_f32 unsupported on Rdma"),
        }
    }

    pub fn host_all_gather_bytes(&self, mine: &[u8]) -> Result<Vec<Vec<u8>>> {
        if self.world <= 1 {
            return Ok(vec![mine.to_vec()]);
        }
        match &self.kind {
            Kind::Solo => Ok(vec![mine.to_vec()]),
            Kind::CpuLoop { u8_txs, u8_rx, barrier, .. } => {
                for (r, tx) in u8_txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send((self.rank, mine.to_vec())).map_err(|_| anyhow!("loop peer gone"))?;
                    }
                }
                let mut parts: Vec<Option<Vec<u8>>> = vec![None; self.world];
                parts[self.rank] = Some(mine.to_vec());
                {
                    let rx = u8_rx.lock().unwrap();
                    for _ in 0..(self.world - 1) {
                        let (r, v) = rx.recv().map_err(|_| anyhow!("loop peer gone"))?;
                        parts[r] = Some(v);
                    }
                }
                barrier.wait();
                Ok(parts.into_iter().map(|o| o.unwrap()).collect())
            }
            Kind::Rdma { .. } => bail!("host_all_gather_bytes unsupported on Rdma"),
        }
    }
}
