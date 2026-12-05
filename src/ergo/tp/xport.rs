//! `ergo::tp::xport` — Velo-Fabric multi-rail RDMA collective transport for Amazon Ergo
//! (`TP ∈ {1, 2, 3, 4, 6, 8}`), wrapping `crate::dsv41::tp::rdma::RdmaXport` with
//! `TpBranch::Ergo` + deterministic CPU loopback simulation for GPU-free unit testing.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;

struct ErgoEvent(sys::CUevent);
unsafe impl Send for ErgoEvent {}
impl ErgoEvent {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "ergo cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for ErgoEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &ErgoEvent) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "ergo cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "ergo cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: ErgoEvent,
        ev_out: ErgoEvent,
    },
    /// CPU-only multi-rank loopback transport (zero CUDA calls — tested in `cargo test --lib`!).
    CpuLoop {
        f32_txs: Vec<mpsc::Sender<(usize, Vec<f32>)>>,
        f32_rx: Mutex<mpsc::Receiver<(usize, Vec<f32>)>>,
        u8_txs: Vec<mpsc::Sender<(usize, Vec<u8>)>>,
        u8_rx: Mutex<mpsc::Receiver<(usize, Vec<u8>)>>,
        barrier: Arc<Barrier>,
    },
}

pub struct ErgoXport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for ErgoXport {}

static ERGO_REDUCES: AtomicU64 = AtomicU64::new(0);
static ERGO_BYTES: AtomicU64 = AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (ERGO_REDUCES.load(Ordering::Relaxed), ERGO_BYTES.load(Ordering::Relaxed))
}

impl ErgoXport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            kind: Kind::Solo,
            describe: "TP1 (solo)".into(),
        }
    }

    /// Construct `world` CPU-only loopback transports (zero CUDA calls; deterministic canonical order).
    pub fn cpu_loopback_group(world: usize, hidden: usize) -> Vec<Self> {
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
                kind: Kind::CpuLoop {
                    f32_txs: f32_txs.clone(),
                    f32_rx: Mutex::new(f32_rx),
                    u8_txs: u8_txs.clone(),
                    u8_rx: Mutex::new(u8_rx),
                    barrier: barrier.clone(),
                },
                describe: format!("ergo cpu-loopback rank {rank}/{world}"),
            })
            .collect()
    }

    /// Attach a brought-up `TpContext` onto Velo-Fabric (`TpBranch::Ergo`).
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, hidden: usize) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::Ergo,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = ErgoEvent::new()?;
        let ev_out = ErgoEvent::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        Ok(Self {
            rank,
            world,
            hidden,
            kind: Kind::Rdma { rdma, stream, ev_in, ev_out },
            describe,
        })
    }

    pub fn sp_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.sp_ready(),
            Kind::CpuLoop { .. } => self.world >= 2,
        }
    }

    pub fn a2a_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.a2a_ready(),
            Kind::CpuLoop { .. } => self.world >= 2,
        }
    }

    pub fn abort_code(&self) -> u64 {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.abort_code(),
            _ => 0,
        }
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let c = self.abort_code();
        ensure!(
            c == 0,
            "ergo TP rank {}: Velo-Fabric ABORTED (code {c:#x}) at {what}",
            self.rank
        );
        Ok(())
    }

    /// Canonical FP32 in-place all-reduce on GPU device pointer `base` (`n` floats).
    pub fn all_reduce(&self, dev: &Arc<CudaDevice>, raw_stream: sys::CUstream, base: u64, n: usize) -> Result<()> {
        if n == 0 || self.world <= 1 {
            return Ok(());
        }
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add((n * 4) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
                let wide_row = if self.hidden > 0 && n % self.hidden == 0 {
                    Some(self.hidden)
                } else {
                    None
                };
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
                if !raw_stream.is_null() && n * 4 > slot_cap {
                    if capturing {
                        // Stay strictly inside the capturing stream by chunking into <= slot_cap slices
                        // (aligned to hidden if divisible, else 4 floats = 16 B). Keeps M=9 DSpark verify
                        // Inner-TP all-reduce (2.25 MiB) 100% CUDA-Graph capturable on TP=2/3/4/6/8!
                        let align = if wide_row.is_some() && self.hidden > 0 && self.hidden * 4 <= slot_cap {
                            self.hidden
                        } else {
                            4
                        };
                        let max_chunk = ((slot_cap / 4) / align).max(1) * align;
                        let mut off = 0usize;
                        while off < n {
                            let len = (n - off).min(max_chunk);
                            let sub_wide = if self.hidden > 0 && len % self.hidden == 0 {
                                Some(self.hidden)
                            } else {
                                None
                            };
                            rdma.all_reduce_raw(raw_stream, stream, base + (off * 4) as u64, len, sub_wide)?;
                            off += len;
                        }
                        Ok(())
                    } else {
                        stream_order(raw_stream, stream.stream, ev_in)?;
                        rdma.all_reduce_raw(std::ptr::null_mut(), stream, base, n, wide_row)?;
                        stream_order(stream.stream, raw_stream, ev_out)?;
                        Ok(())
                    }
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, base, n, wide_row)
                }
            }
            Kind::CpuLoop { .. } => {
                anyhow::bail!("ErgoXport::all_reduce (GPU ptr) called on CpuLoop; use host_all_reduce_f32")
            }
        }
    }

    /// Host-buffer canonical FP32 all-reduce (deterministic ascending rank sum; works on Solo & CpuLoop).
    pub fn host_all_reduce_f32(&self, buf: &mut [f32]) -> Result<()> {
        if buf.is_empty() || self.world <= 1 {
            return Ok(());
        }
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add((buf.len() * 4) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::CpuLoop { f32_txs, f32_rx, barrier, .. } => {
                let mine = buf.to_vec();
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
            Kind::Rdma { .. } => anyhow::bail!("host_all_reduce_f32 not supported on Rdma; use all_reduce"),
        }
    }

    /// Host-buffer all-gather of equal-or-variable byte slices (used by vocab-parallel record merge & tests).
    pub fn host_all_gather_bytes(&self, mine: &[u8]) -> Result<Vec<Vec<u8>>> {
        if self.world <= 1 {
            return Ok(vec![mine.to_vec()]);
        }
        ERGO_BYTES.fetch_add((mine.len() * self.world) as u64, Ordering::Relaxed);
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
            Kind::Rdma { .. } => anyhow::bail!("host_all_gather_bytes on Rdma: use device all_gather_bytes"),
        }
    }

    /// Host-buffer 1-RTT All-to-All (`send[peer]` -> `recv[peer]`) for Ulysses SP verification.
    pub fn host_all_to_all_bytes(&self, send_per_peer: &[Vec<u8>]) -> Result<Vec<Vec<u8>>> {
        ensure!(send_per_peer.len() == self.world, "a2a len {} != world {}", send_per_peer.len(), self.world);
        if self.world <= 1 {
            return Ok(send_per_peer.to_vec());
        }
        match &self.kind {
            Kind::Solo => Ok(send_per_peer.to_vec()),
            Kind::CpuLoop { u8_txs, u8_rx, barrier, .. } => {
                for (r, tx) in u8_txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send((self.rank, send_per_peer[r].clone())).map_err(|_| anyhow!("loop peer gone"))?;
                    }
                }
                let mut recv: Vec<Option<Vec<u8>>> = vec![None; self.world];
                recv[self.rank] = Some(send_per_peer[self.rank].clone());
                {
                    let rx = u8_rx.lock().unwrap();
                    for _ in 0..(self.world - 1) {
                        let (src_r, v) = rx.recv().map_err(|_| anyhow!("loop peer gone"))?;
                        recv[src_r] = Some(v);
                    }
                }
                barrier.wait();
                Ok(recv.into_iter().map(|o| o.unwrap()).collect())
            }
            Kind::Rdma { .. } => anyhow::bail!("host_all_to_all_bytes on Rdma: use device all_to_all_bf16"),
        }
    }

    /// Device-side 1-RTT All-to-All for DeepSpeed-Ulysses BF16 head/sequence exchange on Velo-Fabric.
    pub fn all_to_all_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        send_base: u64,
        recv_base: u64,
        slice_bytes: usize,
    ) -> Result<()> {
        if self.world <= 1 || slice_bytes == 0 {
            return Ok(());
        }
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add((slice_bytes * self.world) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                rdma.all_to_all(stream, send_base, recv_base, slice_bytes)?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                Ok(())
            }
            Kind::CpuLoop { .. } => anyhow::bail!("all_to_all_bf16 requires Rdma"),
        }
    }

    /// Device-side 1-RTT AllGather over `byte_spans: &[(byte_off, byte_len)]` in-place at `base`.
    pub fn all_gather_bytes(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        byte_spans: &[(usize, usize)],
    ) -> Result<()> {
        if self.world <= 1 || byte_spans.is_empty() {
            return Ok(());
        }
        let total: usize = byte_spans.iter().map(|s| s.1).sum();
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add(total as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                let _ = rdma.all_gather_bytes_raw(std::ptr::null_mut(), stream, base, byte_spans)?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                Ok(())
            }
            Kind::CpuLoop { .. } => anyhow::bail!("all_gather_bytes requires Rdma"),
        }
    }

    /// Device-side SP ReduceScatter (BF16/Q8 wire) across `blocks: &[(start_row, end_row)]`.
    pub fn reduce_scatter_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        if self.world <= 1 || blocks.is_empty() {
            return Ok(());
        }
        let total_rows: usize = blocks.iter().map(|b| b.1.saturating_sub(b.0)).sum();
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add((total_rows * row_len * 2) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                let _ = rdma.sp_reduce_scatter_bf16(stream, base, row_len, blocks)?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                Ok(())
            }
            Kind::CpuLoop { .. } => anyhow::bail!("reduce_scatter_bf16 requires Rdma"),
        }
    }

    /// Device-side exact FP32 SP ReduceScatter across `blocks: &[(start_row, end_row)]`
    /// (zero Q8 quantization / epoch-dependent EDEN dither — 0-ULP bit-exact to `all_reduce`).
    pub fn reduce_scatter_f32(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        if self.world <= 1 || blocks.is_empty() {
            return Ok(());
        }
        let total_rows: usize = blocks.iter().map(|b| b.1.saturating_sub(b.0)).sum();
        ERGO_REDUCES.fetch_add(1, Ordering::Relaxed);
        ERGO_BYTES.fetch_add((total_rows * row_len * 4) as u64, Ordering::Relaxed);
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }
                    .map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
                stream_order(caller_stream, stream.stream, ev_in)?;
                let _ = rdma.sp_reduce_scatter(stream, base, row_len, blocks)?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                Ok(())
            }
            Kind::CpuLoop { .. } => anyhow::bail!("reduce_scatter_f32 requires Rdma"),
        }
    }
}
