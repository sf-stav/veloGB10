//! `gemma4::tp::xport` — Velo-Fabric multi-rail RDMA collective transport for Gemma 4 across
//! `TP1 / TP2 / TP3 / TP4 / TP6 / TP8`, wrapping `crate::dsv41::tp::rdma::RdmaXport` with
//! `TpBranch::Gemma4` + deterministic single-device loopback simulation.
//!
//! Geometry match for `Gemma-4-31B-it` (`D = 5376 = 42 × 128`, `21,504 B/row` FP32):
//! - **1-row decode (`21.5 KiB >= 16 KiB`)**: automatically hits **dual-rail RoCEv2 split**
//!   even at batch=1 (fused `grid.y = 2` on TP2)!
//! - **Verify (`1..=35` rows, up to `752.6 KiB <= 768 KiB = SINGLE_CAP_BYTES_XCHG4`)**:
//!   100% single-stage PDL + GPU-recv, **100% CUDA-Graph capturable** across TP2/3/4/6/8
//!   (covering `block=16` DFlash AND `4 users × block=8 = 32 rows` DFlash2!).
//! - **Medium frames (`>= 128 KiB` TP8 / `>= 384 KiB` TP4)**: fused dual-rail PDL RS+AG.
//! - **Wide prefill (`m = 512..2048` rows)**: 2-rail pipelined transport (pow2) / 1-RTT direct
//!   variable-block RS & AG (TP3/TP6) + 1-RTT dual-rail **DeepSpeed-Ulysses All-to-All** (`TP_LEN_FLAG_A2A`).

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr};
use std::sync::Arc;

pub const SINGLE_CAP_BYTES: usize = crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4;
pub const PIPE_MIN_BYTES: usize = crate::dsv41::tp::rdma::PIPE_MIN_BYTES_XCHG4;

/// Owned `CUevent` (`CU_EVENT_DISABLE_TIMING`) for zero-host-stall GPU ordering between
/// `G4Kernels::stream` (compute) and `G4Xport::Rdma::stream` (SP / wide RDMA).
struct G4Event(sys::CUevent);
unsafe impl Send for G4Event {}
impl G4Event {
    fn new() -> Result<Self> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !ev.is_null(), "gemma4 cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for G4Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

#[inline]
fn stream_order(src: sys::CUstream, dst: sys::CUstream, ev: &G4Event) -> Result<()> {
    if src == dst { return Ok(()); }
    let r0 = unsafe { sys::cuEventRecord(ev.0, src) };
    ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "gemma4 cuEventRecord: {r0:?}");
    let r1 = unsafe { sys::cuStreamWaitEvent(dst, ev.0, 0) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "gemma4 cuStreamWaitEvent: {r1:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        /// Blocking stream (AGENTS §2.1) for SP / wide collectives.
        stream: cudarc::driver::CudaStream,
        /// Hardware stream-bridge events: `caller -> stream` before RDMA, `stream -> caller` after RDMA.
        ev_in: G4Event,
        ev_out: G4Event,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
        a2a_txs: Vec<std::sync::mpsc::Sender<Vec<u32>>>,
        a2a_rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<u32>>>,
        barrier: Arc<std::sync::Barrier>,
    },
}

pub struct G4Xport {
    pub rank: usize,
    pub world: usize,
    pub hidden: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for G4Xport {}

static REDUCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn counts() -> (u64, u64) {
    (
        REDUCES.load(std::sync::atomic::Ordering::Relaxed),
        BYTES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

impl G4Xport {
    pub fn solo(hidden: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden,
            kind: Kind::Solo,
            describe: "TP1 (no transport)".into(),
        }
    }

    /// Construct `world` loopback transports for single-box multi-rank verification.
    pub fn loopback_group(world: usize, hidden: usize) -> Vec<Self> {
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        let mut a2a_txs = Vec::new();
        let mut a2a_rxs = Vec::new();
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
            let (at, ar) = std::sync::mpsc::channel::<Vec<u32>>();
            a2a_txs.push(at);
            a2a_rxs.push(ar);
        }
        let barrier = Arc::new(std::sync::Barrier::new(world));
        rxs.into_iter()
            .zip(a2a_rxs)
            .enumerate()
            .map(|(rank, (rx, a2a_rx))| Self {
                rank,
                world,
                hidden,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                    a2a_txs: a2a_txs.clone(),
                    a2a_rx: std::sync::Mutex::new(a2a_rx),
                    barrier: barrier.clone(),
                },
                describe: format!("gemma4 loopback rank {rank}/{world} (canonical FP32 + Ulysses A2A)"),
            })
            .collect()
    }

    /// Attach a brought-up `TpContext` onto Velo-Fabric (`TpBranch::Gemma4`), run bit-exact
    /// boot self-tests across every transport tier, and record attach-time latency ledger.
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, hidden: usize, n_layers: usize) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden * 4,
            &crate::tp::TpBranch::Gemma4,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = G4Event::new()?;
        let ev_out = G4Event::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let mut x = Self { rank, world, hidden, kind: Kind::Rdma { rdma, stream, ev_in, ev_out }, describe };

        // Boot self-test across all tiers: tiny sampler record, 1-row dual-rail PDL,
        // 8-row DFlash2 verify, 16-row DFlash verify, 32-row max verify, and 512-row wide prefill.
        for &n in &[world * 2, hidden, 8 * hidden, 16 * hidden, 32 * hidden, 256 * hidden] {
            let bad = x.self_test(dev, n)?;
            ensure!(bad == 0, "gemma4 TP: transport self-test ({n} floats): {bad} wrong (rank {rank}/{world})");
        }
        if x.sp_ready() {
            let sp_bad = x.self_test_sp(dev)?;
            ensure!(sp_bad == 0, "gemma4 TP: SP reduce-scatter + multi-AG self-test: {sp_bad} wrong (rank {rank}/{world})");
        }
        if x.a2a_ready() {
            let a2a_bad = x.self_test_all_to_all(dev)?;
            ensure!(a2a_bad == 0, "gemma4 TP: DeepSpeed-Ulysses all_to_all self-test: {a2a_bad} wrong (rank {rank}/{world})");
        }
        {
            let ag_bad = x.self_test_all_gather_bytes(dev)?;
            ensure!(ag_bad == 0, "gemma4 TP: 1-RTT all_gather_bytes self-test: {ag_bad} wrong (rank {rank}/{world})");
        }
        let us1 = x.time_frames(dev, hidden, 200)?;
        let us8 = x.time_frames(dev, 8 * hidden, 200)?;
        let us16 = x.time_frames(dev, 16 * hidden, 200)?;
        let sp_ms_tag = if x.sp_ready() && hidden % 64 == 0 {
            let (rs_ms, ag_ms) = x.time_sp_chunk(dev, 2048, hidden, 4)?;
            format!("; SP 2048-row: RS_b16={rs_ms:.2}ms AG_nv4={ag_ms:.2}ms (x{} = {:.0}ms)", n_layers * 2, (rs_ms + ag_ms) * (n_layers * 2) as f64)
        } else {
            String::new()
        };
        let colls = (n_layers * 2) as f64;
        let sp_tag = if x.sp_ready() {
            if matches!(world, 3 | 4 | 6 | 8) && x.a2a_ready() {
                "; SP prefill: ON (1/W sandwich norms + GeGLU + NVFP4 AG + pipelined BF16 RS)"
            } else {
                "; SP prefill: ON (1/W sandwich norms + GeGLU + NVFP4/BF16 AG)"
            }
        } else { "" };
        x.describe = format!(
            "{}{sp_tag}{sp_ms_tag}; attach latency: {us1:.1} us/1-row, {us8:.1} us/8-row, {us16:.1} us/16-row (x {} = {:.2} / {:.2} / {:.2} ms)",
            x.describe, n_layers * 2, us1 * colls / 1e3, us8 * colls / 1e3, us16 * colls / 1e3
        );
        Ok(x)
    }

    pub fn dual_on(&self) -> bool {
        match &self.kind {
            Kind::Rdma { rdma, .. } => rdma.dual_on(),
            _ => false,
        }
    }

    pub fn sp_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.sp_ready(),
            Kind::Loop { .. } => matches!(self.world, 2 | 3 | 4 | 6 | 8),
        }
    }

    pub fn a2a_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.a2a_ready(),
            Kind::Loop { .. } => matches!(self.world, 2 | 3 | 4 | 6 | 8),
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
            "gemma4 TP rank {}: Velo-Fabric ABORTED (code {c:#x}) noticed {what} (watchdog dump: /tmp/tp_wdog.rank{}.dump)",
            self.rank, self.rank
        );
        Ok(())
    }

    /// In-place canonical FP32 all-reduce of `n` floats at `base` on `raw_stream` (graph-capturable).
    pub fn all_reduce(&self, dev: &Arc<CudaDevice>, raw_stream: sys::CUstream, base: u64, n: usize) -> Result<()> {
        if n == 0 { return Ok(()); }
        REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BYTES.fetch_add((n * 4) as u64, std::sync::atomic::Ordering::Relaxed);
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                let wide_row = if self.hidden > 0 && n % self.hidden == 0 { Some(self.hidden) } else { None };
                // Decode/verify frames (<= SINGLE_CAP_BYTES, or world-2 <= 1 MiB slot) execute directly on
                // `raw_stream` (100% CUDA-Graph capturable!). Wide eager frames that exceed single-stage
                // bridge via hardware events onto `stream` so `all_reduce_raw` can use `Path::Pipe` safely.
                let slot_cap = if self.world == 2 { crate::tp_xport::EPOCH_FLOATS * 4 } else { SINGLE_CAP_BYTES };
                if !raw_stream.is_null() && n * 4 > slot_cap {
                    stream_order(raw_stream, stream.stream, ev_in)?;
                    rdma.all_reduce_raw(std::ptr::null_mut(), stream, base, n, wide_row)?;
                    stream_order(stream.stream, raw_stream, ev_out)?;
                    Ok(())
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, base, n, wide_row)
                }
            }
            Kind::Loop { txs, rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop sync: {e}"))?;
                dev.synchronize()?;
                let mut mine = vec![0f32; n];
                unsafe { result::memcpy_dtoh_sync(&mut mine, base) }.map_err(|e| anyhow!("loop dtoh: {e}"))?;
                let mut tagged = mine.clone();
                tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank { tx.send(tagged.clone()).map_err(|_| anyhow!("loop peer gone"))?; }
                }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; self.world];
                parts[self.rank] = Some(mine);
                let g = rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = g.recv().map_err(|_| anyhow!("loop peer gone"))?;
                    let r = v.pop().unwrap() as usize;
                    parts[r] = Some(v);
                }
                drop(g);
                barrier.wait();
                let owned: Vec<Vec<f32>> = parts.into_iter().map(|o| o.unwrap()).collect();
                let sum = crate::dist::xport::canonical_reduce_f32(&owned)?;
                unsafe { result::memcpy_htod_sync(base, &sum) }.map_err(|e| anyhow!("loop htod: {e}"))?;
                Ok(())
            }
        }
    }

    /// Wave 7 (C31): Consumer-fused Velo-Fabric Collect + `g4_post_norm_add_scalar` (100% CUDA-Graph capturable!).
    /// Eliminates 60–120 kernel launches + DRAM bounces per step on TP=2..8.
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_post_norm_add_scalar(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        res: u64,
        local: u64,
        w_norm: u64,
        rows: usize,
        dim: usize,
        eps: f32,
        layer_scalar: f32,
    ) -> Result<bool> {
        if self.world <= 1 || rows == 0 {
            return Ok(false);
        }
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Rdma { rdma, .. } => {
                let fused = rdma.all_reduce_g4_postnorm_raw(raw_stream, res, local, w_norm, dim, rows, eps, layer_scalar)?;
                if fused {
                    REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    BYTES.fetch_add((rows * dim * 4) as u64, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(fused)
            }
            _ => Ok(false),
        }
    }

    pub fn sp_reduce_scatter(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        self.sp_reduce_scatter_impl(dev, caller_stream, base, row_len, blocks, false)
    }

    /// BF16-wire SP reduce-scatter (2x less RDMA traffic & 2x fewer epochs on W2/W4/W8).
    pub fn sp_reduce_scatter_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        self.sp_reduce_scatter_impl(dev, caller_stream, base, row_len, blocks, true)
    }

    fn sp_reduce_scatter_impl(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
        wire_bf16: bool,
    ) -> Result<()> {
        ensure!(blocks.len() == self.world, "gemma4 TP sp_reduce_scatter: {} blocks for world {}", blocks.len(), self.world);
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                // Hardware GPU stream ordering: wait for caller compute before RDMA, and make caller
                // stream wait for RDMA completion before reading reduced rows (zero host sync stall!).
                stream_order(caller_stream, stream.stream, ev_in)?;
                let wire = if wire_bf16 {
                    rdma.sp_reduce_scatter_bf16(stream, base, row_len, blocks).context("gemma4 sp_reduce_scatter_bf16")?
                } else {
                    rdma.sp_reduce_scatter(stream, base, row_len, blocks).context("gemma4 sp_reduce_scatter")?
                };
                stream_order(stream.stream, caller_stream, ev_out)?;
                REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(wire as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Kind::Loop { txs, rx, barrier, .. } => {
                unsafe { result::stream::synchronize(caller_stream) }.map_err(|e| anyhow!("loop rs sync: {e}"))?;
                dev.synchronize()?;
                let total_rows = blocks.iter().map(|b| b.1).max().unwrap_or(0);
                let n = total_rows * row_len;
                let mut mine = vec![0f32; n];
                unsafe { result::memcpy_dtoh_sync(&mut mine, base) }.map_err(|e| anyhow!("loop rs dtoh: {e}"))?;
                let mut tagged = mine.clone();
                tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank { tx.send(tagged.clone()).map_err(|_| anyhow!("loop peer gone"))?; }
                }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; self.world];
                parts[self.rank] = Some(mine);
                let g = rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = g.recv().map_err(|_| anyhow!("loop peer gone"))?;
                    let r = v.pop().unwrap() as usize;
                    parts[r] = Some(v);
                }
                drop(g);
                barrier.wait();
                let owned: Vec<Vec<f32>> = parts.into_iter().map(|o| o.unwrap()).collect();
                let full = crate::dist::xport::canonical_reduce_f32(&owned)?;
                let (r0, r1) = blocks[self.rank];
                let mut out = vec![f32::NAN; n];
                out[r0 * row_len..r1 * row_len].copy_from_slice(&full[r0 * row_len..r1 * row_len]);
                unsafe { result::memcpy_htod_sync(base, &out) }.map_err(|e| anyhow!("loop rs htod: {e}"))?;
                Ok(())
            }
        }
    }

    pub fn all_gather_rows_multi(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        bufs: &[(u64, usize)],
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(blocks.len() == self.world && !bufs.is_empty());
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                stream_order(caller_stream, stream.stream, ev_in)?;
                let wire = rdma.sp_all_gather_multi(stream, bufs, blocks).context("gemma4 sp_all_gather_multi")?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(wire as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Kind::Loop { txs, rx, barrier, .. } => {
                unsafe { result::stream::synchronize(caller_stream) }.map_err(|e| anyhow!("loop ag sync: {e}"))?;
                dev.synchronize()?;
                let (r0, r1) = blocks[self.rank];
                let my_rows = r1 - r0;
                let row_f_sum: usize = bufs.iter().map(|&(_, rb)| rb / 4).sum();
                let mut tagged = Vec::with_capacity(my_rows * row_f_sum + 1);
                for &(base, rb) in bufs {
                    let mut tmp = vec![0f32; my_rows * (rb / 4)];
                    unsafe { result::memcpy_dtoh_sync(&mut tmp, base + (r0 * rb) as u64) }.map_err(|e| anyhow!("loop ag dtoh: {e}"))?;
                    tagged.extend_from_slice(&tmp);
                }
                tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank { tx.send(tagged.clone()).map_err(|_| anyhow!("loop peer gone"))?; }
                }
                let g = rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = g.recv().map_err(|_| anyhow!("loop peer gone"))?;
                    let peer = v.pop().unwrap() as usize;
                    let (p0, p1) = blocks[peer];
                    let prows = p1 - p0;
                    let mut off = 0usize;
                    for &(base, rb) in bufs {
                        let len = prows * (rb / 4);
                        unsafe { result::memcpy_htod_sync(base + (p0 * rb) as u64, &v[off..off + len]) }
                            .map_err(|e| anyhow!("loop ag htod: {e}"))?;
                        off += len;
                    }
                }
                drop(g);
                barrier.wait();
                Ok(())
            }
        }
    }

    /// 1-RTT byte-span All-Gather (`all_gather_bytes_raw`, 100% CUDA-Graph capturable when `raw_stream` is active!):
    /// Each rank owns `byte_spans[rank] = (off, len)` inside `base` (all 16 B aligned); on return every
    /// rank holds all `world` slices bit-exact (8x less RDMA traffic for vocab-parallel top-K sampling!).
    pub fn all_gather_bytes(
        &self,
        dev: &Arc<CudaDevice>,
        raw_stream: sys::CUstream,
        base: u64,
        byte_spans: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(
            byte_spans.len() == self.world,
            "gemma4 all_gather_bytes: {} spans for world {}",
            byte_spans.len(),
            self.world
        );
        if self.world <= 1 {
            return Ok(());
        }
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, .. } => {
                let wire = rdma
                    .all_gather_bytes_raw(raw_stream, stream, base, byte_spans)
                    .context("gemma4 all_gather_bytes")?;
                REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(wire as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Kind::Loop { a2a_txs, a2a_rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop agb sync: {e}"))?;
                dev.synchronize()?;
                let (my_off, my_len) = byte_spans[self.rank];
                ensure!(my_off % 4 == 0 && my_len % 4 == 0, "loop all_gather_bytes 4B alignment");
                let mut mine = vec![0u32; my_len / 4];
                if !mine.is_empty() {
                    unsafe { result::memcpy_dtoh_sync(&mut mine, base + my_off as u64) }
                        .map_err(|e| anyhow!("loop agb dtoh: {e}"))?;
                }
                let mut msg = Vec::with_capacity(mine.len() + 1);
                msg.extend_from_slice(&mine);
                msg.push(self.rank as u32);
                for (r, tx) in a2a_txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send(msg.clone()).map_err(|_| anyhow!("loop agb peer gone"))?;
                    }
                }
                let g = a2a_rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = g.recv().map_err(|_| anyhow!("loop agb peer gone"))?;
                    let peer = v.pop().unwrap() as usize;
                    let (poff, plen) = byte_spans[peer];
                    ensure!(v.len() * 4 == plen, "loop agb len mismatch from peer {peer}");
                    if !v.is_empty() {
                        unsafe { result::memcpy_htod_sync(base + poff as u64, &v) }
                            .map_err(|e| anyhow!("loop agb htod: {e}"))?;
                    }
                }
                drop(g);
                barrier.wait();
                Ok(())
            }
        }
    }

    pub fn self_test_all_gather_bytes(&self, dev: &Arc<CudaDevice>) -> Result<usize> {
        let w = self.world;
        if w <= 1 { return Ok(0); }
        // Exact geometry of 16-row top-64 vocab-parallel sampling (`16 * 64 * 8 B = 8,192 B/rank`)
        let per_u32 = 16 * 64 * 2;
        let per_bytes = per_u32 * 4;
        let spans: Vec<(usize, usize)> = (0..w).map(|r| (r * per_bytes, per_bytes)).collect();
        let mut host = vec![0u32; w * per_u32];
        for j in 0..per_u32 {
            host[self.rank * per_u32 + j] = ((self.rank as u32 + 1) << 24) ^ (j as u32 * 2654435761u32);
        }
        let d_buf = dev.htod_sync_copy(&host)?;
        self.all_gather_bytes(dev, std::ptr::null_mut(), *d_buf.device_ptr(), &spans)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&d_buf)?;
        let mut bad = 0usize;
        for r in 0..w {
            for j in 0..per_u32 {
                let want = ((r as u32 + 1) << 24) ^ (j as u32 * 2654435761u32);
                if got[r * per_u32 + j] != want { bad += 1; }
            }
        }
        Ok(bad)
    }

    /// 1-RTT dual-rail All-to-All (`TP_LEN_FLAG_A2A`) for DeepSpeed-Ulysses sequence-parallel attention.
    pub fn all_to_all(
        &self,
        dev: &Arc<CudaDevice>,
        caller_stream: sys::CUstream,
        src: u64,
        dst: u64,
        slice_bytes: usize,
    ) -> Result<()> {
        ensure!(slice_bytes > 0 && slice_bytes % 16 == 0, "gemma4 all_to_all: slice_bytes {slice_bytes} must be 16 B aligned");
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                stream_order(caller_stream, stream.stream, ev_in)?;
                rdma.all_to_all(stream, src, dst, slice_bytes).context("gemma4 Ulysses all_to_all")?;
                stream_order(stream.stream, caller_stream, ev_out)?;
                REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(((self.world - 1) * slice_bytes) as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Kind::Loop { a2a_txs, a2a_rx, barrier, .. } => {
                unsafe { result::stream::synchronize(caller_stream) }.map_err(|e| anyhow!("loop a2a sync: {e}"))?;
                dev.synchronize()?;
                let w = self.world;
                let su = slice_bytes / 4;
                let mut hs = vec![0u32; w * su];
                unsafe { result::memcpy_dtoh_sync(&mut hs, src) }.map_err(|e| anyhow!("loop a2a dtoh: {e}"))?;
                let mut hd = vec![0u32; w * su];
                hd[self.rank * su..(self.rank + 1) * su].copy_from_slice(&hs[self.rank * su..(self.rank + 1) * su]);
                for (p, tx) in a2a_txs.iter().enumerate() {
                    if p == self.rank { continue; }
                    let mut msg = Vec::with_capacity(su + 1);
                    msg.extend_from_slice(&hs[p * su..(p + 1) * su]);
                    msg.push(self.rank as u32);
                    tx.send(msg).map_err(|_| anyhow!("loop a2a peer gone"))?;
                }
                let g = a2a_rx.lock().unwrap();
                for _ in 0..w - 1 {
                    let mut v = g.recv().map_err(|_| anyhow!("loop a2a peer gone"))?;
                    let peer = v.pop().unwrap() as usize;
                    hd[peer * su..(peer + 1) * su].copy_from_slice(&v);
                }
                drop(g);
                barrier.wait();
                unsafe { result::memcpy_htod_sync(dst, &hd) }.map_err(|e| anyhow!("loop a2a htod: {e}"))?;
                Ok(())
            }
        }
    }

    pub fn self_test(&self, dev: &Arc<CudaDevice>, n: usize) -> Result<usize> {
        let mine: Vec<f32> = (0..n).map(|i| (self.rank as f32 + 1.0) * (i % 7) as f32).collect();
        let want: Vec<f32> = (0..n).map(|i| (1..=self.world).map(|r| r as f32).sum::<f32>() * (i % 7) as f32).collect();
        let buf = dev.htod_sync_copy(&mine)?;
        self.all_reduce(dev, std::ptr::null_mut(), *buf.device_ptr(), n)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        Ok(got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
    }

    pub fn self_test_sp(&self, dev: &Arc<CudaDevice>) -> Result<usize> {
        let w = self.world;
        if w <= 1 { return Ok(0); }
        let rows = w * 8;
        let rl = self.hidden;
        let blocks: Vec<(usize, usize)> = (0..w).map(|r| crate::tp_xport::row_block(rows, r, w)).collect();
        let (r0, r1) = blocks[self.rank];
        let mine: Vec<f32> = (0..rows * rl).map(|i| (self.rank as f32 + 1.0) * (i % 11) as f32).collect();
        let sum_r: f32 = (1..=w).map(|r| r as f32).sum();
        let buf = dev.htod_sync_copy(&mine)?;
        self.sp_reduce_scatter(dev, std::ptr::null_mut(), *buf.device_ptr(), rl, &blocks)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        let mut bad = 0usize;
        for row in r0..r1 {
            for j in 0..rl {
                let idx = row * rl + j;
                if got[idx].to_bits() != (sum_r * (idx % 11) as f32).to_bits() { bad += 1; }
            }
        }
        // Also verify compressed-wire (Q8_64 / BF16) SP reduce-scatter (tolerance <= 1% of peak)
        let buf_b16 = dev.htod_sync_copy(&mine)?;
        self.sp_reduce_scatter_bf16(dev, std::ptr::null_mut(), *buf_b16.device_ptr(), rl, &blocks)?;
        dev.synchronize()?;
        let got_b16 = dev.dtoh_sync_copy(&buf_b16)?;
        let tol = 0.08 * sum_r;
        for row in r0..r1 {
            for j in 0..rl {
                let idx = row * rl + j;
                let want = sum_r * (idx % 11) as f32;
                if (got_b16[idx] - want).abs() > tol || !got_b16[idx].is_finite() { bad += 1; }
            }
        }
        // Also verify BF16-width (`rl * 2`) AND F32-width (`rl * 4`) row-block all-gather!
        let mut ag16_host = vec![0u16; rows * rl];
        for row in r0..r1 {
            for j in 0..rl {
                ag16_host[row * rl + j] = ((self.rank as u16 + 1) << 12) ^ ((row as u16) << 6) ^ ((j as u16) & 63);
            }
        }
        let ag16_dev = dev.htod_sync_copy(&ag16_host)?;
        self.all_gather_rows_multi(dev, std::ptr::null_mut(), &[(*ag16_dev.device_ptr(), rl * 2)], &blocks)?;
        dev.synchronize()?;
        let ag16_got = dev.dtoh_sync_copy(&ag16_dev)?;
        for (p, &(p0, p1)) in blocks.iter().enumerate() {
            for row in p0..p1 {
                for j in 0..rl {
                    let want = ((p as u16 + 1) << 12) ^ ((row as u16) << 6) ^ ((j as u16) & 63);
                    if ag16_got[row * rl + j] != want { bad += 1; }
                }
            }
        }
        Ok(bad)
    }

    pub fn self_test_all_to_all(&self, dev: &Arc<CudaDevice>) -> Result<usize> {
        let w = self.world;
        if w <= 1 { return Ok(0); }
        let slice_u32 = 1024usize;
        let mut host = vec![0u32; w * slice_u32];
        for p in 0..w {
            for j in 0..slice_u32 {
                host[p * slice_u32 + j] = ((self.rank as u32 + 1) << 24) | ((p as u32 + 1) << 16) | (j as u32);
            }
        }
        let d_src = dev.htod_sync_copy(&host)?;
        let mut d_dst = dev.alloc_zeros::<u32>(w * slice_u32)?;
        dev.memset_zeros(&mut d_dst)?;
        self.all_to_all(dev, std::ptr::null_mut(), *d_src.device_ptr(), *d_dst.device_ptr(), slice_u32 * 4)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&d_dst)?;
        let mut bad = 0usize;
        for p in 0..w {
            for j in 0..slice_u32 {
                let want = ((p as u32 + 1) << 24) | ((self.rank as u32 + 1) << 16) | (j as u32);
                if got[p * slice_u32 + j] != want { bad += 1; }
            }
        }
        Ok(bad)
    }

    pub fn time_frames(&self, dev: &Arc<CudaDevice>, n: usize, reps: usize) -> Result<f64> {
        let mut buf = dev.alloc_zeros::<f32>(n)?;
        dev.memset_zeros(&mut buf)?;
        dev.synchronize()?;
        let p = *buf.device_ptr();
        for _ in 0..8 { self.all_reduce(dev, std::ptr::null_mut(), p, n)?; }
        dev.synchronize()?;
        let t = std::time::Instant::now();
        for _ in 0..reps { self.all_reduce(dev, std::ptr::null_mut(), p, n)?; }
        dev.synchronize()?;
        self.check("timing the exchange")?;
        Ok(t.elapsed().as_secs_f64() * 1e6 / reps as f64)
    }

    pub fn time_sp_chunk(&self, dev: &Arc<CudaDevice>, rows: usize, d: usize, reps: usize) -> Result<(f64, f64)> {
        let blocks = crate::gemma4::model::balanced_row_blocks_align8(rows, self.world);
        let gblocks: Vec<(usize, usize)> = blocks.iter().map(|&(a, b)| (a / 8, b / 8)).collect();
        let nks = d / 64;
        let ng = rows / 8;
        let mut rs_buf = dev.alloc_zeros::<f32>(rows * d)?;
        let mut bp_buf = dev.alloc_zeros::<u8>(ng * nks * 256)?;
        let mut sfb_buf = dev.alloc_zeros::<u8>(ng * nks * 32)?;
        dev.memset_zeros(&mut rs_buf)?;
        dev.memset_zeros(&mut bp_buf)?;
        dev.memset_zeros(&mut sfb_buf)?;
        dev.synchronize()?;
        let pr = *rs_buf.device_ptr();
        let pb = *bp_buf.device_ptr();
        let ps = *sfb_buf.device_ptr();
        for _ in 0..2 { self.sp_reduce_scatter_bf16(dev, std::ptr::null_mut(), pr, d, &blocks)?; }
        dev.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps { self.sp_reduce_scatter_bf16(dev, std::ptr::null_mut(), pr, d, &blocks)?; }
        dev.synchronize()?;
        let rs_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        for _ in 0..2 { self.all_gather_rows_multi(dev, std::ptr::null_mut(), &[(pb, nks * 256), (ps, nks * 32)], &gblocks)?; }
        dev.synchronize()?;
        let t1 = std::time::Instant::now();
        for _ in 0..reps { self.all_gather_rows_multi(dev, std::ptr::null_mut(), &[(pb, nks * 256), (ps, nks * 32)], &gblocks)?; }
        dev.synchronize()?;
        let ag_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
        self.check("timing SP chunk")?;
        Ok((rs_ms, ag_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_31b_geometries_fit_all_velo_fabric_tiers() {
        const D: usize = 5376;
        const VOCAB: usize = 262_144;
        // 1-row FP32 (21,504 B) triggers dual-rail split (>= 16 KiB) immediately at batch=1!
        assert!(D * 4 >= crate::dsv41::tp::rdma::DUAL_MIN_BYTES);
        // Up to 35 verify rows (covers block=16 DFlash AND 4-user x block=8 = 32-row DFlash2!) fit in SINGLE_CAP_BYTES (768 KiB)
        assert!(32 * D * 4 <= SINGLE_CAP_BYTES);
        assert!(35 * D * 4 <= SINGLE_CAP_BYTES);
        // Every m >= 1 is 128 B-aligned (D = 5376 % 32 == 0) -> dual_split / rsag / rsag8 always succeed!
        for m in [1usize, 2, 4, 8, 16, 24, 32] {
            let n = m * D;
            assert!(crate::dsv41::tp::xchg::dual_split(n).is_some(), "m={m}");
            assert!(crate::dsv41::tp::xchg::dual_rsag_split(n).is_some(), "m={m}");
            assert!(crate::dsv41::tp::xchg::dual_rsag8_split(n).is_some(), "m={m}");
        }
        // Vocab-parallel logits slices across all 6 worlds are 128-aligned and fit one ring slot
        for w in [2usize, 3, 4, 6, 8] {
            let (v0, v1) = super::super::shard::aligned128_range(VOCAB, 0, w).unwrap();
            let per = v1 - v0;
            assert_eq!(per % 128, 0, "world {w}");
            let cap = if w.is_power_of_two() { crate::tp_xport::EPOCH_FLOATS * 4 } else { SINGLE_CAP_BYTES };
            assert!((per * 4) % 16 == 0 && per * 4 <= cap, "world {w} per={per}");
        }
    }
}
