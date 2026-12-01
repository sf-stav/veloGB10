//! `ling32::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport` with
//! `TpBranch::Ling32`, `row_bytes = 2560 * 4 = 10 KiB`), hardware event-bridged wide collectives,
//! pipelined 1-RTT `Q8_64` SP reduce-scatter + multi-buffer all-gather, plus deterministic host
//! loopback simulation for single-box unit/oracle testing across TP=2/3/4/6/8.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr, DeviceSlice};
use std::sync::Arc;

const SINGLE_CAP_BYTES: usize = 768 * 1024;

struct L32Event(sys::CUevent);
unsafe impl Send for L32Event {}
unsafe impl Sync for L32Event {}

impl L32Event {
    fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for L32Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

fn stream_order(from: sys::CUstream, to: sys::CUstream, ev: &L32Event) -> Result<()> {
    let r1 = unsafe { sys::cuEventRecord(ev.0, from) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r1:?}");
    let r2 = unsafe { sys::cuStreamWaitEvent(to, ev.0, 0) };
    ensure!(r2 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent: {r2:?}");
    Ok(())
}

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: L32Event,
        ev_out: L32Event,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
        b_txs: Vec<std::sync::mpsc::Sender<(usize, Vec<u8>)>>,
        b_rx: std::sync::Mutex<std::sync::mpsc::Receiver<(usize, Vec<u8>)>>,
        barrier: Arc<std::sync::Barrier>,
    },
}

pub struct Xport {
    pub rank: usize,
    pub world: usize,
    kind: Kind,
    pub describe: String,
    ag_buf: std::sync::Mutex<Option<cudarc::driver::CudaSlice<f32>>>,
}
unsafe impl Send for Xport {}

impl Xport {
    pub fn solo() -> Self {
        Self {
            rank: 0,
            world: 1,
            kind: Kind::Solo,
            describe: "TP=1 (solo)".into(),
            ag_buf: std::sync::Mutex::new(None),
        }
    }

    pub fn loopback_group(world: usize) -> Vec<Self> {
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        let mut b_txs = Vec::new();
        let mut b_rxs = Vec::new();
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
            let (bt, br) = std::sync::mpsc::channel::<(usize, Vec<u8>)>();
            b_txs.push(bt);
            b_rxs.push(br);
        }
        let barrier = Arc::new(std::sync::Barrier::new(world));
        rxs.into_iter()
            .zip(b_rxs)
            .enumerate()
            .map(|(rank, (rx, b_rx))| Self {
                rank,
                world,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                    b_txs: b_txs.clone(),
                    b_rx: std::sync::Mutex::new(b_rx),
                    barrier: barrier.clone(),
                },
                describe: format!("loopback simulation rank {rank}/{world}"),
                ag_buf: std::sync::Mutex::new(None),
            })
            .collect()
    }

    /// Whether collectives on this transport are safe inside a CUDA Graph capture (`M <= MAX_VERIFY`).
    pub fn can_graph(&self) -> bool {
        !matches!(self.kind, Kind::Loop { .. })
    }

    /// Attach to Velo-Fabric multi-rail PDL/RDMA link (`hidden_size = 2560`, FP32 row = 10,240 B).
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            2560 * 4,
            &crate::tp::TpBranch::Ling32,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = L32Event::new()?;
        let ev_out = L32Event::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let mut x = Self {
            rank,
            world,
            kind: Kind::Rdma { rdma, stream, ev_in, ev_out },
            describe,
            ag_buf: std::sync::Mutex::new(None),
        };
        // Boot self-test across 1-row (10 KiB), 8-row verify (80 KiB), and 256-row prefill (2.5 MiB)
        for &n in &[world * 2, 2560usize, 8 * 2560, 256 * 2560] {
            let bad = x.self_test(dev, n)?;
            ensure!(bad == 0, "ling32 TP self-test ({n} floats) failed: {bad} wrong floats on rank {rank}/{world}");
        }
        if x.sp_ready() {
            let sp_bad = x.self_test_sp(dev)?;
            ensure!(sp_bad == 0, "ling32 TP SP self-test failed: {sp_bad} wrong on rank {rank}/{world}");
            x.describe.push_str("; SP prefill: ON (1/W norms + residual + pipelined Q8_64 RS + BF16 AG)");
        }
        if x.a2a_ready() {
            let hx_bad = x.self_test_helix(dev)?;
            ensure!(hx_bad == 0, "ling32 TP Helix AG/A2A self-test failed: {hx_bad} wrong bytes on rank {rank}/{world}");
            x.describe.push_str("; C46-MLA Helix AG/A2A: READY");
        }
        Ok(x)
    }

    pub fn sp_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.sp_ready(),
            Kind::Loop { .. } => matches!(self.world, 2 | 3 | 4 | 6 | 8),
        }
    }

    /// True when 1-RTT byte AllGather + All-to-All (`C46-MLA` Helix KV parallelism) are ready.
    pub fn a2a_ready(&self) -> bool {
        match &self.kind {
            Kind::Solo => false,
            Kind::Rdma { rdma, .. } => rdma.a2a_ready(),
            Kind::Loop { .. } => matches!(self.world, 2 | 3 | 4 | 6 | 8),
        }
    }

    /// Boot self-test for `all_gather_bytes` (uneven spans) and `all_to_all` (1-RTT Helix wire).
    pub fn self_test_helix(&self, dev: &Arc<CudaDevice>) -> Result<usize> {
        let w = self.world;
        if w <= 1 { return Ok(0); }
        // 1. All-Gather bytes across realistic 576-BF16 (1152 B) head spans (including uneven TP3/TP6!)
        let spans: Vec<(usize, usize)> = (0..w).map(|r| {
            let (h0, h1) = crate::ling32::tp::shard::split_balanced(32, w, r);
            (h0 * 1152, (h1 - h0) * 1152)
        }).collect();
        let total_b = 32 * 1152;
        let mut host = vec![0u8; total_b];
        let (my_off, my_len) = spans[self.rank];
        for i in 0..my_len {
            host[my_off + i] = ((self.rank * 37 + (i % 251)) & 0xFF) as u8;
        }
        let d_ag = dev.htod_sync_copy(&host)?;
        self.all_gather_bytes(dev, *d_ag.device_ptr(), &spans)?;
        let k = crate::ling32::gpu::Ling32Kernels::global(dev)?;
        k.sync()?;
        let got_ag = dev.dtoh_sync_copy(&d_ag)?;
        let mut bad = 0usize;
        for (r, &(off, len)) in spans.iter().enumerate() {
            for i in 0..len {
                let want = ((r * 37 + (i % 251)) & 0xFF) as u8;
                if got_ag[off + i] != want { bad += 1; }
            }
        }
        // 2. All-to-All bytes (realistic 4 * 2064 B = 8,256 B per peer slice)
        let slice_b = 2064usize * 2;
        let mut src_h = vec![0u8; w * slice_b];
        for dst in 0..w {
            for i in 0..slice_b {
                src_h[dst * slice_b + i] = ((self.rank * 17 + dst * 53 + (i % 199)) & 0xFF) as u8;
            }
        }
        let d_src = dev.htod_sync_copy(&src_h)?;
        let d_dst = dev.alloc_zeros::<u8>(w * slice_b)?;
        self.all_to_all(dev, *d_src.device_ptr(), *d_dst.device_ptr(), slice_b)?;
        k.sync()?;
        let got_a2a = dev.dtoh_sync_copy(&d_dst)?;
        for src in 0..w {
            for i in 0..slice_b {
                let want = ((src * 17 + self.rank * 53 + (i % 199)) & 0xFF) as u8;
                if got_a2a[src * slice_b + i] != want { bad += 1; }
            }
        }
        Ok(bad)
    }

    pub fn self_test(&self, dev: &Arc<CudaDevice>, n: usize) -> Result<usize> {
        let w = self.world;
        let mine: Vec<f32> = (0..n).map(|i| (self.rank as f32 + 1.0) * (i % 7) as f32).collect();
        let want: Vec<f32> = (0..n).map(|i| (1..=w).map(|r| r as f32).sum::<f32>() * (i % 7) as f32).collect();
        let buf = dev.htod_sync_copy(&mine)?;
        self.all_reduce_f32(dev, *buf.device_ptr(), n)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        Ok(got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
    }

    pub fn self_test_sp(&self, dev: &Arc<CudaDevice>) -> Result<usize> {
        let w = self.world;
        if w <= 1 { return Ok(0); }
        let rows = w * 8;
        let rl = 2560usize;
        let blocks: Vec<(usize, usize)> = (0..w).map(|r| crate::tp_xport::row_block(rows, r, w)).collect();
        let (r0, r1) = blocks[self.rank];
        let mine: Vec<f32> = (0..rows * rl).map(|i| (self.rank as f32 + 1.0) * (i % 11) as f32).collect();
        let sum_r: f32 = (1..=w).map(|r| r as f32).sum();
        let buf = dev.htod_sync_copy(&mine)?;
        self.sp_reduce_scatter_bf16(dev, *buf.device_ptr(), rl, &blocks)?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        let mut bad = 0usize;
        let tol = 0.08 * sum_r;
        for row in r0..r1 {
            for j in 0..rl {
                let idx = row * rl + j;
                let want = sum_r * (idx % 11) as f32;
                if (got[idx] - want).abs() > tol || !got[idx].is_finite() { bad += 1; }
            }
        }
        let mut ag_h = vec![0u16; rows * rl];
        for row in r0..r1 {
            for j in 0..rl {
                ag_h[row * rl + j] = ((self.rank + 1) * 100 + (row % 31) + (j % 17)) as u16;
            }
        }
        let ag_d = dev.htod_sync_copy(&ag_h)?;
        self.all_gather_rows_multi(dev, &[(*ag_d.device_ptr(), rl * 2)], &blocks)?;
        dev.synchronize()?;
        let g = dev.dtoh_sync_copy(&ag_d)?;
        for (r, &(a, b)) in blocks.iter().enumerate() {
            for row in a..b {
                for j in 0..rl {
                    let want = ((r + 1) * 100 + (row % 31) + (j % 17)) as u16;
                    if g[row * rl + j] != want { bad += 1; }
                }
            }
        }
        Ok(bad)
    }

    /// Canonical FP32 AllReduce in-place on device pointer `ptr` (`n_floats` elements).
    /// Bridges wide frames (> single-stage cap) onto the transport stream via hardware events (0 host sync).
    pub fn all_reduce_f32(&self, dev: &Arc<CudaDevice>, ptr: u64, n_floats: usize) -> Result<()> {
        if self.world <= 1 || n_floats == 0 {
            return Ok(());
        }
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                let wide_row_len = if n_floats % 2560 == 0 { Some(2560) } else { None };
                let slot_cap = if self.world == 2 { crate::tp_xport::EPOCH_FLOATS * 4 } else { SINGLE_CAP_BYTES };
                if !raw_stream.is_null() && n_floats * 4 > slot_cap {
                    stream_order(raw_stream, stream.stream, ev_in)?;
                    rdma.all_reduce_raw(std::ptr::null_mut(), stream, ptr, n_floats, wide_row_len)?;
                    stream_order(stream.stream, raw_stream, ev_out)?;
                    Ok(())
                } else {
                    rdma.all_reduce_raw(raw_stream, stream, ptr, n_floats, wide_row_len)
                }
            }
            Kind::Loop { txs, rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop ar sync: {e}"))?;
                let mut host = vec![0.0f32; n_floats];
                unsafe { result::memcpy_dtoh_sync(&mut host, ptr)?; }
                let mut tagged = host.clone();
                tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send(tagged.clone())?;
                    }
                }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; self.world];
                parts[self.rank] = Some(host);
                let rx_g = rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let mut v = rx_g.recv()?;
                    let r = v.pop().unwrap() as usize;
                    parts[r] = Some(v);
                }
                drop(rx_g);
                barrier.wait();
                let owned: Vec<Vec<f32>> = parts.into_iter().map(|o| o.unwrap()).collect();
                let sum = crate::dist::xport::canonical_reduce_f32(&owned)?;
                unsafe { result::memcpy_htod_sync(ptr, &sum)?; }
                Ok(())
            }
        }
    }

    /// Wave 7 (C31): Consumer-fused Velo-Fabric Collect + `ling32_res_add_rmsnorm` (100% CUDA-Graph capturable!).
    /// Eliminates 85 kernel launches + 85 full DRAM bounces per step on TP=2..8.
    /// Returns `Ok(true)` when fused; `Ok(false)` on Solo/Loop/wide frames so caller runs fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_resnorm_f32(
        &self,
        dev: &Arc<CudaDevice>,
        h_inout: u64,
        local: u64,
        w_norm: u64,
        y_bf16: u64,
        y_f16: u64,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<bool> {
        if self.world <= 1 || batch == 0 {
            return Ok(false);
        }
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Rdma { rdma, .. } => {
                rdma.all_reduce_ling32_resnorm_raw(raw_stream, h_inout, local, w_norm, y_bf16, y_f16, dim, batch, eps)
            }
            _ => Ok(false),
        }
    }

    /// Pipelined 1-RTT `Q8_64` (world >= 3, `row_len % 256 == 0`) / BF16-wire SP reduce-scatter.
    pub fn sp_reduce_scatter_bf16(
        &self,
        dev: &Arc<CudaDevice>,
        base: u64,
        row_len: usize,
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(blocks.len() == self.world, "ling32 sp_reduce_scatter_bf16: {} blocks for world {}", blocks.len(), self.world);
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                stream_order(raw_stream, stream.stream, ev_in)?;
                let _ = rdma.sp_reduce_scatter_bf16(stream, base, row_len, blocks)?;
                stream_order(stream.stream, raw_stream, ev_out)?;
                Ok(())
            }
            Kind::Loop { .. } => {
                let total_rows = blocks.iter().map(|b| b.1).max().unwrap_or(0);
                self.all_reduce_f32(dev, base, total_rows * row_len)
            }
        }
    }

    /// Pipelined 1-RTT dual-rail multi-buffer byte-exact SP all-gather across `blocks`.
    pub fn all_gather_rows_multi(
        &self,
        dev: &Arc<CudaDevice>,
        bufs: &[(u64, usize)],
        blocks: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(blocks.len() == self.world && !bufs.is_empty());
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                stream_order(raw_stream, stream.stream, ev_in)?;
                let _ = rdma.sp_all_gather_multi(stream, bufs, blocks)?;
                stream_order(stream.stream, raw_stream, ev_out)?;
                Ok(())
            }
            Kind::Loop { b_txs, b_rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop ag sync: {e}"))?;
                dev.synchronize()?;
                let (my_r0, my_r1) = blocks[self.rank];
                let my_rows = my_r1 - my_r0;
                for &(base, row_bytes) in bufs {
                    let n_bytes = my_rows * row_bytes;
                    let mut mine = vec![0u8; n_bytes];
                    if n_bytes > 0 {
                        unsafe { result::memcpy_dtoh_sync(&mut mine, base + (my_r0 * row_bytes) as u64)?; }
                    }
                    for (r, tx) in b_txs.iter().enumerate() {
                        if r != self.rank { tx.send((self.rank, mine.clone()))?; }
                    }
                    let rx_g = b_rx.lock().unwrap();
                    for _ in 0..self.world - 1 {
                        let (peer, v) = rx_g.recv()?;
                        let (pr0, pr1) = blocks[peer];
                        if pr1 > pr0 {
                            unsafe { result::memcpy_htod_sync(base + (pr0 * row_bytes) as u64, &v)?; }
                        }
                    }
                    drop(rx_g);
                    barrier.wait();
                }
                Ok(())
            }
        }
    }

    /// 1-RTT byte-exact AllGather of 16-byte-aligned per-rank `(off_bytes, len_bytes)` spans inside `base`
    /// on `self.k.stream` (100% CUDA-graph capturable on RDMA across worlds {2, 3, 4, 6, 8}; supports uneven shards!).
    pub fn all_gather_bytes(&self, dev: &Arc<CudaDevice>, base: u64, byte_spans: &[(usize, usize)]) -> Result<()> {
        if self.world <= 1 { return Ok(()); }
        ensure!(byte_spans.len() == self.world, "ling32 all_gather_bytes: {} spans for world {}", byte_spans.len(), self.world);
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, .. } => {
                let _ = rdma.all_gather_bytes_raw(raw_stream, stream, base, byte_spans)?;
                Ok(())
            }
            Kind::Loop { b_txs, b_rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop ag_bytes sync: {e}"))?;
                let (my_off, my_len) = byte_spans[self.rank];
                let mut mine = vec![0u8; my_len];
                if my_len > 0 {
                    unsafe { result::memcpy_dtoh_sync(&mut mine, base + my_off as u64)?; }
                }
                for (r, tx) in b_txs.iter().enumerate() {
                    if r != self.rank { tx.send((self.rank, mine.clone()))?; }
                }
                let rx_g = b_rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let (peer, v) = rx_g.recv()?;
                    let (poff, plen) = byte_spans[peer];
                    ensure!(v.len() == plen, "loop ag_bytes len mismatch");
                    if plen > 0 {
                        unsafe { result::memcpy_htod_sync(base + poff as u64, &v)?; }
                    }
                }
                drop(rx_g);
                barrier.wait();
                Ok(())
            }
        }
    }

    /// 1-RTT byte-exact All-to-All across all ranks (`slice_bytes` multiple of 16 B, distinct `src`/`dst`)
    /// on `self.k.stream` (100% CUDA-graph capturable on RDMA across worlds {2, 3, 4, 6, 8}!).
    pub fn all_to_all(&self, dev: &Arc<CudaDevice>, src: u64, dst: u64, slice_bytes: usize) -> Result<()> {
        if self.world <= 1 { return Ok(()); }
        ensure!(slice_bytes > 0 && slice_bytes % 16 == 0, "ling32 all_to_all: slice_bytes {slice_bytes} not 16 B aligned");
        ensure!(src != dst, "ling32 all_to_all: src and dst must be distinct");
        let raw_stream = crate::ling32::gpu::Ling32Kernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, .. } => {
                rdma.all_to_all_raw(raw_stream, stream, src, dst, slice_bytes)
            }
            Kind::Loop { b_txs, b_rx, barrier, .. } => {
                unsafe { result::stream::synchronize(raw_stream) }.map_err(|e| anyhow!("loop a2a sync: {e}"))?;
                let mut all_src = vec![0u8; self.world * slice_bytes];
                unsafe { result::memcpy_dtoh_sync(&mut all_src, src)?; }
                // Copy self slice directly
                let self_off = self.rank * slice_bytes;
                unsafe { result::memcpy_htod_sync(dst + self_off as u64, &all_src[self_off..self_off + slice_bytes])?; }
                for (r, tx) in b_txs.iter().enumerate() {
                    if r != self.rank {
                        let off = r * slice_bytes;
                        tx.send((self.rank, all_src[off..off + slice_bytes].to_vec()))?;
                    }
                }
                let rx_g = b_rx.lock().unwrap();
                for _ in 0..self.world - 1 {
                    let (peer, v) = rx_g.recv()?;
                    ensure!(v.len() == slice_bytes, "loop a2a len mismatch");
                    unsafe { result::memcpy_htod_sync(dst + (peer * slice_bytes) as u64, &v)?; }
                }
                drop(rx_g);
                barrier.wait();
                Ok(())
            }
        }
    }

    /// Gather `(best_val, best_id_bits)` across all ranks for vocab-parallel sampling (reuses device scratch, 0 allocs/step).
    pub fn all_gather_f32_host(&self, dev: &Arc<CudaDevice>, my_vals: &[f32]) -> Result<Vec<f32>> {
        if self.world <= 1 {
            return Ok(my_vals.to_vec());
        }
        let m = my_vals.len();
        let total = self.world * m;
        let mut full = vec![0.0f32; total];
        full[self.rank * m..(self.rank + 1) * m].copy_from_slice(my_vals);
        let k = crate::ling32::gpu::Ling32Kernels::global(dev)?;
        let mut guard = self.ag_buf.lock().unwrap();
        let need_alloc = guard.as_ref().is_none_or(|b| b.len() < total);
        if need_alloc {
            let cap = total.max(self.world * 64);
            *guard = Some(dev.alloc_zeros::<f32>(cap)?);
        }
        let ptr = *guard.as_ref().unwrap().device_ptr();
        k.htod_async(&full, ptr)?;
        self.all_reduce_f32(dev, ptr, total)?;
        k.sync()?;
        let mut out = vec![0.0f32; total];
        k.dtoh_into(ptr, &mut out)?;
        Ok(out)
    }

    pub fn check(&self, ctx: &str) -> Result<()> {
        if let Kind::Rdma { rdma, .. } = &self.kind {
            let c = rdma.abort_code();
            ensure!(c == 0, "ling32 TP rank {}: transport aborted (code {c:#x}) {ctx}", self.rank);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_all_reduce_and_sp_roundtrip() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let _ = crate::ling32::gpu::Ling32Kernels::global(&dev)?;
        for &world in &[2usize, 4, 8] {
            let xs = Xport::loopback_group(world);
            let handles: Vec<_> = xs.into_iter().map(|x| {
                let d = dev.clone();
                std::thread::spawn(move || -> Result<()> {
                    d.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
                    assert!(x.sp_ready());
                    assert!(x.a2a_ready());
                    assert_eq!(x.self_test(&d, 2560)?, 0);
                    assert_eq!(x.self_test_sp(&d)?, 0);
                    assert_eq!(x.self_test_helix(&d)?, 0);
                    Ok(())
                })
            }).collect();
            for h in handles {
                h.join().expect("thread panicked")?;
            }
        }
        for &world in &[3usize, 6] {
            let xs = Xport::loopback_group(world);
            let handles: Vec<_> = xs.into_iter().map(|x| {
                let d = dev.clone();
                std::thread::spawn(move || -> Result<()> {
                    d.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
                    assert!(x.a2a_ready());
                    assert_eq!(x.self_test_helix(&d)?, 0);
                    Ok(())
                })
            }).collect();
            for h in handles {
                h.join().expect("thread panicked")?;
            }
        }
        Ok(())
    }
}
