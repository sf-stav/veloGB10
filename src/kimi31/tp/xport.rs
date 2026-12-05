//! `kimi31::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport` with
//! `TpBranch::Kimi31`, `row_bytes = 7168 * 4 = 28 KiB`), supporting world 1/2/4/8 + host loopback tests.

use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DevicePtr};
use std::sync::Arc;

enum Kind {
    Solo,
    Rdma {
        rdma: crate::dsv41::tp::rdma::RdmaXport,
        stream: cudarc::driver::CudaStream,
        ev_in: K31Event,
        ev_out: K31Event,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
    },
}

struct K31Event(sys::CUevent);
unsafe impl Send for K31Event {}
unsafe impl Sync for K31Event {}
impl K31Event {
    fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for K31Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.0);
            }
        }
    }
}

fn stream_order(from: sys::CUstream, to: sys::CUstream, ev: &K31Event) -> Result<()> {
    let r1 = unsafe { sys::cuEventRecord(ev.0, from) };
    ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r1:?}");
    let r2 = unsafe { sys::cuStreamWaitEvent(to, ev.0, 0) };
    ensure!(r2 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent: {r2:?}");
    Ok(())
}

pub struct Xport {
    pub rank: usize,
    pub world: usize,
    pub hidden_size: usize,
    kind: Kind,
    pub describe: String,
}
unsafe impl Send for Xport {}

impl Xport {
    pub fn solo(hidden_size: usize) -> Self {
        Self {
            rank: 0,
            world: 1,
            hidden_size,
            kind: Kind::Solo,
            describe: "TP=1 (solo)".into(),
        }
    }

    pub fn loopback_group(world: usize, hidden_size: usize) -> Vec<Self> {
        let mut txs = Vec::new();
        let mut rxs = Vec::new();
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
        }
        rxs.into_iter()
            .enumerate()
            .map(|(rank, rx)| Self {
                rank,
                world,
                hidden_size,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                },
                describe: format!("kimi31 loopback rank {rank}/{world}"),
            })
            .collect()
    }

    /// Attach to Velo-Fabric multi-rail RDMA (`TpBranch::Kimi31`, `row_bytes = hidden_size * 4` = 28 KiB).
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, hidden_size: usize) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            hidden_size * 4,
            &crate::tp::TpBranch::Kimi31,
        )?;
        let rank = rdma.rank;
        let world = rdma.world;
        let describe = format!("Velo-Fabric RDMA ({}, row_bytes={})", rdma.describe, hidden_size * 4);
        let stream = crate::gpu::fork_blocking_stream(dev);
        Ok(Self {
            rank,
            world,
            hidden_size,
            kind: Kind::Rdma {
                rdma,
                stream,
                ev_in: K31Event::new()?,
                ev_out: K31Event::new()?,
            },
            describe,
        })
    }

    /// Native BF16-in / BF16-out 1-RTT dual-rail PDL AllReduce directly on `compute_stream`!
    /// Automatically chunks wide prefill buffers (`M = 64`: `458,752` BF16 elems > `393,184` single-shot
    /// cap) into `<= single_cap` 8-aligned native BF16 PDL slices — eliminating 374 `bf16<->f32` launches
    /// and 374 cross-stream event hops per prefill chunk!
    /// Returns `Ok(true)` when handled natively in-place; returns `Ok(false)` when caller should fall
    /// back to FP32 scratch (e.g. `Loop` transport or `n % 8 != 0`).
    pub fn all_reduce_bf16(&self, compute_stream: sys::CUstream, buf: &CudaSlice<u16>, n: usize) -> Result<bool> {
        match &self.kind {
            Kind::Solo => Ok(true),
            Kind::Rdma { rdma, stream, .. } => {
                if n == 0 {
                    return Ok(true);
                }
                if n % 8 != 0 {
                    return Ok(false);
                }
                let base_ptr = *buf.device_ptr();
                let cap_bytes = if self.world == 2 {
                    crate::tp::TP_SLOT_BYTES
                } else {
                    rdma.single_cap_bytes()
                };
                let max_elems = (cap_bytes.saturating_sub(64) / 2) & !7usize;
                if max_elems == 0 {
                    return Ok(false);
                }
                if n <= max_elems {
                    return rdma.all_reduce_bf16_io_raw(compute_stream, stream, base_ptr, n);
                }
                // Chunked native BF16 PDL on `compute_stream` (all chunks 8-aligned, zero bf16<->f32!).
                let mut off = 0usize;
                while off < n {
                    let chunk = (n - off).min(max_elems);
                    let ok = rdma.all_reduce_bf16_io_raw(
                        compute_stream,
                        stream,
                        base_ptr + (off * 2) as u64,
                        chunk,
                    )?;
                    if !ok {
                        if off == 0 {
                            return Ok(false);
                        }
                        anyhow::bail!(
                            "all_reduce_bf16 chunk failed mid-transfer at off={off} chunk={chunk} n={n}"
                        );
                    }
                    off += chunk;
                }
                Ok(true)
            }
            Kind::Loop { .. } => Ok(false),
        }
    }

    /// In-place FP32 AllReduce of `n` elements directly on `compute_stream` (no event hops for single-slot
    /// PDL frames!). Uses BF16 wire compression (`all_reduce_raw_b16`) when `bf16_wire == true` to halve
    /// RDMA traffic while keeping exact FP32 accumulation on neural activations (`moe_out_f32`).
    pub fn all_reduce_f32(&self, compute_stream: sys::CUstream, buf: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.all_reduce_f32_wire(compute_stream, buf, n, true)
    }

    pub fn all_reduce_f32_wire(
        &self,
        compute_stream: sys::CUstream,
        buf: &CudaSlice<f32>,
        n: usize,
        bf16_wire: bool,
    ) -> Result<()> {
        let wide_row_len = if n % self.hidden_size == 0 { Some(self.hidden_size) } else { None };
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                // Single-slot PDL path launches directly onto `compute_stream` (zero event hops!).
                // Only fall back to cross-stream ordering when `n` exceeds the direct PDL single-shot cap.
                let wire_bytes = n * if bf16_wire { 2 } else { 4 };
                if wire_bytes + 64 <= 768 * 1024 && (n % 8 == 0) {
                    if bf16_wire {
                        rdma.all_reduce_raw_b16(compute_stream, stream, *buf.device_ptr(), n, wide_row_len)
                    } else {
                        rdma.all_reduce_raw(compute_stream, stream, *buf.device_ptr(), n, wide_row_len)
                    }
                } else {
                    stream_order(compute_stream, stream.stream, ev_in)?;
                    if bf16_wire {
                        rdma.all_reduce_raw_b16(std::ptr::null_mut(), stream, *buf.device_ptr(), n, wide_row_len)?;
                    } else {
                        rdma.all_reduce_raw(std::ptr::null_mut(), stream, *buf.device_ptr(), n, wide_row_len)?;
                    }
                    stream_order(stream.stream, compute_stream, ev_out)
                }
            }
            Kind::Loop { txs, rx } => {
                crate::host_wait::stream_wait(compute_stream)
                    .map_err(|e| anyhow::anyhow!("kimi31 loopback stream_wait: {e:?}"))?;
                let dev = buf.device();
                let full = dev.dtoh_sync_copy(buf)?;
                let local = full[..n].to_vec();
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send(local.clone())?;
                    }
                }
                let mut acc = local;
                let guard = rx.lock().unwrap();
                for _ in 1..self.world {
                    let other = guard.recv()?;
                    for (a, b) in acc.iter_mut().zip(other.iter()) {
                        *a += *b;
                    }
                }
                let mut dst_mut = unsafe { dev.upgrade_device_ptr::<f32>(*buf.device_ptr(), n) };
                dev.htod_sync_copy_into(&acc, &mut dst_mut)?;
                std::mem::forget(dst_mut);
                Ok(())
            }
        }
    }

    /// Synchronous helper for tiny control-plane reductions (e.g. `2 * world` vocab argmax).
    pub fn all_reduce_f32_sync(&self, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, .. } => {
                rdma.all_reduce_raw(std::ptr::null_mut(), stream, *buf.device_ptr(), n, None)?;
                crate::host_wait::stream_wait(stream.stream)
                    .map_err(|e| anyhow::anyhow!("kimi31 rdma sync: {e:?}"))
            }
            Kind::Loop { txs, rx } => {
                let dev = buf.device();
                let full = dev.dtoh_sync_copy(buf)?;
                let local = full[..n].to_vec();
                for (r, tx) in txs.iter().enumerate() {
                    if r != self.rank {
                        tx.send(local.clone())?;
                    }
                }
                let mut acc = local;
                let guard = rx.lock().unwrap();
                for _ in 1..self.world {
                    let other = guard.recv()?;
                    for (a, b) in acc.iter_mut().zip(other.iter()) {
                        *a += *b;
                    }
                }
                let mut out_full = full;
                out_full[..n].copy_from_slice(&acc);
                dev.htod_sync_copy_into(&out_full, buf)?;
                Ok(())
            }
        }
    }
}
