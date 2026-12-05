//! `flint::tp::xport` — Velo-Fabric multi-rail RDMA collective transport (`RdmaXport` with
//! `TpBranch::Flint`, `row_bytes = 2048 * 4 = 8 KiB`), hardware event-bridged wide collectives,
//! consumer-fused `all_reduce_resnorm_f32` (`d41x_xc_collect_ling32_resnorm` at `dim = 2048`),
//! plus deterministic host loopback simulation for single-box multi-rank verification.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr, DeviceSlice};
use std::sync::Arc;

const SINGLE_CAP_BYTES: usize = 768 * 1024;

struct FlEvent(sys::CUevent);
unsafe impl Send for FlEvent {}
unsafe impl Sync for FlEvent {}

impl FlEvent {
    fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
        Ok(Self(ev))
    }
}
impl Drop for FlEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.0); }
        }
    }
}

fn stream_order(from: sys::CUstream, to: sys::CUstream, ev: &FlEvent) -> Result<()> {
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
        ev_in: FlEvent,
        ev_out: FlEvent,
    },
    Loop {
        txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>,
        rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>,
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
        for _ in 0..world {
            let (t, r) = std::sync::mpsc::channel::<Vec<f32>>();
            txs.push(t);
            rxs.push(r);
        }
        let barrier = Arc::new(std::sync::Barrier::new(world));
        rxs.into_iter()
            .enumerate()
            .map(|(rank, rx)| Self {
                rank,
                world,
                kind: Kind::Loop {
                    txs: txs.clone(),
                    rx: std::sync::Mutex::new(rx),
                    barrier: barrier.clone(),
                },
                describe: format!("loopback simulation rank {rank}/{world}"),
                ag_buf: std::sync::Mutex::new(None),
            })
            .collect()
    }

    pub fn can_graph(&self) -> bool {
        !matches!(self.kind, Kind::Loop { .. })
    }

    /// Attach to Velo-Fabric multi-rail PDL/RDMA link (`hidden_size = 2048`, FP32 row = 8,192 B).
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext) -> Result<Self> {
        let rdma = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(
            dev,
            ctx,
            2048 * 4,
            &crate::tp::TpBranch::Flint,
        )?;
        let stream = crate::gpu::fork_blocking_stream(dev);
        let ev_in = FlEvent::new()?;
        let ev_out = FlEvent::new()?;
        let (rank, world) = (rdma.rank, rdma.world);
        let describe = format!("velo-fabric {}", rdma.describe);
        let x = Self {
            rank,
            world,
            kind: Kind::Rdma { rdma, stream, ev_in, ev_out },
            describe,
            ag_buf: std::sync::Mutex::new(None),
        };
        for &n in &[world * 2, 2048usize, 8 * 2048, 256 * 2048] {
            let bad = x.self_test(dev, n)?;
            ensure!(bad == 0, "flint TP self-test ({n} floats) failed: {bad} wrong floats on rank {rank}/{world}");
        }
        Ok(x)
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

    pub fn all_reduce_f32(&self, dev: &Arc<CudaDevice>, ptr: u64, n_floats: usize) -> Result<()> {
        if self.world <= 1 || n_floats == 0 {
            return Ok(());
        }
        let raw_stream = crate::flint::gpu::FlintKernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Solo => Ok(()),
            Kind::Rdma { rdma, stream, ev_in, ev_out } => {
                let wide_row_len = if n_floats % 2048 == 0 { Some(2048) } else { None };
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
            Kind::Loop { txs, rx, barrier } => {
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

    /// Consumer-fused Velo-Fabric Collect + `res_add_rmsnorm` (`dim = 2048`, 100% CUDA-Graph capturable!).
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
        let raw_stream = crate::flint::gpu::FlintKernels::global(dev)?.stream.get();
        unsafe { result::ctx::set_current(*dev.cu_primary_ctx()) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        match &self.kind {
            Kind::Rdma { rdma, .. } => {
                rdma.all_reduce_ling32_resnorm_raw(raw_stream, h_inout, local, w_norm, y_bf16, y_f16, dim, batch, eps)
            }
            _ => Ok(false),
        }
    }

    /// Gather per-rank `f32` slices of equal length `my_vals.len()` across all ranks (0 allocs/step).
    pub fn all_gather_f32_host(&self, dev: &Arc<CudaDevice>, my_vals: &[f32]) -> Result<Vec<f32>> {
        if self.world <= 1 {
            return Ok(my_vals.to_vec());
        }
        let m = my_vals.len();
        let total = self.world * m;
        let mut full = vec![0.0f32; total];
        full[self.rank * m..(self.rank + 1) * m].copy_from_slice(my_vals);
        let k = crate::flint::gpu::FlintKernels::global(dev)?;
        let mut guard = self.ag_buf.lock().unwrap();
        let need_alloc = guard.as_ref().is_none_or(|b| b.len() < total);
        if need_alloc {
            let cap = total.max(self.world * 128);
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
            ensure!(c == 0, "flint TP rank {}: transport aborted (code {c:#x}) {ctx}", self.rank);
        }
        Ok(())
    }
}
