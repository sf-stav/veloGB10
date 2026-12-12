//! `minicpm5::model::kv` — GPU KV Cache Pool supporting:
//!   - `SealKvK4V2` (`3.69 bpw`, `1,888 B / 16-tok block` — DEFAULT; fits 512K & c=32!)
//!   - `SealKvK2V2` (`2.69 bpw`, `1,376 B / 16-tok block`)
//!   - `Bf16` (exact reference)
//!   - Delayed-seal `[Sink-128 | Sealed B=16 | Tail-4096]` with GPU-resident `seal_end_dev[max_lanes]`
//!     (100% CUDA-Graph safe with ZERO recaptures as context seals!)
//!   - Speculative Branch-B slot relocator (`mc5_kv_relocate_slots`)

use crate::minicpm5::config::{MiniCpm5Config, MiniCpm5KvDtype};
use crate::minicpm5::gpu::{KArgs, MiniCpm5Kernels};
use crate::minicpm5::tp::shard::MiniCpm5Rank;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr};
use std::sync::Arc;

pub const SEALKV_SINK_CAP: usize = 128;
pub const SEALKV_TAIL_CAP: usize = 4096;
pub const SEALKV_BLK_TOKS: usize = 16;
pub const SEALKV_SEAL_LAG: usize = 256;
pub const SEALKV_K4V2_BLK_BYTES: usize = 1888;
pub const SEALKV_K2V2_BLK_BYTES: usize = 1376;

/// Exact 1,024-entry Gaussian FP16 LUT for SealKV L=10 Viterbi (reuses verified `ergo` bijection!).
pub fn build_sealkv_lut1024_f16() -> Vec<u16> {
    crate::ergo::model::kv::build_sealkv_lut1024_f16()
}

/// Target `seal_end` position for a sequence of committed length `seq_len`.
#[inline]
pub fn sealkv_target_end(seq_len: usize) -> usize {
    if seq_len < SEALKV_SINK_CAP + SEALKV_SEAL_LAG + SEALKV_BLK_TOKS {
        return SEALKV_SINK_CAP;
    }
    let raw = seq_len - SEALKV_SEAL_LAG;
    let blks = (raw - SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
    SEALKV_SINK_CAP + blks * SEALKV_BLK_TOKS
}

pub enum Mc5LayerKv {
    Bf16 {
        k: CudaSlice<u16>, // [max_lanes][kv_cap][nkv * 128]
        v: CudaSlice<u16>,
    },
    SealKv {
        k_sink: CudaSlice<u16>,     // [max_lanes][128][nkv * 128]
        v_sink: CudaSlice<u16>,
        k_tail: CudaSlice<u16>,     // [max_lanes][4096][nkv * 128]
        v_tail: CudaSlice<u16>,
        sealed_buf: CudaSlice<u8>,  // [max_lanes][max_blocks][nkv * blk_bytes]
    },
}

pub struct MiniCpm5KvPool {
    pub dtype: MiniCpm5KvDtype,
    pub n_layers: usize,
    pub nkv: usize,
    pub max_lanes: usize,
    pub kv_cap: usize,
    pub max_blocks: usize,
    pub seal_lut_f16: Option<CudaSlice<u16>>,
    pub seal_end_host: Vec<i32>,
    pub seal_end_dev: CudaSlice<i32>,
    pub layers: Vec<Mc5LayerKv>,
}

impl MiniCpm5KvPool {
    pub fn estimate_bytes(
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> usize {
        let nl = cfg.num_hidden_layers;
        let nkv = rank.kv_hn;
        let hd = cfg.head_dim;
        match dtype {
            MiniCpm5KvDtype::Bf16 => nl * 2 * max_lanes * max_seq_len * nkv * hd * 2,
            MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                let blk_bytes = if dtype == MiniCpm5KvDtype::SealKvK4V2 {
                    SEALKV_K4V2_BLK_BYTES
                } else {
                    SEALKV_K2V2_BLK_BYTES
                };
                let max_blks = max_seq_len.saturating_sub(SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKS).max(1);
                let sink = 2 * max_lanes * SEALKV_SINK_CAP * nkv * hd * 2;
                let tail = 2 * max_lanes * SEALKV_TAIL_CAP * nkv * hd * 2;
                let sealed = max_lanes * max_blks * nkv * blk_bytes;
                nl * (sink + tail + sealed)
            }
        }
    }

    pub fn new(
        dev: &Arc<CudaDevice>,
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        dtype: MiniCpm5KvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let n_layers = cfg.num_hidden_layers;
        let nkv = rank.kv_hn;
        let hd = cfg.head_dim;
        let max_blocks = max_seq_len.saturating_sub(SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKS).max(1);

        let seal_lut_f16 = if dtype.is_sealkv() {
            Some(dev.htod_copy(build_sealkv_lut1024_f16())?)
        } else {
            None
        };
        let seal_end_host = vec![SEALKV_SINK_CAP as i32; max_lanes];
        let seal_end_dev = dev.htod_copy(seal_end_host.clone())?;

        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match dtype {
                MiniCpm5KvDtype::Bf16 => {
                    let elems = max_lanes * max_seq_len * nkv * hd;
                    layers.push(Mc5LayerKv::Bf16 {
                        k: dev.alloc_zeros(elems)?,
                        v: dev.alloc_zeros(elems)?,
                    });
                }
                MiniCpm5KvDtype::SealKvK4V2 | MiniCpm5KvDtype::SealKvK2V2 => {
                    let blk_bytes = if dtype == MiniCpm5KvDtype::SealKvK4V2 {
                        SEALKV_K4V2_BLK_BYTES
                    } else {
                        SEALKV_K2V2_BLK_BYTES
                    };
                    let sink_e = max_lanes * SEALKV_SINK_CAP * nkv * hd;
                    let tail_e = max_lanes * SEALKV_TAIL_CAP * nkv * hd;
                    let seal_b = max_lanes * max_blocks * nkv * blk_bytes;
                    layers.push(Mc5LayerKv::SealKv {
                        k_sink: dev.alloc_zeros(sink_e)?,
                        v_sink: dev.alloc_zeros(sink_e)?,
                        k_tail: dev.alloc_zeros(tail_e)?,
                        v_tail: dev.alloc_zeros(tail_e)?,
                        sealed_buf: dev.alloc_zeros(seal_b)?,
                    });
                }
            }
        }

        Ok(Self {
            dtype,
            n_layers,
            nkv,
            max_lanes,
            kv_cap: max_seq_len,
            max_blocks,
            seal_lut_f16,
            seal_end_host,
            seal_end_dev,
            layers,
        })
    }

    pub fn reset_lane(&mut self, kernels: &MiniCpm5Kernels, lane_id: usize) -> Result<()> {
        if lane_id < self.max_lanes {
            self.seal_end_host[lane_id] = SEALKV_SINK_CAP as i32;
            kernels.htod_async(&self.seal_end_host, *self.seal_end_dev.device_ptr())?;
        }
        Ok(())
    }

    /// Seal any newly eligible 16-token blocks for `lane_id` up to `sealkv_target_end(seq_len)`.
    #[inline]
    pub fn needs_seal(&self, lane_id: usize, seq_len: usize) -> bool {
        self.dtype.is_sealkv()
            && lane_id < self.max_lanes
            && sealkv_target_end(seq_len) > self.seal_end_host[lane_id] as usize
    }

    pub fn seal_pending(&mut self, kernels: &MiniCpm5Kernels, lane_id: usize, seq_len: usize) -> Result<usize> {
        if !self.dtype.is_sealkv() || lane_id >= self.max_lanes {
            return Ok(0);
        }
        let target = sealkv_target_end(seq_len);
        let cur = self.seal_end_host[lane_id] as usize;
        if target <= cur {
            return Ok(0);
        }
        let first_blk = (cur - SEALKV_SINK_CAP) / SEALKV_BLK_TOKS;
        let num_new = (target - cur) / SEALKV_BLK_TOKS;
        let lut_ptr = *self.seal_lut_f16.as_ref().unwrap().device_ptr();
        let kname = if self.dtype == MiniCpm5KvDtype::SealKvK4V2 {
            "mc5_sealkv_seal_blocks_k4v2"
        } else {
            "mc5_sealkv_seal_blocks_k2v2"
        };
        let blocks_total = num_new * self.nkv;
        let z_ctas: u32 = if blocks_total >= 48 {
            1
        } else if blocks_total >= 24 {
            2
        } else if blocks_total >= 12 {
            4
        } else if blocks_total >= 6 {
            8
        } else {
            16
        };
        for layer in &self.layers {
            if let Mc5LayerKv::SealKv { k_tail, v_tail, sealed_buf, .. } = layer {
                let mut ka = KArgs::new();
                ka.ptr(*k_tail.device_ptr())
                    .ptr(*v_tail.device_ptr())
                    .ptr(*sealed_buf.device_ptr())
                    .ptr(lut_ptr)
                    .i32(lane_id as i32)
                    .i32(self.nkv as i32)
                    .i32(self.max_blocks as i32)
                    .i32(first_blk as i32)
                    .i32(num_new as i32);
                kernels.launch(kname, (num_new as u32, self.nkv as u32, z_ctas), (128, 1, 1), 0, &mut ka)?;
            }
        }
        self.seal_end_host[lane_id] = target as i32;
        kernels.htod_async(&self.seal_end_host, *self.seal_end_dev.device_ptr())?;
        Ok(num_new)
    }

    /// Relocate accepted SpecTr / Pivot-Tree Branch-B KV slots (`dst_pos0 <= src_pos0`) across all 28 layers.
    pub fn relocate_slots(
        &self,
        kernels: &MiniCpm5Kernels,
        lane_id: usize,
        dst_pos0: usize,
        src_pos0: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 || dst_pos0 == src_pos0 {
            return Ok(());
        }
        for layer in &self.layers {
            let mut ka = KArgs::new();
            match layer {
                Mc5LayerKv::Bf16 { k, v } => {
                    ka.ptr(*k.device_ptr()).ptr(0).ptr(*v.device_ptr()).ptr(0).i32(0);
                }
                Mc5LayerKv::SealKv { k_sink, v_sink, k_tail, v_tail, .. } => {
                    ka.ptr(*k_sink.device_ptr())
                        .ptr(*k_tail.device_ptr())
                        .ptr(*v_sink.device_ptr())
                        .ptr(*v_tail.device_ptr())
                        .i32(1);
                }
            }
            ka.i32(lane_id as i32)
                .i32(self.nkv as i32)
                .i32(self.kv_cap as i32)
                .i32(dst_pos0 as i32)
                .i32(src_pos0 as i32)
                .i32(count as i32);
            kernels.launch("mc5_kv_relocate_slots", (self.nkv as u32, 1, 1), (128, 1, 1), 0, &mut ka)?;
        }
        Ok(())
    }
}
