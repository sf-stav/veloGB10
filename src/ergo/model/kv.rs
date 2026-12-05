//! `ergo::model::kv` — Heterogeneous KV Cache Pools for `Amazon-FMR/Ergo`
//! (48 local SWA-512 ring layers packed in ONE contiguous per-lane L2-pinnable slab +
//! 16 global full-context layers in `BF12`/`BF16`/`FP8`/`SealKV-K4V2`/`SealKV-K2V2`)
//! and `Amazon-FMR/Ergo-dspark` (contiguous 5-layer SWA-32768 ring pool for 2-launch batched tap commits).

use crate::ergo::config::{ErgoConfig, ErgoDsparkConfig, ErgoKvDtype};
use crate::ergo::gpu::{dp, ErgoKernels, KArgs};
use crate::ergo::tp::shard::{ErgoDsparkRank, ErgoRank};
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::{Arc, Mutex};

/// Extra ring-buffer headroom slots so block-8 / copy-15 speculative verify never overwrites live window KV.
pub const SWA_SPEC_HEADROOM: usize = 32;

/// SealKV constants (`[BF16 Sink-128 | Sealed B=16 Blocks | BF16 Tail-Ring-4096]`, seal lag = 256).
pub const SEALKV_SINK_CAP: usize = 128;
pub const SEALKV_TAIL_CAP: usize = 4096;
pub const SEALKV_SEAL_LAG: usize = 256;
pub const SEALKV_BLK_TOKENS: usize = 16;
pub const SEALKV_K4V2_BLK_BYTES: usize = 1888; // 352B hdr + 1024B K(4b) + 512B V(2b) = 118.0 B/tok (3.69 bpw)
pub const SEALKV_K2V2_BLK_BYTES: usize = 1376; // 352B hdr + 512B  K(2b) + 512B V(2b) =  86.0 B/tok (2.69 bpw)

#[inline]
pub fn sealkv_block_bytes(dtype: ErgoKvDtype) -> usize {
    match dtype {
        ErgoKvDtype::SealKvK2V2 => SEALKV_K2V2_BLK_BYTES,
        _ => SEALKV_K4V2_BLK_BYTES,
    }
}

/// Target `seal_end` position (`>= 128`, `(seal_end - 128) % 16 == 0`) for `committed_len` tokens.
#[inline]
pub fn sealkv_target_end(committed_len: usize) -> usize {
    let min_for_one_blk = SEALKV_SINK_CAP + SEALKV_SEAL_LAG + SEALKV_BLK_TOKENS;
    if committed_len < min_for_one_blk {
        SEALKV_SINK_CAP
    } else {
        let sealable = committed_len - SEALKV_SEAL_LAG - SEALKV_SINK_CAP;
        SEALKV_SINK_CAP + (sealable & !(SEALKV_BLK_TOKENS - 1))
    }
}

/// Rational Acklam/Beasley-Springer inverse standard normal CDF `\Phi^{-1}(p)` for `p in (0, 1)`.
fn norm_inv_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
         2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
         1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
         2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
         1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
         6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
         4.374_664_141_464_968e0,
         2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
         7.784_695_709_041_462e-3,
         3.224_671_290_700_398e-1,
         2.445_134_137_142_996e0,
         3.754_408_661_907_416e0,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// Build the deterministic `1,024`-entry (`2 KiB`) bijective-permuted Gaussian quantile FP16 LUT
/// for `L = 10` SealKV trellis states `S in 0..1024`.
/// Bijection `perm10(S) = ((S * 633) & 1023) ^ (((S * 633) & 1023) >> 5)` guarantees exact
/// uniform coverage of all 1,024 Gaussian quantiles with ZERO hash collisions and 0-multiply decode!
pub fn build_sealkv_lut1024_f16() -> Vec<u16> {
    let mut lut = vec![0u16; 1024];
    for s in 0..1024u32 {
        let t = (s.wrapping_mul(633)) & 1023;
        let idx = (t ^ (t >> 5)) & 1023;
        let p = ((idx as f64) + 0.5) / 1024.0;
        let q = norm_inv_cdf(p) as f32;
        lut[s as usize] = f32_to_f16_bits(q);
    }
    lut
}

/// Device pointer bundle for one Ergo layer's KV cache (works for both global allocations and SWA slab views).
#[derive(Clone, Copy, Debug)]
pub enum LayerKvPtrs {
    Bf16 {
        k: u64,
        v: u64,
    },
    Bf12 {
        k_sm: u64,
        k_en: u64,
        k_eb: u64,
        v_sm: u64,
        v_en: u64,
        v_eb: u64,
    },
    Fp8 {
        k_q: u64,
        k_s: u64,
        v_q: u64,
        v_s: u64,
    },
    SealKv {
        is_k2v2: bool,
        k_sink: u64,
        v_sink: u64,
        k_tail: u64,
        v_tail: u64,
        sealed_buf: u64,
        seal_end_dev: u64,
        seal_lut_f16: u64,
        max_blocks: usize,
    },
}

pub enum LayerKvStorage {
    /// View inside `ErgoKvPool::swa_slab` (`lane_byte_stride = swa_lane_bytes`).
    SwaSlabView {
        ptrs: LayerKvPtrs,
        lane_byte_stride: u64,
        per_lane_bytes: usize,
        /// Byte offset of this layer inside lane 0's SWA region.
        layer_off_in_lane: usize,
    },
    /// Owned per-layer global full-context storage (`lane_byte_stride = 0`).
    GlobalBf16 {
        k: CudaSlice<u16>,
        v: CudaSlice<u16>,
    },
    GlobalBf12 {
        k_sm: CudaSlice<u8>,
        k_en: CudaSlice<u8>,
        k_eb: CudaSlice<u8>,
        v_sm: CudaSlice<u8>,
        v_en: CudaSlice<u8>,
        v_eb: CudaSlice<u8>,
    },
    GlobalFp8 {
        k_q: CudaSlice<u8>,
        k_s: CudaSlice<f32>,
        v_q: CudaSlice<u8>,
        v_s: CudaSlice<f32>,
    },
    GlobalSealKv {
        is_k2v2: bool,
        k_sink: CudaSlice<u16>,
        v_sink: CudaSlice<u16>,
        k_tail: CudaSlice<u16>,
        v_tail: CudaSlice<u16>,
        sealed_buf: CudaSlice<u8>,
        seal_end_ptr: u64,
        seal_lut_ptr: u64,
        max_blocks: usize,
        blk_bytes: usize,
    },
}

pub struct ErgoLayerKv {
    pub is_global: bool,
    pub sliding_window: usize,
    pub kv_cap: usize,
    pub storage: LayerKvStorage,
    pub bytes: u64,
}

impl ErgoLayerKv {
    #[inline]
    pub fn ptrs_and_stride(&self) -> (LayerKvPtrs, u64) {
        match &self.storage {
            LayerKvStorage::SwaSlabView { ptrs, lane_byte_stride, .. } => (*ptrs, *lane_byte_stride),
            LayerKvStorage::GlobalBf16 { k, v } => (LayerKvPtrs::Bf16 { k: dp(k), v: dp(v) }, 0),
            LayerKvStorage::GlobalBf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb } => (
                LayerKvPtrs::Bf12 {
                    k_sm: dp(k_sm),
                    k_en: dp(k_en),
                    k_eb: dp(k_eb),
                    v_sm: dp(v_sm),
                    v_en: dp(v_en),
                    v_eb: dp(v_eb),
                },
                0,
            ),
            LayerKvStorage::GlobalFp8 { k_q, k_s, v_q, v_s } => (
                LayerKvPtrs::Fp8 {
                    k_q: dp(k_q),
                    k_s: dp(k_s),
                    v_q: dp(v_q),
                    v_s: dp(v_s),
                },
                0,
            ),
            LayerKvStorage::GlobalSealKv {
                is_k2v2,
                k_sink,
                v_sink,
                k_tail,
                v_tail,
                sealed_buf,
                seal_end_ptr,
                seal_lut_ptr,
                max_blocks,
                ..
            } => (
                LayerKvPtrs::SealKv {
                    is_k2v2: *is_k2v2,
                    k_sink: dp(k_sink),
                    v_sink: dp(v_sink),
                    k_tail: dp(k_tail),
                    v_tail: dp(v_tail),
                    sealed_buf: dp(sealed_buf),
                    seal_end_dev: *seal_end_ptr,
                    seal_lut_f16: *seal_lut_ptr,
                    max_blocks: *max_blocks,
                },
                0,
            ),
        }
    }
}

#[inline]
fn align256(x: usize) -> usize {
    (x + 255) & !255
}

/// Per-rank heterogeneous KV cache pool across all 64 Ergo layers and `max_lanes` active requests.
/// All 48 SWA-512 layers for lane 0 reside in ONE contiguous `~9.8 MB` (`BF12`) / `~6.5 MB` (`FP8`)
/// region at the base of `swa_slab`, directly pinnable inside GB10's 24 MB L2 cache!
pub struct ErgoKvPool {
    pub dtype: ErgoKvDtype,
    pub max_lanes: usize,
    pub max_seq_len: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub swa_slab: Option<CudaSlice<u8>>,
    pub swa_lane_bytes: usize,
    pub seal_lut_f16: Option<CudaSlice<u16>>,
    pub seal_end_dev: Option<CudaSlice<i32>>,
    pub seal_end_host: Mutex<Vec<usize>>,
    pub layers: Vec<ErgoLayerKv>,
    pub total_bytes: u64,
}

impl ErgoKvPool {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        dtype: ErgoKvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let nkv = rank.kv_nh;
        let hd = cfg.head_dim;
        // On SealKV modes, all 48 SWA-512 layers use compact lossless-range L2-pinned BF12 (`~9.8 MiB` total).
        let swa_dtype = if dtype.is_sealkv() { ErgoKvDtype::Bf12 } else { dtype };

        let (seal_lut_f16, seal_end_dev) = if dtype.is_sealkv() {
            let lut_h = build_sealkv_lut1024_f16();
            let init_ends = vec![SEALKV_SINK_CAP as i32; max_lanes.max(1)];
            (Some(dev.htod_sync_copy(&lut_h)?), Some(dev.htod_sync_copy(&init_ends)?))
        } else {
            (None, None)
        };
        let seal_lut_ptr = seal_lut_f16.as_ref().map(dp).unwrap_or(0);
        let seal_end_ptr = seal_end_dev.as_ref().map(dp).unwrap_or(0);

        let mut swa_offsets: Vec<Option<(usize, usize, usize)>> = Vec::with_capacity(cfg.num_hidden_layers);
        let mut lane_cursor = 0usize;
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_global_layer(l) {
                swa_offsets.push(None);
            } else {
                let sw = cfg.sliding_window(l);
                let kv_cap = 2 * sw + SWA_SPEC_HEADROOM;
                let hs = kv_cap * nkv;
                let el = hs * hd;
                let layer_bytes = match swa_dtype {
                    ErgoKvDtype::Bf16 => align256(el * 2) * 2,
                    ErgoKvDtype::Fp8 => {
                        let q_b = align256(el);
                        let s_b = align256(hs * 4);
                        (q_b + s_b) * 2
                    }
                    ErgoKvDtype::Bf12 | ErgoKvDtype::SealKvK4V2 | ErgoKvDtype::SealKvK2V2 => {
                        let sm_b = align256(el);
                        let en_b = align256(el / 2);
                        let eb_b = align256(hs);
                        (sm_b + en_b + eb_b) * 2
                    }
                };
                swa_offsets.push(Some((lane_cursor, layer_bytes, kv_cap)));
                lane_cursor += layer_bytes;
            }
        }
        let swa_lane_bytes = align256(lane_cursor);
        let swa_slab = if swa_lane_bytes > 0 {
            Some(dev.alloc_zeros::<u8>(swa_lane_bytes * max_lanes)?)
        } else {
            None
        };
        let slab_base = swa_slab.as_ref().map(dp).unwrap_or(0);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut total_bytes = (swa_lane_bytes * max_lanes) as u64;
        if dtype.is_sealkv() {
            total_bytes += 2048 + (max_lanes.max(1) * 4) as u64;
        }

        for l in 0..cfg.num_hidden_layers {
            let is_global = cfg.is_global_layer(l);
            let sw = cfg.sliding_window(l);
            if let Some((off, layer_bytes, kv_cap)) = swa_offsets[l] {
                let hs = kv_cap * nkv;
                let el = hs * hd;
                let base = slab_base + off as u64;
                let ptrs = match swa_dtype {
                    ErgoKvDtype::Bf16 => {
                        let b = align256(el * 2) as u64;
                        LayerKvPtrs::Bf16 { k: base, v: base + b }
                    }
                    ErgoKvDtype::Fp8 => {
                        let q_b = align256(el) as u64;
                        let s_b = align256(hs * 4) as u64;
                        let v_base = base + q_b + s_b;
                        LayerKvPtrs::Fp8 {
                            k_q: base,
                            k_s: base + q_b,
                            v_q: v_base,
                            v_s: v_base + q_b,
                        }
                    }
                    ErgoKvDtype::Bf12 | ErgoKvDtype::SealKvK4V2 | ErgoKvDtype::SealKvK2V2 => {
                        let sm_b = align256(el) as u64;
                        let en_b = align256(el / 2) as u64;
                        let eb_b = align256(hs) as u64;
                        let v_base = base + sm_b + en_b + eb_b;
                        LayerKvPtrs::Bf12 {
                            k_sm: base,
                            k_en: base + sm_b,
                            k_eb: base + sm_b + en_b,
                            v_sm: v_base,
                            v_en: v_base + sm_b,
                            v_eb: v_base + sm_b + en_b,
                        }
                    }
                };
                layers.push(ErgoLayerKv {
                    is_global: false,
                    sliding_window: sw,
                    kv_cap,
                    storage: LayerKvStorage::SwaSlabView {
                        ptrs,
                        lane_byte_stride: swa_lane_bytes as u64,
                        per_lane_bytes: layer_bytes,
                        layer_off_in_lane: off,
                    },
                    bytes: (layer_bytes * max_lanes) as u64,
                });
            } else {
                let kv_cap = max_seq_len + SWA_SPEC_HEADROOM;
                let head_slots = max_lanes * kv_cap * nkv;
                let elems = head_slots * hd;
                let (storage, bytes) = match dtype {
                    ErgoKvDtype::Bf16 => {
                        let k = dev.alloc_zeros::<u16>(elems)?;
                        let v = dev.alloc_zeros::<u16>(elems)?;
                        (LayerKvStorage::GlobalBf16 { k, v }, (elems * 4) as u64)
                    }
                    ErgoKvDtype::Bf12 => {
                        let k_sm = dev.alloc_zeros::<u8>(elems)?;
                        let k_en = dev.alloc_zeros::<u8>(elems / 2)?;
                        let k_eb = dev.alloc_zeros::<u8>(head_slots)?;
                        let v_sm = dev.alloc_zeros::<u8>(elems)?;
                        let v_en = dev.alloc_zeros::<u8>(elems / 2)?;
                        let v_eb = dev.alloc_zeros::<u8>(head_slots)?;
                        let b = (elems * 3 + head_slots * 2) as u64;
                        (LayerKvStorage::GlobalBf12 { k_sm, k_en, k_eb, v_sm, v_en, v_eb }, b)
                    }
                    ErgoKvDtype::Fp8 => {
                        let k_q = dev.alloc_zeros::<u8>(elems)?;
                        let k_s = dev.alloc_zeros::<f32>(head_slots)?;
                        let v_q = dev.alloc_zeros::<u8>(elems)?;
                        let v_s = dev.alloc_zeros::<f32>(head_slots)?;
                        let b = (elems * 2 + head_slots * 8) as u64;
                        (LayerKvStorage::GlobalFp8 { k_q, k_s, v_q, v_s }, b)
                    }
                    ErgoKvDtype::SealKvK4V2 | ErgoKvDtype::SealKvK2V2 => {
                        let is_k2v2 = dtype == ErgoKvDtype::SealKvK2V2;
                        let sink_elems = max_lanes * SEALKV_SINK_CAP * nkv * hd;
                        let tail_elems = max_lanes * SEALKV_TAIL_CAP * nkv * hd;
                        let max_blocks = kv_cap.saturating_sub(SEALKV_SINK_CAP).div_ceil(SEALKV_BLK_TOKENS).max(1);
                        let blk_bytes = sealkv_block_bytes(dtype);
                        let sealed_bytes = max_lanes * max_blocks * nkv * blk_bytes;
                        let k_sink = dev.alloc_zeros::<u16>(sink_elems)?;
                        let v_sink = dev.alloc_zeros::<u16>(sink_elems)?;
                        let k_tail = dev.alloc_zeros::<u16>(tail_elems)?;
                        let v_tail = dev.alloc_zeros::<u16>(tail_elems)?;
                        let sealed_buf = dev.alloc_zeros::<u8>(sealed_bytes)?;
                        let b = ((sink_elems + tail_elems) * 4 + sealed_bytes) as u64;
                        (
                            LayerKvStorage::GlobalSealKv {
                                is_k2v2,
                                k_sink,
                                v_sink,
                                k_tail,
                                v_tail,
                                sealed_buf,
                                seal_end_ptr,
                                seal_lut_ptr,
                                max_blocks,
                                blk_bytes,
                            },
                            b,
                        )
                    }
                };
                total_bytes += bytes;
                layers.push(ErgoLayerKv { is_global, sliding_window: sw, kv_cap, storage, bytes });
            }
        }

        Ok(Self {
            dtype,
            max_lanes,
            max_seq_len,
            nkv,
            head_dim: hd,
            swa_slab,
            swa_lane_bytes,
            seal_lut_f16,
            seal_end_dev,
            seal_end_host: Mutex::new(vec![SEALKV_SINK_CAP; max_lanes.max(1)]),
            layers,
            total_bytes,
        })
    }

    #[inline]
    pub fn lane_seal_end(&self, lane_id: usize) -> usize {
        let g = self.seal_end_host.lock().unwrap();
        g.get(lane_id).copied().unwrap_or(SEALKV_SINK_CAP)
    }

    /// Update both host & device `seal_end[lane_id]` asynchronously on `k.stream`.
    pub fn set_lane_seal_end(&self, k: &ErgoKernels, lane_id: usize, new_end: usize) -> Result<()> {
        if let Some(ref dev_ends) = self.seal_end_dev {
            let clamped = new_end.max(SEALKV_SINK_CAP);
            {
                let mut g = self.seal_end_host.lock().unwrap();
                if lane_id < g.len() {
                    g[lane_id] = clamped;
                }
            }
            let val = [clamped as i32];
            k.htod_async(&val, dp(dev_ends) + (lane_id * 4) as u64)?;
        }
        Ok(())
    }

    /// Ensure `lane_id`'s sealed global prefix matches `committed_len` (either truncating `seal_end`
    /// when a lane starts a shorter prompt / prefix-cache hit, OR sealing newly aged `16`-token blocks
    /// `[old_seal_end .. target_seal_end)` across all 16 Global layers!).
    pub fn sync_seal_for_len(&self, k: &ErgoKernels, lane_id: usize, committed_len: usize) -> Result<()> {
        if !self.dtype.is_sealkv() || self.nkv == 0 {
            return Ok(());
        }
        let cur_end = self.lane_seal_end(lane_id);
        if committed_len < cur_end {
            // New request or prefix reuse shorter than previous `seal_end`: keep `[128 .. aligned)` if prefix reuse,
            // or reset to `128` when `committed_len <= 128`.
            let reset_to = if committed_len <= SEALKV_SINK_CAP {
                SEALKV_SINK_CAP
            } else {
                let target = sealkv_target_end(committed_len);
                target.min(SEALKV_SINK_CAP + ((committed_len - SEALKV_SINK_CAP) & !(SEALKV_BLK_TOKENS - 1)))
            };
            if reset_to != cur_end {
                self.set_lane_seal_end(k, lane_id, reset_to)?;
            }
            return Ok(());
        }

        let target_end = sealkv_target_end(committed_len);
        if target_end <= cur_end {
            return Ok(());
        }
        let num_new_blks = (target_end - cur_end) / SEALKV_BLK_TOKENS;
        let first_blk = (cur_end - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
        let lut_ptr = self.seal_lut_f16.as_ref().map(dp).unwrap_or(0);

        for lkv in &self.layers {
            if let LayerKvStorage::GlobalSealKv {
                is_k2v2,
                k_tail,
                v_tail,
                sealed_buf,
                max_blocks,
                ..
            } = &lkv.storage
            {
                let kname = if *is_k2v2 {
                    "ergo_sealkv_seal_blocks_k2v2"
                } else {
                    "ergo_sealkv_seal_blocks_k4v2"
                };
                k.launch(
                    kname,
                    (num_new_blks as u32, self.nkv as u32, 32),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(k_tail))
                        .v(dp(v_tail))
                        .v(dp(sealed_buf))
                        .v(lut_ptr)
                        .v(lane_id as i32)
                        .v(self.nkv as i32)
                        .v(*max_blocks as i32)
                        .v(first_blk as i32)
                        .v(num_new_blks as i32),
                )?;
            }
        }
        self.set_lane_seal_end(k, lane_id, target_end)
    }

    /// Contiguous device `(base_ptr, bytes)` covering ALL 48 SWA-512 layers for lane 0
    /// (`~9.8 MB` in `BF12` / `~6.5 MB` in `FP8` @ TP=8) for Blackwell L2 pinning!
    pub fn swa_pin_ptr_bytes(&self) -> Option<(u64, usize)> {
        let slab = self.swa_slab.as_ref()?;
        if self.swa_lane_bytes == 0 {
            return None;
        }
        Some((dp(slab), self.swa_lane_bytes))
    }

    /// Estimate total KV cache bytes without allocating GPU memory (used by CPU tests & boot census).
    pub fn estimate_bytes(
        cfg: &ErgoConfig,
        rank: &ErgoRank,
        dtype: ErgoKvDtype,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> u64 {
        let nkv = rank.kv_nh as u64;
        let hd = cfg.head_dim as u64;
        let mut total = 0u64;
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_global_layer(l) {
                let cap = (max_seq_len + SWA_SPEC_HEADROOM) as u64;
                let hs = (max_lanes as u64) * cap * nkv;
                let el = hs * hd;
                total += match dtype {
                    ErgoKvDtype::Bf16 => el * 4,
                    ErgoKvDtype::Bf12 => el * 3 + hs * 2,
                    ErgoKvDtype::Fp8 => el * 2 + hs * 8,
                    ErgoKvDtype::SealKvK4V2 | ErgoKvDtype::SealKvK2V2 => {
                        let sink_el = (max_lanes as u64) * (SEALKV_SINK_CAP as u64) * nkv * hd;
                        let tail_el = (max_lanes as u64) * (SEALKV_TAIL_CAP as u64) * nkv * hd;
                        let n_blks = cap.saturating_sub(SEALKV_SINK_CAP as u64).div_ceil(SEALKV_BLK_TOKENS as u64).max(1);
                        let blk_b = sealkv_block_bytes(dtype) as u64;
                        (sink_el + tail_el) * 4 + (max_lanes as u64) * n_blks * nkv * blk_b
                    }
                };
            } else {
                let cap = (2 * cfg.sliding_window(l) + SWA_SPEC_HEADROOM) as u64;
                let hs = (max_lanes as u64) * cap * nkv;
                let el = hs * hd;
                total += match dtype {
                    ErgoKvDtype::Bf16 => el * 4,
                    ErgoKvDtype::Fp8 => el * 2 + hs * 8,
                    ErgoKvDtype::Bf12 | ErgoKvDtype::SealKvK4V2 | ErgoKvDtype::SealKvK2V2 => el * 3 + hs * 2,
                };
            }
        }
        total
    }
}

/// Contiguous 5-layer SWA-32768 context KV ring buffer pool for `Amazon-FMR/Ergo-dspark`
/// (single `k_all` & `v_all` allocations for 2-launch batched `ergo_dspark_ctx_kv_write_all5`!).
pub struct ErgoDsparkKvPool {
    pub num_layers: usize,
    pub max_lanes: usize,
    pub kv_cap: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub layer_elems: usize,
    pub k_all: CudaSlice<u16>,
    pub v_all: CudaSlice<u16>,
    pub total_bytes: u64,
}

impl ErgoDsparkKvPool {
    pub fn alloc(
        dev: &Arc<CudaDevice>,
        cfg: &ErgoDsparkConfig,
        rank: &ErgoDsparkRank,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let kv_cap = cfg.sliding_window.min(max_seq_len) + SWA_SPEC_HEADROOM;
        let nkv = rank.kv_nh;
        let hd = cfg.head_dim;
        let layer_elems = max_lanes * kv_cap * nkv * hd;
        let total_elems = cfg.num_hidden_layers * layer_elems;
        let k_all = dev.alloc_zeros::<u16>(total_elems)?;
        let v_all = dev.alloc_zeros::<u16>(total_elems)?;
        let total_bytes = (total_elems * 4) as u64;
        Ok(Self {
            num_layers: cfg.num_hidden_layers,
            max_lanes,
            kv_cap,
            nkv,
            head_dim: hd,
            layer_elems,
            k_all,
            v_all,
            total_bytes,
        })
    }

    #[inline]
    pub fn k_layer_ptr(&self, li: usize) -> u64 {
        dp(&self.k_all) + ((li * self.layer_elems) * 2) as u64
    }

    #[inline]
    pub fn v_layer_ptr(&self, li: usize) -> u64 {
        dp(&self.v_all) + ((li * self.layer_elems) * 2) as u64
    }
}
