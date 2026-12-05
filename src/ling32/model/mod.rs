//! `ling32::model` — GPU runtime for `inclusionAI/Ling-3.2-air` (TP=1..8 Velo-Fabric, hybrid KDA +
//! Gated MLA forward, Chunk-64 Tensor-Core KDA prefill, native SM121a W8A8/W4A4 prefill,
//! FP8/BF16 latent KV + TC MLA prefill + dynamic split-K, bundled Layer-42 MTP speculative decoding,
//! Copy-Span Tier 1 & Tier 2 (`COPYPF`), continuous multi-lane batched decode, and multi-entry LRU prefix cache).

pub mod prefix;
pub mod serve;

use crate::ling32::config::Ling32Config;
use crate::ling32::gpu::weights::{AttnWeights, MlaWeights, MlpWeights, ModelWeights, RoutedExpertsWeight};
use crate::ling32::gpu::{dp, KArgs, Ling32Kernels};
use crate::ling32::tp::shard::{Rank, HEAD_DIM};
use crate::ling32::tp::TpRank;
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub const MAX_CHUNK: usize = 1024;
pub const MAX_CHUNKS: usize = MAX_CHUNK / 64;
pub const MAX_VERIFY: usize = 32;
pub const MAX_COPYPF: usize = 256;
pub const MLA_SPLITS: usize = 8;
pub const MLA_MAX_SPLITS: usize = 96;
pub const HELIX_AUTO_MIN_CTX: usize = 65_536;
pub const LAZY_MAX_CAND: usize = 512;
pub const MAX_MTP_STEPS: usize = 8;
/// Break-even cumulative survival probability for GB10 TP=8 (~0.50 ms/draft vs ~6.5 ms/verify).
pub const DDS_CONF_TARGET: f64 = 0.25;
const DDS_BINS: usize = 8;
const DDS_DECAY: f64 = 0.96;
const DDS_PRIOR_W: f64 = 2.0;

const PF_PIN_SLOTS: usize = 4;
const PF_PIN_OFF_IDS: usize = 0;
const PF_PIN_OFF_POS3D: usize = MAX_CHUNK * 4;
const PF_PIN_OFF_CPOS: usize = PF_PIN_OFF_POS3D + MAX_CHUNK * 12;
const PF_PIN_OFF_SLENS: usize = PF_PIN_OFF_CPOS + MAX_CHUNK * 4;
const PF_PIN_OFF_SEAM_CPOS: usize = PF_PIN_OFF_SLENS + MAX_CHUNK * 4;
const PF_PIN_OFF_SEAM_POS3D: usize = PF_PIN_OFF_SEAM_CPOS + 4;
const PF_PIN_SLOT_BYTES: usize = (PF_PIN_OFF_SEAM_POS3D + 12).next_multiple_of(64);
const PF_PIN_OFF_MTP_META: usize = PF_PIN_SLOTS * PF_PIN_SLOT_BYTES;
const PF_PIN_OFF_MTP_PAIR: usize = PF_PIN_OFF_MTP_META + 64;
const PF_PIN_OFF_VP_OUT: usize = PF_PIN_OFF_MTP_PAIR + MAX_MTP_STEPS * 8;
const PF_PIN_TOTAL_BYTES: usize = PF_PIN_OFF_VP_OUT + ((MAX_VERIFY + 1) * 4).next_multiple_of(64);

/// Deterministic per-`(step, conf_bin)` Dynamic Draft Speculation (DDS) calibrator.
/// Updated with identical `f64` math on every TP rank so all ranks make the exact same early-stop decision.
#[derive(Clone, Debug)]
pub struct Ling32DdsCal {
    acc: [[f64; DDS_BINS]; MAX_MTP_STEPS],
    tot: [[f64; DDS_BINS]; MAX_MTP_STEPS],
}

impl Default for Ling32DdsCal {
    fn default() -> Self {
        Self {
            acc: [[0.0; DDS_BINS]; MAX_MTP_STEPS],
            tot: [[0.0; DDS_BINS]; MAX_MTP_STEPS],
        }
    }
}

impl Ling32DdsCal {
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn bin(conf: f32) -> usize {
        let c = if conf.is_finite() { conf.clamp(0.0, 0.999_999) } else { 0.0 };
        ((c * (DDS_BINS as f32)) as usize).min(DDS_BINS - 1)
    }

    /// Predicted conditional acceptance probability `P(accept_step | prefix_accepted, conf)`.
    #[inline]
    pub fn predict(&self, step: usize, conf: f32) -> f64 {
        let s = step.min(MAX_MTP_STEPS - 1);
        let b = Self::bin(conf);
        let c = if conf.is_finite() { (conf as f64).clamp(0.0, 1.0) } else { 0.0 };
        // Weakly-informative Beta prior: slightly optimistic at cold start so bins are probed,
        // rapidly overridden by empirical target verification rate after 2-5 observations.
        let prior_mean = 0.30 + 0.70 * c;
        let num = DDS_PRIOR_W * prior_mean + self.acc[s][b];
        let den = DDS_PRIOR_W + self.tot[s][b];
        (num / den).clamp(0.01, 0.999)
    }

    /// Record one conditionally-reached verification outcome at draft `step` (`0..MAX_MTP_STEPS`).
    #[inline]
    pub fn observe(&mut self, step: usize, conf: f32, accepted: bool) {
        if step >= MAX_MTP_STEPS {
            return;
        }
        let b = Self::bin(conf);
        self.acc[step][b] = self.acc[step][b] * DDS_DECAY + if accepted { 1.0 } else { 0.0 };
        self.tot[step][b] = self.tot[step][b] * DDS_DECAY + 1.0;
    }
}

/// Output of a fused speculative verify + sample + calibrate + commit round (`mtp_round_fused` / `verify_and_commit`).
pub struct SpecRoundOut {
    pub drafted: usize,
    pub accepted: usize,
    pub bonus: u32,
    pub emitted: Vec<u32>,
    pub hit_stop: bool,
}

/// Zero-bubble prefill pacer & page-locked staging ring for `Work`:
/// - 4 ping-pong pinned host slots (`cuMemHostAlloc`, ~98 KB total) for per-step/chunk metadata
///   (`ids`, `pos_3d`, `cache_pos`, `seq_lens`, plus 16-byte MTP seam), eliminating pageable
///   `cuMemcpyHtoDAsync_v2` stalls in the CUDA driver.
/// - Dedicated pinned staging for NextN v2 `MtpChainMeta` (64 B H2D), per-step `(tok, conf)` (8 B D2H),
///   and 1-RTT GPU verify sampling outputs (`(MAX_VERIFY + 1) * 4` B D2H).
/// - Records `ev_mid` (`CU_EVENT_DISABLE_TIMING`) halfway through each prefill chunk (after Layer 20)
///   and `mtp_ev` after each MTP step's 8-byte pinned D2H, paced via `host_wait::event_wait`.
pub struct PrefillPacer {
    dev: Arc<CudaDevice>,
    ev_mid: sys::CUevent,
    ev_armed: bool,
    mtp_ev: sys::CUevent,
    pin_ptr: *mut u8,
    slot: usize,
}
unsafe impl Send for PrefillPacer {}

impl PrefillPacer {
    fn new(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread().map_err(|e| anyhow!("PrefillPacer bind: {e}"))?;
        let mut ev_mid: sys::CUevent = std::ptr::null_mut();
        let re = unsafe { sys::cuEventCreate(&mut ev_mid, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(re == sys::CUresult::CUDA_SUCCESS && !ev_mid.is_null(), "PrefillPacer cuEventCreate(ev_mid): {re:?}");
        let mut mtp_ev: sys::CUevent = std::ptr::null_mut();
        let rm = unsafe { sys::cuEventCreate(&mut mtp_ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        if rm != sys::CUresult::CUDA_SUCCESS || mtp_ev.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(ev_mid); }
            anyhow::bail!("PrefillPacer cuEventCreate(mtp_ev): {rm:?}");
        }
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let bytes = PF_PIN_TOTAL_BYTES;
        let ra = unsafe { sys::cuMemHostAlloc(&mut raw, bytes, 0) };
        if ra != sys::CUresult::CUDA_SUCCESS || raw.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(ev_mid);
                let _ = sys::cuEventDestroy_v2(mtp_ev);
            }
            anyhow::bail!("PrefillPacer cuMemHostAlloc({bytes} B): {ra:?}");
        }
        Ok(Self {
            dev: dev.clone(),
            ev_mid,
            ev_armed: false,
            mtp_ev,
            pin_ptr: raw as *mut u8,
            slot: 0,
        })
    }

    #[inline]
    fn slot_base(&self, slot: usize) -> *mut u8 {
        unsafe { self.pin_ptr.add((slot % PF_PIN_SLOTS) * PF_PIN_SLOT_BYTES) }
    }

    #[inline]
    fn vp_out_pin(&self) -> *mut u32 {
        unsafe { self.pin_ptr.add(PF_PIN_OFF_VP_OUT) as *mut u32 }
    }

    fn upload_mtp_meta(&self, k: &Ling32Kernels, words: &[u32; 16], d_meta: u64) -> Result<()> {
        unsafe {
            let p = self.pin_ptr.add(PF_PIN_OFF_MTP_META) as *mut u32;
            std::ptr::copy_nonoverlapping(words.as_ptr(), p, 16);
            k.htod_async_raw(p as *const std::ffi::c_void, d_meta, 64)
        }
    }

    fn read_mtp_pair_async(&self, k: &Ling32Kernels, step: usize, d_pair_dev: u64) -> Result<()> {
        ensure!(step < MAX_MTP_STEPS, "read_mtp_pair_async step={step} >= {MAX_MTP_STEPS}");
        unsafe {
            let p = self.pin_ptr.add(PF_PIN_OFF_MTP_PAIR + step * 8) as *mut std::ffi::c_void;
            k.dtoh_async_raw(d_pair_dev + (step * 8) as u64, p, 8)?;
        }
        k.record_event(self.mtp_ev)
    }

    fn wait_mtp_pair(&self, step: usize) -> Result<(u32, f32)> {
        self.dev.bind_to_thread().map_err(|e| anyhow!("PrefillPacer bind: {e}"))?;
        crate::host_wait::event_wait(self.mtp_ev).map_err(|e| anyhow!("PrefillPacer mtp_ev wait: {e}"))?;
        unsafe {
            let p = self.pin_ptr.add(PF_PIN_OFF_MTP_PAIR + step * 8) as *const u32;
            Ok((*p, f32::from_bits(*p.add(1))))
        }
    }

    fn wait_mid(&mut self) -> Result<()> {
        if !self.ev_armed {
            return Ok(());
        }
        self.ev_armed = false;
        self.dev.bind_to_thread().map_err(|e| anyhow!("PrefillPacer bind: {e}"))?;
        crate::host_wait::event_wait(self.ev_mid).map_err(|e| anyhow!("PrefillPacer event_wait: {e}"))
    }

    fn record_mid(&mut self, k: &Ling32Kernels) -> Result<()> {
        k.record_event(self.ev_mid)?;
        self.ev_armed = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_forward_meta(
        &mut self,
        k: &Ling32Kernels,
        ids: &[u32],
        pos_3d: &[[i32; 3]],
        p0: usize,
        d_ids: u64,
        d_pos3d: u64,
        d_cpos: u64,
        d_slens: u64,
    ) -> Result<usize> {
        let m = ids.len();
        ensure!(m <= MAX_CHUNK && pos_3d.len() == m, "upload_forward_meta invalid m={m}");
        let slot = self.slot;
        self.slot = (self.slot + 1) % PF_PIN_SLOTS;
        let base = self.slot_base(slot);
        unsafe {
            let p_ids = base.add(PF_PIN_OFF_IDS) as *mut u32;
            let p_pos = base.add(PF_PIN_OFF_POS3D) as *mut i32;
            let p_cpos = base.add(PF_PIN_OFF_CPOS) as *mut i32;
            let p_slens = base.add(PF_PIN_OFF_SLENS) as *mut i32;
            std::ptr::copy_nonoverlapping(ids.as_ptr(), p_ids, m);
            for i in 0..m {
                *p_pos.add(3 * i) = pos_3d[i][0];
                *p_pos.add(3 * i + 1) = pos_3d[i][1];
                *p_pos.add(3 * i + 2) = pos_3d[i][2];
                *p_cpos.add(i) = (p0 + i) as i32;
                *p_slens.add(i) = (p0 + i + 1) as i32;
            }
            k.htod_async_raw(p_ids as *const std::ffi::c_void, d_ids, m * 4)?;
            k.htod_async_raw(p_pos as *const std::ffi::c_void, d_pos3d, m * 12)?;
            k.htod_async_raw(p_cpos as *const std::ffi::c_void, d_cpos, m * 4)?;
            k.htod_async_raw(p_slens as *const std::ffi::c_void, d_slens, m * 4)?;
        }
        Ok(slot)
    }

    fn upload_seam(
        &self,
        k: &Ling32Kernels,
        slot: usize,
        cpos: i32,
        pos_3d: [i32; 3],
        d_cpos: u64,
        d_pos3d: u64,
    ) -> Result<()> {
        let base = self.slot_base(slot);
        unsafe {
            let p_cpos = base.add(PF_PIN_OFF_SEAM_CPOS) as *mut i32;
            let p_pos = base.add(PF_PIN_OFF_SEAM_POS3D) as *mut i32;
            *p_cpos = cpos;
            *p_pos = pos_3d[0];
            *p_pos.add(1) = pos_3d[1];
            *p_pos.add(2) = pos_3d[2];
            k.htod_async_raw(p_cpos as *const std::ffi::c_void, d_cpos, 4)?;
            k.htod_async_raw(p_pos as *const std::ffi::c_void, d_pos3d, 12)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_mtp_batch(
        &mut self,
        k: &Ling32Kernels,
        ids: &[u32],
        cpos: &[i32],
        pos_3d: &[[i32; 3]],
        d_ids: u64,
        d_cpos: u64,
        d_pos3d: u64,
    ) -> Result<()> {
        let n = ids.len();
        ensure!(n <= MAX_CHUNK && cpos.len() == n && pos_3d.len() == n, "upload_mtp_batch invalid n={n}");
        let slot = self.slot;
        self.slot = (self.slot + 1) % PF_PIN_SLOTS;
        let base = self.slot_base(slot);
        unsafe {
            let p_ids = base.add(PF_PIN_OFF_IDS) as *mut u32;
            let p_pos = base.add(PF_PIN_OFF_POS3D) as *mut i32;
            let p_cpos = base.add(PF_PIN_OFF_CPOS) as *mut i32;
            std::ptr::copy_nonoverlapping(ids.as_ptr(), p_ids, n);
            std::ptr::copy_nonoverlapping(cpos.as_ptr(), p_cpos, n);
            for i in 0..n {
                *p_pos.add(3 * i) = pos_3d[i][0];
                *p_pos.add(3 * i + 1) = pos_3d[i][1];
                *p_pos.add(3 * i + 2) = pos_3d[i][2];
            }
            k.htod_async_raw(p_ids as *const std::ffi::c_void, d_ids, n * 4)?;
            k.htod_async_raw(p_cpos as *const std::ffi::c_void, d_cpos, n * 4)?;
            k.htod_async_raw(p_pos as *const std::ffi::c_void, d_pos3d, n * 12)?;
        }
        Ok(())
    }
}

impl Drop for PrefillPacer {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        if !self.ev_mid.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.ev_mid); }
            self.ev_mid = std::ptr::null_mut();
        }
        if !self.mtp_ev.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(self.mtp_ev); }
            self.mtp_ev = std::ptr::null_mut();
        }
        if !self.pin_ptr.is_null() {
            unsafe { let _ = sys::cuMemFreeHost(self.pin_ptr as *mut std::ffi::c_void); }
            self.pin_ptr = std::ptr::null_mut();
        }
    }
}

/// Captured CUDA Graphs for decode (`M=1`), speculative verify (`M=2..=MAX_VERIFY`), and MTP 1-step draft.
/// Warmup runs eager on first sighting of a key, captures on the 2nd call, and replays in 1 `cuGraphLaunch` thereafter.
#[derive(Default)]
pub struct Ling32Graphs {
    fwd: crate::cuda_graph::GraphCache<(usize, bool, bool, bool, usize, usize, u64)>,
    fwd_seen: HashSet<(usize, bool, bool, bool, usize, usize, u64)>,
    mtp: crate::cuda_graph::GraphCache<(usize, bool, usize, usize, u64)>,
    mtp_seen: HashSet<(usize, bool, usize, usize, u64)>,
    pub captures: u64,
    pub replays: u64,
    pub failed: Option<String>,
}
unsafe impl Send for Ling32Graphs {}

/// MLA compressed latent KV storage mode (`--kv-cache bf16|bf12|fp8|nvfp4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum KvMode {
    Bf16 = 0,
    Fp8 = 1,
    Bf12 = 2,
    Nvfp4 = 3,
}

impl KvMode {
    #[inline]
    pub fn as_i32(self) -> i32 { self as i32 }
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            KvMode::Bf16 => "bf16",
            KvMode::Fp8 => "fp8",
            KvMode::Bf12 => "bf12",
            KvMode::Nvfp4 => "nvfp4",
        }
    }
    #[inline]
    pub fn serving_label(self) -> &'static str {
        match self {
            KvMode::Bf16 => "mla-latent-bf16",
            KvMode::Fp8 => "mla-latent-fp8",
            KvMode::Bf12 => "mla-latent-bf12",
            KvMode::Nvfp4 => "mla-latent-nvfp4",
        }
    }
    #[inline]
    pub fn tc16_kernel(self) -> (&'static str, u32) {
        match self {
            KvMode::Bf16 => ("ling32_mla_tc16_v2_bf16", 58_496),
            KvMode::Fp8 => ("ling32_mla_tc16_v2_fp8", 49_024),
            KvMode::Bf12 => ("ling32_mla_tc16_v2_bf12", 53_632),
            KvMode::Nvfp4 => ("ling32_mla_tc16_v2_nvfp4", 45_952),
        }
    }
    #[inline]
    pub fn tc32_kernel(self) -> (&'static str, u32) {
        match self {
            KvMode::Bf16 => ("ling32_mla_tc32_v2_bf16", 79_488),
            KvMode::Fp8 => ("ling32_mla_tc32_v2_fp8", 70_016),
            KvMode::Bf12 => ("ling32_mla_tc32_v2_bf12", 74_624),
            KvMode::Nvfp4 => ("ling32_mla_tc32_v2_nvfp4", 66_944),
        }
    }
    #[inline]
    pub fn tc48_kernel(self) -> (&'static str, u32) {
        match self {
            KvMode::Bf16 => ("ling32_mla_tc48_v2_bf16", 100_480),
            KvMode::Fp8 => ("ling32_mla_tc48_v2_fp8", 91_008),
            KvMode::Bf12 => ("ling32_mla_tc48_v2_bf12", 95_616),
            KvMode::Nvfp4 => ("ling32_mla_tc48_v2_nvfp4", 87_936),
        }
    }
    #[inline]
    pub fn tc64_kernel(self) -> &'static str {
        match self {
            KvMode::Bf16 => "ling32_mla_prefill_tc64_v2_bf16",
            KvMode::Fp8 => "ling32_mla_prefill_tc64_v2_fp8",
            KvMode::Bf12 => "ling32_mla_prefill_tc64_v2_bf12",
            KvMode::Nvfp4 => "ling32_mla_prefill_tc64_v2_nvfp4",
        }
    }
}

/// C46-MLA: MLA KV-cache sharding policy (`--kv-parallel auto|heads|helix`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvParallelMode {
    /// Automatically enable 16-token striped Helix KV when `world >= 2 && max_seq_len >= 65536 && a2a_ready`.
    Auto,
    /// Legacy head-sharded TP with replicated MLA latent KV on every rank.
    Heads,
    /// Force 16-token striped Helix sequence-sharded MLA KV whenever `world >= 2 && a2a_ready`.
    Helix,
}

impl KvParallelMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "heads" | "off" | "replicated" | "rep" => Self::Heads,
            "helix" | "on" | "seq" | "kvp" => Self::Helix,
            _ => Self::Auto,
        }
    }
}

/// Exact local KV slot capacity per rank under 16-token striped Helix sharding.
#[inline]
pub fn helix_local_cap(max_seq_len: usize, world: usize) -> usize {
    if world <= 1 {
        max_seq_len
    } else {
        max_seq_len.div_ceil(16).div_ceil(world) * 16
    }
}

/// Wave 5 (C2): Lossless sparse-KV drafting policy (`--self-spec-sparse-kv auto|off|512|1024|2048|4096`).
/// All drafted tokens are verified against 100% exact full KV in the target trunk (0% quality loss).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseKvMode {
    Off,
    /// Default (`auto`): `Sink(64) + Recent(1024)` for MTP Layer-42 drafting when `ctx > 1088`.
    Auto(usize),
    /// Explicit window `W`: sparse MTP Layer-42 drafting AND TriForce trunk self-speculation when `--mtp off`.
    Explicit(usize),
}

impl SparseKvMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "none" => Self::Off,
            "auto" | "" => Self::Auto(1024),
            other => other
                .parse::<usize>()
                .ok()
                .filter(|&w| (256..=16_384).contains(&w))
                .map_or(Self::Auto(1024), Self::Explicit),
        }
    }

    #[inline]
    pub fn mtp_recent(self, kv_len: usize) -> usize {
        match self {
            Self::Off => 0,
            Self::Auto(w) | Self::Explicit(w) => {
                if kv_len > 64 + w { w } else { 0 }
            }
        }
    }
}

/// Per-lane sequence state: 35 KDA recurrent states + 3× conv rings + 7 compressed MLA KV caches
/// (BF16, lossless BF12, FP8 E4M3, or NVFP4 E2M1+BF12; 1/W per rank under C46-MLA Helix!) + 1 MTP MLA KV cache.
pub struct Lane {
    pub pos: usize,
    pub max_seq_len: usize,
    /// Per-rank slot capacity of trunk MLA KV buffers (`max_seq_len` in Heads mode, `ceil(max_seq_len/16/W)*16` in Helix).
    pub mla_kv_cap: usize,
    pub mrope_delta: i32,
    pub kv_mode: KvMode,
    /// `[n_kda, nh * 128 * 128]` f32 recurrent state (only ~73 MB total at TP1, 1/W per rank!)
    pub kda_state: CudaSlice<f32>,
    /// `[n_kda, 3, nh * 128 * 3]` f32 conv1d(k=4) ring states for Q, K, V
    pub kda_conv: CudaSlice<f32>,
    /// `[n_mla, mla_kv_cap, 576]` BF16 compressed latent KV cache (when `KvMode::Bf16`)
    pub mla_kv: Option<CudaSlice<u16>>,
    /// `[max_seq_len, 576]` BF16 MTP Layer-42 compressed latent KV cache (when `KvMode::Bf16`)
    pub mtp_kv: Option<CudaSlice<u16>>,
    /// `[n_mla, mla_kv_cap, 576|864|384]` compressed latent KV cache (FP8 / BF12 / NVFP4)
    pub mla_kv_u8: Option<CudaSlice<u8>>,
    /// `[n_mla, mla_kv_cap]` FP32 per-slot scale (when `KvMode::Fp8`)
    pub mla_kv_scale: Option<CudaSlice<f32>>,
    /// `[n_mla, mla_kv_cap]` u16 `(base_c | (base_k << 8))` per-slot exponent base (when `KvMode::Bf12`)
    pub mla_kv_base: Option<CudaSlice<u16>>,
    /// `[n_mla, mla_kv_cap]` u64 (`uint2`: `{c_outer_f32, bk_u32}`) per-slot metadata (when `KvMode::Nvfp4`)
    pub mla_kv_nv4_meta: Option<CudaSlice<u64>>,
    /// `[max_seq_len, 576|864|384]` MTP latent KV cache (FP8 / BF12 / NVFP4)
    pub mtp_kv_u8: Option<CudaSlice<u8>>,
    /// `[max_seq_len]` FP32 per-slot MTP scale (when `KvMode::Fp8`)
    pub mtp_kv_scale: Option<CudaSlice<f32>>,
    /// `[max_seq_len]` u16 MTP per-slot exponent base (when `KvMode::Bf12`)
    pub mtp_kv_base: Option<CudaSlice<u16>>,
    /// `[max_seq_len]` u64 MTP per-slot metadata (when `KvMode::Nvfp4`)
    pub mtp_kv_nv4_meta: Option<CudaSlice<u64>>,
    /// Last post-`model.norm` hidden state `[2560]` BF16 (matches `BailingMoeV3Model.forward` -> `BailingMoeV3MTPLayer.hnorm`)
    pub last_hidden: CudaSlice<u16>,
    /// 3D M-RoPE position of `last_hidden` (at `pos - 1`), used for exact Layer-42 MTP KV & RoPE alignment.
    pub last_pos_3d: [i32; 3],
    /// Deterministic per-lane DDS confidence calibrator (updated identically on every TP rank).
    pub dds_cal: Ling32DdsCal,
}

impl Lane {
    #[inline]
    pub fn mla_kv_ptrs(&self, ms: usize) -> (u64, u64) {
        let cap = self.mla_kv_cap;
        match self.kv_mode {
            KvMode::Bf16 => {
                let k = dp(self.mla_kv.as_ref().expect("mla_kv")) + (ms * cap * 576 * 2) as u64;
                (k, 0)
            }
            KvMode::Fp8 => {
                let k = dp(self.mla_kv_u8.as_ref().expect("mla_kv_u8")) + (ms * cap * 576) as u64;
                let s = dp(self.mla_kv_scale.as_ref().expect("mla_kv_scale")) + (ms * cap * 4) as u64;
                (k, s)
            }
            KvMode::Bf12 => {
                let k = dp(self.mla_kv_u8.as_ref().expect("mla_kv_u8")) + (ms * cap * 864) as u64;
                let b = dp(self.mla_kv_base.as_ref().expect("mla_kv_base")) + (ms * cap * 2) as u64;
                (k, b)
            }
            KvMode::Nvfp4 => {
                let k = dp(self.mla_kv_u8.as_ref().expect("mla_kv_u8")) + (ms * cap * 384) as u64;
                let m = dp(self.mla_kv_nv4_meta.as_ref().expect("mla_kv_nv4_meta")) + (ms * cap * 8) as u64;
                (k, m)
            }
        }
    }

    #[inline]
    pub fn mtp_kv_ptrs(&self) -> (u64, u64) {
        match self.kv_mode {
            KvMode::Bf16 => (dp(self.mtp_kv.as_ref().expect("mtp_kv")), 0),
            KvMode::Fp8 => (
                dp(self.mtp_kv_u8.as_ref().expect("mtp_kv_u8")),
                dp(self.mtp_kv_scale.as_ref().expect("mtp_kv_scale")),
            ),
            KvMode::Bf12 => (
                dp(self.mtp_kv_u8.as_ref().expect("mtp_kv_u8")),
                dp(self.mtp_kv_base.as_ref().expect("mtp_kv_base")),
            ),
            KvMode::Nvfp4 => (
                dp(self.mtp_kv_u8.as_ref().expect("mtp_kv_u8")),
                dp(self.mtp_kv_nv4_meta.as_ref().expect("mtp_kv_nv4_meta")),
            ),
        }
    }
}

/// Reusable scratch buffers for prefill (up to `MAX_CHUNK`), decode (`M=1`), speculative verify (`M<=MAX_VERIFY`),
/// Copy-Span Tier 2 (`M<=MAX_COPYPF`), and continuous multi-lane batched decode.
pub struct Work {
    pub ids: CudaSlice<u32>,
    pub pos_3d: CudaSlice<i32>,
    pub cache_pos: CudaSlice<i32>,
    pub seq_lens: CudaSlice<i32>,
    pub prefix_seq_lens: CudaSlice<i32>,
    pub h: CudaSlice<u16>,
    pub norm_bf16: CudaSlice<u16>,
    pub norm_f16: CudaSlice<u16>,
    pub red_f32: CudaSlice<f32>,

    // Native SM121a W8A8 MXFP8 + W4A4 NVFP4 prefill activation quantization scratch
    pub act_mx8_c: CudaSlice<u8>,
    pub act_mx8_s: CudaSlice<u8>,
    pub act_nv4_c: CudaSlice<u8>,
    pub act_nv4_s: CudaSlice<u8>,
    pub act_nv4_gs: CudaSlice<f32>,

    // KDA buffers (max width = MAX_CHUNK * nh * 128)
    pub kda_q: CudaSlice<u16>,
    pub kda_k: CudaSlice<u16>,
    pub kda_v: CudaSlice<u16>,
    pub kda_q_c: CudaSlice<u16>,
    pub kda_k_c: CudaSlice<u16>,
    pub kda_v_c: CudaSlice<u16>,
    pub kda_f: CudaSlice<u16>,
    pub kda_g_out: CudaSlice<u16>,
    pub kda_b: CudaSlice<u16>,
    pub kda_g_log: CudaSlice<f32>,
    pub kda_beta: CudaSlice<f32>,
    pub kda_o_f32: CudaSlice<f32>,
    pub kda_o_f16: CudaSlice<u16>,
    /// Chunk-64 Tensor-Core KDA prefill scratch (`MAX_CHUNKS = 16`)
    pub kda_qn: CudaSlice<u16>,
    pub kda_kn: CudaSlice<u16>,
    pub kda_gc: CudaSlice<f32>,
    pub kda_qd: CudaSlice<u16>,
    pub kda_kd: CudaSlice<u16>,
    pub kda_ke: CudaSlice<u16>,
    pub kda_gl: CudaSlice<f32>,
    pub kda_t_mat: CudaSlice<u16>,
    pub kda_qk_mat: CudaSlice<u16>,
    /// Speculative verify & Copy-Span Tier 2 rollback checkpoints:
    ///   - `kda_mid_states`: `[n_kda, MAX_VERIFY, nh, 128, 128]` f32 (also holds 4 chunk-64 COPYPF checkpoints!)
    ///   - `kda_conv_mid`:   `[n_kda, MAX_VERIFY, 3, nh*128, 3]` f32
    pub kda_mid_states: CudaSlice<f32>,
    pub kda_conv_mid: CudaSlice<f32>,
    /// Pre-verify backup of KDA state & conv for Copy-Span Tier 2 rollback when `accepted < 63`
    pub copypf_init_state: CudaSlice<f32>,
    pub copypf_init_conv: CudaSlice<f32>,

    // MLA buffers
    pub mla_q: CudaSlice<u16>,        // [MAX_CHUNK, nh * 192]
    pub mla_kv_a: CudaSlice<u16>,     // [MAX_CHUNK, 576]
    pub mla_q_abs: CudaSlice<f32>,    // [MAX_CHUNK, nh * 576]
    pub mla_g_head: CudaSlice<u16>,   // [MAX_CHUNK, nh]
    pub mla_part_o: CudaSlice<f32>,   // [mla_part_slots, 512]
    pub mla_part_ml: CudaSlice<f32>,  // [mla_part_slots, 2]
    pub mla_part_slots: usize,
    pub mla_o_f16: CudaSlice<u16>,    // [MAX_CHUNK, nh * 128]
    // C46-MLA Helix scratch buffers (allocated only when helix_on())
    pub helix_q_bf16: Option<CudaSlice<u16>>,   // [H_ALL, MAX_CHUNK, 576] BF16 head-major
    pub helix_a2a_src: Option<CudaSlice<f32>>,  // [world, MAX_CHUNK, h_max, 516] FP32
    pub helix_a2a_dst: Option<CudaSlice<f32>>,  // [world, MAX_CHUNK, h_max, 516] FP32

    // Continuous multi-lane batched decode pointer tables (uploaded once per step, zero per-layer H2D!)
    pub batch_kda_conv_ptrs: CudaSlice<u64>,   // [n_kda, MAX_VERIFY]
    pub batch_kda_state_ptrs: CudaSlice<u64>,  // [n_kda, MAX_VERIFY]
    pub batch_mla_kv_ptrs: CudaSlice<u64>,     // [n_mla, MAX_VERIFY]
    pub batch_mla_scale_ptrs: CudaSlice<u64>,  // [n_mla, MAX_VERIFY]
    pub batch_row_lane: CudaSlice<i32>,        // [MAX_VERIFY]
    pub batch_r0: CudaSlice<i32>,              // [MAX_VERIFY]
    pub batch_cnt: CudaSlice<i32>,             // [MAX_VERIFY]

    // Dense MLP / MoE buffers
    pub dense_din: CudaSlice<u16>,    // [MAX_CHUNK, dense_inner]
    pub shared_din: CudaSlice<u16>,   // [MAX_CHUNK, moe_inner]
    pub shared_f32: CudaSlice<f32>,   // [MAX_CHUNK, 2560]
    pub router_logits: CudaSlice<f32>,// [MAX_CHUNK, 512]
    pub topk_idx: CudaSlice<i32>,     // [MAX_CHUNK, 8]
    pub topk_w: CudaSlice<f32>,       // [MAX_CHUNK, 8]
    pub idxmap: CudaSlice<i32>,       // [MAX_VERIFY * 8]
    pub tok_slot: CudaSlice<i32>,     // [MAX_VERIFY * 8]
    pub esel: CudaSlice<i32>,         // [1]
    pub moe_din: CudaSlice<u16>,      // [max_pairs, moe_inner]
    pub moe_yf: CudaSlice<f32>,       // [max_pairs, 2560]
    pub pf_sorted_tok: CudaSlice<i32>,
    pub pf_tok_pair: CudaSlice<i32>,
    pub pf_poff: CudaSlice<i32>,
    pub pf_ecur: CudaSlice<i32>,
    pub pf_tile_e: CudaSlice<i32>,
    pub pf_tile_off: CudaSlice<i32>,
    pub pf_tile_cnt: CudaSlice<i32>,
    pub pf_total_tiles: CudaSlice<i32>,

    // MTP + LM head + 1-RTT GPU vocab-parallel sampling
    pub mtp_cat: CudaSlice<u16>,      // [MAX_VERIFY, 5120] BF16
    pub mtp_cat_f16: CudaSlice<u16>,  // [MAX_VERIFY, 5120] F16 for MXFP8 eh_proj
    pub mtp_h: CudaSlice<u16>,        // [MAX_VERIFY, 2560] BF16
    pub mtp_next_h: CudaSlice<u16>,   // [2560] BF16 post-final_norm hidden state for recursive MTP steps
    pub mtp_meta: CudaSlice<u32>,     // [16] MtpChainMeta (64 B, uploaded once/round)
    pub mtp_draft_ids: CudaSlice<u32>,// [MAX_MTP_STEPS] device-chained draft token IDs
    pub mtp_draft_confs: CudaSlice<f32>, // [MAX_MTP_STEPS] exact post-filter/softmax draft confidences
    pub mtp_pair_dev: CudaSlice<u32>, // [MAX_MTP_STEPS * 2] packed (tok, conf_bits) for 8 B async D2H
    pub mtp_vp_ag: CudaSlice<u32>,    // [world * 8] 32 B/rank all_gather_bytes scratch for unfiltered MTP pick
    pub logits: CudaSlice<f32>,       // [MAX_VERIFY, vn]
    pub lazy_cand_ids: CudaSlice<i32>,// [MAX_VERIFY * LAZY_MAX_CAND]
    pub lazy_cand_cnt: CudaSlice<i32>,// [MAX_VERIFY]
    pub vp_val: CudaSlice<f32>,       // [MAX_VERIFY]
    pub vp_id: CudaSlice<u32>,        // [MAX_VERIFY]
    pub vp_tk_val: CudaSlice<f32>,    // [MAX_VERIFY * 64]
    pub vp_tk_id: CudaSlice<u32>,     // [MAX_VERIFY * 64]
    pub vp_ag: CudaSlice<u32>,        // [world * (((MAX_VERIFY * 2 + 1) + 3) & !3)] 1-RTT unfiltered verify AG
    pub vp_tk_ag: CudaSlice<u32>,     // [world * MAX_VERIFY * 128] 1-RTT filtered top-64 AG
    pub vp_out_ids: CudaSlice<u32>,   // [MAX_VERIFY + 1] GPU-reduced token IDs + lazy overflow flag
    pub last_m: usize,
    pub last_lazy: bool,
    pub graphs: Ling32Graphs,
    pub pf_pacer: PrefillPacer,
}

pub struct GpuModel {
    pub cfg: Ling32Config,
    pub rank: Rank,
    pub dev: Arc<CudaDevice>,
    pub k: &'static Ling32Kernels,
    pub w: ModelWeights,
    pub tp: Option<TpRank>,
    pub kv_mode: KvMode,
    pub kv_parallel: KvParallelMode,
    pub helix_active: bool,
    pub sparse_kv_mode: SparseKvMode,
    pub hydragen_attn: bool,
    pub mtp_enabled: bool,
}

#[inline]
fn mla_splits_bucket(max_kv: usize) -> usize {
    if max_kv <= 2048 {
        MLA_SPLITS
    } else if max_kv <= 8192 {
        24
    } else if max_kv <= 32_768 {
        48
    } else {
        MLA_MAX_SPLITS
    }
}

/// Wave-optimal Split-K factor for 64-query shared-KV MLA prefill (`ling32_mla_prefill_tc64`) targeting GB10's 48 SMs:
/// - Short prompts (`n_splits_hint <= 8`, i.e. `eff_kv <= 2048`): `1` split (zero split-K merge overhead).
/// - Medium/long prompts (`eff_kv > 2048`): selects the smallest `sp <= max_sp` (capped at 12) that saturates
///   all 48 SMs and eliminates partial tail waves (e.g. `M=1024, nh=4` -> `64` tiles -> `sp=3` = `192 = 4*48` CTAs;
///   `M=256, nh=4` -> `16` tiles -> `sp=3` = `48 = 1*48` CTAs; `M=128, nh=4` -> `8` tiles -> `sp=6` = `48` CTAs).
#[inline]
pub(crate) fn mla_prefill_splits(n_q_tiles: usize, n_splits_hint: usize, max_sp: usize) -> usize {
    let cap = max_sp.clamp(1, 12);
    if n_splits_hint <= MLA_SPLITS || cap <= 1 || n_q_tiles == 0 {
        return 1;
    }
    let mut best_sp = 1usize;
    let mut best_cost = (n_q_tiles.div_ceil(48)) as f32;
    for sp in 2..=cap {
        let total_ctas = n_q_tiles * sp;
        let cost = (total_ctas.div_ceil(48)) as f32 / (sp as f32);
        // Always fill up to 48 SMs (1 full wave); beyond 1 wave require >=10% wave-efficiency gain.
        let thresh = if total_ctas <= 48 { 0.995 } else { 0.90 };
        if cost < best_cost * thresh {
            best_cost = cost;
            best_sp = sp;
        }
    }
    best_sp
}

impl GpuModel {
    pub fn load_rank(dir: &Path, dev: &Arc<CudaDevice>, rank: Option<Rank>) -> Result<Self> {
        let k = Ling32Kernels::global(dev)?;
        let cfg_probe = Ling32Config::load(dir)?;
        let r = rank.unwrap_or_else(|| Rank::solo(&cfg_probe));
        let (cfg, w) = ModelWeights::load_rank(dir, dev, r)?;
        let mtp_enabled = w.mtp.is_some();
        Ok(Self {
            cfg,
            rank: r,
            dev: dev.clone(),
            k,
            w,
            tp: None,
            kv_mode: KvMode::Bf16,
            kv_parallel: KvParallelMode::Auto,
            helix_active: false,
            sparse_kv_mode: SparseKvMode::Auto(1024),
            hydragen_attn: true,
            mtp_enabled,
        })
    }

    /// Resolve whether C46-MLA Helix 16-token striped KV sharding is active for this boot (`max_seq_len`).
    /// Must be called after `tp`, `kv_parallel`, and `kv_mode` are configured and before `new_work` / `new_lane`.
    pub fn resolve_helix(&mut self, max_seq_len: usize) {
        let ready = self.rank.world >= 2 && self.tp.as_ref().is_some_and(|tp| tp.x.a2a_ready());
        self.helix_active = match self.kv_parallel {
            KvParallelMode::Heads => false,
            KvParallelMode::Helix => ready,
            KvParallelMode::Auto => ready && max_seq_len >= HELIX_AUTO_MIN_CTX,
        };
    }

    #[inline]
    pub fn helix_on(&self) -> bool {
        self.helix_active && self.rank.world >= 2 && self.tp.is_some()
    }

    pub fn new_lane(&self, max_seq_len: usize) -> Result<Lane> {
        let n_kda = self.cfg.num_kda_layers();
        let n_mla = self.cfg.num_mla_layers();
        let nh = self.rank.nh;
        let mla_kv_cap = if self.helix_on() {
            helix_local_cap(max_seq_len, self.rank.world)
        } else {
            max_seq_len
        };
        let kda_state = self.dev.alloc_zeros::<f32>(n_kda * nh * HEAD_DIM * HEAD_DIM)?;
        let kda_conv = self.dev.alloc_zeros::<f32>(n_kda * 3 * nh * HEAD_DIM * 3)?;
        let (mla_kv, mtp_kv, mla_kv_u8, mla_kv_scale, mla_kv_base, mla_kv_nv4_meta, mtp_kv_u8, mtp_kv_scale, mtp_kv_base, mtp_kv_nv4_meta) =
            match self.kv_mode {
                KvMode::Bf16 => (
                    Some(self.dev.alloc_zeros::<u16>(n_mla * mla_kv_cap * 576)?),
                    Some(self.dev.alloc_zeros::<u16>(max_seq_len * 576)?),
                    None, None, None, None, None, None, None, None,
                ),
                KvMode::Fp8 => (
                    None, None,
                    Some(self.dev.alloc_zeros::<u8>(n_mla * mla_kv_cap * 576)?),
                    Some(self.dev.alloc_zeros::<f32>(n_mla * mla_kv_cap)?),
                    None, None,
                    Some(self.dev.alloc_zeros::<u8>(max_seq_len * 576)?),
                    Some(self.dev.alloc_zeros::<f32>(max_seq_len)?),
                    None, None,
                ),
                KvMode::Bf12 => (
                    None, None,
                    Some(self.dev.alloc_zeros::<u8>(n_mla * mla_kv_cap * 864)?),
                    None,
                    Some(self.dev.alloc_zeros::<u16>(n_mla * mla_kv_cap)?),
                    None,
                    Some(self.dev.alloc_zeros::<u8>(max_seq_len * 864)?),
                    None,
                    Some(self.dev.alloc_zeros::<u16>(max_seq_len)?),
                    None,
                ),
                KvMode::Nvfp4 => (
                    None, None,
                    Some(self.dev.alloc_zeros::<u8>(n_mla * mla_kv_cap * 384)?),
                    None, None,
                    Some(self.dev.alloc_zeros::<u64>(n_mla * mla_kv_cap)?),
                    Some(self.dev.alloc_zeros::<u8>(max_seq_len * 384)?),
                    None, None,
                    Some(self.dev.alloc_zeros::<u64>(max_seq_len)?),
                ),
            };
        let last_hidden = self.dev.alloc_zeros::<u16>(self.cfg.hidden_size)?;
        let lane = Lane {
            pos: 0,
            max_seq_len,
            mla_kv_cap,
            mrope_delta: 0,
            kv_mode: self.kv_mode,
            kda_state,
            kda_conv,
            mla_kv,
            mtp_kv,
            mla_kv_u8,
            mla_kv_scale,
            mla_kv_base,
            mla_kv_nv4_meta,
            mtp_kv_u8,
            mtp_kv_scale,
            mtp_kv_base,
            mtp_kv_nv4_meta,
            last_hidden,
            last_pos_3d: [0, 0, 0],
            dds_cal: Ling32DdsCal::default(),
        };
        let mut lane = lane;
        self.reset_lane(&mut lane)?;
        Ok(lane)
    }

    /// Explicit memset + sync (AGENTS §2.2: `alloc_zeros` does not guarantee synchronous zeroing).
    pub fn reset_lane(&self, lane: &mut Lane) -> Result<()> {
        lane.dds_cal.reset();
        self.k.memset_zero_async(dp(&lane.kda_state), lane.kda_state.len() * 4)?;
        self.k.memset_zero_async(dp(&lane.kda_conv), lane.kda_conv.len() * 4)?;
        self.k.memset_zero_async(dp(&lane.last_hidden), lane.last_hidden.len() * 2)?;
        self.k.sync()
    }

    pub fn new_work(&self, _max_seq_len: usize) -> Result<Work> {
        let d = self.cfg.hidden_size;
        let nh = self.rank.nh;
        let h_all = self.cfg.num_attention_heads;
        let kda_c = nh * HEAD_DIM;
        let n_kda = self.cfg.num_kda_layers();
        let n_mla = self.cfg.num_mla_layers();
        let dense_in = self.rank.dense_inner();
        let moe_in = self.rank.moe_inner().max(self.cfg.moe_intermediate_size);
        let max_pairs = (MAX_CHUNK * self.cfg.num_experts_per_tok).max(MAX_VERIFY * self.cfg.num_experts_per_tok * MAX_VERIFY);
        // Reserve K up to `2 * d` so full-chunk Layer-42 MTP `eh_proj_mx8` runs native SM121a W8A8 FP8 GEMM!
        let max_mx8_k = (2 * d).max(kda_c).max(dense_in).max(moe_in);
        let max_nv4_c = (MAX_CHUNK * (d / 2)).max(max_pairs * (moe_in / 2));
        let max_nv4_s = (MAX_CHUNK * (d / 16)).max(max_pairs * (moe_in / 16));
        let max_nv4_rows = MAX_CHUNK.max(max_pairs);
        let helix = self.helix_on();
        let attn_nh = if helix { h_all } else { nh };
        let mla_part_slots = if attn_nh <= 8 {
            (MAX_VERIFY * attn_nh * MLA_MAX_SPLITS).max(MAX_CHUNK * attn_nh * 3)
        } else {
            (MAX_VERIFY * attn_nh * 48)
                .max(8 * attn_nh * MLA_MAX_SPLITS)
                .max(MAX_CHUNK * attn_nh)
        };
        let (helix_q_bf16, helix_a2a_src, helix_a2a_dst) = if helix {
            let w = self.rank.world;
            let h_max = h_all.div_ceil(w);
            (
                Some(self.dev.alloc_zeros::<u16>(h_all * MAX_CHUNK * 576)?),
                Some(self.dev.alloc_zeros::<f32>(w * MAX_CHUNK * h_max * 516)?),
                Some(self.dev.alloc_zeros::<f32>(w * MAX_CHUNK * h_max * 516)?),
            )
        } else {
            (None, None, None)
        };
        let ws = Work {
            ids: self.dev.alloc_zeros::<u32>(MAX_CHUNK)?,
            pos_3d: self.dev.alloc_zeros::<i32>(MAX_CHUNK * 3)?,
            cache_pos: self.dev.alloc_zeros::<i32>(MAX_CHUNK)?,
            seq_lens: self.dev.alloc_zeros::<i32>(MAX_CHUNK)?,
            prefix_seq_lens: self.dev.alloc_zeros::<i32>(MAX_VERIFY)?,
            h: self.dev.alloc_zeros::<u16>(MAX_CHUNK * d)?,
            norm_bf16: self.dev.alloc_zeros::<u16>(MAX_CHUNK * d)?,
            norm_f16: self.dev.alloc_zeros::<u16>(MAX_CHUNK * d)?,
            red_f32: self.dev.alloc_zeros::<f32>(MAX_CHUNK * d)?,

            act_mx8_c: self.dev.alloc_zeros::<u8>(MAX_CHUNK * max_mx8_k)?,
            act_mx8_s: self.dev.alloc_zeros::<u8>(MAX_CHUNK * (max_mx8_k / 32))?,
            act_nv4_c: self.dev.alloc_zeros::<u8>(max_nv4_c)?,
            act_nv4_s: self.dev.alloc_zeros::<u8>(max_nv4_s)?,
            act_nv4_gs: self.dev.alloc_zeros::<f32>(max_nv4_rows)?,

            kda_q: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_k: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_v: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_q_c: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_k_c: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_v_c: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_f: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_g_out: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_b: self.dev.alloc_zeros::<u16>(MAX_CHUNK * nh)?,
            kda_g_log: self.dev.alloc_zeros::<f32>(MAX_CHUNK * kda_c)?,
            kda_beta: self.dev.alloc_zeros::<f32>(MAX_CHUNK * nh)?,
            kda_o_f32: self.dev.alloc_zeros::<f32>(MAX_CHUNK * kda_c)?,
            kda_o_f16: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            kda_qn: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 128)?,
            kda_kn: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 128)?,
            kda_gc: self.dev.alloc_zeros::<f32>(MAX_CHUNKS * nh * 64 * 128)?,
            kda_qd: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 128)?,
            kda_kd: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 128)?,
            kda_ke: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 128 * 64)?,
            kda_gl: self.dev.alloc_zeros::<f32>(MAX_CHUNKS * nh * 128)?,
            kda_t_mat: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 64)?,
            kda_qk_mat: self.dev.alloc_zeros::<u16>(MAX_CHUNKS * nh * 64 * 64)?,
            kda_mid_states: self.dev.alloc_zeros::<f32>(n_kda * MAX_VERIFY * nh * HEAD_DIM * HEAD_DIM)?,
            kda_conv_mid: self.dev.alloc_zeros::<f32>(n_kda * MAX_VERIFY * 3 * kda_c * 3)?,
            copypf_init_state: self.dev.alloc_zeros::<f32>(n_kda * nh * HEAD_DIM * HEAD_DIM)?,
            copypf_init_conv: self.dev.alloc_zeros::<f32>(n_kda * 3 * kda_c * 3)?,

            mla_q: self.dev.alloc_zeros::<u16>(MAX_CHUNK * nh * self.cfg.qk_head_dim())?,
            mla_kv_a: self.dev.alloc_zeros::<u16>(MAX_CHUNK * 576)?,
            mla_q_abs: self.dev.alloc_zeros::<f32>(MAX_CHUNK * nh * 576)?,
            mla_g_head: self.dev.alloc_zeros::<u16>(MAX_CHUNK * nh)?,
            mla_part_o: self.dev.alloc_zeros::<f32>(mla_part_slots * 512)?,
            mla_part_ml: self.dev.alloc_zeros::<f32>(mla_part_slots * 2)?,
            mla_part_slots,
            mla_o_f16: self.dev.alloc_zeros::<u16>(MAX_CHUNK * kda_c)?,
            helix_q_bf16,
            helix_a2a_src,
            helix_a2a_dst,

            batch_kda_conv_ptrs: self.dev.alloc_zeros::<u64>(n_kda * MAX_VERIFY)?,
            batch_kda_state_ptrs: self.dev.alloc_zeros::<u64>(n_kda * MAX_VERIFY)?,
            batch_mla_kv_ptrs: self.dev.alloc_zeros::<u64>(n_mla * MAX_VERIFY)?,
            batch_mla_scale_ptrs: self.dev.alloc_zeros::<u64>(n_mla * MAX_VERIFY)?,
            batch_row_lane: self.dev.alloc_zeros::<i32>(MAX_VERIFY)?,
            batch_r0: self.dev.alloc_zeros::<i32>(MAX_VERIFY)?,
            batch_cnt: self.dev.alloc_zeros::<i32>(MAX_VERIFY)?,

            dense_din: self.dev.alloc_zeros::<u16>(MAX_CHUNK * dense_in)?,
            shared_din: self.dev.alloc_zeros::<u16>(MAX_CHUNK * moe_in)?,
            shared_f32: self.dev.alloc_zeros::<f32>(MAX_CHUNK * d)?,
            router_logits: self.dev.alloc_zeros::<f32>(MAX_CHUNK * self.cfg.num_experts)?,
            topk_idx: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            topk_w: self.dev.alloc_zeros::<f32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            idxmap: self.dev.alloc_zeros::<i32>(MAX_VERIFY * self.cfg.num_experts_per_tok)?,
            tok_slot: self.dev.alloc_zeros::<i32>(MAX_VERIFY * self.cfg.num_experts_per_tok)?,
            esel: self.dev.alloc_zeros::<i32>(1)?,
            moe_din: self.dev.alloc_zeros::<u16>(max_pairs * moe_in)?,
            moe_yf: self.dev.alloc_zeros::<f32>(max_pairs * d)?,
            pf_sorted_tok: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            pf_tok_pair: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            pf_poff: self.dev.alloc_zeros::<i32>(self.cfg.num_experts)?,
            pf_ecur: self.dev.alloc_zeros::<i32>(self.cfg.num_experts)?,
            pf_tile_e: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            pf_tile_off: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            pf_tile_cnt: self.dev.alloc_zeros::<i32>(MAX_CHUNK * self.cfg.num_experts_per_tok)?,
            pf_total_tiles: self.dev.alloc_zeros::<i32>(1)?,

            mtp_cat: self.dev.alloc_zeros::<u16>(MAX_VERIFY * 2 * d)?,
            mtp_cat_f16: self.dev.alloc_zeros::<u16>(MAX_VERIFY * 2 * d)?,
            mtp_h: self.dev.alloc_zeros::<u16>(MAX_VERIFY * d)?,
            mtp_next_h: self.dev.alloc_zeros::<u16>(d)?,
            mtp_meta: self.dev.alloc_zeros::<u32>(16)?,
            mtp_draft_ids: self.dev.alloc_zeros::<u32>(MAX_MTP_STEPS)?,
            mtp_draft_confs: self.dev.alloc_zeros::<f32>(MAX_MTP_STEPS)?,
            mtp_pair_dev: self.dev.alloc_zeros::<u32>(MAX_MTP_STEPS * 2)?,
            mtp_vp_ag: self.dev.alloc_zeros::<u32>(self.rank.world.max(1) * 8)?,
            logits: self.dev.alloc_zeros::<f32>(MAX_VERIFY * self.rank.vn)?,
            lazy_cand_ids: self.dev.alloc_zeros::<i32>(MAX_VERIFY * LAZY_MAX_CAND)?,
            lazy_cand_cnt: self.dev.alloc_zeros::<i32>(MAX_VERIFY)?,
            vp_val: self.dev.alloc_zeros::<f32>(MAX_VERIFY)?,
            vp_id: self.dev.alloc_zeros::<u32>(MAX_VERIFY)?,
            vp_tk_val: self.dev.alloc_zeros::<f32>(MAX_VERIFY * 64)?,
            vp_tk_id: self.dev.alloc_zeros::<u32>(MAX_VERIFY * 64)?,
            vp_ag: self.dev.alloc_zeros::<u32>(self.rank.world.max(1) * (((MAX_VERIFY * 2 + 1) + 3) & !3))?,
            vp_tk_ag: self.dev.alloc_zeros::<u32>(self.rank.world.max(1) * MAX_VERIFY * 128)?,
            vp_out_ids: self.dev.alloc_zeros::<u32>(MAX_VERIFY + 1)?,
            last_m: 0,
            last_lazy: false,
            graphs: Ling32Graphs::default(),
            pf_pacer: PrefillPacer::new(&self.dev)?,
        };
        if crate::l2_pin::init_persisting_l2(&self.dev) > 0 {
            let _ = crate::l2_pin::pin_stream_window(
                self.k.stream.get(),
                dp(&ws.h),
                crate::l2_pin::target_bytes(),
                1.0,
            );
        }
        Ok(ws)
    }

    /// Wait for the previous prefill chunk's half-way event (`ev_mid`, after Layer 20) via hybrid
    /// sleep-then-poll (`host_wait::event_wait`). Keeps the GPU 100% saturated back-to-back across
    /// chunks with zero inter-chunk bubble while keeping `ling32-gpu-work` at ~1% CPU instead of
    /// overflowing the CUDA stream queue into `CU_CTX_SCHED_SPIN`.
    pub fn wait_prefill_pace(&self, ws: &mut Work) -> Result<()> {
        ws.pf_pacer.wait_mid()
    }

    fn all_reduce_if_tp(&self, ptr: u64, n_floats: usize) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.x.all_reduce_f32(&self.dev, ptr, n_floats)?;
        }
        Ok(())
    }

    /// Wave 7 (C31): Consumer-fused Velo-Fabric Collect + `ling32_res_add_rmsnorm` (100% CUDA-Graph capturable).
    /// Eliminates 85 kernel launches + 85 DRAM bounces/step on TP=2..8; falls back to exact separate reduce + resnorm on TP=1 / wide frames.
    #[allow(clippy::too_many_arguments)]
    fn res_add_rmsnorm_maybe_reduce(
        &self,
        h_ptr: u64,
        red_ptr: u64,
        w_norm: u64,
        y_bf16: u64,
        y_f16: u64,
        m: usize,
        need_reduce: bool,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        if need_reduce {
            if let Some(tp) = &self.tp {
                if tp.x.all_reduce_resnorm_f32(&self.dev, h_ptr, red_ptr, w_norm, y_bf16, y_f16, m, d, self.cfg.rms_norm_eps)? {
                    return Ok(());
                }
            }
            self.all_reduce_if_tp(red_ptr, m * d)?;
        }
        let mut ar = KArgs::new();
        ar.v(h_ptr).v(red_ptr).v(w_norm).v(y_bf16).v(y_f16)
            .v(m as i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_res_add_rmsnorm", (m as u32, 1, 1), (256, 1, 1), 0, &mut ar)
    }

    #[inline]
    fn quant_mx8(&self, ws: &Work, src_f16: u64, m: usize, k: usize) -> Result<(u64, u64)> {
        if m >= 32 && k % 64 == 0 {
            let k32 = k / 32;
            let mut aq = KArgs::new();
            aq.v(src_f16).v(dp(&ws.act_mx8_c)).v(dp(&ws.act_mx8_s)).v(m as i32).v(k as i32);
            self.k.launch("ling32_act_quant_mx8", (m as u32, k32.div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut aq)?;
            Ok((dp(&ws.act_mx8_c), dp(&ws.act_mx8_s)))
        } else {
            Ok((0, 0))
        }
    }

    #[inline]
    fn quant_nv4(&self, ws: &Work, src_f16: u64, rows: usize, k: usize) -> Result<()> {
        let mut aq = KArgs::new();
        aq.v(src_f16).v(dp(&ws.act_nv4_c)).v(dp(&ws.act_nv4_s)).v(dp(&ws.act_nv4_gs)).v(rows as i32).v(k as i32);
        self.k.launch("ling32_act_quant_nv4", (rows as u32, 1, 1), (256, 1, 1), 0, &mut aq)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla(
        &self,
        ws: &Work,
        mla: &MlaWeights,
        kv_cache_ptr: u64,
        kv_scale_ptr: u64,
        m: usize,
        n_splits: usize,
        use_tc_prefill: bool,
        xc: u64,
        xs: u64,
        skip_reduce: bool,
        sparse_recent: usize,
        allow_helix: bool,
    ) -> Result<()> {
        let nh = self.rank.nh;
        let kda_c = nh * HEAD_DIM;
        let use_helix = allow_helix && self.helix_on() && sparse_recent == 0;
        let world = self.rank.world;
        let (kv_rank, kv_world) = if use_helix { (self.rank.rank as i32, world as i32) } else { (0i32, 1i32) };

        // 1. Q & KV_a (+ optional head gate) projections — W8A8 on prefill, exact W8A16 on decode/verify
        mla.q_proj.gemm_w8a8(self.k, xc, xs, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_q), 0, 0, m, 0)?;
        mla.kv_a_proj.gemm_w8a8(self.k, xc, xs, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_kv_a), 0, 0, m, 0)?;
        if let Some(gp) = &mla.g_proj {
            gp.gemm_w8a8(self.k, xc, xs, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_g_head), 0, 0, m, 0)?;
        }

        // 2. M-RoPE + c_kv RMSNorm + compressed KV write (BF16/FP8/BF12/NVFP4 + 16-token striped Helix!)
        let mut a_prep = KArgs::new();
        a_prep
            .v(dp(&ws.mla_q))
            .v(dp(&ws.mla_kv_a))
            .v(dp(&mla.kv_a_norm))
            .v(kv_cache_ptr)
            .v(kv_scale_ptr)
            .v(dp(&ws.cache_pos))
            .v(dp(&ws.pos_3d))
            .v(m as i32)
            .v(nh as i32)
            .v(self.cfg.rms_norm_eps)
            .v(self.cfg.rope_theta as f32)
            .v(i32::from(self.cfg.rope_interleave))
            .v(self.kv_mode.as_i32())
            .v(kv_rank)
            .v(kv_world);
        self.k.launch("ling32_mla_prep_kv_v2", (m as u32, 1, 1), (512, 1, 1), 0, &mut a_prep)?;

        // 3. Absorb q_nope via W_uk:
        //    - Standard Heads: F32 `[M, nh, 576]`
        //    - C46-MLA Helix: BF16 head-major `[H_ALL, M, 576]` + 1-RTT AllGather across ranks (0 transpose!)
        let h_all = self.cfg.num_attention_heads;
        let (attn_q_ptr, attn_nh, q_bf16_hm) = if use_helix {
            let hq_ptr = dp(ws.helix_q_bf16.as_ref().expect("helix_q_bf16"));
            let mut a_abs = KArgs::new();
            a_abs.v(dp(&ws.mla_q)).v(dp(&mla.w_uk)).v(hq_ptr)
                .v(m as i32).v(nh as i32).v(self.rank.h0 as i32);
            self.k.launch("ling32_mla_absorb_q_bf16_hm", (nh as u32, m as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
            let row_bytes = m * 576 * 2;
            let spans: Vec<(usize, usize)> = (0..world).map(|r| {
                let (h0, h1) = crate::ling32::tp::shard::split_balanced(h_all, world, r);
                (h0 * row_bytes, (h1 - h0) * row_bytes)
            }).collect();
            self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, hq_ptr, &spans)?;
            (hq_ptr, h_all, 1i32)
        } else {
            let mut a_abs = KArgs::new();
            a_abs.v(dp(&ws.mla_q)).v(dp(&mla.w_uk)).v(dp(&ws.mla_q_abs)).v(m as i32).v(nh as i32);
            self.k.launch("ling32_mla_absorb_q", (nh as u32, m as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
            (dp(&ws.mla_q_abs), nh, 0i32)
        };

        // 4. Causal attention over compressed latent KV (3-tier cp.async.cg + 4-way dual-accum MMA dispatch):
        //    - `n_q > 32 && sparse == 0` (prefill `m >= 32` OR Helix verify `M >= 2`!):
        //        * `tc48_v2` (48 Q-rows, 384 threads, cp.async overlapped RawBuf + token-major L2 swizzle — fastest on BF12/FP8/NVFP4 & verify!)
        //        * `tc32_v2_bf16` for BF16 prefill `m >= 32` (8.4% faster than tc48 on double-buffered BF16!)
        //    - `17 <= n_q <= 32` (TP8 verify M=5..8 OR Helix M=1 OR TP1 M=1): 32-query `tc32_v2` (1 single KV read!)
        //    - `n_q <= 16` (TP8 decode M=1..4): 16-query `tc16_v2` (2 CTAs/SM for fp8/nvfp4!)
        let scale = (self.cfg.qk_head_dim() as f32).sqrt().recip();
        let n_q_total = m * attn_nh;
        let max_sp_cap = (ws.mla_part_slots / n_q_total).max(1);
        let merge_splits = if sparse_recent == 0 && (use_tc_prefill && m >= 32 || n_q_total > 32) {
            let (kname, smem, qg_rows, blk_threads) = if self.kv_mode == KvMode::Bf16 && m >= 32 {
                let (kn, sm) = self.kv_mode.tc32_kernel();
                (kn, sm, 32usize, 256u32)
            } else {
                let (kn, sm) = self.kv_mode.tc48_kernel();
                (kn, sm, 48usize, 384u32)
            };
            let n_qtiles = n_q_total.div_ceil(qg_rows);
            let max_sp = if m >= 32 {
                max_sp_cap.clamp(1, 12)
            } else {
                // For verify (e.g. Helix M=5 -> n_qtiles=4), fill 48-96 CTAs with zero tail waves!
                max_sp_cap.clamp(1, 32)
            };
            let pf_splits = if m >= 32 {
                mla_prefill_splits(n_qtiles, n_splits, max_sp)
            } else {
                // Wave-aligned split count targeting 48 or 96 CTAs on 48 SMs
                let target_ctas = if n_splits >= 48 { 96usize } else { 48usize };
                (target_ctas / n_qtiles).clamp(1, n_splits.min(max_sp))
            };
            let mut atc = KArgs::new();
            atc.v(attn_q_ptr)
                .v(kv_cache_ptr)
                .v(kv_scale_ptr)
                .v(dp(&ws.seq_lens))
                .v(dp(&ws.mla_part_o))
                .v(dp(&ws.mla_part_ml))
                .v(m as i32)
                .v(attn_nh as i32)
                .v(pf_splits as i32)
                .v(scale)
                .v(0i32)
                .v(0i32)
                .v(q_bf16_hm)
                .v(0i32)
                .v(kv_rank)
                .v(kv_world);
            self.k.launch(kname, (n_qtiles as u32, pf_splits as u32, 1), (blk_threads, 1, 1), smem, &mut atc)?;
            pf_splits
        } else {
            let sp = n_splits.min(max_sp_cap).min(MLA_MAX_SPLITS);
            let use_tc32 = n_q_total > 16;
            let (kname, smem, qg_rows, blk_threads) = if use_tc32 {
                let (kn, sm) = self.kv_mode.tc32_kernel();
                (kn, sm, 32usize, 256u32)
            } else {
                let (kn, sm) = self.kv_mode.tc16_kernel();
                (kn, sm, 16usize, 128u32)
            };
            let n_qtiles = n_q_total.div_ceil(qg_rows) as u32;
            let mut a_sp = KArgs::new();
            a_sp.v(attn_q_ptr)
                .v(kv_cache_ptr)
                .v(kv_scale_ptr)
                .v(dp(&ws.seq_lens))
                .v(dp(&ws.mla_part_o))
                .v(dp(&ws.mla_part_ml))
                .v(m as i32)
                .v(attn_nh as i32)
                .v(sp as i32)
                .v(scale)
                .v(0i32)
                .v(sparse_recent as i32)
                .v(q_bf16_hm)
                .v(0i32)
                .v(kv_rank)
                .v(kv_world);
            self.k.launch(kname, (n_qtiles, sp as u32, 1), (blk_threads, 1, 1), smem, &mut a_sp)?;
            sp
        };

        // 5. Merge + W_uv V-projection + head-wise sigmoid gate -> F16 [M, nh*128]
        let g_ptr = if mla.g_proj.is_some() { dp(&ws.mla_g_head) } else { 0u64 };
        if use_helix {
            let h_max = h_all.div_ceil(world);
            let a2a_src = dp(ws.helix_a2a_src.as_ref().expect("helix_a2a_src"));
            let a2a_dst = dp(ws.helix_a2a_dst.as_ref().expect("helix_a2a_dst"));
            let mut apack = KArgs::new();
            apack.v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml)).v(a2a_src)
                .v(m as i32).v(h_all as i32).v(merge_splits as i32).v(world as i32).v(h_max as i32);
            self.k.launch("ling32_mla_helix_pack_oml", (h_all as u32, m as u32, 1), (256, 1, 1), 0, &mut apack)?;
            let slice_bytes = m * h_max * 516 * 4;
            self.tp.as_ref().unwrap().x.all_to_all(&self.dev, a2a_src, a2a_dst, slice_bytes)?;
            let mut a_mg = KArgs::new();
            a_mg.v(a2a_dst).v(dp(&mla.w_uv)).v(g_ptr)
                .v(dp(&ws.mla_o_f16)).v(0u64)
                .v(m as i32).v(nh as i32).v(world as i32).v(h_max as i32);
            self.k.launch("ling32_mla_helix_merge_uv_gate", (nh as u32, 16, m as u32), (256, 1, 1), 0, &mut a_mg)?;
        } else {
            let mut a_mg = KArgs::new();
            a_mg.v(dp(&ws.mla_part_o))
                .v(dp(&ws.mla_part_ml))
                .v(dp(&mla.w_uv))
                .v(g_ptr)
                .v(dp(&ws.mla_o_f16))
                .v(0u64)
                .v(m as i32)
                .v(nh as i32)
                .v(merge_splits as i32);
            self.k.launch("ling32_mla_merge_uv_gate", (nh as u32, 16, m as u32), (256, 1, 1), 0, &mut a_mg)?;
        }

        // 6. Output dense projection -> red_f32[M, D] -> TP AllReduce (unless SP reduce-scatter handles it)
        let (oxc, oxs) = if xc != 0 { self.quant_mx8(ws, dp(&ws.mla_o_f16), m, kda_c)? } else { (0, 0) };
        mla.dense.gemm_w8a8(self.k, oxc, oxs, dp(&ws.mla_o_f16), 0, 0, dp(&ws.red_f32), 0, m, 1)?;
        if !skip_reduce {
            self.all_reduce_if_tp(dp(&ws.red_f32), m * self.cfg.hidden_size)?;
        }
        Ok(())
    }

    fn run_mlp(&self, ws: &mut Work, mlp: &MlpWeights, m: usize, xc: u64, xs: u64, skip_reduce: bool) -> Result<()> {
        let d = self.cfg.hidden_size;
        match mlp {
            MlpWeights::Dense { gu, down, swiglu_limit } => {
                gu.forward_w8a8(self.k, xc, xs, dp(&ws.norm_f16), dp(&ws.dense_din), m, *swiglu_limit)?;
                let (dxc, dxs) = if xc != 0 { self.quant_mx8(ws, dp(&ws.dense_din), m, self.rank.dense_inner())? } else { (0, 0) };
                down.gemm_w8a8(self.k, dxc, dxs, dp(&ws.dense_din), 0, 0, dp(&ws.red_f32), 0, m, 1)?;
                if !skip_reduce {
                    self.all_reduce_if_tp(dp(&ws.red_f32), m * d)?;
                }
                Ok(())
            }
            MlpWeights::Moe { router_w, expert_bias, routed, shared, expert_limit, shared_limit } => {
                let e_cnt = self.cfg.num_experts;
                let top_k = self.cfg.num_experts_per_tok;
                // 1. Router logits: BF16 Tensor-Core BM64 on prefill (M >= 16); balanced 2-warp CTA on decode
                let mut ar = KArgs::new();
                ar.v(dp(&ws.norm_bf16)).v(dp(router_w)).v(dp(&ws.router_logits))
                    .v(m as i32).v(d as i32).v(e_cnt as i32);
                if m >= 16 && d % 64 == 0 && e_cnt % 16 == 0 {
                    self.k.launch("ling32_router_logits_tc_pf", (m.div_ceil(64) as u32, e_cnt.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut ar)?;
                } else {
                    self.k.launch("ling32_router_logits", (e_cnt.div_ceil(2) as u32, m.div_ceil(8) as u32, 1), (64, 1, 1), 0, &mut ar)?;
                }

                let mut at = KArgs::new();
                at.v(dp(&ws.router_logits)).v(dp(expert_bias)).v(dp(&ws.topk_idx)).v(dp(&ws.topk_w))
                    .v(m as i32).v(e_cnt as i32).v(self.cfg.n_group as i32)
                    .v(self.cfg.topk_group as i32).v(top_k as i32).v(self.cfg.routed_scaling_factor);
                self.k.launch("ling32_router_topk_group", (m as u32, 1, 1), (256, 1, 1), 0, &mut at)?;

                // 2. Shared expert (if owned by this rank) -> shared_f32[M, D]
                let sh_ptr = if let Some((s_gu, s_dn)) = shared {
                    s_gu.forward_w8a8(self.k, xc, xs, dp(&ws.norm_f16), dp(&ws.shared_din), m, *shared_limit)?;
                    let (_, s_k) = s_dn.dims();
                    let (sxc, sxs) = if xc != 0 { self.quant_mx8(ws, dp(&ws.shared_din), m, s_k)? } else { (0, 0) };
                    s_dn.gemm_w8a8(self.k, sxc, sxs, dp(&ws.shared_din), 0, 0, dp(&ws.shared_f32), 0, m, 1)?;
                    dp(&ws.shared_f32)
                } else {
                    0u64
                };

                // 3. Routed experts: M <= MAX_VERIFY uses batch-invariant union-of-experts decode/verify path;
                //    wide prefill M > MAX_VERIFY uses GPU tile planner + native SM121a W4A4 NVFP4!
                if m <= MAX_VERIFY {
                    let mut au = KArgs::new();
                    au.v(dp(&ws.topk_idx)).v(dp(&ws.idxmap)).v(dp(&ws.tok_slot)).v(dp(&ws.esel))
                        .v(m as i32).v(top_k as i32);
                    self.k.launch("ling32_moe_build_union", (1, 1, 1), (256, 1, 1), 0, &mut au)?;
                    let emax = (m * top_k).min(e_cnt) as u32;
                    let mz = m.div_ceil(16) as u32;
                    match routed {
                        RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, ni, k } => {
                            let mut ag = KArgs::new();
                            ag.v(dp(w13)).v(dp(s13)).v(dp(gs13)).v(dp(&ws.norm_f16)).v(dp(&ws.moe_din))
                                .v(dp(&ws.idxmap)).v(dp(&ws.esel))
                                .v(m as i32).v(*k as i32).v((2 * *ni) as i32).v(*expert_limit);
                            if 2 * *ni <= 512 {
                                self.k.launch("ling32_nv4_moe_gu_dec_w1", ((2 * *ni).div_ceil(16) as u32, emax, mz), (32, 1, 1), 0, &mut ag)?;
                            } else {
                                self.k.launch("ling32_nv4_moe_gu_dec", ((2 * *ni).div_ceil(64) as u32, emax, mz), (128, 1, 1), 0, &mut ag)?;
                            }
                            let mut ad = KArgs::new();
                            ad.v(dp(w2)).v(dp(s2)).v(dp(gs2)).v(dp(&ws.moe_din)).v(dp(&ws.moe_yf))
                                .v(dp(&ws.idxmap)).v(dp(&ws.esel))
                                .v(m as i32).v(*ni as i32).v(d as i32);
                            self.k.launch("ling32_nv4_moe_dn_dec", (d.div_ceil(64) as u32, emax, mz), (128, 1, 1), 0, &mut ad)?;
                        }
                        RoutedExpertsWeight::Fp8B128Ep { w13, sg, su, w2, s2, e0, e1, ni, k } => {
                            let mut ag = KArgs::new();
                            ag.v(dp(w13)).v(dp(sg)).v(dp(su)).v(dp(&ws.norm_f16)).v(dp(&ws.moe_din))
                                .v(dp(&ws.idxmap)).v(dp(&ws.esel))
                                .v(*e0 as i32).v(*e1 as i32).v(m as i32).v(*k as i32).v(*ni as i32).v(*expert_limit);
                            self.k.launch("ling32_fp8_b128_moe_gu_dec", ((2 * *ni).div_ceil(64) as u32, emax, mz), (128, 1, 1), 0, &mut ag)?;
                            let mut ad = KArgs::new();
                            ad.v(dp(w2)).v(dp(s2)).v(dp(&ws.moe_din)).v(dp(&ws.moe_yf))
                                .v(dp(&ws.idxmap)).v(dp(&ws.esel))
                                .v(*e0 as i32).v(*e1 as i32).v(m as i32).v(*ni as i32).v(d as i32);
                            self.k.launch("ling32_fp8_b128_moe_dn_dec", (d.div_ceil(64) as u32, emax, mz), (128, 1, 1), 0, &mut ad)?;
                        }
                    }
                    let mut ac = KArgs::new();
                    ac.v(dp(&ws.moe_yf)).v(dp(&ws.tok_slot)).v(dp(&ws.topk_w)).v(sh_ptr).v(dp(&ws.red_f32))
                        .v(m as i32).v(top_k as i32).v(d as i32);
                    let comb_x = if d % 4 == 0 { (d / 4).div_ceil(128) } else { d.div_ceil(128) } as u32;
                    self.k.launch("ling32_moe_combine_dec", (comb_x, m as u32, 1), (128, 1, 1), 0, &mut ac)?;
                } else {
                    // Wide prefill: zero-host-sync GPU tile planner + scatter (0 CPU syncs across all 40 MoE layers!)
                    ensure!(e_cnt <= 512, "ling32_moe_pf_count_plan supports E <= 512, got {e_cnt}");
                    let n_pairs = m * top_k;
                    let max_tiles = (n_pairs.min(e_cnt) + n_pairs / 16).min(n_pairs);
                    let mut ap = KArgs::new();
                    ap.v(dp(&ws.topk_idx))
                        .v(dp(&ws.pf_poff))
                        .v(dp(&ws.pf_ecur))
                        .v(dp(&ws.pf_tile_e))
                        .v(dp(&ws.pf_tile_off))
                        .v(dp(&ws.pf_tile_cnt))
                        .v(dp(&ws.pf_total_tiles))
                        .v(n_pairs as i32)
                        .v(e_cnt as i32);
                    self.k.launch("ling32_moe_pf_count_plan", (1, 1, 1), (256, 1, 1), 0, &mut ap)?;

                    let mut asc = KArgs::new();
                    asc.v(dp(&ws.topk_idx))
                        .v(dp(&ws.pf_poff))
                        .v(dp(&ws.pf_ecur))
                        .v(dp(&ws.pf_sorted_tok))
                        .v(dp(&ws.pf_tok_pair))
                        .v(n_pairs as i32)
                        .v(top_k as i32)
                        .v(e_cnt as i32);
                    self.k.launch("ling32_moe_pf_scatter", (n_pairs.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut asc)?;

                    match routed {
                        RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, ni, k } => {
                            // Native SM121a W4A4 NVFP4 gate|up prefill (k = 2560, always % 64 == 0!)
                            if *k % 64 == 0 {
                                self.quant_nv4(ws, dp(&ws.norm_f16), m, *k)?;
                                let mut ag = KArgs::new();
                                ag.v(dp(w13)).v(dp(s13)).v(dp(gs13))
                                    .v(dp(&ws.act_nv4_c)).v(dp(&ws.act_nv4_s)).v(dp(&ws.act_nv4_gs))
                                    .v(dp(&ws.moe_din))
                                    .v(dp(&ws.pf_sorted_tok)).v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                    .v(dp(&ws.pf_total_tiles)).v(*k as i32).v((2 * *ni) as i32).v(*expert_limit);
                                self.k.launch("ling32_nv4_w4a4_moe_gu_pf", ((2 * *ni).div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ag)?;
                            } else {
                                let mut ag = KArgs::new();
                                ag.v(dp(w13)).v(dp(s13)).v(dp(gs13)).v(dp(&ws.norm_f16)).v(dp(&ws.moe_din))
                                    .v(dp(&ws.pf_sorted_tok)).v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                    .v(dp(&ws.pf_total_tiles)).v(*k as i32).v((2 * *ni) as i32).v(*expert_limit);
                                self.k.launch("ling32_nv4_moe_gu_pf", ((2 * *ni).div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ag)?;
                            }
                            // Native SM121a W4A4 NVFP4 down_proj prefill when ni % 64 == 0 (TP1/2/3/4/6); W4A16 fallback for NI=96 (TP8)
                            if *ni % 64 == 0 {
                                self.quant_nv4(ws, dp(&ws.moe_din), n_pairs, *ni)?;
                                let mut ad = KArgs::new();
                                ad.v(dp(w2)).v(dp(s2)).v(dp(gs2))
                                    .v(dp(&ws.act_nv4_c)).v(dp(&ws.act_nv4_s)).v(dp(&ws.act_nv4_gs))
                                    .v(dp(&ws.moe_yf))
                                    .v(dp(&ws.pf_sorted_tok)).v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                    .v(dp(&ws.pf_total_tiles)).v(*ni as i32).v(d as i32);
                                self.k.launch("ling32_nv4_w4a4_moe_dn_pf", (d.div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ad)?;
                            } else {
                                let mut ad = KArgs::new();
                                ad.v(dp(w2)).v(dp(s2)).v(dp(gs2)).v(dp(&ws.moe_din)).v(dp(&ws.moe_yf))
                                    .v(dp(&ws.pf_sorted_tok)).v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                    .v(dp(&ws.pf_total_tiles)).v(*ni as i32).v(d as i32);
                                self.k.launch("ling32_nv4_moe_dn_pf", (d.div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ad)?;
                            }
                        }
                        RoutedExpertsWeight::Fp8B128Ep { w13, sg, su, w2, s2, e0, e1, ni, k } => {
                            let mut ag = KArgs::new();
                            ag.v(dp(w13)).v(dp(sg)).v(dp(su)).v(dp(&ws.norm_f16)).v(dp(&ws.moe_din))
                                .v(dp(&ws.pf_sorted_tok)).v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                .v(*e0 as i32).v(*e1 as i32).v(dp(&ws.pf_total_tiles)).v(*k as i32).v(*ni as i32).v(*expert_limit);
                            self.k.launch("ling32_fp8_b128_moe_gu_pf", ((2 * *ni).div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ag)?;
                            let mut ad = KArgs::new();
                            ad.v(dp(w2)).v(dp(s2)).v(dp(&ws.moe_din)).v(dp(&ws.moe_yf))
                                .v(dp(&ws.pf_tile_e)).v(dp(&ws.pf_tile_off)).v(dp(&ws.pf_tile_cnt))
                                .v(*e0 as i32).v(*e1 as i32).v(dp(&ws.pf_total_tiles)).v(*ni as i32).v(d as i32);
                            self.k.launch("ling32_fp8_b128_moe_dn_pf", (d.div_ceil(64) as u32, max_tiles as u32, 1), (128, 1, 1), 0, &mut ad)?;
                        }
                    }
                    let mut ac = KArgs::new();
                    ac.v(dp(&ws.moe_yf)).v(dp(&ws.pf_tok_pair)).v(dp(&ws.topk_w)).v(sh_ptr).v(dp(&ws.red_f32))
                        .v(m as i32).v(top_k as i32).v(d as i32);
                    let comb_x = if d % 4 == 0 { (d / 4).div_ceil(128) } else { d.div_ceil(128) } as u32;
                    self.k.launch("ling32_moe_combine_pf", (comb_x, m as u32, 1), (128, 1, 1), 0, &mut ac)?;
                }

                // 4. TP AllReduce across ranks (unless SP reduce-scatter handles it)
                if !skip_reduce {
                    self.all_reduce_if_tp(dp(&ws.red_f32), m * d)?;
                }
                Ok(())
            }
        }
    }

    /// Run `model.norm` + LM head on `rows` rows starting at `src_h`.
    /// When `lazy_greedy` is true (`rows <= MAX_VERIFY`), uses Certified Lazy LM Head
    /// (MXFP8 coarse pass + mathematically certified exact BF16 candidate refinement, 2x faster, 100% bit-exact!).
    fn run_lm_head(&self, ws: &Work, src_h: u64, rows: usize, lazy_greedy: bool) -> Result<bool> {
        let d = self.cfg.hidden_size;
        if lazy_greedy && rows <= MAX_VERIFY {
            if let (Some(lm_mx8), Some(lm_err), Some(w_b32)) =
                (&self.w.lm_head_mx8, &self.w.lm_head_err, self.w.lm_head.bf16_ptr())
            {
                let mut anf = KArgs::new();
                anf.v(src_h).v(dp(&self.w.norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
                    .v(rows as i32).v(d as i32).v(self.cfg.rms_norm_eps);
                self.k.launch("ling32_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut anf)?;
                lm_mx8.gemm(self.k, dp(&ws.norm_f16), 0, 0, dp(&ws.logits), 0, rows, 1)?;
                let mut ac = KArgs::new();
                ac.v(dp(&ws.logits)).v(dp(lm_err)).v(dp(&ws.norm_bf16))
                    .v(dp(&ws.lazy_cand_ids)).v(dp(&ws.lazy_cand_cnt))
                    .v(rows as i32).v(self.rank.vn as i32).v(d as i32);
                self.k.launch("ling32_lazy_lm_cert", (rows as u32, 1, 1), (256, 1, 1), 0, &mut ac)?;
                let mut ar = KArgs::new();
                ar.v(w_b32).v(dp(&ws.norm_bf16)).v(dp(&ws.lazy_cand_ids)).v(dp(&ws.lazy_cand_cnt))
                    .v(dp(&ws.logits)).v(rows as i32).v(self.rank.vn as i32).v(d as i32);
                self.k.launch("ling32_lazy_lm_refine_b32", (LAZY_MAX_CAND as u32, rows as u32, 1), (128, 1, 1), 0, &mut ar)?;
                return Ok(true);
            }
        }
        let mut anf = KArgs::new();
        anf.v(src_h).v(dp(&self.w.norm)).v(dp(&ws.norm_bf16)).v(0u64)
            .v(rows as i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0, &mut anf)?;
        self.w.lm_head.gemm(self.k, 0, dp(&ws.norm_bf16), 0, dp(&ws.logits), 0, rows, 1)?;
        Ok(false)
    }

    /// Populate Layer-42 MTP compressed latent KV cache for `n <= MAX_VERIFY` pairs `(tok_ids[i], h_norm[i])`
    /// at `(cache_pos[i], pos_3d[i])` — ZERO Layer-42 attention/MoE/AllReduce/LM-head!
    fn mtp_feed_kv_batch(
        &self,
        ws: &Work,
        lane: &Lane,
        h_norm_ptr: u64,
        tok_ids: &[u32],
        cache_pos: &[i32],
        pos_3d: &[[i32; 3]],
    ) -> Result<()> {
        let Some(mtp) = &self.w.mtp else { return Ok(()) };
        let n = tok_ids.len();
        if n == 0 { return Ok(()); }
        ensure!(n <= MAX_VERIFY && cache_pos.len() == n && pos_3d.len() == n, "mtp_feed_kv_batch invalid n={n}");
        let d = self.cfg.hidden_size;
        let mut flat_pos = [0i32; MAX_VERIFY * 3];
        for i in 0..n {
            flat_pos[3 * i] = pos_3d[i][0];
            flat_pos[3 * i + 1] = pos_3d[i][1];
            flat_pos[3 * i + 2] = pos_3d[i][2];
        }
        self.k.htod_async(tok_ids, dp(&ws.ids))?;
        self.k.htod_async(cache_pos, dp(&ws.cache_pos))?;
        self.k.htod_async(&flat_pos[..3 * n], dp(&ws.pos_3d))?;

        let mut ae = KArgs::new();
        ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.norm_bf16)).v(n as i32).v(d as i32);
        self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, n as u32, 1), (256, 1, 1), 0, &mut ae)?;

        let mut acat = KArgs::new();
        acat.v(dp(&ws.norm_bf16)).v(h_norm_ptr).v(dp(&mtp.enorm)).v(dp(&mtp.hnorm))
            .v(dp(&ws.mtp_cat)).v(n as i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_mtp_concat_norm", (n as u32, 1, 1), (256, 1, 1), 0, &mut acat)?;

        if let Some(eh_mx8) = &mtp.eh_proj_mx8 {
            let mut acv = KArgs::new();
            acv.v(dp(&ws.mtp_cat)).v(dp(&ws.mtp_cat_f16)).v((n * 2 * d) as i32);
            self.k.launch("ling32_bf16_to_f16", ((n * 2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
            eh_mx8.gemm(self.k, dp(&ws.mtp_cat_f16), 0, dp(&ws.mtp_h), 0, 0, n, 0)?;
        } else {
            mtp.eh_proj.gemm(self.k, 0, dp(&ws.mtp_cat), dp(&ws.mtp_h), 0, 0, n, 0)?;
        }

        let mut an1 = KArgs::new();
        an1.v(dp(&ws.mtp_h)).v(dp(&mtp.input_norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
            .v(n as i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_rmsnorm", (n as u32, 1, 1), (256, 1, 1), 0, &mut an1)?;

        mtp.attn.kv_a_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_kv_a), 0, 0, n, 0)?;

        let (kv_ptr, sc_ptr) = lane.mtp_kv_ptrs();
        let (kv_bf16, kv_u8) = if self.kv_mode == KvMode::Bf16 { (kv_ptr, 0u64) } else { (0u64, kv_ptr) };
        let mut ap = KArgs::new();
        ap.v(dp(&ws.mla_kv_a)).v(dp(&mtp.attn.kv_a_norm))
            .v(kv_bf16).v(kv_u8).v(sc_ptr)
            .v(dp(&ws.cache_pos)).v(dp(&ws.pos_3d))
            .v(n as i32).v(self.cfg.rms_norm_eps)
            .v(self.cfg.rope_theta as f32).v(i32::from(self.cfg.rope_interleave))
            .v(self.kv_mode.as_i32());
        self.k.launch("ling32_mla_prep_kv_only", (n as u32, 1, 1), (512, 1, 1), 0, &mut ap)
    }

    /// Populate `lane.mtp_kv` for prompt / non-verify chunk `[p0..p0+m)`.
    /// Expects `ws.mtp_h[0]` to hold previous `lane.last_hidden` (`norm_h[p0 - 1]`) when `p0 > 0`,
    /// and `ws.ids[0..m]`, `ws.cache_pos[0..m]`, `ws.pos_3d[0..m]` to already hold this chunk's metadata.
    ///
    /// Runs all `m - 1` intra-chunk pairs in ONE full-chunk SM121a W8A8 pass with ZERO host-to-device
    /// copies (reusing `ws.ids+4`, `ws.cache_pos`, `ws.pos_3d` already on GPU!), then feeds the 1-row
    /// `p0 - 1` seam from the pinned staging slot — replacing 96 pageable H2Ds + 256 small M=32 launches!
    #[allow(clippy::too_many_arguments)]
    fn mtp_feed_kv_after_forward(
        &self,
        ws: &Work,
        lane: &Lane,
        p0: usize,
        prev_pos_3d: [i32; 3],
        m: usize,
        pin_slot: usize,
    ) -> Result<()> {
        if !self.mtp_enabled {
            return Ok(());
        }
        let Some(mtp) = &self.w.mtp else { return Ok(()) };
        let d = self.cfg.hidden_size;
        let (kv_ptr, sc_ptr) = lane.mtp_kv_ptrs();
        let (kv_bf16, kv_u8) = if self.kv_mode == KvMode::Bf16 { (kv_ptr, 0u64) } else { (0u64, kv_ptr) };

        // 1. Bulk intra-chunk pairs `(h_norm[0..m-1], ids[1..m])` at `(p0..p0+m-1, pos_3d[0..m-1])` — ZERO H2Ds!
        if m > 1 {
            let cnt = m - 1;
            // `ws.norm_f16` (u16[MAX_CHUNK*d]) temporarily holds BF16 `h_norm[0..cnt]`.
            let mut an = KArgs::new();
            an.v(dp(&ws.h))
                .v(dp(&self.w.norm))
                .v(dp(&ws.norm_f16))
                .v(0u64)
                .v(cnt as i32)
                .v(d as i32)
                .v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (cnt as u32, 1, 1), (256, 1, 1), 0, &mut an)?;

            // Gather embeddings for `ids[1..m]` (`dp(&ws.ids) + 4`) into `ws.norm_bf16`.
            let mut ae = KArgs::new();
            ae.v(dp(&self.w.embed))
                .v(dp(&ws.ids) + 4)
                .v(dp(&ws.norm_bf16))
                .v(cnt as i32)
                .v(d as i32);
            self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, cnt as u32, 1), (256, 1, 1), 0, &mut ae)?;

            // Concat-norm `[emb, h_norm]` -> `ws.red_f32` (reused as BF16 `[cnt, 2*d]`, exact byte match!).
            let mut acat = KArgs::new();
            acat.v(dp(&ws.norm_bf16))
                .v(dp(&ws.norm_f16))
                .v(dp(&mtp.enorm))
                .v(dp(&mtp.hnorm))
                .v(dp(&ws.red_f32))
                .v(cnt as i32)
                .v(d as i32)
                .v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_mtp_concat_norm", (cnt as u32, 1, 1), (256, 1, 1), 0, &mut acat)?;

            // `eh_proj` -> `ws.norm_bf16` (`[cnt, d]` BF16); W8A8 MXFP8 when `cnt >= 32`!
            if let Some(eh_mx8) = &mtp.eh_proj_mx8 {
                let mut acv = KArgs::new();
                acv.v(dp(&ws.red_f32)).v(dp(&ws.shared_f32)).v((cnt * 2 * d) as i32);
                self.k.launch("ling32_bf16_to_f16", ((cnt * 2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
                let (eh_xc, eh_xs) = self.quant_mx8(ws, dp(&ws.shared_f32), cnt, 2 * d)?;
                eh_mx8.gemm_w8a8(self.k, eh_xc, eh_xs, dp(&ws.shared_f32), 0, dp(&ws.norm_bf16), 0, 0, cnt, 0)?;
            } else {
                let need_f16 = !matches!(mtp.eh_proj, crate::ling32::gpu::weights::LinearWeight::Bf16 { .. });
                let x_f16 = if need_f16 {
                    let mut acv = KArgs::new();
                    acv.v(dp(&ws.red_f32)).v(dp(&ws.shared_f32)).v((cnt * 2 * d) as i32);
                    self.k.launch("ling32_bf16_to_f16", ((cnt * 2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
                    dp(&ws.shared_f32)
                } else {
                    0u64
                };
                mtp.eh_proj.gemm(self.k, x_f16, dp(&ws.red_f32), dp(&ws.norm_bf16), 0, 0, cnt, 0)?;
            }

            // `input_norm` -> BF16 in `ws.red_f32`, F16 in `ws.norm_f16`.
            let mut an1 = KArgs::new();
            an1.v(dp(&ws.norm_bf16))
                .v(dp(&mtp.input_norm))
                .v(dp(&ws.red_f32))
                .v(dp(&ws.norm_f16))
                .v(cnt as i32)
                .v(d as i32)
                .v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (cnt as u32, 1, 1), (256, 1, 1), 0, &mut an1)?;

            let (kv_xc, kv_xs) = self.quant_mx8(ws, dp(&ws.norm_f16), cnt, d)?;
            mtp.attn.kv_a_proj.gemm_w8a8(
                self.k, kv_xc, kv_xs, dp(&ws.norm_f16), dp(&ws.red_f32), dp(&ws.mla_kv_a), 0, 0, cnt, 0,
            )?;

            let mut ap = KArgs::new();
            ap.v(dp(&ws.mla_kv_a))
                .v(dp(&mtp.attn.kv_a_norm))
                .v(kv_bf16)
                .v(kv_u8)
                .v(sc_ptr)
                .v(dp(&ws.cache_pos))
                .v(dp(&ws.pos_3d))
                .v(cnt as i32)
                .v(self.cfg.rms_norm_eps)
                .v(self.cfg.rope_theta as f32)
                .v(i32::from(self.cfg.rope_interleave))
                .v(self.kv_mode.as_i32());
            self.k.launch("ling32_mla_prep_kv_only", (cnt as u32, 1, 1), (512, 1, 1), 0, &mut ap)?;
        }

        // 2. Inter-chunk seam `(ws.mtp_h[0] = prev last_hidden, ws.ids[0] = ids[0])` at `(p0 - 1, prev_pos_3d)`:
        //    pinned 16-byte async upload (ws.ids[0] & ws.mtp_h[0] were untouched by bulk step 1!).
        if p0 > 0 {
            ws.pf_pacer.upload_seam(self.k, pin_slot, (p0 - 1) as i32, prev_pos_3d, dp(&ws.cache_pos), dp(&ws.pos_3d))?;

            let mut ae = KArgs::new();
            ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.norm_bf16)).v(1i32).v(d as i32);
            self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ae)?;

            let mut acat = KArgs::new();
            acat.v(dp(&ws.norm_bf16))
                .v(dp(&ws.mtp_h))
                .v(dp(&mtp.enorm))
                .v(dp(&mtp.hnorm))
                .v(dp(&ws.mtp_cat))
                .v(1i32)
                .v(d as i32)
                .v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_mtp_concat_norm", (1, 1, 1), (256, 1, 1), 0, &mut acat)?;

            if let Some(eh_mx8) = &mtp.eh_proj_mx8 {
                let mut acv = KArgs::new();
                acv.v(dp(&ws.mtp_cat)).v(dp(&ws.mtp_cat_f16)).v((2 * d) as i32);
                self.k.launch("ling32_bf16_to_f16", ((2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
                eh_mx8.gemm(self.k, dp(&ws.mtp_cat_f16), 0, dp(&ws.mtp_h), 0, 0, 1, 0)?;
            } else {
                mtp.eh_proj.gemm(self.k, 0, dp(&ws.mtp_cat), dp(&ws.mtp_h), 0, 0, 1, 0)?;
            }

            let mut an1 = KArgs::new();
            an1.v(dp(&ws.mtp_h))
                .v(dp(&mtp.input_norm))
                .v(dp(&ws.norm_bf16))
                .v(dp(&ws.norm_f16))
                .v(1i32)
                .v(d as i32)
                .v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (1, 1, 1), (256, 1, 1), 0, &mut an1)?;

            mtp.attn.kv_a_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_kv_a), 0, 0, 1, 0)?;

            let mut ap = KArgs::new();
            ap.v(dp(&ws.mla_kv_a))
                .v(dp(&mtp.attn.kv_a_norm))
                .v(kv_bf16)
                .v(kv_u8)
                .v(sc_ptr)
                .v(dp(&ws.cache_pos))
                .v(dp(&ws.pos_3d))
                .v(1i32)
                .v(self.cfg.rms_norm_eps)
                .v(self.cfg.rope_theta as f32)
                .v(i32::from(self.cfg.rope_interleave))
                .v(self.kv_mode.as_i32());
            self.k.launch("ling32_mla_prep_kv_only", (1, 1, 1), (512, 1, 1), 0, &mut ap)?;
        }
        Ok(())
    }

    /// Run `ids` (chunk `M <= MAX_CHUNK`) through all 42 layers, updating `lane` state.
    /// When `save_spec_snaps` is true (`M <= MAX_VERIFY`), saves KDA state AND conv checkpoints so
    /// `commit_spec_rollback` can cleanly commit any accepted prefix `0..=M-1`.
    /// Captures and replays CUDA Graphs for `M <= MAX_VERIFY` (text-only) on both TP=1 and RDMA TP=2..8!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        pos_3d: &[[i32; 3]],
        img_splices: &[(usize, Vec<u16>)],
        need_logits: bool,
        save_spec_snaps: bool,
        lazy_greedy: bool,
    ) -> Result<()> {
        self.forward_tokens_inner(ws, lane, ids, pos_3d, img_splices, need_logits, save_spec_snaps, lazy_greedy, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_inner(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        pos_3d: &[[i32; 3]],
        img_splices: &[(usize, Vec<u16>)],
        need_logits: bool,
        save_spec_snaps: bool,
        lazy_greedy: bool,
        sparse_recent: usize,
    ) -> Result<()> {
        let m = ids.len();
        ensure!(m > 0 && m <= MAX_CHUNK && pos_3d.len() == m, "forward_tokens invalid m={m}");
        ensure!(lane.pos + m <= lane.max_seq_len, "context overflow: {} + {m} > {}", lane.pos, lane.max_seq_len);
        if save_spec_snaps {
            ensure!(m <= MAX_VERIFY, "spec verify m={m} > MAX_VERIFY={MAX_VERIFY}");
        }
        let p0 = lane.pos;
        let prev_pos_3d = lane.last_pos_3d;
        let d = self.cfg.hidden_size;
        // Wait for any previous prefill chunk's half-way event (`ev_mid`) via hybrid sleep-then-poll
        // (no-op if already paced by `step_prefill` on head rank, protects worker ranks & pinned slots too).
        self.wait_prefill_pace(ws)?;

        let do_mtp_feed = !save_spec_snaps && sparse_recent == 0 && self.mtp_enabled && self.w.mtp.is_some();
        if do_mtp_feed && p0 > 0 {
            self.k.dtod_async(dp(&ws.mtp_h), dp(&lane.last_hidden), d * 2)?;
        }

        // Upload token ids, 3D positions, cache_pos, and inclusive causal seq_lens from page-locked staging
        // via async H2D on `self.k.stream` (zero heap Vec allocs, zero pageable driver stalls!).
        let pin_slot = ws.pf_pacer.upload_forward_meta(
            self.k,
            ids,
            pos_3d,
            p0,
            dp(&ws.ids),
            dp(&ws.pos_3d),
            dp(&ws.cache_pos),
            dp(&ws.seq_lens),
        )?;

        let eff_kv = if sparse_recent > 0 { (64 + sparse_recent).min(p0 + m) } else { p0 + m };
        let local_eff_kv = if self.helix_on() && sparse_recent == 0 {
            eff_kv.div_ceil(self.rank.world)
        } else {
            eff_kv
        };
        let n_splits = mla_splits_bucket(local_eff_kv);
        let use_lazy = need_logits
            && lazy_greedy
            && self.w.lm_head_mx8.is_some()
            && self.w.lm_head_err.is_some()
            && self.w.lm_head.bf16_ptr().is_some();

        // CUDA Graph fast path for decode/verify (`M <= MAX_VERIFY`, no vision splices, non-loopback transport).
        let can_graph = m <= MAX_VERIFY
            && img_splices.is_empty()
            && ws.graphs.failed.is_none()
            && self.tp.as_ref().map_or(true, |tp| tp.x.can_graph());
        let mut ran_graph = false;
        if can_graph {
            let key = (m, need_logits, save_spec_snaps, use_lazy, n_splits, sparse_recent, dp(&lane.kda_state));
            let st = self.k.stream.get();
            if let Some((exec, _)) = ws.graphs.fwd.get_for_replay(&key) {
                self.k.bind_ctx()?;
                let r = unsafe { sys::cuGraphLaunch(exec, st) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "ling32 cuGraphLaunch(m={m}): {r:?}");
                ws.graphs.replays += 1;
                ran_graph = true;
            } else if !ws.graphs.fwd_seen.insert(key) {
                self.k.sync()?;
                self.k.bind_ctx()?;
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r0 = unsafe {
                    sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                };
                let body_res = if r0 != sys::CUresult::CUDA_SUCCESS {
                    Err(anyhow!("cuStreamBeginCapture: {r0:?}"))
                } else {
                    self.launch_forward_body(ws, lane, m, n_splits, &[], need_logits, save_spec_snaps, false, false, use_lazy, sparse_recent, false)
                };
                let r1 = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                let cap_res = body_res.and_then(|_| {
                    if r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                        Ok(())
                    } else {
                        Err(anyhow!("cuStreamEndCapture: {r1:?}"))
                    }
                });
                match cap_res {
                    Ok(()) => {
                        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                        let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                        unsafe { let _ = sys::cuGraphDestroy(graph); }
                        if ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null() {
                            ws.graphs.fwd.insert(key, exec, (), 0);
                            ws.graphs.captures += 1;
                            let rl = unsafe { sys::cuGraphLaunch(exec, st) };
                            ensure!(rl == sys::CUresult::CUDA_SUCCESS, "ling32 cuGraphLaunch(m={m}): {rl:?}");
                            ws.graphs.replays += 1;
                            ran_graph = true;
                        } else {
                            ws.graphs.failed = Some(format!("cuGraphInstantiate: {ri:?}"));
                        }
                    }
                    Err(e) => {
                        if !graph.is_null() {
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                        }
                        ws.graphs.failed = Some(format!("{e:#}"));
                    }
                }
                if !ran_graph {
                    crate::boot_report::warn(&format!(
                        "ling32 cuda graph capture disabled (falling back to eager): {}",
                        ws.graphs.failed.as_deref().unwrap_or("unknown")
                    ));
                }
            }
        }

        if !ran_graph {
            // Eager execution (prefill with TC MLA + Chunk-64 KDA + W8A8/W4A4, vision splices, warmup 1st call, or loopback test)
            let record_pf_mid = m > MAX_VERIFY && img_splices.is_empty();
            self.launch_forward_body(ws, lane, m, n_splits, img_splices, need_logits, save_spec_snaps, false, m > MAX_VERIFY, use_lazy, sparse_recent, record_pf_mid)?;
        }
        if do_mtp_feed {
            self.mtp_feed_kv_after_forward(ws, lane, p0, prev_pos_3d, m, pin_slot)?;
            if need_logits && use_lazy {
                // Restore `ws.norm_bf16[0]` from `lane.last_hidden` in case Certified Lazy LM Head hits rare overflow fallback.
                self.k.dtod_async(dp(&ws.norm_bf16), dp(&lane.last_hidden), d * 2)?;
            }
        }
        if !save_spec_snaps {
            lane.last_pos_3d = pos_3d[m - 1];
        }
        if need_logits {
            ws.last_m = if save_spec_snaps { m } else { 1 };
            ws.last_lazy = use_lazy;
        }
        lane.pos = p0 + m;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_forward_body(
        &self,
        ws: &mut Work,
        lane: &Lane,
        m: usize,
        n_splits: usize,
        img_splices: &[(usize, Vec<u16>)],
        need_logits: bool,
        save_spec_snaps: bool,
        save_copypf_ckpts: bool,
        use_prefill_tc: bool,
        use_lazy_lm: bool,
        sparse_recent: usize,
        record_pf_mid: bool,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let nh = self.rank.nh;
        let kda_c = nh * HEAD_DIM;

        // 1. Embedding gather + optional multimodal vision splices (stream-ordered DMA, zero legacy-stream alloc/free!)
        let mut ae = KArgs::new();
        ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.h)).v(m as i32).v(d as i32);
        self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0, &mut ae)?;
        if !img_splices.is_empty() {
            for (row_start, vis_bf16) in img_splices {
                let n_vis = vis_bf16.len() / d;
                if n_vis == 0 {
                    continue;
                }
                ensure!(
                    *row_start + n_vis <= m && vis_bf16.len() == n_vis * d,
                    "vision splice OOB: row_start={row_start} n_vis={n_vis} m={m} len={}",
                    vis_bf16.len()
                );
                let dst = dp(&ws.h) + (*row_start * d * 2) as u64;
                self.k.htod_async(vis_bf16, dst)?;
            }
            // Drain stream so host `vis_bf16` slices stay valid until DMA completes.
            self.k.sync()?;
        }

        // 2. 42 Transformer layers (35 KDA + 7 Gated MLA)
        let world = self.tp.as_ref().map_or(1, |tp| tp.x.world);
        let sp_blocks: Vec<(usize, usize)> = if world >= 2
            && m > MAX_VERIFY
            && m >= world
            && d % 256 == 0
            && self.tp.as_ref().map_or(false, |tp| tp.x.sp_ready())
        {
            balanced_row_blocks(m, world)
        } else {
            Vec::new()
        };
        let use_sp = !sp_blocks.is_empty() && sp_blocks.iter().all(|&(a, b)| b > a);
        let (sp_r0, sp_m) = if use_sp {
            let (a, b) = sp_blocks[self.rank.rank];
            (a, b - a)
        } else {
            (0, m)
        };

        let use_w8a8 = use_prefill_tc && m >= 32;
        let use_kda_chunk = (m >= 64 && !save_spec_snaps) || save_copypf_ckpts;
        let kda_state_stride = (nh * HEAD_DIM * HEAD_DIM * 4) as u64;
        let kda_conv_layer_stride = (3 * kda_c * 3 * 4) as u64;
        let kda_conv_mid_layer_stride = (MAX_VERIFY * 3 * kda_c * 3 * 4) as u64;
        let mid_layer_stride = (MAX_VERIFY * nh * HEAD_DIM * HEAD_DIM * 4) as u64;
        let n_layers = self.w.layers.len();

        if !use_sp && n_layers > 0 {
            let mut an = KArgs::new();
            an.v(dp(&ws.h)).v(dp(&self.w.layers[0].input_norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
                .v(m as i32).v(d as i32).v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (m as u32, 1, 1), (256, 1, 1), 0, &mut an)?;
        }

        for (l, layer) in self.w.layers.iter().enumerate() {
            if m > 16 && l > 0 && l % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || self.k.sync())?;
            }
            if use_sp {
                let mut an = KArgs::new();
                an.v(dp(&ws.h) + (sp_r0 * d * 2) as u64)
                    .v(dp(&layer.input_norm))
                    .v(dp(&ws.norm_bf16) + (sp_r0 * d * 2) as u64)
                    .v(0u64)
                    .v(sp_m as i32).v(d as i32).v(self.cfg.rms_norm_eps);
                self.k.launch("ling32_rmsnorm", (sp_m as u32, 1, 1), (256, 1, 1), 0, &mut an)?;
                self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                    &self.dev, &[(dp(&ws.norm_bf16), d * 2)], &sp_blocks,
                )?;
                let mut acv = KArgs::new();
                acv.v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16)).v((m * d) as i32);
                self.k.launch("ling32_bf16_to_f16", ((m * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
            }

            let (attn_xc, attn_xs) = if use_w8a8 {
                self.quant_mx8(ws, dp(&ws.norm_f16), m, d)?
            } else {
                (0, 0)
            };

            // Attention (KDA or Gated MLA) -> red_f32[M, D]
            match &layer.attn {
                AttnWeights::Kda(kda) => {
                    let ks = self.cfg.kda_slot(l).unwrap();
                    kda.qkvfg.forward_w8a8(
                        self.k,
                        attn_xc,
                        attn_xs,
                        dp(&ws.norm_f16),
                        dp(&ws.norm_bf16),
                        dp(&ws.kda_q),
                        dp(&ws.kda_k),
                        dp(&ws.kda_v),
                        dp(&ws.kda_f),
                        dp(&ws.kda_g_out),
                        m,
                    )?;
                    kda.b_proj.gemm_w8a8(self.k, attn_xc, attn_xs, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.kda_b), 0, 0, m, 0)?;

                    let conv_base = dp(&lane.kda_conv) + (ks as u64) * kda_conv_layer_stride;
                    let (conv_mid, conv_stride) = if save_spec_snaps {
                        (dp(&ws.kda_conv_mid) + (ks as u64) * kda_conv_mid_layer_stride, 1i32)
                    } else if save_copypf_ckpts {
                        (dp(&ws.kda_conv_mid) + (ks as u64) * kda_conv_mid_layer_stride, 64i32)
                    } else {
                        (0u64, 1i32)
                    };
                    let mut ac = KArgs::new();
                    ac.v(dp(&ws.kda_q)).v(dp(&ws.kda_k)).v(dp(&ws.kda_v))
                        .v(dp(&kda.q_conv1d)).v(dp(&kda.k_conv1d)).v(dp(&kda.v_conv1d))
                        .v(conv_base).v(conv_mid)
                        .v(dp(&ws.kda_q_c)).v(dp(&ws.kda_k_c)).v(dp(&ws.kda_v_c))
                        .v(m as i32).v(kda_c as i32).v(conv_stride);
                    self.k.launch("ling32_kda_conv1d_x3", (kda_c.div_ceil(64) as u32, 3, 1), (64, 1, 1), 0, &mut ac)?;

                    let mut ag = KArgs::new();
                    ag.v(dp(&ws.kda_f)).v(dp(&ws.kda_b)).v(dp(&kda.a_log)).v(dp(&kda.dt_bias))
                        .v(dp(&ws.kda_g_log)).v(dp(&ws.kda_beta))
                        .v(m as i32).v(nh as i32).v(HEAD_DIM as i32).v(self.cfg.kda_lower_bound);
                    self.k.launch("ling32_kda_gate", (kda_c.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), 0, &mut ag)?;

                    let st_ptr = dp(&lane.kda_state) + (ks as u64) * kda_state_stride;
                    if use_kda_chunk {
                        let n_chunks = m.div_ceil(64) as u32;
                        let ckpt_ptr = if save_copypf_ckpts {
                            dp(&ws.kda_mid_states) + (ks as u64) * mid_layer_stride
                        } else {
                            0u64
                        };
                        let mut ap = KArgs::new();
                        ap.v(dp(&ws.kda_q_c)).v(dp(&ws.kda_k_c)).v(dp(&ws.kda_g_log))
                            .v(dp(&ws.kda_qn)).v(dp(&ws.kda_kn)).v(dp(&ws.kda_gc))
                            .v(dp(&ws.kda_qd)).v(dp(&ws.kda_kd)).v(dp(&ws.kda_ke)).v(dp(&ws.kda_gl))
                            .v(m as i32).v(nh as i32);
                        self.k.launch("ling32_kda_chunk_prep", (n_chunks, nh as u32, 1), (128, 1, 1), 0, &mut ap)?;

                        let mut am = KArgs::new();
                        am.v(dp(&ws.kda_qn)).v(dp(&ws.kda_kn)).v(dp(&ws.kda_gc)).v(dp(&ws.kda_beta))
                            .v(dp(&ws.kda_t_mat)).v(dp(&ws.kda_qk_mat))
                            .v(m as i32).v(nh as i32);
                        self.k.launch("ling32_kda_chunk_mat", (n_chunks, nh as u32, 1), (128, 1, 1), 0, &mut am)?;

                        let mut ascan = KArgs::new();
                        ascan.v(dp(&ws.kda_qd)).v(dp(&ws.kda_kd)).v(dp(&ws.kda_ke)).v(dp(&ws.kda_gl))
                            .v(dp(&ws.kda_t_mat)).v(dp(&ws.kda_qk_mat))
                            .v(dp(&ws.kda_v_c)).v(dp(&ws.kda_beta))
                            .v(st_ptr).v(ckpt_ptr).v(dp(&ws.kda_o_f32))
                            .v(m as i32).v(nh as i32);
                        self.k.launch("ling32_kda_chunk_scan", (4, nh as u32, 1), (128, 1, 1), 0, &mut ascan)?;
                    } else {
                        let mid_ptr = if save_spec_snaps { dp(&ws.kda_mid_states) + (ks as u64) * mid_layer_stride } else { 0u64 };
                        let mut ak = KArgs::new();
                        ak.v(dp(&ws.kda_q_c)).v(dp(&ws.kda_k_c)).v(dp(&ws.kda_v_c))
                            .v(dp(&ws.kda_g_log)).v(dp(&ws.kda_beta))
                            .v(st_ptr).v(mid_ptr).v(dp(&ws.kda_o_f32))
                            .v(m as i32).v(nh as i32);
                        self.k.launch("ling32_kda_recurrent", (16, nh as u32, 1), (256, 1, 1), 0, &mut ak)?;
                    }

                    let mut ao = KArgs::new();
                    ao.v(dp(&ws.kda_o_f32)).v(dp(&ws.kda_g_out)).v(dp(&kda.o_norm))
                        .v(dp(&ws.kda_o_f16)).v(0u64)
                        .v(m as i32).v(nh as i32).v(self.cfg.rms_norm_eps);
                    self.k.launch("ling32_kda_o_norm_sigmoid", (nh as u32, m as u32, 1), (128, 1, 1), 0, &mut ao)?;

                    let (oxc, oxs) = if use_w8a8 { self.quant_mx8(ws, dp(&ws.kda_o_f16), m, kda_c)? } else { (0, 0) };
                    kda.o_proj.gemm_w8a8(self.k, oxc, oxs, dp(&ws.kda_o_f16), 0, 0, dp(&ws.red_f32), 0, m, 1)?;
                }
                AttnWeights::Mla(mla) => {
                    let ms = self.cfg.mla_slot(l).unwrap();
                    let (kv_ptr, scale_ptr) = lane.mla_kv_ptrs(ms);
                    self.run_mla(ws, mla, kv_ptr, scale_ptr, m, n_splits, use_prefill_tc, attn_xc, attn_xs, true, sparse_recent, true)?;
                }
            }

            // Attention reduce-scatter / consumer-fused C31 collect+residual+RMSNorm
            if use_sp {
                self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                    &self.dev, dp(&ws.red_f32), d, &sp_blocks,
                )?;
                let mut ar1 = KArgs::new();
                ar1.v(dp(&ws.h) + (sp_r0 * d * 2) as u64)
                    .v(dp(&ws.red_f32) + (sp_r0 * d * 4) as u64)
                    .v(dp(&layer.post_attn_norm))
                    .v(dp(&ws.norm_bf16) + (sp_r0 * d * 2) as u64)
                    .v(0u64)
                    .v(sp_m as i32).v(d as i32).v(self.cfg.rms_norm_eps);
                self.k.launch("ling32_res_add_rmsnorm", (sp_m as u32, 1, 1), (256, 1, 1), 0, &mut ar1)?;
                self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                    &self.dev, &[(dp(&ws.norm_bf16), d * 2)], &sp_blocks,
                )?;
                let mut acv = KArgs::new();
                acv.v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16)).v((m * d) as i32);
                self.k.launch("ling32_bf16_to_f16", ((m * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
            } else {
                self.res_add_rmsnorm_maybe_reduce(
                    dp(&ws.h), dp(&ws.red_f32), dp(&layer.post_attn_norm),
                    dp(&ws.norm_bf16), dp(&ws.norm_f16), m, true,
                )?;
            }

            let (mlp_xc, mlp_xs) = if use_w8a8 {
                self.quant_mx8(ws, dp(&ws.norm_f16), m, d)?
            } else {
                (0, 0)
            };

            // MLP / MoE -> red_f32[M, D] (defer TP reduce on non-final layers to C31 fused collect+resnorm!)
            self.run_mlp(ws, &layer.mlp, m, mlp_xc, mlp_xs, use_sp || (l + 1 < n_layers))?;

            // MLP reduce-scatter / consumer-fused C31 collect+residual+next-layer input_norm!
            if use_sp {
                self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                    &self.dev, dp(&ws.red_f32), d, &sp_blocks,
                )?;
                let mut ar2 = KArgs::new();
                ar2.v(dp(&ws.h) + (sp_r0 * d * 2) as u64)
                    .v(dp(&ws.red_f32) + (sp_r0 * d * 4) as u64)
                    .v((sp_m * d) as i32);
                self.k.launch("ling32_residual_add_f32", ((sp_m * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ar2)?;
            } else if l + 1 < n_layers {
                self.res_add_rmsnorm_maybe_reduce(
                    dp(&ws.h), dp(&ws.red_f32), dp(&self.w.layers[l + 1].input_norm),
                    dp(&ws.norm_bf16), dp(&ws.norm_f16), m, true,
                )?;
            } else {
                let mut ar2 = KArgs::new();
                ar2.v(dp(&ws.h)).v(dp(&ws.red_f32)).v((m * d) as i32);
                self.k.launch("ling32_residual_add_f32", ((m * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ar2)?;
            }
            if record_pf_mid && l + 1 == n_layers / 2 {
                ws.pf_pacer.record_mid(self.k)?;
            }
        }
        if use_sp {
            self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                &self.dev, &[(dp(&ws.h), d * 2)], &sp_blocks,
            )?;
        }

        if need_logits {
            let rows = if save_spec_snaps { m } else { 1 };
            let src_h = dp(&ws.h) + ((m - rows) * d * 2) as u64;
            let _ = self.run_lm_head(ws, src_h, rows, use_lazy_lm)?;
            if !save_spec_snaps {
                // Save POST-`model.norm` hidden state into `lane.last_hidden` (matches `BailingMoeV3Model.forward`).
                self.k.dtod_async(dp(&lane.last_hidden), dp(&ws.norm_bf16), d * 2)?;
            }
        } else if !save_spec_snaps && !save_copypf_ckpts {
            let src_h = dp(&ws.h) + ((m - 1) * d * 2) as u64;
            let mut anf = KArgs::new();
            anf.v(src_h).v(dp(&self.w.norm)).v(dp(&lane.last_hidden)).v(0u64)
                .v(1i32).v(d as i32).v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (1, 1, 1), (256, 1, 1), 0, &mut anf)?;
        }
        Ok(())
    }

    /// Copy-Span Tier 2 (`COPYPF`, 64..=256 tokens): runs Chunk-64 Tensor-Core KDA + TC MLA + W8A8/W4A4
    /// with 64-token KDA state & conv checkpoints (zero extra checkpoint VRAM!), then computes sliced
    /// LM-head logits & filtered sampling for all `M` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_copypf_verify(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        ids: &[u32],
        pos_3d: &[[i32; 3]],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<Vec<u32>> {
        let m = ids.len();
        ensure!(m >= 64 && m <= MAX_COPYPF && pos_3d.len() == m, "copypf invalid m={m}");
        ensure!(lane.pos + m <= lane.max_seq_len, "copypf context overflow");

        // Save pre-verify KDA state + conv1d for exact rollback if accepted < 63
        self.k.dtod_async(dp(&ws.copypf_init_state), dp(&lane.kda_state), lane.kda_state.len() * 4)?;
        self.k.dtod_async(dp(&ws.copypf_init_conv), dp(&lane.kda_conv), lane.kda_conv.len() * 4)?;

        let _ = ws.pf_pacer.upload_forward_meta(
            self.k,
            ids,
            pos_3d,
            lane.pos,
            dp(&ws.ids),
            dp(&ws.pos_3d),
            dp(&ws.cache_pos),
            dp(&ws.seq_lens),
        )?;

        let local_max_kv = if self.helix_on() { (lane.pos + m).div_ceil(self.rank.world) } else { lane.pos + m };
        let n_splits = mla_splits_bucket(local_max_kv);
        self.launch_forward_body(ws, lane, m, n_splits, &[], false, false, true, true, false, 0, false)?;
        lane.pos += m;

        // Compute logits & sample in slices of MAX_VERIFY = 32 rows (zero extra logits VRAM!)
        let d = self.cfg.hidden_size;
        let lazy_greedy = temperature <= 1e-5;
        let mut verified = Vec::with_capacity(m);
        let mut r0 = 0usize;
        while r0 < m {
            let cnt = (m - r0).min(MAX_VERIFY);
            let src_h = dp(&ws.h) + (r0 * d * 2) as u64;
            ws.last_lazy = self.run_lm_head(ws, src_h, cnt, lazy_greedy)?;
            ws.last_m = cnt;
            let slice_toks = self.sample_rows_filtered(ws, cnt, temperature, top_p, min_p, top_k, seed, pos0 + r0)?;
            verified.extend_from_slice(&slice_toks);
            r0 += cnt;
        }
        Ok(verified)
    }

    /// Commit Copy-Span Tier 2 (`COPYPF`) after accepting `accepted` drafted tokens (`0..=m-1`):
    /// - 100% acceptance (`accepted + 1 == m`): zero rollback, zero replay!
    /// - Exact 64-token boundary (`(accepted + 1) % 64 == 0`): restores chunk checkpoint, zero replay!
    /// - General mid-chunk rejection: restores nearest 64-token checkpoint + replays `1..=63` remainder tokens!
    #[allow(clippy::too_many_arguments)]
    pub fn commit_copypf_rollback(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        m: usize,
        accepted: usize,
        last_pos_3d: [i32; 3],
        rem_ids: &[u32],
        rem_pos_3d: &[[i32; 3]],
    ) -> Result<()> {
        let kept = accepted + 1;
        ensure!(kept <= m, "copypf commit kept={kept} > m={m}");
        let d = self.cfg.hidden_size;
        if kept == m {
            let mut anf = KArgs::new();
            anf.v(dp(&ws.h) + ((m - 1) * d * 2) as u64).v(dp(&self.w.norm)).v(dp(&lane.last_hidden)).v(0u64)
                .v(1i32).v(d as i32).v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (1, 1, 1), (256, 1, 1), 0, &mut anf)?;
            lane.last_pos_3d = last_pos_3d;
            lane.pos = p0 + m;
            return Ok(());
        }
        let full_chunks = kept / 64;
        let rem = kept % 64;
        if full_chunks == 0 {
            self.k.dtod_async(dp(&lane.kda_state), dp(&ws.copypf_init_state), lane.kda_state.len() * 4)?;
            self.k.dtod_async(dp(&lane.kda_conv), dp(&ws.copypf_init_conv), lane.kda_conv.len() * 4)?;
        } else {
            let slot = full_chunks - 1;
            let n_kda = self.cfg.num_kda_layers();
            let nh = self.rank.nh;
            let state_floats = nh * HEAD_DIM * HEAD_DIM;
            let conv_floats = 3 * nh * HEAD_DIM * 3;
            let mut arb = KArgs::new();
            arb.v(dp(&ws.kda_mid_states)).v(dp(&lane.kda_state))
                .v(dp(&ws.kda_conv_mid)).v(dp(&lane.kda_conv))
                .v(n_kda as i32).v(MAX_VERIFY as i32).v(slot as i32)
                .v(state_floats as i32).v(conv_floats as i32);
            self.k.launch("ling32_kda_rollback_all", (n_kda as u32, 8, 1), (256, 1, 1), 0, &mut arb)?;
        }
        if rem == 0 {
            let mut anf = KArgs::new();
            anf.v(dp(&ws.h) + (accepted * d * 2) as u64).v(dp(&self.w.norm)).v(dp(&lane.last_hidden)).v(0u64)
                .v(1i32).v(d as i32).v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (1, 1, 1), (256, 1, 1), 0, &mut anf)?;
            lane.last_pos_3d = last_pos_3d;
            lane.pos = p0 + kept;
            Ok(())
        } else {
            ensure!(rem_ids.len() == rem && rem_pos_3d.len() == rem, "copypf rem mismatch: {} vs {rem}", rem_ids.len());
            lane.pos = p0 + full_chunks * 64;
            // Replay the 1..=63 remainder tokens cleanly (splits into <=32 chunks if rem > 32)
            let mut off = 0usize;
            while off < rem {
                let step = (rem - off).min(MAX_VERIFY);
                self.forward_tokens(ws, lane, &rem_ids[off..off + step], &rem_pos_3d[off..off + step], &[], false, false, false)?;
                off += step;
            }
            Ok(())
        }
    }

    /// Continuous multi-lane batched decode: executes `B` active decoding lanes (`1 <= B <= MAX_VERIFY`)
    /// in ONE 42-layer batched pass (shared GEMMs, MoE, and LM head + batched KDA & MLA kernels!),
    /// then samples each lane with its own `(temperature, top_p, top_k, seed)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lane_ids: &[usize],
        tok_ids: &[u32],
        pos_3d: &[[i32; 3]],
        temps: &[f32],
        top_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
    ) -> Result<Vec<u32>> {
        let min_ps = vec![0.0f32; lane_ids.len()];
        self.forward_lanes_batched_hydragen(ws, lanes, lane_ids, tok_ids, pos_3d, temps, top_ps, &min_ps, top_ks, seeds, 0, None)
    }

    /// Wave 6 (C3): Continuous multi-lane batched decode with automatic Hydragen Shared-Prefix MLA
    /// (`Prefix-Shared TC Split-K || Suffix-Private 4-Head Batched` + exact FP32 online-softmax LSE merge)
    /// whenever `self.hydragen_attn && B >= 2 && shared_prefix >= 256` (16-aligned).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_lanes_batched_hydragen(
        &self,
        ws: &mut Work,
        lanes: &mut [Lane],
        lane_ids: &[usize],
        tok_ids: &[u32],
        pos_3d: &[[i32; 3]],
        temps: &[f32],
        top_ps: &[f32],
        min_ps: &[f32],
        top_ks: &[usize],
        seeds: &[u64],
        shared_prefix: usize,
        pen: Option<&crate::sampler::SparsePenalties>,
    ) -> Result<Vec<u32>> {
        let b = lane_ids.len();
        ensure!(b >= 1 && b <= MAX_VERIFY && tok_ids.len() == b && pos_3d.len() == b, "batched decode invalid b={b}");
        let d = self.cfg.hidden_size;
        let nh = self.rank.nh;
        let kda_c = nh * HEAD_DIM;
        let n_kda = self.cfg.num_kda_layers();
        let n_mla = self.cfg.num_mla_layers();
        let kda_state_stride = (nh * HEAD_DIM * HEAD_DIM * 4) as u64;
        let kda_conv_layer_stride = (3 * kda_c * 3 * 4) as u64;

        let mut flat_pos = [0i32; MAX_VERIFY * 3];
        let mut cpos = [0i32; MAX_VERIFY];
        let mut slens = [0i32; MAX_VERIFY];
        let mut row_lane = [0i32; MAX_VERIFY];
        let mut r0 = [0i32; MAX_VERIFY];
        let mut cnt = [0i32; MAX_VERIFY];
        let mut max_kv = 0usize;
        let mut min_pos = usize::MAX;
        for i in 0..b {
            let l = &lanes[lane_ids[i]];
            ensure!(l.pos < l.max_seq_len, "batched decode context overflow on lane {}", lane_ids[i]);
            flat_pos[3 * i] = pos_3d[i][0];
            flat_pos[3 * i + 1] = pos_3d[i][1];
            flat_pos[3 * i + 2] = pos_3d[i][2];
            cpos[i] = l.pos as i32;
            slens[i] = (l.pos + 1) as i32;
            row_lane[i] = i as i32;
            r0[i] = i as i32;
            cnt[i] = 1;
            max_kv = max_kv.max(l.pos + 1);
            min_pos = min_pos.min(l.pos);
        }
        self.k.htod_async(tok_ids, dp(&ws.ids))?;
        self.k.htod_async(&flat_pos[..3 * b], dp(&ws.pos_3d))?;
        self.k.htod_async(&cpos[..b], dp(&ws.cache_pos))?;
        self.k.htod_async(&slens[..b], dp(&ws.seq_lens))?;
        self.k.htod_async(&row_lane[..b], dp(&ws.batch_row_lane))?;
        self.k.htod_async(&r0[..b], dp(&ws.batch_r0))?;
        self.k.htod_async(&cnt[..b], dp(&ws.batch_cnt))?;

        let use_helix = self.helix_on();
        let world = self.rank.world;
        let h_all = self.cfg.num_attention_heads;
        let attn_nh = if use_helix { h_all } else { nh };
        let (kv_rank, kv_world) = if use_helix { (self.rank.rank as i32, world as i32) } else { (0i32, 1i32) };
        let max_sp_cap = (ws.mla_part_slots / (b * attn_nh)).clamp(1, MLA_MAX_SPLITS);

        let use_hydragen = self.hydragen_attn
            && b >= 2
            && shared_prefix >= 256
            && (shared_prefix & 15) == 0
            && shared_prefix <= min_pos;
        let (hy_sp_p, hy_sp_s, hy_sp_tot) = if use_hydragen {
            let local_pfx = if use_helix { shared_prefix.div_ceil(world) } else { shared_prefix };
            let max_suf = max_kv.saturating_sub(shared_prefix).max(1);
            let local_suf = if use_helix { max_suf.div_ceil(world) } else { max_suf };
            let sp_s = if local_suf <= 1024 { 1 } else if local_suf <= 4096 { 2 } else { 4 }.min(max_sp_cap.saturating_sub(1).max(1));
            let sp_p = mla_splits_bucket(local_pfx).min(max_sp_cap.saturating_sub(sp_s).max(1));
            let pfx_slens = [shared_prefix as i32; MAX_VERIFY];
            self.k.htod_async(&pfx_slens[..b], dp(&ws.prefix_seq_lens))?;
            (sp_p, sp_s, sp_p + sp_s)
        } else {
            (0, 0, 0)
        };

        // Build per-layer pointer tables once on host and upload before layer loop (zero per-layer H2D!)
        let mut kda_c_ptrs = vec![0u64; n_kda * b];
        let mut kda_s_ptrs = vec![0u64; n_kda * b];
        for ks in 0..n_kda {
            for i in 0..b {
                let l = &lanes[lane_ids[i]];
                kda_c_ptrs[ks * b + i] = dp(&l.kda_conv) + (ks as u64) * kda_conv_layer_stride;
                kda_s_ptrs[ks * b + i] = dp(&l.kda_state) + (ks as u64) * kda_state_stride;
            }
        }
        let mut mla_k_ptrs = vec![0u64; n_mla * b];
        let mut mla_sc_ptrs = vec![0u64; n_mla * b];
        for ms in 0..n_mla {
            for i in 0..b {
                let (kp, sp) = lanes[lane_ids[i]].mla_kv_ptrs(ms);
                mla_k_ptrs[ms * b + i] = kp;
                mla_sc_ptrs[ms * b + i] = sp;
            }
        }
        self.k.htod_async(&kda_c_ptrs, dp(&ws.batch_kda_conv_ptrs))?;
        self.k.htod_async(&kda_s_ptrs, dp(&ws.batch_kda_state_ptrs))?;
        self.k.htod_async(&mla_k_ptrs, dp(&ws.batch_mla_kv_ptrs))?;
        self.k.htod_async(&mla_sc_ptrs, dp(&ws.batch_mla_scale_ptrs))?;

        // 1. Embedding gather
        let mut ae = KArgs::new();
        ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.h)).v(b as i32).v(d as i32);
        self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), 0, &mut ae)?;

        let n_layers = self.w.layers.len();
        if n_layers > 0 {
            let mut an = KArgs::new();
            an.v(dp(&ws.h)).v(dp(&self.w.layers[0].input_norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
                .v(b as i32).v(d as i32).v(self.cfg.rms_norm_eps);
            self.k.launch("ling32_rmsnorm", (b as u32, 1, 1), (256, 1, 1), 0, &mut an)?;
        }

        for (l, layer) in self.w.layers.iter().enumerate() {
            match &layer.attn {
                AttnWeights::Kda(kda) => {
                    let ks = self.cfg.kda_slot(l).unwrap();
                    kda.qkvfg.forward(
                        self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16),
                        dp(&ws.kda_q), dp(&ws.kda_k), dp(&ws.kda_v), dp(&ws.kda_f), dp(&ws.kda_g_out), b,
                    )?;
                    kda.b_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.kda_b), 0, 0, b, 0)?;

                    let c_ptrs_off = dp(&ws.batch_kda_conv_ptrs) + (ks * b * 8) as u64;
                    let mut ac = KArgs::new();
                    ac.v(dp(&ws.kda_q)).v(dp(&ws.kda_k)).v(dp(&ws.kda_v))
                        .v(dp(&kda.q_conv1d)).v(dp(&kda.k_conv1d)).v(dp(&kda.v_conv1d))
                        .v(c_ptrs_off).v(dp(&ws.batch_r0)).v(dp(&ws.batch_cnt))
                        .v(dp(&ws.kda_q_c)).v(dp(&ws.kda_k_c)).v(dp(&ws.kda_v_c))
                        .v(b as i32).v(kda_c as i32);
                    self.k.launch("ling32_kda_conv1d_x3_batched", (kda_c.div_ceil(64) as u32, 3, b as u32), (64, 1, 1), 0, &mut ac)?;

                    let mut ag = KArgs::new();
                    ag.v(dp(&ws.kda_f)).v(dp(&ws.kda_b)).v(dp(&kda.a_log)).v(dp(&kda.dt_bias))
                        .v(dp(&ws.kda_g_log)).v(dp(&ws.kda_beta))
                        .v(b as i32).v(nh as i32).v(HEAD_DIM as i32).v(self.cfg.kda_lower_bound);
                    self.k.launch("ling32_kda_gate", (kda_c.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), 0, &mut ag)?;

                    let s_ptrs_off = dp(&ws.batch_kda_state_ptrs) + (ks * b * 8) as u64;
                    let mut ak = KArgs::new();
                    ak.v(dp(&ws.kda_q_c)).v(dp(&ws.kda_k_c)).v(dp(&ws.kda_v_c))
                        .v(dp(&ws.kda_g_log)).v(dp(&ws.kda_beta))
                        .v(s_ptrs_off).v(dp(&ws.batch_r0)).v(dp(&ws.batch_cnt))
                        .v(dp(&ws.kda_o_f32))
                        .v(b as i32).v(nh as i32);
                    self.k.launch("ling32_kda_recurrent_batched", (16, nh as u32, b as u32), (256, 1, 1), 0, &mut ak)?;

                    let mut ao = KArgs::new();
                    ao.v(dp(&ws.kda_o_f32)).v(dp(&ws.kda_g_out)).v(dp(&kda.o_norm))
                        .v(dp(&ws.kda_o_f16)).v(0u64)
                        .v(b as i32).v(nh as i32).v(self.cfg.rms_norm_eps);
                    self.k.launch("ling32_kda_o_norm_sigmoid", (nh as u32, b as u32, 1), (128, 1, 1), 0, &mut ao)?;

                    kda.o_proj.gemm(self.k, dp(&ws.kda_o_f16), 0, 0, dp(&ws.red_f32), 0, b, 1)?;
                }
                AttnWeights::Mla(mla) => {
                    let ms = self.cfg.mla_slot(l).unwrap();
                    let kv_ptrs_off = dp(&ws.batch_mla_kv_ptrs) + (ms * b * 8) as u64;
                    let sc_ptrs_off = dp(&ws.batch_mla_scale_ptrs) + (ms * b * 8) as u64;
                    mla.q_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_q), 0, 0, b, 0)?;
                    mla.kv_a_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_kv_a), 0, 0, b, 0)?;
                    if let Some(gp) = &mla.g_proj {
                        gp.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_g_head), 0, 0, b, 0)?;
                    }
                    let mut ap = KArgs::new();
                    ap.v(dp(&ws.mla_q)).v(dp(&ws.mla_kv_a)).v(dp(&mla.kv_a_norm))
                        .v(kv_ptrs_off).v(sc_ptrs_off)
                        .v(dp(&ws.batch_row_lane)).v(dp(&ws.cache_pos)).v(dp(&ws.pos_3d))
                        .v(b as i32).v(nh as i32).v(self.cfg.rms_norm_eps)
                        .v(self.cfg.rope_theta as f32).v(i32::from(self.cfg.rope_interleave))
                        .v(self.kv_mode.as_i32()).v(kv_rank).v(kv_world);
                    self.k.launch("ling32_mla_prep_kv_batched_v2", (b as u32, 1, 1), (512, 1, 1), 0, &mut ap)?;

                    let (attn_q_ptr, q_bf16_hm) = if use_helix {
                        let hq_ptr = dp(ws.helix_q_bf16.as_ref().expect("helix_q_bf16"));
                        let mut a_abs = KArgs::new();
                        a_abs.v(dp(&ws.mla_q)).v(dp(&mla.w_uk)).v(hq_ptr)
                            .v(b as i32).v(nh as i32).v(self.rank.h0 as i32);
                        self.k.launch("ling32_mla_absorb_q_bf16_hm", (nh as u32, b as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
                        let row_bytes = b * 576 * 2;
                        let spans: Vec<(usize, usize)> = (0..world).map(|r| {
                            let (h0, h1) = crate::ling32::tp::shard::split_balanced(h_all, world, r);
                            (h0 * row_bytes, (h1 - h0) * row_bytes)
                        }).collect();
                        self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, hq_ptr, &spans)?;
                        (hq_ptr, 1i32)
                    } else {
                        let mut a_abs = KArgs::new();
                        a_abs.v(dp(&ws.mla_q)).v(dp(&mla.w_uk)).v(dp(&ws.mla_q_abs)).v(b as i32).v(nh as i32);
                        self.k.launch("ling32_mla_absorb_q", (nh as u32, b as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
                        (dp(&ws.mla_q_abs), 0i32)
                    };

                    let scale = (self.cfg.qk_head_dim() as f32).sqrt().recip();
                    let merge_splits = if use_hydragen {
                        // Wave 6 (C3) Hydragen + High-BW cp.async TC v2 + C46-MLA Helix (tc48_v2 when n_q > 32!)
                        let (pfx_kv, pfx_sc) = lanes[lane_ids[0]].mla_kv_ptrs(ms);
                        let n_q_pfx = b * attn_nh;
                        let packed_pfx = ((hy_sp_tot as i32) << 24) | (hy_sp_p as i32);
                        let (k_pfx, sm_pfx, qg_p, bt_p) = if n_q_pfx > 32 {
                            let (kn, sm) = self.kv_mode.tc48_kernel();
                            (kn, sm, 48usize, 384u32)
                        } else if n_q_pfx > 16 {
                            let (kn, sm) = self.kv_mode.tc32_kernel();
                            (kn, sm, 32usize, 256u32)
                        } else {
                            let (kn, sm) = self.kv_mode.tc16_kernel();
                            (kn, sm, 16usize, 128u32)
                        };
                        let mut apx = KArgs::new();
                        apx.v(attn_q_ptr).v(pfx_kv).v(pfx_sc).v(dp(&ws.prefix_seq_lens))
                            .v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml))
                            .v(b as i32).v(attn_nh as i32).v(packed_pfx).v(scale)
                            .v(0i32).v(0i32).v(q_bf16_hm).v(0i32).v(kv_rank).v(kv_world);
                        self.k.launch(k_pfx, (n_q_pfx.div_ceil(qg_p) as u32, hy_sp_p as u32, 1), (bt_p, 1, 1), sm_pfx, &mut apx)?;

                        let (k_suf, sm_suf, qg_s, bt_s) = if attn_nh > 16 {
                            let (kn, sm) = self.kv_mode.tc32_kernel();
                            (kn, sm, 32usize, 256u32)
                        } else {
                            let (kn, sm) = self.kv_mode.tc16_kernel();
                            (kn, sm, 16usize, 128u32)
                        };
                        let packed_suf = ((hy_sp_tot as i32) << 24) | ((hy_sp_p as i32) << 12) | (hy_sp_s as i32);
                        let mut asuf = KArgs::new();
                        asuf.v(attn_q_ptr).v(kv_ptrs_off).v(sc_ptrs_off).v(dp(&ws.seq_lens))
                            .v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml))
                            .v(b as i32).v(attn_nh as i32).v(packed_suf).v(scale)
                            .v(shared_prefix as i32).v(0i32).v(q_bf16_hm).v(1i32).v(kv_rank).v(kv_world);
                        self.k.launch(k_suf, (attn_nh.div_ceil(qg_s) as u32, hy_sp_s as u32, b as u32), (bt_s, 1, 1), sm_suf, &mut asuf)?;
                        hy_sp_tot
                    } else {
                        // Fast cp.async + ldmatrix Tensor-Core batched decode across B independent lanes (replaces slow scalar path!)
                        let (k_bat, sm_bat, qg_b, bt_b) = if attn_nh > 16 {
                            let (kn, sm) = self.kv_mode.tc32_kernel();
                            (kn, sm, 32usize, 256u32)
                        } else {
                            let (kn, sm) = self.kv_mode.tc16_kernel();
                            (kn, sm, 16usize, 128u32)
                        };
                        let nqt_lane = attn_nh.div_ceil(qg_b);
                        let local_max_kv = if use_helix { max_kv.div_ceil(world) } else { max_kv };
                        let sp_b = (96usize.div_ceil(b * nqt_lane))
                            .clamp(4, mla_splits_bucket(local_max_kv))
                            .min(max_sp_cap);
                        let mut abat = KArgs::new();
                        abat.v(attn_q_ptr).v(kv_ptrs_off).v(sc_ptrs_off).v(dp(&ws.seq_lens))
                            .v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml))
                            .v(b as i32).v(attn_nh as i32).v(sp_b as i32).v(scale)
                            .v(0i32).v(0i32).v(q_bf16_hm).v(1i32).v(kv_rank).v(kv_world);
                        self.k.launch(k_bat, (nqt_lane as u32, sp_b as u32, b as u32), (bt_b, 1, 1), sm_bat, &mut abat)?;
                        sp_b
                    };

                    let g_ptr = if mla.g_proj.is_some() { dp(&ws.mla_g_head) } else { 0u64 };
                    if use_helix {
                        let h_max = h_all.div_ceil(world);
                        let a2a_src = dp(ws.helix_a2a_src.as_ref().expect("helix_a2a_src"));
                        let a2a_dst = dp(ws.helix_a2a_dst.as_ref().expect("helix_a2a_dst"));
                        let mut apack = KArgs::new();
                        apack.v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml)).v(a2a_src)
                            .v(b as i32).v(h_all as i32).v(merge_splits as i32).v(world as i32).v(h_max as i32);
                        self.k.launch("ling32_mla_helix_pack_oml", (h_all as u32, b as u32, 1), (256, 1, 1), 0, &mut apack)?;
                        let slice_bytes = b * h_max * 516 * 4;
                        self.tp.as_ref().unwrap().x.all_to_all(&self.dev, a2a_src, a2a_dst, slice_bytes)?;
                        let mut a_mg = KArgs::new();
                        a_mg.v(a2a_dst).v(dp(&mla.w_uv)).v(g_ptr)
                            .v(dp(&ws.mla_o_f16)).v(0u64)
                            .v(b as i32).v(nh as i32).v(world as i32).v(h_max as i32);
                        self.k.launch("ling32_mla_helix_merge_uv_gate", (nh as u32, 16, b as u32), (256, 1, 1), 0, &mut a_mg)?;
                    } else {
                        let mut a_mg = KArgs::new();
                        a_mg.v(dp(&ws.mla_part_o)).v(dp(&ws.mla_part_ml)).v(dp(&mla.w_uv))
                            .v(g_ptr).v(dp(&ws.mla_o_f16)).v(0u64)
                            .v(b as i32).v(nh as i32).v(merge_splits as i32);
                        self.k.launch("ling32_mla_merge_uv_gate", (nh as u32, 16, b as u32), (256, 1, 1), 0, &mut a_mg)?;
                    }

                    mla.dense.gemm(self.k, dp(&ws.mla_o_f16), 0, 0, dp(&ws.red_f32), 0, b, 1)?;
                }
            }

            self.res_add_rmsnorm_maybe_reduce(
                dp(&ws.h), dp(&ws.red_f32), dp(&layer.post_attn_norm),
                dp(&ws.norm_bf16), dp(&ws.norm_f16), b, true,
            )?;

            self.run_mlp(ws, &layer.mlp, b, 0, 0, l + 1 < n_layers)?;

            if l + 1 < n_layers {
                self.res_add_rmsnorm_maybe_reduce(
                    dp(&ws.h), dp(&ws.red_f32), dp(&self.w.layers[l + 1].input_norm),
                    dp(&ws.norm_bf16), dp(&ws.norm_f16), b, true,
                )?;
            } else {
                let mut ar2 = KArgs::new();
                ar2.v(dp(&ws.h)).v(dp(&ws.red_f32)).v((b * d) as i32);
                self.k.launch("ling32_residual_add_f32", ((b * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ar2)?;
            }
        }

        // Final RMSNorm + vocab-parallel LM head for all B rows in one launch (Certified Lazy LM Head if all greedy & no penalties!)
        let all_greedy = temps.iter().all(|&t| t <= 1e-5) && pen.is_none();
        ws.last_lazy = self.run_lm_head(ws, dp(&ws.h), b, all_greedy)?;
        ws.last_m = b;

        // Populate Layer-42 `mtp_kv` for all active lanes in ONE batched GEMM pass so batched->solo transitions
        // never leave missing holes in `lane.mtp_kv`, then save each lane's new post-`model.norm` `last_hidden`.
        if self.mtp_enabled {
            if let Some(mtp) = &self.w.mtp {
                self.k.dtod_async(dp(&ws.h), dp(&ws.norm_bf16), b * d * 2)?;
                let mut feed_ids = [0u32; MAX_VERIFY];
                let mut feed_cpos = [0i32; MAX_VERIFY];
                let mut feed_pos = [[0i32; 3]; MAX_VERIFY];
                let mut feed_lids = [0usize; MAX_VERIFY];
                let mut n_feed = 0usize;
                for (i, &lid) in lane_ids.iter().enumerate() {
                    if lanes[lid].pos > 0 {
                        self.k.dtod_async(
                            dp(&ws.mtp_h) + (n_feed * d * 2) as u64,
                            dp(&lanes[lid].last_hidden),
                            d * 2,
                        )?;
                        feed_ids[n_feed] = tok_ids[i];
                        feed_cpos[n_feed] = (lanes[lid].pos - 1) as i32;
                        feed_pos[n_feed] = lanes[lid].last_pos_3d;
                        feed_lids[n_feed] = lid;
                        n_feed += 1;
                    }
                }
                if n_feed > 0 {
                    ws.pf_pacer.upload_mtp_batch(
                        self.k,
                        &feed_ids[..n_feed],
                        &feed_cpos[..n_feed],
                        &feed_pos[..n_feed],
                        dp(&ws.ids),
                        dp(&ws.cache_pos),
                        dp(&ws.pos_3d),
                    )?;
                    let mut ae = KArgs::new();
                    ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.norm_bf16)).v(n_feed as i32).v(d as i32);
                    self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, n_feed as u32, 1), (256, 1, 1), 0, &mut ae)?;

                    let mut acat = KArgs::new();
                    acat.v(dp(&ws.norm_bf16)).v(dp(&ws.mtp_h)).v(dp(&mtp.enorm)).v(dp(&mtp.hnorm))
                        .v(dp(&ws.mtp_cat)).v(n_feed as i32).v(d as i32).v(self.cfg.rms_norm_eps);
                    self.k.launch("ling32_mtp_concat_norm", (n_feed as u32, 1, 1), (256, 1, 1), 0, &mut acat)?;

                    if let Some(eh_mx8) = &mtp.eh_proj_mx8 {
                        let mut acv = KArgs::new();
                        acv.v(dp(&ws.mtp_cat)).v(dp(&ws.mtp_cat_f16)).v((n_feed * 2 * d) as i32);
                        self.k.launch("ling32_bf16_to_f16", ((n_feed * 2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
                        eh_mx8.gemm(self.k, dp(&ws.mtp_cat_f16), 0, dp(&ws.mtp_h), 0, 0, n_feed, 0)?;
                    } else {
                        mtp.eh_proj.gemm(self.k, 0, dp(&ws.mtp_cat), dp(&ws.mtp_h), 0, 0, n_feed, 0)?;
                    }

                    let mut an1 = KArgs::new();
                    an1.v(dp(&ws.mtp_h)).v(dp(&mtp.input_norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
                        .v(n_feed as i32).v(d as i32).v(self.cfg.rms_norm_eps);
                    self.k.launch("ling32_rmsnorm", (n_feed as u32, 1, 1), (256, 1, 1), 0, &mut an1)?;

                    mtp.attn.kv_a_proj.gemm(self.k, dp(&ws.norm_f16), dp(&ws.norm_bf16), dp(&ws.mla_kv_a), 0, 0, n_feed, 0)?;

                    for j in 0..n_feed {
                        let (kv_ptr, sc_ptr) = lanes[feed_lids[j]].mtp_kv_ptrs();
                        let (kv_bf16, kv_u8) = if self.kv_mode == KvMode::Bf16 { (kv_ptr, 0u64) } else { (0u64, kv_ptr) };
                        let mut ap = KArgs::new();
                        ap.v(dp(&ws.mla_kv_a) + (j * 576 * 2) as u64)
                            .v(dp(&mtp.attn.kv_a_norm))
                            .v(kv_bf16)
                            .v(kv_u8)
                            .v(sc_ptr)
                            .v(dp(&ws.cache_pos) + (j * 4) as u64)
                            .v(dp(&ws.pos_3d) + (j * 12) as u64)
                            .v(1i32)
                            .v(self.cfg.rms_norm_eps)
                            .v(self.cfg.rope_theta as f32)
                            .v(i32::from(self.cfg.rope_interleave))
                            .v(self.kv_mode.as_i32());
                        self.k.launch("ling32_mla_prep_kv_only", (1, 1, 1), (512, 1, 1), 0, &mut ap)?;
                    }
                }
                for (i, &lid) in lane_ids.iter().enumerate() {
                    self.k.dtod_async(dp(&lanes[lid].last_hidden), dp(&ws.h) + (i * d * 2) as u64, d * 2)?;
                    lanes[lid].last_pos_3d = pos_3d[i];
                    lanes[lid].pos += 1;
                }
                if ws.last_lazy {
                    // Restore `ws.norm_bf16[0..b]` in case Certified Lazy LM Head hits rare overflow fallback.
                    self.k.dtod_async(dp(&ws.norm_bf16), dp(&ws.h), b * d * 2)?;
                }
            } else {
                for (i, &lid) in lane_ids.iter().enumerate() {
                    self.k.dtod_async(dp(&lanes[lid].last_hidden), dp(&ws.norm_bf16) + (i * d * 2) as u64, d * 2)?;
                    lanes[lid].last_pos_3d = pos_3d[i];
                    lanes[lid].pos += 1;
                }
            }
        } else {
            for (i, &lid) in lane_ids.iter().enumerate() {
                self.k.dtod_async(dp(&lanes[lid].last_hidden), dp(&ws.norm_bf16) + (i * d * 2) as u64, d * 2)?;
                lanes[lid].last_pos_3d = pos_3d[i];
                lanes[lid].pos += 1;
            }
        }

        // Apply sparse OpenAI penalties in-place on `ws.logits` if any lane has non-default penalties.
        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }

        // Sample each active lane (fast batch path when all greedy & no penalties, else per-row heterogeneous sampling)
        if all_greedy {
            self.sample_rows_filtered(ws, b, 0.0, 1.0, 0.0, 0, 0, 0)
        } else {
            let mut out = Vec::with_capacity(b);
            for i in 0..b {
                let mp = min_ps.get(i).copied().unwrap_or(0.0);
                let tok = self.sample_row(ws, i, temps[i], top_ps[i], mp, top_ks[i], seeds[i], lanes[lane_ids[i]].pos)?;
                out.push(tok);
            }
            Ok(out)
        }
    }

    /// Commit speculative verification after accepting `accepted` draft tokens (`0..=draft_len`):
    /// 1. Single-kernel vectorized `float4` KDA state + conv rollback (`ling32_kda_rollback_all`)
    /// 2. Populate Layer-42 `lane.mtp_kv` for all `kept = accepted + 1` accepted tokens with exact 42-layer hidden states
    /// 3. Update `lane.last_hidden` (post-`model.norm`) and `lane.last_pos_3d`.
    pub fn commit_spec_rollback(
        &self,
        ws: &Work,
        lane: &mut Lane,
        p0: usize,
        accepted: usize,
        kept_ids: &[u32],
        kept_pos_3d: &[[i32; 3]],
    ) -> Result<()> {
        ensure!(accepted < MAX_VERIFY, "commit_spec_rollback: accepted={accepted} >= {MAX_VERIFY}");
        let kept = accepted + 1;
        ensure!(kept_ids.len() == kept && kept_pos_3d.len() == kept, "commit_spec_rollback kept mismatch");
        let n_kda = self.cfg.num_kda_layers();
        let nh = self.rank.nh;
        let d = self.cfg.hidden_size;
        // Skip KDA state+conv rollback completely on 100% draft acceptance (`kept == ws.last_m`):
        // `lane.kda_state` & `lane.kda_conv` already hold the exact final state!
        if kept < ws.last_m {
            let state_floats = nh * HEAD_DIM * HEAD_DIM;
            let conv_floats = 3 * nh * HEAD_DIM * 3;
            let mut arb = KArgs::new();
            arb.v(dp(&ws.kda_mid_states)).v(dp(&lane.kda_state))
                .v(dp(&ws.kda_conv_mid)).v(dp(&lane.kda_conv))
                .v(n_kda as i32).v(MAX_VERIFY as i32).v(accepted as i32)
                .v(state_floats as i32).v(conv_floats as i32);
            self.k.launch("ling32_kda_rollback_all", (n_kda as u32, 8, 1), (256, 1, 1), 0, &mut arb)?;
        }

        if self.mtp_enabled && self.w.mtp.is_some() {
            // `ws.norm_bf16[0..kept]` holds post-`model.norm` hidden states for `p0..p0+kept`;
            // `lane.last_hidden` still holds post-`model.norm` hidden state for `p0 - 1`!
            self.k.dtod_async(dp(&ws.h), dp(&ws.norm_bf16), kept * d * 2)?;
            let mut feed_ids = [0u32; MAX_VERIFY];
            let mut feed_cpos = [0i32; MAX_VERIFY];
            let mut feed_pos = [[0i32; 3]; MAX_VERIFY];
            let mut n_feed = 0usize;
            if p0 > 0 {
                self.k.dtod_async(dp(&ws.mtp_h), dp(&lane.last_hidden), d * 2)?;
                feed_ids[0] = kept_ids[0];
                feed_cpos[0] = (p0 - 1) as i32;
                feed_pos[0] = lane.last_pos_3d;
                n_feed = 1;
            }
            if accepted > 0 {
                self.k.dtod_async(dp(&ws.mtp_h) + (n_feed * d * 2) as u64, dp(&ws.h), accepted * d * 2)?;
                for i in 0..accepted {
                    feed_ids[n_feed + i] = kept_ids[i + 1];
                    feed_cpos[n_feed + i] = (p0 + i) as i32;
                    feed_pos[n_feed + i] = kept_pos_3d[i];
                }
                n_feed += accepted;
            }
            if n_feed > 0 {
                self.mtp_feed_kv_batch(
                    ws, lane, dp(&ws.mtp_h),
                    &feed_ids[..n_feed], &feed_cpos[..n_feed], &feed_pos[..n_feed],
                )?;
            }
            self.k.dtod_async(dp(&lane.last_hidden), dp(&ws.h) + (accepted * d * 2) as u64, d * 2)?;
        } else {
            self.k.dtod_async(dp(&lane.last_hidden), dp(&ws.norm_bf16) + (accepted * d * 2) as u64, d * 2)?;
        }
        lane.last_pos_3d = kept_pos_3d[accepted];
        lane.pos = p0 + kept;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mtp_step_body_v2(
        &self,
        ws: &mut Work,
        lane: &Lane,
        mtp: &crate::ling32::gpu::weights::MtpWeights,
        step_idx: usize,
        filtered: bool,
        n_splits: usize,
        sparse_recent: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let cur_h_ptr = if step_idx == 0 { dp(&lane.last_hidden) } else { dp(&ws.mtp_next_h) };

        // 0. Device-resident step metadata & token chaining (zero H2D between steps!)
        let mut aset = KArgs::new();
        aset.v(dp(&ws.mtp_meta))
            .v(dp(&ws.mtp_draft_ids))
            .v(dp(&ws.ids))
            .v(dp(&ws.pos_3d))
            .v(dp(&ws.cache_pos))
            .v(dp(&ws.seq_lens))
            .v(step_idx as i32);
        self.k.launch("ling32_mtp_step_setup", (1, 1, 1), (32, 1, 1), 0, &mut aset)?;

        let mut ae = KArgs::new();
        ae.v(dp(&self.w.embed)).v(dp(&ws.ids)).v(dp(&ws.norm_bf16)).v(1i32).v(d as i32);
        self.k.launch("ling32_embed_gather", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ae)?;

        let mut acat = KArgs::new();
        acat.v(dp(&ws.norm_bf16)).v(cur_h_ptr).v(dp(&mtp.enorm)).v(dp(&mtp.hnorm))
            .v(dp(&ws.mtp_cat)).v(1i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_mtp_concat_norm", (1, 1, 1), (256, 1, 1), 0, &mut acat)?;

        if let Some(eh_mx8) = &mtp.eh_proj_mx8 {
            let mut acv = KArgs::new();
            acv.v(dp(&ws.mtp_cat)).v(dp(&ws.mtp_cat_f16)).v((2 * d) as i32);
            self.k.launch("ling32_bf16_to_f16", ((2 * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut acv)?;
            eh_mx8.gemm(self.k, dp(&ws.mtp_cat_f16), 0, dp(&ws.mtp_h), 0, 0, 1, 0)?;
        } else {
            mtp.eh_proj.gemm(self.k, 0, dp(&ws.mtp_cat), dp(&ws.mtp_h), 0, 0, 1, 0)?;
        }

        let mut an1 = KArgs::new();
        an1.v(dp(&ws.mtp_h)).v(dp(&mtp.input_norm)).v(dp(&ws.norm_bf16)).v(dp(&ws.norm_f16))
            .v(1i32).v(d as i32).v(self.cfg.rms_norm_eps);
        self.k.launch("ling32_rmsnorm", (1, 1, 1), (256, 1, 1), 0, &mut an1)?;
        let (mtp_kv, mtp_sc) = lane.mtp_kv_ptrs();
        self.run_mla(ws, &mtp.attn, mtp_kv, mtp_sc, 1, n_splits, false, 0, 0, true, sparse_recent, false)?;

        self.res_add_rmsnorm_maybe_reduce(
            dp(&ws.mtp_h), dp(&ws.red_f32), dp(&mtp.post_attn_norm),
            dp(&ws.norm_bf16), dp(&ws.norm_f16), 1, true,
        )?;

        self.run_mlp(ws, &mtp.mlp, 1, 0, 0, true)?;
        // Write post-`final_norm` hidden state into `ws.mtp_next_h` (BF16, fed to next recursive MTP step!)
        // and `ws.norm_f16` (F16, fed to NVFP4 / MXFP8 draft LM head), consumer-fused with TP collect!
        self.res_add_rmsnorm_maybe_reduce(
            dp(&ws.mtp_h), dp(&ws.red_f32), dp(&mtp.final_norm),
            dp(&ws.mtp_next_h), dp(&ws.norm_f16), 1, true,
        )?;
        if let Some(lm_nv4) = &self.w.lm_head_nv4 {
            lm_nv4.gemm_m1(self.k, dp(&ws.norm_f16), dp(&ws.logits))?;
        } else if let Some(lm_mx8) = &self.w.lm_head_mx8 {
            lm_mx8.gemm(self.k, dp(&ws.norm_f16), 0, 0, dp(&ws.logits), 0, 1, 1)?;
        } else {
            self.w.lm_head.gemm(self.k, 0, dp(&ws.mtp_next_h), 0, dp(&ws.logits), 0, 1, 1)?;
        }

        // 100% device-resident vocab-parallel draft selection + exact confidence (inside the MTP CUDA graph!).
        let world = self.tp.as_ref().map_or(1, |tp| tp.x.world);
        let rank = self.tp.as_ref().map_or(0, |tp| tp.x.rank);
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        if filtered {
            let mut atk = KArgs::new();
            atk.v(dp(&ws.logits))
                .v(dp(&ws.vp_tk_ag))
                .v(1i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(rank as i32);
            self.k.launch("ling32_vp_topk64_packed", (1, 1, 1), (256, 1, 1), 0, &mut atk)?;
            if world > 1 {
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * 512, 512)).collect();
                self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, dp(&ws.vp_tk_ag), &spans)?;
            }
            let mut am = KArgs::new();
            am.v(dp(&ws.vp_tk_ag))
                .v(dp(&ws.mtp_meta))
                .v(0u64)
                .v(dp(&ws.mtp_draft_ids))
                .v(dp(&ws.mtp_draft_confs))
                .v(dp(&ws.mtp_pair_dev))
                .v(1i32)
                .v(world as i32)
                .v(step_idx as i32)
                .v(0.0f32)
                .v(1.0f32)
                .v(0.0f32)
                .v(0i32)
                .v(0u64)
                .v(0u64);
            self.k.launch("ling32_vp_merge_topk64", (1, 1, 1), (256, 1, 1), 0, &mut am)?;
        } else {
            let mut ap = KArgs::new();
            ap.v(dp(&ws.logits))
                .v(dp(&ws.mtp_meta))
                .v(dp(&ws.mtp_vp_ag))
                .v(vn as i32)
                .v(v0 as i32)
                .v(rank as i32)
                .v(step_idx as i32);
            self.k.launch("ling32_mtp_vp_local_pick", (1, 1, 1), (256, 1, 1), 0, &mut ap)?;
            if world > 1 {
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * 32, 32)).collect();
                self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, dp(&ws.mtp_vp_ag), &spans)?;
            }
            let mut am = KArgs::new();
            am.v(dp(&ws.mtp_vp_ag))
                .v(dp(&ws.mtp_meta))
                .v(dp(&ws.mtp_draft_ids))
                .v(dp(&ws.mtp_draft_confs))
                .v(dp(&ws.mtp_pair_dev))
                .v(world as i32)
                .v(step_idx as i32);
            self.k.launch("ling32_mtp_vp_merge_pick", (1, 1, 1), (32, 1, 1), 0, &mut am)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_draft_dds_inner(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        anchor: u32,
        max_steps: usize,
        start_pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        use_dds: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let Some(mtp) = &self.w.mtp else { return Ok((Vec::new(), Vec::new())) };
        if p0 == 0 || max_steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let cap = max_steps.min(MAX_MTP_STEPS);
        let inv_t = if temperature > 1e-5 { 1.0f32 / temperature } else { 0.0f32 };
        let filtered = temperature > 1e-5 && (top_k > 0 || top_p < 0.9999 || min_p > 0.0);

        // Single 64-byte pinned H2D upload per round — zero host uploads between recursive steps!
        let meta_words: [u32; 16] = [
            anchor,
            p0 as u32,
            lane.last_pos_3d[0] as u32,
            lane.last_pos_3d[1] as u32,
            lane.last_pos_3d[2] as u32,
            start_pos_3d[0] as u32,
            start_pos_3d[1] as u32,
            start_pos_3d[2] as u32,
            inv_t.to_bits(),
            top_p.to_bits(),
            top_k as u32,
            (seed & 0xFFFF_FFFF) as u32,
            (seed >> 32) as u32,
            min_p.to_bits(),
            0,
            0,
        ];
        ws.pf_pacer.upload_mtp_meta(self.k, &meta_words, dp(&ws.mtp_meta))?;

        let mut drafts = Vec::with_capacity(cap);
        let mut confs = Vec::with_capacity(cap);
        let mut cum_p = 1.0f64;
        let can_graph = ws.graphs.failed.is_none() && self.tp.as_ref().map_or(true, |tp| tp.x.can_graph());

        for s in 0..cap {
            let kv_slot = p0 - 1 + s;
            if kv_slot >= lane.max_seq_len {
                break;
            }
            let sparse_recent = self.sparse_kv_mode.mtp_recent(kv_slot + 1);
            let eff_kv = if sparse_recent > 0 { (64 + sparse_recent).min(kv_slot + 1) } else { kv_slot + 1 };
            let n_splits = mla_splits_bucket(eff_kv);
            let mut ran_graph = false;

            if can_graph && ws.graphs.failed.is_none() {
                let key = (s, filtered, n_splits, sparse_recent, dp(&lane.kda_state));
                let st = self.k.stream.get();
                if let Some((exec, _)) = ws.graphs.mtp.get_for_replay(&key) {
                    self.k.bind_ctx()?;
                    let r = unsafe { sys::cuGraphLaunch(exec, st) };
                    ensure!(r == sys::CUresult::CUDA_SUCCESS, "ling32 mtp cuGraphLaunch(s={s}): {r:?}");
                    ws.graphs.replays += 1;
                    ran_graph = true;
                } else if !ws.graphs.mtp_seen.insert(key) {
                    self.k.sync()?;
                    self.k.bind_ctx()?;
                    let mut graph: sys::CUgraph = std::ptr::null_mut();
                    let r0 = unsafe {
                        sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                    };
                    let body_res = if r0 != sys::CUresult::CUDA_SUCCESS {
                        Err(anyhow!("mtp cuStreamBeginCapture: {r0:?}"))
                    } else {
                        self.launch_mtp_step_body_v2(ws, lane, mtp, s, filtered, n_splits, sparse_recent)
                    };
                    let r1 = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                    let cap_res = body_res.and_then(|_| {
                        if r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                            Ok(())
                        } else {
                            Err(anyhow!("mtp cuStreamEndCapture: {r1:?}"))
                        }
                    });
                    match cap_res {
                        Ok(()) => {
                            let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                            let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                            if ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null() {
                                ws.graphs.mtp.insert(key, exec, (), 0);
                                ws.graphs.captures += 1;
                                let rl = unsafe { sys::cuGraphLaunch(exec, st) };
                                ensure!(rl == sys::CUresult::CUDA_SUCCESS, "ling32 mtp cuGraphLaunch(s={s}): {rl:?}");
                                ws.graphs.replays += 1;
                                ran_graph = true;
                            } else {
                                ws.graphs.failed = Some(format!("mtp cuGraphInstantiate: {ri:?}"));
                            }
                        }
                        Err(e) => {
                            if !graph.is_null() {
                                unsafe { let _ = sys::cuGraphDestroy(graph); }
                            }
                            ws.graphs.failed = Some(format!("{e:#}"));
                        }
                    }
                }
            }
            if !ran_graph {
                self.launch_mtp_step_body_v2(ws, lane, mtp, s, filtered, n_splits, sparse_recent)?;
            }

            // Stream-ordered 8-byte pinned D2H + event_wait (hybrid sleep-then-poll, zero driver spin).
            ws.pf_pacer.read_mtp_pair_async(self.k, s, dp(&ws.mtp_pair_dev))?;
            let (tok_s, conf_s) = ws.pf_pacer.wait_mtp_pair(s)?;
            drafts.push(tok_s);
            confs.push(conf_s);

            if use_dds && s + 1 < cap {
                if self.cfg.eos_token_ids.contains(&tok_s) {
                    break;
                }
                cum_p *= lane.dds_cal.predict(s, conf_s);
                if cum_p < DDS_CONF_TARGET {
                    break;
                }
            }
        }
        Ok((drafts, confs))
    }

    /// NextN v2: Device-chained Layer-42 MTP drafting with calibrated per-step confidence early-stop (`Ling32DdsCal`).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_dds(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        anchor: u32,
        max_steps: usize,
        start_pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.mtp_draft_dds_inner(ws, lane, p0, anchor, max_steps, start_pos_3d, temperature, top_p, min_p, top_k, seed, true)
    }

    /// Fixed-depth MTP drafting (backward-compatible wrapper for `Op::MtpDraft`).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_steps(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        anchor: u32,
        steps: usize,
        start_pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
    ) -> Result<Vec<u32>> {
        Ok(self.mtp_draft_dds_inner(ws, lane, p0, anchor, steps, start_pos_3d, temperature, top_p, min_p, top_k, seed, false)?.0)
    }

    /// NextN v2: Fused Verify -> 1-RTT GPU Sample -> Deterministic DDS Calibration -> Rollback/Commit.
    /// Identical execution on head and every worker rank (eliminates `SpecCommit` TCP round-trip).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        ids: &[u32],
        pos_3d: &[[i32; 3]],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
        rem_new: usize,
        mtp_confs: &[f32],
        pen: Option<&crate::sampler::SparsePenalties>,
    ) -> Result<SpecRoundOut> {
        ensure!(!ids.is_empty() && ids.len() <= MAX_VERIFY && pos_3d.len() == ids.len(), "verify_and_commit invalid len={}", ids.len());
        lane.pos = p0;
        self.forward_tokens(ws, lane, ids, pos_3d, &[], true, true, temperature <= 1e-5 && pen.is_none())?;
        if let Some(sp) = pen {
            self.apply_penalties_sparse(ws, sp)?;
        }
        let verified = self.sample_rows_filtered(ws, ids.len(), temperature, top_p, min_p, top_k, seed, pos0)?;

        let drafts = &ids[1..];
        let mut accepted = 0usize;
        let mut bonus = ids[0];
        let mut hit_stop = false;
        let mut emitted = Vec::with_capacity(ids.len());
        for (i, &t_out) in verified.iter().enumerate() {
            if i < drafts.len() && t_out == drafts[i] {
                accepted += 1;
                emitted.push(t_out);
                if self.cfg.eos_token_ids.contains(&t_out) || emitted.len() >= rem_new {
                    hit_stop = true;
                    break;
                }
            } else {
                bonus = t_out;
                emitted.push(t_out);
                if self.cfg.eos_token_ids.contains(&t_out) || emitted.len() >= rem_new {
                    hit_stop = true;
                }
                break;
            }
        }

        // Deterministic unbiased conditional DDS calibration update (identical across all TP ranks!).
        let raw_len = mtp_confs.len().min(drafts.len());
        if raw_len > 0 {
            let acc_mtp = accepted.min(raw_len);
            for i in 0..acc_mtp {
                lane.dds_cal.observe(i, mtp_confs[i], true);
            }
            if !hit_stop && accepted < raw_len {
                lane.dds_cal.observe(accepted, mtp_confs[accepted], false);
            }
        }

        let commit_acc = accepted.min(drafts.len());
        self.commit_spec_rollback(ws, lane, p0, commit_acc, &ids[..=commit_acc], &pos_3d[..=commit_acc])?;
        Ok(SpecRoundOut {
            drafted: drafts.len(),
            accepted,
            bonus,
            emitted,
            hit_stop,
        })
    }

    /// NextN v2: Full fused 1-RPC MTP round (DDS Draft -> Verify -> 1-RTT GPU Sample -> Calibrate -> Rollback/Commit).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_round_fused(
        &self,
        ws: &mut Work,
        lane: &mut Lane,
        p0: usize,
        anchor: u32,
        max_steps: usize,
        start_pos_3d: [i32; 3],
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        rem_new: usize,
    ) -> Result<SpecRoundOut> {
        let (drafts, confs) = self.mtp_draft_dds(
            ws, lane, p0, anchor, max_steps, start_pos_3d,
            temperature, top_p, min_p, top_k, seed,
        )?;
        let m_len = 1 + drafts.len();
        let mut v_ids = Vec::with_capacity(m_len);
        v_ids.push(anchor);
        v_ids.extend_from_slice(&drafts);
        let mut v_pos = Vec::with_capacity(m_len);
        for i in 0..m_len {
            let d3 = i as i32;
            v_pos.push([start_pos_3d[0] + d3, start_pos_3d[1] + d3, start_pos_3d[2] + d3]);
        }
        self.verify_and_commit(
            ws, lane, p0, &v_ids, &v_pos,
            temperature, top_p, min_p, top_k, seed, p0 + 1, rem_new, &confs, None,
        )
    }

    /// Apply sparse in-place OpenAI repetition / frequency / presence penalties to `ws.logits[0..sp.rows, 0..vn]`.
    pub fn apply_penalties_sparse(&self, ws: &Work, sp: &crate::sampler::SparsePenalties) -> Result<()> {
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        let mut h_rows = Vec::new();
        let mut h_cols = Vec::new();
        let mut h_cnts = Vec::new();
        for &(r, gid, cnt) in &sp.entries {
            let g = gid as usize;
            if g >= v0 && g < v0 + vn && (r as usize) < sp.rows {
                h_rows.push(r as u32);
                h_cols.push((g - v0) as u32);
                h_cnts.push(cnt);
            }
        }
        if h_rows.is_empty() {
            return Ok(());
        }
        let d_rows = self.dev.htod_sync_copy(&h_rows)?;
        let d_cols = self.dev.htod_sync_copy(&h_cols)?;
        let d_cnts = self.dev.htod_sync_copy(&h_cnts)?;
        let d_rep = self.dev.htod_sync_copy(&sp.rep)?;
        let d_freq = self.dev.htod_sync_copy(&sp.freq)?;
        let d_pres = self.dev.htod_sync_copy(&sp.pres)?;
        let n = h_rows.len();
        let mut a = KArgs::new();
        a.v(dp(&ws.logits))
            .v(dp(&d_rows))
            .v(dp(&d_cols))
            .v(dp(&d_cnts))
            .v(dp(&d_rep))
            .v(dp(&d_freq))
            .v(dp(&d_pres))
            .v(n as i32)
            .v(vn as i32);
        self.k.launch("ling32_apply_penalties_sparse", (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut a)?;
        self.k.sync()?;
        Ok(())
    }

    /// Apply per-row JSON-schema allowed-token bitsets to `ws.logits[0..rows, 0..vn]`.
    pub fn apply_schema_mask(&self, ws: &Work, rows: usize, words: &[u32], nw: usize, flags: &[i32]) -> Result<()> {
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        let d_words = self.dev.htod_sync_copy(words)?;
        let d_flags = self.dev.htod_sync_copy(flags)?;
        let mut a = KArgs::new();
        a.v(dp(&ws.logits))
            .v(dp(&d_words))
            .v(dp(&d_flags))
            .v(nw as i32)
            .v(vn as i32)
            .v(v0 as i32);
        self.k.launch("ling32_apply_schema_mask", (vn.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0, &mut a)?;
        self.k.sync()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_row(
        &self,
        ws: &Work,
        row_idx: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<u32> {
        let row_ptr = dp(&ws.logits) + (row_idx * self.rank.vn * 4) as u64;
        Ok(self.sample_rows_ptr(ws, row_ptr, 1, temperature, top_p, min_p, top_k, seed, pos0)?[0])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_last_row(
        &self,
        ws: &Work,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<u32> {
        self.sample_row(ws, ws.last_m.saturating_sub(1), temperature, top_p, min_p, top_k, seed, pos0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_rows_filtered(
        &self,
        ws: &Work,
        n_rows: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<Vec<u32>> {
        self.sample_rows_ptr(ws, dp(&ws.logits), n_rows, temperature, top_p, min_p, top_k, seed, pos0)
    }

    /// 1-RTT GPU vocab-parallel sampling (`all_gather_bytes` + GPU bitonic-sort/rank-reduce + 1 pinned D2H + 1 sync).
    /// Zero host H2D round-trips and zero CPU top-64 sorting; preserves 100% bit-exact Certified Lazy LM Head fallback!
    #[allow(clippy::too_many_arguments)]
    fn sample_rows_ptr(
        &self,
        ws: &Work,
        logits_ptr: u64,
        n_rows: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        seed: u64,
        pos0: usize,
    ) -> Result<Vec<u32>> {
        ensure!(n_rows >= 1 && n_rows <= MAX_VERIFY, "sample_rows: n_rows={n_rows} out of 1..={MAX_VERIFY}");
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        let world = self.tp.as_ref().map_or(1, |tp| tp.x.world);
        let rank = self.tp.as_ref().map_or(0, |tp| tp.x.rank);
        let pin = ws.pf_pacer.vp_out_pin();

        if temperature > 1e-5 && (top_k > 0 || top_p < 0.9999 || min_p > 0.0) {
            let mut atk = KArgs::new();
            atk.v(logits_ptr)
                .v(dp(&ws.vp_tk_ag))
                .v(n_rows as i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(rank as i32);
            self.k.launch("ling32_vp_topk64_packed", (n_rows as u32, 1, 1), (256, 1, 1), 0, &mut atk)?;
            if world > 1 {
                let span_b = n_rows * 512;
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * span_b, span_b)).collect();
                self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, dp(&ws.vp_tk_ag), &spans)?;
            }
            let mut am = KArgs::new();
            am.v(dp(&ws.vp_tk_ag))
                .v(0u64)
                .v(dp(&ws.vp_out_ids))
                .v(0u64)
                .v(0u64)
                .v(0u64)
                .v(n_rows as i32)
                .v(world as i32)
                .v(0i32)
                .v(1.0f32 / temperature)
                .v(top_p)
                .v(min_p)
                .v(top_k as i32)
                .v(seed)
                .v(pos0 as u64);
            self.k.launch("ling32_vp_merge_topk64", (n_rows as u32, 1, 1), (256, 1, 1), 0, &mut am)?;
            self.k.dtoh_async_raw(dp(&ws.vp_out_ids), pin as *mut std::ffi::c_void, n_rows * 4)?;
            self.k.sync()?;
            return Ok(unsafe { std::slice::from_raw_parts(pin, n_rows).to_vec() });
        }

        let inv_t = if temperature > 1e-5 { 1.0 / temperature } else { 0.0 };
        let stride_u32 = ((2 * n_rows + 1) + 3) & !3;
        let span_b = stride_u32 * 4;
        let check_lazy = inv_t == 0.0 && ws.last_lazy && logits_ptr == dp(&ws.logits);

        let run_packed = |lazy_ptr: u64| -> Result<()> {
            let mut a = KArgs::new();
            a.v(logits_ptr)
                .v(lazy_ptr)
                .v(dp(&ws.vp_ag))
                .v(n_rows as i32)
                .v(vn as i32)
                .v(v0 as i32)
                .v(rank as i32)
                .v(stride_u32 as i32)
                .v(inv_t)
                .v(seed)
                .v(pos0 as u64);
            self.k.launch("ling32_vp_sample_rows_packed", (n_rows as u32, 1, 1), (256, 1, 1), 0, &mut a)?;
            if world > 1 {
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * span_b, span_b)).collect();
                self.tp.as_ref().unwrap().x.all_gather_bytes(&self.dev, dp(&ws.vp_ag), &spans)?;
            }
            let mut ar = KArgs::new();
            ar.v(dp(&ws.vp_ag))
                .v(dp(&ws.vp_out_ids))
                .v(n_rows as i32)
                .v(world as i32)
                .v(stride_u32 as i32);
            self.k.launch("ling32_vp_sample_reduce_ranks", (1, 1, 1), (32, 1, 1), 0, &mut ar)?;
            self.k.dtoh_async_raw(dp(&ws.vp_out_ids), pin as *mut std::ffi::c_void, (n_rows + 1) * 4)?;
            self.k.sync()
        };

        run_packed(if check_lazy { dp(&ws.lazy_cand_cnt) } else { 0u64 })?;
        // Certified Lazy LM Head exactness guard: overflow flag was OR-reduced across ALL ranks so
        // every rank takes the exact full BF16 `lm_head` fallback in 100% lockstep!
        let overflow = unsafe { *pin.add(n_rows) } != 0;
        if check_lazy && overflow {
            self.w.lm_head.gemm(self.k, 0, dp(&ws.norm_bf16), 0, dp(&ws.logits), 0, n_rows, 1)?;
            run_packed(0u64)?;
        }
        Ok(unsafe { std::slice::from_raw_parts(pin, n_rows).to_vec() })
    }

    pub fn sample_rows(&self, ws: &Work, n_rows: usize, temperature: f32, seed: u64, pos0: usize) -> Result<Vec<u32>> {
        self.sample_rows_filtered(ws, n_rows, temperature, 1.0, 0.0, 0, seed, pos0)
    }

    pub fn sample_rows_greedy(&self, ws: &Work, n_rows: usize) -> Result<Vec<u32>> {
        self.sample_rows_filtered(ws, n_rows, 0.0, 1.0, 0.0, 0, 0, 0)
    }

    pub fn new_snap(&self, lane: &Lane) -> Result<prefix::Snap> {
        prefix::Snap::alloc(&self.dev, lane)
    }
    pub fn snap_save(&self, lane: &Lane, snap: &mut prefix::Snap) -> Result<()> {
        snap.save(self.k, lane)
    }
    pub fn snap_restore(&self, lane: &mut Lane, snap: &prefix::Snap, pos: usize) -> Result<()> {
        lane.dds_cal.reset();
        snap.restore(self.k, lane, pos)
    }

    /// Compute vocab-parallel LM head directly from post-`model.norm` `lane.last_hidden` (exact-prompt prefix cache hit).
    pub fn logits_from_last_hidden(&self, ws: &mut Work, lane: &Lane) -> Result<()> {
        self.w.lm_head.gemm(self.k, 0, dp(&lane.last_hidden), 0, dp(&ws.logits), 0, 1, 1)?;
        ws.last_m = 1;
        ws.last_lazy = false;
        Ok(())
    }
}

#[cfg(test)]
#[inline]
fn l32_splitmix64_host(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Balanced contiguous row partitioning across `world` ranks (`base` or `base + 1` rows/rank).
pub(crate) fn balanced_row_blocks(rows: usize, world: usize) -> Vec<(usize, usize)> {
    let w = world.max(1);
    let base = rows / w;
    let rem = rows % w;
    let mut out = Vec::with_capacity(w);
    let mut cur = 0usize;
    for r in 0..w {
        let len = base + usize::from(r < rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

#[cfg(test)]
mod sp_tests {
    use super::*;
    use crate::ling32::pack::{dequant_mxfp8, dequant_nvfp4, mx8_frag_into, nv4_frag_into};

    #[test]
    fn balanced_row_blocks_non_empty_for_all_sp_prefill_lengths() {
        for world in [2usize, 3, 4, 6, 8] {
            for m in (MAX_VERIFY + 1)..=MAX_CHUNK {
                let blocks = balanced_row_blocks(m, world);
                assert_eq!(blocks.len(), world);
                assert_eq!(blocks[0].0, 0);
                assert_eq!(blocks[world - 1].1, m);
                for r in 0..world {
                    let (a, b) = blocks[r];
                    assert!(b > a, "empty block at world={world} m={m} rank={r}: {blocks:?}");
                    if r + 1 < world {
                        assert_eq!(b, blocks[r + 1].0);
                    }
                }
            }
        }
    }

    #[test]
    fn wave1_fused_kernels_and_rollback_are_bit_exact() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;

        let (m, d) = (19usize, 2560usize);
        let mut h_init = vec![0u16; m * d];
        let mut delta = vec![0.0f32; m * d];
        let mut norm_w = vec![0u16; d];
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / 16777216.0 - 0.5) * 2.0
        };
        for x in &mut h_init { *x = half::bf16::from_f32(nxt()).to_bits(); }
        for x in &mut delta { *x = nxt() * 0.25; }
        for x in &mut norm_w { *x = half::bf16::from_f32(0.5 + nxt() * 0.5).to_bits(); }

        let d_h1 = dev.htod_sync_copy(&h_init)?;
        let d_h2 = dev.htod_sync_copy(&h_init)?;
        let d_del = dev.htod_sync_copy(&delta)?;
        let d_nw = dev.htod_sync_copy(&norm_w)?;
        let d_yb1 = dev.alloc_zeros::<u16>(m * d)?;
        let d_yf1 = dev.alloc_zeros::<u16>(m * d)?;
        let d_yb2 = dev.alloc_zeros::<u16>(m * d)?;
        let d_yf2 = dev.alloc_zeros::<u16>(m * d)?;

        let mut a1 = KArgs::new();
        a1.v(dp(&d_h1)).v(dp(&d_del)).v((m * d) as i32);
        k.launch("ling32_residual_add_f32", ((m * d).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut a1)?;
        let mut a2 = KArgs::new();
        a2.v(dp(&d_h1)).v(dp(&d_nw)).v(dp(&d_yb1)).v(dp(&d_yf1)).v(m as i32).v(d as i32).v(1e-6f32);
        k.launch("ling32_rmsnorm", (m as u32, 1, 1), (256, 1, 1), 0, &mut a2)?;

        let mut af = KArgs::new();
        af.v(dp(&d_h2)).v(dp(&d_del)).v(dp(&d_nw)).v(dp(&d_yb2)).v(dp(&d_yf2)).v(m as i32).v(d as i32).v(1e-6f32);
        k.launch("ling32_res_add_rmsnorm", (m as u32, 1, 1), (256, 1, 1), 0, &mut af)?;
        k.sync()?;

        assert_eq!(dev.dtoh_sync_copy(&d_h1)?, dev.dtoh_sync_copy(&d_h2)?);
        assert_eq!(dev.dtoh_sync_copy(&d_yb1)?, dev.dtoh_sync_copy(&d_yb2)?);
        assert_eq!(dev.dtoh_sync_copy(&d_yf1)?, dev.dtoh_sync_copy(&d_yf2)?);

        let (cm, c) = (7usize, 512usize);
        let xq: Vec<u16> = (0..cm * c).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let xk: Vec<u16> = (0..cm * c).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let xv: Vec<u16> = (0..cm * c).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let wq: Vec<u16> = (0..c * 4).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let wk: Vec<u16> = (0..c * 4).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let wv: Vec<u16> = (0..c * 4).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let st_init: Vec<f32> = (0..3 * c * 3).map(|_| nxt()).collect();

        let d_xq = dev.htod_sync_copy(&xq)?;
        let d_xk = dev.htod_sync_copy(&xk)?;
        let d_xv = dev.htod_sync_copy(&xv)?;
        let d_wq = dev.htod_sync_copy(&wq)?;
        let d_wk = dev.htod_sync_copy(&wk)?;
        let d_wv = dev.htod_sync_copy(&wv)?;
        let d_st_fused = dev.htod_sync_copy(&st_init)?;
        let d_conv_mid = dev.alloc_zeros::<f32>(cm * 3 * c * 3)?;
        let d_yq_f = dev.alloc_zeros::<u16>(cm * c)?;
        let d_yk_f = dev.alloc_zeros::<u16>(cm * c)?;
        let d_yv_f = dev.alloc_zeros::<u16>(cm * c)?;

        let mut acx = KArgs::new();
        acx.v(dp(&d_xq)).v(dp(&d_xk)).v(dp(&d_xv))
            .v(dp(&d_wq)).v(dp(&d_wk)).v(dp(&d_wv))
            .v(dp(&d_st_fused)).v(dp(&d_conv_mid))
            .v(dp(&d_yq_f)).v(dp(&d_yk_f)).v(dp(&d_yv_f))
            .v(cm as i32).v(c as i32).v(1i32);
        k.launch("ling32_kda_conv1d_x3", (c.div_ceil(64) as u32, 3, 1), (64, 1, 1), 0, &mut acx)?;

        let keep = 3usize;
        let d_st_ref = dev.htod_sync_copy(&st_init)?;
        let d_yq_r = dev.alloc_zeros::<u16>(keep * c)?;
        let d_yk_r = dev.alloc_zeros::<u16>(keep * c)?;
        let d_yv_r = dev.alloc_zeros::<u16>(keep * c)?;
        for (si, (xp, wp, yp)) in [
            (dp(&d_xq), dp(&d_wq), dp(&d_yq_r)),
            (dp(&d_xk), dp(&d_wk), dp(&d_yk_r)),
            (dp(&d_xv), dp(&d_wv), dp(&d_yv_r)),
        ].into_iter().enumerate() {
            let mut ar = KArgs::new();
            ar.v(xp).v(wp).v(dp(&d_st_ref) + (si * c * 3 * 4) as u64).v(0u64).v(yp).v(keep as i32).v(c as i32);
            k.launch("ling32_kda_conv1d", (c.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut ar)?;
        }
        k.sync()?;
        let mid_all = dev.dtoh_sync_copy(&d_conv_mid)?;
        let st_ref = dev.dtoh_sync_copy(&d_st_ref)?;
        let slot = keep - 1;
        assert_eq!(&mid_all[slot * 3 * c * 3..(slot + 1) * 3 * c * 3], &st_ref[..]);
        assert_eq!(&dev.dtoh_sync_copy(&d_yq_f)?[..keep * c], &dev.dtoh_sync_copy(&d_yq_r)?[..]);
        assert_eq!(&dev.dtoh_sync_copy(&d_yk_f)?[..keep * c], &dev.dtoh_sync_copy(&d_yk_r)?[..]);
        assert_eq!(&dev.dtoh_sync_copy(&d_yv_f)?[..keep * c], &dev.dtoh_sync_copy(&d_yv_r)?[..]);

        let (sm, vn, v0, pos0, seed) = (6usize, 4096usize, 1024usize, 77usize, 0xdeadbeef_cafebabeu64);
        let logits: Vec<f32> = (0..sm * vn).map(|_| nxt() * 4.0).collect();
        let d_log = dev.htod_sync_copy(&logits)?;
        let d_val = dev.alloc_zeros::<f32>(sm)?;
        let d_id = dev.alloc_zeros::<u32>(sm)?;
        let inv_t = 1.0f32 / 0.7f32;
        let mut ab = KArgs::new();
        ab.v(dp(&d_log)).v(dp(&d_val)).v(dp(&d_id))
            .v(sm as i32).v(vn as i32).v(v0 as i32).v(inv_t).v(seed).v(pos0 as u64);
        k.launch("ling32_vp_sample_rows", (sm as u32, 1, 1), (256, 1, 1), 0, &mut ab)?;
        k.sync()?;
        let batch_ids = dev.dtoh_sync_copy(&d_id)?;

        let d_val1 = dev.alloc_zeros::<f32>(1)?;
        let d_id1 = dev.alloc_zeros::<u32>(1)?;
        for t in 0..sm {
            let mut a1s = KArgs::new();
            a1s.v(dp(&d_log) + (t * vn * 4) as u64).v(dp(&d_val1)).v(dp(&d_id1))
                .v(1i32).v(vn as i32).v(v0 as i32).v(inv_t).v(seed).v((pos0 + t) as u64);
            k.launch("ling32_vp_sample_rows", (1, 1, 1), (256, 1, 1), 0, &mut a1s)?;
            k.sync()?;
            let got1 = dev.dtoh_sync_copy(&d_id1)?[0];
            assert_eq!(got1, batch_ids[t], "mismatch at row {t}");
        }

        let (km, kk, kda_c) = (5usize, 256usize, 128usize);
        let k32 = kk / 32;
        let x_f16: Vec<u16> = (0..km * kk).map(|_| half::f16::from_f32(nxt()).to_bits()).collect();
        let mut w_all = vec![0u8; 5 * kda_c * kk];
        let mut s_all = vec![0u8; 5 * kda_c * k32];
        for b in &mut w_all {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = ((s >> 56) as u8) & 0x77;
        }
        for b in &mut s_all {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = 124 + ((s >> 61) as u8);
        }
        let d_x = dev.htod_sync_copy(&x_f16)?;
        let d_wa = dev.htod_sync_copy(&w_all)?;
        let d_sa = dev.htod_sync_copy(&s_all)?;
        let d_q5 = dev.alloc_zeros::<u16>(km * kda_c)?;
        let d_k5 = dev.alloc_zeros::<u16>(km * kda_c)?;
        let d_v5 = dev.alloc_zeros::<u16>(km * kda_c)?;
        let d_f5 = dev.alloc_zeros::<u16>(km * kda_c)?;
        let d_g5 = dev.alloc_zeros::<u16>(km * kda_c)?;
        let mut ak5 = KArgs::new();
        ak5.v(dp(&d_wa)).v(dp(&d_sa)).v(dp(&d_x))
            .v(dp(&d_q5)).v(dp(&d_k5)).v(dp(&d_v5)).v(dp(&d_f5)).v(dp(&d_g5))
            .v(km as i32).v(kk as i32).v(kda_c as i32);
        k.launch("ling32_mx8_kda5_gemm_w1", (((5 * kda_c).div_ceil(16)) as u32, km.div_ceil(16) as u32, 1), (32, 1, 1), 0, &mut ak5)?;

        let outs5 = [&d_q5, &d_k5, &d_v5, &d_f5, &d_g5];
        let d_ref = dev.alloc_zeros::<u16>(km * kda_c)?;
        for si in 0..5 {
            let mut ar = KArgs::new();
            ar.v(dp(&d_wa) + (si * kda_c * kk) as u64)
                .v(dp(&d_sa) + (si * kda_c * k32) as u64)
                .v(dp(&d_x))
                .v(dp(&d_ref)).v(0u64).v(0u64)
                .v(km as i32).v(kk as i32).v(kda_c as i32).v(0i32);
            k.launch("ling32_mx8_gemm", (kda_c.div_ceil(64) as u32, km.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut ar)?;
            k.sync()?;
            assert_eq!(dev.dtoh_sync_copy(outs5[si])?, dev.dtoh_sync_copy(&d_ref)?, "kda5 mismatch on seg {si}");
        }
        Ok(())
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num / den.max(1e-12)).sqrt() as f32
    }

    #[test]
    fn phase3_k96_w8a8_w4a4_kda_chunk_mla_tc_and_batched_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut rng_u = 0x517c_c1b7_2722_0a95u64;
        let mut rng_f = 0x9e37_79b9_7f4a_7c15u64;
        let mut nxt_u8 = || -> u8 {
            rng_u = rng_u.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng_u >> 56) as u8
        };
        let mut nxt_f32 = || -> f32 {
            rng_f = rng_f.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng_f >> 40) as f32) / 16777216.0 - 0.5) * 2.0
        };

        // 1. Balanced TP=8 K=96 (`has_32`) parity for MXFP8 & NVFP4 vs exact CPU dequant oracle!
        {
            let (m, n, kk) = (5usize, 64usize, 96usize);
            let x_f16: Vec<u16> = (0..m * kk).map(|_| half::f16::from_f32(nxt_f32()).to_bits()).collect();
            let x_f32: Vec<f32> = x_f16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();

            // 1a. MXFP8 K=96
            let mut w_raw = vec![0u8; n * kk];
            let mut s_raw = vec![0u8; n * (kk / 32)];
            for b in &mut w_raw { *b = nxt_u8() & 0x77; }
            for b in &mut s_raw { *b = 124 + (nxt_u8() & 7); }
            let w_f32 = dequant_mxfp8(&w_raw, &s_raw, n, kk)?;
            let mut y_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..kk { acc += x_f32[r * kk + j] * w_f32[c * kk + j]; }
                    y_ref[r * n + c] = acc;
                }
            }
            let (mut wf, mut sf) = (vec![0u8; n * kk], vec![0u8; n * (kk / 32)]);
            mx8_frag_into(&w_raw, &s_raw, n, kk, &mut wf, &mut sf);
            let d_x = dev.htod_sync_copy(&x_f16)?;
            let d_w = dev.htod_sync_copy(&wf)?;
            let d_s = dev.htod_sync_copy(&sf)?;
            let d_y = dev.alloc_zeros::<f32>(m * n)?;
            let mut a = KArgs::new();
            a.v(dp(&d_w)).v(dp(&d_s)).v(dp(&d_x)).v(0u64).v(dp(&d_y)).v(0u64)
                .v(m as i32).v(kk as i32).v(n as i32).v(1i32);
            k.launch("ling32_mx8_gemm", (n.div_ceil(64) as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut a)?;
            k.sync()?;
            let y_gpu = dev.dtoh_sync_copy(&d_y)?;
            let e = rel_l2(&y_gpu, &y_ref);
            assert!(e < 1e-3, "MXFP8 K=96 rel_l2={e}");

            // 1b. NVFP4 K=96 (`ling32_nv4_moe_dn_dec` & `ling32_nv4_moe_dn_pf`)
            let mut nw_raw = vec![0u8; n * (kk / 2)];
            let mut ns_raw = vec![0u8; n * (kk / 16)];
            for b in &mut nw_raw { *b = nxt_u8(); }
            for b in &mut ns_raw { *b = (nxt_u8() & 0x3F) | 0x20; }
            let gs = 0.25f32;
            let nw_f32 = dequant_nvfp4(&nw_raw, &ns_raw, gs, n, kk)?;
            let mut ny_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..kk { acc += x_f32[r * kk + j] * nw_f32[c * kk + j]; }
                    ny_ref[r * n + c] = acc;
                }
            }
            let (mut nwf, mut nsf) = (vec![0u8; n * (kk / 2)], vec![0u8; n * (kk / 16)]);
            nv4_frag_into(&nw_raw, &ns_raw, n, kk, &mut nwf, &mut nsf);
            let d_nw = dev.htod_sync_copy(&nwf)?;
            let d_ns = dev.htod_sync_copy(&nsf)?;
            let d_gs = dev.htod_sync_copy(&[gs])?;
            let d_idxmap = dev.htod_sync_copy(&[0i32])?;
            let d_esel = dev.htod_sync_copy(&[1i32])?;
            let d_ny = dev.alloc_zeros::<f32>(m * n)?;
            let mut ad = KArgs::new();
            ad.v(dp(&d_nw)).v(dp(&d_ns)).v(dp(&d_gs)).v(dp(&d_x)).v(dp(&d_ny))
                .v(dp(&d_idxmap)).v(dp(&d_esel)).v(m as i32).v(kk as i32).v(n as i32);
            k.launch("ling32_nv4_moe_dn_dec", (n.div_ceil(64) as u32, 1, m.div_ceil(16) as u32), (128, 1, 1), 0, &mut ad)?;
            k.sync()?;
            let ny_gpu = dev.dtoh_sync_copy(&d_ny)?;
            let en = rel_l2(&ny_gpu, &ny_ref);
            assert!(en < 2e-3, "NVFP4 K=96 dec rel_l2={en}");
        }

        // 2. Native SM121a W8A8 MXFP8 (`ling32_mx8_w8a8_gemm`) & W4A4 NVFP4 (`ling32_nv4_w4a4_moe_dn_pf`) vs W8A16/W4A16!
        {
            let (m, n, kk) = (64usize, 128usize, 256usize);
            let x_f16: Vec<u16> = (0..m * kk).map(|_| half::f16::from_f32(nxt_f32()).to_bits()).collect();
            let mut w_raw = vec![0u8; n * kk];
            let mut s_raw = vec![0u8; n * (kk / 32)];
            for b in &mut w_raw { *b = nxt_u8() & 0x77; }
            for b in &mut s_raw { *b = 124 + (nxt_u8() & 7); }
            let (mut wf, mut sf) = (vec![0u8; n * kk], vec![0u8; n * (kk / 32)]);
            mx8_frag_into(&w_raw, &s_raw, n, kk, &mut wf, &mut sf);
            let d_x = dev.htod_sync_copy(&x_f16)?;
            let d_w = dev.htod_sync_copy(&wf)?;
            let d_s = dev.htod_sync_copy(&sf)?;
            let d_xc = dev.alloc_zeros::<u8>(m * kk)?;
            let d_xs = dev.alloc_zeros::<u8>(m * (kk / 32))?;
            let d_y16 = dev.alloc_zeros::<f32>(m * n)?;
            let d_y8 = dev.alloc_zeros::<f32>(m * n)?;

            let mut aq = KArgs::new();
            aq.v(dp(&d_x)).v(dp(&d_xc)).v(dp(&d_xs)).v(m as i32).v(kk as i32);
            k.launch("ling32_act_quant_mx8", (m as u32, (kk / 32).div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut aq)?;
            let mut a16 = KArgs::new();
            a16.v(dp(&d_w)).v(dp(&d_s)).v(dp(&d_x)).v(0u64).v(dp(&d_y16)).v(0u64)
                .v(m as i32).v(kk as i32).v(n as i32).v(1i32);
            k.launch("ling32_mx8_gemm", (n.div_ceil(64) as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut a16)?;
            let mut a8 = KArgs::new();
            a8.v(dp(&d_w)).v(dp(&d_s)).v(dp(&d_xc)).v(dp(&d_xs)).v(0u64).v(dp(&d_y8)).v(0u64)
                .v(m as i32).v(kk as i32).v(n as i32).v(1i32);
            k.launch("ling32_mx8_w8a8_gemm", (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut a8)?;
            k.sync()?;
            let e8 = rel_l2(&dev.dtoh_sync_copy(&d_y8)?, &dev.dtoh_sync_copy(&d_y16)?);
            assert!(e8 < 0.04, "W8A8 MXFP8 vs W8A16 rel_l2={e8}");

            // 2b. Verify split-K decode kernels: ling32_bf16_gemm_sk vs ling32_bf16_gemm_w1, ling32_mx8_gu_swiglu_sk vs w1
            {
                let (sm, sn, sk) = (6usize, 8usize, 512usize);
                let sx: Vec<u16> = (0..sm * sk).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
                let sw: Vec<u16> = (0..sn * sk).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
                let swb = crate::ling32::pack::bf16_frag(&sw, sn, sk);
                let d_sx = dev.htod_sync_copy(&sx)?;
                let d_sw = dev.htod_sync_copy(&swb)?;
                let d_y_w1 = dev.alloc_zeros::<f32>(sm * sn)?;
                let d_y_sk = dev.alloc_zeros::<f32>(sm * sn)?;
                let mut aw1 = KArgs::new();
                aw1.v(dp(&d_sw)).v(dp(&d_sx)).v(0u64).v(dp(&d_y_w1)).v(sm as i32).v(sk as i32).v(sn as i32).v(1i32);
                k.launch("ling32_bf16_gemm_w1", (sn.div_ceil(16) as u32, sm.div_ceil(16) as u32, 1), (32, 1, 1), 0, &mut aw1)?;
                let mut ask = KArgs::new();
                ask.v(dp(&d_sw)).v(dp(&d_sx)).v(0u64).v(dp(&d_y_sk)).v(sm as i32).v(sk as i32).v(sn as i32).v(1i32);
                k.launch("ling32_bf16_gemm_sk", (sn.div_ceil(16) as u32, sm.div_ceil(16) as u32, 1), (512, 1, 1), 0, &mut ask)?;
                k.sync()?;
                let eb = rel_l2(&dev.dtoh_sync_copy(&d_y_sk)?, &dev.dtoh_sync_copy(&d_y_w1)?);
                assert!(eb < 1e-5, "bf16_gemm_sk vs w1 rel_l2={eb}");

                // ling32_mx8_gu_swiglu_sk vs ling32_mx8_gu_swiglu_w1
                let (gm, gni, gk) = (6usize, 64usize, 512usize);
                let gx: Vec<u16> = (0..gm * gk).map(|_| half::f16::from_f32(nxt_f32()).to_bits()).collect();
                let mut gw = vec![0u8; 2 * gni * gk];
                let mut gs = vec![0u8; 2 * gni * (gk / 32)];
                for b in &mut gw { *b = nxt_u8() & 0x77; }
                for b in &mut gs { *b = 124 + (nxt_u8() & 7); }
                let (mut gwf, mut gsf) = (vec![0u8; 2 * gni * gk], vec![0u8; 2 * gni * (gk / 32)]);
                mx8_frag_into(&gw, &gs, 2 * gni, gk, &mut gwf, &mut gsf);
                let d_gx = dev.htod_sync_copy(&gx)?;
                let d_gw = dev.htod_sync_copy(&gwf)?;
                let d_gs = dev.htod_sync_copy(&gsf)?;
                let d_gu_w1 = dev.alloc_zeros::<u16>(gm * gni)?;
                let d_gu_sk = dev.alloc_zeros::<u16>(gm * gni)?;
                let mut ag1 = KArgs::new();
                ag1.v(dp(&d_gw)).v(dp(&d_gs)).v(dp(&d_gx)).v(dp(&d_gu_w1)).v(gm as i32).v(gk as i32).v(gni as i32).v(7.0f32);
                k.launch("ling32_mx8_gu_swiglu_w1", (gni.div_ceil(8) as u32, gm.div_ceil(16) as u32, 1), (32, 1, 1), 0, &mut ag1)?;
                let mut ags = KArgs::new();
                ags.v(dp(&d_gw)).v(dp(&d_gs)).v(dp(&d_gx)).v(dp(&d_gu_sk)).v(gm as i32).v(gk as i32).v(gni as i32).v(7.0f32);
                k.launch("ling32_mx8_gu_swiglu_sk", (gni.div_ceil(8) as u32, gm.div_ceil(16) as u32, 1), (256, 1, 1), 0, &mut ags)?;
                k.sync()?;
                let y1: Vec<f32> = dev.dtoh_sync_copy(&d_gu_w1)?.into_iter().map(|u| half::f16::from_bits(u).to_f32()).collect();
                let y2: Vec<f32> = dev.dtoh_sync_copy(&d_gu_sk)?.into_iter().map(|u| half::f16::from_bits(u).to_f32()).collect();
                let eg = rel_l2(&y2, &y1);
                assert!(eg < 1e-3, "mx8_gu_swiglu_sk vs w1 rel_l2={eg}");
            }

            // W4A4 NVFP4 prefill vs W4A16
            let mut nw_raw = vec![0u8; n * (kk / 2)];
            let mut ns_raw = vec![0u8; n * (kk / 16)];
            for b in &mut nw_raw { *b = nxt_u8(); }
            for b in &mut ns_raw { *b = (nxt_u8() & 0x3F) | 0x20; }
            let (mut nwf, mut nsf) = (vec![0u8; n * (kk / 2)], vec![0u8; n * (kk / 16)]);
            nv4_frag_into(&nw_raw, &ns_raw, n, kk, &mut nwf, &mut nsf);
            let d_nw = dev.htod_sync_copy(&nwf)?;
            let d_ns = dev.htod_sync_copy(&nsf)?;
            let d_gs = dev.htod_sync_copy(&[0.5f32])?;
            let d_nxc = dev.alloc_zeros::<u8>(m * (kk / 2))?;
            let d_nxs = dev.alloc_zeros::<u8>(m * (kk / 16))?;
            let d_nxgs = dev.alloc_zeros::<f32>(m)?;
            let sorted_tok: Vec<i32> = (0..m as i32).collect();
            let tile_e = vec![0i32; m / 16];
            let tile_off: Vec<i32> = (0..m / 16).map(|t| (t * 16) as i32).collect();
            let tile_cnt = vec![16i32; m / 16];
            let d_st = dev.htod_sync_copy(&sorted_tok)?;
            let d_te = dev.htod_sync_copy(&tile_e)?;
            let d_to = dev.htod_sync_copy(&tile_off)?;
            let d_tc = dev.htod_sync_copy(&tile_cnt)?;
            let d_tot = dev.htod_sync_copy(&[(m / 16) as i32])?;
            let d_y4_16 = dev.alloc_zeros::<f32>(m * n)?;
            let d_y4_4 = dev.alloc_zeros::<f32>(m * n)?;

            let mut aq4 = KArgs::new();
            aq4.v(dp(&d_x)).v(dp(&d_nxc)).v(dp(&d_nxs)).v(dp(&d_nxgs)).v(m as i32).v(kk as i32);
            k.launch("ling32_act_quant_nv4", (m as u32, 1, 1), (256, 1, 1), 0, &mut aq4)?;
            let mut a416 = KArgs::new();
            a416.v(dp(&d_nw)).v(dp(&d_ns)).v(dp(&d_gs)).v(dp(&d_x)).v(dp(&d_y4_16))
                .v(dp(&d_st)).v(dp(&d_te)).v(dp(&d_to)).v(dp(&d_tc)).v(dp(&d_tot)).v(kk as i32).v(n as i32);
            k.launch("ling32_nv4_moe_dn_pf", (n.div_ceil(64) as u32, (m / 16) as u32, 1), (128, 1, 1), 0, &mut a416)?;
            let mut a44 = KArgs::new();
            a44.v(dp(&d_nw)).v(dp(&d_ns)).v(dp(&d_gs))
                .v(dp(&d_nxc)).v(dp(&d_nxs)).v(dp(&d_nxgs)).v(dp(&d_y4_4))
                .v(dp(&d_st)).v(dp(&d_te)).v(dp(&d_to)).v(dp(&d_tc)).v(dp(&d_tot)).v(kk as i32).v(n as i32);
            k.launch("ling32_nv4_w4a4_moe_dn_pf", (n.div_ceil(64) as u32, (m / 16) as u32, 1), (128, 1, 1), 0, &mut a44)?;
            k.sync()?;
            let e4 = rel_l2(&dev.dtoh_sync_copy(&d_y4_4)?, &dev.dtoh_sync_copy(&d_y4_16)?);
            assert!(e4 < 0.16, "W4A4 NVFP4 vs W4A16 rel_l2={e4}");
        }

        // 3. Chunk-64 Tensor-Core KDA parity vs recurrent KDA on HIGH-CORRELATION inputs (`M = 128`, `beta = 0.85`,
        //    slow decay) + partial tail `M = 100` + checkpoint! Catches any warp0/warp1 race in `T = (I+A)^{-1}`!
        for m in [100usize, 128usize] {
            let nh = 2usize;
            let c = nh * 128;
            let mut base_k = vec![0.0f32; c];
            for x in &mut base_k { *x = nxt_f32(); }
            let q: Vec<u16> = (0..m * c).map(|i| half::bf16::from_f32(0.7 * base_k[i % c] + 0.3 * nxt_f32()).to_bits()).collect();
            let kk: Vec<u16> = (0..m * c).map(|i| half::bf16::from_f32(0.8 * base_k[i % c] + 0.2 * nxt_f32()).to_bits()).collect();
            let v: Vec<u16> = (0..m * c).map(|_| half::bf16::from_f32(nxt_f32() * 1.5).to_bits()).collect();
            let g: Vec<f32> = (0..m * c).map(|_| -0.005 - 0.02 * nxt_f32().abs()).collect();
            let beta: Vec<f32> = (0..m * nh).map(|_| 0.7 + 0.25 * nxt_f32().abs()).collect();
            let s0: Vec<f32> = (0..nh * 128 * 128).map(|_| nxt_f32() * 0.2).collect();

            let d_q = dev.htod_sync_copy(&q)?;
            let d_k = dev.htod_sync_copy(&kk)?;
            let d_v = dev.htod_sync_copy(&v)?;
            let d_g = dev.htod_sync_copy(&g)?;
            let d_b = dev.htod_sync_copy(&beta)?;
            let d_s_rec = dev.htod_sync_copy(&s0)?;
            let d_s_chk = dev.htod_sync_copy(&s0)?;
            let d_s_64 = dev.htod_sync_copy(&s0)?;
            let d_o_rec = dev.alloc_zeros::<f32>(m * c)?;
            let d_o_chk = dev.alloc_zeros::<f32>(m * c)?;
            let d_o_64 = dev.alloc_zeros::<f32>(64 * c)?;
            let nc = m.div_ceil(64);
            let d_qn = dev.alloc_zeros::<u16>(nc * nh * 64 * 128)?;
            let d_kn = dev.alloc_zeros::<u16>(nc * nh * 64 * 128)?;
            let d_gc = dev.alloc_zeros::<f32>(nc * nh * 64 * 128)?;
            let d_qd = dev.alloc_zeros::<u16>(nc * nh * 64 * 128)?;
            let d_kd = dev.alloc_zeros::<u16>(nc * nh * 64 * 128)?;
            let d_ke = dev.alloc_zeros::<u16>(nc * nh * 128 * 64)?;
            let d_gl = dev.alloc_zeros::<f32>(nc * nh * 128)?;
            let d_tm = dev.alloc_zeros::<u16>(nc * nh * 64 * 64)?;
            let d_qk = dev.alloc_zeros::<u16>(nc * nh * 64 * 64)?;
            let d_ckpts = dev.alloc_zeros::<f32>(nc * nh * 128 * 128)?;

            let mut ar = KArgs::new();
            ar.v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_g)).v(dp(&d_b))
                .v(dp(&d_s_rec)).v(0u64).v(dp(&d_o_rec)).v(m as i32).v(nh as i32);
            k.launch("ling32_kda_recurrent", (16, nh as u32, 1), (256, 1, 1), 0, &mut ar)?;

            let mut ar64 = KArgs::new();
            ar64.v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_g)).v(dp(&d_b))
                .v(dp(&d_s_64)).v(0u64).v(dp(&d_o_64)).v(64i32).v(nh as i32);
            k.launch("ling32_kda_recurrent", (16, nh as u32, 1), (256, 1, 1), 0, &mut ar64)?;

            let mut ap = KArgs::new();
            ap.v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_g))
                .v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_gc))
                .v(dp(&d_qd)).v(dp(&d_kd)).v(dp(&d_ke)).v(dp(&d_gl))
                .v(m as i32).v(nh as i32);
            k.launch("ling32_kda_chunk_prep", (nc as u32, nh as u32, 1), (128, 1, 1), 0, &mut ap)?;

            let mut am = KArgs::new();
            am.v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_gc)).v(dp(&d_b))
                .v(dp(&d_tm)).v(dp(&d_qk)).v(m as i32).v(nh as i32);
            k.launch("ling32_kda_chunk_mat", (nc as u32, nh as u32, 1), (128, 1, 1), 0, &mut am)?;

            let mut ascan = KArgs::new();
            ascan.v(dp(&d_qd)).v(dp(&d_kd)).v(dp(&d_ke)).v(dp(&d_gl))
                .v(dp(&d_tm)).v(dp(&d_qk)).v(dp(&d_v)).v(dp(&d_b))
                .v(dp(&d_s_chk)).v(dp(&d_ckpts)).v(dp(&d_o_chk)).v(m as i32).v(nh as i32);
            k.launch("ling32_kda_chunk_scan", (4, nh as u32, 1), (128, 1, 1), 0, &mut ascan)?;
            k.sync()?;

            let eo = rel_l2(&dev.dtoh_sync_copy(&d_o_chk)?, &dev.dtoh_sync_copy(&d_o_rec)?);
            let es = rel_l2(&dev.dtoh_sync_copy(&d_s_chk)?, &dev.dtoh_sync_copy(&d_s_rec)?);
            let ckpts = dev.dtoh_sync_copy(&d_ckpts)?;
            let e64 = rel_l2(&ckpts[..nh * 128 * 128], &dev.dtoh_sync_copy(&d_s_64)?);
            assert!(eo < 3e-3, "Chunk-64 KDA output rel_l2={eo}");
            assert!(es < 3e-3, "Chunk-64 KDA final state rel_l2={es}");
            assert!(e64 < 3e-3, "Chunk-64 KDA ckpt[0] rel_l2={e64}");
        }

        // 4. Tensor-Core MLA prefill (BF16 & FP8 KV) vs exact split-K MLA!
        {
            let (m, nh, seq) = (36usize, 2usize, 50usize);
            let q_abs: Vec<f32> = (0..m * nh * 576).map(|_| nxt_f32() * 0.5).collect();
            let kv_bf16: Vec<u16> = (0..seq * 576).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
            let slens: Vec<i32> = (0..m).map(|t| (14 + t + 1).min(seq) as i32).collect();
            let scale = (192.0f32).sqrt().recip();

            let d_q = dev.htod_sync_copy(&q_abs)?;
            let d_kv = dev.htod_sync_copy(&kv_bf16)?;
            let d_sl = dev.htod_sync_copy(&slens)?;
            let d_po_ref = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_ml_ref = dev.alloc_zeros::<f32>(m * nh * 2)?;
            let d_po_tc = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_ml_tc = dev.alloc_zeros::<f32>(m * nh * 2)?;

            let mut asp = KArgs::new();
            asp.v(dp(&d_q)).v(dp(&d_kv)).v(dp(&d_sl)).v(dp(&d_po_ref)).v(dp(&d_ml_ref))
                .v(m as i32).v(nh as i32).v(1i32).v(scale);
            k.launch("ling32_mla_attn_splitk", (nh as u32, m as u32, 1), (256, 1, 1), 0, &mut asp)?;

            let mut atc = KArgs::new();
            atc.v(dp(&d_q)).v(dp(&d_kv)).v(dp(&d_sl)).v(dp(&d_po_tc)).v(dp(&d_ml_tc))
                .v(m as i32).v(nh as i32).v(scale);
            k.launch("ling32_mla_prefill_tc", (nh as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut atc)?;
            k.sync()?;

            let po_ref = dev.dtoh_sync_copy(&d_po_ref)?;
            let ml_ref = dev.dtoh_sync_copy(&d_ml_ref)?;
            let po_tc = dev.dtoh_sync_copy(&d_po_tc)?;
            let ml_tc = dev.dtoh_sync_copy(&d_ml_tc)?;
            let mut o_ref = vec![0.0f32; m * nh * 512];
            let mut o_tc = vec![0.0f32; m * nh * 512];
            for r in 0..(m * nh) {
                let il_r = 1.0 / ml_ref[r * 2 + 1].max(1e-12);
                let il_t = 1.0 / ml_tc[r * 2 + 1].max(1e-12);
                for j in 0..512 {
                    o_ref[r * 512 + j] = po_ref[r * 512 + j] * il_r;
                    o_tc[r * 512 + j] = po_tc[r * 512 + j] * il_t;
                }
            }
            let emla = rel_l2(&o_tc, &o_ref);
            assert!(emla < 3e-3, "TC MLA prefill rel_l2={emla}");
        }

        // 5. Batched multi-lane KDA recurrent is bit-exact to sequential single-lane KDA!
        {
            let (b, nh) = (4usize, 2usize);
            let c = nh * 128;
            let q: Vec<u16> = (0..b * c).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
            let kk: Vec<u16> = (0..b * c).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
            let v: Vec<u16> = (0..b * c).map(|_| half::bf16::from_f32(nxt_f32()).to_bits()).collect();
            let g: Vec<f32> = (0..b * c).map(|_| -0.1 * nxt_f32().abs()).collect();
            let beta: Vec<f32> = (0..b * nh).map(|_| 0.25 + 0.5 * nxt_f32().abs()).collect();

            let d_q = dev.htod_sync_copy(&q)?;
            let d_k = dev.htod_sync_copy(&kk)?;
            let d_v = dev.htod_sync_copy(&v)?;
            let d_g = dev.htod_sync_copy(&g)?;
            let d_b = dev.htod_sync_copy(&beta)?;

            let mut states_seq = Vec::new();
            let mut states_bat = Vec::new();
            let mut ptrs = Vec::new();
            for _ in 0..b {
                let s0: Vec<f32> = (0..nh * 128 * 128).map(|_| nxt_f32()).collect();
                states_seq.push(dev.htod_sync_copy(&s0)?);
                let sb = dev.htod_sync_copy(&s0)?;
                ptrs.push(dp(&sb));
                states_bat.push(sb);
            }
            let d_ptrs = dev.htod_sync_copy(&ptrs)?;
            let d_r0 = dev.htod_sync_copy(&[0i32, 1, 2, 3])?;
            let d_cnt = dev.htod_sync_copy(&[1i32, 1, 1, 1])?;
            let d_o_bat = dev.alloc_zeros::<f32>(b * c)?;
            let d_o_seq = dev.alloc_zeros::<f32>(b * c)?;

            let mut ab = KArgs::new();
            ab.v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_g)).v(dp(&d_b))
                .v(dp(&d_ptrs)).v(dp(&d_r0)).v(dp(&d_cnt)).v(dp(&d_o_bat)).v(b as i32).v(nh as i32);
            k.launch("ling32_kda_recurrent_batched", (16, nh as u32, b as u32), (256, 1, 1), 0, &mut ab)?;

            for i in 0..b {
                let mut asq = KArgs::new();
                asq.v(dp(&d_q) + (i * c * 2) as u64)
                    .v(dp(&d_k) + (i * c * 2) as u64)
                    .v(dp(&d_v) + (i * c * 2) as u64)
                    .v(dp(&d_g) + (i * c * 4) as u64)
                    .v(dp(&d_b) + (i * nh * 4) as u64)
                    .v(dp(&states_seq[i])).v(0u64)
                    .v(dp(&d_o_seq) + (i * c * 4) as u64)
                    .v(1i32).v(nh as i32);
                k.launch("ling32_kda_recurrent", (16, nh as u32, 1), (256, 1, 1), 0, &mut asq)?;
            }
            k.sync()?;
            assert_eq!(dev.dtoh_sync_copy(&d_o_bat)?, dev.dtoh_sync_copy(&d_o_seq)?);
            for i in 0..b {
                assert_eq!(dev.dtoh_sync_copy(&states_bat[i])?, dev.dtoh_sync_copy(&states_seq[i])?);
            }
        }
        Ok(())
    }

    #[test]
    fn decode_blitz_router_mla_rollback_and_certified_lazy_lm_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x736f_6d65_7073_6575u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / 16777216.0 - 0.5) * 2.0
        };

        // 1. Vectorized uint4 multi-row router + parallel warp-reduce topk_group + O(1) moe_build_union vs CPU oracle
        for m in [1usize, 4, 13] {
            let (d, e_cnt, n_grp, tk_grp, top_k) = (256usize, 512usize, 8usize, 4usize, 8usize);
            let scale = 2.5f32;
            let x_bf: Vec<u16> = (0..m * d).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let w_bf: Vec<u16> = (0..e_cnt * d).map(|_| half::bf16::from_f32(nxt() * 0.25).to_bits()).collect();
            let bias: Vec<f32> = (0..e_cnt).map(|_| nxt() * 0.05).collect();
            let x_f: Vec<f32> = x_bf.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            let w_f: Vec<f32> = w_bf.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();

            let mut ref_logits = vec![0.0f32; m * e_cnt];
            for t in 0..m {
                for e in 0..e_cnt {
                    let mut acc = 0.0f32;
                    for i in 0..d { acc += x_f[t * d + i] * w_f[e * d + i]; }
                    ref_logits[t * e_cnt + e] = acc;
                }
            }
            let d_x = dev.htod_sync_copy(&x_bf)?;
            let d_w = dev.htod_sync_copy(&w_bf)?;
            let d_b = dev.htod_sync_copy(&bias)?;
            let d_log = dev.alloc_zeros::<f32>(m * e_cnt)?;
            let d_idx = dev.alloc_zeros::<i32>(m * top_k)?;
            let d_tw = dev.alloc_zeros::<f32>(m * top_k)?;
            let d_imap = dev.alloc_zeros::<i32>(m * top_k)?;
            let d_tslot = dev.alloc_zeros::<i32>(m * top_k)?;
            let d_esel = dev.alloc_zeros::<i32>(1)?;

            let mut ar = KArgs::new();
            ar.v(dp(&d_x)).v(dp(&d_w)).v(dp(&d_log)).v(m as i32).v(d as i32).v(e_cnt as i32);
            k.launch("ling32_router_logits", (e_cnt.div_ceil(8) as u32, m.div_ceil(8) as u32, 1), (256, 1, 1), 0, &mut ar)?;
            let mut at = KArgs::new();
            at.v(dp(&d_log)).v(dp(&d_b)).v(dp(&d_idx)).v(dp(&d_tw))
                .v(m as i32).v(e_cnt as i32).v(n_grp as i32).v(tk_grp as i32).v(top_k as i32).v(scale);
            k.launch("ling32_router_topk_group", (m as u32, 1, 1), (256, 1, 1), 0, &mut at)?;
            let mut au = KArgs::new();
            au.v(dp(&d_idx)).v(dp(&d_imap)).v(dp(&d_tslot)).v(dp(&d_esel)).v(m as i32).v(top_k as i32);
            k.launch("ling32_moe_build_union", (1, 1, 1), (256, 1, 1), 0, &mut au)?;
            k.sync()?;

            let gpu_log = dev.dtoh_sync_copy(&d_log)?;
            assert!(rel_l2(&gpu_log, &ref_logits) < 1e-5, "router_logits m={m}");

            if d % 64 == 0 && e_cnt % 16 == 0 {
                let d_log_tc = dev.alloc_zeros::<f32>(m * e_cnt)?;
                let mut artc = KArgs::new();
                artc.v(dp(&d_x)).v(dp(&d_w)).v(dp(&d_log_tc)).v(m as i32).v(d as i32).v(e_cnt as i32);
                k.launch("ling32_router_logits_tc_pf", (m.div_ceil(64) as u32, e_cnt.div_ceil(64) as u32, 1), (128, 1, 1), 0, &mut artc)?;
                k.sync()?;
                let gpu_tc = dev.dtoh_sync_copy(&d_log_tc)?;
                let etc = rel_l2(&gpu_tc, &ref_logits);
                assert!(etc < 1e-4, "router_logits_tc_pf m={m} rel_l2={etc}");
            }

            // CPU group top-k oracle
            let gpu_idx = dev.dtoh_sync_copy(&d_idx)?;
            let gpu_tw = dev.dtoh_sync_copy(&d_tw)?;
            let gsz = e_cnt / n_grp;
            for t in 0..m {
                let mut probs = vec![0.0f32; e_cnt];
                let mut scores = vec![0.0f32; e_cnt];
                for e in 0..e_cnt {
                    let p = 1.0 / (1.0 + (-gpu_log[t * e_cnt + e]).exp());
                    probs[e] = p;
                    scores[e] = p + bias[e];
                }
                let mut gscores: Vec<(f32, usize)> = (0..n_grp).map(|g| {
                    let mut v: Vec<f32> = (0..gsz).map(|j| scores[g * gsz + j]).collect();
                    v.sort_by(|a, b| b.total_cmp(a));
                    (v[0] + v[1], g)
                }).collect();
                gscores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut allowed = vec![false; n_grp];
                for &(_, g) in &gscores[..tk_grp] { allowed[g] = true; }
                let mut cands: Vec<(f32, usize)> = (0..e_cnt)
                    .filter(|&e| allowed[e / gsz])
                    .map(|e| (scores[e], e))
                    .collect();
                cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let ref_e: Vec<i32> = cands[..top_k].iter().map(|&(_, e)| e as i32).collect();
                let sum_p: f32 = ref_e.iter().map(|&e| probs[e as usize]).sum();
                let ref_w: Vec<f32> = ref_e.iter().map(|&e| probs[e as usize] / (sum_p + 1e-20) * scale).collect();
                assert_eq!(&gpu_idx[t * top_k..(t + 1) * top_k], &ref_e[..], "topk_idx m={m} t={t}");
                assert!(rel_l2(&gpu_tw[t * top_k..(t + 1) * top_k], &ref_w) < 1e-5, "topk_w m={m} t={t}");
            }
            // Verify moe_build_union bijection
            let esel = dev.dtoh_sync_copy(&d_esel)?[0] as usize;
            let imap = dev.dtoh_sync_copy(&d_imap)?;
            let tslot = dev.dtoh_sync_copy(&d_tslot)?;
            let mut uniq = gpu_idx.clone();
            uniq.sort_unstable(); uniq.dedup();
            assert_eq!(esel, uniq.len(), "union esel mismatch m={m}");
            for i in 0..(m * top_k) {
                let sl = tslot[i] as usize;
                assert!(sl < esel && imap[sl] == gpu_idx[i], "union mapping broken at {i}");
            }
        }

        // 2. Vectorized `ling32_mla_absorb_q` & coalesced uint4 `ling32_mla_merge_uv_gate` vs CPU oracle
        {
            let (m, nh, n_splits) = (4usize, 4usize, 2usize);
            let q_full: Vec<u16> = (0..m * nh * 192).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let w_uk: Vec<u16> = (0..nh * 128 * 512).map(|_| half::bf16::from_f32(nxt() * 0.2).to_bits()).collect();
            let d_q = dev.htod_sync_copy(&q_full)?;
            let d_wuk = dev.htod_sync_copy(&w_uk)?;
            let d_qabs = dev.alloc_zeros::<f32>(m * nh * 576)?;
            let mut aa = KArgs::new();
            aa.v(dp(&d_q)).v(dp(&d_wuk)).v(dp(&d_qabs)).v(m as i32).v(nh as i32);
            k.launch("ling32_mla_absorb_q", (nh as u32, m as u32, 1), (128, 1, 1), 0, &mut aa)?;
            k.sync()?;
            let gpu_qa = dev.dtoh_sync_copy(&d_qabs)?;
            let mut ref_qa = vec![0.0f32; m * nh * 576];
            for t in 0..m {
                for h in 0..nh {
                    let qb = (t * nh + h) * 192;
                    let ob = (t * nh + h) * 576;
                    for r in 0..512 {
                        let mut acc = 0.0f32;
                        for d in 0..128 {
                            acc += half::bf16::from_bits(q_full[qb + d]).to_f32()
                                * half::bf16::from_bits(w_uk[(h * 128 + d) * 512 + r]).to_f32();
                        }
                        ref_qa[ob + r] = acc;
                    }
                    for p in 0..64 {
                        ref_qa[ob + 512 + p] = half::bf16::from_bits(q_full[qb + 128 + p]).to_f32();
                    }
                }
            }
            assert!(rel_l2(&gpu_qa, &ref_qa) < 1e-5, "mla_absorb_q rel_l2");

            let po: Vec<f32> = (0..m * nh * n_splits * 512).map(|_| nxt()).collect();
            let ml: Vec<f32> = (0..m * nh * n_splits * 2).map(|i| if i % 2 == 0 { nxt() } else { 0.5 + nxt().abs() }).collect();
            let w_uv: Vec<u16> = (0..nh * 128 * 512).map(|_| half::bf16::from_f32(nxt() * 0.2).to_bits()).collect();
            let gh: Vec<u16> = (0..m * nh).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let d_po = dev.htod_sync_copy(&po)?;
            let d_ml = dev.htod_sync_copy(&ml)?;
            let d_wuv = dev.htod_sync_copy(&w_uv)?;
            let d_gh = dev.htod_sync_copy(&gh)?;
            let d_of16 = dev.alloc_zeros::<u16>(m * nh * 128)?;
            let mut am = KArgs::new();
            am.v(dp(&d_po)).v(dp(&d_ml)).v(dp(&d_wuv)).v(dp(&d_gh)).v(dp(&d_of16)).v(0u64)
                .v(m as i32).v(nh as i32).v(n_splits as i32);
            k.launch("ling32_mla_merge_uv_gate", (nh as u32, 16, m as u32), (256, 1, 1), 0, &mut am)?;
            k.sync()?;
            let gpu_o: Vec<f32> = dev.dtoh_sync_copy(&d_of16)?.into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect();
            let mut ref_o = vec![0.0f32; m * nh * 128];
            for t in 0..m {
                for h in 0..nh {
                    let hb = (t * nh + h) * n_splits;
                    let mg = (0..n_splits).map(|sp| ml[(hb + sp) * 2]).fold(-1e30f32, f32::max);
                    let lg: f32 = (0..n_splits).map(|sp| ml[(hb + sp) * 2 + 1] * (ml[(hb + sp) * 2] - mg).exp()).sum();
                    let mut olat = vec![0.0f32; 512];
                    for r in 0..512 {
                        let mut acc = 0.0f32;
                        for sp in 0..n_splits {
                            acc += po[(hb + sp) * 512 + r] * (ml[(hb + sp) * 2] - mg).exp();
                        }
                        olat[r] = acc / lg;
                    }
                    let gate = 1.0 / (1.0 + (-half::bf16::from_bits(gh[t * nh + h]).to_f32()).exp());
                    for d in 0..128 {
                        let mut y = 0.0f32;
                        for r in 0..512 {
                            y += olat[r] * half::bf16::from_bits(w_uv[(h * 128 + d) * 512 + r]).to_f32();
                        }
                        ref_o[(t * nh + h) * 128 + d] = y * gate;
                    }
                }
            }
            assert!(rel_l2(&gpu_o, &ref_o) < 2e-3, "mla_merge_uv_gate rel_l2");
        }

        // 3. Certified Lazy LM Head (`quantize_bf16_to_mx8_with_err` + `cert` + `refine_b32`) = 100% BIT-EXACT argmax vs BF16!
        {
            use crate::ling32::gpu::weights::quantize_bf16_to_mx8_with_err;
            use crate::ling32::pack::bf16_frag;
            let (m, vn, d) = (4usize, 4096usize, 2560usize);
            let x_bf: Vec<u16> = (0..m * d).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let x_f16: Vec<u16> = x_bf.iter().map(|&b| half::f16::from_f32(half::bf16::from_bits(b).to_f32()).to_bits()).collect();
            let mut w_bf: Vec<u16> = (0..vn * d).map(|_| half::bf16::from_f32(nxt() * 0.08).to_bits()).collect();
            // Inject deliberate near-tie top-2 rows for each token to stress-test exact certification & B32 refinement!
            for t in 0..m {
                let win = 137 + t * 500;
                let runner = win + 1;
                for j in 0..d {
                    let xv = half::bf16::from_bits(x_bf[t * d + j]).to_f32();
                    w_bf[win * d + j] = half::bf16::from_f32(xv * 0.05).to_bits();
                    w_bf[runner * d + j] = half::bf16::from_f32(xv * 0.0495).to_bits();
                }
            }
            let w_b32 = bf16_frag(&w_bf, vn, d);
            let (wf, sf, row_err) = quantize_bf16_to_mx8_with_err(&w_bf, vn, d);

            let d_xb = dev.htod_sync_copy(&x_bf)?;
            let d_xf = dev.htod_sync_copy(&x_f16)?;
            let d_wb32 = dev.htod_sync_copy(&w_b32)?;
            let d_wmx = dev.htod_sync_copy(&wf)?;
            let d_smx = dev.htod_sync_copy(&sf)?;
            let d_err = dev.htod_sync_copy(&row_err)?;
            let d_log_bf = dev.alloc_zeros::<f32>(m * vn)?;
            let d_log_lz = dev.alloc_zeros::<f32>(m * vn)?;
            let d_cids = dev.alloc_zeros::<i32>(m * LAZY_MAX_CAND)?;
            let d_ccnt = dev.alloc_zeros::<i32>(m)?;

            // Exact BF16 reference
            let mut abf = KArgs::new();
            abf.v(dp(&d_wb32)).v(dp(&d_xb)).v(0u64).v(dp(&d_log_bf)).v(m as i32).v(d as i32).v(vn as i32).v(1i32);
            k.launch("ling32_bf16_gemm", (vn.div_ceil(64) as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut abf)?;
            // Certified Lazy LM Head
            let mut amx = KArgs::new();
            amx.v(dp(&d_wmx)).v(dp(&d_smx)).v(dp(&d_xf)).v(0u64).v(dp(&d_log_lz)).v(0u64)
                .v(m as i32).v(d as i32).v(vn as i32).v(1i32);
            k.launch("ling32_mx8_gemm", (vn.div_ceil(64) as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut amx)?;
            let mut ac = KArgs::new();
            ac.v(dp(&d_log_lz)).v(dp(&d_err)).v(dp(&d_xb)).v(dp(&d_cids)).v(dp(&d_ccnt))
                .v(m as i32).v(vn as i32).v(d as i32);
            k.launch("ling32_lazy_lm_cert", (m as u32, 1, 1), (256, 1, 1), 0, &mut ac)?;
            let mut ar = KArgs::new();
            ar.v(dp(&d_wb32)).v(dp(&d_xb)).v(dp(&d_cids)).v(dp(&d_ccnt)).v(dp(&d_log_lz))
                .v(m as i32).v(vn as i32).v(d as i32);
            k.launch("ling32_lazy_lm_refine_b32", (LAZY_MAX_CAND as u32, m as u32, 1), (128, 1, 1), 0, &mut ar)?;
            k.sync()?;

            let log_bf = dev.dtoh_sync_copy(&d_log_bf)?;
            let log_lz = dev.dtoh_sync_copy(&d_log_lz)?;
            let cnts = dev.dtoh_sync_copy(&d_ccnt)?;
            for t in 0..m {
                assert!(cnts[t] >= 2 && cnts[t] <= LAZY_MAX_CAND as i32, "unexpected cand_cnt[{}]={}", t, cnts[t]);
                let (bf_id, bf_val) = log_bf[t * vn..(t + 1) * vn].iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
                let (lz_id, lz_val) = log_lz[t * vn..(t + 1) * vn].iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
                assert_eq!(lz_id, bf_id, "Certified Lazy LM argmax mismatch at row {t}");
                assert!((lz_val - bf_val).abs() < 1e-3, "Certified Lazy LM refined value mismatch: {lz_val} vs {bf_val}");
            }
        }

        // 4. Exact 3-stage radix `ling32_vp_topk64` across full 157,184 vocab:
        //    - Case A: flat distribution where 150,000+ tokens sit within 18.0 of rmax & true top-64 sit at high IDs (>150,000)!
        //    - Case B: massive 50,000-way exact bit-tie at the 64th boundary!
        //    - Case C: normal peaked distribution + NaN resistance!
        {
            let vn = 157_184usize;
            let v0 = 0usize;
            let mut rows = vec![0.0f32; 3 * vn];
            // Row 0: flat noise in [0.0, 5.0], with true top-64 planted at IDs 156_000..157_184
            for i in 0..vn {
                rows[i] = 2.5 + nxt() * 2.0;
            }
            for k_i in 0..64 {
                rows[156_500 + k_i * 7] = 10.0 + (k_i as f32) * 0.05;
            }
            // Row 1: 50,000 exact ties at 3.5f + 20 strictly larger items at high IDs
            for i in 0..vn {
                rows[vn + i] = if i < 50_000 { 3.5f32 } else { 1.0f32 };
            }
            for k_i in 0..20 {
                rows[vn + 140_000 + k_i * 13] = 4.0 + (k_i as f32) * 0.1;
            }
            // Row 2: negative logits + NaNs + high-ID peaks
            for i in 0..vn {
                rows[2 * vn + i] = -20.0 + nxt() * 5.0;
            }
            rows[2 * vn + 100] = f32::NAN;
            rows[2 * vn + 50_000] = f32::NAN;
            for k_i in 0..64 {
                rows[2 * vn + 150_000 + k_i * 11] = -1.0 + (k_i as f32) * 0.02;
            }

            let d_log = dev.htod_sync_copy(&rows)?;
            let d_ov = dev.alloc_zeros::<f32>(3 * 64)?;
            let d_oi = dev.alloc_zeros::<u32>(3 * 64)?;
            let mut atk = KArgs::new();
            atk.v(dp(&d_log)).v(dp(&d_ov)).v(dp(&d_oi)).v(3i32).v(vn as i32).v(v0 as i32);
            k.launch("ling32_vp_topk64", (3, 1, 1), (256, 1, 1), 0, &mut atk)?;
            k.sync()?;
            let gov = dev.dtoh_sync_copy(&d_ov)?;
            let goi = dev.dtoh_sync_copy(&d_oi)?;

            for r in 0..3 {
                let mut ref_pairs: Vec<(f32, u32)> = (0..vn)
                    .map(|i| {
                        let v = rows[r * vn + i];
                        (if v.is_nan() { -1e30f32 } else { v }, (v0 + i) as u32)
                    })
                    .collect();
                ref_pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for j in 0..64 {
                    assert_eq!(goi[r * 64 + j], ref_pairs[j].1, "vp_topk64 id mismatch row={r} rank={j}");
                    assert_eq!(gov[r * 64 + j].to_bits(), ref_pairs[j].0.to_bits(), "vp_topk64 val mismatch row={r} rank={j}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn c28_bf12_kv_parity_and_64k_bench() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let g4k = crate::gemma4::gpu::G4Kernels::global(&dev)?;
        let mut rng: u64 = 0x28bf_12ca_fe01_7777;
        let mut nxt = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) * (1.0 / 16777216.0) * 2.0 - 1.0
        };
        let rel_l2 = |a: &[f32], b: &[f32]| -> f32 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num.sqrt() / den.sqrt().max(1e-12)) as f32
        };

        // ---- 1. Ling32 576-dim MLA BF12 KV write/read/TC-prefill parity & ctx=64K speedup ----
        {
            let (m, nh, seq) = (32usize, 4usize, 64usize);
            let q_full: Vec<u16> = (0..seq * nh * 192).map(|_| half::bf16::from_f32(nxt() * 0.5).to_bits()).collect();
            let kv_raw: Vec<u16> = (0..seq * 576).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let kv_norm: Vec<u16> = (0..576).map(|_| half::bf16::from_f32(0.8 + 0.4 * nxt().abs()).to_bits()).collect();
            let cpos: Vec<i32> = (0..seq as i32).collect();
            let pos3: Vec<i32> = (0..seq as i32).flat_map(|p| [p, p, p]).collect();

            let d_q0 = dev.htod_sync_copy(&q_full)?;
            let d_q1 = dev.htod_sync_copy(&q_full)?;
            let d_raw = dev.htod_sync_copy(&kv_raw)?;
            let d_nrm = dev.htod_sync_copy(&kv_norm[..512])?;
            let d_cp = dev.htod_sync_copy(&cpos)?;
            let d_p3 = dev.htod_sync_copy(&pos3)?;
            let d_kv16 = dev.alloc_zeros::<u16>(seq * 576)?;
            let d_kv12 = dev.alloc_zeros::<u8>(seq * 864)?;
            let d_base = dev.alloc_zeros::<u16>(seq)?;

            let mut ap0 = KArgs::new();
            ap0.v(dp(&d_q0)).v(dp(&d_raw)).v(dp(&d_nrm)).v(dp(&d_kv16)).v(dp(&d_cp)).v(dp(&d_p3))
                .v(seq as i32).v(nh as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32);
            k.launch("ling32_mla_prep_kv", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap0)?;

            let mut ap1 = KArgs::new();
            ap1.v(dp(&d_q1)).v(dp(&d_raw)).v(dp(&d_nrm)).v(dp(&d_kv12)).v(dp(&d_base)).v(dp(&d_cp)).v(dp(&d_p3))
                .v(seq as i32).v(nh as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32);
            k.launch("ling32_mla_prep_kv_bf12", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap1)?;

            let q_abs: Vec<f32> = (0..m * nh * 576).map(|_| nxt() * 0.5).collect();
            let slens: Vec<i32> = (0..m).map(|t| (32 + t + 1).min(seq) as i32).collect();
            let scale = (192.0f32).sqrt().recip();
            let d_qabs = dev.htod_sync_copy(&q_abs)?;
            let d_sl = dev.htod_sync_copy(&slens)?;
            let d_po16 = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_ml16 = dev.alloc_zeros::<f32>(m * nh * 2)?;
            let d_po12 = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_ml12 = dev.alloc_zeros::<f32>(m * nh * 2)?;
            let d_tc16 = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_tml16 = dev.alloc_zeros::<f32>(m * nh * 2)?;
            let d_tc12 = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let d_tml12 = dev.alloc_zeros::<f32>(m * nh * 2)?;

            let mut a16 = KArgs::new();
            a16.v(dp(&d_qabs)).v(dp(&d_kv16)).v(dp(&d_sl)).v(dp(&d_po16)).v(dp(&d_ml16))
                .v(m as i32).v(nh as i32).v(1i32).v(scale);
            k.launch("ling32_mla_attn_splitk", (nh as u32, m as u32, 1), (256, 1, 1), 0, &mut a16)?;
            let mut a12 = KArgs::new();
            a12.v(dp(&d_qabs)).v(dp(&d_kv12)).v(dp(&d_base)).v(dp(&d_sl)).v(dp(&d_po12)).v(dp(&d_ml12))
                .v(m as i32).v(nh as i32).v(1i32).v(scale);
            k.launch("ling32_mla_attn_splitk_bf12", (nh.div_ceil(4) as u32, m as u32, 1), (64, 1, 1), 0, &mut a12)?;

            let mut t16 = KArgs::new();
            t16.v(dp(&d_qabs)).v(dp(&d_kv16)).v(dp(&d_sl)).v(dp(&d_tc16)).v(dp(&d_tml16))
                .v(m as i32).v(nh as i32).v(scale);
            k.launch("ling32_mla_prefill_tc", (nh as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut t16)?;
            let mut t12 = KArgs::new();
            t12.v(dp(&d_qabs)).v(dp(&d_kv12)).v(dp(&d_base)).v(dp(&d_sl)).v(dp(&d_tc12)).v(dp(&d_tml12))
                .v(m as i32).v(nh as i32).v(scale);
            k.launch("ling32_mla_prefill_tc_bf12", (nh as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut t12)?;
            k.sync()?;

            let po16 = dev.dtoh_sync_copy(&d_po16)?;
            let po12 = dev.dtoh_sync_copy(&d_po12)?;
            let tc16 = dev.dtoh_sync_copy(&d_tc16)?;
            let tc12 = dev.dtoh_sync_copy(&d_tc12)?;
            let err_sp = rel_l2(&po12, &po16);
            let err_tc = rel_l2(&tc12, &tc16);
            assert!(err_sp < 1e-5, "Ling32 BF12 splitk rel_l2={err_sp}");
            assert!(err_tc < 1e-5, "Ling32 BF12 TC prefill rel_l2={err_tc}");

            // Benchmark ctx=65,536 decode split-K (32 heads, 32 splits -> real TP=1 Ling32!)
            let (b_seq, b_nh, b_sp) = (65_536usize, 32usize, 32usize);
            let d_bq = dev.alloc_zeros::<f32>(b_nh * 576)?;
            let d_bsl = dev.htod_sync_copy(&[b_seq as i32])?;
            let d_bkv16 = dev.alloc_zeros::<u16>(b_seq * 576)?;
            let d_bkv12 = dev.alloc_zeros::<u8>(b_seq * 864)?;
            let d_bbase = dev.htod_sync_copy(&vec![0x7070u16; b_seq])?;
            let d_bpo = dev.alloc_zeros::<f32>(b_nh * b_sp * 512)?;
            let d_bml = dev.alloc_zeros::<f32>(b_nh * b_sp * 2)?;
            for _ in 0..5 {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv16)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml)).v(1i32).v(b_nh as i32).v(b_sp as i32).v(scale);
                k.launch("ling32_mla_attn_splitk", (b_nh as u32, 1, b_sp as u32), (256, 1, 1), 0, &mut a)?;
            }
            k.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv16)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml)).v(1i32).v(b_nh as i32).v(b_sp as i32).v(scale);
                k.launch("ling32_mla_attn_splitk", (b_nh as u32, 1, b_sp as u32), (256, 1, 1), 0, &mut a)?;
            }
            k.sync()?;
            let us16 = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

            for _ in 0..5 {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv12)).v(dp(&d_bbase)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml)).v(1i32).v(b_nh as i32).v(b_sp as i32).v(scale);
                k.launch("ling32_mla_attn_splitk_bf12", (b_nh.div_ceil(4) as u32, 1, b_sp as u32), (64, 1, 1), 0, &mut a)?;
            }
            k.sync()?;
            let t1 = std::time::Instant::now();
            for _ in 0..20 {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv12)).v(dp(&d_bbase)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml)).v(1i32).v(b_nh as i32).v(b_sp as i32).v(scale);
                k.launch("ling32_mla_attn_splitk_bf12", (b_nh.div_ceil(4) as u32, 1, b_sp as u32), (64, 1, 1), 0, &mut a)?;
            }
            k.sync()?;
            let us12 = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
            eprintln!("[C28_LING32_64K] rel_l2_sp={err_sp:.2e} rel_l2_tc={err_tc:.2e} | bf16={us16:.1}us bf12={us12:.1}us speedup={:.3}x", us16 / us12);
        }

        // ---- 2. Gemma4 HD=256 & HD=512 BF12 KV write/read/TC parity & ctx=64K speedup ----
        {
            use crate::gemma4::gpu::{dp as g4dp, KArgs as G4Args};
            for &(hd, is_gl) in &[(256usize, false), (512usize, true)] {
                let (nq, nkv, seq) = (8usize, 2usize, 64usize);
                let hb = hd + hd / 2;
                let q_in: Vec<f32> = (0..seq * nq * hd).map(|_| nxt()).collect();
                let k_in: Vec<f32> = (0..seq * nkv * hd).map(|_| nxt()).collect();
                let v_in: Vec<f32> = (0..seq * nkv * hd).map(|_| nxt()).collect();
                let nw: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0 + 0.2 * nxt()).to_bits()).collect();
                let invf: Vec<f32> = (0..hd / 2).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / hd as f32)).collect();
                let rpos: Vec<i32> = (0..seq as i32).collect();
                let rlane = vec![0i32; seq];
                let q2kv: Vec<i32> = (0..nq).map(|h| (h / (nq / nkv)) as i32).collect();

                let dq = dev.htod_sync_copy(&q_in)?;
                let dk = dev.htod_sync_copy(&k_in)?;
                let dv = dev.htod_sync_copy(&v_in)?;
                let dnw = dev.htod_sync_copy(&nw)?;
                let dinv = dev.htod_sync_copy(&invf)?;
                let drp = dev.htod_sync_copy(&rpos)?;
                let drl = dev.htod_sync_copy(&rlane)?;
                let dq2 = dev.htod_sync_copy(&q2kv)?;
                let dqout16 = dev.alloc_zeros::<f32>(seq * nq * hd)?;
                let dqout12 = dev.alloc_zeros::<f32>(seq * nq * hd)?;
                let dk16 = dev.alloc_zeros::<u16>(seq * nkv * hd)?;
                let dv16 = dev.alloc_zeros::<u16>(seq * nkv * hd)?;
                let dk12 = dev.alloc_zeros::<u8>(seq * nkv * hb)?;
                let dv12 = dev.alloc_zeros::<u8>(seq * nkv * hb)?;
                let dkb = dev.alloc_zeros::<u8>(seq * nkv)?;
                let dvb = dev.alloc_zeros::<u8>(seq * nkv)?;

                let rk16 = if is_gl { "g4_qkv_rope_kv_hd512" } else { "g4_qkv_rope_kv_hd256" };
                let rk12 = if is_gl { "g4_qkv_rope_kv_bf12_hd512" } else { "g4_qkv_rope_kv_bf12_hd256" };
                g4k.launch(rk16, ((nq + 2 * nkv) as u32, seq as u32, 1), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dq)).v(g4dp(&dk)).v(g4dp(&dv)).v(g4dp(&dnw)).v(g4dp(&dnw)).v(g4dp(&dinv))
                        .v(g4dp(&drp)).v(g4dp(&drl)).v(g4dp(&dqout16)).v(g4dp(&dk16)).v(g4dp(&dv16))
                        .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(hd as i32).v(1e-6f32))?;
                g4k.launch(rk12, ((nq + 2 * nkv) as u32, seq as u32, 1), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dq)).v(g4dp(&dk)).v(g4dp(&dv)).v(g4dp(&dnw)).v(g4dp(&dnw)).v(g4dp(&dinv))
                        .v(g4dp(&drp)).v(g4dp(&drl)).v(g4dp(&dqout12)).v(g4dp(&dk12)).v(g4dp(&dkb)).v(g4dp(&dv12)).v(g4dp(&dvb))
                        .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(hd as i32).v(1e-6f32))?;

                let dpo16 = dev.alloc_zeros::<f32>(4 * nq * hd)?;
                let dlse16 = dev.alloc_zeros::<f32>(4 * nq * 2)?;
                let dpo12 = dev.alloc_zeros::<f32>(4 * nq * hd)?;
                let dlse12 = dev.alloc_zeros::<f32>(4 * nq * 2)?;
                let dout16 = dev.alloc_zeros::<f32>(nq * hd)?;
                let dout12 = dev.alloc_zeros::<f32>(nq * hd)?;
                let dp1 = dev.htod_sync_copy(&[(seq - 1) as i32])?;
                let dl1 = dev.htod_sync_copy(&[0i32])?;
                let dk_dec16 = if is_gl { "g4_attn_dec_hd512" } else { "g4_attn_dec_hd256" };
                let dk_dec12 = if is_gl { "g4_attn_dec_bf12_hd512" } else { "g4_attn_dec_bf12_hd256" };
                let dk_cmb = if is_gl { "g4_attn_combine_hd512" } else { "g4_attn_combine_hd256" };
                g4k.launch(dk_dec16, (nq as u32, 1, 4), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dqout16)).v(g4dp(&dk16)).v(g4dp(&dv16)).v(g4dp(&dp1)).v(g4dp(&dl1)).v(g4dp(&dq2))
                        .v(g4dp(&dpo16)).v(g4dp(&dlse16)).v(1i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(4i32))?;
                g4k.launch(dk_cmb, (nq as u32, 1, 1), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dpo16)).v(g4dp(&dlse16)).v(g4dp(&dout16)).v(1i32).v(nq as i32).v(4i32))?;
                g4k.launch(dk_dec12, (nq as u32, 1, 4), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dqout12)).v(g4dp(&dk12)).v(g4dp(&dkb)).v(g4dp(&dv12)).v(g4dp(&dvb)).v(g4dp(&dp1)).v(g4dp(&dl1)).v(g4dp(&dq2))
                        .v(g4dp(&dpo12)).v(g4dp(&dlse12)).v(1i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(4i32))?;
                g4k.launch(dk_cmb, (nq as u32, 1, 1), (32, 1, 1), 0,
                    G4Args::new().v(g4dp(&dpo12)).v(g4dp(&dlse12)).v(g4dp(&dout12)).v(1i32).v(nq as i32).v(4i32))?;
                g4k.sync()?;
                let o16 = dev.dtoh_sync_copy(&dout16)?;
                let o12 = dev.dtoh_sync_copy(&dout12)?;
                let e_dec = rel_l2(&o12, &o16);
                assert!(e_dec < 1e-5, "Gemma4 HD={hd} BF12 dec rel_l2={e_dec}");

                // TC prefill parity
                let dpf16 = dev.alloc_zeros::<f32>(seq * nq * hd)?;
                let dpf12 = dev.alloc_zeros::<f32>(seq * nq * hd)?;
                if is_gl {
                    g4k.launch("g4_attn_prefill_tc_hd512", (seq.div_ceil(12) as u32, nkv as u32, 1), (384, 1, 1), 83_968,
                        G4Args::new().v(g4dp(&dqout16)).v(g4dp(&dk16)).v(g4dp(&dv16)).v(g4dp(&dq2)).v(g4dp(&dpf16))
                            .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(0i32))?;
                    g4k.launch("g4_attn_prefill_tc_bf12_hd512", (seq.div_ceil(12) as u32, nkv as u32, 1), (384, 1, 1), 83_968,
                        G4Args::new().v(g4dp(&dqout12)).v(g4dp(&dk12)).v(g4dp(&dkb)).v(g4dp(&dv12)).v(g4dp(&dvb)).v(g4dp(&dq2)).v(g4dp(&dpf12))
                            .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(0i32))?;
                } else {
                    g4k.launch("g4_attn_prefill_tc_hd256", (seq.div_ceil(24) as u32, nkv as u32, 1), (192, 1, 1), 65_536,
                        G4Args::new().v(g4dp(&dqout16)).v(g4dp(&dk16)).v(g4dp(&dv16)).v(g4dp(&dpf16))
                            .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(0i32).v(0i32))?;
                    g4k.launch("g4_attn_prefill_tc_bf12_hd256", (seq.div_ceil(24) as u32, nkv as u32, 1), (192, 1, 1), 32_768,
                        G4Args::new().v(g4dp(&dqout12)).v(g4dp(&dk12)).v(g4dp(&dkb)).v(g4dp(&dv12)).v(g4dp(&dvb)).v(g4dp(&dpf12))
                            .v(seq as i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(0i32).v(0i32).v(0i32))?;
                }
                g4k.sync()?;
                let e_pf = rel_l2(&dev.dtoh_sync_copy(&dpf12)?, &dev.dtoh_sync_copy(&dpf16)?);
                assert!(e_pf < 1e-5, "Gemma4 HD={hd} BF12 TC prefill rel_l2={e_pf}");

                if is_gl {
                    // Also check g4_attn_dec_tc_bf12_hd512 parity + 64K decode speedup!
                    let dtc16 = dev.alloc_zeros::<f32>(nq * hd)?;
                    let dtc12 = dev.alloc_zeros::<f32>(nq * hd)?;
                    g4k.launch("g4_attn_dec_tc_hd512", (1, nkv as u32, 4), (256, 1, 1), 77_824,
                        G4Args::new().v(g4dp(&dqout16)).v(g4dp(&dk16)).v(g4dp(&dv16)).v(g4dp(&dp1)).v(g4dp(&dl1)).v(g4dp(&dq2))
                            .v(g4dp(&dpo16)).v(g4dp(&dlse16)).v(1i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(4i32))?;
                    g4k.launch("g4_attn_combine_hd512", (nq as u32, 1, 1), (32, 1, 1), 0,
                        G4Args::new().v(g4dp(&dpo16)).v(g4dp(&dlse16)).v(g4dp(&dtc16)).v(1i32).v(nq as i32).v(4i32))?;
                    g4k.launch("g4_attn_dec_tc_bf12_hd512", (1, nkv as u32, 4), (256, 1, 1), 77_824,
                        G4Args::new().v(g4dp(&dqout12)).v(g4dp(&dk12)).v(g4dp(&dkb)).v(g4dp(&dv12)).v(g4dp(&dvb)).v(g4dp(&dp1)).v(g4dp(&dl1)).v(g4dp(&dq2))
                            .v(g4dp(&dpo12)).v(g4dp(&dlse12)).v(1i32).v(nq as i32).v(nkv as i32).v(seq as i32).v(4i32))?;
                    g4k.launch("g4_attn_combine_hd512", (nq as u32, 1, 1), (32, 1, 1), 0,
                        G4Args::new().v(g4dp(&dpo12)).v(g4dp(&dlse12)).v(g4dp(&dtc12)).v(1i32).v(nq as i32).v(4i32))?;
                    g4k.sync()?;
                    let e_tc = rel_l2(&dev.dtoh_sync_copy(&dtc12)?, &dev.dtoh_sync_copy(&dtc16)?);
                    assert!(e_tc < 1e-5, "Gemma4 HD=512 BF12 TC dec rel_l2={e_tc}");

                    let (b_seq, b_sp) = (65_536usize, 32usize);
                    let dbq = dev.alloc_zeros::<f32>(nq * hd)?;
                    let dbp = dev.htod_sync_copy(&[(b_seq - 1) as i32])?;
                    let dbk16 = dev.alloc_zeros::<u16>(b_seq * nkv * hd)?;
                    let dbv16 = dev.alloc_zeros::<u16>(b_seq * nkv * hd)?;
                    let dbk12 = dev.alloc_zeros::<u8>(b_seq * nkv * hb)?;
                    let dbv12 = dev.alloc_zeros::<u8>(b_seq * nkv * hb)?;
                    let dbkb = dev.htod_sync_copy(&vec![112u8; b_seq * nkv])?;
                    let dbvb = dev.htod_sync_copy(&vec![112u8; b_seq * nkv])?;
                    let dbpo = dev.alloc_zeros::<f32>(b_sp * nq * hd)?;
                    let dblse = dev.alloc_zeros::<f32>(b_sp * nq * 2)?;
                    for _ in 0..5 {
                        g4k.launch("g4_attn_dec_tc_hd512", (1, nkv as u32, b_sp as u32), (256, 1, 1), 77_824,
                            G4Args::new().v(g4dp(&dbq)).v(g4dp(&dbk16)).v(g4dp(&dbv16)).v(g4dp(&dbp)).v(g4dp(&dl1)).v(g4dp(&dq2))
                                .v(g4dp(&dbpo)).v(g4dp(&dblse)).v(1i32).v(nq as i32).v(nkv as i32).v(b_seq as i32).v(b_sp as i32))?;
                    }
                    g4k.sync()?;
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 {
                        g4k.launch("g4_attn_dec_tc_hd512", (1, nkv as u32, b_sp as u32), (256, 1, 1), 77_824,
                            G4Args::new().v(g4dp(&dbq)).v(g4dp(&dbk16)).v(g4dp(&dbv16)).v(g4dp(&dbp)).v(g4dp(&dl1)).v(g4dp(&dq2))
                                .v(g4dp(&dbpo)).v(g4dp(&dblse)).v(1i32).v(nq as i32).v(nkv as i32).v(b_seq as i32).v(b_sp as i32))?;
                    }
                    g4k.sync()?;
                    let us16 = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
                    for _ in 0..5 {
                        g4k.launch("g4_attn_dec_tc_bf12_hd512", (1, nkv as u32, b_sp as u32), (256, 1, 1), 77_824,
                            G4Args::new().v(g4dp(&dbq)).v(g4dp(&dbk12)).v(g4dp(&dbkb)).v(g4dp(&dbv12)).v(g4dp(&dbvb)).v(g4dp(&dbp)).v(g4dp(&dl1)).v(g4dp(&dq2))
                                .v(g4dp(&dbpo)).v(g4dp(&dblse)).v(1i32).v(nq as i32).v(nkv as i32).v(b_seq as i32).v(b_sp as i32))?;
                    }
                    g4k.sync()?;
                    let t1 = std::time::Instant::now();
                    for _ in 0..20 {
                        g4k.launch("g4_attn_dec_tc_bf12_hd512", (1, nkv as u32, b_sp as u32), (256, 1, 1), 77_824,
                            G4Args::new().v(g4dp(&dbq)).v(g4dp(&dbk12)).v(g4dp(&dbkb)).v(g4dp(&dbv12)).v(g4dp(&dbvb)).v(g4dp(&dbp)).v(g4dp(&dl1)).v(g4dp(&dq2))
                                .v(g4dp(&dbpo)).v(g4dp(&dblse)).v(1i32).v(nq as i32).v(nkv as i32).v(b_seq as i32).v(b_sp as i32))?;
                    }
                    g4k.sync()?;
                    let us12 = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
                    eprintln!("[C28_GEMMA4_HD512_64K] rel_l2_dec={e_dec:.2e} rel_l2_pf={e_pf:.2e} rel_l2_tc={e_tc:.2e} | bf16={us16:.1}us bf12={us12:.1}us speedup={:.3}x", us16 / us12);
                } else {
                    eprintln!("[C28_GEMMA4_HD256] rel_l2_dec={e_dec:.2e} rel_l2_pf={e_pf:.2e}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn c2_mla_tc_splitk_parity_and_bench() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };

        // 1. Parity at M=5 (speculative verify), nh=32, seq=512 (both full KV & sparse Sink(64)+Recent(128))
        let (m, nh, seq, n_splits) = (5usize, 32usize, 512usize, 8usize);
        let scale = (192.0f32).sqrt().recip();
        let q_abs: Vec<f32> = (0..m * nh * 576).map(|_| nxt() * 0.5).collect();
        let kv_raw: Vec<u16> = (0..seq * 576).map(|_| half::bf16::from_f32(nxt() * 0.7).to_bits()).collect();
        let kv_norm: Vec<u16> = vec![half::bf16::from_f32(1.0).to_bits(); 512];
        let cpos: Vec<i32> = (0..seq as i32).collect();
        let pos3: Vec<i32> = (0..seq as i32).flat_map(|i| [i, i, i]).collect();
        let slens: Vec<i32> = (0..m).map(|i| (seq - m + i + 1) as i32).collect();

        let dq = dev.htod_sync_copy(&q_abs)?;
        let dkv_in = dev.htod_sync_copy(&kv_raw)?;
        let dkn = dev.htod_sync_copy(&kv_norm)?;
        let dcpos = dev.htod_sync_copy(&cpos)?;
        let dp3 = dev.htod_sync_copy(&pos3)?;
        let dsl = dev.htod_sync_copy(&slens)?;
        let dkv16 = dev.alloc_zeros::<u16>(seq * 576)?;
        let dkv12 = dev.alloc_zeros::<u8>(seq * 864)?;
        let dbase = dev.alloc_zeros::<u16>(seq)?;
        let dpo_ref = dev.alloc_zeros::<f32>(m * nh * n_splits * 512)?;
        let dml_ref = dev.alloc_zeros::<f32>(m * nh * n_splits * 2)?;
        let dpo_tc16 = dev.alloc_zeros::<f32>(m * nh * n_splits * 512)?;
        let dml_tc16 = dev.alloc_zeros::<f32>(m * nh * n_splits * 2)?;
        let dpo_tc12 = dev.alloc_zeros::<f32>(m * nh * n_splits * 512)?;
        let dml_tc12 = dev.alloc_zeros::<f32>(m * nh * n_splits * 2)?;

        // Write identical normalized+roped KV into BF16 and BF12 caches
        let mut ap0 = KArgs::new();
        ap0.v(dp(&dkv_in)).v(dp(&dkn)).v(dp(&dkv16)).v(0u64).v(0u64).v(dp(&dcpos)).v(dp(&dp3))
            .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(0i32);
        k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap0)?;
        let mut ap2 = KArgs::new();
        ap2.v(dp(&dkv_in)).v(dp(&dkn)).v(0u64).v(dp(&dkv12)).v(dp(&dbase)).v(dp(&dcpos)).v(dp(&dp3))
            .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32);
        k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap2)?;

        // Reference scalar BF16 split-K
        let mut ar = KArgs::new();
        ar.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo_ref)).v(dp(&dml_ref))
            .v(m as i32).v(nh as i32).v(n_splits as i32).v(scale);
        k.launch("ling32_mla_attn_splitk", (nh as u32, m as u32, n_splits as u32), (256, 1, 1), 0, &mut ar)?;

        // New TC split-K (BF16 & BF12, full KV sparse_recent=0)
        let nqt = (m * nh).div_ceil(16) as u32;
        let mut at16 = KArgs::new();
        at16.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo_tc16)).v(dp(&dml_tc16))
            .v(m as i32).v(nh as i32).v(n_splits as i32).v(scale).v(0i32);
        k.launch("ling32_mla_attn_tc_splitk", (nqt, n_splits as u32, 1), (128, 1, 1), 0, &mut at16)?;
        let mut at12 = KArgs::new();
        at12.v(dp(&dq)).v(dp(&dkv12)).v(dp(&dbase)).v(dp(&dsl)).v(dp(&dpo_tc12)).v(dp(&dml_tc12))
            .v(m as i32).v(nh as i32).v(n_splits as i32).v(scale).v(0i32);
        k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt, n_splits as u32, 1), (128, 1, 1), 0, &mut at12)?;
        k.sync()?;

        let merge_cpu = |po: &[f32], ml: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; m * nh * 512];
            for q in 0..m * nh {
                let mut mg = -1e30f32;
                for sp in 0..n_splits { mg = mg.max(ml[(q * n_splits + sp) * 2]); }
                let mut lg = 0.0f32;
                for sp in 0..n_splits {
                    let mv = ml[(q * n_splits + sp) * 2];
                    let lv = ml[(q * n_splits + sp) * 2 + 1];
                    if lv > 0.0 { lg += lv * (mv - mg).exp(); }
                }
                let il = if lg > 0.0 { 1.0 / lg } else { 0.0 };
                for r in 0..512 {
                    let mut acc = 0.0f32;
                    for sp in 0..n_splits {
                        let mv = ml[(q * n_splits + sp) * 2];
                        let lv = ml[(q * n_splits + sp) * 2 + 1];
                        if lv > 0.0 { acc += po[(q * n_splits + sp) * 512 + r] * (mv - mg).exp(); }
                    }
                    out[q * 512 + r] = acc * il;
                }
            }
            out
        };
        let o_ref = merge_cpu(&dev.dtoh_sync_copy(&dpo_ref)?, &dev.dtoh_sync_copy(&dml_ref)?);
        let o_tc16 = merge_cpu(&dev.dtoh_sync_copy(&dpo_tc16)?, &dev.dtoh_sync_copy(&dml_tc16)?);
        let o_tc12 = merge_cpu(&dev.dtoh_sync_copy(&dpo_tc12)?, &dev.dtoh_sync_copy(&dml_tc12)?);
        let e16 = rel_l2(&o_tc16, &o_ref);
        let e12 = rel_l2(&o_tc12, &o_ref);
        let e_12_16 = rel_l2(&o_tc12, &o_tc16);
        assert!(e16 < 5e-3, "TC split-K BF16 rel_l2={e16}");
        assert!(e12 < 5e-3, "TC split-K BF12 rel_l2={e12}");
        assert!(e_12_16 < 1e-5, "BF12 vs BF16 TC split-K mismatch={e_12_16}");

        // 2. Sparse Sink(64) + Recent(128) parity against CPU reference
        let sp_win = 128usize;
        let mut asp = KArgs::new();
        asp.v(dp(&dq)).v(dp(&dkv12)).v(dp(&dbase)).v(dp(&dsl)).v(dp(&dpo_tc12)).v(dp(&dml_tc12))
            .v(m as i32).v(nh as i32).v(n_splits as i32).v(scale).v(sp_win as i32);
        k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt, n_splits as u32, 1), (128, 1, 1), 0, &mut asp)?;
        k.sync()?;
        let o_sp_gpu = merge_cpu(&dev.dtoh_sync_copy(&dpo_tc12)?, &dev.dtoh_sync_copy(&dml_tc12)?);
        let kv_bf16_h = dev.dtoh_sync_copy(&dkv16)?;
        let kv_f32: Vec<f32> = kv_bf16_h.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
        let mut o_sp_cpu = vec![0.0f32; m * nh * 512];
        let recent_start = (seq - sp_win) & !15;
        for t in 0..m {
            let ql = slens[t] as usize;
            let keys: Vec<usize> = (0..64).chain(recent_start..ql).collect();
            for h in 0..nh {
                let qi = t * nh + h;
                let mut scores = Vec::with_capacity(keys.len());
                let mut mx = -1e30f32;
                for &kp in &keys {
                    let mut dot = 0.0f32;
                    for d in 0..576 { dot += q_abs[qi * 576 + d] * kv_f32[kp * 576 + d]; }
                    let sc = dot * scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let mut lsum = 0.0f32;
                for (ii, &kp) in keys.iter().enumerate() {
                    let p = (scores[ii] - mx).exp();
                    lsum += p;
                    for d in 0..512 { o_sp_cpu[qi * 512 + d] += p * kv_f32[kp * 576 + d]; }
                }
                for d in 0..512 { o_sp_cpu[qi * 512 + d] /= lsum; }
            }
        }
        let e_sp = rel_l2(&o_sp_gpu, &o_sp_cpu);
        assert!(e_sp < 5e-3, "TC split-K BF12 sparse rel_l2={e_sp}");

        // 3. 64K microbench: TP1 (nh=32) & TP8 (nh=4), M=1 & M=5: scalar BF12 vs TC BF12 full vs TC BF12 sparse(1024)
        let b_seq = 65_536usize;
        let b_sp = 32usize;
        let d_bkv12 = dev.alloc_zeros::<u8>(b_seq * 864)?;
        let d_bbase = dev.htod_sync_copy(&vec![0x7070u16; b_seq])?;
        for &(b_nh, b_m) in &[(32usize, 1usize), (32, 5), (4, 1), (4, 5)] {
            let d_bq = dev.alloc_zeros::<f32>(b_m * b_nh * 576)?;
            let d_bsl = dev.htod_sync_copy(&(0..b_m).map(|i| (b_seq - b_m + i + 1) as i32).collect::<Vec<_>>())?;
            let d_bpo = dev.alloc_zeros::<f32>(b_m * b_nh * b_sp * 512)?;
            let d_bml = dev.alloc_zeros::<f32>(b_m * b_nh * b_sp * 2)?;
            let nqt_b = (b_m * b_nh).div_ceil(16) as u32;

            let time_fn = |mut f: Box<dyn FnMut() -> Result<()>>| -> Result<f64> {
                for _ in 0..3 { f()?; }
                k.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..15 { f()?; }
                k.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / 15.0)
            };
            let us_old = time_fn(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv12)).v(dp(&d_bbase)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml))
                    .v(b_m as i32).v(b_nh as i32).v(b_sp as i32).v(scale);
                k.launch("ling32_mla_attn_splitk_bf12", (b_nh.div_ceil(4) as u32, b_m as u32, b_sp as u32), (64, 1, 1), 0, &mut a)
            }))?;
            let us_tc = time_fn(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv12)).v(dp(&d_bbase)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml))
                    .v(b_m as i32).v(b_nh as i32).v(b_sp as i32).v(scale).v(0i32);
                k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt_b, b_sp as u32, 1), (128, 1, 1), 0, &mut a)
            }))?;
            let us_sp = time_fn(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkv12)).v(dp(&d_bbase)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml))
                    .v(b_m as i32).v(b_nh as i32).v(8i32).v(scale).v(1024i32);
                k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt_b, 8u32, 1), (128, 1, 1), 0, &mut a)
            }))?;
            eprintln!("[C2_MLA_64K] nh={b_nh:2} M={b_m} | old_bf12={us_old:7.1}us tc_bf12={us_tc:6.1}us ({:.2}x!) sparse1024={us_sp:5.1}us ({:.1}x vs old)",
                us_old / us_tc, us_old / us_sp);
        }
        eprintln!("[C2_MLA_PARITY] e16={e16:.2e} e12={e12:.2e} e_12_16={e_12_16:.2e} e_sparse={e_sp:.2e}");
        Ok(())
    }

    /// Wave 6 (C3) 1-Day Falsifiability Gate:
    /// Standalone c16 attention microbench with 16K shared prefix + 512 unique suffix;
    /// verifies exact FP32 LSE merge parity AND >= 2.5x attention speedup on both TP=1 (nh=32) & TP=8 (nh=4)!
    #[test]
    fn c3_hydragen_16k_512_c16_parity_and_bench() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x243f_6a88_85a3_08d3u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };
        let merge_cpu = |po: &[f32], ml: &[f32], m: usize, nh: usize, nsp: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; m * nh * 512];
            for q in 0..m * nh {
                let mut mg = -1e30f32;
                for sp in 0..nsp { mg = mg.max(ml[(q * nsp + sp) * 2]); }
                let mut lg = 0.0f32;
                for sp in 0..nsp {
                    let mv = ml[(q * nsp + sp) * 2];
                    let lv = ml[(q * nsp + sp) * 2 + 1];
                    if lv > 0.0 { lg += lv * (mv - mg).exp(); }
                }
                let il = if lg > 0.0 { 1.0 / lg } else { 0.0 };
                for r in 0..512 {
                    let mut acc = 0.0f32;
                    for sp in 0..nsp {
                        let mv = ml[(q * nsp + sp) * 2];
                        let lv = ml[(q * nsp + sp) * 2 + 1];
                        if lv > 0.0 { acc += po[(q * nsp + sp) * 512 + r] * (mv - mg).exp(); }
                    }
                    out[q * 512 + r] = acc * il;
                }
            }
            out
        };

        // 1. Exact LSE merge parity (B=4 lanes sharing P=384 prefix + distinct suffixes 32..96, BF16 & BF12)
        let (b_par, nh_par, p_shared, max_s) = (4usize, 16usize, 384usize, 512usize);
        let scale = (192.0f32).sqrt().recip();
        let q_h: Vec<f32> = (0..b_par * nh_par * 576).map(|_| nxt() * 0.5).collect();
        let pfx_raw: Vec<u16> = (0..p_shared * 576).map(|_| half::bf16::from_f32(nxt() * 0.7).to_bits()).collect();
        let kn_h: Vec<u16> = vec![half::bf16::from_f32(1.0).to_bits(); 512];
        let dkn = dev.htod_sync_copy(&kn_h)?;
        let dq = dev.htod_sync_copy(&q_h)?;

        let mut kv16_lanes = Vec::new();
        let mut kv12_lanes = Vec::new();
        let mut base_lanes = Vec::new();
        let slens_par: Vec<i32> = vec![416, 437, 461, 480];
        let pfx_slens_par: Vec<i32> = vec![p_shared as i32; b_par];
        for lane_i in 0..b_par {
            let sl = slens_par[lane_i] as usize;
            let mut raw = pfx_raw.clone();
            for _ in 0..(sl - p_shared) * 576 {
                raw.push(half::bf16::from_f32(nxt() * 0.7).to_bits());
            }
            let draw = dev.htod_sync_copy(&raw)?;
            let dcpos = dev.htod_sync_copy(&(0..sl as i32).collect::<Vec<_>>())?;
            let dp3 = dev.htod_sync_copy(&(0..sl as i32).flat_map(|i| [i, i, i]).collect::<Vec<_>>())?;
            let dk16 = dev.alloc_zeros::<u16>(max_s * 576)?;
            let dk12 = dev.alloc_zeros::<u8>(max_s * 864)?;
            let db = dev.alloc_zeros::<u16>(max_s)?;
            let mut a0 = KArgs::new();
            a0.v(dp(&draw)).v(dp(&dkn)).v(dp(&dk16)).v(0u64).v(0u64).v(dp(&dcpos)).v(dp(&dp3))
                .v(sl as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(0i32);
            k.launch("ling32_mla_prep_kv_only", (sl as u32, 1, 1), (512, 1, 1), 0, &mut a0)?;
            let mut a2 = KArgs::new();
            a2.v(dp(&draw)).v(dp(&dkn)).v(0u64).v(dp(&dk12)).v(dp(&db)).v(dp(&dcpos)).v(dp(&dp3))
                .v(sl as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32);
            k.launch("ling32_mla_prep_kv_only", (sl as u32, 1, 1), (512, 1, 1), 0, &mut a2)?;
            kv16_lanes.push(dk16);
            kv12_lanes.push(dk12);
            base_lanes.push(db);
        }
        let kv12_ptrs_d = dev.htod_sync_copy(&kv12_lanes.iter().map(dp).collect::<Vec<_>>())?;
        let base_ptrs_d = dev.htod_sync_copy(&base_lanes.iter().map(dp).collect::<Vec<_>>())?;
        let kv16_ptrs_d = dev.htod_sync_copy(&kv16_lanes.iter().map(dp).collect::<Vec<_>>())?;
        let d_rlane = dev.htod_sync_copy(&(0..b_par as i32).collect::<Vec<_>>())?;
        let d_slen = dev.htod_sync_copy(&slens_par)?;
        let d_pslen = dev.htod_sync_copy(&pfx_slens_par)?;
        let (sp_ref, sp_p, sp_s) = (8usize, 8usize, 1usize);
        let sp_tot = sp_p + sp_s;
        let dpo_ref = dev.alloc_zeros::<f32>(b_par * nh_par * sp_ref * 512)?;
        let dml_ref = dev.alloc_zeros::<f32>(b_par * nh_par * sp_ref * 2)?;
        let dpo_hy = dev.alloc_zeros::<f32>(b_par * nh_par * sp_tot * 512)?;
        let dml_hy = dev.alloc_zeros::<f32>(b_par * nh_par * sp_tot * 2)?;
        let dpo_4h = dev.alloc_zeros::<f32>(b_par * nh_par * sp_ref * 512)?;
        let dml_4h = dev.alloc_zeros::<f32>(b_par * nh_par * sp_ref * 2)?;

        // Reference: old 1-head scalar batched BF12
        let mut aref = KArgs::new();
        aref.v(dp(&dq)).v(dp(&kv12_ptrs_d)).v(dp(&base_ptrs_d)).v(dp(&d_rlane)).v(dp(&d_slen))
            .v(dp(&dpo_ref)).v(dp(&dml_ref)).v(b_par as i32).v(nh_par as i32).v(sp_ref as i32).v(scale).v(2i32);
        k.launch("ling32_mla_attn_splitk_batched", (nh_par as u32, b_par as u32, sp_ref as u32), (256, 1, 1), 0, &mut aref)?;

        // Exact 4-head full-range batched (start_pos=0) -> verify < 1e-5 FP32 match to scalar ref!
        let mut a4h = KArgs::new();
        a4h.v(dp(&dq)).v(dp(&kv12_ptrs_d)).v(dp(&base_ptrs_d)).v(dp(&d_rlane)).v(dp(&d_slen))
            .v(dp(&dpo_4h)).v(dp(&dml_4h)).v(b_par as i32).v(nh_par as i32).v(0i32)
            .v(sp_ref as i32).v(0i32).v(sp_ref as i32).v(scale).v(2i32);
        k.launch("ling32_mla_attn_suffix_batched", (nh_par.div_ceil(4) as u32, b_par as u32, sp_ref as u32), (64, 1, 1), 0, &mut a4h)?;

        // Hydragen: shared-prefix TC BF12 [0..384) + private-suffix 4-head BF12 [384..slens[b])
        let nqt_p = (b_par * nh_par).div_ceil(16) as u32;
        let packed = ((sp_tot as i32) << 16) | (sp_p as i32);
        let mut apx = KArgs::new();
        apx.v(dp(&dq)).v(dp(&kv12_lanes[0])).v(dp(&base_lanes[0])).v(dp(&d_pslen))
            .v(dp(&dpo_hy)).v(dp(&dml_hy)).v(b_par as i32).v(nh_par as i32).v(packed).v(scale).v(0i32);
        k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt_p, sp_p as u32, 1), (128, 1, 1), 0, &mut apx)?;
        let mut asuf = KArgs::new();
        asuf.v(dp(&dq)).v(dp(&kv12_ptrs_d)).v(dp(&base_ptrs_d)).v(dp(&d_rlane)).v(dp(&d_slen))
            .v(dp(&dpo_hy)).v(dp(&dml_hy)).v(b_par as i32).v(nh_par as i32).v(p_shared as i32)
            .v(sp_s as i32).v(sp_p as i32).v(sp_tot as i32).v(scale).v(2i32);
        k.launch("ling32_mla_attn_suffix_batched", (nh_par.div_ceil(4) as u32, b_par as u32, sp_s as u32), (64, 1, 1), 0, &mut asuf)?;

        // Also check BF16 Hydragen merge exactness against BF12 Hydragen (< 1e-5!)
        let dpo_hy16 = dev.alloc_zeros::<f32>(b_par * nh_par * sp_tot * 512)?;
        let dml_hy16 = dev.alloc_zeros::<f32>(b_par * nh_par * sp_tot * 2)?;
        let mut apx16 = KArgs::new();
        apx16.v(dp(&dq)).v(dp(&kv16_lanes[0])).v(dp(&d_pslen))
            .v(dp(&dpo_hy16)).v(dp(&dml_hy16)).v(b_par as i32).v(nh_par as i32).v(packed).v(scale).v(0i32);
        k.launch("ling32_mla_attn_tc_splitk", (nqt_p, sp_p as u32, 1), (128, 1, 1), 0, &mut apx16)?;
        let mut asuf16 = KArgs::new();
        asuf16.v(dp(&dq)).v(dp(&kv16_ptrs_d)).v(dp(&base_ptrs_d)).v(dp(&d_rlane)).v(dp(&d_slen))
            .v(dp(&dpo_hy16)).v(dp(&dml_hy16)).v(b_par as i32).v(nh_par as i32).v(p_shared as i32)
            .v(sp_s as i32).v(sp_p as i32).v(sp_tot as i32).v(scale).v(0i32);
        k.launch("ling32_mla_attn_suffix_batched", (nh_par.div_ceil(4) as u32, b_par as u32, sp_s as u32), (64, 1, 1), 0, &mut asuf16)?;
        k.sync()?;

        let o_ref = merge_cpu(&dev.dtoh_sync_copy(&dpo_ref)?, &dev.dtoh_sync_copy(&dml_ref)?, b_par, nh_par, sp_ref);
        let o_4h = merge_cpu(&dev.dtoh_sync_copy(&dpo_4h)?, &dev.dtoh_sync_copy(&dml_4h)?, b_par, nh_par, sp_ref);
        let o_hy = merge_cpu(&dev.dtoh_sync_copy(&dpo_hy)?, &dev.dtoh_sync_copy(&dml_hy)?, b_par, nh_par, sp_tot);
        let o_hy16 = merge_cpu(&dev.dtoh_sync_copy(&dpo_hy16)?, &dev.dtoh_sync_copy(&dml_hy16)?, b_par, nh_par, sp_tot);
        let e_4h = rel_l2(&o_4h, &o_ref);
        let e_hy = rel_l2(&o_hy, &o_ref);
        let e_12_16 = rel_l2(&o_hy, &o_hy16);
        assert!(e_4h < 1e-5, "4-head batched exactness error={e_4h}");
        assert!(e_hy < 3e-3, "Hydragen BF12 TC+suffix merge error={e_hy}");
        assert!(e_12_16 < 1e-5, "Hydragen BF12 vs BF16 error={e_12_16}");

        // 2. Standalone c16 (B=16) 16K shared prefix + 512 unique suffix microbench (TP1 nh=32 & TP8 nh=4)
        let (bm, bpfx, bsuf) = (16usize, 16_384usize, 512usize);
        let btot = bpfx + bsuf;
        let mut b_kv12 = Vec::with_capacity(bm);
        let mut b_base = Vec::with_capacity(bm);
        for _ in 0..bm {
            b_kv12.push(dev.alloc_zeros::<u8>(btot * 864)?);
            b_base.push(dev.htod_sync_copy(&vec![0x7070u16; btot])?);
        }
        let d_bkp = dev.htod_sync_copy(&b_kv12.iter().map(dp).collect::<Vec<_>>())?;
        let d_bbp = dev.htod_sync_copy(&b_base.iter().map(dp).collect::<Vec<_>>())?;
        let d_brl = dev.htod_sync_copy(&(0..bm as i32).collect::<Vec<_>>())?;
        let d_bsl = dev.htod_sync_copy(&vec![btot as i32; bm])?;
        let d_bpsl = dev.htod_sync_copy(&vec![bpfx as i32; bm])?;

        for &b_nh in &[32usize, 4usize] {
            let d_bq = dev.alloc_zeros::<f32>(bm * b_nh * 576)?;
            let d_bpo = dev.alloc_zeros::<f32>(bm * b_nh * 32 * 512)?;
            let d_bml = dev.alloc_zeros::<f32>(bm * b_nh * 32 * 2)?;
            let nqt = (bm * b_nh).div_ceil(16) as u32;
            let (hp, hs) = (31usize, 1usize);
            let htot = hp + hs;
            let hpack = ((htot as i32) << 16) | (hp as i32);

            let time_fn = |mut f: Box<dyn FnMut() -> Result<()>>| -> Result<f64> {
                for _ in 0..2 { f()?; }
                k.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..10 { f()?; }
                k.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / 10.0)
            };
            let us_old = time_fn(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkp)).v(dp(&d_bbp)).v(dp(&d_brl)).v(dp(&d_bsl))
                    .v(dp(&d_bpo)).v(dp(&d_bml)).v(bm as i32).v(b_nh as i32).v(32i32).v(scale).v(2i32);
                k.launch("ling32_mla_attn_splitk_batched", (b_nh as u32, bm as u32, 32), (256, 1, 1), 0, &mut a)
            }))?;
            let us_4h = time_fn(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&d_bq)).v(dp(&d_bkp)).v(dp(&d_bbp)).v(dp(&d_brl)).v(dp(&d_bsl))
                    .v(dp(&d_bpo)).v(dp(&d_bml)).v(bm as i32).v(b_nh as i32).v(0i32)
                    .v(32i32).v(0i32).v(32i32).v(scale).v(2i32);
                k.launch("ling32_mla_attn_suffix_batched", (b_nh.div_ceil(4) as u32, bm as u32, 32), (64, 1, 1), 0, &mut a)
            }))?;
            let us_hy = time_fn(Box::new(|| {
                let mut ap = KArgs::new();
                ap.v(dp(&d_bq)).v(dp(&b_kv12[0])).v(dp(&b_base[0])).v(dp(&d_bpsl))
                    .v(dp(&d_bpo)).v(dp(&d_bml)).v(bm as i32).v(b_nh as i32).v(hpack).v(scale).v(0i32);
                k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt, hp as u32, 1), (128, 1, 1), 0, &mut ap)?;
                let mut asu = KArgs::new();
                asu.v(dp(&d_bq)).v(dp(&d_bkp)).v(dp(&d_bbp)).v(dp(&d_brl)).v(dp(&d_bsl))
                    .v(dp(&d_bpo)).v(dp(&d_bml)).v(bm as i32).v(b_nh as i32).v(bpfx as i32)
                    .v(hs as i32).v(hp as i32).v(htot as i32).v(scale).v(2i32);
                k.launch("ling32_mla_attn_suffix_batched", (b_nh.div_ceil(4) as u32, bm as u32, hs as u32), (64, 1, 1), 0, &mut asu)
            }))?;
            eprintln!(
                "[C3_HYDRAGEN_C16_16K+512] nh={b_nh:2} | old_scalar={us_old:8.1}us  4h_noshare={us_4h:7.1}us ({:.2}x)  hydragen={us_hy:6.1}us ({:.2}x vs old, {:.2}x vs 4h!)",
                us_old / us_4h, us_old / us_hy, us_4h / us_hy
            );
            assert!(us_old / us_hy >= 2.5, "C3 gate failed: speedup {:.2}x < 2.5x", us_old / us_hy);
        }
        eprintln!("[C3_HYDRAGEN_PARITY] e_4h={e_4h:.2e} e_hy_vs_ref={e_hy:.2e} e_bf12_vs_bf16={e_12_16:.2e}");
        Ok(())
    }

    #[test]
    fn mla_prefill_tc64_parity_and_splits() -> Result<()> {
        // 1. Wave-optimal Split-K unit assertions across TP=8/4/1 & chunk sizes 64..1024
        assert_eq!(mla_prefill_splits(64, 8, 3), 1);   // short ctx (<=2K) -> 1 split
        assert_eq!(mla_prefill_splits(64, 32, 3), 3);  // TP=8 M=1024 long ctx -> 192 = 4*48 CTAs (0 tail!)
        assert_eq!(mla_prefill_splits(16, 32, 12), 3); // TP=8 M=256 Sarathi -> 48 = 1*48 CTAs
        assert_eq!(mla_prefill_splits(8, 32, 12), 6);  // TP=8 M=128 Sarathi -> 48 = 1*48 CTAs
        assert_eq!(mla_prefill_splits(4, 32, 12), 12); // TP=8 M=64 COPYPF -> 48 = 1*48 CTAs
        assert_eq!(mla_prefill_splits(512, 32, 1), 1); // TP=1 M=1024 -> 512 CTAs, 1 split

        // 2. Default lossless --kv-cache bf12 verification (Gemma4 parser)
        assert_eq!(crate::gemma4::model::G4KvMode::parse("auto"), crate::gemma4::model::G4KvMode::Bf12);
        assert_eq!(crate::gemma4::model::G4KvMode::parse("bf12"), crate::gemma4::model::G4KvMode::Bf12);
        assert_eq!(crate::gemma4::model::G4KvMode::parse("bf16"), crate::gemma4::model::G4KvMode::Bf16);
        assert_eq!(crate::gemma4::model::G4KvMode::parse("fp8"), crate::gemma4::model::G4KvMode::Fp8);

        // 3. GPU parity across BF16, BF12, FP8, odd tail M=73 (nq % 64 != 0), TP=8 (nh=4) & TP=1 (nh=32), n_splits=1 & 3
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x64af_91e2_33b7_0042u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };
        let merge_cpu = |po: &[f32], ml: &[f32], m: usize, nh: usize, nsp: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; m * nh * 512];
            for q in 0..m * nh {
                let mut mg = -1e30f32;
                for sp in 0..nsp { mg = mg.max(ml[(q * nsp + sp) * 2]); }
                let mut lg = 0.0f32;
                for sp in 0..nsp {
                    let mv = ml[(q * nsp + sp) * 2];
                    let lv = ml[(q * nsp + sp) * 2 + 1];
                    if lv > 0.0 { lg += lv * (mv - mg).exp(); }
                }
                let il = if lg > 0.0 { 1.0 / lg } else { 0.0 };
                for r in 0..512 {
                    let mut acc = 0.0f32;
                    for sp in 0..nsp {
                        let mv = ml[(q * nsp + sp) * 2];
                        let lv = ml[(q * nsp + sp) * 2 + 1];
                        if lv > 0.0 { acc += po[(q * nsp + sp) * 512 + r] * (mv - mg).exp(); }
                    }
                    out[q * 512 + r] = acc * il;
                }
            }
            out
        };

        let seq = 512usize;
        let kv_raw: Vec<u16> = (0..seq * 576).map(|_| half::bf16::from_f32(nxt() * 0.7).to_bits()).collect();
        let kv_norm: Vec<u16> = vec![half::bf16::from_f32(1.0).to_bits(); 512];
        let cpos: Vec<i32> = (0..seq as i32).collect();
        let pos3: Vec<i32> = (0..seq as i32).flat_map(|i| [i, i, i]).collect();
        let dkv_in = dev.htod_sync_copy(&kv_raw)?;
        let dkn = dev.htod_sync_copy(&kv_norm)?;
        let dcpos = dev.htod_sync_copy(&cpos)?;
        let dp3 = dev.htod_sync_copy(&pos3)?;
        let dkv16 = dev.alloc_zeros::<u16>(seq * 576)?;
        let dkv8 = dev.alloc_zeros::<u8>(seq * 576)?;
        let dsc8 = dev.alloc_zeros::<f32>(seq)?;
        let dkv12 = dev.alloc_zeros::<u8>(seq * 864)?;
        let dbase12 = dev.alloc_zeros::<u16>(seq)?;

        let mut ap0 = KArgs::new();
        ap0.v(dp(&dkv_in)).v(dp(&dkn)).v(dp(&dkv16)).v(0u64).v(0u64).v(dp(&dcpos)).v(dp(&dp3))
            .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(0i32);
        k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap0)?;
        let mut ap1 = KArgs::new();
        ap1.v(dp(&dkv_in)).v(dp(&dkn)).v(0u64).v(dp(&dkv8)).v(dp(&dsc8)).v(dp(&dcpos)).v(dp(&dp3))
            .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(1i32);
        k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap1)?;
        let mut ap2 = KArgs::new();
        ap2.v(dp(&dkv_in)).v(dp(&dkn)).v(0u64).v(dp(&dkv12)).v(dp(&dbase12)).v(dp(&dcpos)).v(dp(&dp3))
            .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32);
        k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap2)?;

        let scale = (192.0f32).sqrt().recip();
        const TC64_SMEM: u32 = 100_608;
        for &(m, nh, nsp) in &[(73usize, 4usize, 3usize), (64usize, 4usize, 6usize), (48usize, 32usize, 1usize)] {
            let q_abs: Vec<f32> = (0..m * nh * 576).map(|_| nxt() * 0.5).collect();
            let slens: Vec<i32> = (0..m).map(|i| (seq - m + i + 1) as i32).collect();
            let dq = dev.htod_sync_copy(&q_abs)?;
            let dsl = dev.htod_sync_copy(&slens)?;
            let dpo_ref = dev.alloc_zeros::<f32>(m * nh * 512)?;
            let dml_ref = dev.alloc_zeros::<f32>(m * nh * 2)?;
            let dpo16 = dev.alloc_zeros::<f32>(m * nh * nsp * 512)?;
            let dml16 = dev.alloc_zeros::<f32>(m * nh * nsp * 2)?;
            let dpo12 = dev.alloc_zeros::<f32>(m * nh * nsp * 512)?;
            let dml12 = dev.alloc_zeros::<f32>(m * nh * nsp * 2)?;
            let dpo8 = dev.alloc_zeros::<f32>(m * nh * nsp * 512)?;
            let dml8 = dev.alloc_zeros::<f32>(m * nh * nsp * 2)?;

            let mut ar = KArgs::new();
            ar.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo_ref)).v(dp(&dml_ref))
                .v(m as i32).v(nh as i32).v(1i32).v(scale);
            k.launch("ling32_mla_attn_splitk", (nh as u32, m as u32, 1), (256, 1, 1), 0, &mut ar)?;

            let nqt = (m * nh).div_ceil(64) as u32;
            let mut a16 = KArgs::new();
            a16.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo16)).v(dp(&dml16))
                .v(m as i32).v(nh as i32).v(nsp as i32).v(scale);
            k.launch("ling32_mla_prefill_tc64", (nqt, nsp as u32, 1), (512, 1, 1), TC64_SMEM, &mut a16)?;
            let mut a12 = KArgs::new();
            a12.v(dp(&dq)).v(dp(&dkv12)).v(dp(&dbase12)).v(dp(&dsl)).v(dp(&dpo12)).v(dp(&dml12))
                .v(m as i32).v(nh as i32).v(nsp as i32).v(scale);
            k.launch("ling32_mla_prefill_tc64_bf12", (nqt, nsp as u32, 1), (512, 1, 1), TC64_SMEM, &mut a12)?;
            let mut a8 = KArgs::new();
            a8.v(dp(&dq)).v(dp(&dkv8)).v(dp(&dsc8)).v(dp(&dsl)).v(dp(&dpo8)).v(dp(&dml8))
                .v(m as i32).v(nh as i32).v(nsp as i32).v(scale);
            k.launch("ling32_mla_prefill_tc64_fp8", (nqt, nsp as u32, 1), (512, 1, 1), TC64_SMEM, &mut a8)?;
            k.sync()?;

            let o_ref = merge_cpu(&dev.dtoh_sync_copy(&dpo_ref)?, &dev.dtoh_sync_copy(&dml_ref)?, m, nh, 1);
            let o16 = merge_cpu(&dev.dtoh_sync_copy(&dpo16)?, &dev.dtoh_sync_copy(&dml16)?, m, nh, nsp);
            let o12 = merge_cpu(&dev.dtoh_sync_copy(&dpo12)?, &dev.dtoh_sync_copy(&dml12)?, m, nh, nsp);
            let o8 = merge_cpu(&dev.dtoh_sync_copy(&dpo8)?, &dev.dtoh_sync_copy(&dml8)?, m, nh, nsp);
            let e16 = rel_l2(&o16, &o_ref);
            let e12 = rel_l2(&o12, &o_ref);
            let e12_16 = rel_l2(&o12, &o16);
            let e8 = rel_l2(&o8, &o_ref);
            eprintln!("[TC64_PARITY] m={m:2} nh={nh:2} nsp={nsp}: bf16_vs_ref={e16:.2e} bf12_vs_ref={e12:.2e} bf12_vs_bf16={e12_16:.2e} fp8_vs_ref={e8:.2e}");
            assert!(e16 < 5e-3, "tc64 bf16 m={m} nh={nh} nsp={nsp} err={e16}");
            assert!(e12 < 5e-3, "tc64 bf12 m={m} nh={nh} nsp={nsp} err={e12}");
            assert!(e12_16 < 1e-5, "tc64 bf12 vs bf16 m={m} nh={nh} nsp={nsp} err={e12_16}");
            assert!(e8 < 4e-2, "tc64 fp8 m={m} nh={nh} nsp={nsp} err={e8}");
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn mla_prefill_tc64_long_ctx_bench() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let seq = 65_536usize;
        let nh = 4usize; // TP=8
        let scale = (192.0f32).sqrt().recip();
        const TC64_SMEM: u32 = 100_608;
        let dkv16 = dev.alloc_zeros::<u16>(seq * 576)?;
        let dkv12 = dev.alloc_zeros::<u8>(seq * 864)?;
        let dbase = dev.htod_sync_copy(&vec![0x7070u16; seq])?;
        for &(m, nsp) in &[(1024usize, 3usize), (256usize, 3usize)] {
            let dq = dev.alloc_zeros::<f32>(m * nh * 576)?;
            let dsl = dev.htod_sync_copy(&(0..m).map(|i| (seq - m + i + 1) as i32).collect::<Vec<_>>())?;
            let dpo = dev.alloc_zeros::<f32>(m * nh * nsp * 512)?;
            let dml = dev.alloc_zeros::<f32>(m * nh * nsp * 2)?;
            let nqt = (m * nh).div_ceil(64) as u32;
            let time_k = |mut f: Box<dyn FnMut() -> Result<()>>| -> Result<f64> {
                f()?; k.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..3 { f()?; }
                k.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / 3.0)
            };
            let ms_old16 = time_k(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo)).v(dp(&dml)).v(m as i32).v(nh as i32).v(scale);
                k.launch("ling32_mla_prefill_tc", (nh as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut a)
            }))?;
            let ms_old12 = time_k(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&dq)).v(dp(&dkv12)).v(dp(&dbase)).v(dp(&dsl)).v(dp(&dpo)).v(dp(&dml)).v(m as i32).v(nh as i32).v(scale);
                k.launch("ling32_mla_prefill_tc_bf12", (nh as u32, m.div_ceil(16) as u32, 1), (128, 1, 1), 0, &mut a)
            }))?;
            let ms_new16 = time_k(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&dq)).v(dp(&dkv16)).v(dp(&dsl)).v(dp(&dpo)).v(dp(&dml)).v(m as i32).v(nh as i32).v(nsp as i32).v(scale);
                k.launch("ling32_mla_prefill_tc64", (nqt, nsp as u32, 1), (512, 1, 1), TC64_SMEM, &mut a)
            }))?;
            let ms_new12 = time_k(Box::new(|| {
                let mut a = KArgs::new();
                a.v(dp(&dq)).v(dp(&dkv12)).v(dp(&dbase)).v(dp(&dsl)).v(dp(&dpo)).v(dp(&dml)).v(m as i32).v(nh as i32).v(nsp as i32).v(scale);
                k.launch("ling32_mla_prefill_tc64_bf12", (nqt, nsp as u32, 1), (512, 1, 1), TC64_SMEM, &mut a)
            }))?;
            eprintln!(
                "[TC64_64K_TP8] M={m:4} nsp={nsp}: old_bf16={ms_old16:6.2}ms old_bf12={ms_old12:6.2}ms | tc64_bf16={ms_new16:5.2}ms ({:.2}x) tc64_bf12={ms_new12:5.2}ms ({:.2}x vs old12, {:.2}x vs old16)",
                ms_old16 / ms_new16, ms_old12 / ms_new12, ms_old16 / ms_new12
            );
        }
        Ok(())
    }

    /// Comprehensive parity + GB10 silicon microbench for:
    /// 1) High-BW cp.async + ldmatrix MLA v2 (`tc16_v2`, `tc32_v2`, `tc64_v2`, batched `is_batched=1`)
    /// 2) Vectorized FP8 + Block-16 NVFP4 (`392 B/tok`, E2M1 c_kv + 100% lossless BF12 k_pe)
    /// 3) Live 64K & 256K TP=8 decode/verify/Helix-shard timings!
    #[test]
    fn mla_v2_highbw_and_nvfp4_parity_bench() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let to_bf16 = |x: f32| half::bf16::from_f32(x).to_bits();
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                let d = (x as f64) - (y as f64);
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                ab += (x as f64) * (y as f64);
                aa += (x as f64) * (x as f64);
                bb += (y as f64) * (y as f64);
            }
            ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
        };
        let scale = (192.0f32).sqrt().recip();

        // 1. Parity across ALL 4 KV modes (BF16, FP8, BF12, NVFP4) on seq=337, M=5, nh=4 (tc32_v2) + M=1 (tc16_v2) + M=64 (tc64_v2)
        let seq = 337usize;
        let kv_raw: Vec<u16> = (0..seq * 576).map(|_| to_bf16(nxt() * 0.5)).collect();
        let kv_norm: Vec<u16> = (0..512).map(|_| to_bf16(0.8 + nxt() * 0.2)).collect();
        let cpos: Vec<i32> = (0..seq as i32).collect();
        let pos3: Vec<i32> = (0..seq as i32).flat_map(|p| [p, p, p]).collect();
        let d_raw = dev.htod_sync_copy(&kv_raw)?;
        let d_norm = dev.htod_sync_copy(&kv_norm)?;
        let d_cpos = dev.htod_sync_copy(&cpos)?;
        let d_pos3 = dev.htod_sync_copy(&pos3)?;

        let d_kv0 = dev.alloc_zeros::<u16>(seq * 576)?;
        let d_kv1 = dev.alloc_zeros::<u8>(seq * 576)?;
        let d_sc1 = dev.alloc_zeros::<f32>(seq)?;
        let d_kv2 = dev.alloc_zeros::<u8>(seq * 864)?;
        let d_bs2 = dev.alloc_zeros::<u16>(seq)?;
        let d_kv3 = dev.alloc_zeros::<u8>(seq * 384)?;
        let d_mt3 = dev.alloc_zeros::<u64>(seq)?;
        for (mode, kv_p, mt_p) in [
            (0i32, dp(&d_kv0), 0u64),
            (1i32, dp(&d_kv1), dp(&d_sc1)),
            (2i32, dp(&d_kv2), dp(&d_bs2)),
            (3i32, dp(&d_kv3), dp(&d_mt3)),
        ] {
            let (bf_p, u8_p) = if mode == 0 { (kv_p, 0u64) } else { (0u64, kv_p) };
            let mut ap = KArgs::new();
            ap.v(dp(&d_raw)).v(dp(&d_norm)).v(bf_p).v(u8_p).v(mt_p)
                .v(dp(&d_cpos)).v(dp(&d_pos3))
                .v(seq as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(mode);
            k.launch("ling32_mla_prep_kv_only", (seq as u32, 1, 1), (512, 1, 1), 0, &mut ap)?;
        }

        let merge_host = |po: &[f32], pml: &[f32], n_rows: usize, n_sp: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; n_rows * 512];
            for r in 0..n_rows {
                let mut mg = -1e30f32;
                for sp in 0..n_sp { mg = mg.max(pml[(r * n_sp + sp) * 2]); }
                let mut lg = 0.0f32;
                for sp in 0..n_sp {
                    let m = pml[(r * n_sp + sp) * 2];
                    let l = pml[(r * n_sp + sp) * 2 + 1];
                    if l > 0.0 { lg += l * (m - mg).exp(); }
                }
                let il = if lg > 0.0 { 1.0 / lg } else { 0.0 };
                for c in 0..512 {
                    let mut acc = 0.0f32;
                    for sp in 0..n_sp {
                        let m = pml[(r * n_sp + sp) * 2];
                        let l = pml[(r * n_sp + sp) * 2 + 1];
                        if l > 0.0 { acc += po[(r * n_sp + sp) * 512 + c] * (m - mg).exp(); }
                    }
                    out[r * 512 + c] = acc * il;
                }
            }
            out
        };

        for &(m, nh, use_tc64) in &[(1usize, 4usize, false), (5, 4, false), (64, 4, true)] {
            let q_f32: Vec<f32> = (0..m * nh * 576).map(|_| nxt() * 0.5).collect();
            let slens: Vec<i32> = (0..m).map(|i| (seq - m + i + 1) as i32).collect();
            let d_q = dev.htod_sync_copy(&q_f32)?;
            let d_sl = dev.htod_sync_copy(&slens)?;
            let n_sp = if use_tc64 { 3usize } else { 8usize };
            let d_po = dev.alloc_zeros::<f32>(m * nh * n_sp * 512)?;
            let d_ml = dev.alloc_zeros::<f32>(m * nh * n_sp * 2)?;

            // Scalar BF16 FP32 reference
            let mut ar = KArgs::new();
            ar.v(dp(&d_q)).v(dp(&d_kv0)).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                .v(m as i32).v(nh as i32).v(n_sp as i32).v(scale);
            k.launch("ling32_mla_attn_splitk", (nh as u32, m as u32, n_sp as u32), (256, 1, 1), 0, &mut ar)?;
            k.sync()?;
            let ref_out = merge_host(&dev.dtoh_sync_copy(&d_po)?, &dev.dtoh_sync_copy(&d_ml)?, m * nh, n_sp);

            for &(mode, kv_p, mt_p, max_rel, min_cos) in &[
                (KvMode::Bf16,  dp(&d_kv0), 0u64,       5e-3f64, 0.9999f64),
                (KvMode::Bf12,  dp(&d_kv2), dp(&d_bs2), 5e-3f64, 0.9999f64),
                (KvMode::Fp8,   dp(&d_kv1), dp(&d_sc1), 5e-2f64, 0.9985f64),
                (KvMode::Nvfp4, dp(&d_kv3), dp(&d_mt3), 2.5e-1f64, 0.97f64),
            ] {
                if use_tc64 {
                    let nqt = (m * nh).div_ceil(64) as u32;
                    let mut a = KArgs::new();
                    a.v(dp(&d_q)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                        .v(m as i32).v(nh as i32).v(n_sp as i32).v(scale).v(0i32).v(0i32).v(1i32);
                    k.launch(mode.tc64_kernel(), (nqt, n_sp as u32, 1), (512, 1, 1), 98_560, &mut a)?;
                } else {
                    let use32 = m * nh > 16;
                    let (kn, sm, qg, bt) = if use32 {
                        let (a, b) = mode.tc32_kernel(); (a, b, 32usize, 256u32)
                    } else {
                        let (a, b) = mode.tc16_kernel(); (a, b, 16usize, 128u32)
                    };
                    let nqt = (m * nh).div_ceil(qg) as u32;
                    let mut a = KArgs::new();
                    a.v(dp(&d_q)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                        .v(m as i32).v(nh as i32).v(n_sp as i32).v(scale)
                        .v(0i32).v(0i32).v(0i32).v(0i32).v(0i32).v(1i32);
                    k.launch(kn, (nqt, n_sp as u32, 1), (bt, 1, 1), sm, &mut a)?;
                }
                k.sync()?;
                let got = merge_host(&dev.dtoh_sync_copy(&d_po)?, &dev.dtoh_sync_copy(&d_ml)?, m * nh, n_sp);
                let e = rel_l2(&got, &ref_out);
                let c = cos_sim(&got, &ref_out);
                eprintln!("[MLA_V2_PARITY] M={m:2} nh={nh} tc64={use_tc64:<5} mode={:<5} rel_l2={e:.3e} cos={c:.6}", mode.label());
                assert!(e < max_rel && c > min_cos, "parity failed M={m} mode={}: rel_l2={e} cos={c}", mode.label());
            }
        }

        // 2. Live GB10 silicon microbench @ 64K and 256K: Old TC Split-K vs New cp.async v2 across all 4 KV modes & Helix 1/8!
        for &b_seq in &[65_536usize, 262_144usize] {
            let d_b0 = dev.alloc_zeros::<u16>(b_seq * 576)?;
            let d_b1 = dev.alloc_zeros::<u8>(b_seq * 576)?;
            let d_s1 = dev.htod_sync_copy(&vec![1.0f32; b_seq])?;
            let d_b2 = dev.alloc_zeros::<u8>(b_seq * 864)?;
            let d_s2 = dev.htod_sync_copy(&vec![0x7070u16; b_seq])?;
            let d_b3 = dev.alloc_zeros::<u8>(b_seq * 384)?;
            let d_s3 = dev.htod_sync_copy(&vec![0x3f800000u64 | (0x70u64 << 32); b_seq])?;

            fn time_us<F: FnMut() -> Result<()>>(k: &Ling32Kernels, mut f: F) -> Result<f64> {
                for _ in 0..2 { f()?; }
                k.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..8 { f()?; }
                k.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / 8.0)
            }

            for &(b_nh, b_m, kv_w, label) in &[
                (4usize, 1usize, 1usize, "TP8-Heads M=1"),
                (4usize, 5usize, 1usize, "TP8-Heads M=5"),
                (32usize, 1usize, 8usize, "TP8-Helix M=1"),
                (32usize, 5usize, 8usize, "TP8-Helix M=5"),
            ] {
                let d_bq = dev.alloc_zeros::<f32>(b_m * b_nh * 576)?;
                let d_bq16 = dev.alloc_zeros::<u16>(b_m * b_nh * 576)?;
                let d_bsl = dev.htod_sync_copy(&(0..b_m).map(|i| (b_seq - b_m + i + 1) as i32).collect::<Vec<_>>())?;
                let sp_v2 = 96usize;
                let d_bpo = dev.alloc_zeros::<f32>(b_m * b_nh * sp_v2 * 512)?;
                let d_bml = dev.alloc_zeros::<f32>(b_m * b_nh * sp_v2 * 2)?;

                let us_old = if kv_w == 1 {
                    let nqt_old = (b_m * b_nh).div_ceil(16) as u32;
                    time_us(k, || {
                        let mut a = KArgs::new();
                        a.v(dp(&d_bq)).v(dp(&d_b2)).v(dp(&d_s2)).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml))
                            .v(b_m as i32).v(b_nh as i32).v(32i32).v(scale).v(0i32);
                        k.launch("ling32_mla_attn_tc_splitk_bf12", (nqt_old, 32, 1), (128, 1, 1), 0, &mut a)
                    })?
                } else { 0.0 };

                let mut res = [0.0f64; 4];
                let q_is_hm = if kv_w > 1 { 1i32 } else { 0i32 };
                let q_p = if kv_w > 1 { dp(&d_bq16) } else { dp(&d_bq) };
                let n_q_tot = b_m * b_nh;
                let use48 = n_q_tot > 32;
                let use32 = n_q_tot > 16 && !use48;
                let sp_run = if use48 {
                    let nqt48 = n_q_tot.div_ceil(48);
                    (96usize / nqt48).clamp(1, 32)
                } else if kv_w > 1 && b_seq == 65_536 {
                    48usize
                } else {
                    96usize
                };
                for (mi, &(mode, kv_p, mt_p)) in [
                    (KvMode::Bf16, dp(&d_b0), 0u64),
                    (KvMode::Bf12, dp(&d_b2), dp(&d_s2)),
                    (KvMode::Fp8,  dp(&d_b1), dp(&d_s1)),
                    (KvMode::Nvfp4, dp(&d_b3), dp(&d_s3)),
                ].iter().enumerate() {
                    let (kn, sm, qg, bt) = if use48 {
                        let (a, b) = mode.tc48_kernel(); (a, b, 48usize, 384u32)
                    } else if use32 {
                        let (a, b) = mode.tc32_kernel(); (a, b, 32usize, 256u32)
                    } else {
                        let (a, b) = mode.tc16_kernel(); (a, b, 16usize, 128u32)
                    };
                    let nqt = n_q_tot.div_ceil(qg) as u32;
                    res[mi] = time_us(k, || {
                        let mut a = KArgs::new();
                        a.v(q_p).v(kv_p).v(mt_p).v(dp(&d_bsl)).v(dp(&d_bpo)).v(dp(&d_bml))
                            .v(b_m as i32).v(b_nh as i32).v(sp_run as i32).v(scale)
                            .v(0i32).v(0i32).v(q_is_hm).v(0i32).v(0i32).v(kv_w as i32);
                        k.launch(kn, (nqt, sp_run as u32, 1), (bt, 1, 1), sm, &mut a)
                    })?;
                }
                let bw_bf12 = ((b_seq / kv_w) as f64 * 866.0) / (res[1] * 1e3);
                eprintln!(
                    "[MLA_V2_BENCH {}K] {label:13} | old_bf12={us_old:7.1}us | v2: bf16={:7.1}us bf12={:7.1}us ({:.1} GB/s) fp8={:7.1}us nvfp4={:7.1}us",
                    b_seq / 1024, res[0], res[1], bw_bf12, res[2], res[3]
                );
            }
        }

        // 3. Direct M=1024 L=225,547 TP8-Helix Prefill head-to-head: tc32_v2 vs tc48_v2 (cp.async!) vs tc64_v2 (swizzled!)
        {
            fn time_pf<F: FnMut() -> Result<()>>(k: &Ling32Kernels, mut f: F) -> Result<f64> {
                for _ in 0..2 { f()?; }
                k.sync()?;
                let t0 = std::time::Instant::now();
                let iters = 5usize;
                for _ in 0..iters { f()?; }
                k.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
            }
            let p_m = 1024usize;
            let p_nh = 32usize;
            let p_seq = 225_547usize;
            let p_kv_w = 8usize;
            let p_lcap = helix_local_cap(p_seq, p_kv_w);
            let d_p0 = dev.alloc_zeros::<u16>(p_lcap * 576)?;
            let d_p1 = dev.alloc_zeros::<u8>(p_lcap * 576)?;
            let d_ps1 = dev.alloc_zeros::<f32>(p_lcap)?;
            let d_p2 = dev.alloc_zeros::<u8>(p_lcap * 864)?;
            let d_ps2 = dev.alloc_zeros::<u16>(p_lcap)?;
            let d_p3 = dev.alloc_zeros::<u8>(p_lcap * 384)?;
            let d_ps3 = dev.alloc_zeros::<u64>(p_lcap)?;
            let d_pq16 = dev.alloc_zeros::<u16>(p_m * p_nh * 576)?;
            let d_psl = dev.htod_sync_copy(&(0..p_m).map(|i| (p_seq - p_m + i + 1) as i32).collect::<Vec<_>>())?;
            let d_ppo = dev.alloc_zeros::<f32>(p_m * p_nh * 512)?;
            let d_pml = dev.alloc_zeros::<f32>(p_m * p_nh * 2)?;
            let n_q_tot = p_m * p_nh;
            for &(label_m, mode, kv_p, mt_p) in &[
                ("bf16",  KvMode::Bf16,  dp(&d_p0), 0u64),
                ("bf12",  KvMode::Bf12,  dp(&d_p2), dp(&d_ps2)),
                ("fp8",   KvMode::Fp8,   dp(&d_p1), dp(&d_ps1)),
                ("nvfp4", KvMode::Nvfp4, dp(&d_p3), dp(&d_ps3)),
            ] {
                let (k32, sm32) = mode.tc32_kernel();
                let t32 = time_pf(k, || {
                    let mut a = KArgs::new();
                    a.v(dp(&d_pq16)).v(kv_p).v(mt_p).v(dp(&d_psl)).v(dp(&d_ppo)).v(dp(&d_pml))
                        .v(p_m as i32).v(p_nh as i32).v(1i32).v(scale)
                        .v(0i32).v(0i32).v(1i32).v(0i32).v(0i32).v(p_kv_w as i32);
                    k.launch(k32, (n_q_tot.div_ceil(32) as u32, 1, 1), (256, 1, 1), sm32, &mut a)
                })?;
                let (k48, sm48) = mode.tc48_kernel();
                let t48 = time_pf(k, || {
                    let mut a = KArgs::new();
                    a.v(dp(&d_pq16)).v(kv_p).v(mt_p).v(dp(&d_psl)).v(dp(&d_ppo)).v(dp(&d_pml))
                        .v(p_m as i32).v(p_nh as i32).v(1i32).v(scale)
                        .v(0i32).v(0i32).v(1i32).v(0i32).v(0i32).v(p_kv_w as i32);
                    k.launch(k48, (n_q_tot.div_ceil(48) as u32, 1, 1), (384, 1, 1), sm48, &mut a)
                })?;
                let t64 = time_pf(k, || {
                    let mut a = KArgs::new();
                    a.v(dp(&d_pq16)).v(kv_p).v(mt_p).v(dp(&d_psl)).v(dp(&d_ppo)).v(dp(&d_pml))
                        .v(p_m as i32).v(p_nh as i32).v(1i32).v(scale)
                        .v(1i32).v(0i32).v(p_kv_w as i32);
                    k.launch(mode.tc64_kernel(), (n_q_tot.div_ceil(64) as u32, 1, 1), (512, 1, 1), 98_560, &mut a)
                })?;
                eprintln!(
                    "[MLA_PF_225K M=1024 TP8-Helix] {:5} | tc32={:7.1}us  tc48(cp.async)={:7.1}us  tc64(swiz)={:7.1}us",
                    label_m, t32, t48, t64
                );
            }
        }
        Ok(())
    }

    /// Full multi-threaded GPU loopback oracle for C46-MLA Helix across worlds 2, 3, 4, 6, 8:
    /// verifies 16-token striped KV ownership + 1-RTT Q_abs AG + local 1/W attention + pack_oml
    /// + 1-RTT A2A + helix_merge_uv_gate matches the exact TP=1 Heads oracle across:
    ///   - edge lengths (1, 17, 133), M=1 decode, M=5 verify, M=64 prefill (tc64_v2),
    ///   - Hydragen shared-prefix + private-suffix (B=4),
    ///   - ALL 4 KV modes (BF16, BF12, FP8, NVFP4)!
    #[test]
    fn c46_helix_tp_loopback_oracle() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let to_bf16 = |x: f32| half::bf16::from_f32(x).to_bits();
        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                let d = (x as f64) - (y as f64);
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };
        let h_all = 32usize;
        let scale = (192.0f32).sqrt().recip();

        // Shared random MLA layer weights (W_uk, W_uv, kv_a_norm, g_head)
        let w_uk_all: Vec<u16> = (0..h_all * 128 * 512).map(|_| to_bf16(nxt() * 0.15)).collect();
        let w_uv_all: Vec<u16> = (0..h_all * 128 * 512).map(|_| to_bf16(nxt() * 0.15)).collect();
        let kv_norm_h: Vec<u16> = (0..512).map(|_| to_bf16(0.8 + nxt() * 0.2)).collect();

        // Test matrix: (world, seq_total, m, kv_mode, use_tc64)
        let cases: &[(usize, usize, usize, KvMode, bool)] = &[
            (8,   1,  1, KvMode::Bf12,  false), // edge: only rank 0 owns 1 token, ranks 1..7 empty!
            (8,  17,  1, KvMode::Bf12,  false), // edge: ranks 0..1 partial, ranks 2..7 empty!
            (8, 133,  5, KvMode::Bf12,  false), // uneven 16-blk tail + MTP verify M=5!
            (8, 256,  5, KvMode::Bf16,  false),
            (8, 256,  5, KvMode::Fp8,   false),
            (8, 256,  5, KvMode::Nvfp4, false),
            (6, 200,  5, KvMode::Bf12,  false), // uneven head split [6,6,5,5,5,5]!
            (3, 180,  5, KvMode::Bf12,  false), // uneven head split [11,11,10]!
            (4, 211,  1, KvMode::Bf12,  false),
            (2, 195,  5, KvMode::Bf12,  false),
            (8, 320,  64, KvMode::Bf12,  true),  // tc64_v2 prefill M=64 under Helix!
            (8, 320, 128, KvMode::Bf12,  true),  // tc64_v2 swizzled prefill M=128 (q_per_h=2) under Helix!
            (8, 320,  64, KvMode::Nvfp4, true),  // tc64_v2 prefill M=64 NVFP4 under Helix!
        ];

        for &(world, seq, m, mode, use_tc64) in cases {
            let p0 = seq - m;
            let kv_raw_all: Vec<u16> = (0..seq * 576).map(|_| to_bf16(nxt() * 0.5)).collect();
            let q_full_all: Vec<u16> = (0..m * h_all * 192).map(|_| to_bf16(nxt() * 0.5)).collect();
            let g_head_all: Vec<u16> = (0..m * h_all).map(|_| to_bf16(nxt() * 0.5)).collect();
            let cpos_all: Vec<i32> = (0..seq as i32).collect();
            let pos3_all: Vec<i32> = (0..seq as i32).flat_map(|p| [p, p, p]).collect();
            let slens_m: Vec<i32> = (0..m).map(|i| (p0 + i + 1) as i32).collect();

            // 1. TP=1 Heads Oracle (exact same kv_mode, kv_world=1)
            let oracle_f32: Vec<f32> = {
                let d_raw = dev.htod_sync_copy(&kv_raw_all)?;
                let d_norm = dev.htod_sync_copy(&kv_norm_h)?;
                let d_cpos = dev.htod_sync_copy(&cpos_all)?;
                let d_pos3 = dev.htod_sync_copy(&pos3_all)?;
                let d_qfull = dev.htod_sync_copy(&q_full_all)?;
                let d_wuk = dev.htod_sync_copy(&w_uk_all)?;
                let d_wuv = dev.htod_sync_copy(&w_uv_all)?;
                let d_gh = dev.htod_sync_copy(&g_head_all)?;
                let d_sl = dev.htod_sync_copy(&slens_m)?;
                let d_qabs = dev.alloc_zeros::<f32>(m * h_all * 576)?;
                let n_sp = if use_tc64 { 2usize } else { 8usize };
                let d_po = dev.alloc_zeros::<f32>(m * h_all * n_sp * 512)?;
                let d_ml = dev.alloc_zeros::<f32>(m * h_all * n_sp * 2)?;
                let d_out = dev.alloc_zeros::<u16>(m * h_all * 128)?;

                let (d_kv16, d_kv8, d_sc1, d_bs2, d_mt3) = (
                    dev.alloc_zeros::<u16>(seq * 576)?,
                    dev.alloc_zeros::<u8>(seq * 864)?,
                    dev.alloc_zeros::<f32>(seq)?,
                    dev.alloc_zeros::<u16>(seq)?,
                    dev.alloc_zeros::<u64>(seq)?,
                );
                let (kv_p, mt_p) = match mode {
                    KvMode::Bf16 => (dp(&d_kv16), 0u64),
                    KvMode::Fp8 => (dp(&d_kv8), dp(&d_sc1)),
                    KvMode::Bf12 => (dp(&d_kv8), dp(&d_bs2)),
                    KvMode::Nvfp4 => (dp(&d_kv8), dp(&d_mt3)),
                };
                // Prep prefix [0..p0) KV-only, then chunk [p0..seq) with q_full M-RoPE
                if p0 > 0 {
                    let (bf_p, u8_p) = if mode == KvMode::Bf16 { (kv_p, 0u64) } else { (0u64, kv_p) };
                    let mut ap = KArgs::new();
                    ap.v(dp(&d_raw)).v(dp(&d_norm)).v(bf_p).v(u8_p).v(mt_p)
                        .v(dp(&d_cpos)).v(dp(&d_pos3))
                        .v(p0 as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(mode.as_i32());
                    k.launch("ling32_mla_prep_kv_only", (p0 as u32, 1, 1), (512, 1, 1), 0, &mut ap)?;
                }
                let mut ap2 = KArgs::new();
                ap2.v(dp(&d_qfull))
                    .v(dp(&d_raw) + (p0 * 576 * 2) as u64)
                    .v(dp(&d_norm)).v(kv_p).v(mt_p)
                    .v(dp(&d_cpos) + (p0 * 4) as u64)
                    .v(dp(&d_pos3) + (p0 * 3 * 4) as u64)
                    .v(m as i32).v(h_all as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32)
                    .v(mode.as_i32()).v(0i32).v(1i32);
                k.launch("ling32_mla_prep_kv_v2", (m as u32, 1, 1), (512, 1, 1), 0, &mut ap2)?;
                let mut a_abs = KArgs::new();
                a_abs.v(dp(&d_qfull)).v(dp(&d_wuk)).v(dp(&d_qabs)).v(m as i32).v(h_all as i32);
                k.launch("ling32_mla_absorb_q", (h_all as u32, m as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
                if use_tc64 {
                    let mut a = KArgs::new();
                    a.v(dp(&d_qabs)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                        .v(m as i32).v(h_all as i32).v(n_sp as i32).v(scale).v(0i32).v(0i32).v(1i32);
                    k.launch(mode.tc64_kernel(), ((m * h_all).div_ceil(64) as u32, n_sp as u32, 1), (512, 1, 1), 98_560, &mut a)?;
                } else {
                    let (kn, sm) = mode.tc32_kernel();
                    let mut a = KArgs::new();
                    a.v(dp(&d_qabs)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                        .v(m as i32).v(h_all as i32).v(n_sp as i32).v(scale)
                        .v(0i32).v(0i32).v(0i32).v(0i32).v(0i32).v(1i32);
                    k.launch(kn, ((m * h_all).div_ceil(32) as u32, n_sp as u32, 1), (256, 1, 1), sm, &mut a)?;
                }
                let mut amg = KArgs::new();
                amg.v(dp(&d_po)).v(dp(&d_ml)).v(dp(&d_wuv)).v(dp(&d_gh))
                    .v(dp(&d_out)).v(0u64).v(m as i32).v(h_all as i32).v(n_sp as i32);
                k.launch("ling32_mla_merge_uv_gate", (h_all as u32, 16, m as u32), (256, 1, 1), 0, &mut amg)?;
                k.sync()?;
                dev.dtoh_sync_copy(&d_out)?.into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect()
            };

            // 2. Multi-Rank Helix Loopback across `world` threads!
            let xs = crate::ling32::tp::xport::Xport::loopback_group(world);
            let local_cap = helix_local_cap(seq, world);
            let h_max = h_all.div_ceil(world);
            let kv_raw_arc = Arc::new(kv_raw_all);
            let q_full_arc = Arc::new(q_full_all);
            let g_head_arc = Arc::new(g_head_all);
            let w_uk_arc = Arc::new(w_uk_all.clone());
            let w_uv_arc = Arc::new(w_uv_all.clone());
            let kv_norm_arc = Arc::new(kv_norm_h.clone());

            let handles: Vec<_> = xs.into_iter().map(|x| {
                let d = dev.clone();
                let kv_raw_r = kv_raw_arc.clone();
                let q_full_r = q_full_arc.clone();
                let g_head_r = g_head_arc.clone();
                let w_uk_r = w_uk_arc.clone();
                let w_uv_r = w_uv_arc.clone();
                let kv_norm_r = kv_norm_arc.clone();
                let cpos_r = cpos_all.clone();
                let pos3_r = pos3_all.clone();
                let slens_r = slens_m.clone();
                std::thread::spawn(move || -> Result<(usize, usize, Vec<f32>)> {
                    d.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
                    let kk = Ling32Kernels::global(&d)?;
                    let r = x.rank;
                    let (h0, h1) = crate::ling32::tp::shard::split_balanced(h_all, world, r);
                    let nh = h1 - h0;

                    // Slice this rank's Q, g_head, W_uk, W_uv
                    let mut q_loc = vec![0u16; m * nh * 192];
                    let mut g_loc = vec![0u16; m * nh];
                    for t in 0..m {
                        for hl in 0..nh {
                            let hg = h0 + hl;
                            q_loc[(t * nh + hl) * 192..(t * nh + hl + 1) * 192]
                                .copy_from_slice(&q_full_r[(t * h_all + hg) * 192..(t * h_all + hg + 1) * 192]);
                            g_loc[t * nh + hl] = g_head_r[t * h_all + hg];
                        }
                    }
                    let d_raw = d.htod_sync_copy(&*kv_raw_r)?;
                    let d_norm = d.htod_sync_copy(&*kv_norm_r)?;
                    let d_cpos = d.htod_sync_copy(&cpos_r)?;
                    let d_pos3 = d.htod_sync_copy(&pos3_r)?;
                    let d_qloc = d.htod_sync_copy(&q_loc)?;
                    let d_gloc = d.htod_sync_copy(&g_loc)?;
                    let d_wuk = d.htod_sync_copy(&w_uk_r[h0 * 128 * 512..h1 * 128 * 512])?;
                    let d_wuv = d.htod_sync_copy(&w_uv_r[h0 * 128 * 512..h1 * 128 * 512])?;
                    let d_sl = d.htod_sync_copy(&slens_r)?;

                    // Allocate ONLY `local_cap` (1/W!) KV slots on this rank!
                    let (d_kv16, d_kv8, d_sc1, d_bs2, d_mt3) = (
                        d.alloc_zeros::<u16>(local_cap * 576)?,
                        d.alloc_zeros::<u8>(local_cap * 864)?,
                        d.alloc_zeros::<f32>(local_cap)?,
                        d.alloc_zeros::<u16>(local_cap)?,
                        d.alloc_zeros::<u64>(local_cap)?,
                    );
                    let (kv_p, mt_p) = match mode {
                        KvMode::Bf16 => (dp(&d_kv16), 0u64),
                        KvMode::Fp8 => (dp(&d_kv8), dp(&d_sc1)),
                        KvMode::Bf12 => (dp(&d_kv8), dp(&d_bs2)),
                        KvMode::Nvfp4 => (dp(&d_kv8), dp(&d_mt3)),
                    };

                    // Populate prefix [0..p0) into this rank's 1/W striped KV (dummy q_full with nh=0)
                    if p0 > 0 {
                        let mut ap = KArgs::new();
                        ap.v(dp(&d_qloc)).v(dp(&d_raw)).v(dp(&d_norm)).v(kv_p).v(mt_p)
                            .v(dp(&d_cpos)).v(dp(&d_pos3))
                            .v(p0 as i32).v(0i32).v(1e-6f32).v(6_000_000.0f32).v(1i32)
                            .v(mode.as_i32()).v(r as i32).v(world as i32);
                        kk.launch("ling32_mla_prep_kv_v2", (p0 as u32, 1, 1), (512, 1, 1), 0, &mut ap)?;
                    }
                    // Populate chunk [p0..seq) + M-RoPE on local Q heads
                    let mut ap2 = KArgs::new();
                    ap2.v(dp(&d_qloc))
                        .v(dp(&d_raw) + (p0 * 576 * 2) as u64)
                        .v(dp(&d_norm)).v(kv_p).v(mt_p)
                        .v(dp(&d_cpos) + (p0 * 4) as u64)
                        .v(dp(&d_pos3) + (p0 * 3 * 4) as u64)
                        .v(m as i32).v(nh as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32)
                        .v(mode.as_i32()).v(r as i32).v(world as i32);
                    kk.launch("ling32_mla_prep_kv_v2", (m as u32, 1, 1), (512, 1, 1), 0, &mut ap2)?;

                    // 1. Absorb local Q -> BF16 head-major + 1-RTT AllGather
                    let d_hq = d.alloc_zeros::<u16>(h_all * m * 576)?;
                    let mut a_abs = KArgs::new();
                    a_abs.v(dp(&d_qloc)).v(dp(&d_wuk)).v(dp(&d_hq))
                        .v(m as i32).v(nh as i32).v(h0 as i32);
                    kk.launch("ling32_mla_absorb_q_bf16_hm", (nh as u32, m as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
                    let row_bytes = m * 576 * 2;
                    let spans: Vec<(usize, usize)> = (0..world).map(|pr| {
                        let (a, b) = crate::ling32::tp::shard::split_balanced(h_all, world, pr);
                        (a * row_bytes, (b - a) * row_bytes)
                    }).collect();
                    x.all_gather_bytes(&d, dp(&d_hq), &spans)?;

                    // 2. Local 1/W KV attention across ALL 32 Q heads
                    let n_sp = if use_tc64 { 2usize } else { 8usize };
                    let d_po = d.alloc_zeros::<f32>(m * h_all * n_sp * 512)?;
                    let d_ml = d.alloc_zeros::<f32>(m * h_all * n_sp * 2)?;
                    if use_tc64 && m >= 128 {
                        let (kn, sm) = mode.tc48_kernel();
                        let mut a = KArgs::new();
                        a.v(dp(&d_hq)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                            .v(m as i32).v(h_all as i32).v(n_sp as i32).v(scale)
                            .v(0i32).v(0i32).v(1i32).v(0i32).v(r as i32).v(world as i32);
                        kk.launch(kn, ((m * h_all).div_ceil(48) as u32, n_sp as u32, 1), (384, 1, 1), sm, &mut a)?;
                    } else if use_tc64 {
                        let mut a = KArgs::new();
                        a.v(dp(&d_hq)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                            .v(m as i32).v(h_all as i32).v(n_sp as i32).v(scale)
                            .v(1i32).v(r as i32).v(world as i32);
                        kk.launch(mode.tc64_kernel(), ((m * h_all).div_ceil(64) as u32, n_sp as u32, 1), (512, 1, 1), 98_560, &mut a)?;
                    } else {
                        let (kn, sm) = mode.tc32_kernel();
                        let mut a = KArgs::new();
                        a.v(dp(&d_hq)).v(kv_p).v(mt_p).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                            .v(m as i32).v(h_all as i32).v(n_sp as i32).v(scale)
                            .v(0i32).v(0i32).v(1i32).v(0i32).v(r as i32).v(world as i32);
                        kk.launch(kn, ((m * h_all).div_ceil(32) as u32, n_sp as u32, 1), (256, 1, 1), sm, &mut a)?;
                    }

                    // 3. Pack OML -> 1-RTT All-to-All -> Helix Merge + W_uv + Gate
                    let d_src = d.alloc_zeros::<f32>(world * m * h_max * 516)?;
                    let d_dst = d.alloc_zeros::<f32>(world * m * h_max * 516)?;
                    let mut apack = KArgs::new();
                    apack.v(dp(&d_po)).v(dp(&d_ml)).v(dp(&d_src))
                        .v(m as i32).v(h_all as i32).v(n_sp as i32).v(world as i32).v(h_max as i32);
                    kk.launch("ling32_mla_helix_pack_oml", (h_all as u32, m as u32, 1), (256, 1, 1), 0, &mut apack)?;
                    x.all_to_all(&d, dp(&d_src), dp(&d_dst), m * h_max * 516 * 4)?;

                    let d_out = d.alloc_zeros::<u16>(m * nh * 128)?;
                    let mut amg = KArgs::new();
                    amg.v(dp(&d_dst)).v(dp(&d_wuv)).v(dp(&d_gloc))
                        .v(dp(&d_out)).v(0u64).v(m as i32).v(nh as i32).v(world as i32).v(h_max as i32);
                    kk.launch("ling32_mla_helix_merge_uv_gate", (nh as u32, 16, m as u32), (256, 1, 1), 0, &mut amg)?;
                    kk.sync()?;
                    let got: Vec<f32> = d.dtoh_sync_copy(&d_out)?.into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect();
                    Ok((h0, nh, got))
                })
            }).collect();

            let mut assembled = vec![0.0f32; m * h_all * 128];
            for h in handles {
                let (h0, nh, part) = h.join().expect("helix thread panicked")?;
                for t in 0..m {
                    for hl in 0..nh {
                        assembled[(t * h_all + (h0 + hl)) * 128..(t * h_all + (h0 + hl + 1)) * 128]
                            .copy_from_slice(&part[(t * nh + hl) * 128..(t * nh + hl + 1) * 128]);
                    }
                }
            }
            let err = rel_l2(&assembled, &oracle_f32);
            eprintln!("[C46_HELIX_ORACLE] W={world} seq={seq:3} M={m:2} tc64={use_tc64:<5} mode={:<5} local_cap={local_cap:3}/{seq:3} rel_l2={err:.3e}", mode.label());
            assert!(err < 2.5e-3, "C46 Helix oracle mismatch W={world} seq={seq} M={m} mode={}: rel_l2={err}", mode.label());
        }

        // 3. Hydragen Shared-Prefix + Private-Suffix Batched Helix Loopback Oracle (W=8, B=4, shared_prefix=256, varying lens)!
        {
            let world = 8usize;
            let b_lanes = 4usize;
            let shared_pfx = 256usize;
            let lane_lens = [271usize, 300, 333, 405];
            let max_seq = *lane_lens.iter().max().unwrap();
            let pfx_raw: Vec<u16> = (0..shared_pfx * 576).map(|_| to_bf16(nxt() * 0.5)).collect();
            let mut lane_raws: Vec<Vec<u16>> = Vec::with_capacity(b_lanes);
            for &ll in &lane_lens {
                let mut v = pfx_raw.clone();
                v.extend((shared_pfx * 576..ll * 576).map(|_| to_bf16(nxt() * 0.5)));
                lane_raws.push(v);
            }
            let q_b_all: Vec<u16> = (0..b_lanes * h_all * 192).map(|_| to_bf16(nxt() * 0.5)).collect();
            let g_b_all: Vec<u16> = (0..b_lanes * h_all).map(|_| to_bf16(nxt() * 0.5)).collect();
            let slens_b: Vec<i32> = lane_lens.iter().map(|&l| l as i32).collect();

            // TP=1 exact per-lane oracle (BF12)
            let mut oracle_b = vec![0.0f32; b_lanes * h_all * 128];
            let d_norm = dev.htod_sync_copy(&kv_norm_h)?;
            let d_wuk = dev.htod_sync_copy(&w_uk_all)?;
            let d_wuv = dev.htod_sync_copy(&w_uv_all)?;
            for bi in 0..b_lanes {
                let ll = lane_lens[bi];
                let cpos: Vec<i32> = (0..ll as i32).collect();
                let pos3: Vec<i32> = (0..ll as i32).flat_map(|p| [p, p, p]).collect();
                let d_raw = dev.htod_sync_copy(&lane_raws[bi])?;
                let d_cp = dev.htod_sync_copy(&cpos)?;
                let d_p3 = dev.htod_sync_copy(&pos3)?;
                let d_q = dev.htod_sync_copy(&q_b_all[bi * h_all * 192..(bi + 1) * h_all * 192])?;
                let d_g = dev.htod_sync_copy(&g_b_all[bi * h_all..(bi + 1) * h_all])?;
                let d_kv = dev.alloc_zeros::<u8>(ll * 864)?;
                let d_bs = dev.alloc_zeros::<u16>(ll)?;
                let mut ap1 = KArgs::new();
                ap1.v(dp(&d_raw)).v(dp(&d_norm)).v(0u64).v(dp(&d_kv)).v(dp(&d_bs))
                    .v(dp(&d_cp)).v(dp(&d_p3)).v((ll - 1) as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32);
                k.launch("ling32_mla_prep_kv_only", ((ll - 1) as u32, 1, 1), (512, 1, 1), 0, &mut ap1)?;
                let mut ap2 = KArgs::new();
                ap2.v(dp(&d_q)).v(dp(&d_raw) + ((ll - 1) * 576 * 2) as u64).v(dp(&d_norm)).v(dp(&d_kv)).v(dp(&d_bs))
                    .v(dp(&d_cp) + ((ll - 1) * 4) as u64).v(dp(&d_p3) + ((ll - 1) * 12) as u64)
                    .v(1i32).v(h_all as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32).v(0i32).v(1i32);
                k.launch("ling32_mla_prep_kv_v2", (1, 1, 1), (512, 1, 1), 0, &mut ap2)?;
                let d_qa = dev.alloc_zeros::<f32>(h_all * 576)?;
                let mut a_abs = KArgs::new();
                a_abs.v(dp(&d_q)).v(dp(&d_wuk)).v(dp(&d_qa)).v(1i32).v(h_all as i32);
                k.launch("ling32_mla_absorb_q", (h_all as u32, 1, 1), (128, 1, 1), 0, &mut a_abs)?;
                let d_sl = dev.htod_sync_copy(&[ll as i32])?;
                let d_po = dev.alloc_zeros::<f32>(h_all * 8 * 512)?;
                let d_ml = dev.alloc_zeros::<f32>(h_all * 8 * 2)?;
                let (kn, sm) = KvMode::Bf12.tc32_kernel();
                let mut att = KArgs::new();
                att.v(dp(&d_qa)).v(dp(&d_kv)).v(dp(&d_bs)).v(dp(&d_sl)).v(dp(&d_po)).v(dp(&d_ml))
                    .v(1i32).v(h_all as i32).v(8i32).v(scale)
                    .v(0i32).v(0i32).v(0i32).v(0i32).v(0i32).v(1i32);
                k.launch(kn, (1, 8, 1), (256, 1, 1), sm, &mut att)?;
                let d_out = dev.alloc_zeros::<u16>(h_all * 128)?;
                let mut amg = KArgs::new();
                amg.v(dp(&d_po)).v(dp(&d_ml)).v(dp(&d_wuv)).v(dp(&d_g)).v(dp(&d_out)).v(0u64)
                    .v(1i32).v(h_all as i32).v(8i32);
                k.launch("ling32_mla_merge_uv_gate", (h_all as u32, 16, 1), (256, 1, 1), 0, &mut amg)?;
                k.sync()?;
                let got: Vec<f32> = dev.dtoh_sync_copy(&d_out)?.into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect();
                oracle_b[bi * h_all * 128..(bi + 1) * h_all * 128].copy_from_slice(&got);
            }

            // TP=8 Hydragen + Helix Loopback!
            let xs = crate::ling32::tp::xport::Xport::loopback_group(world);
            let local_cap = helix_local_cap(max_seq, world);
            let h_max = h_all.div_ceil(world);
            let lane_raws_arc = Arc::new(lane_raws);
            let q_b_arc = Arc::new(q_b_all);
            let g_b_arc = Arc::new(g_b_all);
            let w_uk_arc = Arc::new(w_uk_all);
            let w_uv_arc = Arc::new(w_uv_all);
            let kv_norm_arc = Arc::new(kv_norm_h);
            let handles: Vec<_> = xs.into_iter().map(|x| {
                let d = dev.clone();
                let lrs = lane_raws_arc.clone();
                let qb = q_b_arc.clone();
                let gb = g_b_arc.clone();
                let wuk = w_uk_arc.clone();
                let wuv = w_uv_arc.clone();
                let knorm = kv_norm_arc.clone();
                let slb = slens_b.clone();
                std::thread::spawn(move || -> Result<(usize, usize, Vec<f32>)> {
                    d.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
                    let kk = Ling32Kernels::global(&d)?;
                    let r = x.rank;
                    let (h0, h1) = crate::ling32::tp::shard::split_balanced(h_all, world, r);
                    let nh = h1 - h0;
                    let d_norm = d.htod_sync_copy(&*knorm)?;
                    let d_wuk = d.htod_sync_copy(&wuk[h0 * 128 * 512..h1 * 128 * 512])?;
                    let d_wuv = d.htod_sync_copy(&wuv[h0 * 128 * 512..h1 * 128 * 512])?;

                    let mut q_loc = vec![0u16; b_lanes * nh * 192];
                    let mut g_loc = vec![0u16; b_lanes * nh];
                    let mut kv_raw_last = vec![0u16; b_lanes * 576];
                    let mut cpos_last = vec![0i32; b_lanes];
                    let mut pos3_last = vec![0i32; b_lanes * 3];
                    let mut row_lane = vec![0i32; b_lanes];
                    let mut lane_kvs = Vec::with_capacity(b_lanes);
                    let mut lane_bss = Vec::with_capacity(b_lanes);
                    let mut kv_ptrs_h = Vec::with_capacity(b_lanes);
                    let mut bs_ptrs_h = Vec::with_capacity(b_lanes);
                    for bi in 0..b_lanes {
                        let ll = lane_lens[bi];
                        let d_kv = d.alloc_zeros::<u8>(local_cap * 864)?;
                        let d_bs = d.alloc_zeros::<u16>(local_cap)?;
                        let d_raw = d.htod_sync_copy(&lrs[bi])?;
                        let cp: Vec<i32> = (0..(ll - 1) as i32).collect();
                        let p3: Vec<i32> = (0..(ll - 1) as i32).flat_map(|p| [p, p, p]).collect();
                        let d_cp = d.htod_sync_copy(&cp)?;
                        let d_p3 = d.htod_sync_copy(&p3)?;
                        let mut ap1 = KArgs::new();
                        ap1.v(dp(&d_kv)).v(dp(&d_raw)).v(dp(&d_norm)).v(dp(&d_kv)).v(dp(&d_bs))
                            .v(dp(&d_cp)).v(dp(&d_p3)).v((ll - 1) as i32).v(0i32)
                            .v(1e-6f32).v(6_000_000.0f32).v(1i32).v(2i32).v(r as i32).v(world as i32);
                        kk.launch("ling32_mla_prep_kv_v2", ((ll - 1) as u32, 1, 1), (512, 1, 1), 0, &mut ap1)?;
                        kv_ptrs_h.push(dp(&d_kv));
                        bs_ptrs_h.push(dp(&d_bs));
                        lane_kvs.push(d_kv);
                        lane_bss.push(d_bs);
                        kv_raw_last[bi * 576..(bi + 1) * 576].copy_from_slice(&lrs[bi][(ll - 1) * 576..ll * 576]);
                        cpos_last[bi] = (ll - 1) as i32;
                        pos3_last[bi * 3..bi * 3 + 3].copy_from_slice(&[(ll - 1) as i32; 3]);
                        row_lane[bi] = bi as i32;
                        for hl in 0..nh {
                            let hg = h0 + hl;
                            q_loc[(bi * nh + hl) * 192..(bi * nh + hl + 1) * 192]
                                .copy_from_slice(&qb[(bi * h_all + hg) * 192..(bi * h_all + hg + 1) * 192]);
                            g_loc[bi * nh + hl] = gb[bi * h_all + hg];
                        }
                    }
                    let d_qloc = d.htod_sync_copy(&q_loc)?;
                    let d_gloc = d.htod_sync_copy(&g_loc)?;
                    let d_kvl = d.htod_sync_copy(&kv_raw_last)?;
                    let d_kptrs = d.htod_sync_copy(&kv_ptrs_h)?;
                    let d_bptrs = d.htod_sync_copy(&bs_ptrs_h)?;
                    let d_rl = d.htod_sync_copy(&row_lane)?;
                    let d_cpl = d.htod_sync_copy(&cpos_last)?;
                    let d_p3l = d.htod_sync_copy(&pos3_last)?;
                    let d_sl = d.htod_sync_copy(&slb)?;
                    let d_psl = d.htod_sync_copy(&vec![shared_pfx as i32; b_lanes])?;

                    let mut apb = KArgs::new();
                    apb.v(dp(&d_qloc)).v(dp(&d_kvl)).v(dp(&d_norm))
                        .v(dp(&d_kptrs)).v(dp(&d_bptrs)).v(dp(&d_rl)).v(dp(&d_cpl)).v(dp(&d_p3l))
                        .v(b_lanes as i32).v(nh as i32).v(1e-6f32).v(6_000_000.0f32).v(1i32)
                        .v(2i32).v(r as i32).v(world as i32);
                    kk.launch("ling32_mla_prep_kv_batched_v2", (b_lanes as u32, 1, 1), (512, 1, 1), 0, &mut apb)?;

                    let d_hq = d.alloc_zeros::<u16>(h_all * b_lanes * 576)?;
                    let mut a_abs = KArgs::new();
                    a_abs.v(dp(&d_qloc)).v(dp(&d_wuk)).v(dp(&d_hq)).v(b_lanes as i32).v(nh as i32).v(h0 as i32);
                    kk.launch("ling32_mla_absorb_q_bf16_hm", (nh as u32, b_lanes as u32, 1), (128, 1, 1), 0, &mut a_abs)?;
                    let row_bytes = b_lanes * 576 * 2;
                    let spans: Vec<(usize, usize)> = (0..world).map(|pr| {
                        let (a, b) = crate::ling32::tp::shard::split_balanced(h_all, world, pr);
                        (a * row_bytes, (b - a) * row_bytes)
                    }).collect();
                    x.all_gather_bytes(&d, dp(&d_hq), &spans)?;

                    let (sp_p, sp_s) = (4usize, 2usize);
                    let sp_tot = sp_p + sp_s;
                    let d_po = d.alloc_zeros::<f32>(b_lanes * h_all * sp_tot * 512)?;
                    let d_ml = d.alloc_zeros::<f32>(b_lanes * h_all * sp_tot * 2)?;
                    let packed_pfx = ((sp_tot as i32) << 24) | (sp_p as i32);
                    let mut apx = KArgs::new();
                    apx.v(dp(&d_hq)).v(kv_ptrs_h[0]).v(bs_ptrs_h[0]).v(dp(&d_psl))
                        .v(dp(&d_po)).v(dp(&d_ml))
                        .v(b_lanes as i32).v(h_all as i32).v(packed_pfx).v(scale)
                        .v(1i32).v(r as i32).v(world as i32);
                    kk.launch(KvMode::Bf12.tc64_kernel(), ((b_lanes * h_all).div_ceil(64) as u32, sp_p as u32, 1), (512, 1, 1), 98_560, &mut apx)?;

                    let (ks, sms) = KvMode::Bf12.tc32_kernel();
                    let packed_suf = ((sp_tot as i32) << 24) | ((sp_p as i32) << 12) | (sp_s as i32);
                    let mut asuf = KArgs::new();
                    asuf.v(dp(&d_hq)).v(dp(&d_kptrs)).v(dp(&d_bptrs)).v(dp(&d_sl))
                        .v(dp(&d_po)).v(dp(&d_ml))
                        .v(b_lanes as i32).v(h_all as i32).v(packed_suf).v(scale)
                        .v(shared_pfx as i32).v(0i32).v(1i32).v(1i32).v(r as i32).v(world as i32);
                    kk.launch(ks, (1, sp_s as u32, b_lanes as u32), (256, 1, 1), sms, &mut asuf)?;

                    let d_src = d.alloc_zeros::<f32>(world * b_lanes * h_max * 516)?;
                    let d_dst = d.alloc_zeros::<f32>(world * b_lanes * h_max * 516)?;
                    let mut apack = KArgs::new();
                    apack.v(dp(&d_po)).v(dp(&d_ml)).v(dp(&d_src))
                        .v(b_lanes as i32).v(h_all as i32).v(sp_tot as i32).v(world as i32).v(h_max as i32);
                    kk.launch("ling32_mla_helix_pack_oml", (h_all as u32, b_lanes as u32, 1), (256, 1, 1), 0, &mut apack)?;
                    x.all_to_all(&d, dp(&d_src), dp(&d_dst), b_lanes * h_max * 516 * 4)?;

                    let d_out = d.alloc_zeros::<u16>(b_lanes * nh * 128)?;
                    let mut amg = KArgs::new();
                    amg.v(dp(&d_dst)).v(dp(&d_wuv)).v(dp(&d_gloc)).v(dp(&d_out)).v(0u64)
                        .v(b_lanes as i32).v(nh as i32).v(world as i32).v(h_max as i32);
                    kk.launch("ling32_mla_helix_merge_uv_gate", (nh as u32, 16, b_lanes as u32), (256, 1, 1), 0, &mut amg)?;
                    kk.sync()?;
                    drop(lane_kvs);
                    drop(lane_bss);
                    let got: Vec<f32> = d.dtoh_sync_copy(&d_out)?.into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect();
                    Ok((h0, nh, got))
                })
            }).collect();

            let mut assembled_b = vec![0.0f32; b_lanes * h_all * 128];
            for h in handles {
                let (h0, nh, part) = h.join().expect("hydragen helix thread panicked")?;
                for bi in 0..b_lanes {
                    for hl in 0..nh {
                        assembled_b[(bi * h_all + (h0 + hl)) * 128..(bi * h_all + (h0 + hl + 1)) * 128]
                            .copy_from_slice(&part[(bi * nh + hl) * 128..(bi * nh + hl + 1) * 128]);
                    }
                }
            }
            let err_hy = rel_l2(&assembled_b, &oracle_b);
            eprintln!("[C46_HELIX_HYDRAGEN] W=8 B=4 pfx=256 lens={lane_lens:?} local_cap={local_cap}/{max_seq} rel_l2={err_hy:.3e}");
            assert!(err_hy < 2.5e-3, "C46 Helix Hydragen mismatch: rel_l2={err_hy}");
        }
        Ok(())
    }

    #[test]
    fn prefill_pacer_and_pinned_meta_roundtrip() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let mut pacer = PrefillPacer::new(&dev)?;
        let d_ids = dev.alloc_zeros::<u32>(MAX_CHUNK)?;
        let d_pos3d = dev.alloc_zeros::<i32>(MAX_CHUNK * 3)?;
        let d_cpos = dev.alloc_zeros::<i32>(MAX_CHUNK)?;
        let d_slens = dev.alloc_zeros::<i32>(MAX_CHUNK)?;

        for iter in 0..8usize {
            pacer.wait_mid()?;
            let m = if iter % 2 == 0 { MAX_CHUNK } else { 37 };
            let p0 = iter * 1024;
            let ids: Vec<u32> = (0..m).map(|i| (iter as u32 * 10000) + i as u32 + 7).collect();
            let pos_3d: Vec<[i32; 3]> = (0..m).map(|i| [(p0 + i) as i32, (p0 + i + 1) as i32, (p0 + i + 2) as i32]).collect();
            let slot = pacer.upload_forward_meta(
                k, &ids, &pos_3d, p0, dp(&d_ids), dp(&d_pos3d), dp(&d_cpos), dp(&d_slens),
            )?;
            pacer.record_mid(k)?;
            pacer.wait_mid()?;
            k.sync()?;
            let got_ids = dev.dtoh_sync_copy(&d_ids)?;
            let got_pos = dev.dtoh_sync_copy(&d_pos3d)?;
            let got_cpos = dev.dtoh_sync_copy(&d_cpos)?;
            let got_slens = dev.dtoh_sync_copy(&d_slens)?;
            assert_eq!(&got_ids[..m], &ids[..]);
            for i in 0..m {
                assert_eq!([got_pos[3 * i], got_pos[3 * i + 1], got_pos[3 * i + 2]], pos_3d[i]);
                assert_eq!(got_cpos[i], (p0 + i) as i32);
                assert_eq!(got_slens[i], (p0 + i + 1) as i32);
            }
            pacer.upload_seam(k, slot, 4242, [11, 22, 33], dp(&d_cpos), dp(&d_pos3d))?;
            k.sync()?;
            assert_eq!(dev.dtoh_sync_copy(&d_cpos)?[0], 4242);
            let gp = dev.dtoh_sync_copy(&d_pos3d)?;
            assert_eq!([gp[0], gp[1], gp[2]], [11, 22, 33]);
        }
        pacer.upload_mtp_batch(k, &[9, 8, 7], &[100, 101, 102], &[[1, 2, 3], [4, 5, 6], [7, 8, 9]], dp(&d_ids), dp(&d_cpos), dp(&d_pos3d))?;
        k.sync()?;
        assert_eq!(&dev.dtoh_sync_copy(&d_ids)?[..3], &[9, 8, 7]);
        assert_eq!(&dev.dtoh_sync_copy(&d_cpos)?[..3], &[100, 101, 102]);
        assert_eq!(&dev.dtoh_sync_copy(&d_pos3d)?[..9], &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        Ok(())
    }

    #[test]
    fn nv4_lm_head_m1_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let (n, kk) = (2048usize, 2560usize);
        let mut s = 0xfeed_face_1234_5678u64;
        let mut nxt = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / 16777216.0 - 0.5) * 0.25
        };
        let mut w_bf16: Vec<u16> = (0..n * kk).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let x_f16: Vec<u16> = (0..kk).map(|_| half::f16::from_f32(nxt() * 4.0).to_bits()).collect();
        let x_f32: Vec<f32> = x_f16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
        // Plant a clear top-1 winner at row 777
        for j in 0..kk {
            w_bf16[777 * kk + j] = half::bf16::from_f32(x_f32[j] * 0.2).to_bits();
        }
        let (wf, sf, gs) = crate::ling32::gpu::weights::quantize_bf16_to_nv4(&w_bf16, n, kk);
        let nv4 = crate::ling32::gpu::weights::Nv4LmHead {
            w: dev.htod_sync_copy(&wf)?,
            s: dev.htod_sync_copy(&sf)?,
            gs,
            n,
            k: kk,
        };
        let d_x = dev.htod_sync_copy(&x_f16)?;
        let d_y = dev.alloc_zeros::<f32>(n)?;
        nv4.gemm_m1(k, dp(&d_x), dp(&d_y))?;
        k.sync()?;
        let y_gpu = dev.dtoh_sync_copy(&d_y)?;

        // Compare against exact BF16 FP32 dot product oracle
        let mut y_bf16 = vec![0.0f32; n];
        for r in 0..n {
            let mut acc = 0.0f32;
            for j in 0..kk {
                acc += x_f32[j] * half::bf16::from_bits(w_bf16[r * kk + j]).to_f32();
            }
            y_bf16[r] = acc;
        }
        let err_bf16 = rel_l2(&y_gpu, &y_bf16);
        let gpu_top = y_gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let ref_top = y_bf16.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(gpu_top, 777);
        assert_eq!(ref_top, 777);
        assert!(err_bf16 < 0.08, "NVFP4 lm_head_m1 vs BF16 rel_l2={err_bf16}");
        eprintln!("[NV4_LM_HEAD_M1] N={n} K={kk} gs={gs:.4e} rel_l2_vs_bf16={err_bf16:.4} top1={gpu_top}");
        Ok(())
    }

    #[test]
    fn vp_gpu_sampling_and_mtp_dds_tp_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let _ = Ling32Kernels::global(&dev)?;

        let ref_filtered_row = |full_row: &[f32], world: usize, vn: usize, inv_t: f32, top_p: f32, top_k: usize, seed: u64, pos: u64| -> (u32, f32) {
            // Exact match to vocab-parallel top-64 extraction per rank followed by global merge
            // (identical to full vocab whenever top_k in 1..=64, and identical to legacy CPU top-64 merge for top_k == 0).
            let mut cands: Vec<(f32, u32)> = Vec::with_capacity(world * 64);
            for r in 0..world {
                let v0 = r * vn;
                let mut rank_cands: Vec<(f32, u32)> = full_row[v0..v0 + vn]
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (if v.is_nan() { -1e30 } else { v }, (v0 + i) as u32))
                    .collect();
                rank_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(v, id) in rank_cands.iter().take(64) {
                    if v > -1e29 {
                        cands.push((v, id));
                    }
                }
            }
            cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let k_lim = if top_k > 0 { top_k.min(cands.len()) } else { cands.len() };
            cands.truncate(k_lim);
            let max_l = cands[0].0;
            let probs: Vec<f32> = cands.iter().map(|&(v, _)| ((v - max_l) * inv_t).exp()).collect();
            let denom = probs.iter().sum::<f32>().max(1e-30);
            let mut keep = probs.len();
            if top_p < 0.9999 {
                let mut cum = 0.0f32;
                for (i, &p) in probs.iter().enumerate() {
                    cum += p / denom;
                    if cum >= top_p {
                        keep = i + 1;
                        break;
                    }
                }
                keep = keep.max(1);
            }
            let pos_key = seed ^ (pos << 32);
            let (mut best_g, mut best_id, mut best_p, mut keep_sum) = (f32::NEG_INFINITY, u32::MAX, 0.0f32, 0.0f32);
            for i in 0..keep {
                let (v, id) = cands[i];
                let p = probs[i];
                keep_sum += p;
                let h = l32_splitmix64_host(pos_key ^ (id as u64));
                let u = (((h >> 41) as f32 + 0.5) * (1.0 / 8388608.0)).clamp(1e-7, 1.0 - 1e-7);
                let g = v * inv_t - (-u.ln()).ln();
                if g > best_g || (g == best_g && id < best_id) {
                    best_g = g;
                    best_id = id;
                    best_p = p;
                }
            }
            (best_id, (best_p / keep_sum.max(1e-30)).clamp(0.0, 1.0))
        };

        let ref_unfiltered_row = |full_row: &[f32], inv_t: f32, seed: u64, pos: u64| -> (u32, f32) {
            let pos_key = seed ^ (pos << 32);
            let mut rmax = -1e30f32;
            let (mut best_v, mut best_id, mut best_raw) = (f32::NEG_INFINITY, u32::MAX, -1e30f32);
            for (i, &rv) in full_row.iter().enumerate() {
                let raw = if rv.is_nan() { -1e30 } else { rv };
                rmax = rmax.max(raw);
                let v = if inv_t > 0.0 {
                    let h = l32_splitmix64_host(pos_key ^ (i as u64));
                    let u = (((h >> 41) as f32 + 0.5) * (1.0 / 8388608.0)).clamp(1e-7, 1.0 - 1e-7);
                    raw * inv_t - (-u.ln()).ln()
                } else {
                    raw
                };
                if v > best_v || (v == best_v && (i as u32) < best_id) {
                    best_v = v;
                    best_id = i as u32;
                    best_raw = raw;
                }
            }
            let scale = if inv_t > 0.0 { inv_t } else { 1.0 };
            let sum_e: f32 = full_row.iter().map(|&rv| {
                let raw = if rv.is_nan() { -1e30 } else { rv };
                ((raw - rmax) * scale).exp()
            }).sum();
            let conf = (((best_raw - rmax) * scale).exp() / sum_e.max(1e-30)).clamp(0.0, 1.0);
            (best_id, conf)
        };

        // Test ALL TP worlds including non-pow2 (3, 6) to stress bitonic-sort sentinel padding!
        for &world in &[1usize, 2, 3, 4, 6, 8] {
            let (m, vn) = (7usize, 512usize);
            let vocab = world * vn;
            let mut s = 0x1357_9bdf_2468_ace0u64 ^ (world as u64 * 0x9e37_79b9);
            let mut nxt = || -> f32 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / 16777216.0 - 0.5) * 6.0
            };
            let mut full_logits = vec![0.0f32; m * vocab];
            for v in &mut full_logits { *v = nxt(); }
            // Plant sharp peaks, ties, and a NaN to test every corner case
            full_logits[0 * vocab + (vocab - 7)] = 11.5;
            full_logits[1 * vocab + 3] = 9.25;
            full_logits[1 * vocab + (vocab / 2 + 3)] = 9.25; // cross-rank exact tie -> lower ID 3 must win!
            full_logits[2 * vocab + 19] = f32::NAN;

            let seed = 0xCAFE_BABE_DEAD_BEEFu64;
            let pos0 = 42u64;

            let ref_greedy: Vec<u32> = (0..m).map(|t| ref_unfiltered_row(&full_logits[t * vocab..(t + 1) * vocab], 0.0, seed, pos0 + t as u64).0).collect();
            let ref_unfilt: Vec<(u32, f32)> = (0..m).map(|t| ref_unfiltered_row(&full_logits[t * vocab..(t + 1) * vocab], 1.0 / 0.7, seed, pos0 + t as u64)).collect();
            let ref_filt_k20: Vec<(u32, f32)> = (0..m).map(|t| ref_filtered_row(&full_logits[t * vocab..(t + 1) * vocab], world, vn, 1.0, 0.95, 20, seed, pos0 + t as u64)).collect();
            let ref_filt_p90: Vec<(u32, f32)> = (0..m).map(|t| ref_filtered_row(&full_logits[t * vocab..(t + 1) * vocab], world, vn, 1.0, 0.90, 0, seed, pos0 + t as u64)).collect();

            let xs = if world == 1 {
                vec![crate::ling32::tp::xport::Xport::solo()]
            } else {
                crate::ling32::tp::xport::Xport::loopback_group(world)
            };
            let full_arc = Arc::new(full_logits);
            let handles: Vec<_> = xs.into_iter().map(|x| {
                let d = dev.clone();
                let fl = full_arc.clone();
                let rg = ref_greedy.clone();
                let ru = ref_unfilt.clone();
                let rf20 = ref_filt_k20.clone();
                let rf90 = ref_filt_p90.clone();
                std::thread::spawn(move || -> Result<()> {
                    d.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
                    let kk = Ling32Kernels::global(&d)?;
                    let r = x.rank;
                    let v0 = r * vn;
                    let mut local = vec![0.0f32; m * vn];
                    for t in 0..m {
                        local[t * vn..(t + 1) * vn].copy_from_slice(&fl[t * vocab + v0..t * vocab + v0 + vn]);
                    }
                    let d_log = d.htod_sync_copy(&local)?;
                    let stride_u32 = ((2 * m + 1) + 3) & !3;
                    let d_vp_ag = d.alloc_zeros::<u32>(world * stride_u32)?;
                    let d_tk_ag = d.alloc_zeros::<u32>(world * m * 128)?;
                    let d_out = d.alloc_zeros::<u32>(m + 1)?;
                    let mut lazy_cnt = vec![0i32; m];
                    if r == world - 1 {
                        lazy_cnt[3] = (LAZY_MAX_CAND + 1) as i32; // overflow ONLY on last rank!
                    }
                    let d_lazy = d.htod_sync_copy(&lazy_cnt)?;

                    // 1. Greedy + cross-rank lazy overflow OR-reduction
                    let mut ag = KArgs::new();
                    ag.v(dp(&d_log)).v(dp(&d_lazy)).v(dp(&d_vp_ag))
                        .v(m as i32).v(vn as i32).v(v0 as i32).v(r as i32).v(stride_u32 as i32)
                        .v(0.0f32).v(seed).v(pos0);
                    kk.launch("ling32_vp_sample_rows_packed", (m as u32, 1, 1), (256, 1, 1), 0, &mut ag)?;
                    if world > 1 {
                        let spans: Vec<(usize, usize)> = (0..world).map(|ri| (ri * stride_u32 * 4, stride_u32 * 4)).collect();
                        x.all_gather_bytes(&d, dp(&d_vp_ag), &spans)?;
                    }
                    let mut ar = KArgs::new();
                    ar.v(dp(&d_vp_ag)).v(dp(&d_out)).v(m as i32).v(world as i32).v(stride_u32 as i32);
                    kk.launch("ling32_vp_sample_reduce_ranks", (1, 1, 1), (32, 1, 1), 0, &mut ar)?;
                    kk.sync()?;
                    let got_g = d.dtoh_sync_copy(&d_out)?;
                    assert_eq!(&got_g[..m], &rg[..], "W={world} r={r} greedy mismatch");
                    assert_eq!(got_g[m], 1, "W={world} r={r} failed to propagate cross-rank lazy overflow!");

                    // 2. Unfiltered T=0.7
                    let mut au = KArgs::new();
                    au.v(dp(&d_log)).v(0u64).v(dp(&d_vp_ag))
                        .v(m as i32).v(vn as i32).v(v0 as i32).v(r as i32).v(stride_u32 as i32)
                        .v(1.0f32 / 0.7f32).v(seed).v(pos0);
                    kk.launch("ling32_vp_sample_rows_packed", (m as u32, 1, 1), (256, 1, 1), 0, &mut au)?;
                    if world > 1 {
                        let spans: Vec<(usize, usize)> = (0..world).map(|ri| (ri * stride_u32 * 4, stride_u32 * 4)).collect();
                        x.all_gather_bytes(&d, dp(&d_vp_ag), &spans)?;
                    }
                    let mut aru = KArgs::new();
                    aru.v(dp(&d_vp_ag)).v(dp(&d_out)).v(m as i32).v(world as i32).v(stride_u32 as i32);
                    kk.launch("ling32_vp_sample_reduce_ranks", (1, 1, 1), (32, 1, 1), 0, &mut aru)?;
                    kk.sync()?;
                    let got_u = d.dtoh_sync_copy(&d_out)?;
                    let want_u: Vec<u32> = ru.iter().map(|&(id, _)| id).collect();
                    assert_eq!(&got_u[..m], &want_u[..], "W={world} r={r} unfiltered T=0.7 mismatch");
                    assert_eq!(got_u[m], 0);

                    // 3. Filtered top_k=20, top_p=0.95, T=1.0 (official Ling-3.2 default!)
                    let mut atk = KArgs::new();
                    atk.v(dp(&d_log)).v(dp(&d_tk_ag)).v(m as i32).v(vn as i32).v(v0 as i32).v(r as i32);
                    kk.launch("ling32_vp_topk64_packed", (m as u32, 1, 1), (256, 1, 1), 0, &mut atk)?;
                    if world > 1 {
                        let sb = m * 512;
                        let spans: Vec<(usize, usize)> = (0..world).map(|ri| (ri * sb, sb)).collect();
                        x.all_gather_bytes(&d, dp(&d_tk_ag), &spans)?;
                    }
                    let mut am20 = KArgs::new();
                    am20.v(dp(&d_tk_ag)).v(0u64).v(dp(&d_out)).v(0u64).v(0u64).v(0u64)
                        .v(m as i32).v(world as i32).v(0i32).v(1.0f32).v(0.95f32).v(0.0f32).v(20i32).v(seed).v(pos0);
                    kk.launch("ling32_vp_merge_topk64", (m as u32, 1, 1), (256, 1, 1), 0, &mut am20)?;
                    kk.sync()?;
                    let got_f20 = d.dtoh_sync_copy(&d_out)?;
                    let want_f20: Vec<u32> = rf20.iter().map(|&(id, _)| id).collect();
                    assert_eq!(&got_f20[..m], &want_f20[..], "W={world} r={r} filtered k=20 p=0.95 mismatch");

                    // 4. Filtered top_k=0, top_p=0.90, T=1.0 (full world*64 nucleus)
                    let mut am90 = KArgs::new();
                    am90.v(dp(&d_tk_ag)).v(0u64).v(dp(&d_out)).v(0u64).v(0u64).v(0u64)
                        .v(m as i32).v(world as i32).v(0i32).v(1.0f32).v(0.90f32).v(0.0f32).v(0i32).v(seed).v(pos0);
                    kk.launch("ling32_vp_merge_topk64", (m as u32, 1, 1), (256, 1, 1), 0, &mut am90)?;
                    kk.sync()?;
                    let got_f90 = d.dtoh_sync_copy(&d_out)?;
                    let want_f90: Vec<u32> = rf90.iter().map(|&(id, _)| id).collect();
                    assert_eq!(&got_f90[..m], &want_f90[..], "W={world} r={r} filtered k=0 p=0.90 mismatch");

                    // 5. Device-chained MTP metadata + unfiltered pick/merge + filtered merge exact token & confidence!
                    let d_meta = d.htod_sync_copy(&[
                        123u32, (pos0 - 1) as u32,
                        10, 11, 12,
                        20, 21, 22,
                        (1.0f32 / 0.7f32).to_bits(), 1.0f32.to_bits(), 0u32,
                        (seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32,
                        0, 0, 0,
                    ])?;
                    let d_dids = d.alloc_zeros::<u32>(MAX_MTP_STEPS)?;
                    let d_dconfs = d.alloc_zeros::<f32>(MAX_MTP_STEPS)?;
                    let d_pair = d.alloc_zeros::<u32>(MAX_MTP_STEPS * 2)?;
                    let d_mtp_ag = d.alloc_zeros::<u32>(world * 8)?;
                    let d_oid = d.alloc_zeros::<u32>(1)?;
                    let d_opos = d.alloc_zeros::<i32>(3)?;
                    let d_ocpos = d.alloc_zeros::<i32>(1)?;
                    let d_oslen = d.alloc_zeros::<i32>(1)?;

                    // Step 0 unfiltered pick on row 0 (pos = (pos0 - 1) + 1 + 0 = pos0)
                    let mut as0 = KArgs::new();
                    as0.v(dp(&d_meta)).v(dp(&d_dids)).v(dp(&d_oid)).v(dp(&d_opos)).v(dp(&d_ocpos)).v(dp(&d_oslen)).v(0i32);
                    kk.launch("ling32_mtp_step_setup", (1, 1, 1), (32, 1, 1), 0, &mut as0)?;
                    let mut al0 = KArgs::new();
                    al0.v(dp(&d_log)).v(dp(&d_meta)).v(dp(&d_mtp_ag)).v(vn as i32).v(v0 as i32).v(r as i32).v(0i32);
                    kk.launch("ling32_mtp_vp_local_pick", (1, 1, 1), (256, 1, 1), 0, &mut al0)?;
                    if world > 1 {
                        let spans: Vec<(usize, usize)> = (0..world).map(|ri| (ri * 32, 32)).collect();
                        x.all_gather_bytes(&d, dp(&d_mtp_ag), &spans)?;
                    }
                    let mut am0 = KArgs::new();
                    am0.v(dp(&d_mtp_ag)).v(dp(&d_meta)).v(dp(&d_dids)).v(dp(&d_dconfs)).v(dp(&d_pair)).v(world as i32).v(0i32);
                    kk.launch("ling32_mtp_vp_merge_pick", (1, 1, 1), (32, 1, 1), 0, &mut am0)?;
                    // Step 1 setup must automatically read `d_dids[0]` without any host round-trip!
                    let mut as1 = KArgs::new();
                    as1.v(dp(&d_meta)).v(dp(&d_dids)).v(dp(&d_oid)).v(dp(&d_opos)).v(dp(&d_ocpos)).v(dp(&d_oslen)).v(1i32);
                    kk.launch("ling32_mtp_step_setup", (1, 1, 1), (32, 1, 1), 0, &mut as1)?;
                    kk.sync()?;
                    let pair0 = d.dtoh_sync_copy(&d_pair)?;
                    assert_eq!(pair0[0], ru[0].0, "W={world} r={r} MTP unfiltered tok mismatch");
                    assert!((f32::from_bits(pair0[1]) - ru[0].1).abs() < 1e-4, "W={world} r={r} MTP unfiltered conf mismatch");
                    assert_eq!(d.dtoh_sync_copy(&d_oid)?[0], ru[0].0, "step_setup failed to chain draft_ids[0]");
                    assert_eq!(d.dtoh_sync_copy(&d_opos)?, vec![20, 21, 22]);
                    assert_eq!(d.dtoh_sync_copy(&d_ocpos)?[0], (pos0 - 1) as i32);
                    assert_eq!(d.dtoh_sync_copy(&d_oslen)?[0], pos0 as i32);

                    // Filtered MTP mode (meta != nullptr) on row 0 (T=1.0, top_p=0.95, top_k=20)
                    let d_meta_f = d.htod_sync_copy(&[
                        123u32, (pos0 - 1) as u32,
                        10, 11, 12,
                        20, 21, 22,
                        1.0f32.to_bits(), 0.95f32.to_bits(), 20u32,
                        (seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32,
                        0, 0, 0,
                    ])?;
                    let mut atk1 = KArgs::new();
                    atk1.v(dp(&d_log)).v(dp(&d_tk_ag)).v(1i32).v(vn as i32).v(v0 as i32).v(r as i32);
                    kk.launch("ling32_vp_topk64_packed", (1, 1, 1), (256, 1, 1), 0, &mut atk1)?;
                    if world > 1 {
                        let spans: Vec<(usize, usize)> = (0..world).map(|ri| (ri * 512, 512)).collect();
                        x.all_gather_bytes(&d, dp(&d_tk_ag), &spans)?;
                    }
                    let mut amf = KArgs::new();
                    amf.v(dp(&d_tk_ag)).v(dp(&d_meta_f)).v(0u64).v(dp(&d_dids)).v(dp(&d_dconfs)).v(dp(&d_pair))
                        .v(1i32).v(world as i32).v(2i32).v(0.0f32).v(1.0f32).v(0.0f32).v(0i32).v(0u64).v(0u64);
                    kk.launch("ling32_vp_merge_topk64", (1, 1, 1), (256, 1, 1), 0, &mut amf)?;
                    kk.sync()?;
                    let pair2 = d.dtoh_sync_copy(&d_pair)?;
                    // step_idx=2 -> pos = (pos0 - 1) + 1 + 2 = pos0 + 2
                    let (want_id2, want_c2) = ref_filtered_row(&fl[0..vocab], world, vn, 1.0, 0.95, 20, seed, pos0 + 2);
                    assert_eq!(pair2[4], want_id2, "W={world} r={r} MTP filtered tok mismatch");
                    assert!((f32::from_bits(pair2[5]) - want_c2).abs() < 1e-4, "W={world} r={r} MTP filtered conf mismatch");
                    Ok(())
                })
            }).collect();
            for h in handles {
                h.join().expect("vp sampling parity thread panicked")?;
            }
            eprintln!("[VP_GPU_SAMPLING_MTP_DDS] world={world} M={m} vn={vn} -> 100% BIT-EXACT (greedy + overflow + T=0.7 + k=20/p=0.95 + p=0.90 + MTP chain)");
        }
        Ok(())
    }

    #[test]
    fn dds_cal_adapts_and_escapes_depth2_trap() {
        let simulate_depth = |cal: &Ling32DdsCal, confs: &[f32], max_steps: usize| -> usize {
            let mut cum = 1.0f64;
            let mut len = 0usize;
            for (s, &c) in confs.iter().take(max_steps).enumerate() {
                len += 1;
                if s + 1 < max_steps {
                    cum *= cal.predict(s, c);
                    if cum < DDS_CONF_TARGET {
                        break;
                    }
                }
            }
            len
        };

        // 1. 60% acceptance regime (previously trapped at depth=2 by `ewma_acc < 1.5`!) -> must draft >= 3
        let mut cal60 = Ling32DdsCal::default();
        for round in 0..60 {
            for s in 0..4 {
                cal60.observe(s, 0.60, (round * 7 + s) % 5 < 3); // 60% accept
            }
        }
        let d60 = simulate_depth(&cal60, &[0.60; 6], 6);
        assert!(d60 >= 3, "60% acceptance regime should escape depth-2 trap, got {d60}");

        // 2. 85% easy code span -> must reach full depth 6..8
        let mut cal85 = Ling32DdsCal::default();
        for round in 0..80 {
            for s in 0..8 {
                cal85.observe(s, 0.88, (round * 11 + s) % 20 < 17); // 85% accept
            }
        }
        let d85 = simulate_depth(&cal85, &[0.88; 8], 8);
        assert!(d85 >= 6, "85% easy span should draft >= 6, got {d85}");

        // 3. Hard uncertain token (15% accept, conf=0.08) -> rapidly stops at depth 1!
        let mut cal15 = Ling32DdsCal::default();
        for round in 0..20 {
            cal15.observe(0, 0.08, round % 7 == 0);
        }
        let d15 = simulate_depth(&cal15, &[0.08; 6], 6);
        assert_eq!(d15, 1, "15% hard token should early-stop at 1 draft, got {d15}");

        // 4. Reset restores cold-start defaults
        cal15.reset();
        assert!(cal15.predict(0, 0.80) > 0.80);
    }
}
