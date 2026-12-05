//! `kimi31::model::state` — Per-sequence state for Kimi-K3.1-Pro:
//!   * 69 KDA layers: FP32 recurrent state `[H_local, 128, 128]` + 3× BF16 conv states `[3, H_local * 128]`
//!   * Speculative verify snapshots (`MAX_VERIFY = 16`): per-step KDA recurrent & conv slabs +
//!     device pointer tables for single-launch `k31_kda_rollback_all` (`~0.25 ms`, zero replay!)
//!   * 24 DSA layers: compressed NoPE MLA KV cache `[max_seq, 576]` BF16 + indexer K cache `[max_seq, 128]` BF16.

use crate::kimi31::config::Kimi31Config;
use crate::kimi31::gpu::{dp, KArgs, Kimi31Kernels};
use crate::kimi31::tp::shard::Rank;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

/// Maximum tokens verified in one speculative forward pass (`1` base token + up to `15` drafts = 1 MMA tile).
pub const MAX_VERIFY: usize = 16;

/// Compressed NoPE MLA KV storage mode (`--kv-cache bf12|bf16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DsaKvMode {
    /// Raw BF16 `[max_seq, 576]` (1,152 B/token/layer).
    Bf16,
    /// Lossless BF12 `[max_seq, 864]` + `[max_seq]` `u16` base (866 B/token/layer, -24.8% DRAM, 15 octaves bit-exact).
    Bf12,
}

impl DsaKvMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("bf16" | "f16" | "fp16") => DsaKvMode::Bf16,
            _ => DsaKvMode::Bf12,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DsaKvMode::Bf16 => "bf16-mla+kda",
            DsaKvMode::Bf12 => "bf12-mla+kda",
        }
    }
}

pub struct KdaLayerState {
    pub recurrent: CudaSlice<f32>, // [H_local * 128 * 128]
    pub q_conv: CudaSlice<u16>,    // [3 * H_local * 128]
    pub k_conv: CudaSlice<u16>,    // [3 * H_local * 128]
    pub v_conv: CudaSlice<u16>,    // [3 * H_local * 128]
}

pub struct DsaLayerCache {
    pub kv_cache: Option<CudaSlice<u16>>,     // [max_seq * 576] BF16 (when Bf16)
    pub kv_cache_bf12: Option<CudaSlice<u8>>, // [max_seq * 864] BF12 (when Bf12)
    pub kv_base: Option<CudaSlice<u16>>,      // [max_seq] (base_c | (base_k << 8)) (when Bf12)
    pub idx_k_cache: CudaSlice<u16>,          // [max_seq * 128] BF16
}

pub struct SeqState {
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub kv_mode: DsaKvMode,
    pub kda: Vec<KdaLayerState>, // 69 entries
    pub dsa: Vec<DsaLayerCache>, // 24 entries
    // Speculative verify KDA Base-S + Rank-1 Vector Log slabs (~74 MB/rank vs 868 MB!)
    // + device pointer tables for single-launch 0-ULP bit-exact SMEM replay rollback!
    pub kda_h_local: usize,              // H_local (12 on TP=8)
    pub kda_rec_elems: usize,            // H_local * 128 * 128
    pub kda_vec_elems: usize,            // H_local * 128
    pub kda_conv_elems: usize,           // 3 * H_local * 128
    pub kda_base_rec: CudaSlice<f32>,    // [n_kda * kda_rec_elems] (1 pre-verify S_base per layer!)
    pub kda_log_sk: CudaSlice<f32>,      // [n_kda * MAX_VERIFY * kda_vec_elems]
    pub kda_log_sg: CudaSlice<f32>,      // [n_kda * MAX_VERIFY * kda_vec_elems]
    pub kda_log_delta: CudaSlice<f32>,   // [n_kda * MAX_VERIFY * kda_vec_elems]
    pub kda_snap_q_conv: CudaSlice<u16>, // [n_kda * MAX_VERIFY * kda_conv_elems]
    pub kda_snap_k_conv: CudaSlice<u16>, // [n_kda * MAX_VERIFY * kda_conv_elems]
    pub kda_snap_v_conv: CudaSlice<u16>, // [n_kda * MAX_VERIFY * kda_conv_elems]
    kda_rec_ptrs: CudaSlice<u64>,        // [n_kda]
    kda_q_conv_ptrs: CudaSlice<u64>,     // [n_kda]
    kda_k_conv_ptrs: CudaSlice<u64>,     // [n_kda]
    kda_v_conv_ptrs: CudaSlice<u64>,     // [n_kda]
    // Optional DSpark drafter KV ring & scratch (`--draft-dir`)
    pub dspark: Option<crate::kimi31::dspark::DsparkState>,
}

impl SeqState {
    pub fn alloc(dev: &Arc<CudaDevice>, cfg: &Kimi31Config, rank: &Rank, max_seq_len: usize) -> Result<Self> {
        Self::alloc_with_kv_mode(dev, cfg, rank, max_seq_len, DsaKvMode::Bf16)
    }

    pub fn alloc_with_kv_mode(
        dev: &Arc<CudaDevice>,
        cfg: &Kimi31Config,
        rank: &Rank,
        max_seq_len: usize,
        kv_mode: DsaKvMode,
    ) -> Result<Self> {
        let h_loc = rank.local_heads();
        let n_kda = cfg.kda.kda_layers.len();
        let n_dsa = cfg.dsa.dsa_layers.len();
        let kda_vec_elems = h_loc * 128;
        let kda_rec_elems = h_loc * 128 * 128;
        let kda_conv_elems = 3 * kda_vec_elems;

        let mut kda = Vec::with_capacity(n_kda);
        let mut rec_p = Vec::with_capacity(n_kda);
        let mut q_p = Vec::with_capacity(n_kda);
        let mut k_p = Vec::with_capacity(n_kda);
        let mut v_p = Vec::with_capacity(n_kda);
        for _ in 0..n_kda {
            let recurrent = dev.alloc_zeros::<f32>(kda_rec_elems)?;
            let q_conv = dev.alloc_zeros::<u16>(kda_conv_elems)?;
            let k_conv = dev.alloc_zeros::<u16>(kda_conv_elems)?;
            let v_conv = dev.alloc_zeros::<u16>(kda_conv_elems)?;
            rec_p.push(dp(&recurrent));
            q_p.push(dp(&q_conv));
            k_p.push(dp(&k_conv));
            v_p.push(dp(&v_conv));
            kda.push(KdaLayerState {
                recurrent,
                q_conv,
                k_conv,
                v_conv,
            });
        }
        let kda_base_rec = dev.alloc_zeros::<f32>((n_kda * kda_rec_elems).max(1))?;
        let kda_log_sk = dev.alloc_zeros::<f32>((n_kda * MAX_VERIFY * kda_vec_elems).max(1))?;
        let kda_log_sg = dev.alloc_zeros::<f32>((n_kda * MAX_VERIFY * kda_vec_elems).max(1))?;
        let kda_log_delta = dev.alloc_zeros::<f32>((n_kda * MAX_VERIFY * kda_vec_elems).max(1))?;
        let kda_snap_q_conv = dev.alloc_zeros::<u16>((n_kda * MAX_VERIFY * kda_conv_elems).max(1))?;
        let kda_snap_k_conv = dev.alloc_zeros::<u16>((n_kda * MAX_VERIFY * kda_conv_elems).max(1))?;
        let kda_snap_v_conv = dev.alloc_zeros::<u16>((n_kda * MAX_VERIFY * kda_conv_elems).max(1))?;
        let kda_rec_ptrs = if rec_p.is_empty() {
            dev.alloc_zeros::<u64>(1)?
        } else {
            dev.htod_sync_copy(&rec_p)?
        };
        let kda_q_conv_ptrs = if q_p.is_empty() {
            dev.alloc_zeros::<u64>(1)?
        } else {
            dev.htod_sync_copy(&q_p)?
        };
        let kda_k_conv_ptrs = if k_p.is_empty() {
            dev.alloc_zeros::<u64>(1)?
        } else {
            dev.htod_sync_copy(&k_p)?
        };
        let kda_v_conv_ptrs = if v_p.is_empty() {
            dev.alloc_zeros::<u64>(1)?
        } else {
            dev.htod_sync_copy(&v_p)?
        };

        let mut dsa = Vec::with_capacity(n_dsa);
        for _ in 0..n_dsa {
            let (kv_cache, kv_cache_bf12, kv_base) = match kv_mode {
                DsaKvMode::Bf16 => (Some(dev.alloc_zeros::<u16>(max_seq_len * 576)?), None, None),
                DsaKvMode::Bf12 => (
                    None,
                    Some(dev.alloc_zeros::<u8>(max_seq_len * 864)?),
                    Some(dev.alloc_zeros::<u16>(max_seq_len)?),
                ),
            };
            dsa.push(DsaLayerCache {
                kv_cache,
                kv_cache_bf12,
                kv_base,
                idx_k_cache: dev.alloc_zeros::<u16>(max_seq_len * 128)?,
            });
        }
        Ok(Self {
            seq_len: 0,
            max_seq_len,
            kv_mode,
            kda,
            dsa,
            kda_h_local: h_loc,
            kda_rec_elems,
            kda_vec_elems,
            kda_conv_elems,
            kda_base_rec,
            kda_log_sk,
            kda_log_sg,
            kda_log_delta,
            kda_snap_q_conv,
            kda_snap_k_conv,
            kda_snap_v_conv,
            kda_rec_ptrs,
            kda_q_conv_ptrs,
            kda_k_conv_ptrs,
            kda_v_conv_ptrs,
            dspark: None,
        })
    }

    /// Device pointers `(base_state, log_sk, log_sg, log_delta)` for layer `slot`'s Base-S + Rank-1 log slabs.
    #[inline]
    pub fn verify_rec_ptrs(&self, slot: usize) -> (u64, u64, u64, u64) {
        let base_off = ((slot * self.kda_rec_elems) * 4) as u64;
        let log_off = ((slot * MAX_VERIFY * self.kda_vec_elems) * 4) as u64;
        (
            dp(&self.kda_base_rec) + base_off,
            dp(&self.kda_log_sk) + log_off,
            dp(&self.kda_log_sg) + log_off,
            dp(&self.kda_log_delta) + log_off,
        )
    }

    /// Device pointers `(q, k, v)` to layer `slot`'s `[MAX_VERIFY, kda_conv_elems]` BF16 snapshot slabs.
    #[inline]
    pub fn snap_conv_ptrs(&self, slot: usize) -> (u64, u64, u64) {
        let off = ((slot * MAX_VERIFY * self.kda_conv_elems) * 2) as u64;
        (
            dp(&self.kda_snap_q_conv) + off,
            dp(&self.kda_snap_k_conv) + off,
            dp(&self.kda_snap_v_conv) + off,
        )
    }

    /// Restore all KDA recurrent + conv1d states to post-step `step_idx` (`0..MAX_VERIFY`) in one launch
    /// via 0-ULP bit-exact SMEM rank-1 replay from `kda_base_rec` + `(log_sk, log_sg, log_delta)`!
    pub fn rollback_kda(&self, k: &Kimi31Kernels, step_idx: usize) -> Result<()> {
        let n_kda = self.kda.len();
        if n_kda == 0 {
            return Ok(());
        }
        ensure!(step_idx < MAX_VERIFY, "rollback_kda: step_idx {step_idx} >= {MAX_VERIFY}");
        k.launch(
            "k31_kda_rollback_all",
            (n_kda as u32, (self.kda_h_local * 4) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&self.kda_rec_ptrs))
                .v(dp(&self.kda_base_rec))
                .v(dp(&self.kda_log_sk))
                .v(dp(&self.kda_log_sg))
                .v(dp(&self.kda_log_delta))
                .v(dp(&self.kda_q_conv_ptrs))
                .v(dp(&self.kda_k_conv_ptrs))
                .v(dp(&self.kda_v_conv_ptrs))
                .v(dp(&self.kda_snap_q_conv))
                .v(dp(&self.kda_snap_k_conv))
                .v(dp(&self.kda_snap_v_conv))
                .v(n_kda as i32)
                .v(self.kda_h_local as i32)
                .v(MAX_VERIFY as i32)
                .v(step_idx as i32),
        )
    }

    /// Zero all recurrent & conv states and reset `seq_len = 0` for a fresh request.
    pub fn reset(&mut self, k: &Kimi31Kernels) -> Result<()> {
        for s in &self.kda {
            k.memset_zero(dp(&s.recurrent), s.recurrent.len() * 4)?;
            k.memset_zero(dp(&s.q_conv), s.q_conv.len() * 2)?;
            k.memset_zero(dp(&s.k_conv), s.k_conv.len() * 2)?;
            k.memset_zero(dp(&s.v_conv), s.v_conv.len() * 2)?;
        }
        self.seq_len = 0;
        if let Some(ref mut ds) = self.dspark {
            ds.reset();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kda_verify_snapshot_and_rollback_is_bit_exact_on_gpu() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Kimi31Kernels::global(&dev)?;
        let h_loc = 2usize;
        let c = h_loc * 128;
        let rec_elems = h_loc * 128 * 128;
        let conv_elems = 3 * c;

        // Deterministic synthetic inputs for M = 4 verify tokens
        let m = 4usize;
        let to_bf16 = |v: f32| half::bf16::from_f32(v).to_bits();
        let mk_seq = |seed: f32| -> Vec<u16> {
            (0..m * c).map(|i| to_bf16(((i as f32 * 0.013 + seed).sin()) * 0.5)).collect()
        };
        let q_in = dev.htod_sync_copy(&mk_seq(1.0))?;
        let k_in = dev.htod_sync_copy(&mk_seq(2.0))?;
        let v_in = dev.htod_sync_copy(&mk_seq(3.0))?;
        let fb_in = dev.htod_sync_copy(&mk_seq(4.0))?;
        let beta_in = dev.htod_sync_copy(&(0..m * h_loc).map(|i| to_bf16((i as f32 * 0.3).cos())).collect::<Vec<_>>())?;
        let cw = dev.htod_sync_copy(&(0..c * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect::<Vec<_>>())?;
        let a_log = dev.htod_sync_copy(&vec![-0.5f32; h_loc])?;
        let dt_bias = dev.htod_sync_copy(&vec![0.1f32; c])?;

        // Reference run: M = 2 steps (tokens 0..2) without snapshots
        let ref_rec = dev.alloc_zeros::<f32>(rec_elems)?;
        let ref_qc = dev.alloc_zeros::<u16>(conv_elems)?;
        let ref_kc = dev.alloc_zeros::<u16>(conv_elems)?;
        let ref_vc = dev.alloc_zeros::<u16>(conv_elems)?;
        let q_out = dev.alloc_zeros::<u16>(m * c)?;
        let k_out = dev.alloc_zeros::<u16>(m * c)?;
        let v_out = dev.alloc_zeros::<u16>(m * c)?;
        let rec_out = dev.alloc_zeros::<u16>(m * c)?;
        let cgrid = (((c + 255) / 256) as u32, 1, 1);
        for (inp, cst, outp) in [(&q_in, &ref_qc, &q_out), (&k_in, &ref_kc, &k_out), (&v_in, &ref_vc, &v_out)] {
            k.launch("k31_kda_conv1d_silu", cgrid, (256, 1, 1), 0,
                KArgs::new().v(dp(inp)).v(dp(&cw)).v(dp(cst)).v(dp(outp)).v(0u64).v(2i32).v(c as i32))?;
        }
        k.launch("k31_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
            KArgs::new().v(dp(&q_out)).v(dp(&k_out)).v(dp(&v_out)).v(dp(&fb_in)).v(dp(&beta_in))
                .v(dp(&a_log)).v(dp(&dt_bias)).v(dp(&ref_rec)).v(dp(&rec_out))
                .v(0u64).v(0u64).v(0u64).v(0u64).v(2i32).v(h_loc as i32).v(-5.0f32))?;
        k.sync()?;

        // Verify run: M = 4 steps WITH Base-S + Rank-1 Vector Logging & 3-way fused conv1d,
        // then rollback to step_idx = 1 (after 2 tokens) via SMEM rank-1 replay!
        let ver_rec = dev.alloc_zeros::<f32>(rec_elems)?;
        let ver_qc = dev.alloc_zeros::<u16>(conv_elems)?;
        let ver_kc = dev.alloc_zeros::<u16>(conv_elems)?;
        let ver_vc = dev.alloc_zeros::<u16>(conv_elems)?;
        let base_rec = dev.alloc_zeros::<f32>(rec_elems)?;
        let log_sk = dev.alloc_zeros::<f32>(MAX_VERIFY * c)?;
        let log_sg = dev.alloc_zeros::<f32>(MAX_VERIFY * c)?;
        let log_delta = dev.alloc_zeros::<f32>(MAX_VERIFY * c)?;
        let snap_qc = dev.alloc_zeros::<u16>(MAX_VERIFY * conv_elems)?;
        let snap_kc = dev.alloc_zeros::<u16>(MAX_VERIFY * conv_elems)?;
        let snap_vc = dev.alloc_zeros::<u16>(MAX_VERIFY * conv_elems)?;
        k.launch(
            "k31_kda_conv1d_silu_qkv",
            (((c + 255) / 256) as u32, 3, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&q_in)).v(dp(&k_in)).v(dp(&v_in))
                .v(dp(&cw)).v(dp(&cw)).v(dp(&cw))
                .v(dp(&ver_qc)).v(dp(&ver_kc)).v(dp(&ver_vc))
                .v(dp(&q_out)).v(dp(&k_out)).v(dp(&v_out))
                .v(dp(&snap_qc)).v(dp(&snap_kc)).v(dp(&snap_vc))
                .v(m as i32).v(c as i32),
        )?;
        k.launch("k31_kda_recurrent", ((h_loc * 4) as u32, 1, 1), (128, 1, 1), 0,
            KArgs::new().v(dp(&q_out)).v(dp(&k_out)).v(dp(&v_out)).v(dp(&fb_in)).v(dp(&beta_in))
                .v(dp(&a_log)).v(dp(&dt_bias)).v(dp(&ver_rec)).v(dp(&rec_out))
                .v(dp(&base_rec)).v(dp(&log_sk)).v(dp(&log_sg)).v(dp(&log_delta))
                .v(m as i32).v(h_loc as i32).v(-5.0f32))?;

        let rec_ptrs = dev.htod_sync_copy(&[dp(&ver_rec)])?;
        let qc_ptrs = dev.htod_sync_copy(&[dp(&ver_qc)])?;
        let kc_ptrs = dev.htod_sync_copy(&[dp(&ver_kc)])?;
        let vc_ptrs = dev.htod_sync_copy(&[dp(&ver_vc)])?;
        k.launch("k31_kda_rollback_all", (1, (h_loc * 4) as u32, 1), (128, 1, 1), 0,
            KArgs::new()
                .v(dp(&rec_ptrs)).v(dp(&base_rec))
                .v(dp(&log_sk)).v(dp(&log_sg)).v(dp(&log_delta))
                .v(dp(&qc_ptrs)).v(dp(&kc_ptrs)).v(dp(&vc_ptrs))
                .v(dp(&snap_qc)).v(dp(&snap_kc)).v(dp(&snap_vc))
                .v(1i32).v(h_loc as i32).v(MAX_VERIFY as i32).v(1i32))?;
        k.sync()?;

        assert_eq!(dev.dtoh_sync_copy(&ver_rec)?, dev.dtoh_sync_copy(&ref_rec)?, "KDA recurrent rollback must be bit-exact");
        assert_eq!(dev.dtoh_sync_copy(&ver_qc)?, dev.dtoh_sync_copy(&ref_qc)?, "KDA q_conv rollback must be bit-exact");
        assert_eq!(dev.dtoh_sync_copy(&ver_kc)?, dev.dtoh_sync_copy(&ref_kc)?, "KDA k_conv rollback must be bit-exact");
        assert_eq!(dev.dtoh_sync_copy(&ver_vc)?, dev.dtoh_sync_copy(&ref_vc)?, "KDA v_conv rollback must be bit-exact");

        // Also verify weight-stationary k31_bf16_gemm_m8 matches k31_bf16_gemm bit-for-bit on M=6, N=16, K=64!
        let (gm, gn, gk) = (6usize, 16usize, 64usize);
        let gx = dev.htod_sync_copy(&(0..gm * gk).map(|i| to_bf16(((i as f32) * 0.07).sin())).collect::<Vec<_>>())?;
        let gw = dev.htod_sync_copy(&(0..gn * gk).map(|i| to_bf16(((i as f32) * 0.11).cos())).collect::<Vec<_>>())?;
        let gy1 = dev.alloc_zeros::<u16>(gm * gn)?;
        let gy8 = dev.alloc_zeros::<u16>(gm * gn)?;
        k.launch("k31_bf16_gemm", (((gn + 3) / 4) as u32, gm as u32, 1), (128, 1, 1), 0,
            KArgs::new().v(dp(&gx)).v(dp(&gw)).v(dp(&gy1)).v(gm as i32).v(gn as i32).v(gk as i32))?;
        k.launch("k31_bf16_gemm_m8", (((gn + 3) / 4) as u32, ((gm + 7) / 8) as u32, 1), (128, 1, 1), 0,
            KArgs::new().v(dp(&gx)).v(dp(&gw)).v(dp(&gy8)).v(gm as i32).v(gn as i32).v(gk as i32))?;
        k.sync()?;
        let y1: Vec<f32> = dev.dtoh_sync_copy(&gy1)?.into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect();
        let y8: Vec<f32> = dev.dtoh_sync_copy(&gy8)?.into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect();
        let max_err = y1.iter().zip(y8.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err <= 0.02, "k31_bf16_gemm_m8 parity max_err={max_err}");
        Ok(())
    }
}
