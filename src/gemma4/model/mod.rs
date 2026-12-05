//! `gemma4::model` — Production GPU execution engine for Gemma 4 (TP1 + Velo-Fabric TP2/3/4/6/8):
//! - Optimized 2–8 bit EXL3 dense GEMMs (`gpu_dsv41` Stream-K `d41x_dd` for decode/verify +
//!   2-CTA/SM `d41x_dw` for prefill) with fused producer-side `g4_normrot` (Q+K(+V) & gate+up
//!   in single grouped launches, zero `d41x_dd_prep`) and fused `g4_geglu_rot` (zero `down_proj` prep)!
//! - Contiguous multi-lane dual-pool KV cache (`KvPool`): `max_lanes` lanes × 50 compact sliding
//!   ring layers (`sliding_window = 1024`, `HD = 256`) + 10 global `k_eq_v` layers (`max_seq_len`
//!   up to 256K, `HD = 512`) + bidirectional vision `spans`, plus prefix-cache `KvSnapshot` save/restore.
//! - CUDA Graph capture & replay (`G4Graphs`) for decode/verify (`1..=32` rows), 100% compatible with
//!   Velo-Fabric PDL dual-rail RoCEv2 all-reduce (`<= 768 KiB` single-stage graph tier)!
//! - Velo-Fabric Sequence-Parallel (SP) prefill (`TP2/3/4/6/8`): 1/W sandwich norms + residual +
//!   `layer_scalar`, BF16 `all_gather_rows_multi`, canonical FP32 `sp_reduce_scatter`, and
//!   DeepSpeed-Ulysses 1-RTT All-to-All (`g4_ulysses_pack/unpack_heads_bf16`)!
//! - Target hidden-state tap capture (`g4_dflash_tap_store`) for DFlash / DFlash2 speculative drafting.

use crate::dsv41::census::classify::{Role, TensorClass};
use crate::dsv41::census::LinearFormat;
use crate::dsv41::weights::exl3::dense_dec::{self as dd, Call as DdCall, Pre as DdPre};
use crate::dsv41::weights::{Accum, Act, ActDtype, DenseWeight, DevPtr, DevTensor, Launch, Scratch, Shard};
use crate::gemma4::config::{Gemma4Config, LayerType};
use crate::gemma4::gpu::{build_inv_freq, dp, G4Kernels, KArgs, NormRotArgs, Nvfp4GroupArgs};
use crate::gemma4::pack::{Gemma4Pack, LinearRef};
use crate::gemma4::tp::shard::{HeadSlice, Rank};
use crate::gemma4::tp::{SampleParams, TpRank, SAMPLE_TOPK_CAP};
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

mod stage;

/// Prefill chunk segment descriptor.
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub lane: usize,
    pub p0: usize,
    pub m: usize,
}

/// Optional target hidden-state tap capture target for DFlash / DFlash2 during `forward`.
#[derive(Clone, Copy, Debug)]
pub struct TapTarget<'a> {
    pub layer_ids: &'a [usize],
    /// Device pointer to `taps_bf16 [rows][layer_ids.len() * hidden_size]` bf16.
    pub dst_ptr: u64,
}

/// Format-specific device payload inside [`G4Linear`].
pub enum G4LinKind {
    Exl3 {
        w: DenseWeight,
        bits: i32,
        suh_ptr: u64,
    },
    Nvfp4 {
        aimg_ptr: u64,
        sfa_ptr: u64,
        w_gs: f32,
        x_gs: f32,
    },
    PlainBf16 {
        w_ptr: u64,
    },
}

/// Device-resident linear weight: EXL3 (2..=8b `mul1`), Blackwell OMMA NVFP4 (`W4A4`),
/// or plain BF16 (via persistent cuBLAS Tensor Core GEMM).
pub struct G4Linear {
    _bufs: Vec<CudaSlice<u8>>,
    pub kind: G4LinKind,
    /// Total GPU weight bytes owned by this linear.
    pub bytes: u64,
    /// Local output dimension (`n_hi - n_lo`).
    pub local_out: usize,
    /// Local input dimension (`k_hi - k_lo`).
    pub local_in: usize,
}

impl G4Linear {
    #[inline]
    pub fn exl3_weight(&self) -> Option<&DenseWeight> {
        match &self.kind {
            G4LinKind::Exl3 { w, .. } => Some(w),
            _ => None,
        }
    }

    #[inline]
    pub fn exl3_suh_ptr(&self) -> u64 {
        match &self.kind {
            G4LinKind::Exl3 { suh_ptr, .. } => *suh_ptr,
            _ => 0,
        }
    }

    #[inline]
    pub fn nvfp4_x_gs(&self) -> Option<f32> {
        match &self.kind {
            G4LinKind::Nvfp4 { x_gs, .. } => Some(*x_gs),
            _ => None,
        }
    }

    /// Quantize a host `[n_out, k_in]` BF16 weight matrix into a native Blackwell `OMMA.SF.16864`
    /// NVFP4 `G4Linear` (`x_gs = 1.0`, `w_gs = amax / 1536`) using 4/6-MSE block scaling.
    pub fn from_bf16_nvfp4_46mse(
        dev: &Arc<CudaDevice>,
        w_bf16: &[u16],
        n_out: usize,
        k_in: usize,
    ) -> Result<Self> {
        ensure!(
            w_bf16.len() == n_out * k_in && n_out % 16 == 0 && k_in % 64 == 0,
            "from_bf16_nvfp4_46mse: bad shape [{n_out}, {k_in}] len={}",
            w_bf16.len()
        );
        let th = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
        let mut wf = vec![0.0f32; w_bf16.len()];
        let per = w_bf16.len().div_ceil(th).max(1);
        std::thread::scope(|sco| {
            for (src, dst) in w_bf16.chunks(per).zip(wf.chunks_mut(per)) {
                sco.spawn(move || {
                    for (d, &b) in dst.iter_mut().zip(src.iter()) {
                        *d = f32::from_bits((b as u32) << 16);
                    }
                });
            }
        });
        let (codes, scales, gs) = crate::inkling2::mtp::dwarp::quantize_nvfp4_46mse(&wf, n_out, k_in, th);
        drop(wf);
        let (aimg, sfa) = crate::mxfp4::repack_nvfp4_omma_raw(&codes, &scales, n_out, k_in);
        let bytes = (aimg.len() + sfa.len()) as u64;
        let d_aimg = dev.htod_sync_copy(&aimg)?;
        let d_sfa = dev.htod_sync_copy(&sfa)?;
        let aimg_ptr = dp(&d_aimg);
        let sfa_ptr = dp(&d_sfa);
        Ok(Self {
            _bufs: vec![d_aimg, d_sfa],
            kind: G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs: gs, x_gs: 1.0 },
            bytes,
            local_out: n_out,
            local_in: k_in,
        })
    }

    /// Copy host BF16 weights `[local_out, local_in]` if this linear is `PlainBf16`, else `None`.
    pub fn bf16_weights_host(&self, dev: &Arc<CudaDevice>) -> Result<Option<Vec<u16>>> {
        if !matches!(self.kind, G4LinKind::PlainBf16 { .. }) {
            return Ok(None);
        }
        let raw = dev.dtoh_sync_copy(&self._bufs[0])?;
        Ok(Some(crate::gemma4::pack::bytes_to_u16(&raw)))
    }

    /// Load a `LinearRef` onto GPU, slicing either output rows (`Shard::Out`) or input columns
    /// (`Shard::In`) so each TP rank holds only its shard (supports both pre-sliced shipped packs
    /// via `ShardFormat::Gemma4` and full unsharded checkpoints).
    pub fn load(dev: &Arc<CudaDevice>, pack: &Gemma4Pack, lin: &LinearRef, shard: Shard) -> Result<Self> {
        let (n_lo, n_hi, k_lo, k_hi) = match &shard {
            Shard::Whole => (0, lin.out_dim(), 0, lin.in_dim()),
            Shard::Out(r) => (r.start as usize, r.end as usize, 0, lin.in_dim()),
            Shard::In(r) => (0, lin.out_dim(), r.start as usize, r.end as usize),
        };
        let nloc = n_hi - n_lo;
        let kloc = k_hi - k_lo;

        match lin {
            LinearRef::Exl3 { prefix, trellis, suh, svh, bits_code, .. } => {
                ensure!(
                    k_lo % 128 == 0 && kloc % 128 == 0 && n_lo % 128 == 0 && nloc % 128 == 0,
                    "{prefix}: shard [{n_lo}..{n_hi}, {k_lo}..{k_hi}] must be 128-aligned for EXL3"
                );
                let nt_res = trellis.shape[1];
                let kt_res = trellis.shape[0];
                let dim2 = trellis.shape[2];
                let tile_bytes = dim2 * 2;
                let (kb0, nkb) = (k_lo / 16, kloc / 16);
                let (nb0, nnb) = (n_lo / 16, nloc / 16);
                let already_exact = kt_res == nkb
                    && nt_res == nnb
                    && suh.shape.first().copied() == Some(kloc)
                    && svh.shape.first().copied() == Some(nloc);

                let (tr_slice, suh_slice, svh_slice) = if already_exact {
                    (pack.read_raw(trellis)?, pack.read_raw(suh)?, pack.read_raw(svh)?)
                } else {
                    ensure!(
                        kb0 + nkb <= kt_res && nb0 + nnb <= nt_res,
                        "{prefix}: shard [{n_lo}..{n_hi}, {k_lo}..{k_hi}] exceeds resident trellis [{kt_res}, {nt_res}]"
                    );
                    let tr_raw = pack.read_raw(trellis)?;
                    let mut tr_s = Vec::with_capacity(nkb * nnb * tile_bytes);
                    for kb in kb0..kb0 + nkb {
                        let row_off = (kb * nt_res + nb0) * tile_bytes;
                        tr_s.extend_from_slice(&tr_raw[row_off..row_off + nnb * tile_bytes]);
                    }
                    let suh_raw = pack.read_raw(suh)?;
                    let svh_raw = pack.read_raw(svh)?;
                    ensure!(
                        k_hi * 2 <= suh_raw.len() && n_hi * 2 <= svh_raw.len(),
                        "{prefix}: shard suh/svh slice out of range (suh={}B svh={}B, want k_hi={k_hi} n_hi={n_hi})",
                        suh_raw.len(), svh_raw.len()
                    );
                    (tr_s, suh_raw[k_lo * 2..k_hi * 2].to_vec(), svh_raw[n_lo * 2..n_hi * 2].to_vec())
                };

                let bytes = (tr_slice.len() + suh_slice.len() + svh_slice.len()) as u64;
                let d_tr = dev.htod_sync_copy(&tr_slice)?;
                let d_suh = dev.htod_sync_copy(&suh_slice)?;
                let d_svh = dev.htod_sync_copy(&svh_slice)?;
                let suh_ptr = dp(&d_suh);

                let tensors = vec![
                    DevTensor {
                        role: Role::Trellis,
                        ptr: DevPtr(dp(&d_tr)),
                        bytes: tr_slice.len() as u64,
                        shape: vec![nkb as u64, nnb as u64, dim2 as u64],
                        dtype: "I16".into(),
                    },
                    DevTensor {
                        role: Role::Suh,
                        ptr: DevPtr(suh_ptr),
                        bytes: suh_slice.len() as u64,
                        shape: vec![kloc as u64],
                        dtype: "F16".into(),
                    },
                    DevTensor {
                        role: Role::Svh,
                        ptr: DevPtr(dp(&d_svh)),
                        bytes: svh_slice.len() as u64,
                        shape: vec![nloc as u64],
                        dtype: "F16".into(),
                    },
                ];
                let w = DenseWeight {
                    key: prefix.clone(),
                    class: TensorClass::AttnWqA,
                    layer: None,
                    sub: None,
                    format: LinearFormat::Exl3 { k: (*bits_code).clamp(0, 255) as u8, mul1: true, suh: true, svh: true },
                    out: nloc as u64,
                    inn: kloc as u64,
                    shard: Shard::Whole,
                    tensors,
                };
                Ok(Self {
                    _bufs: vec![d_tr, d_suh, d_svh],
                    kind: G4LinKind::Exl3 { w, bits: *bits_code, suh_ptr },
                    bytes,
                    local_out: nloc,
                    local_in: kloc,
                })
            }
            LinearRef::Nvfp4 { prefix, weight, weight_scale, w_gs, x_gs, .. } => {
                ensure!(
                    nloc % 16 == 0 && kloc % 64 == 0 && k_lo % 16 == 0,
                    "{prefix}: NVFP4 OMMA requires nloc%16==0, kloc%64==0, k_lo%16==0 (got [{n_lo}..{n_hi}, {k_lo}..{k_hi}])"
                );
                let (n_res, k2_res) = (weight.shape[0], weight.shape[1]);
                let already_exact = n_res == nloc && k2_res * 2 == kloc;
                let (qw_slice, sc_slice) = if already_exact {
                    (pack.read_raw(weight)?, pack.read_raw(weight_scale)?)
                } else {
                    ensure!(
                        n_hi <= n_res && k_hi / 2 <= k2_res,
                        "{prefix}: NVFP4 shard [{n_lo}..{n_hi}, {k_lo}..{k_hi}] exceeds resident [{n_res}, {}]",
                        k2_res * 2
                    );
                    let qw_raw = pack.read_raw(weight)?;
                    let sc_raw = pack.read_raw(weight_scale)?;
                    let kb_res = k2_res / 8; // k_res / 16
                    if k_lo == 0 && kloc == k2_res * 2 {
                        (
                            qw_raw[n_lo * k2_res..n_hi * k2_res].to_vec(),
                            sc_raw[n_lo * kb_res..n_hi * kb_res].to_vec(),
                        )
                    } else {
                        let (q_c0, q_nc) = (k_lo / 2, kloc / 2);
                        let (s_c0, s_nc) = (k_lo / 16, kloc / 16);
                        let mut q_out = Vec::with_capacity(nloc * q_nc);
                        let mut s_out = Vec::with_capacity(nloc * s_nc);
                        for r in n_lo..n_hi {
                            let qr = r * k2_res;
                            q_out.extend_from_slice(&qw_raw[qr + q_c0..qr + q_c0 + q_nc]);
                            let sr = r * kb_res;
                            s_out.extend_from_slice(&sc_raw[sr + s_c0..sr + s_c0 + s_nc]);
                        }
                        (q_out, s_out)
                    }
                };
                // Lossless load-time permutation into Blackwell OMMA.SF.16864 fragment/scale layout!
                let (aimg, sfa) = crate::mxfp4::repack_nvfp4_omma_raw(&qw_slice, &sc_slice, nloc, kloc);
                let bytes = (aimg.len() + sfa.len()) as u64;
                let d_aimg = dev.htod_sync_copy(&aimg)?;
                let d_sfa = dev.htod_sync_copy(&sfa)?;
                let aimg_ptr = dp(&d_aimg);
                let sfa_ptr = dp(&d_sfa);
                Ok(Self {
                    _bufs: vec![d_aimg, d_sfa],
                    kind: G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs: *w_gs, x_gs: *x_gs },
                    bytes,
                    local_out: nloc,
                    local_in: kloc,
                })
            }
            LinearRef::Plain { name, weight, .. } => {
                let (n_res, k_res) = (weight.shape[0], weight.shape[1]);
                let already_exact = n_res == nloc && k_res == kloc;
                let eb = match weight.dtype.as_str() {
                    "BF16" | "F16" => 2usize,
                    "F32" => 4usize,
                    other => anyhow::bail!("{name}: unsupported plain weight dtype {other}"),
                };
                let raw_slice = if already_exact {
                    pack.read_raw(weight)?
                } else {
                    ensure!(
                        n_hi <= n_res && k_hi <= k_res,
                        "{name}: plain shard [{n_lo}..{n_hi}, {k_lo}..{k_hi}] exceeds resident [{n_res}, {k_res}]"
                    );
                    let full = pack.read_raw(weight)?;
                    if k_lo == 0 && kloc == k_res {
                        full[n_lo * k_res * eb..n_hi * k_res * eb].to_vec()
                    } else {
                        let mut out = Vec::with_capacity(nloc * kloc * eb);
                        for r in n_lo..n_hi {
                            let base = r * k_res * eb;
                            out.extend_from_slice(&full[base + k_lo * eb..base + k_hi * eb]);
                        }
                        out
                    }
                };
                // Normalize to BF16 for cuBLAS Tensor Core execution
                let bf16_bytes = if weight.dtype == "BF16" {
                    raw_slice
                } else {
                    let f32s = crate::gemma4::pack::bytes_to_f32(&raw_slice, &weight.dtype)?;
                    let mut out = Vec::with_capacity(f32s.len() * 2);
                    for v in f32s {
                        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                    out
                };
                let bytes = bf16_bytes.len() as u64;
                let d_w = dev.htod_sync_copy(&bf16_bytes)?;
                let w_ptr = dp(&d_w);
                Ok(Self {
                    _bufs: vec![d_w],
                    kind: G4LinKind::PlainBf16 { w_ptr },
                    bytes,
                    local_out: nloc,
                    local_in: kloc,
                })
            }
        }
    }

    /// Execute `Y[rows, local_out] = X[rows, local_in] @ W^T` using the optimal backend for this linear.
    pub fn run(&self, k: &G4Kernels, x: &Act, y: &Act, scratch: Scratch) -> Result<()> {
        k.bind_ctx()?;
        match &self.kind {
            G4LinKind::Exl3 { w, .. } => {
                let arm = if x.rows <= 32 { crate::dispatch_assert::ARM_MMA } else { crate::dispatch_assert::ARM_PREFILL };
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, x.rows, arm, 32, "g4_exl3_linear");
                let l = Launch { stream: k.stream.get() as u64, pdl: k.pdl.get() };
                crate::dsv41::weights::exl3::dense::dense(&l, w, x, y, Accum::Overwrite, scratch)?;
                Ok(())
            }
            G4LinKind::Nvfp4 { .. } => {
                let arm = if x.rows <= 32 { crate::dispatch_assert::ARM_MMA } else { crate::dispatch_assert::ARM_PREFILL };
                crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, x.rows, arm, 32, "g4_nvfp4_linear");
                Self::run_nvfp4_group(k, &[self], x, &[y], scratch)
            }
            G4LinKind::PlainBf16 { w_ptr } => {
                ensure!(y.dtype == ActDtype::F32, "gemma4 PlainBf16: expected F32 output");
                if x.rows <= 32 && self.local_in % 16 == 0 {
                    crate::dispatch_assert::record(crate::dispatch_assert::FMT_BF16, x.rows, crate::dispatch_assert::ARM_BF16_BINV, 32, "g4_bf16_dec");
                    let x_is_f32 = match x.dtype {
                        ActDtype::Bf16 => 0i32,
                        ActDtype::F32 => 1i32,
                        other => anyhow::bail!("gemma4 PlainBf16: unsupported input dtype {other:?}"),
                    };
                    let kern = if x.rows <= 8 {
                        "g4_bf16_gemm_dec_g1"
                    } else if x.rows <= 16 {
                        "g4_bf16_gemm_dec_g2"
                    } else {
                        "g4_bf16_gemm_dec_g4"
                    };
                    return k.launch(
                        kern,
                        (self.local_out.div_ceil(16) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(x.ptr.0)
                            .v(*w_ptr)
                            .v(y.ptr.0)
                            .v(x.rows as i32)
                            .v(self.local_out as i32)
                            .v(self.local_in as i32)
                            .v(x_is_f32),
                    );
                }
                let x_bf16 = match x.dtype {
                    ActDtype::Bf16 => x.ptr.0,
                    ActDtype::F32 => {
                        let n = x.rows * x.cols;
                        ensure!(n * 2 <= scratch.bytes, "gemma4 PlainBf16 cast scratch {} < {}", scratch.bytes, n * 2);
                        k.launch(
                            "g4_f32_to_bf16",
                            (n.div_ceil(256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            KArgs::new().v(x.ptr.0).v(scratch.ptr.0).v(n as i32),
                        )?;
                        scratch.ptr.0
                    }
                    other => anyhow::bail!("gemma4 PlainBf16: unsupported input dtype {other:?}"),
                };
                k.bf16_gemm(x_bf16, *w_ptr, y.ptr.0, x.rows, self.local_out, self.local_in)
            }
        }
    }

    /// Quantize `x` ONCE into OMMA `(Bp, SFB)` in `scratch` and run `1..=3` NVFP4 linears sharing `x`
    /// (with identical `x_gs`):
    /// - `rows <= 32`: ONE grouped `g4_nvfp4_gemv_grp_g{1,2,4}` launch (100% batch-invariant & CUDA-Graph capturable!).
    /// - `rows >= 33`: native Blackwell `g4_nvfp4_gemm_prefill` (4-stage `cp.async` 128×128 OMMA, ~213–253 TF/s)
    ///   reusing the quantized `(Bp, SFB)` across all projections in the group!
    pub fn run_nvfp4_group(
        k: &G4Kernels,
        lins: &[&G4Linear],
        x: &Act,
        ys: &[&Act],
        scratch: Scratch,
    ) -> Result<()> {
        ensure!(!lins.is_empty() && lins.len() <= 3 && lins.len() == ys.len());
        let rows = x.rows;
        let k_dim = x.cols;
        ensure!(rows > 0 && k_dim % 64 == 0, "gemma4 NVFP4: bad shape ({rows}, {k_dim})");
        let x_is_f32 = match x.dtype {
            ActDtype::Bf16 => 0i32,
            ActDtype::F32 => 1i32,
            other => anyhow::bail!("gemma4 NVFP4: unsupported input dtype {other:?}"),
        };
        let x_gs = lins[0].nvfp4_x_gs().ok_or_else(|| anyhow!("run_nvfp4_group: non-NVFP4 linear"))?;

        let nks = k_dim / 64;
        let ng = rows.div_ceil(8);
        let bp_bytes = ng * nks * 256;
        let sfb_off = bp_bytes.next_multiple_of(256);
        let sfb_bytes = ng * nks * 32;
        ensure!(
            sfb_off + sfb_bytes <= scratch.bytes,
            "gemma4 NVFP4 scratch {} < {} (rows={rows}, k={k_dim})",
            scratch.bytes, sfb_off + sfb_bytes
        );
        let bp_ptr = scratch.ptr.0;
        let sfb_ptr = scratch.ptr.0 + sfb_off as u64;

        // 1. Online BF16/F32 -> E2M1 + UE4M3 activation quantization & OMMA B pack (ONCE for the whole group!)
        k.launch(
            "g4_nvfp4_quant_pack_b",
            (nks as u32, ng as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(x.ptr.0)
                .v(k_dim as i32)
                .v(rows as i32)
                .v(x_is_f32)
                .v(bp_ptr)
                .v(sfb_ptr)
                .v(x_gs),
        )?;

        Self::run_nvfp4_group_prequant(k, lins, rows, k_dim, bp_ptr, sfb_ptr, x_gs, ys)
    }

    /// Run `1..=3` NVFP4 linears from ALREADY quantized & packed OMMA `(bp_ptr, sfb_ptr)` (used by both
    /// `run_nvfp4_group` and SP NVFP4 All-Gather which all-gathers `(Bp, SFB)` directly at 3.56x smaller wire!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_nvfp4_group_prequant(
        k: &G4Kernels,
        lins: &[&G4Linear],
        rows: usize,
        k_dim: usize,
        bp_ptr: u64,
        sfb_ptr: u64,
        x_gs: f32,
        ys: &[&Act],
    ) -> Result<()> {
        let nks = k_dim / 64;
        if rows <= 32 {
            let mut args = Nvfp4GroupArgs {
                nks: nks as i32,
                rows: rows as i32,
                nt: lins.len() as i32,
                ..Default::default()
            };
            let mut acc_tiles = 0i32;
            for (i, (&lin, &y)) in lins.iter().zip(ys.iter()).enumerate() {
                ensure!(y.dtype == ActDtype::F32 && lin.local_in == k_dim);
                let G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs, x_gs: l_xgs } = lin.kind else {
                    anyhow::bail!("run_nvfp4_group: member {i} is not NVFP4");
                };
                ensure!((l_xgs - x_gs).abs() <= 1e-6 * x_gs.abs().max(1.0), "run_nvfp4_group: x_gs mismatch");
                args.aimg[i] = aimg_ptr;
                args.sfa[i] = sfa_ptr;
                args.out[i] = y.ptr.0;
                args.out_scale[i] = w_gs / x_gs;
                args.n_out[i] = lin.local_out as i32;
                args.tile_off[i] = acc_tiles;
                acc_tiles += (lin.local_out / 16) as i32;
            }
            args.tile_off[lins.len()] = acc_tiles;
            let kern = if rows <= 8 {
                "g4_nvfp4_gemv_grp_g1"
            } else if rows <= 16 {
                "g4_nvfp4_gemv_grp_g2"
            } else {
                "g4_nvfp4_gemv_grp_g4"
            };
            k.launch(
                kern,
                (acc_tiles as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(args).v(bp_ptr).v(sfb_ptr),
            )?;
        } else {
            let tn = rows.div_ceil(128);
            let gw = 8usize;
            let tn_g = tn.div_ceil(gw) * gw;
            for (i, (&lin, &y)) in lins.iter().zip(ys.iter()).enumerate() {
                ensure!(
                    (y.dtype == ActDtype::F32 || y.dtype == ActDtype::Bf16) && lin.local_in == k_dim,
                    "run_nvfp4_group: unsupported output dtype {:?} or k_dim mismatch",
                    y.dtype
                );
                let G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs, x_gs: l_xgs } = lin.kind else {
                    anyhow::bail!("run_nvfp4_group: member {i} is not NVFP4");
                };
                ensure!((l_xgs - x_gs).abs() <= 1e-6 * x_gs.abs().max(1.0), "run_nvfp4_group: x_gs mismatch");
                let tm = lin.local_out.div_ceil(128);
                let grid_x = (tn_g * tm) as u32;
                let kern = if y.dtype == ActDtype::Bf16 {
                    "g4_nvfp4_gemm_prefill_bf16"
                } else {
                    "g4_nvfp4_gemm_prefill"
                };
                k.launch(
                    kern,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    36_864,
                    KArgs::new()
                        .v(aimg_ptr)
                        .v(sfa_ptr)
                        .v(bp_ptr)
                        .v(sfb_ptr)
                        .v(y.ptr.0)
                        .v(lin.local_out as i32)
                        .v(rows as i32)
                        .v(k_dim as i32)
                        .v(w_gs / x_gs),
                )?;
            }
        }
        Ok(())
    }

    /// Fused `GeGLU(gate, up) -> NVFP4 quant+pack -> down_proj` (skips `g4_geglu_rot` & `act_bf16` DRAM round-trip!).
    pub fn run_nvfp4_geglu_down(
        &self,
        k: &G4Kernels,
        gate_ptr: u64,
        up_ptr: u64,
        in_is_f32: bool,
        rows: usize,
        y: &Act,
        scratch: Scratch,
    ) -> Result<()> {
        let G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs, x_gs } = self.kind else {
            anyhow::bail!("run_nvfp4_geglu_down: not NVFP4");
        };
        let k_dim = self.local_in;
        ensure!(rows > 0 && k_dim % 64 == 0 && y.dtype == ActDtype::F32);
        let nks = k_dim / 64;
        let ng = rows.div_ceil(8);
        let bp_bytes = ng * nks * 256;
        let sfb_off = bp_bytes.next_multiple_of(256);
        let sfb_bytes = ng * nks * 32;
        ensure!(sfb_off + sfb_bytes <= scratch.bytes, "gemma4 NVFP4 geglu scratch too small");
        let bp_ptr = scratch.ptr.0;
        let sfb_ptr = scratch.ptr.0 + sfb_off as u64;

        k.launch(
            "g4_geglu_nvfp4_quant_pack_b",
            (nks as u32, ng as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(gate_ptr)
                .v(up_ptr)
                .v(k_dim as i32)
                .v(rows as i32)
                .v(i32::from(in_is_f32))
                .v(bp_ptr)
                .v(sfb_ptr)
                .v(x_gs),
        )?;

        if rows <= 32 {
            let mut args = Nvfp4GroupArgs {
                nks: nks as i32,
                rows: rows as i32,
                nt: 1,
                ..Default::default()
            };
            args.aimg[0] = aimg_ptr;
            args.sfa[0] = sfa_ptr;
            args.out[0] = y.ptr.0;
            args.out_scale[0] = w_gs / x_gs;
            args.n_out[0] = self.local_out as i32;
            args.tile_off[0] = 0;
            args.tile_off[1] = (self.local_out / 16) as i32;
            let kern = if rows <= 8 {
                "g4_nvfp4_gemv_grp_g1"
            } else if rows <= 16 {
                "g4_nvfp4_gemv_grp_g2"
            } else {
                "g4_nvfp4_gemv_grp_g4"
            };
            k.launch(
                kern,
                (args.tile_off[1] as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new().v(args).v(bp_ptr).v(sfb_ptr),
            )?;
        } else {
            let tn = rows.div_ceil(128);
            let gw = 8usize;
            let tn_g = tn.div_ceil(gw) * gw;
            let tm = self.local_out.div_ceil(128);
            k.launch(
                "g4_nvfp4_gemm_prefill",
                ((tn_g * tm) as u32, 1, 1),
                (256, 1, 1),
                36_864,
                KArgs::new()
                    .v(aimg_ptr)
                    .v(sfa_ptr)
                    .v(bp_ptr)
                    .v(sfb_ptr)
                    .v(y.ptr.0)
                    .v(self.local_out as i32)
                    .v(rows as i32)
                    .v(k_dim as i32)
                    .v(w_gs / x_gs),
            )?;
        }
        Ok(())
    }

    /// Fused `SiLU(gate) * up -> NVFP4 quant+pack -> down_proj` (skips `g4_dflash_silu_mul` & `act_bf16` bounce!).
    pub fn run_nvfp4_silu_down(
        &self,
        k: &G4Kernels,
        gate_ptr: u64,
        up_ptr: u64,
        rows: usize,
        y: &Act,
        scratch: Scratch,
    ) -> Result<()> {
        let G4LinKind::Nvfp4 { aimg_ptr, sfa_ptr, w_gs, x_gs } = self.kind else {
            anyhow::bail!("run_nvfp4_silu_down: not NVFP4");
        };
        let k_dim = self.local_in;
        ensure!(rows > 0 && k_dim % 64 == 0 && y.dtype == ActDtype::F32);
        let nks = k_dim / 64;
        let ng = rows.div_ceil(8);
        let bp_bytes = ng * nks * 256;
        let sfb_off = bp_bytes.next_multiple_of(256);
        let sfb_bytes = ng * nks * 32;
        ensure!(sfb_off + sfb_bytes <= scratch.bytes, "gemma4 NVFP4 silu scratch too small");
        let bp_ptr = scratch.ptr.0;
        let sfb_ptr = scratch.ptr.0 + sfb_off as u64;

        k.launch(
            "g4_silu_nvfp4_quant_pack_b",
            (nks as u32, ng as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(gate_ptr)
                .v(up_ptr)
                .v(k_dim as i32)
                .v(rows as i32)
                .v(bp_ptr)
                .v(sfb_ptr)
                .v(x_gs),
        )?;

        Self::run_nvfp4_group_prequant(k, &[self], rows, k_dim, bp_ptr, sfb_ptr, x_gs, &[y])
    }
}

/// Device-resident MoE block for one Gemma-4-26B-A4B decoder layer (EP-sharded experts `e0..e1`).
pub struct G4MoeBlock {
    pub post_ffn_norm_1: CudaSlice<u16>,
    pub pre_ffn_norm_2: CudaSlice<u16>,
    pub post_ffn_norm_2: CudaSlice<u16>,
    pub router_proj: CudaSlice<u16>,
    pub router_scale: CudaSlice<u16>,
    pub per_expert_scale: CudaSlice<u16>,
    /// Stacked OMMA NVFP4 `[e_loc, (2*E_inter)/16, H/64, 512 B]` (`gate` followed by `up`).
    pub gu_aimg: CudaSlice<u8>,
    pub gu_sfa: CudaSlice<u8>,
    /// `[e_loc * 2]` F32: `[w_gs_gate / x_gs_gu, w_gs_up / x_gs_gu]`.
    pub gu_out_scale: CudaSlice<f32>,
    /// `[e_loc]` F32: `x_gs` for `gate+up` activation quantization.
    pub gu_x_gs: CudaSlice<f32>,
    /// Stacked OMMA NVFP4 `[e_loc, H/16, E_inter/64, 512 B]` (`down_proj`).
    pub dn_aimg: CudaSlice<u8>,
    pub dn_sfa: CudaSlice<u8>,
    /// `[e_loc]` F32: `w_gs_dn / x_gs_dn`.
    pub dn_out_scale: CudaSlice<f32>,
    /// `[e_loc]` F32: `x_gs` for `down_proj` activation quantization.
    pub dn_x_gs: CudaSlice<f32>,
    pub bytes: u64,
}

impl G4MoeBlock {
    fn load(dev: &Arc<CudaDevice>, pack: &Gemma4Pack, lp: &str, rank: &Rank, h: usize, e_inter: usize) -> Result<Self> {
        let e_loc = rank.local_experts();
        ensure!(e_loc > 0 && e_inter % 64 == 0 && h % 64 == 0,
                "gemma4 MoE: bad shape e_loc={e_loc} H={h} E_inter={e_inter}");
        let post_ffn_norm_1 = load_bf16_u16(dev, pack, &format!("{lp}.post_feedforward_layernorm_1.weight"))?;
        let pre_ffn_norm_2 = load_bf16_u16(dev, pack, &format!("{lp}.pre_feedforward_layernorm_2.weight"))?;
        let post_ffn_norm_2 = load_bf16_u16(dev, pack, &format!("{lp}.post_feedforward_layernorm_2.weight"))?;
        let router_proj = load_bf16_u16(dev, pack, &format!("{lp}.router.proj.weight"))?;
        let router_scale = load_bf16_u16(dev, pack, &format!("{lp}.router.scale"))?;
        let per_expert_scale = load_bf16_u16(dev, pack, &format!("{lp}.router.per_expert_scale"))?;

        // Parallel read + OMMA repack across all local experts [rank.e0 .. rank.e1) via std::thread::scope
        type ExpItem = (Vec<u8>, Vec<u8>, [f32; 2], f32, Vec<u8>, Vec<u8>, f32, f32);
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(e_loc).max(1);
        let chunk_sz = e_loc.div_ceil(n_threads);
        let repacked: Vec<Result<ExpItem>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t_idx in 0..n_threads {
                let lo = rank.e0 + t_idx * chunk_sz;
                let hi = (lo + chunk_sz).min(rank.e1);
                if lo >= hi { continue; }
                handles.push(s.spawn(move || -> Vec<Result<ExpItem>> {
                    let gw_bytes = e_inter * (h / 2);
                    let gs_bytes = e_inter * (h / 16);
                    let dw_bytes = h * (e_inter / 2);
                    let ds_bytes = h * (e_inter / 16);
                    let mut gu_q = vec![0u8; 2 * gw_bytes];
                    let mut gu_s = vec![0u8; 2 * gs_bytes];
                    let mut dn_q = vec![0u8; dw_bytes];
                    let mut dn_s = vec![0u8; ds_bytes];
                    (lo..hi)
                        .map(|e| {
                            let lg = pack.linear(&format!("{lp}.experts.{e}.gate_proj"))?;
                            let lu = pack.linear(&format!("{lp}.experts.{e}.up_proj"))?;
                            let ld = pack.linear(&format!("{lp}.experts.{e}.down_proj"))?;
                            let (
                                LinearRef::Nvfp4 { weight: gw, weight_scale: gs, w_gs: g_wgs, x_gs: g_xgs, .. },
                                LinearRef::Nvfp4 { weight: uw, weight_scale: us, w_gs: u_wgs, x_gs: u_xgs, .. },
                                LinearRef::Nvfp4 { weight: dw, weight_scale: ds, w_gs: d_wgs, x_gs: d_xgs, .. },
                            ) = (lg, lu, ld) else {
                                anyhow::bail!("{lp}.experts.{e}: Gemma 4 MoE currently requires NVFP4 experts");
                            };
                            ensure!(
                                (g_xgs - u_xgs).abs() <= 1e-4 * g_xgs.abs().max(1.0),
                                "{lp}.experts.{e}: gate x_gs ({g_xgs}) != up x_gs ({u_xgs})"
                            );
                            pack.read_exact_into(&gw, &mut gu_q[..gw_bytes])?;
                            pack.read_exact_into(&uw, &mut gu_q[gw_bytes..])?;
                            pack.read_exact_into(&gs, &mut gu_s[..gs_bytes])?;
                            pack.read_exact_into(&us, &mut gu_s[gs_bytes..])?;
                            let (gu_aimg, gu_sfa) = crate::mxfp4::repack_nvfp4_omma_raw(&gu_q, &gu_s, 2 * e_inter, h);
                            pack.read_exact_into(&dw, &mut dn_q)?;
                            pack.read_exact_into(&ds, &mut dn_s)?;
                            let (dn_aimg, dn_sfa) = crate::mxfp4::repack_nvfp4_omma_raw(&dn_q, &dn_s, h, e_inter);
                            Ok((
                                gu_aimg,
                                gu_sfa,
                                [g_wgs / g_xgs, u_wgs / g_xgs],
                                g_xgs,
                                dn_aimg,
                                dn_sfa,
                                d_wgs / d_xgs,
                                d_xgs,
                            ))
                        })
                        .collect()
                }));
            }
            let mut out = Vec::with_capacity(e_loc);
            for h in handles {
                out.extend(h.join().expect("expert repack thread panicked"));
            }
            out
        });

        let gu_aimg_per = (2 * e_inter / 16) * (h / 64) * 512;
        let gu_sfa_per = (2 * e_inter / 16) * (h / 64) * 64;
        let dn_aimg_per = (h / 16) * (e_inter / 64) * 512;
        let dn_sfa_per = (h / 16) * (e_inter / 64) * 64;

        let mut gu_aimg_all = Vec::with_capacity(e_loc * gu_aimg_per);
        let mut gu_sfa_all = Vec::with_capacity(e_loc * gu_sfa_per);
        let mut gu_out_scale_all = Vec::with_capacity(e_loc * 2);
        let mut gu_x_gs_all = Vec::with_capacity(e_loc);
        let mut dn_aimg_all = Vec::with_capacity(e_loc * dn_aimg_per);
        let mut dn_sfa_all = Vec::with_capacity(e_loc * dn_sfa_per);
        let mut dn_out_scale_all = Vec::with_capacity(e_loc);
        let mut dn_x_gs_all = Vec::with_capacity(e_loc);

        for item in repacked {
            let (ga, gs, gos, gx, da, ds, dos, dx) = item?;
            gu_aimg_all.extend_from_slice(&ga);
            gu_sfa_all.extend_from_slice(&gs);
            gu_out_scale_all.extend_from_slice(&gos);
            gu_x_gs_all.push(gx);
            dn_aimg_all.extend_from_slice(&da);
            dn_sfa_all.extend_from_slice(&ds);
            dn_out_scale_all.push(dos);
            dn_x_gs_all.push(dx);
        }

        let bytes = (gu_aimg_all.len() + gu_sfa_all.len() + dn_aimg_all.len() + dn_sfa_all.len()) as u64
            + (router_proj.len() * 2) as u64;
        Ok(Self {
            post_ffn_norm_1,
            pre_ffn_norm_2,
            post_ffn_norm_2,
            router_proj,
            router_scale,
            per_expert_scale,
            gu_aimg: dev.htod_sync_copy(&gu_aimg_all)?,
            gu_sfa: dev.htod_sync_copy(&gu_sfa_all)?,
            gu_out_scale: dev.htod_sync_copy(&gu_out_scale_all)?,
            gu_x_gs: dev.htod_sync_copy(&gu_x_gs_all)?,
            dn_aimg: dev.htod_sync_copy(&dn_aimg_all)?,
            dn_sfa: dev.htod_sync_copy(&dn_sfa_all)?,
            dn_out_scale: dev.htod_sync_copy(&dn_out_scale_all)?,
            dn_x_gs: dev.htod_sync_copy(&dn_x_gs_all)?,
            bytes,
        })
    }
}

/// Device-resident weights for one Gemma 4 decoder layer (rank-sharded).
pub struct G4Layer {
    pub layer_type: LayerType,
    pub pool_idx: usize,
    pub layer_scalar: f32,
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub pre_ffn_norm: CudaSlice<u16>,
    pub post_ffn_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub wq: G4Linear,
    pub wk: G4Linear,
    /// `None` on global layers when `attention_k_eq_v = true`.
    pub wv: Option<G4Linear>,
    pub wo: G4Linear,
    pub w_gate: G4Linear,
    pub w_up: G4Linear,
    pub w_down: G4Linear,
    /// `Some` on Gemma-4-26B-A4B MoE layers; `None` on 31B dense layers.
    pub moe: Option<G4MoeBlock>,
}

/// Balanced contiguous row partitioning across `world` ranks for sequence-parallel prefill:
/// first `rows % world` ranks receive `rows / world + 1` rows, remaining ranks receive `rows / world`.
/// Unlike ceiling-block `row_block` (which yields an empty `(35, 35)` block on rank 7 at `rows = 35,
/// world = 8`), every rank is guaranteed `>= rows / world` rows (`>= 4` for all `rows >= 33, world <= 8`).
pub fn balanced_row_blocks(rows: usize, world: usize) -> Vec<(usize, usize)> {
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

/// 8-row-aligned balanced contiguous row partitioning (enables direct NVFP4 `(Bp, SFB)` OMMA All-Gather
/// at 3.56x smaller wire across ALL worlds {2, 3, 4, 6, 8} whenever `rows % 8 == 0 && rows >= 8 * world`!).
pub fn balanced_row_blocks_align8(rows: usize, world: usize) -> Vec<(usize, usize)> {
    let w = world.max(1);
    if rows % 8 == 0 && rows >= w * 8 {
        balanced_row_blocks(rows / 8, w)
            .into_iter()
            .map(|(a, b)| (a * 8, b * 8))
            .collect()
    } else {
        balanced_row_blocks(rows, w)
    }
}

/// Read Linux `MemAvailable` from `/proc/meminfo` in bytes (critical on GB10 unified RAM where
/// `cuMemGetInfo_v2` excludes reclaimable page cache after loading 20-30 GB safetensors!).
fn proc_mem_available_bytes() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/meminfo") else { return 0; };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

/// Extra sliding-window ring slots beyond `sliding_window` (`512` = max prefill chunk rows, also covers
/// `<= 32` DFlash verify/rollback blocks) so writing a parallel chunk or speculative block NEVER overwrites
/// live keys inside `[q_pos + 1 - sliding_window .. q_pos]`!
pub const SLIDING_RING_PAD: usize = 512;

/// Contiguous multi-lane dual-pool KV cache:
/// - 50 sliding ring pools `[max_lanes][sliding_cap][local_sl_kv_dim]` bf16 (`sliding_cap = sliding_window + 512`)
/// - 10 global linear pools `[max_lanes][max_seq_len][local_gl_kv_dim]` bf16
/// - Contiguous `spans [max_lanes][max_seq_len]` u32 for bidirectional vision attention
///
/// Gemma 4 KV cache storage format (`--kv-cache bf12|bf16|fp8`):
/// - `Bf12`: default Wave 5 (C28) lossless 15-octave exponent-window BF12 (`-24.9%` VRAM/BW, `0.00e0` exact)
/// - `Bf16`: explicit raw BF16 (2 B/elem)
/// - `Fp8`:  Wave 7 (C29) per-(pos, head) FP32-scaled FP8 E4M3 (`-49.6%` VRAM/BW, ~`2.0x` capacity!)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G4KvMode {
    Bf16,
    Bf12,
    Fp8,
}

impl G4KvMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "f16" | "fp16" => Self::Bf16,
            "fp8" | "e4m3" | "fp8_e4m3" => Self::Fp8,
            "bf12" | "auto" | "" => Self::Bf12,
            _ => Self::Bf12,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf12 => "bf12",
            Self::Fp8 => "fp8",
        }
    }
}

/// Storing all lanes contiguously per layer lets every attention/KV kernel index directly by
/// `row_lane[r]` with zero per-lane pointer indirection AND makes CUDA Graphs invariant to lane sets!
pub struct KvPool {
    pub max_lanes: usize,
    pub max_seq_len: usize,
    pub sliding_window: usize,
    pub sliding_cap: usize,
    pub sl_kv_dim: usize,
    pub gl_kv_dim: usize,
    pub sl_nkv: usize,
    pub gl_nkv: usize,
    pub kv_mode: G4KvMode,
    pub pos: Vec<usize>,
    pub sl_k: Vec<CudaSlice<u16>>,
    pub sl_v: Vec<CudaSlice<u16>>,
    pub gl_k: Vec<CudaSlice<u16>>,
    pub gl_v: Vec<CudaSlice<u16>>,
    /// Wave 5 (C28) BF12 or Wave 7 (C29) FP8 byte payloads (`384/768 B` BF12, `256/512 B` FP8).
    pub sl_k_bf12: Vec<CudaSlice<u8>>,
    pub sl_v_bf12: Vec<CudaSlice<u8>>,
    pub sl_k_base: Vec<CudaSlice<u8>>,
    pub sl_v_base: Vec<CudaSlice<u8>>,
    pub gl_k_bf12: Vec<CudaSlice<u8>>,
    pub gl_v_bf12: Vec<CudaSlice<u8>>,
    pub gl_k_base: Vec<CudaSlice<u8>>,
    pub gl_v_base: Vec<CudaSlice<u8>>,
    /// Wave 7 (C29): Per-(lane, slot, head) FP32 scales when `kv_mode == G4KvMode::Fp8`.
    pub sl_k_scale: Vec<CudaSlice<f32>>,
    pub sl_v_scale: Vec<CudaSlice<f32>>,
    pub gl_k_scale: Vec<CudaSlice<f32>>,
    pub gl_v_scale: Vec<CudaSlice<f32>>,
    pub spans: CudaSlice<u32>,
}

/// GPU-resident prefix cache snapshot of one lane at token position `pos` (async `cuMemcpyDtoDAsync`, ~2-5 ms!).
pub struct KvSnapshot {
    pub pos: usize,
    pub kv_mode: G4KvMode,
    pub sl_used: usize,
    pub gl_used: usize,
    pub sl_heads_used: usize,
    pub gl_heads_used: usize,
    /// Contiguous packed `[n_sl][2][sl_used]` bf16 on GPU (when `Bf16`).
    pub sl_buf: CudaSlice<u16>,
    /// Contiguous packed `[n_gl][2][gl_used]` bf16 on GPU (when `Bf16`).
    pub gl_buf: CudaSlice<u16>,
    /// Contiguous packed byte payload + BF12 base or FP8 scale buffers (when `Bf12` or `Fp8`).
    pub sl_buf_u8: Option<CudaSlice<u8>>,
    pub sl_base_u8: Option<CudaSlice<u8>>,
    pub gl_buf_u8: Option<CudaSlice<u8>>,
    pub gl_base_u8: Option<CudaSlice<u8>>,
    pub sl_scale_f32: Option<CudaSlice<f32>>,
    pub gl_scale_f32: Option<CudaSlice<f32>>,
    pub spans: CudaSlice<u32>,
    pub dflash: Option<crate::gemma4::spec::DFlashSnapshot>,
}

impl KvSnapshot {
    /// Total GPU device bytes owned by this snapshot (for prefix-pool budgeting & UMA pressure eviction).
    pub fn bytes(&self) -> u64 {
        let mut b = (self.sl_buf.len() * 2 + self.gl_buf.len() * 2 + self.spans.len() * 4) as u64;
        if let Some(s) = &self.sl_buf_u8 { b += s.len() as u64; }
        if let Some(s) = &self.sl_base_u8 { b += s.len() as u64; }
        if let Some(s) = &self.gl_buf_u8 { b += s.len() as u64; }
        if let Some(s) = &self.gl_base_u8 { b += s.len() as u64; }
        if let Some(s) = &self.sl_scale_f32 { b += (s.len() * 4) as u64; }
        if let Some(s) = &self.gl_scale_f32 { b += (s.len() * 4) as u64; }
        b.max(1)
    }
}

impl KvPool {
    /// Save a GPU-resident prefix snapshot of `lane` at its current `pos[lane]` via async D2D (~2-5 ms instead of 6 s!).
    pub fn save_snapshot(&self, dev: &Arc<CudaDevice>, lane: usize) -> Result<KvSnapshot> {
        ensure!(lane < self.max_lanes);
        let pos = self.pos[lane];
        let sl_slots = pos.min(self.sliding_cap);
        let st = G4Kernels::global(dev)?.stream.get();
        let spans = dev.alloc_zeros::<u32>(pos.max(1))?;

        if self.kv_mode != G4KvMode::Bf16 {
            let is_fp8 = self.kv_mode == G4KvMode::Fp8;
            let sl_hb = if is_fp8 { self.sl_kv_dim } else { (self.sl_kv_dim * 3) / 2 };
            let gl_hb = if is_fp8 { self.gl_kv_dim } else { (self.gl_kv_dim * 3) / 2 };
            let sl_used = sl_slots * sl_hb;
            let gl_used = pos * gl_hb;
            let sl_heads_used = sl_slots * self.sl_nkv;
            let gl_heads_used = pos * self.gl_nkv;
            let n_sl = self.sl_k_bf12.len();
            let n_gl = self.gl_k_bf12.len();
            let sl_buf_u8 = dev.alloc_zeros::<u8>((n_sl * 2 * sl_used).max(1))?;
            let gl_buf_u8 = dev.alloc_zeros::<u8>((n_gl * 2 * gl_used).max(1))?;
            let sl_base_u8 = if is_fp8 { None } else { Some(dev.alloc_zeros::<u8>((n_sl * 2 * sl_heads_used).max(1))?) };
            let gl_base_u8 = if is_fp8 { None } else { Some(dev.alloc_zeros::<u8>((n_gl * 2 * gl_heads_used).max(1))?) };
            let sl_scale_f32 = if is_fp8 { Some(dev.alloc_zeros::<f32>((n_sl * 2 * sl_heads_used).max(1))?) } else { None };
            let gl_scale_f32 = if is_fp8 { Some(dev.alloc_zeros::<f32>((n_gl * 2 * gl_heads_used).max(1))?) } else { None };
            if sl_used > 0 {
                let sl_off_b = (lane * self.sliding_cap * sl_hb) as u64;
                let dst = dp(&sl_buf_u8);
                for i in 0..n_sl {
                    let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2) * sl_used) as u64, dp(&self.sl_k_bf12[i]) + sl_off_b, sl_used, st) };
                    ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_k_u8: {rk:?}");
                    let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2 + 1) * sl_used) as u64, dp(&self.sl_v_bf12[i]) + sl_off_b, sl_used, st) };
                    ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_v_u8: {rv:?}");
                    if is_fp8 {
                        let sl_soff = (lane * self.sliding_cap * self.sl_nkv * 4) as u64;
                        let sdst = dp(sl_scale_f32.as_ref().unwrap());
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(sdst + ((i * 2) * sl_heads_used * 4) as u64, dp(&self.sl_k_scale[i]) + sl_soff, sl_heads_used * 4, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_k_scale: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(sdst + ((i * 2 + 1) * sl_heads_used * 4) as u64, dp(&self.sl_v_scale[i]) + sl_soff, sl_heads_used * 4, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_v_scale: {bv:?}");
                    } else {
                        let sl_boff = (lane * self.sliding_cap * self.sl_nkv) as u64;
                        let bdst = dp(sl_base_u8.as_ref().unwrap());
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(bdst + ((i * 2) * sl_heads_used) as u64, dp(&self.sl_k_base[i]) + sl_boff, sl_heads_used, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_k_base: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(bdst + ((i * 2 + 1) * sl_heads_used) as u64, dp(&self.sl_v_base[i]) + sl_boff, sl_heads_used, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_v_base: {bv:?}");
                    }
                }
            }
            if gl_used > 0 {
                let gl_off_b = (lane * self.max_seq_len * gl_hb) as u64;
                let dst = dp(&gl_buf_u8);
                for i in 0..n_gl {
                    let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2) * gl_used) as u64, dp(&self.gl_k_bf12[i]) + gl_off_b, gl_used, st) };
                    ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_k_u8: {rk:?}");
                    let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2 + 1) * gl_used) as u64, dp(&self.gl_v_bf12[i]) + gl_off_b, gl_used, st) };
                    ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_v_u8: {rv:?}");
                    if is_fp8 {
                        let gl_soff = (lane * self.max_seq_len * self.gl_nkv * 4) as u64;
                        let sdst = dp(gl_scale_f32.as_ref().unwrap());
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(sdst + ((i * 2) * gl_heads_used * 4) as u64, dp(&self.gl_k_scale[i]) + gl_soff, gl_heads_used * 4, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_k_scale: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(sdst + ((i * 2 + 1) * gl_heads_used * 4) as u64, dp(&self.gl_v_scale[i]) + gl_soff, gl_heads_used * 4, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_v_scale: {bv:?}");
                    } else {
                        let gl_boff = (lane * self.max_seq_len * self.gl_nkv) as u64;
                        let bdst = dp(gl_base_u8.as_ref().unwrap());
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(bdst + ((i * 2) * gl_heads_used) as u64, dp(&self.gl_k_base[i]) + gl_boff, gl_heads_used, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_k_base: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(bdst + ((i * 2 + 1) * gl_heads_used) as u64, dp(&self.gl_v_base[i]) + gl_boff, gl_heads_used, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_v_base: {bv:?}");
                    }
                }
            }
            if pos > 0 {
                let sp_off_b = (lane * self.max_seq_len * 4) as u64;
                let rs = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&spans), dp(&self.spans) + sp_off_b, pos * 4, st) };
                ensure!(rs == sys::CUresult::CUDA_SUCCESS, "kv snap save spans: {rs:?}");
            }
            return Ok(KvSnapshot {
                pos, kv_mode: self.kv_mode, sl_used, gl_used, sl_heads_used, gl_heads_used,
                sl_buf: dev.alloc_zeros::<u16>(1)?, gl_buf: dev.alloc_zeros::<u16>(1)?,
                sl_buf_u8: Some(sl_buf_u8), sl_base_u8,
                gl_buf_u8: Some(gl_buf_u8), gl_base_u8,
                sl_scale_f32, gl_scale_f32,
                spans, dflash: None,
            });
        }

        let sl_used = sl_slots * self.sl_kv_dim;
        let sl_lane_elems = self.sliding_cap * self.sl_kv_dim;
        let sl_off_b = (lane * sl_lane_elems * 2) as u64;
        let gl_used = pos * self.gl_kv_dim;
        let gl_lane_elems = self.max_seq_len * self.gl_kv_dim;
        let gl_off_b = (lane * gl_lane_elems * 2) as u64;

        let n_sl = self.sl_k.len();
        let n_gl = self.gl_k.len();
        let sl_buf = dev.alloc_zeros::<u16>((n_sl * 2 * sl_used).max(1))?;
        let gl_buf = dev.alloc_zeros::<u16>((n_gl * 2 * gl_used).max(1))?;

        if sl_used > 0 {
            let dst = dp(&sl_buf);
            let bytes = sl_used * 2;
            for i in 0..n_sl {
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2) * bytes) as u64, dp(&self.sl_k[i]) + sl_off_b, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_k: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2 + 1) * bytes) as u64, dp(&self.sl_v[i]) + sl_off_b, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap save sl_v: {rv:?}");
            }
        }
        if gl_used > 0 {
            let dst = dp(&gl_buf);
            let bytes = gl_used * 2;
            for i in 0..n_gl {
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2) * bytes) as u64, dp(&self.gl_k[i]) + gl_off_b, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_k: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dst + ((i * 2 + 1) * bytes) as u64, dp(&self.gl_v[i]) + gl_off_b, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap save gl_v: {rv:?}");
            }
        }
        if pos > 0 {
            let sp_off_b = (lane * self.max_seq_len * 4) as u64;
            let rs = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&spans), dp(&self.spans) + sp_off_b, pos * 4, st) };
            ensure!(rs == sys::CUresult::CUDA_SUCCESS, "kv snap save spans: {rs:?}");
        }
        Ok(KvSnapshot {
            pos, kv_mode: G4KvMode::Bf16, sl_used, gl_used, sl_heads_used: 0, gl_heads_used: 0,
            sl_buf, gl_buf, sl_buf_u8: None, sl_base_u8: None, gl_buf_u8: None, gl_base_u8: None,
            sl_scale_f32: None, gl_scale_f32: None,
            spans, dflash: None,
        })
    }

    /// Restore a saved GPU-resident prefix snapshot into `lane` via async D2D (~2-5 ms; zero prefill recompute!).
    pub fn restore_snapshot(&mut self, dev: &Arc<CudaDevice>, lane: usize, snap: &KvSnapshot) -> Result<()> {
        ensure!(lane < self.max_lanes && snap.pos <= self.max_seq_len);
        let st = G4Kernels::global(dev)?.stream.get();
        if self.kv_mode != G4KvMode::Bf16 {
            let is_fp8 = self.kv_mode == G4KvMode::Fp8;
            let sl_hb = if is_fp8 { self.sl_kv_dim } else { (self.sl_kv_dim * 3) / 2 };
            let gl_hb = if is_fp8 { self.gl_kv_dim } else { (self.gl_kv_dim * 3) / 2 };
            if snap.sl_used > 0 {
                let sl_off_b = (lane * self.sliding_cap * sl_hb) as u64;
                let src = dp(snap.sl_buf_u8.as_ref().expect("snap sl_buf_u8"));
                for i in 0..self.sl_k_bf12.len() {
                    let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_k_bf12[i]) + sl_off_b, src + ((i * 2) * snap.sl_used) as u64, snap.sl_used, st) };
                    ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_k_u8: {rk:?}");
                    let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_v_bf12[i]) + sl_off_b, src + ((i * 2 + 1) * snap.sl_used) as u64, snap.sl_used, st) };
                    ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_v_u8: {rv:?}");
                    if is_fp8 {
                        let sl_soff = (lane * self.sliding_cap * self.sl_nkv * 4) as u64;
                        let ssrc = dp(snap.sl_scale_f32.as_ref().expect("snap sl_scale_f32"));
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_k_scale[i]) + sl_soff, ssrc + ((i * 2) * snap.sl_heads_used * 4) as u64, snap.sl_heads_used * 4, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_k_scale: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_v_scale[i]) + sl_soff, ssrc + ((i * 2 + 1) * snap.sl_heads_used * 4) as u64, snap.sl_heads_used * 4, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_v_scale: {bv:?}");
                    } else {
                        let sl_boff = (lane * self.sliding_cap * self.sl_nkv) as u64;
                        let bsrc = dp(snap.sl_base_u8.as_ref().expect("snap sl_base_u8"));
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_k_base[i]) + sl_boff, bsrc + ((i * 2) * snap.sl_heads_used) as u64, snap.sl_heads_used, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_k_base: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_v_base[i]) + sl_boff, bsrc + ((i * 2 + 1) * snap.sl_heads_used) as u64, snap.sl_heads_used, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_v_base: {bv:?}");
                    }
                }
            }
            if snap.gl_used > 0 {
                let gl_off_b = (lane * self.max_seq_len * gl_hb) as u64;
                let src = dp(snap.gl_buf_u8.as_ref().expect("snap gl_buf_u8"));
                for i in 0..self.gl_k_bf12.len() {
                    let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_k_bf12[i]) + gl_off_b, src + ((i * 2) * snap.gl_used) as u64, snap.gl_used, st) };
                    ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_k_u8: {rk:?}");
                    let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_v_bf12[i]) + gl_off_b, src + ((i * 2 + 1) * snap.gl_used) as u64, snap.gl_used, st) };
                    ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_v_u8: {rv:?}");
                    if is_fp8 {
                        let gl_soff = (lane * self.max_seq_len * self.gl_nkv * 4) as u64;
                        let ssrc = dp(snap.gl_scale_f32.as_ref().expect("snap gl_scale_f32"));
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_k_scale[i]) + gl_soff, ssrc + ((i * 2) * snap.gl_heads_used * 4) as u64, snap.gl_heads_used * 4, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_k_scale: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_v_scale[i]) + gl_soff, ssrc + ((i * 2 + 1) * snap.gl_heads_used * 4) as u64, snap.gl_heads_used * 4, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_v_scale: {bv:?}");
                    } else {
                        let gl_boff = (lane * self.max_seq_len * self.gl_nkv) as u64;
                        let bsrc = dp(snap.gl_base_u8.as_ref().expect("snap gl_base_u8"));
                        let bk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_k_base[i]) + gl_boff, bsrc + ((i * 2) * snap.gl_heads_used) as u64, snap.gl_heads_used, st) };
                        ensure!(bk == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_k_base: {bk:?}");
                        let bv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_v_base[i]) + gl_boff, bsrc + ((i * 2 + 1) * snap.gl_heads_used) as u64, snap.gl_heads_used, st) };
                        ensure!(bv == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_v_base: {bv:?}");
                    }
                }
            }
            if snap.pos > 0 {
                let sp_off_b = (lane * self.max_seq_len * 4) as u64;
                let rs = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.spans) + sp_off_b, dp(&snap.spans), snap.pos * 4, st) };
                ensure!(rs == sys::CUresult::CUDA_SUCCESS, "kv snap restore spans: {rs:?}");
            }
            self.pos[lane] = snap.pos;
            return Ok(());
        }
        let sl_lane_elems = self.sliding_cap * self.sl_kv_dim;
        let sl_off_b = (lane * sl_lane_elems * 2) as u64;
        let gl_lane_elems = self.max_seq_len * self.gl_kv_dim;
        let gl_off_b = (lane * gl_lane_elems * 2) as u64;

        if snap.sl_used > 0 {
            let src = dp(&snap.sl_buf);
            let bytes = snap.sl_used * 2;
            for i in 0..self.sl_k.len() {
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_k[i]) + sl_off_b, src + ((i * 2) * bytes) as u64, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_k: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.sl_v[i]) + sl_off_b, src + ((i * 2 + 1) * bytes) as u64, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap restore sl_v: {rv:?}");
            }
        }
        if snap.gl_used > 0 {
            let src = dp(&snap.gl_buf);
            let bytes = snap.gl_used * 2;
            for i in 0..self.gl_k.len() {
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_k[i]) + gl_off_b, src + ((i * 2) * bytes) as u64, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_k: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.gl_v[i]) + gl_off_b, src + ((i * 2 + 1) * bytes) as u64, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "kv snap restore gl_v: {rv:?}");
            }
        }
        if snap.pos > 0 {
            let sp_off_b = (lane * self.max_seq_len * 4) as u64;
            let rs = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.spans) + sp_off_b, dp(&snap.spans), snap.pos * 4, st) };
            ensure!(rs == sys::CUresult::CUDA_SUCCESS, "kv snap restore spans: {rs:?}");
        }
        self.pos[lane] = snap.pos;
        Ok(())
    }
}

/// Maximum global split-KV partitions (`48` saturates all 48 GB10 SMs across TP1/2/3/4/6/8!).
pub const MAX_GL_SPLITS: usize = 48;

const G4_PIN_SLOTS: usize = 4;
const G4_PIN_MAX_ROWS: usize = 2048;
const G4_PIN_OFF_IDS: usize = 0;
const G4_PIN_OFF_POS: usize = G4_PIN_OFF_IDS + G4_PIN_MAX_ROWS * 4;
const G4_PIN_OFF_LANE: usize = G4_PIN_OFF_POS + G4_PIN_MAX_ROWS * 4;
const G4_PIN_OFF_SPANS: usize = G4_PIN_OFF_LANE + G4_PIN_MAX_ROWS * 4;
const G4_PIN_OFF_SRC_IDX: usize = G4_PIN_OFF_SPANS + G4_PIN_MAX_ROWS * 4;
const G4_PIN_OFF_OUT_IDX: usize = G4_PIN_OFF_SRC_IDX + G4_PIN_MAX_ROWS * 4;
const G4_PIN_OFF_LANE_LEN: usize = G4_PIN_OFF_OUT_IDX + 32 * 4;
const G4_PIN_SLOT_BYTES: usize = 49_152; // 48 KiB per ring slot (aligned to 4 KiB)
const G4_PIN_FIXED_BASE: usize = G4_PIN_SLOTS * G4_PIN_SLOT_BYTES;
const G4_PIN_OFF_ST: usize = G4_PIN_FIXED_BASE;
const G4_PIN_OFF_STP: usize = G4_PIN_OFF_ST + 32 * 4;
const G4_PIN_OFF_STK: usize = G4_PIN_OFF_STP + 32 * 4;
const G4_PIN_OFF_SSEEDS: usize = G4_PIN_OFF_STK + 32 * 4;
const G4_PIN_OFF_SOUT: usize = G4_PIN_OFF_SSEEDS + 32 * 8;
const G4_PIN_OFF_DLO: usize = G4_PIN_OFF_SOUT + 32 * 4;
const G4_PIN_OFF_DLEN: usize = G4_PIN_OFF_DLO + 16 * 4;
const G4_PIN_OFF_SMP: usize = G4_PIN_OFF_DLEN + 16 * 4;
const G4_PIN_TOTAL_BYTES: usize = G4_PIN_FIXED_BASE + 4096;

/// Pinned-memory staging ring + zero-spin `CUevent` prefill pacer (`host_wait::event_wait`),
/// mirroring `ling32::model::PrefillPacer`:
/// - Eliminates pageable H2D / sync `htod_sync_copy_into` stalls and CUDA driver spin on 64K–256K prefills.
/// - Records `ev_mid` halfway through prefill (layer `L/2`) and waits via `host_wait::event_wait`
///   before uploading the next chunk so GPU queue depth stays bounded at <= 1.5 chunks (zero thermal runaway!).
pub struct G4PrefillPacer {
    dev: Arc<CudaDevice>,
    ev_mid: sys::CUevent,
    ev_done: sys::CUevent,
    ev_armed: bool,
    pin_ptr: *mut u8,
    slot: usize,
}
unsafe impl Send for G4PrefillPacer {}

impl G4PrefillPacer {
    pub fn new(dev: &Arc<CudaDevice>) -> Result<Self> {
        dev.bind_to_thread().map_err(|e| anyhow!("G4PrefillPacer bind: {e}"))?;
        let mut ev_mid: sys::CUevent = std::ptr::null_mut();
        let r0 = unsafe { sys::cuEventCreate(&mut ev_mid, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS && !ev_mid.is_null(), "G4PrefillPacer cuEventCreate(ev_mid): {r0:?}");
        let mut ev_done: sys::CUevent = std::ptr::null_mut();
        let r1 = unsafe { sys::cuEventCreate(&mut ev_done, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        if r1 != sys::CUresult::CUDA_SUCCESS || ev_done.is_null() {
            unsafe { let _ = sys::cuEventDestroy_v2(ev_mid); }
            anyhow::bail!("G4PrefillPacer cuEventCreate(ev_done): {r1:?}");
        }
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let r2 = unsafe { sys::cuMemHostAlloc(&mut raw, G4_PIN_TOTAL_BYTES, 0) };
        if r2 != sys::CUresult::CUDA_SUCCESS || raw.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(ev_mid);
                let _ = sys::cuEventDestroy_v2(ev_done);
            }
            anyhow::bail!("G4PrefillPacer cuMemHostAlloc({G4_PIN_TOTAL_BYTES} B): {r2:?}");
        }
        Ok(Self {
            dev: dev.clone(),
            ev_mid,
            ev_done,
            ev_armed: false,
            pin_ptr: raw as *mut u8,
            slot: 0,
        })
    }

    #[inline]
    pub fn next_slot(&mut self) -> usize {
        let s = self.slot;
        self.slot = (self.slot + 1) % G4_PIN_SLOTS;
        s
    }

    #[inline]
    fn slot_base(&self, slot: usize) -> *mut u8 {
        unsafe { self.pin_ptr.add((slot % G4_PIN_SLOTS) * G4_PIN_SLOT_BYTES) }
    }

    #[inline]
    pub fn ev_mid(&self) -> sys::CUevent { self.ev_mid }

    #[inline]
    pub fn arm_mid(&mut self) { self.ev_armed = true; }

    pub fn wait_mid(&mut self) -> Result<()> {
        if !self.ev_armed { return Ok(()); }
        self.ev_armed = false;
        self.dev.bind_to_thread().map_err(|e| anyhow!("G4PrefillPacer bind: {e}"))?;
        crate::host_wait::event_wait(self.ev_mid).map_err(|e| anyhow!("G4PrefillPacer event_wait: {e}"))
    }

    unsafe fn copy_and_upload<T: Copy>(&self, k: &G4Kernels, dst_pin: *mut T, src: &[T], dst_dev: u64) -> Result<()> {
        if src.is_empty() { return Ok(()); }
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst_pin, src.len());
        k.htod_async_raw(dst_pin as *const std::ffi::c_void, dst_dev, std::mem::size_of_val(src))
    }

    pub fn upload_tok_ids(&self, k: &G4Kernels, slot: usize, src: &[u32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= G4_PIN_MAX_ROWS, "g4 pacer tok_ids len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_IDS) as *mut u32, src, dst_dev) }
    }

    pub fn upload_row_pos(&self, k: &G4Kernels, slot: usize, src: &[i32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= G4_PIN_MAX_ROWS, "g4 pacer row_pos len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_POS) as *mut i32, src, dst_dev) }
    }

    pub fn upload_row_lane(&self, k: &G4Kernels, slot: usize, src: &[i32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= G4_PIN_MAX_ROWS, "g4 pacer row_lane len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_LANE) as *mut i32, src, dst_dev) }
    }

    pub fn upload_spans(&self, k: &G4Kernels, slot: usize, src: &[u32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= G4_PIN_MAX_ROWS, "g4 pacer spans len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_SPANS) as *mut u32, src, dst_dev) }
    }

    pub fn upload_src_row_idx(&self, k: &G4Kernels, slot: usize, src: &[i32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= G4_PIN_MAX_ROWS, "g4 pacer src_row_idx len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_SRC_IDX) as *mut i32, src, dst_dev) }
    }

    pub fn upload_out_row_idx(&self, k: &G4Kernels, slot: usize, src: &[i32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= 32, "g4 pacer out_row_idx len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_OUT_IDX) as *mut i32, src, dst_dev) }
    }

    pub fn upload_lane_len(&self, k: &G4Kernels, slot: usize, src: &[i32], dst_dev: u64) -> Result<()> {
        ensure!(src.len() <= 16, "g4 pacer lane_len len {}", src.len());
        unsafe { self.copy_and_upload(k, self.slot_base(slot).add(G4_PIN_OFF_LANE_LEN) as *mut i32, src, dst_dev) }
    }

    pub fn upload_dflash_ctx(&self, k: &G4Kernels, lo: &[i32], len: &[i32], d_lo: u64, d_len: u64) -> Result<()> {
        ensure!(lo.len() <= 16 && len.len() <= 16);
        unsafe {
            self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_DLO) as *mut i32, lo, d_lo)?;
            self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_DLEN) as *mut i32, len, d_len)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_sample_params(
        &self,
        k: &G4Kernels,
        temps: &[f32],
        seeds: &[u64],
        top_ps: Option<&[f32]>,
        min_ps: Option<&[f32]>,
        top_ks: Option<&[i32]>,
        d_t: u64,
        d_seeds: u64,
        d_tp: u64,
        d_mp: u64,
        d_tk: u64,
    ) -> Result<()> {
        ensure!(temps.len() <= 32 && seeds.len() == temps.len());
        unsafe {
            self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_ST) as *mut f32, temps, d_t)?;
            self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_SSEEDS) as *mut u64, seeds, d_seeds)?;
            if let Some(tp) = top_ps {
                self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_STP) as *mut f32, tp, d_tp)?;
            }
            if let Some(mp) = min_ps {
                self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_SMP) as *mut f32, mp, d_mp)?;
            }
            if let Some(tk) = top_ks {
                self.copy_and_upload(k, self.pin_ptr.add(G4_PIN_OFF_STK) as *mut i32, tk, d_tk)?;
            }
        }
        Ok(())
    }

    /// Enqueue pinned async D2H of `rows <= 32` sampled u32 token IDs and wait with zero CPU spin.
    pub fn read_sample_out(&self, k: &G4Kernels, d_out: u64, rows: usize) -> Result<Vec<u32>> {
        ensure!(rows <= 32);
        let p = unsafe { self.pin_ptr.add(G4_PIN_OFF_SOUT) as *mut u32 };
        k.dtoh_async_raw(d_out, p as *mut std::ffi::c_void, rows * 4)?;
        k.record_event(self.ev_done)?;
        self.dev.bind_to_thread().map_err(|e| anyhow!("G4PrefillPacer bind: {e}"))?;
        crate::host_wait::event_wait(self.ev_done).map_err(|e| anyhow!("G4PrefillPacer ev_done wait: {e}"))?;
        let mut out = vec![0u32; rows];
        unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), rows); }
        Ok(out)
    }
}

impl Drop for G4PrefillPacer {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            if !self.pin_ptr.is_null() { let _ = sys::cuMemFreeHost(self.pin_ptr as *mut std::ffi::c_void); }
            if !self.ev_mid.is_null() { let _ = sys::cuEventDestroy_v2(self.ev_mid); }
            if !self.ev_done.is_null() { let _ = sys::cuEventDestroy_v2(self.ev_done); }
        }
    }
}

/// True iff every Tensor-Core global decode CTA tile (`br_t` query rows per tile) belongs to a single
/// lane — enabling Blackwell TC `g4_attn_dec_tc_*_hd512` on BOTH solo verify AND aligned multi-lane
/// batched DFlash (`2x16`, `4x8`, `8x4` at TP1/2/4)!
pub fn segs_aligned_to_tc_tiles(segs: &[(usize, &[u32])], br_t: usize) -> bool {
    if segs.len() <= 1 { return true; }
    if br_t == 0 { return false; }
    let mut row = 0usize;
    let mut tile_lane: [Option<usize>; 32] = [None; 32];
    for &(lane, toks) in segs {
        for _ in 0..toks.len() {
            let t = row / br_t;
            if t >= tile_lane.len() { return false; }
            if let Some(prev) = tile_lane[t] {
                if prev != lane { return false; }
            } else {
                tile_lane[t] = Some(lane);
            }
            row += 1;
        }
    }
    true
}

/// Largest sliding-window Tensor-Core decode tile width `tile_rows ∈ 2..=max_br_t` such that every
/// `tile_rows`-wide CTA tile stays strictly within a single lane (`0` if unaligned or `rows < 2`).
pub fn sliding_tc_tile_rows(segs: &[(usize, &[u32])], max_br_t: usize) -> usize {
    let rows: usize = segs.iter().map(|s| s.1.len()).sum();
    if rows < 2 || max_br_t < 2 {
        return 0;
    }
    let cap = max_br_t.min(rows);
    for tr in (2..=cap).rev() {
        if segs_aligned_to_tc_tiles(segs, tr) {
            return tr;
        }
    }
    0
}

/// Optimal global TC split-KV partition count targeting 1 exact full wave on 48 GB10 SMs (zero tail wave!).
#[inline]
pub fn global_tc_splits(rows: usize, br_t: usize, nkv: usize) -> usize {
    let base_ctas = rows.div_ceil(br_t.max(1)) * nkv.max(1);
    48usize.div_ceil(base_ctas.max(1)).clamp(4, MAX_GL_SPLITS)
}

/// CUDA Graph cache for decode/verify calls (`1..=32` rows, keyed by
/// `(rows, taps_active, tc_global_mode, tc_sliding_tile)`).
/// Every address inside `G4Work` and `KvPool` is persistent across rounds, so one captured graph
/// replays at any context length and across any lane subset (including Velo-Fabric PDL collectives!).
#[derive(Default)]
pub struct G4Graphs {
    map: crate::cuda_graph::GraphCache<(usize, bool, u8, usize)>,
    seen: std::collections::HashSet<(usize, bool, u8, usize)>,
    pub captures: u64,
    pub replays: u64,
    pub failed: Option<String>,
}
unsafe impl Send for G4Graphs {}

/// MoE scratch buffers (allocated ONLY for `enable_moe_block == true`; zero overhead on 31B dense!).
pub struct G4MoeWork {
    pub e_in: CudaSlice<u16>,
    pub topk_ids: CudaSlice<i32>,
    pub topk_w: CudaSlice<f32>,
    pub ecnt: CudaSlice<i32>,
    pub poff: CudaSlice<i32>,
    pub ecur: CudaSlice<i32>,
    pub pair_tok: CudaSlice<i32>,
    pub tok_k_slot: CudaSlice<i32>,
    pub grp_el: CudaSlice<i32>,
    pub grp_lg: CudaSlice<i32>,
    pub tmap_e: CudaSlice<i32>,
    pub tmap_bn: CudaSlice<i32>,
    pub total_grps: CudaSlice<i32>,
    pub total_tiles: CudaSlice<i32>,
    pub bp: CudaSlice<u32>,
    pub sfb: CudaSlice<u32>,
    pub gu_buf: CudaSlice<u8>,
    pub dn_out: CudaSlice<f32>,
}

/// Reusable activation / GEMM scratch workspace for one worker.
pub struct G4Work {
    pub max_rows: usize,
    pub hidden: CudaSlice<f32>,
    pub out_hidden: CudaSlice<f32>,
    pub normed: CudaSlice<u16>,
    pub q_buf: CudaSlice<f32>,
    pub k_buf: CudaSlice<f32>,
    pub v_buf: CudaSlice<f32>,
    pub attn_out: CudaSlice<f32>,
    pub sub_out: CudaSlice<f32>,
    pub gate_buf: CudaSlice<f32>,
    pub up_buf: CudaSlice<f32>,
    pub act_bf16: CudaSlice<u16>,
    pub logits: CudaSlice<f32>,
    pub part_o: CudaSlice<f32>,
    pub part_lse: CudaSlice<f32>,
    pub exl3_scratch: CudaSlice<u8>,
    pub row_pos: CudaSlice<i32>,
    pub row_lane: CudaSlice<i32>,
    pub out_row_idx: CudaSlice<i32>,
    pub lane_len: CudaSlice<i32>,
    pub tok_ids: CudaSlice<u32>,
    pub sample_t: CudaSlice<f32>,
    pub sample_top_p: CudaSlice<f32>,
    pub sample_min_p: CudaSlice<f32>,
    pub sample_top_k: CudaSlice<i32>,
    pub sample_seeds: CudaSlice<u64>,
    pub sample_rec: CudaSlice<f32>,
    pub sample_out: CudaSlice<u32>,
    /// True after `apply_penalties_sparse` already softcapped + penalized `ws.logits` for the pending `sample()`.
    pub pen_applied: bool,
    /// Pre-allocated producer-rotation fp16 buffers for fused `g4_normrot` & `g4_geglu_rot` (`rows <= 32`).
    pub xh_q: CudaSlice<u16>,
    pub xh_k: CudaSlice<u16>,
    pub xh_v: CudaSlice<u16>,
    pub xh_down: CudaSlice<u16>,
    /// MoE scratch workspace (`None` on dense 31B).
    pub moe: Option<G4MoeWork>,
    /// Captured decode/verify CUDA graphs.
    pub graphs: G4Graphs,
    /// Pinned-memory staging ring + layer-30 half-chunk `ev_mid` prefill pacer.
    pub pacer: G4PrefillPacer,
}

/// Complete GPU-resident Gemma 4 model on one rank (TP1 or Velo-Fabric TP2/3/4/6/8).
pub struct G4Model {
    pub dev: Arc<CudaDevice>,
    pub k: &'static G4Kernels,
    pub cfg: Gemma4Config,
    pub rank: Rank,
    pub embed_tokens: CudaSlice<u16>,
    pub layers: Vec<G4Layer>,
    pub final_norm: CudaSlice<u16>,
    pub lm_head: G4Linear,
    pub sl_inv_freq: CudaSlice<f32>,
    pub gl_inv_freq: CudaSlice<f32>,
    pub sl_q_to_kvh: CudaSlice<i32>,
    pub gl_q_to_kvh: CudaSlice<i32>,
    pub tp: Option<TpRank>,
    /// KV cache storage format (`--kv-cache bf16|bf12|fp8`: BF16 default, lossless BF12 -24.9%, or FP8 E4M3 -49.6%).
    pub kv_mode: G4KvMode,
}

fn load_bf16_u16(dev: &Arc<CudaDevice>, pack: &Gemma4Pack, name: &str) -> Result<CudaSlice<u16>> {
    let t = pack.tensor(name)?;
    let u16s = pack.read_u16(t)?;
    Ok(dev.htod_sync_copy(&u16s)?)
}

fn q_to_kvh_table(hs: HeadSlice) -> Vec<i32> {
    (0..hs.nq).map(|lq| hs.local_kv_for_q(lq) as i32).collect()
}

impl G4Model {
    pub fn load_rank(dir: &Path, dev: &Arc<CudaDevice>, rank_opt: Option<Rank>) -> Result<Self> {
        let pack = Gemma4Pack::open(dir)?;
        let cfg = pack.cfg.clone();
        let t = &cfg.text;
        let rank = match rank_opt {
            Some(r) => r,
            None => Rank::solo(t)?,
        };
        let k = G4Kernels::global(dev)?;
        k.bind_ctx()?;
        // Pre-initialize Stream-K dense decode counters BEFORE any CUDA Graph capture!
        dd::geometry()?;

        if let Ok(Some(st)) = stage::try_load(dev, dir, &cfg, &rank) {
            let sl_inv_freq = dev.htod_sync_copy(&build_inv_freq(t.head_dim, t.sliding_rope))?;
            let gl_inv_freq = dev.htod_sync_copy(&build_inv_freq(t.global_head_dim, t.full_rope))?;
            let sl_q_to_kvh = dev.htod_sync_copy(&q_to_kvh_table(rank.sliding))?;
            let gl_q_to_kvh = dev.htod_sync_copy(&q_to_kvh_table(rank.global))?;
            return Ok(Self {
                dev: dev.clone(),
                k,
                cfg,
                rank,
                embed_tokens: st.embed_tokens,
                layers: st.layers,
                final_norm: st.final_norm,
                lm_head: st.lm_head,
                sl_inv_freq,
                gl_inv_freq,
                sl_q_to_kvh,
                gl_q_to_kvh,
                tp: None,
                kv_mode: G4KvMode::Bf16,
            });
        }

        // Progress reporting (matches dsv41 / exl3_serve boot_report::Progress UX)
        let total_bytes: u64 = pack
            .tensors
            .iter()
            .filter(|(n, _)| !n.contains("vision_tower") && !n.contains("embed_vision"))
            .map(|(_, t)| t.byte_len)
            .sum::<u64>()
            / (rank.world as u64).max(1);
        let prog = crate::boot_report::Progress::new(
            format!("loading Gemma 4 weights (rank {}/{})", rank.rank, rank.world),
            total_bytes.max(1),
            crate::boot_report::Unit::Bytes,
        );

        let emb_name = format!("{}.weight", pack.embed_prefix()?);
        let emb_bytes = pack.tensor(&emb_name)?.byte_len;
        let embed_tokens = load_bf16_u16(dev, &pack, &emb_name)?;
        prog.add(emb_bytes);
        let final_norm = load_bf16_u16(dev, &pack, pack.final_norm_name())?;

        let lm_ref = pack.lm_head()?;
        let lm_shard = if rank.is_solo() {
            Shard::Whole
        } else {
            Shard::Out(rank.v0 as u64..(rank.v0 + rank.vn) as u64)
        };
        let lm_head = G4Linear::load(dev, &pack, &lm_ref, lm_shard)?;
        prog.add(lm_head.bytes);

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let lp = pack.layer_prefix(l);
            let lt = t.layer_type(l);
            let hs = rank.heads_for(lt);
            let q_shard = if rank.is_solo() { Shard::Whole } else { Shard::Out(hs.q_col_start() as u64..(hs.q_col_start() + hs.q_dim()) as u64) };
            let kv_shard = if rank.is_solo() { Shard::Whole } else { Shard::Out(hs.kv_col_start() as u64..(hs.kv_col_start() + hs.kv_dim()) as u64) };
            let o_shard = if rank.is_solo() { Shard::Whole } else { Shard::In(hs.q_col_start() as u64..(hs.q_col_start() + hs.q_dim()) as u64) };
            let gu_shard = if rank.is_solo() { Shard::Whole } else { Shard::Out(rank.c0 as u64..rank.c1 as u64) };
            let dn_shard = if rank.is_solo() { Shard::Whole } else { Shard::In(rank.c0 as u64..rank.c1 as u64) };

            let scalar_vec = pack.read_f32(&format!("{lp}.layer_scalar"))?;
            let layer_scalar = scalar_vec.first().copied().unwrap_or(1.0);
            let wv = if t.layer_has_v_proj(l) {
                Some(G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.self_attn.v_proj"))?, kv_shard.clone())?)
            } else {
                None
            };
            let wq = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.self_attn.q_proj"))?, q_shard)?;
            let wk = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.self_attn.k_proj"))?, kv_shard)?;
            let wo = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.self_attn.o_proj"))?, o_shard)?;
            let w_gate = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.mlp.gate_proj"))?, gu_shard.clone())?;
            let w_up = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.mlp.up_proj"))?, gu_shard)?;
            let w_down = G4Linear::load(dev, &pack, &pack.linear(&format!("{lp}.mlp.down_proj"))?, dn_shard)?;
            let moe = if t.enable_moe_block {
                Some(G4MoeBlock::load(dev, &pack, &lp, &rank, t.hidden_size, t.moe_intermediate_size)?)
            } else {
                None
            };
            let layer_bytes: u64 = [&wq, &wk, &wo, &w_gate, &w_up, &w_down]
                .iter()
                .map(|g| g.bytes)
                .sum::<u64>()
                + wv.as_ref().map_or(0, |g| g.bytes)
                + moe.as_ref().map_or(0, |m| m.bytes);
            prog.add(layer_bytes);
            layers.push(G4Layer {
                layer_type: lt,
                pool_idx: t.kv_pool_index(l),
                layer_scalar,
                input_norm: load_bf16_u16(dev, &pack, &format!("{lp}.input_layernorm.weight"))?,
                post_attn_norm: load_bf16_u16(dev, &pack, &format!("{lp}.post_attention_layernorm.weight"))?,
                pre_ffn_norm: load_bf16_u16(dev, &pack, &format!("{lp}.pre_feedforward_layernorm.weight"))?,
                post_ffn_norm: load_bf16_u16(dev, &pack, &format!("{lp}.post_feedforward_layernorm.weight"))?,
                q_norm: load_bf16_u16(dev, &pack, &format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16_u16(dev, &pack, &format!("{lp}.self_attn.k_norm.weight"))?,
                wq,
                wk,
                wv,
                wo,
                w_gate,
                w_up,
                w_down,
                moe,
            });
        }
        prog.finish();
        if !(cfg.vision.is_some()
            && rank.rank == 0
            && pack.has("model.vision_tower.patch_embedder.position_embedding_table"))
        {
            pack.evict_page_cache();
        }

        let sl_inv_freq = dev.htod_sync_copy(&build_inv_freq(t.head_dim, t.sliding_rope))?;
        let gl_inv_freq = dev.htod_sync_copy(&build_inv_freq(t.global_head_dim, t.full_rope))?;
        let sl_q_to_kvh = dev.htod_sync_copy(&q_to_kvh_table(rank.sliding))?;
        let gl_q_to_kvh = dev.htod_sync_copy(&q_to_kvh_table(rank.global))?;

        let _ = stage::try_save(dev, dir, &cfg, &rank, &embed_tokens, &final_norm, &lm_head, &layers);

        Ok(Self {
            dev: dev.clone(),
            k,
            cfg,
            rank,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            sl_inv_freq,
            gl_inv_freq,
            sl_q_to_kvh,
            gl_q_to_kvh,
            tp: None,
            kv_mode: G4KvMode::Bf16,
        })
    }

    /// Maximum prefill chunk size (2048 across ALL topologies to saturate Blackwell OMMA Tensor Cores & L2!).
    #[inline]
    pub fn prefill_max_rows(&self) -> usize {
        2048
    }

    /// Exact KV pool bytes (sliding ring + global linear + vision spans) on this rank.
    pub fn kv_pool_bytes(&self, max_lanes: usize, max_seq_len: usize) -> u64 {
        let t = &self.cfg.text;
        let sl_cap = t.sliding_window + self.prefill_max_rows();
        let (sl_row_b, gl_row_b) = match self.kv_mode {
            G4KvMode::Bf16 => ((self.rank.sliding.kv_dim() * 2) as u64, (self.rank.global.kv_dim() * 2) as u64),
            G4KvMode::Bf12 => (
                ((self.rank.sliding.kv_dim() * 3) / 2 + self.rank.sliding.nkv) as u64,
                ((self.rank.global.kv_dim() * 3) / 2 + self.rank.global.nkv) as u64,
            ),
            G4KvMode::Fp8 => (
                (self.rank.sliding.kv_dim() + self.rank.sliding.nkv * 4) as u64,
                (self.rank.global.kv_dim() + self.rank.global.nkv * 4) as u64,
            ),
        };
        let sl = (t.num_sliding_layers() as u64) * 2 * (max_lanes as u64) * (sl_cap as u64) * sl_row_b;
        let gl = (t.num_full_layers() as u64) * 2 * (max_lanes as u64) * (max_seq_len as u64) * gl_row_b;
        let sp = (max_lanes as u64) * (max_seq_len as u64) * 4;
        sl + gl + sp
    }

    /// Query live free GPU memory and fit `(lanes, max_seq_len)` safely without OOMing unified RAM.
    pub fn fit_kv_budget(&self, asked_lanes: usize, asked_ctx: usize) -> (usize, usize, Option<String>) {
        let _ = self.k.bind_ctx();
        let (mut free_b, mut total_b) = (0usize, 0usize);
        let ok = unsafe { sys::cuMemGetInfo_v2(&mut free_b, &mut total_b) } == sys::CUresult::CUDA_SUCCESS;
        let avail_b = if ok { (free_b as u64).max(proc_mem_available_bytes()) } else { proc_mem_available_bytes() };
        if avail_b == 0 {
            return (asked_lanes, asked_ctx, None);
        }
        // Leave headroom for activation workspace, CUDA graphs, and OS page cache
        let reserve: u64 = if self.rank.is_solo() { 14 << 30 } else { 10 << 30 };
        let budget = avail_b.saturating_sub(reserve);
        let need = self.kv_pool_bytes(asked_lanes, asked_ctx);
        if need <= budget {
            return (asked_lanes, asked_ctx, None);
        }
        let t = &self.cfg.text;
        let sl_cap = t.sliding_window + self.prefill_max_rows();
        let (sl_row_b, gl_row_b) = match self.kv_mode {
            G4KvMode::Bf16 => ((self.rank.sliding.kv_dim() * 2) as u64, (self.rank.global.kv_dim() * 2) as u64),
            G4KvMode::Bf12 => (
                ((self.rank.sliding.kv_dim() * 3) / 2 + self.rank.sliding.nkv) as u64,
                ((self.rank.global.kv_dim() * 3) / 2 + self.rank.global.nkv) as u64,
            ),
            G4KvMode::Fp8 => (
                (self.rank.sliding.kv_dim() + self.rank.sliding.nkv * 4) as u64,
                (self.rank.global.kv_dim() + self.rank.global.nkv * 4) as u64,
            ),
        };
        let sl_per_lane = (t.num_sliding_layers() as u64) * 2 * (sl_cap as u64) * sl_row_b;
        let gl_per_tok = (t.num_full_layers() as u64) * 2 * gl_row_b + 4;
        let mut lanes = asked_lanes;
        while lanes > 1 && (lanes as u64) * (sl_per_lane + 4096 * gl_per_tok) > budget {
            lanes -= 1;
        }
        let rem = budget.saturating_sub((lanes as u64) * sl_per_lane);
        let max_ctx = ((rem / ((lanes as u64) * gl_per_tok.max(1))) as usize / 1024) * 1024;
        let ctx = max_ctx.clamp(4096, asked_ctx);
        let notice = format!(
            "KV budget fit: requested {} lanes × {} ctx ({:.1} GiB) > {:.1} GiB free KV budget → serving {} lanes × {} ctx ({:.1} GiB; pass --max-batch 1 for deeper context on TP={})",
            asked_lanes, asked_ctx, need as f64 / (1u64 << 30) as f64,
            budget as f64 / (1u64 << 30) as f64,
            lanes, ctx, self.kv_pool_bytes(lanes, ctx) as f64 / (1u64 << 30) as f64,
            self.rank.world,
        );
        (lanes, ctx, Some(notice))
    }

    /// Allocate a contiguous multi-lane dual-pool KV cache for `max_lanes` concurrent requests.
    pub fn new_kv_pool(&self, max_lanes: usize, max_seq_len: usize) -> Result<KvPool> {
        self.k.bind_ctx()?;
        let t = &self.cfg.text;
        let n_sl = t.num_sliding_layers();
        let n_gl = t.num_full_layers();
        let sl_kv_dim = self.rank.sliding.kv_dim();
        let gl_kv_dim = self.rank.global.kv_dim();
        let sl_nkv = self.rank.sliding.nkv;
        let gl_nkv = self.rank.global.nkv;
        let sliding_cap = t.sliding_window + self.prefill_max_rows();
        let total_kv_bytes = self.kv_pool_bytes(max_lanes, max_seq_len);
        let prog = crate::boot_report::Progress::new(
            format!("allocating KV pool ({max_lanes} lanes × {max_seq_len} ctx, {})", self.kv_mode.label()),
            total_kv_bytes.max(1),
            crate::boot_report::Unit::Bytes,
        );

        let mut sl_k = Vec::new();
        let mut sl_v = Vec::new();
        let mut gl_k = Vec::new();
        let mut gl_v = Vec::new();
        let mut sl_k_bf12 = Vec::new();
        let mut sl_v_bf12 = Vec::new();
        let mut sl_k_base = Vec::new();
        let mut sl_v_base = Vec::new();
        let mut gl_k_bf12 = Vec::new();
        let mut gl_v_bf12 = Vec::new();
        let mut gl_k_base = Vec::new();
        let mut gl_v_base = Vec::new();
        let mut sl_k_scale = Vec::new();
        let mut sl_v_scale = Vec::new();
        let mut gl_k_scale = Vec::new();
        let mut gl_v_scale = Vec::new();

        match self.kv_mode {
            G4KvMode::Fp8 => {
                let sl_bytes = max_lanes * sliding_cap * sl_kv_dim;
                let sl_heads = max_lanes * sliding_cap * sl_nkv;
                let gl_bytes = max_lanes * max_seq_len * gl_kv_dim;
                let gl_heads = max_lanes * max_seq_len * gl_nkv;
                for _ in 0..n_sl {
                    let mut bk = self.dev.alloc_zeros::<u8>(sl_bytes)?;
                    let mut bv = self.dev.alloc_zeros::<u8>(sl_bytes)?;
                    let mut sk = self.dev.alloc_zeros::<f32>(sl_heads)?;
                    let mut sv = self.dev.alloc_zeros::<f32>(sl_heads)?;
                    self.dev.memset_zeros(&mut bk)?; self.dev.memset_zeros(&mut bv)?;
                    self.dev.memset_zeros(&mut sk)?; self.dev.memset_zeros(&mut sv)?;
                    sl_k_bf12.push(bk); sl_v_bf12.push(bv);
                    sl_k_scale.push(sk); sl_v_scale.push(sv);
                    prog.add((2 * (sl_bytes + sl_heads * 4)) as u64);
                }
                for _ in 0..n_gl {
                    let mut bk = self.dev.alloc_zeros::<u8>(gl_bytes)?;
                    let mut bv = self.dev.alloc_zeros::<u8>(gl_bytes)?;
                    let mut sk = self.dev.alloc_zeros::<f32>(gl_heads)?;
                    let mut sv = self.dev.alloc_zeros::<f32>(gl_heads)?;
                    self.dev.memset_zeros(&mut bk)?; self.dev.memset_zeros(&mut bv)?;
                    self.dev.memset_zeros(&mut sk)?; self.dev.memset_zeros(&mut sv)?;
                    gl_k_bf12.push(bk); gl_v_bf12.push(bv);
                    gl_k_scale.push(sk); gl_v_scale.push(sv);
                    prog.add((2 * (gl_bytes + gl_heads * 4)) as u64);
                }
            }
            G4KvMode::Bf12 => {
                let sl_bytes = max_lanes * sliding_cap * ((sl_kv_dim * 3) / 2);
                let sl_heads = max_lanes * sliding_cap * sl_nkv;
                let gl_bytes = max_lanes * max_seq_len * ((gl_kv_dim * 3) / 2);
                let gl_heads = max_lanes * max_seq_len * gl_nkv;
                for _ in 0..n_sl {
                    let mut bk = self.dev.alloc_zeros::<u8>(sl_bytes)?;
                    let mut bv = self.dev.alloc_zeros::<u8>(sl_bytes)?;
                    let mut bkb = self.dev.alloc_zeros::<u8>(sl_heads)?;
                    let mut bvb = self.dev.alloc_zeros::<u8>(sl_heads)?;
                    self.dev.memset_zeros(&mut bk)?; self.dev.memset_zeros(&mut bv)?;
                    self.dev.memset_zeros(&mut bkb)?; self.dev.memset_zeros(&mut bvb)?;
                    sl_k_bf12.push(bk); sl_v_bf12.push(bv);
                    sl_k_base.push(bkb); sl_v_base.push(bvb);
                    prog.add((2 * (sl_bytes + sl_heads)) as u64);
                }
                for _ in 0..n_gl {
                    let mut bk = self.dev.alloc_zeros::<u8>(gl_bytes)?;
                    let mut bv = self.dev.alloc_zeros::<u8>(gl_bytes)?;
                    let mut bkb = self.dev.alloc_zeros::<u8>(gl_heads)?;
                    let mut bvb = self.dev.alloc_zeros::<u8>(gl_heads)?;
                    self.dev.memset_zeros(&mut bk)?; self.dev.memset_zeros(&mut bv)?;
                    self.dev.memset_zeros(&mut bkb)?; self.dev.memset_zeros(&mut bvb)?;
                    gl_k_bf12.push(bk); gl_v_bf12.push(bv);
                    gl_k_base.push(bkb); gl_v_base.push(bvb);
                    prog.add((2 * (gl_bytes + gl_heads)) as u64);
                }
            }
            G4KvMode::Bf16 => {
                let sl_elems = max_lanes * sliding_cap * sl_kv_dim;
                let gl_elems = max_lanes * max_seq_len * gl_kv_dim;
                let sl_layer_bytes = (sl_elems as u64) * 4;
                let gl_layer_bytes = (gl_elems as u64) * 4;
                sl_k.reserve(n_sl); sl_v.reserve(n_sl);
                for _ in 0..n_sl {
                    let mut bk = self.dev.alloc_zeros::<u16>(sl_elems)?;
                    let mut bv = self.dev.alloc_zeros::<u16>(sl_elems)?;
                    self.dev.memset_zeros(&mut bk)?;
                    self.dev.memset_zeros(&mut bv)?;
                    sl_k.push(bk);
                    sl_v.push(bv);
                    prog.add(sl_layer_bytes);
                }
                gl_k.reserve(n_gl); gl_v.reserve(n_gl);
                for _ in 0..n_gl {
                    let mut bk = self.dev.alloc_zeros::<u16>(gl_elems)?;
                    let mut bv = self.dev.alloc_zeros::<u16>(gl_elems)?;
                    self.dev.memset_zeros(&mut bk)?;
                    self.dev.memset_zeros(&mut bv)?;
                    gl_k.push(bk);
                    gl_v.push(bv);
                    prog.add(gl_layer_bytes);
                }
            }
        }
        let mut spans = self.dev.alloc_zeros::<u32>(max_lanes * max_seq_len)?;
        self.dev.memset_zeros(&mut spans)?;
        prog.add(((max_lanes * max_seq_len) as u64) * 4);
        prog.finish();
        Ok(KvPool {
            max_lanes,
            max_seq_len,
            sliding_window: t.sliding_window,
            sliding_cap,
            sl_kv_dim,
            gl_kv_dim,
            sl_nkv,
            gl_nkv,
            kv_mode: self.kv_mode,
            pos: vec![0; max_lanes],
            sl_k,
            sl_v,
            gl_k,
            gl_v,
            sl_k_bf12,
            sl_v_bf12,
            sl_k_base,
            sl_v_base,
            gl_k_bf12,
            gl_v_bf12,
            gl_k_base,
            gl_v_base,
            sl_k_scale,
            sl_v_scale,
            gl_k_scale,
            gl_v_scale,
            spans,
        })
    }

    pub fn new_work(&self) -> Result<G4Work> {
        let t = &self.cfg.text;
        let max_rows = self.prefill_max_rows();
        let d = t.hidden_size;
        let max_q = self.rank.sliding.q_dim().max(self.rank.global.q_dim());
        let max_kv = self.rank.sliding.kv_dim().max(self.rank.global.kv_dim());
        let inner = self.rank.inner();
        let n_splits = MAX_GL_SPLITS;
        let max_out_rows = 32usize;

        let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
            let mut b = self.dev.alloc_zeros::<f32>(n)?;
            self.dev.memset_zeros(&mut b)?;
            Ok(b)
        };
        let alloc_u16 = |n: usize| -> Result<CudaSlice<u16>> {
            let mut b = self.dev.alloc_zeros::<u16>(n)?;
            self.dev.memset_zeros(&mut b)?;
            Ok(b)
        };

        let mut exl3_scratch = self.dev.alloc_zeros::<u8>(128 << 20)?;
        self.dev.memset_zeros(&mut exl3_scratch)?;

        let moe = if t.enable_moe_block {
            let e_loc = self.rank.local_experts().max(1);
            let top_k = t.top_k_experts.max(1);
            let e_inter = t.moe_intermediate_size;
            let nks_h = d / 64;
            let max_grps = (max_rows * top_k) / 8 + e_loc;
            let max_tiles = (max_rows * top_k) / 128 + e_loc;
            let max_slots = max_grps * 8;
            let dec_max_slots = (e_loc.min(32 * top_k) + (32 * top_k) / 8) * 8;
            let gu_bytes = (max_slots * 2 * e_inter * 2).max(dec_max_slots * 2 * e_inter * 4);
            let mut gu_buf = self.dev.alloc_zeros::<u8>(gu_bytes)?;
            self.dev.memset_zeros(&mut gu_buf)?;
            Some(G4MoeWork {
                e_in: alloc_u16(max_rows * d)?,
                topk_ids: self.dev.alloc_zeros::<i32>(max_rows * top_k)?,
                topk_w: alloc_f32(max_rows * top_k)?,
                ecnt: self.dev.alloc_zeros::<i32>(e_loc)?,
                poff: self.dev.alloc_zeros::<i32>(e_loc)?,
                ecur: self.dev.alloc_zeros::<i32>(e_loc)?,
                pair_tok: self.dev.alloc_zeros::<i32>(max_slots)?,
                tok_k_slot: self.dev.alloc_zeros::<i32>(max_rows * top_k)?,
                grp_el: self.dev.alloc_zeros::<i32>(max_grps)?,
                grp_lg: self.dev.alloc_zeros::<i32>(max_grps)?,
                tmap_e: self.dev.alloc_zeros::<i32>(max_tiles)?,
                tmap_bn: self.dev.alloc_zeros::<i32>(max_tiles)?,
                total_grps: self.dev.alloc_zeros::<i32>(1)?,
                total_tiles: self.dev.alloc_zeros::<i32>(1)?,
                bp: self.dev.alloc_zeros::<u32>(max_grps * nks_h * 64)?,
                sfb: self.dev.alloc_zeros::<u32>(max_grps * nks_h * 8)?,
                gu_buf,
                dn_out: alloc_f32(max_slots * d)?,
            })
        } else {
            None
        };

        let ws = G4Work {
            max_rows,
            hidden: alloc_f32(max_rows * d)?,
            out_hidden: alloc_f32(max_out_rows * d)?,
            normed: alloc_u16(max_rows * d)?,
            q_buf: alloc_f32(max_rows * max_q)?,
            k_buf: alloc_f32(max_rows * max_kv)?,
            v_buf: alloc_f32(max_rows * max_kv)?,
            attn_out: alloc_f32(max_rows * max_q)?,
            sub_out: alloc_f32(max_rows * d * if t.enable_moe_block { 2 } else { 1 })?,
            gate_buf: alloc_f32(max_rows * inner)?,
            up_buf: alloc_f32(max_rows * inner)?,
            act_bf16: alloc_u16(max_rows * inner)?,
            logits: alloc_f32(max_out_rows * self.rank.vn)?,
            part_o: alloc_f32(n_splits * max_out_rows * max_q)?,
            part_lse: alloc_f32((n_splits * max_out_rows * t.num_attention_heads * 2).max(max_rows * self.rank.global.nq * 2))?,
            exl3_scratch,
            row_pos: self.dev.alloc_zeros::<i32>(max_rows)?,
            row_lane: self.dev.alloc_zeros::<i32>(max_rows)?,
            out_row_idx: self.dev.alloc_zeros::<i32>(max_out_rows)?,
            lane_len: self.dev.alloc_zeros::<i32>(16)?,
            tok_ids: self.dev.alloc_zeros::<u32>(max_rows)?,
            sample_t: self.dev.alloc_zeros::<f32>(max_out_rows)?,
            sample_top_p: self.dev.alloc_zeros::<f32>(max_out_rows)?,
            sample_min_p: self.dev.alloc_zeros::<f32>(max_out_rows)?,
            sample_top_k: self.dev.alloc_zeros::<i32>(max_out_rows)?,
            sample_seeds: self.dev.alloc_zeros::<u64>(max_out_rows)?,
            sample_rec: alloc_f32(max_out_rows * SAMPLE_TOPK_CAP * 2)?,
            sample_out: self.dev.alloc_zeros::<u32>(max_out_rows)?,
            pen_applied: false,
            xh_q: alloc_u16(32 * d)?,
            xh_k: alloc_u16(32 * d)?,
            xh_v: alloc_u16(32 * d)?,
            xh_down: alloc_u16(32 * inner)?,
            moe,
            graphs: G4Graphs::default(),
            pacer: G4PrefillPacer::new(&self.dev)?,
        };
        if crate::l2_pin::init_persisting_l2(&self.dev) > 0 {
            let _ = crate::l2_pin::pin_stream_window(
                self.k.stream.get(),
                dp(&ws.hidden),
                crate::l2_pin::target_bytes(),
                1.0,
            );
        }
        Ok(ws)
    }

    fn exl3_launch(&self) -> Launch {
        Launch { stream: self.k.stream.get() as u64, pdl: self.k.pdl.get() }
    }

    fn scratch(&self, ws: &G4Work) -> Scratch {
        Scratch { ptr: DevPtr(dp(&ws.exl3_scratch)), bytes: ws.exl3_scratch.len() }
    }

    fn run_linear(&self, ws: &G4Work, lin: &G4Linear, x: &Act, y: &Act) -> Result<()> {
        lin.run(self.k, x, y, self.scratch(ws))
    }

    /// Project `n_rows` normalized hidden states in `ws.normed` through the vocab-parallel `lm_head`
    /// into `ws.logits`.
    pub fn project_lm_head(&self, ws: &G4Work, n_rows: usize) -> Result<()> {
        let d = self.cfg.text.hidden_size;
        let hn = Act { ptr: DevPtr(dp(&ws.normed)), dtype: ActDtype::Bf16, rows: n_rows, cols: d, ld: d };
        let lg = Act { ptr: DevPtr(dp(&ws.logits)), dtype: ActDtype::F32, rows: n_rows, cols: self.rank.vn, ld: self.rank.vn };
        self.run_linear(ws, &self.lm_head, &hn, &lg)
    }

    /// Fused final RMSNorm + `lm_head` projection (skips `d41x_dd_prep` via `g4_normrot` for EXL3 `n_rows <= 32`!).
    pub fn norm_and_lm_head(&self, ws: &G4Work, src_f32: u64, norm_w: u64, n_rows: usize, eps: f32) -> Result<()> {
        let d = self.cfg.text.hidden_size;
        if n_rows <= 32 {
            if let Some(lm_w) = self.lm_head.exl3_weight() {
                let suh_ptr = self.lm_head.exl3_suh_ptr();
                if dd::eligible(lm_w, n_rows) && suh_ptr != 0 {
                    let args = NormRotArgs {
                        x: src_f32,
                        w: norm_w,
                        y_bf16: dp(&ws.normed),
                        suh: [suh_ptr, 0, 0],
                        xh: [dp(&ws.xh_q), 0, 0],
                        xld: [d as i32, 0, 0],
                        dim: d as i32,
                        rows: n_rows as i32,
                        nt: 1,
                        eps,
                    };
                    self.k.launch("g4_normrot", (n_rows as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(args))?;
                    let hn = Act { ptr: DevPtr(dp(&ws.normed)), dtype: ActDtype::Bf16, rows: n_rows, cols: d, ld: d };
                    let lg = Act { ptr: DevPtr(dp(&ws.logits)), dtype: ActDtype::F32, rows: n_rows, cols: self.rank.vn, ld: self.rank.vn };
                    let call = [DdCall {
                        w: lm_w,
                        x: &hn,
                        y: &lg,
                        acc: Accum::Overwrite,
                        pre: Some(DdPre { xh: dp(&ws.xh_q), ld: d }),
                        rot: None,
                    }];
                    dd::run(&self.exl3_launch(), &call, self.scratch(ws))?;
                    return Ok(());
                }
            }
        }
        self.k.launch(
            "g4_rmsnorm",
            (n_rows as u32, 1, 1), (256, 1, 1), 0,
            KArgs::new().v(src_f32).v(norm_w).v(dp(&ws.normed)).v(0u64).v(n_rows as i32).v(d as i32).v(eps),
        )?;
        self.project_lm_head(ws, n_rows)
    }

    fn all_reduce_hidden(&self, base: u64, n_floats: usize) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.x.all_reduce(&self.dev, self.k.stream.get(), base, n_floats)?;
        }
        Ok(())
    }

    /// Core GPU kernel body for one forward pass (`rows` tokens already uploaded into `ws.tok_ids`,
    /// `ws.row_pos`, `ws.row_lane`, `ws.lane_len`, `ws.out_row_idx`). Graph-capturable when `rows <= 32`!
    #[allow(clippy::too_many_arguments)]
    fn launch_forward_body(
        &self,
        ws: &G4Work,
        kv: &KvPool,
        rows: usize,
        n_out: usize,
        gather_hidden: bool,
        has_spans: bool,
        pf_seg: Option<(usize, usize)>,
        tc_global_mode: u8,
        tc_sliding_tile: usize,
        taps: Option<TapTarget<'_>>,
        record_mid_ev: Option<sys::CUevent>,
    ) -> Result<()> {
        self.k.bind_ctx()?;
        let t = &self.cfg.text;
        let d = t.hidden_size;
        let eps = t.rms_norm_eps;
        let is_decode = rows <= 32;
        let l = self.exl3_launch();
        let sc = self.scratch(ws);

        // Velo-Fabric Sequence-Parallel (SP) prefill activates on wide chunks (rows >= 33, world >= 2, sp_ready):
        // 1/W sandwich norms + residual + layer_scalar + BF16 AG (2x smaller wire!) + canonical FP32 RS!
        // Balanced row blocks guarantee every rank owns `>= rows / world` (>= 4) rows (never an empty tail block).
        let use_sp = !is_decode
            && self.rank.world >= 2
            && rows >= self.rank.world * 2
            && self.tp.as_ref().map_or(false, |tp| tp.x.sp_ready());
        let sp_blocks: Vec<(usize, usize)> = if use_sp {
            balanced_row_blocks_align8(rows, self.rank.world)
        } else {
            vec![]
        };
        let sp_align8 = use_sp && sp_blocks.iter().all(|&(a, b)| a % 8 == 0 && b % 8 == 0);
        let sp_gblocks: Vec<(usize, usize)> = if sp_align8 {
            sp_blocks.iter().map(|&(a, b)| (a / 8, b / 8)).collect()
        } else {
            vec![]
        };
        let (sp_r0, sp_m) = if use_sp {
            let (a, b) = sp_blocks[self.rank.rank];
            (a, b - a)
        } else {
            (0, rows)
        };

        let mut hidden_gathered = true;
        for (li, layer) in self.layers.iter().enumerate() {
            if !is_decode && li > 0 && li % crate::thermal::PASS_EVERY_LAYERS == 0 {
                crate::thermal::pace_pass(false, || self.k.sync())?;
            }
            let is_global = layer.layer_type == LayerType::Full;
            let hs = self.rank.heads_for(layer.layer_type);
            let hd = hs.head_dim;

            // ---- 1. Pre-attention RMSNorm + Q/K/(V) projections ----
            let x_act = Act { ptr: DevPtr(dp(&ws.normed)), dtype: ActDtype::Bf16, rows, cols: d, ld: d };
            let q_act = Act { ptr: DevPtr(dp(&ws.q_buf)), dtype: ActDtype::F32, rows, cols: hs.q_dim(), ld: hs.q_dim() };
            let k_act = Act { ptr: DevPtr(dp(&ws.k_buf)), dtype: ActDtype::F32, rows, cols: hs.kv_dim(), ld: hs.kv_dim() };
            let v_act = Act { ptr: DevPtr(dp(&ws.v_buf)), dtype: ActDtype::F32, rows, cols: hs.kv_dim(), ld: hs.kv_dim() };

            let can_fuse_qkv = is_decode
                && layer.wq.exl3_weight().map_or(false, |w| dd::eligible(w, rows))
                && layer.wk.exl3_weight().map_or(false, |w| dd::eligible(w, rows))
                && layer.wv.as_ref().map_or(true, |wv| wv.exl3_weight().map_or(false, |w| dd::eligible(w, rows)))
                && layer.wq.exl3_suh_ptr() != 0
                && layer.wk.exl3_suh_ptr() != 0;

            let v_ptr = if can_fuse_qkv {
                // Fused `g4_normrot` (1 launch for Gemma4RMSNorm + Q/K/(V) suh*H128 rotations!)
                // followed by grouped `d41x_dd::run_group` with `pre = Some(...)` (ZERO `d41x_dd_prep`!).
                let nt = if layer.wv.is_some() { 3 } else { 2 };
                let args = NormRotArgs {
                    x: dp(&ws.hidden),
                    w: dp(&layer.input_norm),
                    y_bf16: dp(&ws.normed),
                    suh: [layer.wq.exl3_suh_ptr(), layer.wk.exl3_suh_ptr(), layer.wv.as_ref().map_or(0, |w| w.exl3_suh_ptr())],
                    xh: [dp(&ws.xh_q), dp(&ws.xh_k), dp(&ws.xh_v)],
                    xld: [d as i32, d as i32, d as i32],
                    dim: d as i32,
                    rows: rows as i32,
                    nt,
                    eps,
                };
                self.k.launch("g4_normrot", (rows as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(args))?;
                let mut calls = vec![
                    DdCall { w: layer.wq.exl3_weight().unwrap(), x: &x_act, y: &q_act, acc: Accum::Overwrite, pre: Some(DdPre { xh: dp(&ws.xh_q), ld: d }), rot: None },
                    DdCall { w: layer.wk.exl3_weight().unwrap(), x: &x_act, y: &k_act, acc: Accum::Overwrite, pre: Some(DdPre { xh: dp(&ws.xh_k), ld: d }), rot: None },
                ];
                if let Some(wv) = &layer.wv {
                    calls.push(DdCall { w: wv.exl3_weight().unwrap(), x: &x_act, y: &v_act, acc: Accum::Overwrite, pre: Some(DdPre { xh: dp(&ws.xh_v), ld: d }), rot: None });
                }
                dd::run_group(&l, &calls, sc)?;
                if layer.wv.is_some() { dp(&ws.v_buf) } else { dp(&ws.k_buf) }
            } else {
                // Prefill (SP 1/W norm + NVFP4/BF16 AG when active!), NVFP4 grouped QKV, or BF16/fractional-K
                let qkv_nvfp4_shared = match (layer.wq.nvfp4_x_gs(), layer.wk.nvfp4_x_gs()) {
                    (Some(xq), Some(xk)) if (xq - xk).abs() <= 1e-6 * xq.abs().max(1.0) => {
                        layer.wv.as_ref().map_or(true, |wv| {
                            wv.nvfp4_x_gs().map_or(false, |xv| (xq - xv).abs() <= 1e-6 * xq.abs().max(1.0))
                        })
                    }
                    _ => false,
                };
                if use_sp && qkv_nvfp4_shared && sp_align8 {
                    // Ultra-fast SP NVFP4 All-Gather: norm + quant-pack ONLY our 1/W rows -> AG compact `(Bp, SFB)`
                    // at 3.56x smaller wire (756 KiB vs 2,688 KiB on TP8) -> run OMMA directly from `(Bp, SFB)`!
                    let x_gs = layer.wq.nvfp4_x_gs().unwrap();
                    let nks = d / 64;
                    let ng_all = rows / 8;
                    let bp_bytes = ng_all * nks * 256;
                    let sfb_off = bp_bytes.next_multiple_of(256);
                    let bp_ptr = sc.ptr.0;
                    let sfb_ptr = sc.ptr.0 + sfb_off as u64;
                    let g0 = sp_r0 / 8;
                    let gm = sp_m / 8;
                    self.k.launch(
                        "g4_rmsnorm",
                        (sp_m as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                            .v(dp(&layer.input_norm))
                            .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                            .v(0u64)
                            .v(sp_m as i32).v(d as i32).v(eps),
                    )?;
                    self.k.launch(
                        "g4_nvfp4_quant_pack_b",
                        (nks as u32, gm as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                            .v(d as i32).v(sp_m as i32).v(0i32)
                            .v(bp_ptr + (g0 * nks * 256) as u64)
                            .v(sfb_ptr + (g0 * nks * 32) as u64)
                            .v(x_gs),
                    )?;
                    self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                        &self.dev, self.k.stream.get(),
                        &[(bp_ptr, nks * 256), (sfb_ptr, nks * 32)],
                        &sp_gblocks,
                    )?;
                    if let Some(wv) = &layer.wv {
                        G4Linear::run_nvfp4_group_prequant(self.k, &[&layer.wq, &layer.wk, wv], rows, d, bp_ptr, sfb_ptr, x_gs, &[&q_act, &k_act, &v_act])?;
                        dp(&ws.v_buf)
                    } else {
                        G4Linear::run_nvfp4_group_prequant(self.k, &[&layer.wq, &layer.wk], rows, d, bp_ptr, sfb_ptr, x_gs, &[&q_act, &k_act])?;
                        dp(&ws.k_buf)
                    }
                } else {
                    if use_sp {
                        self.k.launch(
                            "g4_rmsnorm",
                            (sp_m as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                                .v(dp(&layer.input_norm))
                                .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                                .v(0u64)
                                .v(sp_m as i32).v(d as i32).v(eps),
                        )?;
                        self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                            &self.dev, self.k.stream.get(), &[(dp(&ws.normed), d * 2)], &sp_blocks,
                        )?;
                    } else {
                        self.k.launch(
                            "g4_rmsnorm",
                            (rows as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&ws.hidden)).v(dp(&layer.input_norm)).v(dp(&ws.normed)).v(0u64)
                                .v(rows as i32).v(d as i32).v(eps),
                        )?;
                    }
                    if qkv_nvfp4_shared {
                        if let Some(wv) = &layer.wv {
                            G4Linear::run_nvfp4_group(self.k, &[&layer.wq, &layer.wk, wv], &x_act, &[&q_act, &k_act, &v_act], sc)?;
                            dp(&ws.v_buf)
                        } else {
                            G4Linear::run_nvfp4_group(self.k, &[&layer.wq, &layer.wk], &x_act, &[&q_act, &k_act], sc)?;
                            dp(&ws.k_buf)
                        }
                    } else {
                        self.run_linear(ws, &layer.wq, &x_act, &q_act)?;
                        self.run_linear(ws, &layer.wk, &x_act, &k_act)?;
                        if let Some(wv) = &layer.wv {
                            self.run_linear(ws, wv, &x_act, &v_act)?;
                            dp(&ws.v_buf)
                        } else {
                            dp(&ws.k_buf)
                        }
                    }
                }
            };

            // ---- 2. Fused QK-norm + unscaled V-norm + full/p-RoPE + multi-lane KV cache write (BF16 / BF12 / FP8) ----
            let kv_cap = if is_global { kv.max_seq_len } else { kv.sliding_cap };
            let sw = if is_global { 0i32 } else { kv.sliding_window as i32 };
            let rot_dim = if is_global { t.full_rope.rotary_dim(hd) } else { t.sliding_rope.rotary_dim(hd) };
            let inv_freq_ptr = if is_global { dp(&self.gl_inv_freq) } else { dp(&self.sl_inv_freq) };
            let q2kv_ptr = if is_global { dp(&self.gl_q_to_kvh) } else { dp(&self.sl_q_to_kvh) };

            let (kv_k_ptr, kv_v_ptr, kv_kb_ptr, kv_vb_ptr) = match kv.kv_mode {
                G4KvMode::Fp8 => if is_global {
                    (dp(&kv.gl_k_bf12[layer.pool_idx]), dp(&kv.gl_v_bf12[layer.pool_idx]),
                     dp(&kv.gl_k_scale[layer.pool_idx]), dp(&kv.gl_v_scale[layer.pool_idx]))
                } else {
                    (dp(&kv.sl_k_bf12[layer.pool_idx]), dp(&kv.sl_v_bf12[layer.pool_idx]),
                     dp(&kv.sl_k_scale[layer.pool_idx]), dp(&kv.sl_v_scale[layer.pool_idx]))
                },
                G4KvMode::Bf12 => if is_global {
                    (dp(&kv.gl_k_bf12[layer.pool_idx]), dp(&kv.gl_v_bf12[layer.pool_idx]),
                     dp(&kv.gl_k_base[layer.pool_idx]), dp(&kv.gl_v_base[layer.pool_idx]))
                } else {
                    (dp(&kv.sl_k_bf12[layer.pool_idx]), dp(&kv.sl_v_bf12[layer.pool_idx]),
                     dp(&kv.sl_k_base[layer.pool_idx]), dp(&kv.sl_v_base[layer.pool_idx]))
                },
                G4KvMode::Bf16 => if is_global {
                    (dp(&kv.gl_k[layer.pool_idx]), dp(&kv.gl_v[layer.pool_idx]), 0u64, 0u64)
                } else {
                    (dp(&kv.sl_k[layer.pool_idx]), dp(&kv.sl_v[layer.pool_idx]), 0u64, 0u64)
                },
            };

            match kv.kv_mode {
                G4KvMode::Fp8 => {
                    let rope_kern = if is_global { "g4_qkv_rope_kv_fp8_hd512" } else { "g4_qkv_rope_kv_fp8_hd256" };
                    self.k.launch(
                        rope_kern,
                        ((hs.nq + 2 * hs.nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(dp(&ws.k_buf)).v(v_ptr)
                            .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(inv_freq_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(sw).v(rot_dim as i32).v(eps),
                    )?;
                }
                G4KvMode::Bf12 => {
                    let rope_kern = if is_global { "g4_qkv_rope_kv_bf12_hd512" } else { "g4_qkv_rope_kv_bf12_hd256" };
                    self.k.launch(
                        rope_kern,
                        ((hs.nq + 2 * hs.nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(dp(&ws.k_buf)).v(v_ptr)
                            .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(inv_freq_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(sw).v(rot_dim as i32).v(eps),
                    )?;
                }
                G4KvMode::Bf16 => {
                    let rope_kern = if is_global { "g4_qkv_rope_kv_hd512" } else { "g4_qkv_rope_kv_hd256" };
                    self.k.launch(
                        rope_kern,
                        ((hs.nq + 2 * hs.nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(dp(&ws.k_buf)).v(v_ptr)
                            .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(inv_freq_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr)
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(sw).v(rot_dim as i32).v(eps),
                    )?;
                }
            }

            // ---- 3. Heterogeneous Attention (HD=256 sliding vs HD=512 global, scale = 1.0) ----
            if is_decode && !has_spans {
                let mut kv_counts = [0usize; 32];
                for lq in 0..hs.nq {
                    let lk = hs.local_kv_for_q(lq);
                    if lk < kv_counts.len() { kv_counts[lk] += 1; }
                }
                let max_g = kv_counts[..hs.nkv.min(kv_counts.len())].iter().copied().max().unwrap_or(0);
                let gqa = if hs.nkv > 0 && hs.nq % hs.nkv == 0 { hs.nq / hs.nkv } else { 0 };
                if is_global && tc_global_mode > 0 && max_g > 0 && max_g <= 32 {
                    let br_t = 32 / max_g;
                    let use_q2 = tc_global_mode >= 2 && kv.kv_mode == G4KvMode::Bf12 && rows > br_t;
                    let eff_br_t = if use_q2 { 64 / max_g } else { br_t };
                    let n_splits = global_tc_splits(rows, eff_br_t, hs.nkv) as i32;
                    match kv.kv_mode {
                        G4KvMode::Fp8 => {
                            self.k.launch(
                                "g4_attn_dec_tc_fp8_hd512",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, n_splits as u32),
                                (256, 1, 1),
                                65_536,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(n_splits),
                            )?;
                        }
                        G4KvMode::Bf12 => {
                            let kern = if use_q2 { "g4_attn_dec_tc_bf12_hd512_q2" } else { "g4_attn_dec_tc_bf12_hd512" };
                            self.k.launch(
                                kern,
                                (rows.div_ceil(eff_br_t) as u32, hs.nkv as u32, n_splits as u32),
                                (256, 1, 1),
                                77_824,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(n_splits),
                            )?;
                        }
                        G4KvMode::Bf16 => {
                            self.k.launch(
                                "g4_attn_dec_tc_hd512",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, n_splits as u32),
                                (256, 1, 1),
                                77_824,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(n_splits),
                            )?;
                        }
                    }
                    self.k.launch(
                        "g4_attn_combine_hd512",
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.part_o)).v(dp(&ws.part_lse)).v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(n_splits),
                    )?;
                } else if !is_global
                    && tc_sliding_tile >= 2
                    && gqa > 0
                    && 96 % gqa == 0
                    && tc_sliding_tile * gqa <= 96
                    && (kv.kv_mode == G4KvMode::Bf12 || kv.kv_mode == G4KvMode::Fp8)
                {
                    // Blackwell TC Split-KV Sliding Decode/Verify (eliminates 32x redundant sliding KV reads!)
                    let n_splits = global_tc_splits(rows, tc_sliding_tile, hs.nkv) as i32;
                    let (dec_k, smem_b) = if kv.kv_mode == G4KvMode::Fp8 {
                        ("g4_attn_dec_tc_fp8_hd256", 28_672u32)
                    } else {
                        ("g4_attn_dec_tc_bf12_hd256", 32_768u32)
                    };
                    self.k.launch(
                        dec_k,
                        (rows.div_ceil(tc_sliding_tile) as u32, hs.nkv as u32, n_splits as u32),
                        (192, 1, 1),
                        smem_b,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(sw).v(tc_sliding_tile as i32).v(n_splits),
                    )?;
                    self.k.launch(
                        "g4_attn_combine_hd256",
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.part_o)).v(dp(&ws.part_lse)).v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(n_splits),
                    )?;
                } else {
                    let n_splits = if is_global { 32i32 } else { 8i32 };
                    let comb_k = if is_global { "g4_attn_combine_hd512" } else { "g4_attn_combine_hd256" };
                    match kv.kv_mode {
                        G4KvMode::Fp8 => {
                            let dec_k = if is_global { "g4_attn_dec_fp8_hd512" } else { "g4_attn_dec_fp8_hd256" };
                            self.k.launch(
                                dec_k,
                                (hs.nq as u32, rows as u32, n_splits as u32), (32, 1, 1), 0,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(n_splits),
                            )?;
                        }
                        G4KvMode::Bf12 => {
                            let dec_k = if is_global { "g4_attn_dec_bf12_hd512" } else { "g4_attn_dec_bf12_hd256" };
                            self.k.launch(
                                dec_k,
                                (hs.nq as u32, rows as u32, n_splits as u32), (32, 1, 1), 0,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(n_splits),
                            )?;
                        }
                        G4KvMode::Bf16 => {
                            let dec_k = if is_global { "g4_attn_dec_hd512" } else { "g4_attn_dec_hd256" };
                            self.k.launch(
                                dec_k,
                                (hs.nq as u32, rows as u32, n_splits as u32), (32, 1, 1), 0,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr)
                                    .v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(q2kv_ptr)
                                    .v(dp(&ws.part_o)).v(dp(&ws.part_lse))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(n_splits),
                            )?;
                        }
                    }
                    self.k.launch(
                        comb_k,
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.part_o)).v(dp(&ws.part_lse)).v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(n_splits),
                    )?;
                }
            } else {
                let mut kv_counts = [0usize; 32];
                for lq in 0..hs.nq {
                    let lk = hs.local_kv_for_q(lq);
                    if lk < kv_counts.len() { kv_counts[lk] += 1; }
                }
                let max_g = kv_counts[..hs.nkv.min(kv_counts.len())].iter().copied().max().unwrap_or(0);
                let gqa = if hs.nkv > 0 && hs.nq % hs.nkv == 0 { hs.nq / hs.nkv } else { 0 };
                let tc_seg = if !has_spans { pf_seg } else { None };
                if let (Some((pf_lane, pf_pos0)), true) = (tc_seg, is_global && max_g > 0 && max_g <= 48) {
                    let br_t = 48 / max_g;
                    let kmax_all = pf_pos0 + rows - 1;
                    let n_tiles_all = kmax_all / 32 + 1;
                    match kv.kv_mode {
                        G4KvMode::Fp8 => {
                            // L2-superblocked global prefill: 384 tiles = 12,288 tok (~12 MiB K+V pinned in 24 MiB L2!).
                            let sb_tiles = 384usize;
                            let mut ti_lo = 0usize;
                            while ti_lo < n_tiles_all {
                                let ti_hi = (ti_lo + sb_tiles).min(n_tiles_all);
                                let is_first = i32::from(ti_lo == 0);
                                let is_last = i32::from(ti_hi == n_tiles_all);
                                self.k.launch(
                                    "g4_attn_prefill_tc_fp8_hd512_sb",
                                    (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                    (384, 1, 1),
                                    73_728,
                                    KArgs::new()
                                        .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                        .v(q2kv_ptr).v(dp(&ws.attn_out)).v(dp(&ws.part_lse))
                                        .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                        .v(kv_cap as i32).v(pf_pos0 as i32).v(pf_lane as i32)
                                        .v(ti_lo as i32).v(ti_hi as i32).v(is_first).v(is_last),
                                )?;
                                ti_lo = ti_hi;
                            }
                        }
                        G4KvMode::Bf12 => {
                            // L2-superblocked global prefill: 256 tiles = 8,192 tok (~12 MiB K+V pinned in 24 MiB L2!).
                            let sb_tiles = 256usize;
                            let mut ti_lo = 0usize;
                            while ti_lo < n_tiles_all {
                                let ti_hi = (ti_lo + sb_tiles).min(n_tiles_all);
                                let is_first = i32::from(ti_lo == 0);
                                let is_last = i32::from(ti_hi == n_tiles_all);
                                self.k.launch(
                                    "g4_attn_prefill_tc_bf12_hd512_sb",
                                    (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                    (384, 1, 1),
                                    83_968,
                                    KArgs::new()
                                        .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                                        .v(q2kv_ptr).v(dp(&ws.attn_out)).v(dp(&ws.part_lse))
                                        .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                        .v(kv_cap as i32).v(pf_pos0 as i32).v(pf_lane as i32)
                                        .v(ti_lo as i32).v(ti_hi as i32).v(is_first).v(is_last),
                                )?;
                                ti_lo = ti_hi;
                            }
                        }
                        G4KvMode::Bf16 => {
                            self.k.launch(
                                "g4_attn_prefill_tc_hd512",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                (384, 1, 1),
                                83_968,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr).v(q2kv_ptr).v(dp(&ws.attn_out))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(pf_pos0 as i32).v(pf_lane as i32),
                            )?;
                        }
                    }
                } else if let (Some((pf_lane, pf_pos0)), true) = (tc_seg, !is_global && gqa > 0 && 96 % gqa == 0) {
                    let br_t = 96 / gqa;
                    match kv.kv_mode {
                        G4KvMode::Fp8 => {
                            self.k.launch(
                                "g4_attn_prefill_tc_fp8_hd256",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                (192, 1, 1),
                                28_672,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr).v(dp(&ws.attn_out))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(pf_pos0 as i32).v(pf_lane as i32),
                            )?;
                        }
                        G4KvMode::Bf12 => {
                            self.k.launch(
                                "g4_attn_prefill_tc_bf12_hd256",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                (192, 1, 1),
                                32_768,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr).v(dp(&ws.attn_out))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(pf_pos0 as i32).v(pf_lane as i32),
                            )?;
                        }
                        G4KvMode::Bf16 => {
                            self.k.launch(
                                "g4_attn_prefill_tc_hd256",
                                (rows.div_ceil(br_t) as u32, hs.nkv as u32, 1),
                                (192, 1, 1),
                                65_536,
                                KArgs::new()
                                    .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr).v(dp(&ws.attn_out))
                                    .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                                    .v(kv_cap as i32).v(sw).v(pf_pos0 as i32).v(pf_lane as i32),
                            )?;
                        }
                    }
                } else if kv.kv_mode == G4KvMode::Fp8 {
                    let pf_k = if is_global { "g4_attn_prefill_fp8_hd512" } else { "g4_attn_prefill_fp8_hd256" };
                    self.k.launch(
                        pf_k,
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&kv.spans)).v(dp(&ws.lane_len)).v(q2kv_ptr)
                            .v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(kv.max_seq_len as i32)
                            .v(sw).v(i32::from(t.bidirectional_vision_attn)),
                    )?;
                } else if kv.kv_mode == G4KvMode::Bf12 {
                    let pf_k = if is_global { "g4_attn_prefill_bf12_hd512" } else { "g4_attn_prefill_bf12_hd256" };
                    self.k.launch(
                        pf_k,
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_kb_ptr).v(kv_v_ptr).v(kv_vb_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&kv.spans)).v(dp(&ws.lane_len)).v(q2kv_ptr)
                            .v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(kv.max_seq_len as i32)
                            .v(sw).v(i32::from(t.bidirectional_vision_attn)),
                    )?;
                } else {
                    let pf_k = if is_global { "g4_attn_prefill_hd512" } else { "g4_attn_prefill_hd256" };
                    self.k.launch(
                        pf_k,
                        (hs.nq as u32, rows as u32, 1), (32, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.q_buf)).v(kv_k_ptr).v(kv_v_ptr)
                            .v(dp(&ws.row_pos)).v(dp(&ws.row_lane))
                            .v(dp(&kv.spans)).v(dp(&ws.lane_len)).v(q2kv_ptr)
                            .v(dp(&ws.attn_out))
                            .v(rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                            .v(kv_cap as i32).v(kv.max_seq_len as i32)
                            .v(sw).v(i32::from(t.bidirectional_vision_attn)),
                    )?;
                }
            }

            // ---- 4. O projection -> Velo-Fabric collective -> post_attn_norm + residual (Wave 7 C31 fused!) ----
            let ao_in = Act { ptr: DevPtr(dp(&ws.attn_out)), dtype: ActDtype::F32, rows, cols: hs.q_dim(), ld: hs.q_dim() };
            let sub_act = Act { ptr: DevPtr(dp(&ws.sub_out)), dtype: ActDtype::F32, rows, cols: d, ld: d };
            self.run_linear(ws, &layer.wo, &ao_in, &sub_act)?;
            if use_sp {
                self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                    &self.dev, self.k.stream.get(), dp(&ws.sub_out), d, &sp_blocks,
                )?;
                self.k.launch(
                    "g4_post_norm_add_scalar",
                    (sp_m as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                        .v(dp(&ws.sub_out) + (sp_r0 * d * 4) as u64)
                        .v(dp(&layer.post_attn_norm))
                        .v(sp_m as i32).v(d as i32).v(eps).v(1.0f32),
                )?;
                hidden_gathered = false;
            } else {
                let fused = match &self.tp {
                    Some(tp) => tp.x.all_reduce_post_norm_add_scalar(
                        &self.dev, self.k.stream.get(), dp(&ws.hidden), dp(&ws.sub_out),
                        dp(&layer.post_attn_norm), rows, d, eps, 1.0f32,
                    )?,
                    None => false,
                };
                if !fused {
                    self.all_reduce_hidden(dp(&ws.sub_out), rows * d)?;
                    self.k.launch(
                        "g4_post_norm_add_scalar",
                        (rows as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden)).v(dp(&ws.sub_out)).v(dp(&layer.post_attn_norm))
                            .v(rows as i32).v(d as i32).v(eps).v(1.0f32),
                    )?;
                }
            }

            // ---- 5. Pre-FFN RMSNorm -> gate+up -> fused GeGLU(+rot/quant) -> down -> Velo-Fabric collective -> post_ffn_norm * layer_scalar ----
            let inner = self.rank.inner();
            let g_act = Act { ptr: DevPtr(dp(&ws.gate_buf)), dtype: ActDtype::F32, rows, cols: inner, ld: inner };
            let u_act = Act { ptr: DevPtr(dp(&ws.up_buf)), dtype: ActDtype::F32, rows, cols: inner, ld: inner };
            let can_fuse_mlp = is_decode
                && layer.w_gate.exl3_weight().map_or(false, |w| dd::eligible(w, rows))
                && layer.w_up.exl3_weight().map_or(false, |w| dd::eligible(w, rows))
                && layer.w_gate.exl3_suh_ptr() != 0
                && layer.w_up.exl3_suh_ptr() != 0;
            // On prefill (`rows >= 33`) with NVFP4 gate/up/down, emit BF16 from gate+up (2x less epilogue write!)
            // and feed directly into fused `g4_geglu_nvfp4_quant_pack_b` (eliminates `g4_geglu_rot` + `act_bf16`!).
            let nvfp4_bf16_gu = !is_decode
                && layer.w_down.nvfp4_x_gs().is_some()
                && match (layer.w_gate.nvfp4_x_gs(), layer.w_up.nvfp4_x_gs()) {
                    (Some(xg), Some(xu)) => (xg - xu).abs() <= 1e-6 * xg.abs().max(1.0),
                    _ => false,
                };

            if can_fuse_mlp {
                let args = NormRotArgs {
                    x: dp(&ws.hidden),
                    w: dp(&layer.pre_ffn_norm),
                    y_bf16: dp(&ws.normed),
                    suh: [layer.w_gate.exl3_suh_ptr(), layer.w_up.exl3_suh_ptr(), 0],
                    xh: [dp(&ws.xh_q), dp(&ws.xh_k), 0],
                    xld: [d as i32, d as i32, 0],
                    dim: d as i32,
                    rows: rows as i32,
                    nt: 2,
                    eps,
                };
                self.k.launch("g4_normrot", (rows as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(args))?;
                let calls = [
                    DdCall { w: layer.w_gate.exl3_weight().unwrap(), x: &x_act, y: &g_act, acc: Accum::Overwrite, pre: Some(DdPre { xh: dp(&ws.xh_q), ld: d }), rot: None },
                    DdCall { w: layer.w_up.exl3_weight().unwrap(), x: &x_act, y: &u_act, acc: Accum::Overwrite, pre: Some(DdPre { xh: dp(&ws.xh_k), ld: d }), rot: None },
                ];
                dd::run_group(&l, &calls, sc)?;
            } else {
                let gu_nvfp4_shared = match (layer.w_gate.nvfp4_x_gs(), layer.w_up.nvfp4_x_gs()) {
                    (Some(xg), Some(xu)) => (xg - xu).abs() <= 1e-6 * xg.abs().max(1.0),
                    _ => false,
                };
                if use_sp && gu_nvfp4_shared && sp_align8 {
                    // Ultra-fast SP NVFP4 All-Gather for gate+up (active on BOTH RedHatAI AND NVIDIA!):
                    // 3.56x smaller wire (756 KiB vs 2,688 KiB on TP8) + 1/W quant work!
                    let x_gs = layer.w_gate.nvfp4_x_gs().unwrap();
                    let nks = d / 64;
                    let ng_all = rows / 8;
                    let bp_bytes = ng_all * nks * 256;
                    let sfb_off = bp_bytes.next_multiple_of(256);
                    let bp_ptr = sc.ptr.0;
                    let sfb_ptr = sc.ptr.0 + sfb_off as u64;
                    let g0 = sp_r0 / 8;
                    let gm = sp_m / 8;
                    self.k.launch(
                        "g4_rmsnorm",
                        (sp_m as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                            .v(dp(&layer.pre_ffn_norm))
                            .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                            .v(0u64)
                            .v(sp_m as i32).v(d as i32).v(eps),
                    )?;
                    self.k.launch(
                        "g4_nvfp4_quant_pack_b",
                        (nks as u32, gm as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                            .v(d as i32).v(sp_m as i32).v(0i32)
                            .v(bp_ptr + (g0 * nks * 256) as u64)
                            .v(sfb_ptr + (g0 * nks * 32) as u64)
                            .v(x_gs),
                    )?;
                    self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                        &self.dev, self.k.stream.get(),
                        &[(bp_ptr, nks * 256), (sfb_ptr, nks * 32)],
                        &sp_gblocks,
                    )?;
                    if nvfp4_bf16_gu {
                        let g_bf16 = Act { ptr: DevPtr(dp(&ws.gate_buf)), dtype: ActDtype::Bf16, rows, cols: inner, ld: inner };
                        let u_bf16 = Act { ptr: DevPtr(dp(&ws.up_buf)), dtype: ActDtype::Bf16, rows, cols: inner, ld: inner };
                        G4Linear::run_nvfp4_group_prequant(self.k, &[&layer.w_gate, &layer.w_up], rows, d, bp_ptr, sfb_ptr, x_gs, &[&g_bf16, &u_bf16])?;
                    } else {
                        G4Linear::run_nvfp4_group_prequant(self.k, &[&layer.w_gate, &layer.w_up], rows, d, bp_ptr, sfb_ptr, x_gs, &[&g_act, &u_act])?;
                    }
                } else {
                    if use_sp {
                        self.k.launch(
                            "g4_rmsnorm",
                            (sp_m as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                                .v(dp(&layer.pre_ffn_norm))
                                .v(dp(&ws.normed) + (sp_r0 * d * 2) as u64)
                                .v(0u64)
                                .v(sp_m as i32).v(d as i32).v(eps),
                        )?;
                        self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                            &self.dev, self.k.stream.get(), &[(dp(&ws.normed), d * 2)], &sp_blocks,
                        )?;
                    } else {
                        self.k.launch(
                            "g4_rmsnorm",
                            (rows as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&ws.hidden)).v(dp(&layer.pre_ffn_norm)).v(dp(&ws.normed)).v(0u64)
                                .v(rows as i32).v(d as i32).v(eps),
                        )?;
                    }
                    if nvfp4_bf16_gu {
                        let g_bf16 = Act { ptr: DevPtr(dp(&ws.gate_buf)), dtype: ActDtype::Bf16, rows, cols: inner, ld: inner };
                        let u_bf16 = Act { ptr: DevPtr(dp(&ws.up_buf)), dtype: ActDtype::Bf16, rows, cols: inner, ld: inner };
                        G4Linear::run_nvfp4_group(self.k, &[&layer.w_gate, &layer.w_up], &x_act, &[&g_bf16, &u_bf16], sc)?;
                    } else if gu_nvfp4_shared {
                        G4Linear::run_nvfp4_group(self.k, &[&layer.w_gate, &layer.w_up], &x_act, &[&g_act, &u_act], sc)?;
                    } else {
                        self.run_linear(ws, &layer.w_gate, &x_act, &g_act)?;
                        self.run_linear(ws, &layer.w_up, &x_act, &u_act)?;
                    }
                }
            }

            let can_fuse_down = is_decode
                && layer.w_down.exl3_weight().map_or(false, |w| dd::eligible(w, rows))
                && layer.w_down.exl3_suh_ptr() != 0;
            let dn_in = Act { ptr: DevPtr(dp(&ws.act_bf16)), dtype: ActDtype::Bf16, rows, cols: inner, ld: inner };
            if can_fuse_down {
                // Fused GeGLU + down_proj suh*H128 rotation -> ZERO `d41x_dd_prep` for down_proj!
                self.k.launch(
                    "g4_geglu_rot",
                    ((inner / 128) as u32, rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&ws.gate_buf)).v(dp(&ws.up_buf))
                        .v(layer.w_down.exl3_suh_ptr()).v(dp(&ws.xh_down)).v(0u64)
                        .v(rows as i32).v(inner as i32).v(inner as i32),
                )?;
                let call = [DdCall {
                    w: layer.w_down.exl3_weight().unwrap(),
                    x: &dn_in,
                    y: &sub_act,
                    acc: Accum::Overwrite,
                    pre: Some(DdPre { xh: dp(&ws.xh_down), ld: inner }),
                    rot: None,
                }];
                dd::run(&l, &call, sc)?;
            } else if layer.w_down.nvfp4_x_gs().is_some() {
                // Fused GeGLU + NVFP4 activation quant+pack -> down_proj (ZERO `g4_geglu_rot` / `act_bf16` DRAM traffic!)
                layer.w_down.run_nvfp4_geglu_down(
                    self.k,
                    dp(&ws.gate_buf),
                    dp(&ws.up_buf),
                    !nvfp4_bf16_gu,
                    rows,
                    &sub_act,
                    sc,
                )?;
            } else {
                self.k.launch(
                    "g4_geglu_rot",
                    (inner.div_ceil(128) as u32, rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&ws.gate_buf)).v(dp(&ws.up_buf))
                        .v(0u64).v(0u64).v(dp(&ws.act_bf16))
                        .v(rows as i32).v(inner as i32).v(inner as i32),
                )?;
                self.run_linear(ws, &layer.w_down, &dn_in, &sub_act)?;
            }

            if let (Some(moe), Some(mw)) = (&layer.moe, &ws.moe) {
                // ---- 5b. Gemma-4-26B-A4B Parallel MoE Branch (128E top-8, EP-sharded [e0..e1)) ----
                let e_total = t.num_experts;
                let top_k = t.top_k_experts;
                let e_inter = t.moe_intermediate_size;
                let e0 = self.rank.e0;
                let e_loc = self.rank.local_experts();
                let nks_h = d / 64;
                let nks_e = e_inter / 64;
                let moe_out_ptr = dp(&ws.sub_out) + (rows * d * 4) as u64;

                if use_sp {
                    // 1/W router + 1/W pre_ffn_norm_2 -> single pipelined multi-buffer AG (e_in + topk_ids + topk_w)!
                    self.k.launch(
                        "g4_moe_router_topk",
                        (sp_m as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                            .v(dp(&moe.router_scale)).v(dp(&moe.router_proj)).v(dp(&moe.per_expert_scale))
                            .v(dp(&mw.topk_ids) + (sp_r0 * top_k * 4) as u64)
                            .v(dp(&mw.topk_w) + (sp_r0 * top_k * 4) as u64)
                            .v(sp_m as i32).v(d as i32).v(e_total as i32).v(top_k as i32).v(eps),
                    )?;
                    self.k.launch(
                        "g4_rmsnorm",
                        (sp_m as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                            .v(dp(&moe.pre_ffn_norm_2))
                            .v(dp(&mw.e_in) + (sp_r0 * d * 2) as u64)
                            .v(0u64)
                            .v(sp_m as i32).v(d as i32).v(eps),
                    )?;
                    self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                        &self.dev, self.k.stream.get(),
                        &[
                            (dp(&mw.e_in), d * 2),
                            (dp(&mw.topk_ids), top_k * 4),
                            (dp(&mw.topk_w), top_k * 4),
                        ],
                        &sp_blocks,
                    )?;
                } else {
                    self.k.launch(
                        "g4_moe_router_topk",
                        (rows as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden))
                            .v(dp(&moe.router_scale)).v(dp(&moe.router_proj)).v(dp(&moe.per_expert_scale))
                            .v(dp(&mw.topk_ids)).v(dp(&mw.topk_w))
                            .v(rows as i32).v(d as i32).v(e_total as i32).v(top_k as i32).v(eps),
                    )?;
                    self.k.launch(
                        "g4_rmsnorm",
                        (rows as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden)).v(dp(&moe.pre_ffn_norm_2)).v(dp(&mw.e_in)).v(0u64)
                            .v(rows as i32).v(d as i32).v(eps),
                    )?;
                }

                if is_decode {
                    // 100% CUDA-Graph capturable & bit-invariant (`0` bit diffs N=1 vs N=16) decode/verify MoE!
                    let max_grps = e_loc.min(rows * top_k) + (rows * top_k) / 8;
                    self.k.launch(
                        "g4_moe_dec_plan",
                        (1, 1, 1), (128, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.topk_ids)).v(dp(&mw.ecnt)).v(dp(&mw.poff))
                            .v(dp(&mw.pair_tok)).v(dp(&mw.tok_k_slot))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(rows as i32).v(top_k as i32).v(e0 as i32).v(e_loc as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_quant_gu",
                        (nks_h as u32, max_grps as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.e_in)).v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.pair_tok))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&moe.gu_x_gs)).v(dp(&mw.bp)).v(dp(&mw.sfb)).v(d as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_dec_gemv_gu",
                        (((2 * e_inter) / 16) as u32, max_grps as u32, 1), (128, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&moe.gu_aimg)).v(dp(&moe.gu_sfa)).v(dp(&moe.gu_out_scale))
                            .v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&mw.gu_buf)).v((2 * e_inter) as i32).v(nks_h as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_geglu_quant_dn",
                        (nks_e as u32, max_grps as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.gu_buf)).v(dp(&mw.ecnt)).v(dp(&mw.poff))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&moe.dn_x_gs)).v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(e_inter as i32).v(1i32),
                    )?;
                    self.k.launch(
                        "g4_moe_dec_gemv_dn",
                        ((d / 16) as u32, max_grps as u32, 1), (128, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&moe.dn_aimg)).v(dp(&moe.dn_sfa)).v(dp(&moe.dn_out_scale))
                            .v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&mw.dn_out)).v(d as i32).v(nks_e as i32),
                    )?;
                } else {
                    // Prefill Grouped 128x128 Blackwell OMMA MoE (zero host sync!)
                    let n_pairs = rows * top_k;
                    let max_grps = n_pairs / 8 + e_loc;
                    let max_tiles = n_pairs / 128 + e_loc;
                    self.k.launch(
                        "g4_moe_pf_count_plan",
                        (1, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.topk_ids)).v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.ecur))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.tmap_e)).v(dp(&mw.tmap_bn))
                            .v(dp(&mw.total_grps)).v(dp(&mw.total_tiles))
                            .v(n_pairs as i32).v(e0 as i32).v(e_loc as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_pf_scatter",
                        (n_pairs.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.topk_ids)).v(dp(&mw.poff)).v(dp(&mw.ecur))
                            .v(dp(&mw.pair_tok)).v(dp(&mw.tok_k_slot))
                            .v(n_pairs as i32).v(top_k as i32).v(e0 as i32).v(e_loc as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_quant_gu",
                        (nks_h as u32, max_grps as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.e_in)).v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.pair_tok))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&moe.gu_x_gs)).v(dp(&mw.bp)).v(dp(&mw.sfb)).v(d as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_pf_gemm_gu_bf16",
                        (max_tiles as u32, (2 * e_inter).div_ceil(128) as u32, 1), (256, 1, 1), 36_864,
                        KArgs::new()
                            .v(dp(&moe.gu_aimg)).v(dp(&moe.gu_sfa)).v(dp(&moe.gu_out_scale))
                            .v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.tmap_e)).v(dp(&mw.tmap_bn)).v(dp(&mw.total_tiles))
                            .v(dp(&mw.gu_buf)).v((2 * e_inter) as i32).v(d as i32),
                    )?;
                    self.k.launch(
                        "g4_moe_geglu_quant_dn",
                        (nks_e as u32, max_grps as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&mw.gu_buf)).v(dp(&mw.ecnt)).v(dp(&mw.poff))
                            .v(dp(&mw.grp_el)).v(dp(&mw.grp_lg)).v(dp(&mw.total_grps))
                            .v(dp(&moe.dn_x_gs)).v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(e_inter as i32).v(0i32),
                    )?;
                    self.k.launch(
                        "g4_moe_pf_gemm_dn",
                        (max_tiles as u32, d.div_ceil(128) as u32, 1), (256, 1, 1), 36_864,
                        KArgs::new()
                            .v(dp(&moe.dn_aimg)).v(dp(&moe.dn_sfa)).v(dp(&moe.dn_out_scale))
                            .v(dp(&mw.bp)).v(dp(&mw.sfb))
                            .v(dp(&mw.ecnt)).v(dp(&mw.poff)).v(dp(&mw.tmap_e)).v(dp(&mw.tmap_bn)).v(dp(&mw.total_tiles))
                            .v(dp(&mw.dn_out)).v(d as i32).v(e_inter as i32),
                    )?;
                }

                // Zero-atomic fixed-k combine -> moe_out [rows, H]
                self.k.launch(
                    "g4_moe_combine",
                    (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&mw.dn_out)).v(dp(&mw.tok_k_slot)).v(dp(&mw.topk_w))
                        .v(moe_out_ptr).v(rows as i32).v(d as i32).v(top_k as i32),
                )?;

                if use_sp {
                    // Reduce-scatter shared MLP partial AND MoE partial onto our owned SP rows, then fused combine!
                    self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                        &self.dev, self.k.stream.get(), dp(&ws.sub_out), d, &sp_blocks,
                    )?;
                    self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                        &self.dev, self.k.stream.get(), moe_out_ptr, d, &sp_blocks,
                    )?;
                    self.k.launch(
                        "g4_moe_combine_post_norm_scalar",
                        (sp_m as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                            .v(dp(&ws.sub_out) + (sp_r0 * d * 4) as u64)
                            .v(moe_out_ptr + (sp_r0 * d * 4) as u64)
                            .v(dp(&moe.post_ffn_norm_1)).v(dp(&moe.post_ffn_norm_2)).v(dp(&layer.post_ffn_norm))
                            .v(sp_m as i32).v(d as i32).v(eps).v(layer.layer_scalar),
                    )?;
                    hidden_gathered = false;
                } else {
                    // ONE single Velo-Fabric all-reduce for BOTH `mlp_out` and `moe_out` (`2 * rows * d` floats)!
                    // On 26B-A4B (d=2816), up to 32 rows = 704 KiB <= 768 KiB -> 100% single-stage CUDA Graph!
                    self.all_reduce_hidden(dp(&ws.sub_out), 2 * rows * d)?;
                    self.k.launch(
                        "g4_moe_combine_post_norm_scalar",
                        (rows as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden)).v(dp(&ws.sub_out)).v(moe_out_ptr)
                            .v(dp(&moe.post_ffn_norm_1)).v(dp(&moe.post_ffn_norm_2)).v(dp(&layer.post_ffn_norm))
                            .v(rows as i32).v(d as i32).v(eps).v(layer.layer_scalar),
                    )?;
                }
            } else if use_sp {
                self.tp.as_ref().unwrap().x.sp_reduce_scatter_bf16(
                    &self.dev, self.k.stream.get(), dp(&ws.sub_out), d, &sp_blocks,
                )?;
                self.k.launch(
                    "g4_post_norm_add_scalar",
                    (sp_m as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&ws.hidden) + (sp_r0 * d * 4) as u64)
                        .v(dp(&ws.sub_out) + (sp_r0 * d * 4) as u64)
                        .v(dp(&layer.post_ffn_norm))
                        .v(sp_m as i32).v(d as i32).v(eps).v(layer.layer_scalar),
                )?;
                hidden_gathered = false;
            } else {
                let fused = match &self.tp {
                    Some(tp) => tp.x.all_reduce_post_norm_add_scalar(
                        &self.dev, self.k.stream.get(), dp(&ws.hidden), dp(&ws.sub_out),
                        dp(&layer.post_ffn_norm), rows, d, eps, layer.layer_scalar,
                    )?,
                    None => false,
                };
                if !fused {
                    self.all_reduce_hidden(dp(&ws.sub_out), rows * d)?;
                    self.k.launch(
                        "g4_post_norm_add_scalar",
                        (rows as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden)).v(dp(&ws.sub_out)).v(dp(&layer.post_ffn_norm))
                            .v(rows as i32).v(d as i32).v(eps).v(layer.layer_scalar),
                    )?;
                }
            }

            // ---- 6. Optional DFlash / DFlash2 target hidden-state tap capture ----
            if let Some(tp_req) = taps {
                if let Some(tap_idx) = tp_req.layer_ids.iter().position(|&id| id == li) {
                    if use_sp && !hidden_gathered {
                        self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                            &self.dev, self.k.stream.get(), &[(dp(&ws.hidden), d * 4)], &sp_blocks,
                        )?;
                        hidden_gathered = true;
                    }
                    self.k.launch(
                        "g4_dflash_tap_store",
                        (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&ws.hidden)).v(tp_req.dst_ptr)
                            .v(rows as i32).v(d as i32).v(tap_idx as i32).v(tp_req.layer_ids.len() as i32),
                    )?;
                }
            }

            // Half-chunk prefill pacing checkpoint at layer L/2 (never armed inside CUDA Graph capture).
            if let Some(ev) = record_mid_ev {
                if !is_decode && li + 1 == self.layers.len() / 2 {
                    self.k.record_event(ev)?;
                }
            }
        }

        // ---- 7. Final norm + vocab-parallel LM head on `out_rows` ----
        if (n_out > 0 || gather_hidden) && use_sp && !hidden_gathered {
            self.tp.as_ref().unwrap().x.all_gather_rows_multi(
                &self.dev, self.k.stream.get(), &[(dp(&ws.hidden), d * 4)], &sp_blocks,
            )?;
        }
        if n_out > 0 {
            let src_ptr = if n_out == rows {
                dp(&ws.hidden)
            } else {
                self.k.launch(
                    "g4_gather_rows_f32",
                    (d.div_ceil(256) as u32, n_out as u32, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&ws.hidden)).v(dp(&ws.out_row_idx)).v(dp(&ws.out_hidden)).v(n_out as i32).v(d as i32),
                )?;
                dp(&ws.out_hidden)
            };
            self.norm_and_lm_head(ws, src_ptr, dp(&self.final_norm), n_out, eps)?;
        }
        Ok(())
    }

    /// Run one full forward pass over `rows` tokens (prefill `rows > 32` OR decode/verify `rows <= 32`),
    /// computing final logits for `out_rows` rows into `ws.logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ws: &mut G4Work,
        kv: &mut KvPool,
        segs: &[Seg],
        ids: &[u32],
        spans: &[u32],
        out_rows: &[usize],
        img: &[(usize, Vec<f32>)],
        taps: Option<TapTarget<'_>>,
    ) -> Result<()> {
        self.k.bind_ctx()?;
        let rows = ids.len();
        ensure!(rows > 0 && rows <= ws.max_rows, "gemma4 forward: rows {rows} out of bounds (max {})", ws.max_rows);
        let t = &self.cfg.text;
        let d = t.hidden_size;

        // Wait for the previous prefill chunk's layer-30 checkpoint via zero-spin `host_wait::event_wait`
        // before queuing the next chunk (prevents CUDA driver spin & thermal buildup on 64K-256K prefills!).
        if rows > 32 {
            ws.pacer.wait_mid()?;
        }
        let slot = ws.pacer.next_slot();

        let mut h_pos = Vec::with_capacity(rows);
        let mut h_lane = Vec::with_capacity(rows);
        let mut h_len = vec![0i32; kv.max_lanes];
        for (i, &p) in kv.pos.iter().enumerate() { h_len[i] = p as i32; }
        let mut span_cursor = 0usize;
        for s in segs {
            ensure!(s.lane < kv.max_lanes && s.p0 + s.m <= kv.max_seq_len);
            for i in 0..s.m {
                h_pos.push((s.p0 + i) as i32);
                h_lane.push(s.lane as i32);
            }
            if !spans.is_empty() && span_cursor + s.m <= spans.len() {
                let dst_off = (s.lane * kv.max_seq_len + s.p0) * 4;
                ws.pacer.upload_spans(self.k, slot, &spans[span_cursor..span_cursor + s.m], dp(&kv.spans) + dst_off as u64)?;
                span_cursor += s.m;
            }
            h_len[s.lane] = (s.p0 + s.m) as i32;
        }
        ws.pacer.upload_tok_ids(self.k, slot, ids, dp(&ws.tok_ids))?;
        ws.pacer.upload_row_pos(self.k, slot, &h_pos, dp(&ws.row_pos))?;
        ws.pacer.upload_row_lane(self.k, slot, &h_lane, dp(&ws.row_lane))?;
        ws.pacer.upload_lane_len(self.k, slot, &h_len, dp(&ws.lane_len))?;
        if !out_rows.is_empty() {
            let h_out: Vec<i32> = out_rows.iter().map(|&r| r as i32).collect();
            ws.pacer.upload_out_row_idx(self.k, slot, &h_out, dp(&ws.out_row_idx))?;
        }

        // 1. Embedding gather * sqrt(hidden)
        self.k.launch(
            "g4_embed_scale",
            (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&self.embed_tokens)).v(dp(&ws.tok_ids)).v(dp(&ws.hidden))
                .v(rows as i32).v(d as i32).v(t.embed_scale()),
        )?;

        // Splice head-encoded vision feature rows (if any)
        for (r0, feats) in img {
            let n_vis = feats.len() / d;
            if n_vis == 0 { continue; }
            let d_vis = self.dev.htod_sync_copy(feats)?;
            self.k.launch(
                "g4_splice_vision",
                (d.div_ceil(256) as u32, n_vis as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_vis)).v(dp(&ws.hidden)).v(*r0 as i32).v(n_vis as i32).v(d as i32),
            )?;
        }

        let pf_seg = if segs.len() == 1 { Some((segs[0].lane, segs[0].p0)) } else { None };
        let same_lane = segs.len() <= 1 || segs.windows(2).all(|w| w[0].lane == w[1].lane);
        let br_t = self.global_tc_br_t();
        let tc_global_mode = if same_lane {
            if rows > br_t && br_t > 0 && kv.kv_mode == G4KvMode::Bf12 { 2u8 } else { 1u8 }
        } else {
            0u8
        };
        let sl_br_t = self.sliding_tc_br_t();
        let tc_sliding_tile = if same_lane && rows >= 2 && sl_br_t >= 2 { sl_br_t.min(rows) } else { 0 };
        let mid_ev = if rows > 32 && self.layers.len() >= 2 { Some(ws.pacer.ev_mid()) } else { None };
        self.launch_forward_body(ws, kv, rows, out_rows.len(), false, !spans.is_empty(), pf_seg, tc_global_mode, tc_sliding_tile, taps, mid_ev)?;
        if mid_ev.is_some() {
            ws.pacer.arm_mid();
        }
        Ok(())
    }

    /// Global attention query rows per Tensor-Core CTA tile (`br_t = 32 / max_g`, e.g. 8 on TP8, 4 on TP1/2/4).
    fn global_tc_br_t(&self) -> usize {
        let hs = self.rank.global;
        let mut kv_counts = [0usize; 32];
        for lq in 0..hs.nq {
            let lk = hs.local_kv_for_q(lq);
            if lk < kv_counts.len() { kv_counts[lk] += 1; }
        }
        let max_g = kv_counts[..hs.nkv.min(kv_counts.len())].iter().copied().max().unwrap_or(0);
        if max_g > 0 && max_g <= 32 { 32 / max_g } else { 0 }
    }

    /// Sliding attention max query rows per Tensor-Core CTA tile (`96 / gqa`, e.g. 48 for Gemma 4 31B).
    fn sliding_tc_br_t(&self) -> usize {
        let hs = self.rank.sliding;
        if hs.nkv > 0 && hs.nq % hs.nkv == 0 {
            let gqa = hs.nq / hs.nkv;
            if gqa > 0 && 96 % gqa == 0 {
                return 96 / gqa;
            }
        }
        0
    }

    /// Decode / speculative verify across active lanes (`1..=32` total rows) with optional CUDA Graph replay!
    pub fn verify_lanes(
        &self,
        ws: &mut G4Work,
        kv: &mut KvPool,
        segs: &[(usize, &[u32])],
        use_graph: bool,
        taps: Option<TapTarget<'_>>,
    ) -> Result<()> {
        self.k.bind_ctx()?;
        let mut flat_ids = Vec::with_capacity(32);
        let mut h_pos = Vec::with_capacity(32);
        let mut h_lane = Vec::with_capacity(32);
        let mut h_len = vec![0i32; kv.max_lanes];
        for (i, &p) in kv.pos.iter().enumerate() { h_len[i] = p as i32; }
        for &(lane, toks) in segs {
            let p0 = kv.pos[lane];
            ensure!(lane < kv.max_lanes && p0 + toks.len() <= kv.max_seq_len);
            for (i, &tok) in toks.iter().enumerate() {
                flat_ids.push(tok);
                h_pos.push((p0 + i) as i32);
                h_lane.push(lane as i32);
            }
            h_len[lane] = (p0 + toks.len()) as i32;
        }
        let rows = flat_ids.len();
        ensure!((1..=32).contains(&rows), "gemma4 verify_lanes: {rows} rows (1..=32)");
        let slot = ws.pacer.next_slot();
        ws.pacer.upload_tok_ids(self.k, slot, &flat_ids, dp(&ws.tok_ids))?;
        ws.pacer.upload_row_pos(self.k, slot, &h_pos, dp(&ws.row_pos))?;
        ws.pacer.upload_row_lane(self.k, slot, &h_lane, dp(&ws.row_lane))?;
        ws.pacer.upload_lane_len(self.k, slot, &h_len, dp(&ws.lane_len))?;

        let d = self.cfg.text.hidden_size;
        let br_t = self.global_tc_br_t();
        let tc_global_mode = if br_t > 0 && kv.kv_mode == G4KvMode::Bf12 && rows > br_t && segs_aligned_to_tc_tiles(segs, br_t * 2) {
            2u8
        } else if br_t > 0 && segs_aligned_to_tc_tiles(segs, br_t) {
            1u8
        } else {
            0u8
        };
        let tc_sliding_tile = sliding_tc_tile_rows(segs, self.sliding_tc_br_t());
        let key = (rows, taps.is_some(), tc_global_mode, tc_sliding_tile);
        let st = self.k.stream.get();

        // Graph capture & replay: first call runs eager to warm lazy state; second captures; 3+ replay!
        let can_graph = use_graph && ws.graphs.failed.is_none();
        if can_graph {
            if let Some((exec, _)) = ws.graphs.map.get_for_replay(&key) {
                let r = unsafe { sys::cuGraphLaunch(exec, st) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "gemma4 cuGraphLaunch: {r:?}");
                ws.graphs.replays += 1;
                for &(lane, toks) in segs { kv.pos[lane] += toks.len(); }
                return Ok(());
            }
            if !ws.graphs.seen.insert(key) {
                // Capture!
                self.k.sync()?;
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r0 = unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) };
                let res = if r0 != sys::CUresult::CUDA_SUCCESS {
                    Err(anyhow!("cuStreamBeginCapture: {r0:?}"))
                } else {
                    self.k.launch(
                        "g4_embed_scale",
                        (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&self.embed_tokens)).v(dp(&ws.tok_ids)).v(dp(&ws.hidden))
                            .v(rows as i32).v(d as i32).v(self.cfg.text.embed_scale()),
                    ).and_then(|_| self.launch_forward_body(ws, kv, rows, rows, false, false, None, tc_global_mode, tc_sliding_tile, taps, None))
                };
                let r1 = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if let Err(e) = res.and_then(|_| if r1 == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(anyhow!("cuStreamEndCapture: {r1:?}")) }) {
                    if !graph.is_null() { unsafe { sys::cuGraphDestroy(graph); } }
                    ws.graphs.failed = Some(format!("{e:#}"));
                    return Err(e);
                }
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                unsafe { sys::cuGraphDestroy(graph); }
                ensure!(ri == sys::CUresult::CUDA_SUCCESS, "gemma4 cuGraphInstantiate: {ri:?}");
                ws.graphs.map.insert(key, exec, (), 0);
                ws.graphs.captures += 1;
                let rl = unsafe { sys::cuGraphLaunch(exec, st) };
                ensure!(rl == sys::CUresult::CUDA_SUCCESS, "gemma4 cuGraphLaunch: {rl:?}");
                ws.graphs.replays += 1;
                for &(lane, toks) in segs { kv.pos[lane] += toks.len(); }
                return Ok(());
            }
        }

        // Eager execution (also warmup round for first graph capture)
        self.k.launch(
            "g4_embed_scale",
            (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&self.embed_tokens)).v(dp(&ws.tok_ids)).v(dp(&ws.hidden))
                .v(rows as i32).v(d as i32).v(self.cfg.text.embed_scale()),
        )?;
        self.launch_forward_body(ws, kv, rows, rows, false, false, None, tc_global_mode, tc_sliding_tile, taps, None)?;
        for &(lane, toks) in segs { kv.pos[lane] += toks.len(); }
        Ok(())
    }

    /// Tier-2 COPYPF1 prefill-width copy verify (`2..=2048` rows) with zero-copy KV rollback!
    ///
    /// `ids` = `[anchor, c_1, ..., c_N]` (`rows = N + 1`) starting at `pos0` on `lane`.
    /// - For `rows <= 32`, reuses CUDA-graphed `verify_lanes` + single `sample`.
    /// - For `rows > 32`, runs the full Blackwell FP4 Tensor Core + Sequence-Parallel prefill pass
    ///   (capturing optional DFlash taps), then evaluates `final_norm + vocab-parallel lm_head +
    ///   coupled Gumbel-Max sample` in 32-row strips with **early exit on first disagreement**
    ///   (0 extra VRAM; all TP ranks exit on the exact same strip in lockstep).
    /// - Because Gemma 4 has zero recurrent state and `KvPool` allocates `prefill_max_rows() = 2048`
    ///   extra sliding-window ring slots beyond `sliding_window`, rolling back ANY rejected suffix
    ///   is a zero-cost `kv.pos[lane] = pos0 + n_acc + 1` (never overwrites live sliding keys,
    ///   zero snapshot copy, zero re-prefill!).
    ///
    /// Returns `(n_acc, bonus_tok, rows_judged)`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_prefill_verify(
        &self,
        ws: &mut G4Work,
        kv: &mut KvPool,
        lane: usize,
        pos0: usize,
        ids: &[u32],
        samp0: SampleParams,
        taps: Option<TapTarget<'_>>,
    ) -> Result<(usize, u32, usize)> {
        self.k.bind_ctx()?;
        let rows = ids.len();
        ensure!(rows >= 2 && rows <= ws.max_rows, "gemma4 copy_prefill_verify: rows {rows} (2..={})", ws.max_rows);
        ensure!(lane < kv.max_lanes && pos0 + rows <= kv.max_seq_len);

        if rows <= 32 {
            kv.pos[lane] = pos0;
            self.verify_lanes(ws, kv, &[(lane, ids)], true, taps)?;
            let params: Vec<SampleParams> = (0..rows)
                .map(|j| SampleParams {
                    temperature: samp0.temperature,
                    top_p: samp0.top_p,
                    min_p: samp0.min_p,
                    top_k: samp0.top_k,
                    seed: samp0.seed.wrapping_add(j as u64),
                })
                .collect();
            let draws = self.sample(ws, &params)?;
            let (n_acc, bonus) = crate::gemma4::spec::accept_greedy(&ids[1..], &draws);
            kv.pos[lane] = pos0 + n_acc + 1;
            return Ok((n_acc, bonus, rows));
        }

        let t = &self.cfg.text;
        let d = t.hidden_size;
        let eps = t.rms_norm_eps;
        let h_pos: Vec<i32> = (0..rows).map(|i| (pos0 + i) as i32).collect();
        let h_lane = vec![lane as i32; rows];
        let mut h_len = vec![0i32; kv.max_lanes];
        for (i, &p) in kv.pos.iter().enumerate() { h_len[i] = p as i32; }
        h_len[lane] = (pos0 + rows) as i32;

        ws.pacer.wait_mid()?;
        let slot = ws.pacer.next_slot();
        ws.pacer.upload_tok_ids(self.k, slot, ids, dp(&ws.tok_ids))?;
        ws.pacer.upload_row_pos(self.k, slot, &h_pos, dp(&ws.row_pos))?;
        ws.pacer.upload_row_lane(self.k, slot, &h_lane, dp(&ws.row_lane))?;
        ws.pacer.upload_lane_len(self.k, slot, &h_len, dp(&ws.lane_len))?;

        self.k.launch(
            "g4_embed_scale",
            (d.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&self.embed_tokens)).v(dp(&ws.tok_ids)).v(dp(&ws.hidden))
                .v(rows as i32).v(d as i32).v(t.embed_scale()),
        )?;
        self.launch_forward_body(ws, kv, rows, 0, true, false, Some((lane, pos0)), 1, 0, taps, None)?;

        let mut n_acc = 0usize;
        let mut bonus = 0u32;
        let mut judged = 0usize;
        let mut s0 = 0usize;
        while s0 < rows {
            let cnt = (rows - s0).min(32);
            let src_ptr = dp(&ws.hidden) + (s0 * d * 4) as u64;
            self.norm_and_lm_head(ws, src_ptr, dp(&self.final_norm), cnt, eps)?;
            let strip_params: Vec<SampleParams> = (0..cnt)
                .map(|j| SampleParams {
                    temperature: samp0.temperature,
                    top_p: samp0.top_p,
                    min_p: samp0.min_p,
                    top_k: samp0.top_k,
                    seed: samp0.seed.wrapping_add((s0 + j) as u64),
                })
                .collect();
            let draws = self.sample(ws, &strip_params)?;
            judged += cnt;
            let mut done = false;
            for j in 0..cnt {
                let row_idx = s0 + j;
                let choice = draws[j];
                if row_idx + 1 < rows {
                    if choice == ids[row_idx + 1] {
                        n_acc += 1;
                    } else {
                        bonus = choice;
                        done = true;
                        break;
                    }
                } else {
                    bonus = choice;
                    done = true;
                    break;
                }
            }
            if done { break; }
            s0 += cnt;
        }
        kv.pos[lane] = pos0 + n_acc + 1;
        Ok((n_acc, bonus, judged))
    }

    /// Apply sparse in-place OpenAI repetition / frequency / presence penalties to `ws.logits[0..rows, 0..vn]`.
    /// When `final_logit_softcapping > 0`, softcaps `ws.logits` first so penalties act on the exact post-softcap
    /// logits, then sets `ws.pen_applied = true` so the subsequent `sample()` reads them without double-softcapping.
    pub fn apply_penalties_sparse(
        &self,
        ws: &mut G4Work,
        rows: usize,
        entries: &[(u16, u32, u32)],
        rep: &[f32],
        freq: &[f32],
        pres: &[f32],
    ) -> Result<()> {
        self.k.bind_ctx()?;
        ensure!(rows > 0 && rows <= 32, "gemma4 apply_penalties_sparse: rows {rows} (1..=32)");
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        let softcap = self.cfg.text.final_logit_softcapping.unwrap_or(0.0);
        if softcap > 0.0 && !ws.pen_applied {
            let total = rows * vn;
            let blocks = total.div_ceil(256).min(1024) as u32;
            self.k.launch(
                "g4_logit_softcap",
                (blocks, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&ws.logits)).v(rows as i32).v(vn as i32).v(softcap),
            )?;
            ws.pen_applied = true;
        }
        let mut h_rows = Vec::new();
        let mut h_cols = Vec::new();
        let mut h_cnts = Vec::new();
        for &(r, gid, cnt) in entries {
            let g = gid as usize;
            if g >= v0 && g < v0 + vn && (r as usize) < rows {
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
        let d_rep = self.dev.htod_sync_copy(rep)?;
        let d_freq = self.dev.htod_sync_copy(freq)?;
        let d_pres = self.dev.htod_sync_copy(pres)?;
        let n = h_rows.len();
        self.k.launch(
            "g4_apply_penalties_sparse",
            (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&ws.logits))
                .v(dp(&d_rows))
                .v(dp(&d_cols))
                .v(dp(&d_cnts))
                .v(dp(&d_rep))
                .v(dp(&d_freq))
                .v(dp(&d_pres))
                .v(n as i32)
                .v(vn as i32),
        )?;
        self.k.sync()?;
        Ok(())
    }

    /// Apply per-row JSON-schema allowed-token bitsets to `ws.logits[0..rows, 0..vn]` (softcapping
    /// first if needed so `-inf` is never clamped to `-softcap` at `T > 0`).
    pub fn apply_schema_mask(
        &self,
        ws: &mut G4Work,
        rows: usize,
        words: &[u32],
        nw: usize,
        flags: &[i32],
    ) -> Result<()> {
        self.k.bind_ctx()?;
        ensure!(rows > 0 && rows <= 32, "gemma4 apply_schema_mask: rows {rows} (1..=32)");
        let vn = self.rank.vn;
        let v0 = self.rank.v0;
        let softcap = self.cfg.text.final_logit_softcapping.unwrap_or(0.0);
        if softcap > 0.0 && !ws.pen_applied {
            let total = rows * vn;
            let blocks = total.div_ceil(256).min(1024) as u32;
            self.k.launch(
                "g4_logit_softcap",
                (blocks, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&ws.logits)).v(rows as i32).v(vn as i32).v(softcap),
            )?;
            ws.pen_applied = true;
        }
        let d_words = self.dev.htod_sync_copy(words)?;
        let d_flags = self.dev.htod_sync_copy(flags)?;
        self.k.launch(
            "g4_apply_schema_mask",
            (vn.div_ceil(256) as u32, rows as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&ws.logits))
                .v(dp(&d_words))
                .v(dp(&d_flags))
                .v(nw as i32)
                .v(vn as i32)
                .v(v0 as i32),
        )?;
        self.k.sync()?;
        Ok(())
    }

    /// Vocab-parallel softcapped GPU sampling across TP1/2/3/4/6/8 (1-RTT `all_gather_bytes`, 8x less
    /// RDMA traffic than zero-padded all-reduce, exact u32 token IDs, pinned zero-spin `event_wait` D2H):
    /// - Greedy (`temp <= 0`): vectorized 4x float4 argmax (`rows_aligned * 8 B/rank` all-gather)
    /// - Top-K / Min-P / Top-P (`temp > 0` with `top_k > 0 || top_p < 1.0 || min_p > 0.0`): exact vocab-parallel top-64
    ///   histogram + bitonic sort + min_p + nucleus cutoff + coupled Gumbel-Max (`rows * 64 * 8 B/rank` all-gather)
    /// - Unfiltered (`temp > 0, top_k == 0, top_p >= 1.0, min_p <= 0.0`): full-vocab coupled Gumbel-Max
    pub fn sample(&self, ws: &mut G4Work, params: &[SampleParams]) -> Result<Vec<u32>> {
        self.k.bind_ctx()?;
        let rows = params.len();
        ensure!(rows > 0 && rows <= 32, "gemma4 sample: rows {rows} (1..=32)");
        let world = self.rank.world;
        let softcap = if ws.pen_applied {
            ws.pen_applied = false;
            0.0
        } else {
            self.cfg.text.final_logit_softcapping.unwrap_or(0.0)
        };
        let temps: Vec<f32> = params.iter().map(|p| p.temperature).collect();
        let seeds: Vec<u64> = params.iter().map(|p| p.seed).collect();
        let rec_ptr = if let Some(tp) = &self.tp { dp(&tp.rec) } else { dp(&ws.sample_rec) };

        let use_topk = params.iter().any(|p| p.temperature > 0.0 && (p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0));
        if use_topk {
            let k_cap = SAMPLE_TOPK_CAP;
            let top_ps: Vec<f32> = params.iter().map(|p| p.top_p).collect();
            let min_ps: Vec<f32> = params.iter().map(|p| p.min_p).collect();
            let top_ks: Vec<i32> = params.iter().map(|p| p.top_k as i32).collect();
            ws.pacer.upload_sample_params(
                self.k, &temps, &seeds, Some(&top_ps), Some(&min_ps), Some(&top_ks),
                dp(&ws.sample_t), dp(&ws.sample_seeds), dp(&ws.sample_top_p), dp(&ws.sample_min_p), dp(&ws.sample_top_k),
            )?;
            self.k.launch(
                "g4_softcap_topk_part_ag",
                (rows as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new()
                    .v(dp(&ws.logits)).v(rec_ptr)
                    .v(rows as i32).v(self.rank.vn as i32).v(self.rank.v0 as i32)
                    .v(self.rank.rank as i32).v(k_cap as i32).v(softcap),
            )?;
            if let Some(tp) = &self.tp {
                let per_bytes = rows * k_cap * 8;
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * per_bytes, per_bytes)).collect();
                tp.x.all_gather_bytes(&self.dev, self.k.stream.get(), rec_ptr, &spans)?;
            }
            self.k.launch(
                "g4_topk_topp_sample_ag",
                (rows as u32, 1, 1), (512, 1, 1), 0,
                KArgs::new()
                    .v(rec_ptr).v(dp(&ws.sample_t)).v(dp(&ws.sample_top_p))
                    .v(dp(&ws.sample_min_p)).v(dp(&ws.sample_top_k)).v(dp(&ws.sample_seeds)).v(dp(&ws.sample_out))
                    .v(rows as i32).v(world as i32).v(k_cap as i32),
            )?;
        } else {
            let rows_aligned = rows.next_multiple_of(2);
            ws.pacer.upload_sample_params(
                self.k, &temps, &seeds, None, None, None,
                dp(&ws.sample_t), dp(&ws.sample_seeds), 0, 0, 0,
            )?;
            self.k.launch(
                "g4_softcap_sample_part_ag",
                (rows as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new()
                    .v(dp(&ws.logits)).v(dp(&ws.sample_t)).v(dp(&ws.sample_seeds)).v(rec_ptr)
                    .v(rows as i32).v(rows_aligned as i32).v(self.rank.vn as i32).v(self.rank.v0 as i32)
                    .v(self.rank.rank as i32).v(softcap),
            )?;
            if let Some(tp) = &self.tp {
                let per_bytes = rows_aligned * 8; // always 16 B aligned
                let spans: Vec<(usize, usize)> = (0..world).map(|r| (r * per_bytes, per_bytes)).collect();
                tp.x.all_gather_bytes(&self.dev, self.k.stream.get(), rec_ptr, &spans)?;
            }
            self.k.launch(
                "g4_sample_pick_ag",
                (rows.div_ceil(32) as u32, 1, 1), (32, 1, 1), 0,
                KArgs::new().v(rec_ptr).v(dp(&ws.sample_out)).v(rows as i32).v(rows_aligned as i32).v(world as i32),
            )?;
        }
        ws.pacer.read_sample_out(self.k, dp(&ws.sample_out), rows)
    }

    /// Copy `n` softcapped logit rows to host (local vocab slice on TP).
    pub fn logits_host(&self, ws: &G4Work, n: usize) -> Result<Vec<f32>> {
        self.k.bind_ctx()?;
        if let Some(cap) = self.cfg.text.final_logit_softcapping {
            let total = n * self.rank.vn;
            self.k.launch(
                "g4_logit_softcap",
                (total.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&ws.logits)).v(n as i32).v(self.rank.vn as i32).v(cap),
            )?;
        }
        self.k.sync()?;
        let mut local = vec![0.0f32; n * self.rank.vn];
        self.dev.dtoh_sync_copy_into(&ws.logits.slice(0..n * self.rank.vn), &mut local)?;
        Ok(local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_row_blocks_valid_for_every_sp_prefill_shape() {
        const D: usize = 5376;
        const PAYLOAD: usize = crate::tp_xport::EPOCH_FLOATS * 4;
        let rpe_f32 = PAYLOAD / (D * 4);
        let rpe_bf16 = PAYLOAD / (D * 2);

        // Regression: rows=35, world=8 previously gave rank 7 an empty (35, 35) block under ceil division!
        let b35 = balanced_row_blocks(35, 8);
        assert_eq!(b35, vec![(0, 5), (5, 10), (10, 15), (15, 19), (19, 23), (23, 27), (27, 31), (31, 35)]);

        for world in [2usize, 3, 4, 6, 8] {
            for rows in 33..=2048usize {
                let blocks = balanced_row_blocks(rows, world);
                assert_eq!(blocks.len(), world);
                assert_eq!(blocks[0].0, 0);
                assert_eq!(blocks[world - 1].1, rows);
                let mut min_len = usize::MAX;
                let mut max_len = 0usize;
                for w in 0..world {
                    let (a, b) = blocks[w];
                    assert!(b > a, "empty block at world={world} rows={rows}: {blocks:?}");
                    if w > 0 { assert_eq!(a, blocks[w - 1].1); }
                    min_len = min_len.min(b - a);
                    max_len = max_len.max(b - a);
                }
                assert!(max_len - min_len <= 1, "unbalanced blocks at world={world} rows={rows}: {blocks:?}");

                // Every TP-4S / TP-8S epoch piece (and world-4 split_half) must be non-empty!
                for rpe in [rpe_f32, rpe_bf16] {
                    let e = max_len.div_ceil(rpe).max(1);
                    for &(a, b) in &blocks {
                        let l = b - a;
                        for p in 0..e {
                            let p0 = a + l * p / e;
                            let p1 = a + l * (p + 1) / e;
                            assert!(p1 > p0, "empty piece at world={world} rows={rows} e={e}");
                            if world == 4 && rpe == rpe_f32 {
                                let mid = p0 + (p1 - p0) / 2;
                                assert!(mid > p0 && p1 > mid, "empty w4 split_half at rows={rows} e={e}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn g4_fp8_kv_accuracy_and_vram_test() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = G4Kernels::global(&dev)?;
        k.bind_ctx()?;

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        for &(hd, is_global) in &[(256usize, false), (512usize, true)] {
            let nq = 8usize;
            let nkv = 2usize;
            let rows = 64usize;
            let kv_cap = 128usize;
            let sw = if is_global { 0i32 } else { 1024i32 };
            let rot_dim = if is_global { 128i32 } else { 256i32 };
            let eps = 1e-6f32;

            // Deterministic pseudo-random inputs
            let mut st = 0x1234_5678_9abc_def0u64 ^ (hd as u64);
            let mut nxt = || -> f32 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            };
            let q_h: Vec<f32> = (0..rows * nq * hd).map(|_| nxt()).collect();
            let k_h: Vec<f32> = (0..rows * nkv * hd).map(|_| nxt()).collect();
            let v_h: Vec<f32> = (0..rows * nkv * hd).map(|_| nxt()).collect();
            let qn_h: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(0.25 + 0.05 * nxt()).to_bits()).collect();
            let kn_h: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(0.25 + 0.05 * nxt()).to_bits()).collect();
            let inv_f: Vec<f32> = (0..(rot_dim as usize / 2)).map(|j| 10000.0f32.powf(-(2.0 * j as f32) / rot_dim as f32)).collect();
            let rpos: Vec<i32> = (0..rows as i32).collect();
            let rlane: Vec<i32> = vec![0; rows];
            let q2kv: Vec<i32> = (0..nq).map(|h| (h / (nq / nkv)) as i32).collect();
            let llen: Vec<i32> = vec![rows as i32];

            let d_q_in = dev.htod_sync_copy(&q_h)?;
            let d_k_in = dev.htod_sync_copy(&k_h)?;
            let d_v_in = dev.htod_sync_copy(&v_h)?;
            let d_qn = dev.htod_sync_copy(&qn_h)?;
            let d_kn = dev.htod_sync_copy(&kn_h)?;
            let d_inv = dev.htod_sync_copy(&inv_f)?;
            let d_pos = dev.htod_sync_copy(&rpos)?;
            let d_lane = dev.htod_sync_copy(&rlane)?;
            let d_q2kv = dev.htod_sync_copy(&q2kv)?;
            let d_llen = dev.htod_sync_copy(&llen)?;
            let d_q_bf16 = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let d_q_fp8 = dev.alloc_zeros::<f32>(rows * nq * hd)?;

            let d_kv_k_bf16 = dev.alloc_zeros::<u16>(kv_cap * nkv * hd)?;
            let d_kv_v_bf16 = dev.alloc_zeros::<u16>(kv_cap * nkv * hd)?;
            let d_kv_k_fp8 = dev.alloc_zeros::<u8>(kv_cap * nkv * hd)?;
            let d_kv_v_fp8 = dev.alloc_zeros::<u8>(kv_cap * nkv * hd)?;
            let d_kv_ks = dev.alloc_zeros::<f32>(kv_cap * nkv)?;
            let d_kv_vs = dev.alloc_zeros::<f32>(kv_cap * nkv)?;

            // Verify >= 1.96x KV VRAM compression (BF16 vs FP8 + f32 scale)
            let bf16_bytes = kv_cap * nkv * hd * 2 * 2;
            let fp8_bytes = kv_cap * nkv * (hd + 4) * 2;
            let ratio = bf16_bytes as f64 / fp8_bytes as f64;
            assert!(ratio >= 1.96, "HD={hd}: expected >= 1.96x VRAM compression, got {ratio:.3}x");

            let rope_bf16 = if is_global { "g4_qkv_rope_kv_hd512" } else { "g4_qkv_rope_kv_hd256" };
            let rope_fp8 = if is_global { "g4_qkv_rope_kv_fp8_hd512" } else { "g4_qkv_rope_kv_fp8_hd256" };
            k.launch(rope_bf16, ((nq + 2 * nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_q_in)).v(dp(&d_k_in)).v(dp(&d_v_in)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(dp(&d_q_bf16)).v(dp(&d_kv_k_bf16)).v(dp(&d_kv_v_bf16))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(rot_dim).v(eps))?;
            k.launch(rope_fp8, ((nq + 2 * nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_q_in)).v(dp(&d_k_in)).v(dp(&d_v_in)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(dp(&d_q_fp8)).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks))
                    .v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(rot_dim).v(eps))?;

            // 1. Scalar prefill BF16 vs FP8
            let d_out_bf16 = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let d_out_fp8 = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let pf_b = if is_global { "g4_attn_prefill_hd512" } else { "g4_attn_prefill_hd256" };
            let pf_f = if is_global { "g4_attn_prefill_fp8_hd512" } else { "g4_attn_prefill_fp8_hd256" };
            k.launch(pf_b, (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_q_bf16)).v(dp(&d_kv_k_bf16)).v(dp(&d_kv_v_bf16))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(0u64).v(dp(&d_llen)).v(dp(&d_q2kv)).v(dp(&d_out_bf16))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(kv_cap as i32).v(sw).v(0i32))?;
            k.launch(pf_f, (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_q_fp8)).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks)).v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(0u64).v(dp(&d_llen)).v(dp(&d_q2kv)).v(dp(&d_out_fp8))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(kv_cap as i32).v(sw).v(0i32))?;
            k.sync()?;
            let ref_pf = dev.dtoh_sync_copy(&d_out_bf16)?;
            let got_pf = dev.dtoh_sync_copy(&d_out_fp8)?;
            let c_pf = cos_sim(&ref_pf, &got_pf);
            assert!(c_pf >= 0.995, "HD={hd} scalar prefill FP8 cos={c_pf:.6} < 0.995");

            // 2. Tensor-Core prefill FP8 vs BF16 + exact agreement with scalar FP8
            let d_out_tc = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            if is_global {
                let br_t = 48 / (nq / nkv);
                k.launch("g4_attn_prefill_tc_fp8_hd512", (rows.div_ceil(br_t) as u32, nkv as u32, 1), (384, 1, 1), 73_728,
                    KArgs::new().v(dp(&d_q_fp8)).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks)).v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                        .v(dp(&d_q2kv)).v(dp(&d_out_tc)).v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(0i32).v(0i32))?;
            } else {
                let br_t = 96 / (nq / nkv);
                k.launch("g4_attn_prefill_tc_fp8_hd256", (rows.div_ceil(br_t) as u32, nkv as u32, 1), (192, 1, 1), 28_672,
                    KArgs::new().v(dp(&d_q_fp8)).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks)).v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                        .v(dp(&d_out_tc)).v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(0i32).v(0i32))?;
            }
            k.sync()?;
            let got_tc = dev.dtoh_sync_copy(&d_out_tc)?;
            let c_tc = cos_sim(&ref_pf, &got_tc);
            let c_tc_vs_pf = cos_sim(&got_pf, &got_tc);
            assert!(c_tc >= 0.995, "HD={hd} TC prefill FP8 vs BF16 cos={c_tc:.6} < 0.995");
            assert!(c_tc_vs_pf >= 0.9999, "HD={hd} TC prefill FP8 vs scalar FP8 cos={c_tc_vs_pf:.6} < 0.9999");

            // 3. Split-KV decode (scalar + HD=512 TC) on last 4 rows
            let dec_rows = 4usize;
            let n_splits = 8i32;
            let d_po = dev.alloc_zeros::<f32>(n_splits as usize * dec_rows * nq * hd)?;
            let d_pl = dev.alloc_zeros::<f32>(n_splits as usize * dec_rows * nq * 2)?;
            let d_dec_out = dev.alloc_zeros::<f32>(dec_rows * nq * hd)?;
            let q_off = ((rows - dec_rows) * nq * hd * 4) as u64;
            let p_off = ((rows - dec_rows) * 4) as u64;
            let dec_f = if is_global { "g4_attn_dec_fp8_hd512" } else { "g4_attn_dec_fp8_hd256" };
            let comb = if is_global { "g4_attn_combine_hd512" } else { "g4_attn_combine_hd256" };
            k.launch(dec_f, (nq as u32, dec_rows as u32, n_splits as u32), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_q_fp8) + q_off).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks)).v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                    .v(dp(&d_pos) + p_off).v(dp(&d_lane) + p_off).v(dp(&d_q2kv)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(dec_rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(n_splits))?;
            k.launch(comb, (nq as u32, dec_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_dec_out)).v(dec_rows as i32).v(nq as i32).v(n_splits))?;
            k.sync()?;
            let got_dec = dev.dtoh_sync_copy(&d_dec_out)?;
            let ref_tail = &ref_pf[(rows - dec_rows) * nq * hd..];
            let fp8_tail = &got_pf[(rows - dec_rows) * nq * hd..];
            let c_dec = cos_sim(ref_tail, &got_dec);
            let c_dec_exact = cos_sim(fp8_tail, &got_dec);
            assert!(c_dec >= 0.995, "HD={hd} scalar decode FP8 cos={c_dec:.6} < 0.995");
            assert!(c_dec_exact >= 0.999999, "HD={hd} scalar decode vs prefill FP8 cos={c_dec_exact:.6}");

            let mut c_dtc_exact = 1.0f64;
            if is_global {
                let br_t = 32 / (nq / nkv);
                k.launch("g4_attn_dec_tc_fp8_hd512", (dec_rows.div_ceil(br_t) as u32, nkv as u32, n_splits as u32), (256, 1, 1), 65_536,
                    KArgs::new().v(dp(&d_q_fp8) + q_off).v(dp(&d_kv_k_fp8)).v(dp(&d_kv_ks)).v(dp(&d_kv_v_fp8)).v(dp(&d_kv_vs))
                        .v(dp(&d_pos) + p_off).v(dp(&d_lane) + p_off).v(dp(&d_q2kv)).v(dp(&d_po)).v(dp(&d_pl))
                        .v(dec_rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(n_splits))?;
                k.launch("g4_attn_combine_hd512", (nq as u32, dec_rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_dec_out)).v(dec_rows as i32).v(nq as i32).v(n_splits))?;
                k.sync()?;
                let got_dtc = dev.dtoh_sync_copy(&d_dec_out)?;
                let c_dtc = cos_sim(ref_tail, &got_dtc);
                c_dtc_exact = cos_sim(fp8_tail, &got_dtc);
                assert!(c_dtc >= 0.995, "HD=512 TC decode FP8 vs BF16 cos={c_dtc:.6} < 0.995");
                assert!(c_dtc_exact >= 0.9999, "HD=512 TC decode FP8 vs scalar FP8 cos={c_dtc_exact:.6} < 0.9999");
            }
            println!(
                "G4_FP8_KV_OK HD={hd}: vram_ratio={ratio:.3}x pf_vs_bf16={c_pf:.6} tc_vs_bf16={c_tc:.6} tc_vs_scalar={c_tc_vs_pf:.6} dec_exact={c_dec_exact:.6} dec_tc_exact={c_dtc_exact:.6}"
            );
        }
        Ok(())
    }

    #[test]
    fn tc_tile_alignment_and_global_splits_all_worlds() {
        let b16 = [1u32; 16];
        let b8 = [1u32; 8];
        let b4 = [1u32; 4];
        let b3 = [1u32; 3];
        // Solo always aligned
        assert!(segs_aligned_to_tc_tiles(&[(0, &b16)], 4));
        // Aligned multi-lane DFlash layouts: 2x16, 4x8, 8x4 with br_t=4 (TP=1/2/4) & br_t=8 (TP=8)
        assert!(segs_aligned_to_tc_tiles(&[(0, &b16), (1, &b16)], 8));
        assert!(segs_aligned_to_tc_tiles(&[(0, &b8), (1, &b8), (2, &b8), (3, &b8)], 8));
        assert!(segs_aligned_to_tc_tiles(&[(0, &b8), (1, &b8), (2, &b8), (3, &b8)], 4));
        assert!(segs_aligned_to_tc_tiles(&[(0, &b4), (1, &b4), (2, &b4), (3, &b4)], 4));
        // Unaligned: 8x4 with br_t=8 mixes two lanes inside one 8-row tile -> MUST reject!
        assert!(!segs_aligned_to_tc_tiles(&[(0, &b4), (1, &b4)], 8));
        // Unaligned: 2x3 with br_t=4 mixes lanes inside tile 0 -> MUST reject!
        assert!(!segs_aligned_to_tc_tiles(&[(0, &b3), (1, &b3)], 4));

        // 48-SM wave saturation checks across TP8 (nkv=1, br_t=8) and TP1 (nkv=4, br_t=4)
        assert_eq!(global_tc_splits(1, 8, 1), 48);
        assert_eq!(global_tc_splits(16, 8, 1), 24);
        assert_eq!(global_tc_splits(32, 8, 1), 12);
        assert_eq!(global_tc_splits(16, 4, 4), 4);
    }

    #[test]
    fn g4_bf16_gemm_dec_coalesced_parity_test() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = G4Kernels::global(&dev)?;
        k.bind_ctx()?;

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut nxt = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 1.5 - 0.75
        };

        // Test coalesced uint4 path (K % 32 == 0, including Gemma 4 dims 5376, 4032, 3360, 2688, 1024)
        // AND fallback K % 32 == 16 (K = 48), across g1 (1,7,8), g2 (15,16), g4 (28,32), both BF16 & F32 input.
        let shapes = [
            (1usize, 37usize, 5376usize),
            (7, 48, 4032),
            (8, 33, 3360),
            (15, 64, 2688),
            (16, 51, 1024),
            (28, 32, 5376),
            (32, 47, 48), // fallback K % 32 == 16 + non-multiple-of-16 N
        ];
        for &(rows, n_out, k_dim) in &shapes {
            let w_f32: Vec<f32> = (0..n_out * k_dim).map(|_| half::bf16::from_f32(nxt()).to_f32()).collect();
            let w_u16: Vec<u16> = w_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
            let x_f32: Vec<f32> = (0..rows * k_dim).map(|_| nxt()).collect();
            let x_bf16_f32: Vec<f32> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
            let x_u16: Vec<u16> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();

            // Exact FP32 reference using the BF16-rounded operands (matching MMA inputs)
            let mut ref_y = vec![0.0f32; rows * n_out];
            for r in 0..rows {
                for n in 0..n_out {
                    let mut acc = 0.0f64;
                    for j in 0..k_dim {
                        acc += (x_bf16_f32[r * k_dim + j] as f64) * (w_f32[n * k_dim + j] as f64);
                    }
                    ref_y[r * n_out + n] = acc as f32;
                }
            }

            let d_w = dev.htod_sync_copy(&w_u16)?;
            let d_x_bf16 = dev.htod_sync_copy(&x_u16)?;
            let d_x_f32 = dev.htod_sync_copy(&x_f32)?;
            let d_y = dev.alloc_zeros::<f32>(rows * n_out)?;

            for x_is_f32 in [false, true] {
                let x_ptr = if x_is_f32 { dp(&d_x_f32) } else { dp(&d_x_bf16) };
                k.bf16_gemm_auto(x_ptr, dp(&d_w), dp(&d_y), rows, n_out, k_dim, x_is_f32)?;
                k.sync()?;
                let got = dev.dtoh_sync_copy(&d_y)?;
                let mut max_abs = 0.0f32;
                let mut max_rel = 0.0f32;
                for (&g, &e) in got.iter().zip(&ref_y) {
                    let diff = (g - e).abs();
                    max_abs = max_abs.max(diff);
                    max_rel = max_rel.max(diff / e.abs().max(1.0));
                }
                assert!(
                    max_rel < 1e-3,
                    "g4_bf16_gemm_dec mismatch rows={rows} N={n_out} K={k_dim} f32={x_is_f32}: max_abs={max_abs} max_rel={max_rel}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn g4_ag_sampling_bit_exact_parity_test() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = G4Kernels::global(&dev)?;
        k.bind_ctx()?;

        const V: usize = 24 * 256; // 6144: evenly divisible by 1, 2, 3, 4, 6, 8
        const ROWS: usize = 7; // odd row count exercises rows_aligned rounding to 8
        const SOFTCAP: f32 = 30.0;
        let rows_aligned = (ROWS + 1) & !1;

        let mut rng = 0x55AA_33CC_7788_9911u64;
        let mut nxt = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 20.0 - 10.0
        };
        let mut full_logits: Vec<f32> = (0..ROWS * V).map(|_| nxt()).collect();
        // Inject exact equal-value tie across shard boundaries on row 0 (lowest global id must win!)
        full_logits[0 * V + 1025] = 42.0;
        full_logits[0 * V + 5120] = 42.0;

        let modes: &[(&str, Vec<f32>, Vec<f32>, Vec<i32>, bool)] = &[
            ("greedy", vec![0.0; ROWS], vec![1.0; ROWS], vec![0; ROWS], false),
            ("gumbel_unfiltered", vec![0.8; ROWS], vec![1.0; ROWS], vec![0; ROWS], false),
            ("topk_topp", vec![1.0; ROWS], vec![0.95; ROWS], vec![64; ROWS], true),
        ];
        let seeds: Vec<u64> = (0..ROWS).map(|r| 0x1000_0000_0000_0001u64 + r as u64 * 17).collect();
        let d_seeds = dev.htod_sync_copy(&seeds)?;

        for &(label, ref temps, ref top_ps, ref top_ks, filtered) in modes {
            let d_t = dev.htod_sync_copy(temps)?;
            let d_tp = dev.htod_sync_copy(top_ps)?;
            let d_tk = dev.htod_sync_copy(top_ks)?;
            let mut ref_ids: Option<Vec<u32>> = None;

            for &world in &[1usize, 2, 3, 4, 6, 8] {
                let vn = V / world;
                let k_cap = 64usize;
                let rec_words = if filtered { world * ROWS * k_cap * 2 } else { world * rows_aligned * 2 };
                let d_rec = dev.alloc_zeros::<u32>(rec_words)?;
                let d_out = dev.alloc_zeros::<u32>(ROWS)?;

                // Simulate all `world` ranks writing their contiguous slice into `d_rec` (exact 1-RTT AG layout!)
                for rank in 0..world {
                    let v0 = rank * vn;
                    let mut shard = vec![0.0f32; ROWS * vn];
                    for r in 0..ROWS {
                        shard[r * vn..(r + 1) * vn].copy_from_slice(&full_logits[r * V + v0..r * V + v0 + vn]);
                    }
                    let d_shard = dev.htod_sync_copy(&shard)?;
                    if filtered {
                        k.launch(
                            "g4_softcap_topk_part_ag",
                            (ROWS as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&d_shard)).v(dp(&d_rec))
                                .v(ROWS as i32).v(vn as i32).v(v0 as i32)
                                .v(rank as i32).v(k_cap as i32).v(SOFTCAP),
                        )?;
                    } else {
                        k.launch(
                            "g4_softcap_sample_part_ag",
                            (ROWS as u32, 1, 1), (256, 1, 1), 0,
                            KArgs::new()
                                .v(dp(&d_shard)).v(dp(&d_t)).v(dp(&d_seeds)).v(dp(&d_rec))
                                .v(ROWS as i32).v(rows_aligned as i32).v(vn as i32).v(v0 as i32)
                                .v(rank as i32).v(SOFTCAP),
                        )?;
                    }
                }
                if filtered {
                    k.launch(
                        "g4_topk_topp_sample_ag",
                        (ROWS as u32, 1, 1), (512, 1, 1), 0,
                        KArgs::new()
                            .v(dp(&d_rec)).v(dp(&d_t)).v(dp(&d_tp)).v(0u64).v(dp(&d_tk)).v(dp(&d_seeds))
                            .v(dp(&d_out)).v(ROWS as i32).v(world as i32).v(k_cap as i32),
                    )?;
                } else {
                    k.launch(
                        "g4_sample_pick_ag",
                        (ROWS.div_ceil(32) as u32, 1, 1), (32, 1, 1), 0,
                        KArgs::new().v(dp(&d_rec)).v(dp(&d_out)).v(ROWS as i32).v(rows_aligned as i32).v(world as i32),
                    )?;
                }
                k.sync()?;
                let got = dev.dtoh_sync_copy(&d_out)?;
                if label == "greedy" {
                    assert_eq!(got[0], 1025, "tie-break must pick lowest global id on world={world}");
                }
                if let Some(ref expected) = ref_ids {
                    assert_eq!(&got, expected, "1-RTT AG sampling mismatch mode={label} world={world}");
                } else {
                    ref_ids = Some(got);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn g4_dflash_batched_kernels_and_pacer_parity_test() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = G4Kernels::global(&dev)?;
        k.bind_ctx()?;

        // 1. G4PrefillPacer pinned async H2D & D2H roundtrip across all 4 ring slots
        let mut pacer = G4PrefillPacer::new(&dev)?;
        let d_ids = dev.alloc_zeros::<u32>(32)?;
        let d_pos = dev.alloc_zeros::<i32>(32)?;
        let d_lane = dev.alloc_zeros::<i32>(32)?;
        let d_dlo = dev.alloc_zeros::<i32>(16)?;
        let d_dlen = dev.alloc_zeros::<i32>(16)?;
        for iter in 0..8usize {
            let slot = pacer.next_slot();
            let ids: Vec<u32> = (0..16).map(|i| (iter * 100 + i) as u32).collect();
            let pos: Vec<i32> = (0..16).map(|i| (iter * 50 + i) as i32).collect();
            let ln: Vec<i32> = (0..16).map(|i| (i % 4) as i32).collect();
            pacer.upload_tok_ids(k, slot, &ids, dp(&d_ids))?;
            pacer.upload_row_pos(k, slot, &pos, dp(&d_pos))?;
            pacer.upload_row_lane(k, slot, &ln, dp(&d_lane))?;
            pacer.upload_dflash_ctx(k, &[0, 4, 8, 12], &[10, 20, 30, 40], dp(&d_dlo), dp(&d_dlen))?;
            let read_back = pacer.read_sample_out(k, dp(&d_ids), 16)?;
            assert_eq!(read_back, ids, "G4PrefillPacer roundtrip failed at iter={iter}");
        }

        // 2. g4_dflash_gather_taps & g4_dflash_extract_draft_hidden exact CPU parity
        let k_in = 384usize;
        let fc_k0 = 64usize;
        let fc_k_loc = 128usize;
        let total_rows = 10usize;
        let src_taps: Vec<u16> = (0..total_rows * k_in).map(|i| ((i * 7 + 3) & 0x7FFF) as u16).collect();
        let src_idx = vec![7i32, 2, 9, 0];
        let d_tsrc = dev.htod_sync_copy(&src_taps)?;
        let d_sidx = dev.htod_sync_copy(&src_idx)?;
        let d_tdst = dev.alloc_zeros::<u16>(src_idx.len() * fc_k_loc)?;
        k.launch(
            "g4_dflash_gather_taps",
            (fc_k_loc.div_ceil(256) as u32, src_idx.len() as u32, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_tsrc)).v(dp(&d_sidx)).v(dp(&d_tdst))
                .v(src_idx.len() as i32).v(k_in as i32).v(fc_k0 as i32).v(fc_k_loc as i32),
        )?;
        k.sync()?;
        let got_taps = dev.dtoh_sync_copy(&d_tdst)?;
        for (r, &sr) in src_idx.iter().enumerate() {
            let exp = &src_taps[sr as usize * k_in + fc_k0..sr as usize * k_in + fc_k0 + fc_k_loc];
            assert_eq!(&got_taps[r * fc_k_loc..(r + 1) * fc_k_loc], exp);
        }

        let n_lanes_ex = 4usize;
        let blk_ex = 8usize;
        let dim_ex = 128usize;
        let blk_h: Vec<f32> = (0..n_lanes_ex * blk_ex * dim_ex).map(|i| i as f32 * 0.25).collect();
        let d_bh = dev.htod_sync_copy(&blk_h)?;
        let d_oh = dev.alloc_zeros::<f32>(n_lanes_ex * (blk_ex - 1) * dim_ex)?;
        k.launch(
            "g4_dflash_extract_draft_hidden",
            (dim_ex.div_ceil(256) as u32, (n_lanes_ex * (blk_ex - 1)) as u32, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_bh)).v(dp(&d_oh)).v(n_lanes_ex as i32).v(blk_ex as i32).v(dim_ex as i32),
        )?;
        k.sync()?;
        let got_oh = dev.dtoh_sync_copy(&d_oh)?;
        for li in 0..n_lanes_ex {
            for j in 0..(blk_ex - 1) {
                let dst_r = li * (blk_ex - 1) + j;
                let src_r = li * blk_ex + (j + 1);
                assert_eq!(
                    &got_oh[dst_r * dim_ex..(dst_r + 1) * dim_ex],
                    &blk_h[src_r * dim_ex..(src_r + 1) * dim_ex],
                );
            }
        }

        // 3. Multi-lane batched DFlash attention + QK-RoPE + DFlash2 conv: zero cross-lane interference!
        //    Verify packed n_lanes=4 (block_sz=4, 16 rows) matches n_lanes=1 solo BIT-EXACTLY for both HD=128 and HD=256!
        let mut rng = 0xDEAD_BEEF_1357_2468u64;
        let mut nxt = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let max_lanes = 8usize;
        let active_lanes = [1usize, 3, 5, 7];
        let block_sz = 4usize;
        let ctx_cap = 32usize;
        let nq = 8usize;
        let nkv = 2usize;

        for &hd in &[128usize, 256usize] {
            let total_rows = active_lanes.len() * block_sz;
            let q_in: Vec<f32> = (0..total_rows * nq * hd).map(|_| nxt()).collect();
            let k_in: Vec<f32> = (0..total_rows * nkv * hd).map(|_| nxt()).collect();
            let v_in: Vec<f32> = (0..total_rows * nkv * hd).map(|_| nxt()).collect();
            let qn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0 + 0.1 * nxt()).to_bits()).collect();
            let kn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0 + 0.1 * nxt()).to_bits()).collect();
            let inv_f: Vec<f32> = (0..hd / 2).map(|j| 10000.0f32.powf(-(2.0 * j as f32) / hd as f32)).collect();
            let ctx_k: Vec<u16> = (0..max_lanes * ctx_cap * nkv * hd).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let ctx_v: Vec<u16> = (0..max_lanes * ctx_cap * nkv * hd).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let mut lane_lo = vec![0i32; max_lanes];
            let mut lane_len = vec![0i32; max_lanes];
            let mut row_pos = Vec::with_capacity(total_rows);
            let mut row_lane = Vec::with_capacity(total_rows);
            for (li, &lane_id) in active_lanes.iter().enumerate() {
                let clen = 6 + li * 5;
                lane_lo[lane_id] = (li * 2) as i32;
                lane_len[lane_id] = clen as i32;
                for b in 0..block_sz {
                    row_pos.push((clen + b) as i32);
                    row_lane.push(lane_id as i32);
                }
            }

            let d_qn = dev.htod_sync_copy(&qn)?;
            let d_kn = dev.htod_sync_copy(&kn)?;
            let d_inv = dev.htod_sync_copy(&inv_f)?;
            let d_ck = dev.htod_sync_copy(&ctx_k)?;
            let d_cv = dev.htod_sync_copy(&ctx_v)?;
            let d_lo = dev.htod_sync_copy(&lane_lo)?;
            let d_len = dev.htod_sync_copy(&lane_len)?;

            // Batched launch across all 4 active lanes simultaneously
            let d_qb = dev.htod_sync_copy(&q_in)?;
            let d_kb = dev.htod_sync_copy(&k_in)?;
            let d_vb = dev.htod_sync_copy(&v_in)?;
            let d_rpb = dev.htod_sync_copy(&row_pos)?;
            let d_rlb = dev.htod_sync_copy(&row_lane)?;
            let d_ob = dev.alloc_zeros::<f32>(total_rows * nq * hd)?;
            let rope_k = if hd == 128 { "g4_dflash_qk_rope_batch_hd128" } else { "g4_dflash_qk_rope_batch_hd256" };
            let attn_k = if hd == 128 { "g4_dflash_attn_batch_hd128" } else { "g4_dflash_attn_batch_hd256" };
            let scale = 1.0f32 / (hd as f32).sqrt();
            k.launch(
                rope_k, ((nq + nkv) as u32, total_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_qb)).v(dp(&d_kb)).v(dp(&d_vb)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                    .v(dp(&d_rpb)).v(dp(&d_rlb)).v(0u64).v(0u64)
                    .v(total_rows as i32).v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(0i32).v(1e-6f32),
            )?;
            k.launch(
                attn_k, (nq as u32, total_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_qb)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_kb)).v(dp(&d_vb))
                    .v(dp(&d_rlb)).v(dp(&d_lo)).v(dp(&d_len)).v(dp(&d_ob))
                    .v(total_rows as i32).v(block_sz as i32).v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(scale),
            )?;
            k.sync()?;
            let got_batch = dev.dtoh_sync_copy(&d_ob)?;

            // Compare each lane slice against an isolated solo (1-lane) launch -> MUST BE BIT-EXACT!
            for (li, _) in active_lanes.iter().enumerate() {
                let r0 = li * block_sz;
                let d_qs = dev.htod_sync_copy(&q_in[r0 * nq * hd..(r0 + block_sz) * nq * hd])?;
                let d_ks = dev.htod_sync_copy(&k_in[r0 * nkv * hd..(r0 + block_sz) * nkv * hd])?;
                let d_vs = dev.htod_sync_copy(&v_in[r0 * nkv * hd..(r0 + block_sz) * nkv * hd])?;
                let d_rps = dev.htod_sync_copy(&row_pos[r0..r0 + block_sz])?;
                let d_rls = dev.htod_sync_copy(&row_lane[r0..r0 + block_sz])?;
                let d_os = dev.alloc_zeros::<f32>(block_sz * nq * hd)?;
                k.launch(
                    rope_k, ((nq + nkv) as u32, block_sz as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_qs)).v(dp(&d_ks)).v(dp(&d_vs)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                        .v(dp(&d_rps)).v(dp(&d_rls)).v(0u64).v(0u64)
                        .v(block_sz as i32).v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(0i32).v(1e-6f32),
                )?;
                k.launch(
                    attn_k, (nq as u32, block_sz as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_qs)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_ks)).v(dp(&d_vs))
                        .v(dp(&d_rls)).v(dp(&d_lo)).v(dp(&d_len)).v(dp(&d_os))
                        .v(block_sz as i32).v(block_sz as i32).v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(scale),
                )?;
                k.sync()?;
                let got_solo = dev.dtoh_sync_copy(&d_os)?;
                assert_eq!(
                    &got_batch[r0 * nq * hd..(r0 + block_sz) * nq * hd],
                    &got_solo[..],
                    "batched DFlash attn mismatch vs solo at HD={hd} lane_idx={li}"
                );
            }
        }

        // 4. g4_dflash2_conv_batch: zero cross-block leakage across 4 lanes x block_sz=4
        let c_dim = 256usize;
        let c_grp = 16usize;
        let c_ng = c_dim / c_grp;
        let c_rows = active_lanes.len() * block_sz;
        let cx: Vec<f32> = (0..c_rows * c_dim).map(|_| nxt()).collect();
        let cbk: Vec<u16> = (0..4 * c_dim).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
        let cdk: Vec<f32> = (0..c_rows * 4 * c_ng).map(|_| nxt()).collect();
        let d_cx = dev.htod_sync_copy(&cx)?;
        let d_cbk = dev.htod_sync_copy(&cbk)?;
        let d_cdk = dev.htod_sync_copy(&cdk)?;
        let d_co = dev.alloc_zeros::<f32>(c_rows * c_dim)?;
        k.launch(
            "g4_dflash2_conv_batch",
            (c_dim.div_ceil(256) as u32, c_rows as u32, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_cx)).v(dp(&d_cbk)).v(dp(&d_cdk)).v(dp(&d_co))
                .v(c_rows as i32).v(block_sz as i32).v(c_dim as i32).v(c_grp as i32),
        )?;
        k.sync()?;
        let got_cb = dev.dtoh_sync_copy(&d_co)?;
        for li in 0..active_lanes.len() {
            let r0 = li * block_sz;
            let d_s_x = dev.htod_sync_copy(&cx[r0 * c_dim..(r0 + block_sz) * c_dim])?;
            let d_s_dk = dev.htod_sync_copy(&cdk[r0 * 4 * c_ng..(r0 + block_sz) * 4 * c_ng])?;
            let d_s_o = dev.alloc_zeros::<f32>(block_sz * c_dim)?;
            k.launch(
                "g4_dflash2_conv_batch",
                (c_dim.div_ceil(256) as u32, block_sz as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_s_x)).v(dp(&d_cbk)).v(dp(&d_s_dk)).v(dp(&d_s_o))
                    .v(block_sz as i32).v(block_sz as i32).v(c_dim as i32).v(c_grp as i32),
            )?;
            k.sync()?;
            let got_cs = dev.dtoh_sync_copy(&d_s_o)?;
            assert_eq!(
                &got_cb[r0 * c_dim..(r0 + block_sz) * c_dim],
                &got_cs[..],
                "g4_dflash2_conv_batch cross-block leakage at lane_idx={li}"
            );
        }
        Ok(())
    }

    #[test]
    fn g4_phase1b_tc_kernels_parity_test() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = G4Kernels::global(&dev)?;
        k.bind_ctx()?;

        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        let mut nxt = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 1.4 - 0.7
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };

        // 0. sliding_tc_tile_rows alignment check
        let b16 = [1u32; 16];
        let b8 = [1u32; 8];
        let b4 = [1u32; 4];
        let b3 = [1u32; 3];
        let b5 = [1u32; 5];
        assert_eq!(sliding_tc_tile_rows(&[(0, &b16)], 48), 16);
        assert_eq!(sliding_tc_tile_rows(&[(0, &b16), (1, &b16)], 48), 16);
        assert_eq!(sliding_tc_tile_rows(&[(0, &b8), (1, &b8), (2, &b8), (3, &b8)], 48), 8);
        assert_eq!(sliding_tc_tile_rows(&[(0, &b4), (1, &b4), (2, &b4), (3, &b4)], 48), 4);
        assert_eq!(sliding_tc_tile_rows(&[(0, &b3), (1, &b5)], 48), 3); // tiles [0..3]=L0, [3..6]=L1, [6..8]=L1 -> aligned!
        assert_eq!(sliding_tc_tile_rows(&[(0, &b3), (1, &b5), (2, &b3)], 48), 0); // no tr>=2 avoids crossing boundaries

        // 1. L2-Superblocked Global Prefill (`g4_attn_prefill_tc_{bf12,fp8}_hd512_sb`) vs single-pass TC
        //    Tests pos0=137, rows=311 across 4 superblocks (sb_tiles=4 -> 128 tok/SB), exercising
        //    is_first, middle, is_last, causal boundary inside SB, AND ti_lo >= ti_end early-out!
        {
            let hd = 512usize;
            let nq = 8usize;
            let nkv = 2usize;
            let total_seq = 500usize;
            let pos0 = 137usize;
            let rows = 311usize;
            let kv_cap = 512usize;
            let q2kv: Vec<i32> = (0..nq).map(|h| (h / (nq / nkv)) as i32).collect();
            let q_in: Vec<f32> = (0..total_seq * nq * hd).map(|_| nxt()).collect();
            let k_in: Vec<f32> = (0..total_seq * nkv * hd).map(|_| nxt()).collect();
            let v_in: Vec<f32> = (0..total_seq * nkv * hd).map(|_| nxt()).collect();
            let qn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0).to_bits()).collect();
            let kn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0).to_bits()).collect();
            let inv: Vec<f32> = (0..hd / 2).map(|j| 1_000_000.0f32.powf(-(2.0 * j as f32) / hd as f32)).collect();
            let pos_all: Vec<i32> = (0..total_seq as i32).collect();
            let lane_all = vec![0i32; total_seq];

            let d_qi = dev.htod_sync_copy(&q_in)?;
            let d_ki = dev.htod_sync_copy(&k_in)?;
            let d_vi = dev.htod_sync_copy(&v_in)?;
            let d_qn = dev.htod_sync_copy(&qn)?;
            let d_kn = dev.htod_sync_copy(&kn)?;
            let d_inv = dev.htod_sync_copy(&inv)?;
            let d_pos = dev.htod_sync_copy(&pos_all)?;
            let d_lane = dev.htod_sync_copy(&lane_all)?;
            let d_q2kv = dev.htod_sync_copy(&q2kv)?;

            // BF12 KV
            let d_qb = dev.alloc_zeros::<f32>(total_seq * nq * hd)?;
            let d_kb = dev.alloc_zeros::<u8>(kv_cap * nkv * 768)?;
            let d_kbb = dev.alloc_zeros::<u8>(kv_cap * nkv)?;
            let d_vb = dev.alloc_zeros::<u8>(kv_cap * nkv * 768)?;
            let d_vbb = dev.alloc_zeros::<u8>(kv_cap * nkv)?;
            k.launch(
                "g4_qkv_rope_kv_bf12_hd512",
                ((nq + 2 * nkv) as u32, total_seq as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_qi)).v(dp(&d_ki)).v(dp(&d_vi)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(dp(&d_qb)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(total_seq as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(0i32).v(128i32).v(1e-6f32),
            )?;
            // FP8 KV
            let d_qf = dev.alloc_zeros::<f32>(total_seq * nq * hd)?;
            let d_kf = dev.alloc_zeros::<u8>(kv_cap * nkv * hd)?;
            let d_kfs = dev.alloc_zeros::<f32>(kv_cap * nkv)?;
            let d_vf = dev.alloc_zeros::<u8>(kv_cap * nkv * hd)?;
            let d_vfs = dev.alloc_zeros::<f32>(kv_cap * nkv)?;
            k.launch(
                "g4_qkv_rope_kv_fp8_hd512",
                ((nq + 2 * nkv) as u32, total_seq as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_qi)).v(dp(&d_ki)).v(dp(&d_vi)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                    .v(dp(&d_pos)).v(dp(&d_lane)).v(dp(&d_qf)).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                    .v(total_seq as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(0i32).v(128i32).v(1e-6f32),
            )?;

            let q_off = (pos0 * nq * hd * 4) as u64;
            let br_t = 48 / (nq / nkv);
            let n_tiles_all = (pos0 + rows - 1) / 32 + 1;
            let d_ref = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let d_sb = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let d_lse = dev.alloc_zeros::<f32>(rows * nq * 2)?;

            // BF12 reference vs 4-tile superblocked
            k.launch(
                "g4_attn_prefill_tc_bf12_hd512",
                (rows.div_ceil(br_t) as u32, nkv as u32, 1), (384, 1, 1), 83_968,
                KArgs::new().v(dp(&d_qb) + q_off).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(dp(&d_q2kv)).v(dp(&d_ref)).v(rows as i32).v(nq as i32).v(nkv as i32)
                    .v(kv_cap as i32).v(pos0 as i32).v(0i32),
            )?;
            let mut ti_lo = 0usize;
            while ti_lo < n_tiles_all {
                let ti_hi = (ti_lo + 4).min(n_tiles_all);
                k.launch(
                    "g4_attn_prefill_tc_bf12_hd512_sb",
                    (rows.div_ceil(br_t) as u32, nkv as u32, 1), (384, 1, 1), 83_968,
                    KArgs::new().v(dp(&d_qb) + q_off).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                        .v(dp(&d_q2kv)).v(dp(&d_sb)).v(dp(&d_lse))
                        .v(rows as i32).v(nq as i32).v(nkv as i32)
                        .v(kv_cap as i32).v(pos0 as i32).v(0i32)
                        .v(ti_lo as i32).v(ti_hi as i32).v(i32::from(ti_lo == 0)).v(i32::from(ti_hi == n_tiles_all)),
                )?;
                ti_lo = ti_hi;
            }
            k.sync()?;
            let r_bf12 = dev.dtoh_sync_copy(&d_ref)?;
            let g_bf12 = dev.dtoh_sync_copy(&d_sb)?;
            let c_bf12 = cos_sim(&r_bf12, &g_bf12);
            let max_d_bf12 = r_bf12.iter().zip(&g_bf12).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(c_bf12 >= 0.999999 && max_d_bf12 < 1e-4, "BF12 SB prefill mismatch: cos={c_bf12:.7} max={max_d_bf12:.3e}");

            // FP8 reference vs 4-tile superblocked
            k.launch(
                "g4_attn_prefill_tc_fp8_hd512",
                (rows.div_ceil(br_t) as u32, nkv as u32, 1), (384, 1, 1), 73_728,
                KArgs::new().v(dp(&d_qf) + q_off).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                    .v(dp(&d_q2kv)).v(dp(&d_ref)).v(rows as i32).v(nq as i32).v(nkv as i32)
                    .v(kv_cap as i32).v(pos0 as i32).v(0i32),
            )?;
            let mut ti_lo = 0usize;
            while ti_lo < n_tiles_all {
                let ti_hi = (ti_lo + 4).min(n_tiles_all);
                k.launch(
                    "g4_attn_prefill_tc_fp8_hd512_sb",
                    (rows.div_ceil(br_t) as u32, nkv as u32, 1), (384, 1, 1), 73_728,
                    KArgs::new().v(dp(&d_qf) + q_off).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                        .v(dp(&d_q2kv)).v(dp(&d_sb)).v(dp(&d_lse))
                        .v(rows as i32).v(nq as i32).v(nkv as i32)
                        .v(kv_cap as i32).v(pos0 as i32).v(0i32)
                        .v(ti_lo as i32).v(ti_hi as i32).v(i32::from(ti_lo == 0)).v(i32::from(ti_hi == n_tiles_all)),
                )?;
                ti_lo = ti_hi;
            }
            k.sync()?;
            let r_fp8 = dev.dtoh_sync_copy(&d_ref)?;
            let g_fp8 = dev.dtoh_sync_copy(&d_sb)?;
            let c_fp8 = cos_sim(&r_fp8, &g_fp8);
            let max_d_fp8 = r_fp8.iter().zip(&g_fp8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(c_fp8 >= 0.999999 && max_d_fp8 < 1e-4, "FP8 SB prefill mismatch: cos={c_fp8:.7} max={max_d_fp8:.3e}");

            // 2. Wide 64-Q-row Global TC Split-KV Decode (`g4_attn_dec_tc_bf12_hd512_q2`) vs `g4_attn_dec_tc_bf12_hd512`
            //    Tests TP8 geometry (nq=4, nkv=1, g=4, br_t2=16) on rows=16!
            let dec_rows = 16usize;
            let d_nq = 4usize;
            let d_nkv = 1usize;
            let d_q2kv_tp8 = dev.htod_sync_copy(&vec![0i32; d_nq])?;
            let q_dec: Vec<f32> = (0..dec_rows * d_nq * hd).map(|_| nxt()).collect();
            let p_dec: Vec<i32> = (0..dec_rows).map(|i| (total_seq - dec_rows + i) as i32).collect();
            let l_dec = vec![0i32; dec_rows];
            let d_qd = dev.htod_sync_copy(&q_dec)?;
            let d_pd = dev.htod_sync_copy(&p_dec)?;
            let d_ld = dev.htod_sync_copy(&l_dec)?;
            let n_sp1 = 24i32;
            let n_sp2 = 48i32;
            let d_po = dev.alloc_zeros::<f32>(48 * dec_rows * d_nq * hd)?;
            let d_pl = dev.alloc_zeros::<f32>(48 * dec_rows * d_nq * 2)?;
            let d_o1 = dev.alloc_zeros::<f32>(dec_rows * d_nq * hd)?;
            let d_o2 = dev.alloc_zeros::<f32>(dec_rows * d_nq * hd)?;
            k.launch(
                "g4_attn_dec_tc_bf12_hd512",
                (2u32, d_nkv as u32, n_sp1 as u32), (256, 1, 1), 77_824,
                KArgs::new().v(dp(&d_qd)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(dp(&d_pd)).v(dp(&d_ld)).v(dp(&d_q2kv_tp8)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(dec_rows as i32).v(d_nq as i32).v(nkv as i32).v(kv_cap as i32).v(n_sp1),
            )?;
            k.launch(
                "g4_attn_combine_hd512",
                (d_nq as u32, dec_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_o1)).v(dec_rows as i32).v(d_nq as i32).v(n_sp1),
            )?;
            k.launch(
                "g4_attn_dec_tc_bf12_hd512_q2",
                (1u32, d_nkv as u32, n_sp2 as u32), (256, 1, 1), 77_824,
                KArgs::new().v(dp(&d_qd)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(dp(&d_pd)).v(dp(&d_ld)).v(dp(&d_q2kv_tp8)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(dec_rows as i32).v(d_nq as i32).v(nkv as i32).v(kv_cap as i32).v(n_sp2),
            )?;
            k.launch(
                "g4_attn_combine_hd512",
                (d_nq as u32, dec_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_o2)).v(dec_rows as i32).v(d_nq as i32).v(n_sp2),
            )?;
            k.sync()?;
            let o1 = dev.dtoh_sync_copy(&d_o1)?;
            let o2 = dev.dtoh_sync_copy(&d_o2)?;
            let c_q2 = cos_sim(&o1, &o2);
            let max_d_q2 = o1.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(c_q2 >= 0.99999 && max_d_q2 < 5e-4, "BF12 q2 decode mismatch: cos={c_q2:.7} max={max_d_q2:.3e}");
            println!("G4_P1B_GLOBAL_OK: bf12_sb_cos={c_bf12:.7} fp8_sb_cos={c_fp8:.7} q2_cos={c_q2:.7}");
        }

        // 3. Sliding TC Split-KV Decode/Verify (`g4_attn_dec_tc_{bf12,fp8}_hd256`) vs scalar `g4_attn_dec_*_hd256`
        //    Tests multi-lane 4x8 (rows=32, tile_rows=8) WITH sliding ring wrap-around (`pos > kv_cap`)!
        {
            let hd = 256usize;
            let nq = 4usize;
            let nkv = 2usize;
            let sw = 128i32;
            let kv_cap = 160usize;
            let max_lanes = 4usize;
            let q2kv: Vec<i32> = (0..nq).map(|h| (h / (nq / nkv)) as i32).collect();
            let qn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0).to_bits()).collect();
            let kn: Vec<u16> = (0..hd).map(|_| half::bf16::from_f32(1.0).to_bits()).collect();
            let inv: Vec<f32> = (0..hd / 2).map(|j| 10_000.0f32.powf(-(2.0 * j as f32) / hd as f32)).collect();

            let d_qn = dev.htod_sync_copy(&qn)?;
            let d_kn = dev.htod_sync_copy(&kn)?;
            let d_inv = dev.htod_sync_copy(&inv)?;
            let d_q2kv = dev.htod_sync_copy(&q2kv)?;

            let d_kb = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv * 384)?;
            let d_kbb = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv)?;
            let d_vb = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv * 384)?;
            let d_vbb = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv)?;
            let d_kf = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv * hd)?;
            let d_kfs = dev.alloc_zeros::<f32>(max_lanes * kv_cap * nkv)?;
            let d_vf = dev.alloc_zeros::<u8>(max_lanes * kv_cap * nkv * hd)?;
            let d_vfs = dev.alloc_zeros::<f32>(max_lanes * kv_cap * nkv)?;

            // Populate each of 4 lanes past kv_cap=160 so sliding ring wraps around!
            let lane_lens = [190usize, 210, 175, 225];
            let mut dec_q = Vec::new();
            let mut dec_pos = Vec::new();
            let mut dec_lane = Vec::new();
            for (li, &len) in lane_lens.iter().enumerate() {
                let qi: Vec<f32> = (0..len * nq * hd).map(|_| nxt()).collect();
                let ki: Vec<f32> = (0..len * nkv * hd).map(|_| nxt()).collect();
                let vi: Vec<f32> = (0..len * nkv * hd).map(|_| nxt()).collect();
                let pos: Vec<i32> = (0..len as i32).collect();
                let ln = vec![li as i32; len];
                let d_qi = dev.htod_sync_copy(&qi)?;
                let d_ki = dev.htod_sync_copy(&ki)?;
                let d_vi = dev.htod_sync_copy(&vi)?;
                let d_p = dev.htod_sync_copy(&pos)?;
                let d_l = dev.htod_sync_copy(&ln)?;
                let d_qo = dev.alloc_zeros::<f32>(len * nq * hd)?;
                k.launch(
                    "g4_qkv_rope_kv_bf12_hd256",
                    ((nq + 2 * nkv) as u32, len as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_qi)).v(dp(&d_ki)).v(dp(&d_vi)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                        .v(dp(&d_p)).v(dp(&d_l)).v(dp(&d_qo)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                        .v(len as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(hd as i32).v(1e-6f32),
                )?;
                k.launch(
                    "g4_qkv_rope_kv_fp8_hd256",
                    ((nq + 2 * nkv) as u32, len as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_qi)).v(dp(&d_ki)).v(dp(&d_vi)).v(dp(&d_qn)).v(dp(&d_kn)).v(dp(&d_inv))
                        .v(dp(&d_p)).v(dp(&d_l)).v(dp(&d_qo)).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                        .v(len as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(hd as i32).v(1e-6f32),
                )?;
                k.sync()?;
                let q_post = dev.dtoh_sync_copy(&d_qo)?;
                dec_q.extend_from_slice(&q_post[(len - 8) * nq * hd..]);
                for j in (len - 8)..len {
                    dec_pos.push(j as i32);
                    dec_lane.push(li as i32);
                }
            }
            let rows = 32usize;
            let tile_rows = 8usize;
            let n_sp = 6i32;
            let d_dq = dev.htod_sync_copy(&dec_q)?;
            let d_dp = dev.htod_sync_copy(&dec_pos)?;
            let d_dl = dev.htod_sync_copy(&dec_lane)?;
            let d_po = dev.alloc_zeros::<f32>(8 * rows * nq * hd)?;
            let d_pl = dev.alloc_zeros::<f32>(8 * rows * nq * 2)?;
            let d_ref = dev.alloc_zeros::<f32>(rows * nq * hd)?;
            let d_tc = dev.alloc_zeros::<f32>(rows * nq * hd)?;

            // BF12 sliding scalar vs TC
            k.launch(
                "g4_attn_dec_bf12_hd256",
                (nq as u32, rows as u32, 8), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_dq)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(dp(&d_dp)).v(dp(&d_dl)).v(dp(&d_q2kv)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(8i32),
            )?;
            k.launch(
                "g4_attn_combine_hd256",
                (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_ref)).v(rows as i32).v(nq as i32).v(8i32),
            )?;
            k.launch(
                "g4_attn_dec_tc_bf12_hd256",
                ((rows / tile_rows) as u32, nkv as u32, n_sp as u32), (192, 1, 1), 32_768,
                KArgs::new().v(dp(&d_dq)).v(dp(&d_kb)).v(dp(&d_kbb)).v(dp(&d_vb)).v(dp(&d_vbb))
                    .v(dp(&d_dp)).v(dp(&d_dl)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(tile_rows as i32).v(n_sp),
            )?;
            k.launch(
                "g4_attn_combine_hd256",
                (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_tc)).v(rows as i32).v(nq as i32).v(n_sp),
            )?;
            k.sync()?;
            let rb = dev.dtoh_sync_copy(&d_ref)?;
            let tb = dev.dtoh_sync_copy(&d_tc)?;
            let cb = cos_sim(&rb, &tb);
            assert!(cb >= 0.9999, "BF12 sliding TC decode mismatch: cos={cb:.6}");

            // FP8 sliding scalar vs TC
            k.launch(
                "g4_attn_dec_fp8_hd256",
                (nq as u32, rows as u32, 8), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_dq)).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                    .v(dp(&d_dp)).v(dp(&d_dl)).v(dp(&d_q2kv)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(8i32),
            )?;
            k.launch(
                "g4_attn_combine_hd256",
                (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_ref)).v(rows as i32).v(nq as i32).v(8i32),
            )?;
            k.launch(
                "g4_attn_dec_tc_fp8_hd256",
                ((rows / tile_rows) as u32, nkv as u32, n_sp as u32), (192, 1, 1), 28_672,
                KArgs::new().v(dp(&d_dq)).v(dp(&d_kf)).v(dp(&d_kfs)).v(dp(&d_vf)).v(dp(&d_vfs))
                    .v(dp(&d_dp)).v(dp(&d_dl)).v(dp(&d_po)).v(dp(&d_pl))
                    .v(rows as i32).v(nq as i32).v(nkv as i32).v(kv_cap as i32).v(sw).v(tile_rows as i32).v(n_sp),
            )?;
            k.launch(
                "g4_attn_combine_hd256",
                (nq as u32, rows as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_tc)).v(rows as i32).v(nq as i32).v(n_sp),
            )?;
            k.sync()?;
            let rf = dev.dtoh_sync_copy(&d_ref)?;
            let tf = dev.dtoh_sync_copy(&d_tc)?;
            let cf = cos_sim(&rf, &tf);
            assert!(cf >= 0.9999, "FP8 sliding TC decode mismatch: cos={cf:.6}");
            println!("G4_P1B_SLIDING_OK: bf12_sl_tc_cos={cb:.6} fp8_sl_tc_cos={cf:.6}");
        }

        // 4. DFlash TC Split-KV Attention (`g4_dflash_attn_tc_hd128` + `g4_attn_combine_hd128`)
        //    vs `g4_dflash_attn_batch_hd128` across TP8 (nq=8, nkv=1, g=8) for 1x16, 4x8, AND ctx_cnt=0!
        {
            let hd = 128usize;
            let nq = 8usize;
            let nkv = 1usize;
            let ctx_cap = 128usize;
            let max_lanes = 4usize;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let ctx_k: Vec<u16> = (0..max_lanes * ctx_cap * nkv * hd).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            let ctx_v: Vec<u16> = (0..max_lanes * ctx_cap * nkv * hd).map(|_| half::bf16::from_f32(nxt()).to_bits()).collect();
            // Lane 0: wrapped ring; Lane 1: ctx_cnt=0 edge case; Lane 2: non-multiple-of-32; Lane 3: full ring
            let lane_lo = vec![50i32, 0, 10, 100];
            let lane_len = vec![177i32, 0, 113, 228];
            let d_ck = dev.htod_sync_copy(&ctx_k)?;
            let d_cv = dev.htod_sync_copy(&ctx_v)?;
            let d_lo = dev.htod_sync_copy(&lane_lo)?;
            let d_len = dev.htod_sync_copy(&lane_len)?;

            for &(n_lanes, b, tile_rows, n_sp) in &[(1usize, 16usize, 8usize, 24i32), (4, 8, 8, 12)] {
                let total_rows = n_lanes * b;
                let q: Vec<f32> = (0..total_rows * nq * hd).map(|_| nxt()).collect();
                let bk: Vec<f32> = (0..total_rows * nkv * hd).map(|_| nxt()).collect();
                let bv: Vec<f32> = (0..total_rows * nkv * hd).map(|_| nxt()).collect();
                let mut rl = Vec::with_capacity(total_rows);
                for li in 0..n_lanes {
                    for _ in 0..b { rl.push(li as i32); }
                }
                let d_q = dev.htod_sync_copy(&q)?;
                let d_bk = dev.htod_sync_copy(&bk)?;
                let d_bv = dev.htod_sync_copy(&bv)?;
                let d_rl = dev.htod_sync_copy(&rl)?;
                let d_ref = dev.alloc_zeros::<f32>(total_rows * nq * hd)?;
                let d_tc = dev.alloc_zeros::<f32>(total_rows * nq * hd)?;
                let d_po = dev.alloc_zeros::<f32>(n_sp as usize * total_rows * nq * hd)?;
                let d_pl = dev.alloc_zeros::<f32>(n_sp as usize * total_rows * nq * 2)?;

                k.launch(
                    "g4_dflash_attn_batch_hd128",
                    (nq as u32, total_rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_q)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_bk)).v(dp(&d_bv))
                        .v(dp(&d_rl)).v(dp(&d_lo)).v(dp(&d_len)).v(dp(&d_ref))
                        .v(total_rows as i32).v(b as i32).v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(scale),
                )?;
                k.launch(
                    "g4_dflash_attn_tc_hd128",
                    ((total_rows / tile_rows) as u32, nkv as u32, n_sp as u32), (128, 1, 1), 16_384,
                    KArgs::new().v(dp(&d_q)).v(dp(&d_ck)).v(dp(&d_cv)).v(dp(&d_bk)).v(dp(&d_bv))
                        .v(dp(&d_rl)).v(dp(&d_lo)).v(dp(&d_len)).v(dp(&d_po)).v(dp(&d_pl))
                        .v(total_rows as i32).v(b as i32).v(tile_rows as i32)
                        .v(nq as i32).v(nkv as i32).v(ctx_cap as i32).v(n_sp).v(scale),
                )?;
                k.launch(
                    "g4_attn_combine_hd128",
                    (nq as u32, total_rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new().v(dp(&d_po)).v(dp(&d_pl)).v(dp(&d_tc)).v(total_rows as i32).v(nq as i32).v(n_sp),
                )?;
                k.sync()?;
                let rr = dev.dtoh_sync_copy(&d_ref)?;
                let rt = dev.dtoh_sync_copy(&d_tc)?;
                let cc = cos_sim(&rr, &rt);
                assert!(cc >= 0.9999, "DFlash TC hd128 mismatch ({n_lanes}x{b}): cos={cc:.6}");
                println!("G4_P1B_DFLASH_OK {n_lanes}x{b}: cos={cc:.6}");
            }
        }
        Ok(())
    }
}
