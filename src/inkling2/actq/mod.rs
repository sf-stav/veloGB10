//! Leg Q1: the expert-activation precision switch, `--inkling2-expert-act a16|native` (default `a16`).
//!
//!   * `a16` (default): K2's W4A16 / W8A16 experts — the exact checkpoint weights against f16 activations (what the
//!     transformers reference computes, up to its bf16 roundings), untouched by this module.
//!   * `native`: the pack-declared activation quantisation (`hf_quant_config.json` `required_activation_quantization`,
//!     enforced by the external reference SGLang): NVFP4 activations (block 16, e4m3 scales, per-token amax,
//!     `fouroversix_mae`) on layers 0-19 and MXFP8 activations (block 32, ue8m0) on 20-23, on the sm_121a
//!     block-scaled tensor cores (`mma .kind::mxf4nvf4` / `.kind::mxf8f6f4`), with the reference's expert-pipeline
//!     roundings (bf16 GEMM outputs, gamma before the down-projection quantiser, bf16 expert rows). The router, the
//!     MoE input / output (fp32) and everything outside the experts are the same in both modes.
//!
//! Files: [`cpu`] the quantisers' CPU model (bit-exact vs the reference's own kernels, fixture-gated);
//! [`layout`] the native weight layouts; [`probe`] `--probe-inkling2-actq` (GPU vs CPU / fixture / f64 GEMM checks,
//! timings) and `--probe-inkling2-logits` (teacher-forced logit dumps for the fidelity study).
//! Kernels: `kernels/gpu_inkling2/c0-c3_*.cuh`.

pub mod cpu;
pub mod layout;
pub mod probe;

use crate::ink2_launch;
use crate::inkling2::gpu::dptr;
use crate::inkling2::gpu::moe::{self, ExpertsDev, MoeLayerDev, MoeScratch, E, H, INTER, TOPK};
use crate::inkling2::pack::{ExpFmt, Inkling2Pack, P};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// The expert activation precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertAct { A16, Native }

static MODE: AtomicU8 = AtomicU8::new(0);
/// Wave 1 (C21/C39): opt-in intra-graph aux-stream overlap (`quant(x)` || `router + route + gamma`), default OFF (`0`)
/// because live 8x GB10 A/B showed 48-CTA fused router already saturates all 48 SMs (bit-exact parity verified, -0.6..-2.0% when on).
static AUX_OVERLAP: AtomicU8 = AtomicU8::new(0);

pub fn aux_overlap_on() -> bool { AUX_OVERLAP.load(Ordering::Relaxed) != 0 }

pub fn set_aux_overlap_from_args(args: &[String]) -> Result<bool> {
    let raw = crate::arg_value(args, "--aux-stream-overlap");
    let on = match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("on" | "1" | "true" | "yes") => true,
        None | Some("off" | "0" | "false" | "no") => false,
        Some(other) => bail!("--aux-stream-overlap {other}: expected on or off"),
    };
    AUX_OVERLAP.store(u8::from(on), Ordering::Relaxed);
    Ok(on)
}
/// Prefill expert tiles: 64 compact rows per CTA (0, default) or 128 (1; an expert's tile pair, one CTA per SM).
/// Measured on the loaded .11 (probe): NVFP4 64 = 1.22x a16, 128 = 1.00x; MXFP8 1.33x / 1.37x: 64 kept. The probe times both.
pub static PF_TILE128: AtomicU8 = AtomicU8::new(0);

/// Parse `--inkling2-expert-act a16|native` (absent = `a16` for Mini, `native` when `default_native` is true for
/// official NVFP4/MXFP8 Inkling-2-Small) and make it the process mode (read by the model loader).
pub fn set_mode_from_args(args: &[String]) -> Result<ExpertAct> {
    set_mode_from_args_for_pack(args, false)
}

pub fn set_mode_from_args_for_pack(args: &[String], default_native: bool) -> Result<ExpertAct> {
    let v = args.iter().position(|a| a == "--inkling2-expert-act").and_then(|i| args.get(i + 1)).map(|s| s.as_str());
    let m = match v {
        None => if default_native { ExpertAct::Native } else { ExpertAct::A16 },
        Some("a16") => ExpertAct::A16,
        Some("native") => ExpertAct::Native,
        Some(o) => bail!("--inkling2-expert-act {o}: expected a16 (16-bit activations) or native (the pack-declared NVFP4 / MXFP8 activations)"),
    };
    MODE.store((m == ExpertAct::Native) as u8, Ordering::Relaxed);
    if m == ExpertAct::Native {
        let why = if v.is_none() { "auto-enabled for native NVFP4/MXFP8 Inkling-2-Small" } else { "--inkling2-expert-act native" };
        crate::boot_report::notice(&format!("{why}: expert activations quantised as the pack declares (NVFP4 'four over six', MXFP8) on Blackwell sm_121a fp4/fp8 tensor cores"));
    }
    Ok(m)
}

pub fn mode() -> ExpertAct { if MODE.load(Ordering::Relaxed) == 1 { ExpertAct::Native } else { ExpertAct::A16 } }

fn bf16_bits(st: &crate::fp4l::pack::StDir, name: &str) -> Result<Vec<u16>> {
    st.read_u16(name)
}

/// One layer's router (as K2) + experts in the native layouts (`ExpertsDev.gs` = [E][4] {w13 amax, w13 den, w2 amax,
/// w2 den} for NVFP4, unused for MXFP8).
pub fn load_layer(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize) -> Result<MoeLayerDev> {
    load_layer_range(dev, pack, l, 0, pack.cfg.inter)
}

/// Drop 1 (#3a) + Drop 3 (#3b) + Small NVFP4/MXFP8: inner-channel sharded native expert loader (`[c0, c1)` whole
/// 64-blocks for TP1/TP2/TP3/TP4/TP6/TP8). Supports both full packs (fast partial reads on head) and `inner_tp`
/// presliced node shard directories!
pub fn load_layer_range(dev: &Arc<CudaDevice>, pack: &Inkling2Pack, l: usize, c0: usize, c1: usize) -> Result<MoeLayerDev> {
    let c = &pack.cfg;
    let (h, inter, ne) = (c.hidden, c.inter, c.n_experts);
    ensure!(h % 64 == 0 && inter % 64 == 0 && c.topk == TOPK && ne <= 384,
            "inkling2 native experts: unsupported shape hidden={h} inter={inter} experts={ne} topk={}", c.topk);
    ensure!(c0 < c1 && c1 <= inter && c0 % 64 == 0 && c1 % 64 == 0,
            "inkling2 native experts: inner slice [{c0}, {c1}) not whole 64-blocks of {inter}");
    let inner = c1 - c0;
    let full = inner == inter;
    let st = &pack.st;
    let p = format!("{P}layers.{l}.mlp.");
    let router_w = dev.htod_sync_copy(&bf16_bits(st, &format!("{p}gate.weight"))?)?;
    let router_b = dev.htod_sync_copy(&pack.plain(&format!("{p}gate.bias"))?)?;
    let fmt = pack.exp_fmt[l];
    let transcode = fmt == ExpFmt::Mxfp8 && moe::mxfp8_to_nvfp4();
    let out_fmt = if transcode { ExpFmt::Nvfp4 } else { fmt };
    let mut gsv = vec![1f32; 4 * ne];
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 18).min(ne);
    let per_w = ne.div_ceil(workers);
    // Helper: allocate an uninitialized Vec<u8> so 18 threads fault pages in parallel instead of single-threaded memset(0).
    // SAFETY: nv4_native_into* and mx8_native_into* write 100% of every byte in w and s (unit-tested).
    let alloc_uninit_u8 = |len: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        #[allow(clippy::uninit_vec)]
        unsafe { v.set_len(len); }
        v
    };
    let mut out = Vec::new();
    // On presliced/full packs, overlap NVMe read of w2 while 16+ cores repack & GPU uploads w13!
    let w2_name = format!("{p}experts.w2_weight");
    let w2_scale_name = format!("{w2_name}_scale");
    let w2_prefetch_ok = pack.is_inner_presliced(&w2_name) || full;
    let mut prefetched_w2: Option<(Vec<u8>, Vec<u8>)> = None;
    for (pi, (proj, n, k, on, ok)) in [("w13", 2 * inter, h, 2 * inner, h), ("w2", h, inter, h, inner)].into_iter().enumerate() {
        let b = format!("{p}experts.{proj}_weight");
        let sb_name = format!("{b}_scale");
        let presliced = pack.is_inner_presliced(&b);
        if presliced {
            ensure!(pack.inner_range() == (c0, c1),
                    "{b}: presliced inner range {:?} != requested [{c0}, {c1})", pack.inner_range());
        }
        let (ce, se, rb, sb, rden, sden) = match fmt {
            ExpFmt::Nvfp4 => (n * k / 2, n * k / 16, k / 2, k / 16, 2usize, 16usize),
            ExpFmt::Mxfp8 => (n * k, n * k / 32, k, k / 32, 1usize, 32usize),
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => bail!("inkling2 native expert-act is not applicable to EXL3/TFQ5 packs"),
        };
        let (orb, osb) = match fmt {
            ExpFmt::Nvfp4 => (ok / 2, ok / 16),
            ExpFmt::Mxfp8 => (ok, ok / 32),
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        };
        let (oce, ose) = match out_fmt {
            ExpFmt::Nvfp4 => (on * ok / 2, on * ok / 16),
            ExpFmt::Mxfp8 => (on * ok, (on / 16) * ok.div_ceil(128) * 64),
            ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
        };
        let (in_oce, in_ose) = (on * orb, on * osb);
        if fmt == ExpFmt::Nvfp4 {
            let amax = pack.plain(&format!("{b}_amax"))?;
            let den = pack.plain(&format!("{b}_outer_scale_denominator"))?[0];
            for e in 0..ne { gsv[4 * e + 2 * pi] = amax[e]; gsv[4 * e + 2 * pi + 1] = den; }
        }
        let mut am_proj = if transcode { vec![(0f32, 1536.0f32); ne] } else { Vec::new() };
        let mut w = alloc_uninit_u8(ne * oce);
        let mut s = alloc_uninit_u8(ne * ose);
        if presliced || full {
            let (codes, scales) = if pi == 1 {
                if let Some(pair) = prefetched_w2.take() { pair } else { (st.raw(&b)?, st.raw(&sb_name)?) }
            } else {
                (st.raw(&b)?, st.raw(&sb_name)?)
            };
            if fmt == ExpFmt::Mxfp8 {
                ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
            }
            let (codes, scales) = (codes.as_slice(), scales.as_slice());
            let mut prefetch_res: Option<Result<(Vec<u8>, Vec<u8>)>> = None;
            std::thread::scope(|sco| {
                let io_handle = if pi == 0 && w2_prefetch_ok {
                    let (w2n, w2sn) = (w2_name.as_str(), w2_scale_name.as_str());
                    Some(sco.spawn(move || -> Result<(Vec<u8>, Vec<u8>)> {
                        let c = st.raw(w2n)?;
                        let sc = st.raw(w2sn)?;
                        Ok((c, sc))
                    }))
                } else { None };
                let mut am_chunks = am_proj.chunks_mut(per_w);
                for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                    let e_start = wi * per_w;
                    let am_blk = am_chunks.next();
                    sco.spawn(move || {
                        let mut am_it = am_blk.map(|sl| sl.iter_mut());
                        for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                            let e = e_start + off;
                            let cc_s = &codes[e * in_oce..(e + 1) * in_oce];
                            let ss_s = &scales[e * in_ose..(e + 1) * in_ose];
                            if transcode {
                                let (nvc, nvs, amax, den) = moe::mxfp8_to_nvfp4_expert(cc_s, ss_s, on, ok);
                                if let Some(slot) = am_it.as_mut().and_then(|it| it.next()) { *slot = (amax, den); }
                                if proj == "w13" {
                                    layout::nv4_native_into_w13(&nvc, &nvs, on, ok, wc, sc);
                                } else {
                                    layout::nv4_native_into(&nvc, &nvs, on, ok, wc, sc);
                                }
                            } else if proj == "w13" {
                                match fmt {
                                    ExpFmt::Nvfp4 => layout::nv4_native_into_w13(cc_s, ss_s, on, ok, wc, sc),
                                    ExpFmt::Mxfp8 => layout::mx8_native_into_w13(cc_s, ss_s, on, ok, wc, sc),
                                    ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
                                }
                            } else {
                                match fmt {
                                    ExpFmt::Nvfp4 => layout::nv4_native_into(cc_s, ss_s, on, ok, wc, sc),
                                    ExpFmt::Mxfp8 => layout::mx8_native_into(cc_s, ss_s, on, ok, wc, sc),
                                    ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
                                }
                            }
                        }
                    });
                }
                if let Some(h) = io_handle {
                    prefetch_res = Some(h.join().unwrap());
                }
            });
            if let Some(res) = prefetch_res {
                prefetched_w2 = Some(res?);
            }
        } else if proj == "w13" {
            // Fast partial NVMe read on head: only read rows [2*c0, 2*c1) of each expert (7.2x less disk I/O!)
            let (c_off, s_off) = (2 * c0 * rb, 2 * c0 * sb);
            let errs: Vec<Result<()>> = std::thread::scope(|sco| {
                let mut hs = Vec::with_capacity(workers);
                let mut am_chunks = am_proj.chunks_mut(per_w);
                for (wi, (wc_blk, sc_blk)) in w.chunks_mut(per_w * oce).zip(s.chunks_mut(per_w * ose)).enumerate() {
                    let e_start = wi * per_w;
                    let (b_ref, sb_ref) = (b.as_str(), sb_name.as_str());
                    let am_blk = am_chunks.next();
                    hs.push(sco.spawn(move || -> Result<()> {
                        let mut am_it = am_blk.map(|sl| sl.iter_mut());
                        for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                            let e = e_start + off;
                            let cc_raw = st.raw_range(b_ref, (e * ce + c_off) as u64, (e * ce + c_off + in_oce) as u64)?;
                            let ss_raw = st.raw_range(sb_ref, (e * se + s_off) as u64, (e * se + s_off + in_ose) as u64)?;
                            if fmt == ExpFmt::Mxfp8 {
                                ensure!(!ss_raw.contains(&0xFF), "{sb_ref}: a UE8M0 NaN scale (0xFF)");
                            }
                            if transcode {
                                let (nvc, nvs, amax, den) = moe::mxfp8_to_nvfp4_expert(&cc_raw, &ss_raw, on, ok);
                                if let Some(slot) = am_it.as_mut().and_then(|it| it.next()) { *slot = (amax, den); }
                                layout::nv4_native_into_w13(&nvc, &nvs, on, ok, wc, sc);
                            } else {
                                match fmt {
                                    ExpFmt::Nvfp4 => layout::nv4_native_into_w13(&cc_raw, &ss_raw, on, ok, wc, sc),
                                    ExpFmt::Mxfp8 => layout::mx8_native_into_w13(&cc_raw, &ss_raw, on, ok, wc, sc),
                                    ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
                                }
                            }
                        }
                        Ok(())
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in errs { r?; }
        } else {
            // w2 column slice on unsharded head: stream in bounded expert chunks so host memory stays <= ~260 MB
            let chunk_e = (if fmt == ExpFmt::Mxfp8 { 24usize } else { 32usize }).min(ne);
            for e0 in (0..ne).step_by(chunk_e) {
                let cnt = (ne - e0).min(chunk_e);
                let codes = st.raw_range(&b, (e0 * ce) as u64, ((e0 + cnt) * ce) as u64)?;
                let scales = st.raw_range(&sb_name, (e0 * se) as u64, ((e0 + cnt) * se) as u64)?;
                if fmt == ExpFmt::Mxfp8 {
                    ensure!(!scales.contains(&0xFF), "{sb_name}: a UE8M0 NaN scale (0xFF)");
                }
                let (codes, scales) = (codes.as_slice(), scales.as_slice());
                let w_sl = &mut w[e0 * oce..(e0 + cnt) * oce];
                let s_sl = &mut s[e0 * ose..(e0 + cnt) * ose];
                let per_c = cnt.div_ceil(workers);
                let mut am_sl_opt = if transcode { Some(&mut am_proj[e0..e0 + cnt]) } else { None };
                std::thread::scope(|sco| {
                    let mut am_chunks = am_sl_opt.as_deref_mut().map(|sl| sl.chunks_mut(per_c));
                    for (wi, (wc_blk, sc_blk)) in w_sl.chunks_mut(per_c * oce).zip(s_sl.chunks_mut(per_c * ose)).enumerate() {
                        let le0 = wi * per_c;
                        let am_blk = am_chunks.as_mut().and_then(|it| it.next());
                        sco.spawn(move || {
                            let mut am_it = am_blk.map(|sl| sl.iter_mut());
                            for (off, (wc, sc)) in wc_blk.chunks_mut(oce).zip(sc_blk.chunks_mut(ose)).enumerate() {
                                let le = le0 + off;
                                let cc = crate::inkling2::tp::shard::byte_cols(&codes[le * ce..(le + 1) * ce], rb, c0 / rden, c1 / rden);
                                let ss = crate::inkling2::tp::shard::byte_cols(&scales[le * se..(le + 1) * se], sb, c0 / sden, c1 / sden);
                                if transcode {
                                    let (nvc, nvs, amax, den) = moe::mxfp8_to_nvfp4_expert(&cc, &ss, on, ok);
                                    if let Some(slot) = am_it.as_mut().and_then(|it| it.next()) { *slot = (amax, den); }
                                    layout::nv4_native_into(&nvc, &nvs, on, ok, wc, sc);
                                } else {
                                    match fmt {
                                        ExpFmt::Nvfp4 => layout::nv4_native_into(&cc, &ss, on, ok, wc, sc),
                                        ExpFmt::Mxfp8 => layout::mx8_native_into(&cc, &ss, on, ok, wc, sc),
                                        ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => unreachable!(),
                                    }
                                }
                            }
                        });
                    }
                });
            }
        }
        if transcode {
            for e in 0..ne { gsv[4 * e + 2 * pi] = am_proj[e].0; gsv[4 * e + 2 * pi + 1] = am_proj[e].1; }
        }
        out.push((dev.htod_sync_copy(&w)?, dev.htod_sync_copy(&s)?));
    }
    let (w2, s2) = out.pop().unwrap();
    let (w13, s13) = out.pop().unwrap();
    if ne >= 256 && (l + 1) % 8 == 0 {
        crate::dsv41::tp::mem::trim(dev);
    }
    Ok(MoeLayerDev {
        layer: l, router_w, router_b,
        ex: ExpertsDev { fmt: out_fmt, w13, s13, w2, s2, gs: dev.htod_sync_copy(&gsv)? },
        exl3: None,
        tfq5: None,
        inner, hidden: h, n_experts: ne, e0: 0, e_local: ne,
    })
}

/// Scratch of the native path (on top of K2's `MoeScratch`, whose router outputs / route / Y it reuses).
pub struct ActqScratch {
    pub cap_m: usize,
    pub hidden: usize,
    pub inner: usize,
    pub n_experts: usize,
    pub xc: CudaSlice<u8>,   // token codes [cap_m][<= hidden]
    pub xs: CudaSlice<u8>,   // token scales [cap_m][<= hidden/16]
    pub xa: CudaSlice<f32>,  // token amax [cap_m]
    pub act: CudaSlice<u16>, // bf16 down input [rows][inner]
    pub ac: CudaSlice<u8>,   // its codes [rows][<= inner]
    pub asc: CudaSlice<u8>,  // its scales [rows][<= inner/16]
    pub aa: CudaSlice<f32>,  // its amax [rows]
    pub gam: CudaSlice<f32>, // routing weight per expert row [rows]
    pub ones: CudaSlice<f32>,// [cap_m][8] = 1
    pub gate_cap: f32,
    pub up_cap: f32,
    /// Wave 1 (C21/C39): persistent aux stream + fork/join events for CUDA-graph-capturable `quant(x) || router+route+gamma`.
    aux_stream: sys::CUstream,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
}
// Owned by the single worker thread driving `Work` (same invariant as `Graphs` in `model/mod.rs`).
unsafe impl Send for ActqScratch {}

impl Drop for ActqScratch {
    fn drop(&mut self) {
        unsafe {
            if !self.ev_join.is_null() { let _ = sys::cuEventDestroy_v2(self.ev_join); }
            if !self.ev_fork.is_null() { let _ = sys::cuEventDestroy_v2(self.ev_fork); }
            if !self.aux_stream.is_null() { let _ = sys::cuStreamDestroy_v2(self.aux_stream); }
        }
    }
}

impl ActqScratch {
    pub fn new(dev: &Arc<CudaDevice>, cap_m: usize, gate_cap: f32, up_cap: f32) -> Result<ActqScratch> {
        Self::new_with_geom(dev, cap_m, H, INTER, E, gate_cap, up_cap)
    }

    pub fn new_for_cfg(
        dev: &Arc<CudaDevice>,
        cfg: &crate::inkling2::config::Inkling2Config,
        rk: &crate::inkling2::tp::shard::Rank,
        cap_m: usize,
    ) -> Result<ActqScratch> {
        Self::new_with_geom(dev, cap_m, cfg.hidden, rk.inner(), cfg.n_experts, cfg.gate_softcap, cfg.up_softcap)
    }

    pub fn new_with_geom(
        dev: &Arc<CudaDevice>, cap_m: usize, hidden: usize, inner: usize, n_experts: usize, gate_cap: f32, up_cap: f32,
    ) -> Result<ActqScratch> {
        let dec_slots = (TOPK * 16).min(n_experts);
        let rows = (TOPK * cap_m).max(dec_slots * 16);
        let z8 = |n: usize| -> Result<CudaSlice<u8>> { let mut x = dev.alloc_zeros::<u8>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let zf = |n: usize| -> Result<CudaSlice<f32>> { let mut x = dev.alloc_zeros::<f32>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let mut act = dev.alloc_zeros::<u16>(rows * inner)?;
        dev.memset_zeros(&mut act)?;
        let (mut aux_stream, mut ev_fork, mut ev_join) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            let _ = dev.bind_to_thread();
            if sys::cuStreamCreate(&mut aux_stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) == sys::CUresult::CUDA_SUCCESS {
                let _ = crate::l2_pin::set_stream_mem_sync_domain(aux_stream, false);
                let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
                if sys::cuEventCreate(&mut ev_fork, flags) != sys::CUresult::CUDA_SUCCESS
                    || sys::cuEventCreate(&mut ev_join, flags) != sys::CUresult::CUDA_SUCCESS
                {
                    if !ev_fork.is_null() { let _ = sys::cuEventDestroy_v2(ev_fork); ev_fork = std::ptr::null_mut(); }
                    if !ev_join.is_null() { let _ = sys::cuEventDestroy_v2(ev_join); ev_join = std::ptr::null_mut(); }
                    let _ = sys::cuStreamDestroy_v2(aux_stream);
                    aux_stream = std::ptr::null_mut();
                }
            }
        }
        let s = ActqScratch {
            cap_m, hidden, inner, n_experts,
            xc: z8(cap_m * hidden)?, xs: z8(cap_m * hidden / 16)?, xa: zf(cap_m)?, act,
            ac: z8(rows * inner)?, asc: z8(rows * inner / 16)?, aa: zf(rows)?, gam: zf(rows)?,
            ones: dev.htod_sync_copy(&vec![1f32; TOPK * cap_m])?, gate_cap, up_cap,
            aux_stream, ev_fork, ev_join,
        };
        dev.synchronize()?;
        Ok(s)
    }
}

/// GB10 SM count (the reference's quantiser grid: min(rows, 4 x SMs)).
const SMS: usize = 48;

/// Quantise `rows` rows of the expert input / act (`f32_in`: fp32 x rounded to bf16; else bf16) for `fmt`.
/// `nrows_dev` (decode): rows = *nrows_dev * nmul on the device, `rows` = the upper bound for the grid.
#[allow(clippy::too_many_arguments)]
pub fn quant(dev: &Arc<CudaDevice>, fmt: ExpFmt, width: usize, f32_in: bool, x: u64, codes: u64, scales: u64, amax: u64,
             rows: usize, nrows_dev: u64, nmul: usize) -> Result<()> {
    let grid = (rows.min(4 * SMS).max(1) as u32, 1, 1);
    let name = match (fmt, width, f32_in) {
        (ExpFmt::Nvfp4, 4608, true) => "ink2q_nv4_quant_f4608",
        (ExpFmt::Nvfp4, 4608, false) => "ink2q_nv4_quant_b4608",
        (ExpFmt::Nvfp4, 2304, true) => "ink2q_nv4_quant_f2304",
        (ExpFmt::Nvfp4, 2304, false) => "ink2q_nv4_quant_b2304",
        (ExpFmt::Nvfp4, 1152, false) => "ink2q_nv4_quant_b1152",
        (ExpFmt::Nvfp4, 768, false) => "ink2q_nv4_quant_b768",
        (ExpFmt::Nvfp4, 640, false) => "ink2q_nv4_quant_b640",
        (ExpFmt::Nvfp4, 576, false) => "ink2q_nv4_quant_b576",
        (ExpFmt::Nvfp4, 512, false) => "ink2q_nv4_quant_b512",
        (ExpFmt::Nvfp4, 384, false) => "ink2q_nv4_quant_b384",
        (ExpFmt::Nvfp4, 320, false) => "ink2q_nv4_quant_b320",
        (ExpFmt::Nvfp4, 256, false) => "ink2q_nv4_quant_b256",
        (ExpFmt::Nvfp4, 192, false) => "ink2q_nv4_quant_b192",
        (ExpFmt::Nvfp4, 128, false) => "ink2q_nv4_quant_b128",
        (ExpFmt::Mxfp8, 4608, true) => "ink2q_mx8_quant_f4608",
        (ExpFmt::Mxfp8, 4608, false) => "ink2q_mx8_quant_b4608",
        (ExpFmt::Mxfp8, 2304, true) => "ink2q_mx8_quant_f2304",
        (ExpFmt::Mxfp8, 2304, false) => "ink2q_mx8_quant_b2304",
        (ExpFmt::Mxfp8, 1152, false) => "ink2q_mx8_quant_b1152",
        (ExpFmt::Mxfp8, 768, false) => "ink2q_mx8_quant_b768",
        (ExpFmt::Mxfp8, 640, false) => "ink2q_mx8_quant_b640",
        (ExpFmt::Mxfp8, 576, false) => "ink2q_mx8_quant_b576",
        (ExpFmt::Mxfp8, 512, false) => "ink2q_mx8_quant_b512",
        (ExpFmt::Mxfp8, 384, false) => "ink2q_mx8_quant_b384",
        (ExpFmt::Mxfp8, 320, false) => "ink2q_mx8_quant_b320",
        (ExpFmt::Mxfp8, 256, false) => "ink2q_mx8_quant_b256",
        (ExpFmt::Mxfp8, 192, false) => "ink2q_mx8_quant_b192",
        (ExpFmt::Mxfp8, 128, false) => "ink2q_mx8_quant_b128",
        o => bail!("ink2q quant: no kernel for {o:?}"),
    };
    let rows_arg = if nrows_dev != 0 { 0 } else { rows as i32 };
    match fmt {
        ExpFmt::Nvfp4 => {
            let split = if width / 16 * 4 <= 1024 { 4 } else if width / 16 * 2 <= 1024 { 2 } else { 1 };
            let thr = ((width / 16 * split + 31) / 32 * 32) as u32;
            ink2_launch!(dev, name, grid, (thr, 1, 1), 0, (x, codes, scales, amax, rows_arg, nrows_dev, nmul as i32))
        }
        ExpFmt::Mxfp8 => {
            let thr = ((width / 16 + 31) / 32 * 32) as u32;
            ink2_launch!(dev, name, grid, (thr, 1, 1), 0, (x, codes, scales, rows_arg, nrows_dev, nmul as i32))
        }
        ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => bail!("ink2q quant: not applicable to EXL3/TFQ5"),
    }
}

/// The native MoE block: x [m][H] fp32 -> out [m][H] fp32 (stream-ordered).
pub fn forward(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, aq: &ActqScratch, x: u64, out: u64, m: usize) -> Result<()> {
    ensure!(m >= 1 && m <= sc.cap_m && m <= aq.cap_m, "inkling2 native MoE: m {m}");
    let ex = &lay.ex;
    let fmt = ex.fmt;
    let nv = fmt == ExpFmt::Nvfp4;
    let (h, inner, ne) = (lay.hidden, lay.inner, lay.n_experts);
    let (gc, uc) = (aq.gate_cap, aq.up_cap);
    let (xc, xs, xa, ac, asc, aa, gam, act, y) = (dptr(&aq.xc, 0), dptr(&aq.xs, 0), dptr(&aq.xa, 0), dptr(&aq.ac, 0),
        dptr(&aq.asc, 0), dptr(&aq.aa, 0), dptr(&aq.gam, 0), dptr(&aq.act, 0), dptr(&sc.y, 0));
    let (w13, s13, w2, s2, gs) = (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0));
    let (rowidx, wts) = (dptr(&sc.rowidx, 0), dptr(&sc.wts, 0));
    // Wave 1 (C21/C39): overlap quant(x -> xc, xs, xa) on aq.aux_stream in parallel with
    // moe::router + route + ink2q_gamma on the main CUDA graph stream (disjoint outputs, 100% bit-exact!).
    // Wave 4B: for Inkling-2-Small m in 4..=16, `router_compact_e384` fuses 96-CTA router + compact route + gam in 1 launch!
    let use_compact_router = (4..=16).contains(&m) && h == 4608 && ne == 384 && lay.e0 == 0 && lay.e_local == 384;
    let ks = crate::inkling2::gpu::Ink2Kernels::global(dev)?;
    let main_st = ks.stream.get();
    let do_overlap = aux_overlap_on() && m <= moe::VERIFY_MAX_M && !main_st.is_null() && !aq.aux_stream.is_null();
    if do_overlap {
        unsafe {
            ensure!(sys::cuEventRecord(aq.ev_fork, main_st) == sys::CUresult::CUDA_SUCCESS, "aux ev_fork record");
            ensure!(sys::cuStreamWaitEvent(aq.aux_stream, aq.ev_fork, 0) == sys::CUresult::CUDA_SUCCESS, "aux ev_fork wait");
        }
        let saved = ks.stream.replace(aq.aux_stream);
        let qres = quant(dev, fmt, h, true, x, xc, xs, xa, m, 0, 0);
        let erec = unsafe { sys::cuEventRecord(aq.ev_join, aq.aux_stream) };
        ks.stream.set(saved);
        qres?;
        ensure!(erec == sys::CUresult::CUDA_SUCCESS, "aux ev_join record: {erec:?}");
        if use_compact_router {
            moe::router_compact_e384(dev, lay, sc, x, gam, m)?;
        } else {
            moe::router(dev, lay, sc, x, m)?;
        }
    } else {
        if use_compact_router {
            moe::router_compact_e384(dev, lay, sc, x, gam, m)?;
        } else {
            moe::router(dev, lay, sc, x, m)?;
        }
        quant(dev, fmt, h, true, x, xc, xs, xa, m, 0, 0)?;
    }
    if m <= 3 {
        let emax = (TOPK * m).min(ne);
        let (idx, es, m_) = (dptr(&sc.idxmap, 0), dptr(&sc.esel, 0), m as i32);
        ink2_launch!(dev, "ink2q_gamma", (1, 1, 1), (256, 1, 1), 0, (rowidx, wts, gam, (m * TOPK) as i32, (emax * m) as i32))?;
        if do_overlap {
            unsafe { ensure!(sys::cuStreamWaitEvent(main_st, aq.ev_join, 0) == sys::CUresult::CUDA_SUCCESS, "aux ev_join wait"); }
        }
        let use_w2_gu = inner <= 576;
        let (n_div_gu, blk_gu) = if use_w2_gu { (32usize, 64u32) } else { (64usize, 128u32) };
        let gg = ((2 * inner / n_div_gu) as u32, emax as u32, 1);
        if nv {
            let fn_gu = if use_w2_gu { "ink2q_nv4_gu_dec_w2" } else { "ink2q_nv4_gu_dec" };
            ink2_launch!(dev, fn_gu, gg, (blk_gu, 1, 1), 0,
                         (w13, s13, gs, xc, xs, xa, gam, act, idx, es, m_, h as i32, (2 * inner) as i32, gc, uc))?;
        } else {
            let fn_gu = if use_w2_gu { "ink2q_mx8_gu_dec_w2" } else { "ink2q_mx8_gu_dec" };
            ink2_launch!(dev, fn_gu, gg, (blk_gu, 1, 1), 0,
                         (w13, s13, xc, xs, gam, act, idx, es, m_, h as i32, (2 * inner) as i32, gc, uc))?;
        }
        quant(dev, fmt, inner, false, act, ac, asc, aa, emax * m, es, m)?;
        let use_w2_dn = inner <= 576 && h < 4096;
        let (n_div_dn, blk_dn) = if use_w2_dn { (32usize, 64u32) } else { (64usize, 128u32) };
        let gd = ((h / n_div_dn) as u32, emax as u32, 1);
        if nv {
            let fn_dn = if use_w2_dn { "ink2q_nv4_dn_dec_w2" } else { "ink2q_nv4_dn_dec" };
            ink2_launch!(dev, fn_dn, gd, (blk_dn, 1, 1), 0, (w2, s2, gs, ac, asc, aa, y, idx, es, m_, inner as i32, h as i32))?;
        } else {
            let fn_dn = if use_w2_dn { "ink2q_mx8_dn_dec_w2" } else { "ink2q_mx8_dn_dec" };
            ink2_launch!(dev, fn_dn, gd, (blk_dn, 1, 1), 0, (w2, s2, ac, asc, y, idx, es, m_, inner as i32, h as i32))?;
        }
    } else if m <= moe::VERIFY_MAX_M {
        // Compact-row native W4A4/W8A8 verify/batched-decode (m = 4..=48): eliminates 7x-14x wasted act/quant/Y
        // traffic vs union-of-experts AND uses compacted active-expert grid `emax = min(8*m, E)` + WPB=4 down-proj.
        // Wave 4B: lean `vt8` kernels for `m <= 8` (`c <= 8` guaranteed -> 4-reg acc, U=8 prefetch, ~238 GB/s!).
        if !use_compact_router {
            moe::route_compact(dev, sc, m, moe::PF_ROWS)?;
            ink2_launch!(dev, "ink2q_gamma_pf", (((m * TOPK).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, (rowidx, wts, gam, (m * TOPK) as i32))?;
        }
        let (rt, cn, of, idx, es) = (dptr(&sc.rowtok, 0), dptr(&sc.cnt, 0), dptr(&sc.offs, 0), dptr(&sc.idxmap, 0), dptr(&sc.esel, 0));
        let emax = (TOPK * m).min(ne);
        if do_overlap {
            unsafe { ensure!(sys::cuStreamWaitEvent(main_st, aq.ev_join, 0) == sys::CUresult::CUDA_SUCCESS, "aux ev_join wait"); }
        }
        let lean8 = m <= 8;
        let use_w2_gu = inner <= 576;
        let (n_div_gu, blk_gu) = if use_w2_gu { (32usize, 64u32) } else { (64usize, 128u32) };
        let gg = ((2 * inner / n_div_gu) as u32, emax as u32, 1);
        if nv {
            let fn_gu = match (lean8, use_w2_gu) {
                (true, true) => "ink2q_nv4_gu_vt8_w2",
                (true, false) => "ink2q_nv4_gu_vt8",
                (false, true) => "ink2q_nv4_gu_vt_w2",
                (false, false) => "ink2q_nv4_gu_vt",
            };
            ink2_launch!(dev, fn_gu, gg, (blk_gu, 1, 1), 0,
                         (w13, s13, gs, xc, xs, xa, rt, gam, act, cn, of, idx, es, h as i32, (2 * inner) as i32, gc, uc))?;
        } else {
            let fn_gu = match (lean8, use_w2_gu) {
                (true, true) => "ink2q_mx8_gu_vt8_w2",
                (true, false) => "ink2q_mx8_gu_vt8",
                (false, true) => "ink2q_mx8_gu_vt_w2",
                (false, false) => "ink2q_mx8_gu_vt",
            };
            ink2_launch!(dev, fn_gu, gg, (blk_gu, 1, 1), 0,
                         (w13, s13, xc, xs, rt, gam, act, cn, of, idx, es, h as i32, (2 * inner) as i32, gc, uc))?;
        }
        quant(dev, fmt, inner, false, act, ac, asc, aa, m * TOPK, 0, 0)?;
        let use_w2_dn = inner <= 576 && h < 4096;
        let (n_div_dn, blk_dn) = if use_w2_dn { (32usize, 64u32) } else { (64usize, 128u32) };
        let gd = ((h / n_div_dn) as u32, emax as u32, 1);
        if nv {
            let fn_dn = match (lean8, use_w2_dn) {
                (true, true) => "ink2q_nv4_dn_vt8_w2",
                (true, false) => "ink2q_nv4_dn_vt8",
                (false, true) => "ink2q_nv4_dn_vt_w2",
                (false, false) => "ink2q_nv4_dn_vt",
            };
            ink2_launch!(dev, fn_dn, gd, (blk_dn, 1, 1), 0, (w2, s2, gs, ac, asc, aa, y, cn, of, idx, es, inner as i32, h as i32))?;
        } else {
            let fn_dn = match (lean8, use_w2_dn) {
                (true, true) => "ink2q_mx8_dn_vt8_w2",
                (true, false) => "ink2q_mx8_dn_vt8",
                (false, true) => "ink2q_mx8_dn_vt_w2",
                (false, false) => "ink2q_mx8_dn_vt",
            };
            ink2_launch!(dev, fn_dn, gd, (blk_dn, 1, 1), 0, (w2, s2, ac, asc, y, cn, of, idx, es, inner as i32, h as i32))?;
        }
    } else {
        moe::route_prefill(dev, sc, m)?;
        let mt = moe::max_tiles_ep(m, ne, moe::PF_ROWS) as u32;
        let (tl, nt, of, cn, rt) = (dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), dptr(&sc.offs, 0), dptr(&sc.cnt, 0), dptr(&sc.rowtok, 0));
        ink2_launch!(dev, "ink2q_gamma_pf", (((m * TOPK).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, (rowidx, wts, gam, (m * TOPK) as i32))?;
        let t128 = PF_TILE128.load(Ordering::Relaxed) == 1;
        let (gu, dn) = match (nv, t128) {
            (true, false) => ("ink2q_nv4_gu_pf", "ink2q_nv4_dn_pf"),
            (false, false) => ("ink2q_mx8_gu_pf", "ink2q_mx8_dn_pf"),
            (true, true) => ("ink2q_nv4_gu_pf128", "ink2q_nv4_dn_pf128"),
            (false, true) => ("ink2q_mx8_gu_pf128", "ink2q_mx8_dn_pf128"),
        };
        ink2_launch!(dev, gu, (((2 * inner) / 128) as u32, mt, 1), (256, 1, 1), 0,
                     (w13, s13, gs, xc, xs, xa, rt, gam, act, 0u64, tl, nt, of, cn, h as i32, (2 * inner) as i32, gc, uc))?;
        quant(dev, fmt, inner, false, act, ac, asc, aa, m * TOPK, 0, 0)?;
        ink2_launch!(dev, dn, ((h / 128) as u32, mt, 1), (256, 1, 1), 0,
                     (w2, s2, gs, ac, asc, aa, 0u64, 0u64, 0u64, y, tl, nt, of, cn, inner as i32, h as i32, 0f32, 0f32))?;
    }
    ink2_launch!(dev, "ink2_moe_combine", (m as u32, 1, 1), (256, 1, 1), 0, (y, rowidx, dptr(&aq.ones, 0), out, h as i32))
}

/// Wave 1 (C10): quantize this rank's `[r0 .. r0 + my_m)` BF16 rows into `aq.{xc, xs, xa}` at row offset `r0`
/// BEFORE All-Gather (cuts Inkling-2-Small NVFP4 MoE-input prefill wire 3.49x, MXFP8 1.94x, and quant compute Wx,
/// 100% BIT-EXACT to gathering BF16 then quantizing).
pub fn quant_slice(dev: &Arc<CudaDevice>, fmt: ExpFmt, h: usize, xb_slice: u64, aq: &ActqScratch, r0: usize, my_m: usize) -> Result<()> {
    let (xc_rb, xs_rb) = match fmt {
        ExpFmt::Nvfp4 => (h / 2, h / 16),
        ExpFmt::Mxfp8 => (h, h / 32),
        ExpFmt::Exl3 { .. } | ExpFmt::Tfq5 => bail!("quant_slice: not applicable to EXL3/TFQ5"),
    };
    quant(dev, fmt, h, false, xb_slice, dptr(&aq.xc, r0 * xc_rb), dptr(&aq.xs, r0 * xs_rb), dptr(&aq.xa, r0), my_m, 0, 0)
}

/// Wave 1 (C10): native prefill MoE dispatch when `aq.{xc, xs, xa}` + `sc.{ids, wts}` have already been
/// pre-quantized per rank and all-gathered across the cluster (skips redundant `quant(xb)`).
pub fn forward_prequantized(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, aq: &ActqScratch, out: u64, m: usize) -> Result<()> {
    ensure!(m > 16 && m <= sc.cap_m && m <= aq.cap_m, "inkling2 native SP MoE (prequant): m {m}");
    let ex = &lay.ex;
    let fmt = ex.fmt;
    let nv = fmt == ExpFmt::Nvfp4;
    let (h, inner, ne) = (lay.hidden, lay.inner, lay.n_experts);
    let (gc, uc) = (aq.gate_cap, aq.up_cap);
    let (xc, xs, xa, ac, asc, aa, gam, act, y) = (dptr(&aq.xc, 0), dptr(&aq.xs, 0), dptr(&aq.xa, 0), dptr(&aq.ac, 0),
        dptr(&aq.asc, 0), dptr(&aq.aa, 0), dptr(&aq.gam, 0), dptr(&aq.act, 0), dptr(&sc.y, 0));
    let (w13, s13, w2, s2, gs) = (dptr(&ex.w13, 0), dptr(&ex.s13, 0), dptr(&ex.w2, 0), dptr(&ex.s2, 0), dptr(&ex.gs, 0));
    let (rowidx, wts) = (dptr(&sc.rowidx, 0), dptr(&sc.wts, 0));
    moe::route_prefill(dev, sc, m)?;
    let mt = moe::max_tiles_ep(m, ne, moe::PF_ROWS) as u32;
    let (tl, nt, of, cn, rt) = (dptr(&sc.tiles, 0), dptr(&sc.ntiles, 0), dptr(&sc.offs, 0), dptr(&sc.cnt, 0), dptr(&sc.rowtok, 0));
    ink2_launch!(dev, "ink2q_gamma_pf", (((m * TOPK).div_ceil(256)) as u32, 1, 1), (256, 1, 1), 0, (rowidx, wts, gam, (m * TOPK) as i32))?;
    let t128 = PF_TILE128.load(Ordering::Relaxed) == 1;
    let (gu, dn) = match (nv, t128) {
        (true, false) => ("ink2q_nv4_gu_pf", "ink2q_nv4_dn_pf"),
        (false, false) => ("ink2q_mx8_gu_pf", "ink2q_mx8_dn_pf"),
        (true, true) => ("ink2q_nv4_gu_pf128", "ink2q_nv4_dn_pf128"),
        (false, true) => ("ink2q_mx8_gu_pf128", "ink2q_mx8_dn_pf128"),
    };
    ink2_launch!(dev, gu, (((2 * inner) / 128) as u32, mt, 1), (256, 1, 1), 0,
                 (w13, s13, gs, xc, xs, xa, rt, gam, act, 0u64, tl, nt, of, cn, h as i32, (2 * inner) as i32, gc, uc))?;
    quant(dev, fmt, inner, false, act, ac, asc, aa, m * TOPK, 0, 0)?;
    ink2_launch!(dev, dn, ((h / 128) as u32, mt, 1), (256, 1, 1), 0,
                 (w2, s2, gs, ac, asc, aa, 0u64, 0u64, 0u64, y, tl, nt, of, cn, inner as i32, h as i32, 0f32, 0f32))?;
    ink2_launch!(dev, "ink2_moe_combine", (m as u32, 1, 1), (256, 1, 1), 0, (y, rowidx, dptr(&aq.ones, 0), out, h as i32))
}

/// Drop 2 (#2): native prefill MoE dispatch after BF16 `xb` (`[m][H]`) + `sc.ids` + `sc.wts` have been all-gathered.
/// Bit-identical to `forward` (`ink2q_*_quant_b{H}` on bf16(x) == `ink2q_*_quant_f{H}` on f32 x).
pub fn forward_routed_bf16(dev: &Arc<CudaDevice>, lay: &MoeLayerDev, sc: &MoeScratch, aq: &ActqScratch, xb: u64, out: u64, m: usize) -> Result<()> {
    ensure!(m > 16 && m <= sc.cap_m && m <= aq.cap_m, "inkling2 native SP MoE: m {m}");
    quant(dev, lay.ex.fmt, lay.hidden, false, xb, dptr(&aq.xc, 0), dptr(&aq.xs, 0), dptr(&aq.xa, 0), m, 0, 0)?;
    forward_prequantized(dev, lay, sc, aq, out, m)
}
