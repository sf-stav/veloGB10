//! DSV4.1 native dense FP8 (32 x 32 ue8m0 blocks) — leg KN1. Kernels: `kernels/gpu_dsv41/2x_fp8_*.cuh`;
//! host plumbing and the dispatch plan: `fp8.rs`; the GPU probe: `fp8_probe.rs`.
//!
//! `dense` = the reference's `linear()` for an FP8 weight: `act_quant` of the input (FP8 E4M3, ue8m0 per
//! 32, into the caller's scratch) followed by the block-scaled GEMM, output bf16 or f32, overwrite or add.
//! The device tensors of a `DenseWeight` hold THIS RANK'S slice (the loader packs it: weight
//! `[out_local, in_local]` E4M3, scale `[ceil(out_local / 32), in_local / 32]` E8M0); the dense call
//! reads the local shapes from the tensors. A caller that holds the FULL tensors and wants a slice calls
//! `fp8::gemm_quantised` with (n0, n_count, k0b, nkb) directly. To share one quantisation between linears
//! with the same input (wq_a + wkv, w1 + w3), call `fp8::quantize` once and `fp8::gemm_quantised` per linear.

use super::fp8;
use crate::dsv41::census::classify::Role;
use crate::dsv41::weights::{Accum, Act, DenseWeight, DevPtr, Launch, RowClass, Scratch, Shard};
use anyhow::{bail, ensure, Result};

/// Entry kernels of band 20; the gpu_dsv41 loader collects them.
pub const FNS: &[&str] = fp8::FNS;

/// Resolved resident geometry and active slice `(n_res, k_res, n0, n_count, k0b, nkb, wp, sp)` of an FP8 dense linear.
/// Supports both pre-sliced resident tensors (shard dir / rank plan cut) and call-time slices over whole resident tensors
/// (e.g. `wq_b`, `wo_b`, `engram.wkv` when `attn_whole` / `engram_wkv_whole` is enabled).
pub(crate) fn slice_dims(w: &DenseWeight) -> Result<(usize, usize, usize, usize, usize, usize, DevPtr, DevPtr)> {
    let wt = w.tensors.iter().find(|t| t.role == Role::Weight);
    let st = w.tensors.iter().find(|t| t.role == Role::Scale);
    let (Some(wt), Some(st)) = (wt, st) else { bail!("native FP8 dense {}: needs a weight and a scale tensor", w.key) };
    ensure!(wt.shape.len() == 2 && st.shape.len() == 2, "native FP8 dense {}: weight / scale must be 2-D", w.key);
    let (n_res, k_res) = (wt.shape[0] as usize, wt.shape[1] as usize);
    ensure!(k_res % 32 == 0 && n_res % 16 == 0, "native FP8 dense {}: local shape [{n_res}, {k_res}] needs n % 16 == 0 and k % 32 == 0", w.key);
    ensure!(st.shape[0] as usize == n_res.div_ceil(32) && st.shape[1] as usize == k_res / 32,
            "native FP8 dense {}: scale shape {:?} does not match weight [{n_res}, {k_res}]", w.key, st.shape);
    let (n0, n_count, k0b, nkb) = match &w.shard {
        Shard::Whole => (0, n_res, 0, k_res / 32),
        Shard::Out(r) => {
            let (lo, hi) = (r.start as usize, r.end as usize);
            let want = hi.saturating_sub(lo);
            ensure!(hi <= w.out as usize && lo < hi && lo % 16 == 0 && want % 16 == 0,
                    "native FP8 dense {}: bad Out shard {lo}..{hi} for logical out {}", w.key, w.out);
            let n0 = if n_res == w.out as usize {
                lo
            } else {
                ensure!(n_res == want, "native FP8 dense {}: resident rows {n_res} match neither full {} nor Out slice {want}", w.key, w.out);
                0
            };
            (n0, want, 0, k_res / 32)
        }
        Shard::In(r) => {
            let (lo, hi) = (r.start as usize, r.end as usize);
            let want = hi.saturating_sub(lo);
            ensure!(hi <= w.inn as usize && lo < hi && lo % 32 == 0 && want % 32 == 0,
                    "native FP8 dense {}: bad In shard {lo}..{hi} for logical in {}", w.key, w.inn);
            let k0b = if k_res == w.inn as usize {
                lo / 32
            } else {
                ensure!(k_res == want, "native FP8 dense {}: resident cols {k_res} match neither full {} nor In slice {want}", w.key, w.inn);
                0
            };
            (0, n_res, k0b, want / 32)
        }
    };
    Ok((n_res, k_res, n0, n_count, k0b, nkb, wt.ptr, st.ptr))
}

pub fn scratch_bytes(w: &DenseWeight, rows: usize) -> usize {
    match slice_dims(w) { Ok((_, _, _, _, _, nkb, _, _)) => fp8::quant_bytes(rows, nkb * 32), Err(_) => 0 }
}

pub fn dense(l: &Launch, w: &DenseWeight, x: &Act, y: &Act, a: Accum, s: Scratch) -> Result<RowClass> {
    let (_n_res, k_res, n0, n_count, k0b, nkb, wp, sp) = slice_dims(w)?;
    let k_act = nkb * 32;
    ensure!(x.cols == k_act, "native FP8 dense {}: input has {} columns, active slice has K = {k_act}", w.key, x.cols);
    ensure!(y.rows >= x.rows && y.cols >= n_count, "native FP8 dense {}: output [{}, {}] is smaller than [{}, {n_count}]", w.key, y.rows, y.cols, x.rows);
    let need = fp8::quant_bytes(x.rows, k_act);
    ensure!(s.bytes >= need, "native FP8 dense {}: scratch {} B < {need} B", w.key, s.bytes);
    let q = s.ptr;
    let sc = DevPtr(s.ptr.0 + ((x.rows * k_act + 255) / 256 * 256) as u64);
    fp8::quantize(l, x, q, sc)?;
    fp8::gemm_quantised(l, wp, sp, k_res, k_res / 32, q, sc, x.rows, n0, n_count, k0b, nkb, y, a)
}

/// FP8 dense on an already-quantised activation `(xq, xs)` with explicit row strides `(ldx, ldxs)`.
#[allow(clippy::too_many_arguments)]
pub fn dense_quantised_ld(l: &Launch, w: &DenseWeight, xq: DevPtr, xs: DevPtr, ldx: usize, ldxs: usize, rows: usize, y: &Act, a: Accum) -> Result<RowClass> {
    let (_n_res, k_res, n0, n_count, k0b, nkb, wp, sp) = slice_dims(w)?;
    ensure!(y.rows >= rows && y.cols >= n_count, "native FP8 dense {}: output [{}, {}] is smaller than [{rows}, {n_count}]", w.key, y.rows, y.cols);
    fp8::gemm_quantised_ld(l, wp, sp, k_res, k_res / 32, xq, xs, ldx, ldxs, rows, n0, n_count, k0b, nkb, y, a)
}

/// Build an `Fp8Args` segment for grouped decode GEMV on an already-quantised activation `(xq, xs)`.
#[allow(clippy::too_many_arguments)]
pub fn seg_quantised_ld(w: &DenseWeight, xq: DevPtr, xs: DevPtr, ldx: usize, ldxs: usize, rows: usize, y: &Act, acc: Accum) -> Result<fp8::Fp8Args> {
    let (_n_res, k_res, n0, n_count, k0b, nkb, wp, sp) = slice_dims(w)?;
    ensure!(n0 % 16 == 0 && n_count % 16 == 0, "native FP8 dense {}: n0 ({n0}) / n_count ({n_count}) must be multiples of 16", w.key);
    ensure!(y.rows >= rows && y.cols >= n_count, "native FP8 dense {}: output [{}, {}] is smaller than [{rows}, {n_count}]", w.key, y.rows, y.cols);
    Ok(fp8::Fp8Args {
        w: wp.0, ws: sp.0, xq: xq.0, xs: xs.0, y: y.ptr.0,
        ldw: k_res as i64, ldws: (k_res / 32) as i64, ldx: ldx as i64, ldxs: ldxs as i64, ldy: y.ld as i64,
        n0: n0 as i32, n_count: n_count as i32, k0b: k0b as i32, nkb: nkb as i32, rows: rows as i32,
        accum: (acc == Accum::Add) as i32, gn: 1, _pad: 0,
    })
}

/// Weight byte range `(base, run, stride, count)` for PD1 paced L2 prefetch (`d41x_l2_paced`).
/// Whole / `Out`-sliced FP8 matrices are one contiguous run; call-time `In`-sliced matrices are `n_count` strided rows.
pub fn weight_range(w: &DenseWeight) -> Result<(u64, u64, u64, u64)> {
    let (_n_res, k_res, n0, n_count, k0b, nkb, wp, _sp) = slice_dims(w)?;
    let run = (nkb * 32) as u64;
    let stride = k_res as u64;
    let base = wp.0 + (n0 as u64) * stride + (k0b * 32) as u64;
    if run == stride {
        Ok((base, (n_count as u64) * run, (n_count as u64) * run, 1))
    } else {
        Ok((base, run, stride, n_count as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::census::{classify::TensorClass, LinearFormat};
    use crate::dsv41::weights::DevTensor;

    fn mk(out: u64, inn: u64, n_res: u64, k_res: u64, shard: Shard) -> DenseWeight {
        let wt = DevTensor { role: Role::Weight, ptr: DevPtr(0x1000), dtype: "F8_E4M3".into(), shape: vec![n_res, k_res], bytes: n_res * k_res };
        let st = DevTensor { role: Role::Scale, ptr: DevPtr(0x2000), dtype: "U8".into(), shape: vec![n_res.div_ceil(32), k_res / 32], bytes: n_res.div_ceil(32) * (k_res / 32) };
        DenseWeight { key: "test.fp8".into(), class: TensorClass::AttnWqB, layer: Some(0), sub: None,
                      format: LinearFormat::Fp8Block { bo: 32, bi: 32, scale: "F8_E8M0".into() }, out, inn, shard, tensors: vec![wt, st] }
    }

    #[test]
    fn dsv41_native_dense_resolves_whole_and_presliced_shards() {
        // Call-time Out slice over whole wq_b (TP3 rank 1: 3 groups = 24 heads = 12288 rows starting at 12288)
        let w = mk(32768, 1280, 32768, 1280, Shard::Out(12288..24576));
        let (_, k_res, n0, nc, k0b, nkb, _, _) = slice_dims(&w).unwrap();
        assert_eq!((k_res, n0, nc, k0b, nkb), (1280, 12288, 12288, 0, 40));
        // Pre-sliced Out shard (e.g. shared_w1 at TP3: 768 rows resident)
        let w2 = mk(2304, 5120, 768, 5120, Shard::Out(768..1536));
        let (_, k_res, n0, nc, k0b, nkb, _, _) = slice_dims(&w2).unwrap();
        assert_eq!((k_res, n0, nc, k0b, nkb), (5120, 0, 768, 0, 160));
        // Call-time In slice over whole engram.wkv (TP3 rank 1: heads 2..5 of order 1 -> cols 2560..3328)
        let w3 = mk(25600, 6144, 25600, 6144, Shard::In(2560..3328));
        let (_, k_res, n0, nc, k0b, nkb, _, _) = slice_dims(&w3).unwrap();
        assert_eq!((k_res, n0, nc, k0b, nkb), (6144, 0, 25600, 80, 24));
        assert_eq!(scratch_bytes(&w3, 8), fp8::quant_bytes(8, 768));
        // Pre-sliced In shard (e.g. dspark.main_proj at TP3: 5120 cols resident out of 15360)
        let w4 = mk(5120, 15360, 5120, 5120, Shard::In(5120..10240));
        let (_, k_res, n0, nc, k0b, nkb, _, _) = slice_dims(&w4).unwrap();
        assert_eq!((k_res, n0, nc, k0b, nkb), (5120, 0, 5120, 0, 160));
    }
}
