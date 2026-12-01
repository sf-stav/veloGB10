//! Frontier 3 — "Free" Hadamard-Rotated MXFP8 (E4M3, block-32) & NVFP4 (E2M1, block-16)
//! Collective Wire Quantization Probe.
//!
//! Exploits EXL3's built-in 128-wide Walsh-Hadamard basis (`y_raw` before `exl3_had_svh`):
//! heavy-tailed LLM activation outliers become Gaussian in the Hadamard domain at ZERO extra FLOPs,
//! enabling 4× (MXFP8: 1.03 B/elem) to 7× (NVFP4: 0.56 B/elem) collective wire reduction vs FP32!

/// Exact 128-point normalized Walsh-Hadamard Transform (`H_128 / sqrt(128)`), orthogonal & self-inverse.
pub fn wht128_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len() % 128, 0);
    let inv_sqrt = 1.0f32 / (128.0f32).sqrt();
    for blk in x.chunks_exact_mut(128) {
        let mut h = 1usize;
        while h < 128 {
            for i in (0..128).step_by(h * 2) {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
            h <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// Round-to-nearest FP8 E4M3FN value (max 448.0, IEEE-style finite-only OCP E4M3).
#[inline]
pub fn quant_dequant_e4m3(v: f32) -> f32 {
    let sign = if v < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = v.abs().min(448.0);
    if a == 0.0 {
        return 0.0;
    }
    // E4M3FN: bias = 7, exp in [1..=15] normal (mantissa 3 bits), exp=0 subnormal (step 2^-9)
    let min_norm = 2.0f32.powi(-6);
    if a < min_norm {
        let step = 2.0f32.powi(-9);
        return sign * (a / step).round() * step;
    }
    let e = a.log2().floor() as i32;
    let step = 2.0f32.powi(e - 3);
    sign * ((a / step).round() * step).min(448.0)
}

/// Round-to-nearest FP4 E2M1 value (exact 8 non-negative magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
#[inline]
pub fn quant_dequant_e2m1(v: f32) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if v < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = v.abs().min(6.0);
    let mut best = LUT[0];
    let mut best_d = (a - best).abs();
    for &c in &LUT[1..] {
        let d = (a - c).abs();
        if d < best_d {
            best = c;
            best_d = d;
        }
    }
    sign * best
}

/// Quantize + dequantize with block-32 MXFP8 (E4M3 elements + E8M0 power-of-2 block scale; 1.03125 B/elem).
pub fn roundtrip_mxfp8_b32(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for (sblk, dblk) in src.chunks(32).zip(out.chunks_mut(32)) {
        let amax = sblk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if amax == 0.0 {
            continue;
        }
        // E8M0 power-of-two scale s = 2^e so amax / s <= 448.0
        let scale_exp = (amax / 448.0).log2().ceil() as i32;
        let scale = 2.0f32.powi(scale_exp);
        let inv = 1.0 / scale;
        for (d, &v) in dblk.iter_mut().zip(sblk.iter()) {
            *d = quant_dequant_e4m3(v * inv) * scale;
        }
    }
    out
}

/// Quantize + dequantize with block-16 NVFP4 (E2M1 elements + FP8 E4M3 block scale; 0.5625 B/elem).
pub fn roundtrip_nvfp4_b16(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    let global_amax = src.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-12);
    let gscale = global_amax / (6.0 * 448.0);
    for (sblk, dblk) in src.chunks(16).zip(out.chunks_mut(16)) {
        let amax = sblk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if amax == 0.0 {
            continue;
        }
        let s_raw = (amax / 6.0) / gscale;
        let s_q = quant_dequant_e4m3(s_raw).max(2.0f32.powi(-9)) * gscale;
        let inv = 1.0 / s_q;
        for (d, &v) in dblk.iter_mut().zip(sblk.iter()) {
            *d = quant_dequant_e2m1(v * inv) * s_q;
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct WireMetrics {
    pub rel_l2: f64,
    pub snr_db: f64,
    pub cosine: f64,
    pub bytes_per_elem: f64,
}

pub fn measure(ref_v: &[f32], got_v: &[f32], bytes_per_elem: f64) -> WireMetrics {
    let (mut sig2, mut err2, mut dot, mut got2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&r, &g) in ref_v.iter().zip(got_v.iter()) {
        let (rf, gf) = (r as f64, g as f64);
        sig2 += rf * rf;
        got2 += gf * gf;
        dot += rf * gf;
        let d = rf - gf;
        err2 += d * d;
    }
    let rel_l2 = (err2 / sig2.max(1e-30)).sqrt();
    let snr_db = 10.0 * (sig2 / err2.max(1e-30)).log10();
    let cosine = dot / (sig2.sqrt() * got2.sqrt()).max(1e-30);
    WireMetrics { rel_l2, snr_db, cosine, bytes_per_elem }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesize realistic LLM hidden activations with 40× channel outliers (as seen in Qwen/DeepSeek)
    /// and sum 8 TP ranks comparing Raw vs Free-Hadamard MXFP8 (3.88× less wire) & NVFP4 (7.11× less wire).
    #[test]
    fn frontier3_free_hadamard_wire_probe_outperforms_raw_outliers() {
        const W: usize = 8;
        const H: usize = 4096;
        let mut state: u64 = 0x5EED_F00D_1234_5678;
        let mut next_norm = || -> f32 {
            // Box-Muller deterministic Gaussian
            let mut u = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-9, 1.0 - 1e-9)
            };
            ((-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32
        };

        // 8 ranks' partials with realistic 40x channel outliers on 4 outlier channels
        let mut partials = vec![vec![0.0f32; H]; W];
        for r in 0..W {
            for c in 0..H {
                let mut v = next_norm();
                if c == 17 || c == 513 || c == 2049 || c == 3800 {
                    v *= 40.0;
                }
                partials[r][c] = v;
            }
        }
        let mut ref_sum = vec![0.0f32; H];
        for r in 0..W {
            for c in 0..H {
                ref_sum[c] += partials[r][c];
            }
        }

        // 1. Raw (unrotated) MXFP8 & NVFP4 sum
        let mut raw_mx8 = vec![0.0f32; H];
        let mut raw_nv4 = vec![0.0f32; H];
        for r in 0..W {
            let q8 = roundtrip_mxfp8_b32(&partials[r]);
            let q4 = roundtrip_nvfp4_b16(&partials[r]);
            for c in 0..H {
                raw_mx8[c] += q8[c];
                raw_nv4[c] += q4[c];
            }
        }

        // 2. Free-Hadamard (EXL3 y_raw domain): partials ALREADY rotated by H_128; reduce in H_128 domain, then H_128^-1
        let mut had_mx8 = vec![0.0f32; H];
        let mut had_nv4 = vec![0.0f32; H];
        for r in 0..W {
            let mut rot = partials[r].clone();
            wht128_inplace(&mut rot);
            let q8 = roundtrip_mxfp8_b32(&rot);
            let q4 = roundtrip_nvfp4_b16(&rot);
            for c in 0..H {
                had_mx8[c] += q8[c];
                had_nv4[c] += q4[c];
            }
        }
        wht128_inplace(&mut had_mx8);
        wht128_inplace(&mut had_nv4);

        let m_raw8 = measure(&ref_sum, &raw_mx8, 33.0 / 32.0);
        let m_had8 = measure(&ref_sum, &had_mx8, 33.0 / 32.0);
        let m_raw4 = measure(&ref_sum, &raw_nv4, 9.0 / 16.0);
        let m_had4 = measure(&ref_sum, &had_nv4, 9.0 / 16.0);

        // Measure the 15 normal channels sharing a block with each 40x outlier (where raw block-quant collapses!)
        let mut norm_ref = Vec::new();
        let mut norm_raw4 = Vec::new();
        let mut norm_had4 = Vec::new();
        for oc in [17usize, 513, 2049, 3800] {
            let blk0 = (oc / 16) * 16;
            for c in blk0..blk0 + 16 {
                if c != oc {
                    norm_ref.push(ref_sum[c]);
                    norm_raw4.push(raw_nv4[c]);
                    norm_had4.push(had_nv4[c]);
                }
            }
        }
        let mn_raw4 = measure(&norm_ref, &norm_raw4, 9.0 / 16.0);
        let mn_had4 = measure(&norm_ref, &norm_had4, 9.0 / 16.0);

        println!(
            "[Frontier 3 Free-Hadamard Wire Probe (W={W}, H={H}, 40x outliers)]\n\
             \x20 Raw MXFP8  (3.88x comp): rel_l2={:.4} SNR={:.2} dB cos={:.6}\n\
             \x20 Had MXFP8  (3.88x comp): rel_l2={:.4} SNR={:.2} dB cos={:.6}\n\
             \x20 Raw NVFP4  (7.11x comp): rel_l2={:.4} SNR={:.2} dB cos={:.6} | outlier-block normal-ch SNR={:.2} dB\n\
             \x20 Had NVFP4  (7.11x comp): rel_l2={:.4} SNR={:.2} dB cos={:.6} | outlier-block normal-ch SNR={:.2} dB",
            m_raw8.rel_l2, m_raw8.snr_db, m_raw8.cosine,
            m_had8.rel_l2, m_had8.snr_db, m_had8.cosine,
            m_raw4.rel_l2, m_raw4.snr_db, m_raw4.cosine, mn_raw4.snr_db,
            m_had4.rel_l2, m_had4.snr_db, m_had4.cosine, mn_had4.snr_db,
        );
        // Hadamard rotation preserves normal channels inside outlier blocks & achieves >0.999 cosine for MXFP8!
        assert!(m_had8.snr_db >= m_raw8.snr_db, "Had MXFP8 SNR ({:.2}) should be >= raw ({:.2})", m_had8.snr_db, m_raw8.snr_db);
        assert!(mn_had4.snr_db > mn_raw4.snr_db + 3.0, "Had NVFP4 outlier-block normal-ch SNR ({:.2}) should beat raw ({:.2})", mn_had4.snr_db, mn_raw4.snr_db);
        assert!(m_had8.cosine > 0.999, "Had MXFP8 cosine {:.6}", m_had8.cosine);
        assert!(m_had4.cosine > 0.990, "Had NVFP4 cosine {:.6}", m_had4.cosine);
    }
}
