//! `ergo::tfq5` — TensorFold `TFQ5` (`PWV5` v5 + `TFP5` v5) parser, `XXH64` validator,
//! UMA-bounded 16 MiB `pread` layer reader (`evict_file_cache` on drop), `InnerTp`/`Ep`/
//! Buddy-Mirrored rank slicers, exact CPU FP32 reference `tfq5_gemv_f32`, and synthetic
//! `Ergo-TFQ5` checkpoint generator.
//!
//! Verified directly against live `TensorFold/Ergo-TFQ-Balanced` (`426.4 GiB`, `63` MoE layers):
//!   - `pw_v5_tables.bin`: `PWV5` v5 (`lut_fp16[2048]` + `lut_e4m3[2048]`, `XXH64 = 0x199fbd51c959fd69`)
//!   - `moe_L{01..63}.tffp5`: `TFP5` v5 (`512` tensors = `2 * 256` experts: `e{000..255}.{up,down}`,
//!     NO `.gate`, `rate_x2 = 6` = `3.0 bpw`, `flags = 0x3` with distinct per-expert FP16 `su`/`sv`,
//!     and `snr_db: f32` at meta offset `92..96`).
//!   - Also parses `TFP5_FLAG_PER_ROWBLK_RATE (0x4)` (`block_meta_off`) for future `Compact`/`Pro`/`Ultra` packs!

use crate::ergo::config::{bf16_to_f32, f32_to_bf16_rne, ErgoConfig};
use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const PWV5_MAGIC: u32 = 0x3556_5750; // ASCII "PWV5"
pub const PWV5_VERSION: u32 = 5;
pub const PWV5_LUT_SIZE: usize = 2048;
pub const PWV5_MUL_CONST: u32 = 0x61C8_8647;
pub const PWV5_SEED_INIT: u32 = 0x0000_5A5A;
pub const PWV5_LUT_SHIFT: u32 = 21;
pub const PWV5_MIN_FILE_BYTES: usize = 64 + PWV5_LUT_SIZE * 2 + PWV5_LUT_SIZE; // 6,208 B

pub const TFP5_MAGIC: u32 = 0x3550_4654; // ASCII "TFP5"
pub const TFP5_VERSION: u32 = 5;
pub const TFP5_ALIGN: u64 = 16_384; // 16 KiB section alignment

pub const TFP5_FLAG_HAS_SU: u32 = 0x1;
pub const TFP5_FLAG_HAS_SV: u32 = 0x2;
pub const TFP5_FLAG_PER_ROWBLK_RATE: u32 = 0x4;
pub const TFP5_NO_VEC: u32 = 0xFFFF_FFFF;

pub const TFQ5_BLOCK: usize = 128;
pub const TFQ5_TILES_PER_BLK: usize = 64; // 8x8 tiles of 16x16
pub const INV_SQRT128: f32 = 0.088_388_35; // 1 / sqrt(128) = 0.08838834764831845

/// Bounded `pread` chunk size (16 MiB) to keep GB10 UMA peak host RAM `< 64 MiB`.
const PREAD_CHUNK_BYTES: usize = 16 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PwV5Header {
    pub magic: u32,
    pub version: u32,
    pub lut_size: u32,
    pub mul_const: u32,
    pub seed_init: u32,
    pub lut_shift: u32,
    pub table_kind: u32,
    pub flags: u32,
    pub payload_xxh64: u64,
    pub reserved: [u8; 24],
}
const _: () = assert!(std::mem::size_of::<PwV5Header>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tfp5Header {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub flags: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_su_sv: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
}
const _: () = assert!(std::mem::size_of::<Tfp5Header>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tfp5TensorMeta {
    pub name: [u8; 56],
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: u32,
    pub su_off: u32,
    pub sv_off: u32,
    /// Quantizer SQNR in dB (e.g. `16.3519 dB` in `Ergo-TFQ-Balanced`) — NOT zero padding!
    pub snr_db: f32,
    pub word_off: u64,
    pub word_count: u64,
    pub weight_xxh64: u64,
    pub block_meta_off: u64,
}
const _: () = assert!(std::mem::size_of::<Tfp5TensorMeta>() == 128);

impl Tfp5TensorMeta {
    pub fn name_str(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..end]).unwrap_or("")
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == 128, "Tfp5TensorMeta expects 128 B, got {}", b.len());
        let mut name = [0u8; 56];
        name.copy_from_slice(&b[0..56]);
        let r32 = |off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let r64 = |off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        Ok(Self {
            name,
            r: r32(56),
            c: r32(60),
            orig_r: r32(64),
            orig_c: r32(68),
            rate_x2: r32(72),
            flags: r32(76),
            sc_off: r32(80),
            su_off: r32(84),
            sv_off: r32(88),
            snr_db: f32::from_le_bytes(b[92..96].try_into().unwrap()),
            word_off: r64(96),
            word_count: r64(104),
            weight_xxh64: r64(112),
            block_meta_off: r64(120),
        })
    }

    pub fn to_bytes(&self) -> [u8; 128] {
        let mut b = [0u8; 128];
        b[0..56].copy_from_slice(&self.name);
        b[56..60].copy_from_slice(&self.r.to_le_bytes());
        b[60..64].copy_from_slice(&self.c.to_le_bytes());
        b[64..68].copy_from_slice(&self.orig_r.to_le_bytes());
        b[68..72].copy_from_slice(&self.orig_c.to_le_bytes());
        b[72..76].copy_from_slice(&self.rate_x2.to_le_bytes());
        b[76..80].copy_from_slice(&self.flags.to_le_bytes());
        b[80..84].copy_from_slice(&self.sc_off.to_le_bytes());
        b[84..88].copy_from_slice(&self.su_off.to_le_bytes());
        b[88..92].copy_from_slice(&self.sv_off.to_le_bytes());
        b[92..96].copy_from_slice(&self.snr_db.to_le_bytes());
        b[96..104].copy_from_slice(&self.word_off.to_le_bytes());
        b[104..112].copy_from_slice(&self.word_count.to_le_bytes());
        b[112..120].copy_from_slice(&self.weight_xxh64.to_le_bytes());
        b[120..128].copy_from_slice(&self.block_meta_off.to_le_bytes());
        b
    }
}

impl Tfp5Header {
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == 64, "Tfp5Header expects 64 B, got {}", b.len());
        let r32 = |off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let r64 = |off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        Ok(Self {
            magic: r32(0),
            version: r32(4),
            num_tensors: r32(8),
            flags: r32(12),
            off_meta: r64(16),
            off_scales: r64(24),
            off_su_sv: r64(32),
            off_weights: r64(40),
            total_scale_halfs: r64(48),
            total_weight_words: r64(56),
        })
    }

    pub fn to_bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..8].copy_from_slice(&self.version.to_le_bytes());
        b[8..12].copy_from_slice(&self.num_tensors.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..24].copy_from_slice(&self.off_meta.to_le_bytes());
        b[24..32].copy_from_slice(&self.off_scales.to_le_bytes());
        b[32..40].copy_from_slice(&self.off_su_sv.to_le_bytes());
        b[40..48].copy_from_slice(&self.off_weights.to_le_bytes());
        b[48..56].copy_from_slice(&self.total_scale_halfs.to_le_bytes());
        b[56..64].copy_from_slice(&self.total_weight_words.to_le_bytes());
        b
    }
}

// =============================================================================
// 1. Pure-Rust 32-Byte-Striped XXH64 + Exact IEEE-754 FP16 & FP8 E4M3FN Math
// =============================================================================

const XXH64_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH64_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH64_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH64_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH64_P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn xxh64_round(mut acc: u64, input: u64) -> u64 {
    acc = acc.wrapping_add(input.wrapping_mul(XXH64_P2));
    acc = acc.rotate_left(31);
    acc.wrapping_mul(XXH64_P1)
}

#[inline]
fn xxh64_merge_round(mut acc: u64, val: u64) -> u64 {
    let v = xxh64_round(0, val);
    acc ^= v;
    acc.wrapping_mul(XXH64_P1).wrapping_add(XXH64_P4)
}

/// Bit-exact XXH64 (`seed = 0` for `PWV5` and `TFP5` checksums).
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let len = data.len();
    let mut i = 0usize;
    let mut h: u64;

    if len >= 32 {
        let mut v1 = seed.wrapping_add(XXH64_P1).wrapping_add(XXH64_P2);
        let mut v2 = seed.wrapping_add(XXH64_P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH64_P1);

        let limit = len - 32;
        while i <= limit {
            let k1 = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            let k2 = u64::from_le_bytes(data[i + 8..i + 16].try_into().unwrap());
            let k3 = u64::from_le_bytes(data[i + 16..i + 24].try_into().unwrap());
            let k4 = u64::from_le_bytes(data[i + 24..i + 32].try_into().unwrap());
            v1 = xxh64_round(v1, k1);
            v2 = xxh64_round(v2, k2);
            v3 = xxh64_round(v3, k3);
            v4 = xxh64_round(v4, k4);
            i += 32;
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = xxh64_merge_round(h, v1);
        h = xxh64_merge_round(h, v2);
        h = xxh64_merge_round(h, v3);
        h = xxh64_merge_round(h, v4);
    } else {
        h = seed.wrapping_add(XXH64_P5);
    }

    h = h.wrapping_add(len as u64);

    while i + 8 <= len {
        let k1 = xxh64_round(0, u64::from_le_bytes(data[i..i + 8].try_into().unwrap()));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(XXH64_P1).wrapping_add(XXH64_P4);
        i += 8;
    }
    if i + 4 <= len {
        let k = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as u64;
        h ^= k.wrapping_mul(XXH64_P1);
        h = h.rotate_left(23).wrapping_mul(XXH64_P2).wrapping_add(XXH64_P3);
        i += 4;
    }
    while i < len {
        h ^= (data[i] as u64).wrapping_mul(XXH64_P5);
        h = h.rotate_left(11).wrapping_mul(XXH64_P1);
        i += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(XXH64_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH64_P3);
    h ^= h >> 32;
    h
}

/// Exact IEEE-754 binary16 (`__half`) -> `f32` conversion (handles subnormals, zeros, inf/nan).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Exact IEEE-754 `f32` -> binary16 (`__half`) round-to-nearest-even.
#[inline]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00; // Inf
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half_bit = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = m & mask;
        let mut q = m >> shift;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = mant & 0x1FFF;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q == 0x0400 {
            let e_inc = (e + 1) as u16;
            if e_inc >= 31 {
                return sign | 0x7C00;
            }
            return sign | (e_inc << 10);
        }
    }
    sign | ((e as u16) << 10) | (q as u16)
}

/// Convert finite `f32` to NVIDIA FP8 `E4M3FN` (bias 7, max 448.0, satfinite).
#[inline]
pub fn f32_to_e4m3_fn(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a == 0.0 || !a.is_finite() {
        return sign;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    let e4 = exp + 7;
    if e4 <= 0 {
        let shift = (1 - e4) as i32;
        if shift > 4 {
            return sign;
        }
        let full = 0x0080_0000u32 | mant;
        let sh = (20 + shift) as u32;
        let half = 1u32 << (sh - 1);
        let rem = full & ((1u32 << sh) - 1);
        let mut q = full >> sh;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        if q >= 8 {
            return sign | 0x08; // normal exp=1, mant=0
        }
        return sign | (q as u8);
    }
    let rem = mant & 0x000F_FFFF;
    let mut m3 = mant >> 20;
    let mut e_out = e4 as u32;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e_out += 1;
        }
    }
    if e_out > 15 || (e_out == 15 && m3 >= 7) {
        return sign | 0x7E; // 448.0 max finite E4M3FN
    }
    sign | ((e_out as u8) << 3) | (m3 as u8)
}

// =============================================================================
// 2. Shared Codebook `pw_v5_tables.bin` (`PWV5` v5)
// =============================================================================

#[derive(Clone, Debug)]
pub struct Tfq5Tables {
    pub hdr: PwV5Header,
    pub lut_fp16: Vec<u16>,  // [2048] IEEE FP16
    pub lut_f32: Vec<f32>,   // [2048] pre-converted F32 for CPU oracle
    pub lut_e4m3: Vec<u8>,   // [2048] FP8 E4M3FN
}

impl Tfq5Tables {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("pw_v5_tables.bin");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read TFQ5 codebook {}", path.display()))?;
        Self::from_bytes(&bytes)
            .with_context(|| format!("parse TFQ5 codebook {}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= PWV5_MIN_FILE_BYTES,
            "pw_v5_tables.bin too short: {} < {PWV5_MIN_FILE_BYTES}",
            bytes.len()
        );
        let r32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let r64 = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let mut reserved = [0u8; 24];
        reserved.copy_from_slice(&bytes[40..64]);
        let hdr = PwV5Header {
            magic: r32(0),
            version: r32(4),
            lut_size: r32(8),
            mul_const: r32(12),
            seed_init: r32(16),
            lut_shift: r32(20),
            table_kind: r32(24),
            flags: r32(28),
            payload_xxh64: r64(32),
            reserved,
        };
        ensure!(hdr.magic == PWV5_MAGIC, "bad PWV5 magic {:#010x}", hdr.magic);
        ensure!(hdr.version == PWV5_VERSION, "bad PWV5 version {}", hdr.version);
        ensure!(hdr.lut_size as usize == PWV5_LUT_SIZE, "bad PWV5 lut_size {}", hdr.lut_size);
        ensure!(hdr.mul_const == PWV5_MUL_CONST, "bad PWV5 mul_const {:#010x}", hdr.mul_const);
        ensure!(hdr.seed_init == PWV5_SEED_INIT, "bad PWV5 seed_init {:#010x}", hdr.seed_init);
        ensure!(hdr.lut_shift == PWV5_LUT_SHIFT, "bad PWV5 lut_shift {}", hdr.lut_shift);

        let payload = &bytes[64..PWV5_MIN_FILE_BYTES];
        let got_hash = xxh64(payload, 0);
        ensure!(
            got_hash == hdr.payload_xxh64,
            "PWV5 payload XXH64 mismatch: got {got_hash:#018x}, header {:#018x}",
            hdr.payload_xxh64
        );

        let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_f32 = Vec::with_capacity(PWV5_LUT_SIZE);
        for i in 0..PWV5_LUT_SIZE {
            let off = 64 + i * 2;
            let h = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            let fv = f16_to_f32(h);
            ensure!(fv.is_finite(), "PWV5 lut_fp16[{i}] is non-finite ({h:#06x})");
            lut_fp16.push(h);
            lut_f32.push(fv);
        }
        let lut_e4m3 = bytes[64 + PWV5_LUT_SIZE * 2..PWV5_MIN_FILE_BYTES].to_vec();
        Ok(Self { hdr, lut_fp16, lut_f32, lut_e4m3 })
    }

    /// Build a deterministic synthetic Gaussian-like 2048-entry `PWV5` v5 codebook (16 KiB).
    pub fn synthetic() -> (Self, Vec<u8>) {
        let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_f32 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_e4m3 = Vec::with_capacity(PWV5_LUT_SIZE);
        for i in 0..PWV5_LUT_SIZE {
            // Smooth monotone curve in [-3.2, +3.2] approximating N(0,1) quantiles
            let u = ((i as f64) + 0.5) / (PWV5_LUT_SIZE as f64) * 2.0 - 1.0; // (-1, 1)
            let v = (u * 1.85 + u * u * u * 1.35) as f32;
            let h = f32_to_f16_rne(v);
            let f = f16_to_f32(h);
            lut_fp16.push(h);
            lut_f32.push(f);
            lut_e4m3.push(f32_to_e4m3_fn(f));
        }
        let mut payload = Vec::with_capacity(PWV5_LUT_SIZE * 3);
        for &h in &lut_fp16 {
            payload.extend_from_slice(&h.to_le_bytes());
        }
        payload.extend_from_slice(&lut_e4m3);
        let hash = xxh64(&payload, 0);
        let hdr = PwV5Header {
            magic: PWV5_MAGIC,
            version: PWV5_VERSION,
            lut_size: PWV5_LUT_SIZE as u32,
            mul_const: PWV5_MUL_CONST,
            seed_init: PWV5_SEED_INIT,
            lut_shift: PWV5_LUT_SHIFT,
            table_kind: 0,
            flags: 0,
            payload_xxh64: hash,
            reserved: [0u8; 24],
        };
        let mut file = vec![0u8; 16_384];
        file[0..4].copy_from_slice(&hdr.magic.to_le_bytes());
        file[4..8].copy_from_slice(&hdr.version.to_le_bytes());
        file[8..12].copy_from_slice(&hdr.lut_size.to_le_bytes());
        file[12..16].copy_from_slice(&hdr.mul_const.to_le_bytes());
        file[16..20].copy_from_slice(&hdr.seed_init.to_le_bytes());
        file[20..24].copy_from_slice(&hdr.lut_shift.to_le_bytes());
        file[24..28].copy_from_slice(&hdr.table_kind.to_le_bytes());
        file[28..32].copy_from_slice(&hdr.flags.to_le_bytes());
        file[32..40].copy_from_slice(&hdr.payload_xxh64.to_le_bytes());
        file[64..64 + payload.len()].copy_from_slice(&payload);
        (Self { hdr, lut_fp16, lut_f32, lut_e4m3 }, file)
    }
}

// =============================================================================
// 3. Normative Bit-Exact TFQ5 Math (FWHT-128, Tile Unpack, CPU GEMV Oracle)
// =============================================================================

/// Exact 128-point orthonormal Sylvester FWHT (`H_128 = 1/sqrt(128) * H_2^{\otimes 7}`).
pub fn fwht128_f32(v: &mut [f32; 128]) {
    let mut len = 1usize;
    while len < 128 {
        let step = len * 2;
        let mut i = 0usize;
        while i < 128 {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT128;
    }
}

/// Bit-exact Rust equivalent of PTX `__funnelshift_l(lo, hi, off)` (safe when `off == 0`!).
#[inline]
pub fn funnelshift_l(lo: u32, hi: u32, off: u32) -> u32 {
    let s = off & 31;
    if s == 0 {
        hi
    } else {
        (hi << s) | (lo >> (32 - s))
    }
}

/// Decode one warp lane's 8 `(state_u16, lut_idx)` entries for a `16 x 16` tile `tw` at `rate_x2`.
#[inline]
pub fn tfq5_decode_tile_lane(tw: &[u32], rate_x2: u32, lane: u32) -> [(u16, usize); 8] {
    let ke = rate_x2 >> 1;
    let ko = (rate_x2 + 1) >> 1;
    let nw = 4 * rate_x2;
    let vword = |idx: u32| -> u32 {
        if idx == 0 {
            PWV5_SEED_INIT
        } else if idx <= nw {
            tw[(idx - 1) as usize]
        } else {
            0
        }
    };
    let b0 = 16 + 4 * lane * rate_x2 + ke;
    let widx = b0 >> 5;
    let off = b0 & 31;
    let t0 = vword(widx);
    let t1 = vword(widx + 1);
    let t2 = vword(widx + 2);
    let hi32 = funnelshift_l(t1, t0, off);
    let lo32 = funnelshift_l(t2, t1, off);
    let bits = ((hi32 as u64) << 32) | (lo32 as u64);

    let mut out = [(0u16, 0usize); 8];
    for pair in 0..4u32 {
        let st_e = ((bits >> (48 - pair * rate_x2)) & 0xFFFF) as u32;
        let st_o = ((bits >> (48 - pair * rate_x2 - ko)) & 0xFFFF) as u32;
        let idx_e = (st_e.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
        let idx_o = (st_o.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
        out[(2 * pair) as usize] = (st_e as u16, idx_e);
        out[(2 * pair + 1) as usize] = (st_o as u16, idx_o);
    }
    out
}

/// Exact tile `(row, col)` placement in `[0..16) x [0..16)` for `lane ∈ 0..32`, `j ∈ 0..8`.
#[inline]
pub fn tfq5_tile_pos(lane: u32, j: u32) -> (usize, usize) {
    let g = lane >> 2;
    let t = lane & 3;
    let half_n = j >> 2;
    let pair_in_half = (j >> 1) & 1;
    let eo = j & 1;
    let row = (8 * half_n + g) as usize;
    let col = (8 * pair_in_half + 2 * t + eo) as usize;
    (row, col)
}

/// Bit-exact CPU FP32 reference matrix-vector product for one `TFQ5` matrix `[r, c]`
/// (`r % 128 == 0`, `c % 128 == 0`), supporting both uniform `rate_x2` and per-rowblk `rowblk_rates`.
#[allow(clippy::too_many_arguments)]
pub fn tfq5_gemv_f32(
    weights: &[u32],
    scales: &[u16],
    su: Option<&[u16]>,
    sv: Option<&[u16]>,
    lut_f32: &[f32],
    x: &[f32],
    r: usize,
    c: usize,
    uniform_rate_x2: u32,
    rowblk_rates: Option<&[u8]>,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), c);
    debug_assert_eq!(r % TFQ5_BLOCK, 0);
    debug_assert_eq!(c % TFQ5_BLOCK, 0);
    let nbr = r / TFQ5_BLOCK;
    let nbc = c / TFQ5_BLOCK;

    // 1. Pre-rotate input x^(bc) = H_128(su^(bc) * x^(bc))
    let mut x_rot = vec![0.0f32; c];
    for bc in 0..nbc {
        let mut blk = [0.0f32; 128];
        let base = bc * 128;
        match su {
            Some(su_slice) => {
                for i in 0..128 {
                    blk[i] = f16_to_f32(su_slice[base + i]) * x[base + i];
                }
            }
            None => blk.copy_from_slice(&x[base..base + 128]),
        }
        fwht128_f32(&mut blk);
        x_rot[base..base + 128].copy_from_slice(&blk);
    }

    // 2. Accumulate quantized super-blocks `(br, bc)` with `tc8`-major `16x16` tiles
    let mut y = vec![0.0f32; r];
    let mut w_cursor = 0usize;
    for br in 0..nbr {
        let rate_x2 = rowblk_rates.map_or(uniform_rate_x2, |arr| arr[br] as u32);
        let tw = (4 * rate_x2) as usize;
        let blk_words = TFQ5_TILES_PER_BLK * tw;
        let mut y_rot = [0.0f32; 128];

        for bc in 0..nbc {
            let sc = f16_to_f32(scales[br * nbc + bc]);
            let blk_w = &weights[w_cursor..w_cursor + blk_words];
            w_cursor += blk_words;
            let xr_base = bc * 128;
            let mut blk_acc = [0.0f32; 128];

            for tc8 in 0..8usize {
                for tr8 in 0..8usize {
                    let tile_idx = 8 * tc8 + tr8;
                    let tw_slice = &blk_w[tile_idx * tw..(tile_idx + 1) * tw];
                    for lane in 0..32u32 {
                        let decoded = tfq5_decode_tile_lane(tw_slice, rate_x2, lane);
                        for (j, &(_st, lut_idx)) in decoded.iter().enumerate() {
                            let (lr, lc) = tfq5_tile_pos(lane, j as u32);
                            let wv = lut_f32[lut_idx];
                            blk_acc[tr8 * 16 + lr] += wv * x_rot[xr_base + tc8 * 16 + lc];
                        }
                    }
                }
            }
            for i in 0..128 {
                y_rot[i] += sc * blk_acc[i];
            }
        }

        // 3. Inverse FWHT-128 + multiply by sv^(br)
        fwht128_f32(&mut y_rot);
        let y_base = br * 128;
        match sv {
            Some(sv_slice) => {
                for i in 0..128 {
                    y[y_base + i] = f16_to_f32(sv_slice[y_base + i]) * y_rot[i];
                }
            }
            None => y[y_base..y_base + 128].copy_from_slice(&y_rot),
        }
    }
    y
}

// =============================================================================
// 4. Per-Layer `moe_L{01..63}.tffp5` Reader (16 MiB `pread` + Page-Cache Evict)
// =============================================================================

/// Exact `moe_L{l:02}.tffp5` path inside a `TFQ5` checkpoint directory.
pub fn tfq5_layer_path(dir: &Path, layer_idx: usize) -> PathBuf {
    dir.join(format!("moe_L{layer_idx:02}.tffp5"))
}

fn pread_exact_chunked(file: &File, mut off: u64, dst: &mut [u8], what: &str) -> Result<()> {
    let mut pos = 0usize;
    while pos < dst.len() {
        let take = (dst.len() - pos).min(PREAD_CHUNK_BYTES);
        file.read_exact_at(&mut dst[pos..pos + take], off)
            .with_context(|| format!("pread {what} at off={off} len={take}"))?;
        off += take as u64;
        pos += take;
    }
    Ok(())
}

/// Host-side GPU-ready `TFQ5` MoE weights for ONE layer on ONE rank (either `Ep` or `InnerTp`).
/// Supports both symmetric (`up_rate_x2 == down_rate_x2`) and asymmetric (`up_rate_x2 != down_rate_x2`,
/// e.g. `asym-3.00`: `up = 5` (`2.5 bpw`), `down = 7` (`3.5 bpw`)) bitrates per layer!
pub struct Tfq5LayerHost {
    pub n_local_experts: usize,
    pub moe_ns: usize,
    pub hidden: usize,
    pub up_rate_x2: u32,
    pub down_rate_x2: u32,
    pub up_w: Vec<u32>,          // [n_local * up_words_per_e]
    pub down_w: Vec<u32>,        // [n_local * dn_words_per_e]
    pub up_scales: Vec<u16>,     // [n_local * (moe_ns/128) * (H/128)]
    pub down_scales: Vec<u16>,   // [n_local * (H/128) * (moe_ns/128)]
    pub up_su: Vec<u16>,         // [n_local * H]
    pub up_sv: Vec<u16>,         // [n_local * moe_ns]
    pub down_su: Vec<u16>,       // [n_local * moe_ns]
    pub down_sv: Vec<u16>,       // [n_local * H]
    pub up_words_per_e: usize,
    pub down_words_per_e: usize,
}

/// Streaming, UMA-safe reader for one `moe_L{l:02}.tffp5` shard (`evict_file_cache` on `Drop`).
pub struct Tfq5LayerReader {
    pub path: PathBuf,
    file: File,
    pub hdr: Tfp5Header,
    pub metas: Vec<Tfp5TensorMeta>,
    pub file_len: u64,
}

impl Drop for Tfq5LayerReader {
    fn drop(&mut self) {
        crate::cluster::evict_file_cache(&self.file, 0, 0);
    }
}

impl Tfq5LayerReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(file_len >= 64, "TFP5 file {} too short ({file_len} B)", path.display());

        let mut hbuf = [0u8; 64];
        file.read_exact_at(&mut hbuf, 0)?;
        let hdr = Tfp5Header::from_bytes(&hbuf)?;
        ensure!(hdr.magic == TFP5_MAGIC, "{}: bad TFP5 magic {:#010x}", path.display(), hdr.magic);
        ensure!(hdr.version == TFP5_VERSION, "{}: bad TFP5 version {}", path.display(), hdr.version);
        ensure!(
            hdr.num_tensors >= 2 && hdr.num_tensors % 2 == 0,
            "{}: bad num_tensors {} (expected 2 * num_experts)",
            path.display(),
            hdr.num_tensors
        );

        let meta_bytes_len = (hdr.num_tensors as usize) * 128;
        let mut mbuf = vec![0u8; meta_bytes_len];
        pread_exact_chunked(&file, hdr.off_meta, &mut mbuf, "tfp5_metas")?;
        let mut metas = Vec::with_capacity(hdr.num_tensors as usize);
        for i in 0..(hdr.num_tensors as usize) {
            metas.push(Tfp5TensorMeta::from_bytes(&mbuf[i * 128..(i + 1) * 128])?);
        }

        // Validate basic geometry of tensor pairs (e{i}.up, e{i}.down)
        let n_exp = metas.len() / 2;
        for e in 0..n_exp {
            let up = &metas[2 * e];
            let dn = &metas[2 * e + 1];
            ensure!(
                up.r % 128 == 0 && up.c % 128 == 0 && dn.r % 128 == 0 && dn.c % 128 == 0,
                "{}: expert {e} dims not 128-aligned: up=({},{}) dn=({},{})",
                path.display(),
                up.r,
                up.c,
                dn.r,
                dn.c
            );
            ensure!(
                up.r == dn.c && up.c == dn.r,
                "{}: expert {e} up/down dim mismatch: up=({},{}) dn=({},{})",
                path.display(),
                up.r,
                up.c,
                dn.r,
                dn.c
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            file,
            hdr,
            metas,
            file_len,
        })
    }

    pub fn num_experts(&self) -> usize {
        self.metas.len() / 2
    }

    /// Verify census dimensions against `ErgoConfig`.
    pub fn verify_matches_cfg(&self, cfg: &ErgoConfig) -> Result<()> {
        ensure!(
            self.num_experts() == cfg.num_experts,
            "{}: num_experts {} != cfg {}",
            self.path.display(),
            self.num_experts(),
            cfg.num_experts
        );
        let up0 = &self.metas[0];
        let dn0 = &self.metas[1];
        ensure!(
            up0.r as usize == cfg.moe_intermediate_size && up0.c as usize == cfg.hidden_size,
            "{}: e0.up shape ({},{}) != ({},{})",
            self.path.display(),
            up0.r,
            up0.c,
            cfg.moe_intermediate_size,
            cfg.hidden_size
        );
        ensure!(
            dn0.r as usize == cfg.hidden_size && dn0.c as usize == cfg.moe_intermediate_size,
            "{}: e0.down shape ({},{}) != ({},{})",
            self.path.display(),
            dn0.r,
            dn0.c,
            cfg.hidden_size,
            cfg.moe_intermediate_size
        );
        Ok(())
    }

    /// Read optional per-rowblk rate array `[r / 128]` for a tensor (`None` if uniform).
    pub fn read_rowblk_rates(&self, m: &Tfp5TensorMeta) -> Result<Option<Vec<u8>>> {
        if (m.flags & TFP5_FLAG_PER_ROWBLK_RATE) == 0 || m.block_meta_off == 0 {
            return Ok(None);
        }
        let nbr = (m.r as usize) / TFQ5_BLOCK;
        let mut out = vec![0u8; nbr];
        pread_exact_chunked(&self.file, m.block_meta_off, &mut out, "rowblk_rates")?;
        Ok(Some(out))
    }

    fn read_u16_section(&self, section_off: u64, elem_off: u32, count: usize, what: &str) -> Result<Vec<u16>> {
        let mut out = vec![0u16; count];
        let byte_off = section_off + (elem_off as u64) * 2;
        pread_exact_chunked(&self.file, byte_off, bytemuck::cast_slice_mut(&mut out), what)?;
        Ok(out)
    }

    fn read_u32_section(&self, section_off: u64, word_off: u64, count: usize, what: &str) -> Result<Vec<u32>> {
        let mut out = vec![0u32; count];
        let byte_off = section_off + word_off * 4;
        pread_exact_chunked(&self.file, byte_off, bytemuck::cast_slice_mut(&mut out), what)?;
        Ok(out)
    }

    /// Load a list of full experts (`Ep` / Buddy-Mirrored `EP` / `TP = 1`), verifying `weight_xxh64`
    /// on EVERY loaded expert tensor!
    pub fn load_experts_ep(&self, expert_gids: &[usize], verify_hash: bool) -> Result<Tfq5LayerHost> {
        ensure!(!expert_gids.is_empty(), "load_experts_ep: empty expert list");
        let m0_up = &self.metas[2 * expert_gids[0]];
        let m0_dn = &self.metas[2 * expert_gids[0] + 1];
        let up_rate_x2 = m0_up.rate_x2;
        let down_rate_x2 = m0_dn.rate_x2;
        let moe_ns = m0_up.r as usize;
        let hidden = m0_up.c as usize;
        let n_sc = (moe_ns / TFQ5_BLOCK) * (hidden / TFQ5_BLOCK);
        let up_words_per_e = m0_up.word_count as usize;
        let down_words_per_e = m0_dn.word_count as usize;
        let n_loc = expert_gids.len();

        let mut up_w = Vec::with_capacity(n_loc * up_words_per_e);
        let mut down_w = Vec::with_capacity(n_loc * down_words_per_e);
        let mut up_scales = Vec::with_capacity(n_loc * n_sc);
        let mut down_scales = Vec::with_capacity(n_loc * n_sc);
        let mut up_su = Vec::with_capacity(n_loc * hidden);
        let mut up_sv = Vec::with_capacity(n_loc * moe_ns);
        let mut down_su = Vec::with_capacity(n_loc * moe_ns);
        let mut down_sv = Vec::with_capacity(n_loc * hidden);

        let one_f16 = f32_to_f16_rne(1.0);
        for &gid in expert_gids {
            let mu = &self.metas[2 * gid];
            let md = &self.metas[2 * gid + 1];
            ensure!(
                (mu.flags & TFP5_FLAG_PER_ROWBLK_RATE) == 0 && (md.flags & TFP5_FLAG_PER_ROWBLK_RATE) == 0,
                "{}: mixed per-rowblk rate not yet wired for GPU grouped MoE (e={gid})",
                self.path.display()
            );
            ensure!(
                mu.rate_x2 == up_rate_x2 && md.rate_x2 == down_rate_x2,
                "{}: non-uniform rate_x2 across experts (got up={} dn={}, expected up={} dn={})",
                self.path.display(),
                mu.rate_x2,
                md.rate_x2,
                up_rate_x2,
                down_rate_x2
            );

            let uw = self.read_u32_section(self.hdr.off_weights, mu.word_off, mu.word_count as usize, "up_w")?;
            let dw = self.read_u32_section(self.hdr.off_weights, md.word_off, md.word_count as usize, "dn_w")?;
            if verify_hash {
                let hu = xxh64(bytemuck::cast_slice(&uw), 0);
                ensure!(
                    hu == mu.weight_xxh64,
                    "{} {}: weight_xxh64 mismatch got={hu:#018x} expected={:#018x}",
                    self.path.display(),
                    mu.name_str(),
                    mu.weight_xxh64
                );
                let hd = xxh64(bytemuck::cast_slice(&dw), 0);
                ensure!(
                    hd == md.weight_xxh64,
                    "{} {}: weight_xxh64 mismatch got={hd:#018x} expected={:#018x}",
                    self.path.display(),
                    md.name_str(),
                    md.weight_xxh64
                );
            }
            up_w.extend_from_slice(&uw);
            down_w.extend_from_slice(&dw);

            up_scales.extend_from_slice(&self.read_u16_section(self.hdr.off_scales, mu.sc_off, n_sc, "up_sc")?);
            down_scales.extend_from_slice(&self.read_u16_section(self.hdr.off_scales, md.sc_off, n_sc, "dn_sc")?);

            if (mu.flags & TFP5_FLAG_HAS_SU) != 0 && mu.su_off != TFP5_NO_VEC {
                up_su.extend_from_slice(&self.read_u16_section(self.hdr.off_su_sv, mu.su_off, hidden, "up_su")?);
            } else {
                up_su.resize(up_su.len() + hidden, one_f16);
            }
            if (mu.flags & TFP5_FLAG_HAS_SV) != 0 && mu.sv_off != TFP5_NO_VEC {
                up_sv.extend_from_slice(&self.read_u16_section(self.hdr.off_su_sv, mu.sv_off, moe_ns, "up_sv")?);
            } else {
                up_sv.resize(up_sv.len() + moe_ns, one_f16);
            }
            if (md.flags & TFP5_FLAG_HAS_SU) != 0 && md.su_off != TFP5_NO_VEC {
                down_su.extend_from_slice(&self.read_u16_section(self.hdr.off_su_sv, md.su_off, moe_ns, "dn_su")?);
            } else {
                down_su.resize(down_su.len() + moe_ns, one_f16);
            }
            if (md.flags & TFP5_FLAG_HAS_SV) != 0 && md.sv_off != TFP5_NO_VEC {
                down_sv.extend_from_slice(&self.read_u16_section(self.hdr.off_su_sv, md.sv_off, hidden, "dn_sv")?);
            } else {
                down_sv.resize(down_sv.len() + hidden, one_f16);
            }
        }

        Ok(Tfq5LayerHost {
            n_local_experts: n_loc,
            moe_ns,
            hidden,
            up_rate_x2,
            down_rate_x2,
            up_w,
            down_w,
            up_scales,
            down_scales,
            up_su,
            up_sv,
            down_su,
            down_sv,
            up_words_per_e,
            down_words_per_e,
        })
    }

    /// Load an `InnerTp` `128`-aligned inner-channel slice `[moe_i0 .. moe_i0 + moe_ns)` across all `E` experts.
    pub fn load_inner_tp(&self, moe_i0: usize, moe_ns: usize) -> Result<Tfq5LayerHost> {
        ensure!(
            moe_i0 % TFQ5_BLOCK == 0 && moe_ns % TFQ5_BLOCK == 0 && moe_ns > 0,
            "load_inner_tp: [{moe_i0}..+{moe_ns}] must be 128-aligned!"
        );
        let n_exp = self.num_experts();
        let m0_up = &self.metas[0];
        let m0_dn = &self.metas[1];
        let up_rate_x2 = m0_up.rate_x2;
        let down_rate_x2 = m0_dn.rate_x2;
        let full_inter = m0_up.r as usize;
        let hidden = m0_up.c as usize;
        ensure!(moe_i0 + moe_ns <= full_inter, "inner_tp slice out of bounds");

        let br0 = moe_i0 / TFQ5_BLOCK;
        let nbr_sub = moe_ns / TFQ5_BLOCK;
        let nbc_full = full_inter / TFQ5_BLOCK;
        let nbr_dn = hidden / TFQ5_BLOCK;
        let nbc_up = hidden / TFQ5_BLOCK;
        let up_blk_words = TFQ5_TILES_PER_BLK * 4 * (up_rate_x2 as usize);
        let dn_blk_words = TFQ5_TILES_PER_BLK * 4 * (down_rate_x2 as usize);
        let up_words_per_e = nbr_sub * nbc_up * up_blk_words;
        let down_words_per_e = nbr_dn * nbr_sub * dn_blk_words;
        let n_sc_sub = nbr_sub * nbc_up;

        // Read small scales & su_sv sections ONCE sequentially (2 MiB + 12 MiB!)
        let all_scales = self.read_u16_section(
            self.hdr.off_scales,
            0,
            self.hdr.total_scale_halfs as usize,
            "all_scales",
        )?;
        let su_sv_halfs = ((self.hdr.off_weights - self.hdr.off_su_sv) / 2) as usize;
        let all_su_sv = self.read_u16_section(self.hdr.off_su_sv, 0, su_sv_halfs, "all_su_sv")?;

        let mut up_w = vec![0u32; n_exp * up_words_per_e];
        let mut down_w = vec![0u32; n_exp * down_words_per_e];
        let mut up_scales = Vec::with_capacity(n_exp * n_sc_sub);
        let mut down_scales = Vec::with_capacity(n_exp * n_sc_sub);
        let mut up_su = Vec::with_capacity(n_exp * hidden);
        let mut up_sv = Vec::with_capacity(n_exp * moe_ns);
        let mut down_su = Vec::with_capacity(n_exp * moe_ns);
        let mut down_sv = Vec::with_capacity(n_exp * hidden);

        let one_f16 = f32_to_f16_rne(1.0);
        let dn_row_words_full = nbc_full * dn_blk_words;
        let dn_row_words_sub = nbr_sub * dn_blk_words;
        // Reusable single-expert buffer (~12 MiB) converts 64 tiny random 24 KiB preads/expert
        // (~1.03M syscalls across 63 layers!) into 1 sequential 12 MiB pread (~9x faster NVMe load!).
        let dn_full_words = nbr_dn * dn_row_words_full;
        let mut dn_tmp = vec![0u32; dn_full_words];

        for e in 0..n_exp {
            let mu = &self.metas[2 * e];
            let md = &self.metas[2 * e + 1];
            ensure!(mu.rate_x2 == up_rate_x2 && md.rate_x2 == down_rate_x2);

            // Scales
            let u_sc0 = mu.sc_off as usize + br0 * nbc_up;
            up_scales.extend_from_slice(&all_scales[u_sc0..u_sc0 + n_sc_sub]);
            let d_sc_base = md.sc_off as usize;
            for r_blk in 0..nbr_dn {
                let row0 = d_sc_base + r_blk * nbc_full + br0;
                down_scales.extend_from_slice(&all_scales[row0..row0 + nbr_sub]);
            }

            // su / sv
            if (mu.flags & TFP5_FLAG_HAS_SU) != 0 && mu.su_off != TFP5_NO_VEC {
                let s0 = mu.su_off as usize;
                up_su.extend_from_slice(&all_su_sv[s0..s0 + hidden]);
            } else {
                up_su.resize(up_su.len() + hidden, one_f16);
            }
            if (mu.flags & TFP5_FLAG_HAS_SV) != 0 && mu.sv_off != TFP5_NO_VEC {
                let s0 = mu.sv_off as usize + moe_i0;
                up_sv.extend_from_slice(&all_su_sv[s0..s0 + moe_ns]);
            } else {
                up_sv.resize(up_sv.len() + moe_ns, one_f16);
            }
            if (md.flags & TFP5_FLAG_HAS_SU) != 0 && md.su_off != TFP5_NO_VEC {
                let s0 = md.su_off as usize + moe_i0;
                down_su.extend_from_slice(&all_su_sv[s0..s0 + moe_ns]);
            } else {
                down_su.resize(down_su.len() + moe_ns, one_f16);
            }
            if (md.flags & TFP5_FLAG_HAS_SV) != 0 && md.sv_off != TFP5_NO_VEC {
                let s0 = md.sv_off as usize;
                down_sv.extend_from_slice(&all_su_sv[s0..s0 + hidden]);
            } else {
                down_sv.resize(down_sv.len() + hidden, one_f16);
            }

            // Weights: up is contiguous [br0 .. br0+nbr_sub] rows; down is read sequentially into `dn_tmp`
            // (12 MiB) and sliced in RAM to eliminate 1M tiny random NVMe reads!
            let up_off = self.hdr.off_weights + (mu.word_off + (br0 * nbc_up * up_blk_words) as u64) * 4;
            pread_exact_chunked(
                &self.file,
                up_off,
                bytemuck::cast_slice_mut(&mut up_w[e * up_words_per_e..(e + 1) * up_words_per_e]),
                "inner_tp_up_w",
            )?;

            let dn_off = self.hdr.off_weights + md.word_off * 4;
            pread_exact_chunked(
                &self.file,
                dn_off,
                bytemuck::cast_slice_mut(&mut dn_tmp),
                "inner_tp_dn_w",
            )?;
            let dn_dst = &mut down_w[e * down_words_per_e..(e + 1) * down_words_per_e];
            for r_blk in 0..nbr_dn {
                let s0 = r_blk * dn_row_words_full + br0 * dn_blk_words;
                let dst_slice = &mut dn_dst[r_blk * dn_row_words_sub..(r_blk + 1) * dn_row_words_sub];
                dst_slice.copy_from_slice(&dn_tmp[s0..s0 + dn_row_words_sub]);
            }
        }

        Ok(Tfq5LayerHost {
            n_local_experts: n_exp,
            moe_ns,
            hidden,
            up_rate_x2,
            down_rate_x2,
            up_w,
            down_w,
            up_scales,
            down_scales,
            up_su,
            up_sv,
            down_su,
            down_sv,
            up_words_per_e,
            down_words_per_e,
        })
    }
}

// =============================================================================
// 5. Synthetic `Ergo-TFQ5` Checkpoint Writer (Tests & GPU Parity Across TP 1..8)
// =============================================================================

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32_sym(state: &mut u64, scale: f32) -> f32 {
    let u = ((splitmix64_next(state) >> 40) as f32) * (1.0 / 16_777_216.0);
    (u * 2.0 - 1.0) * scale
}

fn align_up_u64(x: u64, align: u64) -> u64 {
    ((x + align - 1) / align) * align
}

/// Write a valid `TFP5` v5 layer shard (`moe_L{l:02}.tffp5`) with distinct per-expert `su`/`sv`
/// (`flags = 0x3`), non-zero `snr_db`, and valid `weight_xxh64` for every tensor!
pub fn write_synthetic_tfp5_layer(
    path: &Path,
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    rate_x2: u32,
    seed: u64,
) -> Result<()> {
    write_synthetic_tfp5_layer_asym(path, num_experts, hidden, moe_inter, rate_x2, rate_x2, seed)
}

/// Write a valid `TFP5` v5 layer shard (`moe_L{l:02}.tffp5`) supporting asymmetric
/// `(up_rate_x2, down_rate_x2)` bitrates (e.g. `asym-3.00`: `up = 5`, `down = 7`).
pub fn write_synthetic_tfp5_layer_asym(
    path: &Path,
    num_experts: usize,
    hidden: usize,
    moe_inter: usize,
    up_rate_x2: u32,
    down_rate_x2: u32,
    seed: u64,
) -> Result<()> {
    ensure!(hidden % 128 == 0 && moe_inter % 128 == 0);
    let mut rng = seed;
    let num_tensors = (num_experts * 2) as u32;
    let nbr_up = moe_inter / 128;
    let nbc_up = hidden / 128;
    let n_sc = nbr_up * nbc_up;
    let up_mat_words = n_sc * TFQ5_TILES_PER_BLK * 4 * (up_rate_x2 as usize);
    let dn_mat_words = n_sc * TFQ5_TILES_PER_BLK * 4 * (down_rate_x2 as usize);

    let mut metas = Vec::with_capacity(num_tensors as usize);
    let mut scales: Vec<u16> = Vec::with_capacity(num_experts * 2 * n_sc);
    let mut su_sv: Vec<u16> = Vec::with_capacity(num_experts * 2 * (hidden + moe_inter));
    let mut weights: Vec<u32> = Vec::with_capacity(num_experts * (up_mat_words + dn_mat_words));

    for e in 0..num_experts {
        // Distinct per-expert su/sv + scales + random valid packed trellis words
        for is_down in [false, true] {
            let (r, c, rate_x2, mat_words) = if is_down {
                (hidden, moe_inter, down_rate_x2, dn_mat_words)
            } else {
                (moe_inter, hidden, up_rate_x2, up_mat_words)
            };
            let tname = if is_down {
                format!("e{e:03}.down")
            } else {
                format!("e{e:03}.up")
            };
            let mut name_arr = [0u8; 56];
            name_arr[..tname.len()].copy_from_slice(tname.as_bytes());

            let sc_off = scales.len() as u32;
            for _ in 0..n_sc {
                let s = 0.025 + ((splitmix64_next(&mut rng) >> 40) as f32) * (0.03 / 16_777_216.0);
                scales.push(f32_to_f16_rne(s));
            }
            let su_off = su_sv.len() as u32;
            for _ in 0..c {
                let s = 0.85 + ((splitmix64_next(&mut rng) >> 40) as f32) * (0.40 / 16_777_216.0);
                let sign = if (splitmix64_next(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                su_sv.push(f32_to_f16_rne(sign * s));
            }
            let sv_off = su_sv.len() as u32;
            for _ in 0..r {
                let s = 0.50 + ((splitmix64_next(&mut rng) >> 40) as f32) * (0.80 / 16_777_216.0);
                let sign = if (splitmix64_next(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                su_sv.push(f32_to_f16_rne(sign * s));
            }
            let word_off = weights.len() as u64;
            let mut w_mat = Vec::with_capacity(mat_words);
            for _ in 0..mat_words {
                w_mat.push(splitmix64_next(&mut rng) as u32);
            }
            let hash = xxh64(bytemuck::cast_slice(&w_mat), 0);
            weights.extend_from_slice(&w_mat);

            metas.push(Tfp5TensorMeta {
                name: name_arr,
                r: r as u32,
                c: c as u32,
                orig_r: r as u32,
                orig_c: c as u32,
                rate_x2,
                flags: TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV,
                sc_off,
                su_off,
                sv_off,
                snr_db: if is_down { 15.53 } else { 16.35 },
                word_off,
                word_count: mat_words as u64,
                weight_xxh64: hash,
                block_meta_off: 0,
            });
        }
    }

    let off_meta = 64u64;
    let off_scales = align_up_u64(off_meta + (metas.len() as u64) * 128, TFP5_ALIGN);
    let off_su_sv = align_up_u64(off_scales + (scales.len() as u64) * 2, TFP5_ALIGN);
    let off_weights = align_up_u64(off_su_sv + (su_sv.len() as u64) * 2, TFP5_ALIGN);

    let hdr = Tfp5Header {
        magic: TFP5_MAGIC,
        version: TFP5_VERSION,
        num_tensors,
        flags: 0,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        total_scale_halfs: scales.len() as u64,
        total_weight_words: weights.len() as u64,
    };

    let mut f = File::create(path)?;
    f.write_all(&hdr.to_bytes())?;
    for m in &metas {
        f.write_all(&m.to_bytes())?;
    }
    let cur1 = off_meta + (metas.len() as u64) * 128;
    if off_scales > cur1 {
        f.write_all(&vec![0u8; (off_scales - cur1) as usize])?;
    }
    f.write_all(bytemuck::cast_slice(&scales))?;
    let cur2 = off_scales + (scales.len() as u64) * 2;
    if off_su_sv > cur2 {
        f.write_all(&vec![0u8; (off_su_sv - cur2) as usize])?;
    }
    f.write_all(bytemuck::cast_slice(&su_sv))?;
    let cur3 = off_su_sv + (su_sv.len() as u64) * 2;
    if off_weights > cur3 {
        f.write_all(&vec![0u8; (off_weights - cur3) as usize])?;
    }
    f.write_all(bytemuck::cast_slice(&weights))?;
    f.flush()?;
    Ok(())
}

/// Write a complete synthetic `TensorFold/Ergo-TFQ5` checkpoint directory (`config.json`,
/// `generation_config.json`, `pw_v5_tables.bin`, `moe_L{01..}.tffp5`, and non-MoE
/// `nonmoe-00001-of-00001.safetensors` + `model.safetensors.index.json`).
pub fn write_synthetic_ergo_tfq5(dir: &Path, cfg: &ErgoConfig, seed: u64) -> Result<()> {
    write_synthetic_ergo_tfq5_asym(dir, cfg, 6, 6, seed)
}

pub fn write_synthetic_ergo_tfq5_asym(
    dir: &Path,
    cfg: &ErgoConfig,
    up_rate_x2: u32,
    down_rate_x2: u32,
    seed: u64,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg)?)?;
    std::fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({
            "bos_token_id": cfg.bos_token_id,
            "eos_token_id": [1, 248],
            "temperature": 1.0,
            "top_p": 0.99,
            "max_new_tokens": 131072
        })
        .to_string(),
    )?;

    let (_tables, pw_bytes) = Tfq5Tables::synthetic();
    std::fs::write(dir.join("pw_v5_tables.bin"), &pw_bytes)?;

    let mut rng = seed;
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let qkv = cfg.qkv_dim();
    let qd = cfg.q_dim();
    let hd = cfg.head_dim;

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    fn push_f32(
        tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: Vec<f32>,
    ) {
        let bytes = bytemuck::cast_slice(&vals).to_vec();
        tensors.push((name, "F32", shape, bytes));
    }
    fn push_bf16(
        tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: Vec<u16>,
    ) {
        let bytes = bytemuck::cast_slice(&vals).to_vec();
        tensors.push((name, "BF16", shape, bytes));
    }
    let gen_bf16 = |rng: &mut u64, n: usize, scale: f32| -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16_rne(rand_f32_sym(rng, scale))).collect()
    };
    let gen_norm = |rng: &mut u64, n: usize| -> Vec<f32> {
        (0..n).map(|_| 1.0 + rand_f32_sym(rng, 0.08)).collect()
    };

    let emb: Vec<f32> = (0..v * h).map(|_| rand_f32_sym(&mut rng, 0.12)).collect();
    push_f32(&mut tensors, "tok_embeddings.weight".into(), vec![v, h], emb);
    push_f32(&mut tensors, "norm.weight".into(), vec![h], gen_norm(&mut rng, h));
    let out_w = gen_bf16(&mut rng, v * h, 0.06);
    push_bf16(&mut tensors, "output.weight".into(), vec![v, h], out_w);

    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        push_f32(&mut tensors, format!("{p}.attention_norm.weight"), vec![h], gen_norm(&mut rng, h));
        push_f32(&mut tensors, format!("{p}.post_attention_norm.weight"), vec![h], gen_norm(&mut rng, h));
        let ra: Vec<f32> = (0..h).map(|_| rand_f32_sym(&mut rng, 0.5)).collect();
        push_f32(&mut tensors, format!("{p}.post_attention_residual.scale"), vec![h], ra);
        push_f32(&mut tensors, format!("{p}.ffn_norm.weight"), vec![h], gen_norm(&mut rng, h));
        push_f32(&mut tensors, format!("{p}.post_ffn_norm.weight"), vec![h], gen_norm(&mut rng, h));
        let rf: Vec<f32> = (0..h).map(|_| rand_f32_sym(&mut rng, 0.5)).collect();
        push_f32(&mut tensors, format!("{p}.post_ffn_residual.scale"), vec![h], rf);

        let wqkv = gen_bf16(&mut rng, qkv * h, 0.05);
        push_bf16(&mut tensors, format!("{p}.attention.wqkv.weight"), vec![qkv, h], wqkv);
        let wo = gen_bf16(&mut rng, h * qd, 0.05);
        push_bf16(&mut tensors, format!("{p}.attention.wo.weight"), vec![h, qd], wo);
        push_f32(&mut tensors, format!("{p}.attention.q_norm.weight"), vec![hd], gen_norm(&mut rng, hd));
        push_f32(&mut tensors, format!("{p}.attention.k_norm.weight"), vec![hd], gen_norm(&mut rng, hd));

        if cfg.is_dense_layer(l) {
            let di = cfg.first_dense_intermediate_size;
            let up = gen_bf16(&mut rng, di * h, 0.05);
            let dn = gen_bf16(&mut rng, h * di, 0.05);
            push_bf16(&mut tensors, format!("{p}.feed_forward.up.weight"), vec![di, h], up);
            push_bf16(&mut tensors, format!("{p}.feed_forward.down.weight"), vec![h, di], dn);
        } else {
            let e = cfg.num_experts;
            let si = cfg.shared_intermediate_size;
            let gk = gen_bf16(&mut rng, h * e, 0.08);
            push_bf16(&mut tensors, format!("{p}.feed_forward.gate_kernel"), vec![h, e], gk);
            let rb: Vec<f32> = (0..e).map(|_| rand_f32_sym(&mut rng, 0.05)).collect();
            push_f32(&mut tensors, format!("{p}.feed_forward.router_bias"), vec![e], rb);
            let en = gen_norm(&mut rng, e * h);
            push_f32(&mut tensors, format!("{p}.feed_forward.expert_output_norm.scale"), vec![e, h], en);
            let su = gen_bf16(&mut rng, h * si, 0.05);
            push_bf16(&mut tensors, format!("{p}.feed_forward.shared_up_proj"), vec![h, si], su);
            let sd = gen_bf16(&mut rng, si * h, 0.05);
            push_bf16(&mut tensors, format!("{p}.feed_forward.shared_down_proj"), vec![si, h], sd);
            push_f32(&mut tensors, format!("{p}.feed_forward.shared_expert_output_norm.scale"), vec![h], gen_norm(&mut rng, h));

            write_synthetic_tfp5_layer_asym(
                &tfq5_layer_path(dir, l),
                e,
                h,
                cfg.moe_intermediate_size,
                up_rate_x2,
                down_rate_x2,
                seed ^ ((l as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            )?;
        }
    }

    // Write single non-MoE safetensors shard + model.safetensors.index.json
    let shard_name = "nonmoe-00001-of-00001.safetensors";
    let mut hdr_map = serde_json::Map::new();
    let mut weight_map = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, data) in &tensors {
        let end = off + data.len();
        hdr_map.insert(
            name.clone(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, end] }),
        );
        weight_map.insert(name.clone(), serde_json::Value::String(shard_name.into()));
        off = end;
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr_map))?;
    let mut f = File::create(dir.join(shard_name))?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for (_, _, _, data) in &tensors {
        f.write_all(data)?;
    }
    f.flush()?;

    let idx_json = serde_json::json!({
        "metadata": { "total_size": off },
        "weight_map": weight_map,
    });
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&idx_json)?)?;
    // Ensure `bf16_to_f32` import stays used for downstream helpers
    let _ = bf16_to_f32(0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_standard_vectors() {
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        let msg = b"The quick brown fox jumps over the lazy dog";
        assert_eq!(xxh64(msg, 0), 0x0B24_2D36_1FDA_71BC);
    }

    #[test]
    fn tfq5_golden_live_moe_l01_tile0_unpack() {
        // Live verified golden vector from TensorFold/Ergo-TFQ-Balanced moe_L01.tffp5 e000.up!
        let mut tw = [0u32; 24];
        tw[0] = 0xcd73_ba87;
        tw[1] = 0x537c_86a0;
        tw[2] = 0x645a_5f99;
        tw[3] = 0x5ae3_0fff;
        tw[4] = 0x1dae_1513;
        tw[5] = 0x6536_db06;

        let got = tfq5_decode_tile_lane(&tw, 6, 0);
        let expected: [(u16, usize, usize, usize); 8] = [
            (0xd2d6, 478, 0, 0),
            (0x96b3, 1775, 0, 1),
            (0xb59a, 1228, 0, 8),
            (0xacd7, 1741, 0, 9),
            (0x66b9, 1147, 8, 0),
            (0x35ce, 409, 8, 1),
            (0xae77, 1531, 8, 8),
            (0x73ba, 256, 8, 9),
        ];
        for (j, &(exp_st, exp_idx, exp_r, exp_c)) in expected.iter().enumerate() {
            assert_eq!(got[j], (exp_st, exp_idx), "mismatch at j={j}");
            assert_eq!(tfq5_tile_pos(0, j as u32), (exp_r, exp_c), "pos mismatch at j={j}");
        }
    }

    #[test]
    fn fwht128_is_self_inverse_and_f16_roundtrip() {
        let mut v = [0.0f32; 128];
        for i in 0..128 {
            v[i] = ((i as f32) - 63.5) * 0.03125;
        }
        let orig = v;
        fwht128_f32(&mut v);
        fwht128_f32(&mut v);
        for i in 0..128 {
            assert!((v[i] - orig[i]).abs() < 1e-5, "fwht128 mismatch at {i}: {} vs {}", v[i], orig[i]);
        }
        for &x in &[-3.457f32, -1.0, -0.0001, 0.0, 0.125, 1.0, 16.35, 32768.0] {
            let h = f32_to_f16_rne(x);
            let rt = f16_to_f32(h);
            assert!((rt - x).abs() <= x.abs() * 1e-3 + 1e-6, "f16 roundtrip {x} -> {rt}");
        }
    }

    #[test]
    fn tfq5_asymmetric_up5_down7_ep_and_innertp_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("ergo_asym_tfp5_{}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        // 8 experts, hidden=256, moe_inter=256, up_rate_x2=5 (2.5 bpw), down_rate_x2=7 (3.5 bpw)
        write_synthetic_tfp5_layer_asym(&tmp, 8, 256, 256, 5, 7, 0xCAFE_BABE_1234).unwrap();
        let rdr = Tfq5LayerReader::open(&tmp).unwrap();
        assert_eq!(rdr.num_experts(), 8);
        assert_eq!(rdr.metas[0].rate_x2, 5);
        assert_eq!(rdr.metas[1].rate_x2, 7);

        let all_gids: Vec<usize> = (0..8).collect();
        let ep_full = rdr.load_experts_ep(&all_gids, true).unwrap();
        assert_eq!(ep_full.up_rate_x2, 5);
        assert_eq!(ep_full.down_rate_x2, 7);
        assert_eq!(ep_full.up_words_per_e, 4 * 64 * 20);
        assert_eq!(ep_full.down_words_per_e, 4 * 64 * 28);

        // Verify InnerTp 2-way split (`[0..128]` + `[128..256]`) matches full EP GEMV!
        let (tables, _) = Tfq5Tables::synthetic();
        let itp0 = rdr.load_inner_tp(0, 128).unwrap();
        let itp1 = rdr.load_inner_tp(128, 128).unwrap();
        assert_eq!(itp0.up_rate_x2, 5);
        assert_eq!(itp0.down_rate_x2, 7);

        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 127.5) * 0.01).collect();
        let mut h_full = tfq5_gemv_f32(
            &ep_full.up_w[0..ep_full.up_words_per_e],
            &ep_full.up_scales[0..4],
            Some(&ep_full.up_su[0..256]),
            Some(&ep_full.up_sv[0..256]),
            &tables.lut_f32,
            &x,
            256,
            256,
            ep_full.up_rate_x2,
            None,
        );
        for v in &mut h_full {
            let r = v.max(0.0);
            *v = r * r;
        }
        let y_full = tfq5_gemv_f32(
            &ep_full.down_w[0..ep_full.down_words_per_e],
            &ep_full.down_scales[0..4],
            Some(&ep_full.down_su[0..256]),
            Some(&ep_full.down_sv[0..256]),
            &tables.lut_f32,
            &h_full,
            256,
            256,
            ep_full.down_rate_x2,
            None,
        );

        let mut y_tp_sum = vec![0.0f32; 256];
        for itp in [&itp0, &itp1] {
            let mut h_sub = tfq5_gemv_f32(
                &itp.up_w[0..itp.up_words_per_e],
                &itp.up_scales[0..2],
                Some(&itp.up_su[0..256]),
                Some(&itp.up_sv[0..128]),
                &tables.lut_f32,
                &x,
                128,
                256,
                itp.up_rate_x2,
                None,
            );
            for v in &mut h_sub {
                let r = v.max(0.0);
                *v = r * r;
            }
            let y_sub = tfq5_gemv_f32(
                &itp.down_w[0..itp.down_words_per_e],
                &itp.down_scales[0..2],
                Some(&itp.down_su[0..128]),
                Some(&itp.down_sv[0..256]),
                &tables.lut_f32,
                &h_sub,
                256,
                128,
                itp.down_rate_x2,
                None,
            );
            for i in 0..256 {
                y_tp_sum[i] += y_sub[i];
            }
        }
        for i in 0..256 {
            assert!(
                (y_full[i] - y_tp_sum[i]).abs() < 1e-3,
                "InnerTp vs Ep mismatch at {i}: {} vs {}",
                y_full[i],
                y_tp_sum[i]
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
