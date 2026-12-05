//! `flint::tfq5` — Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5 3-matrix SwiGLU:
//! `e{000..255}.{gate,up,down}`) loader, `XXH64` validator, UMA page-cache-evicting
//! `pread` slicer (`[e0..e1)` EP across `TP = 1, 2, 3, 4, 6, 8`), and bit-exact CPU FP32
//! reference oracle (`tfq5_gemv_f32` + `eval_expert_swiglu_f32`).

use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const PWV5_MAGIC: u32 = 0x3556_5750; // "PWV5"
pub const PWV5_VERSION: u32 = 5;
pub const PWV5_LUT_SIZE: usize = 2048;
pub const PWV5_MUL_CONST: u32 = 0x61C8_8647;
pub const PWV5_SEED_INIT: u32 = 0x0000_5A5A;
pub const PWV5_LUT_SHIFT: u32 = 21;
pub const PWV5_MIN_BYTES: usize = 64 + PWV5_LUT_SIZE * 3;

pub const TFP5_MAGIC: u32 = 0x3550_4654; // "TFP5"
pub const TFP5_VERSION: u32 = 5;
pub const TFP5_FLAG_HAS_SU: u32 = 0x1;
pub const TFP5_FLAG_HAS_SV: u32 = 0x2;

pub const TFQ5_BLOCK: usize = 128;
pub const TFQ5_TILES_PER_BLK: usize = 64;
pub const INV_SQRT128: f32 = 0.088_388_35; // 1 / sqrt(128) = 0.08838834764831845

const PREAD_CHUNK_BYTES: usize = 16 << 20;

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

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

pub fn is_asym_tfq5_dir(dir: &Path) -> bool {
    dir.join("pw_v5_tables.bin").is_file() && dir.join("moe_L02.tffp5").is_file()
}

pub fn tfq5_layer_path(dir: &Path, layer_idx: usize) -> PathBuf {
    dir.join(format!("moe_L{layer_idx:02}.tffp5"))
}

#[derive(Clone, Debug)]
pub struct PwV5Tables {
    pub lut_fp16: Vec<u16>,
    pub lut_f32: Vec<f32>,
}

impl PwV5Tables {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("pw_v5_tables.bin");
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let flen = file.metadata()?.len() as usize;
        ensure!(flen >= PWV5_MIN_BYTES, "{}: too small ({flen} B)", path.display());
        let mut raw = vec![0u8; PWV5_MIN_BYTES];
        file.read_exact_at(&mut raw, 0)?;
        crate::cluster::evict_file_cache(&file, 0, 0);

        let r32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let magic = r32(0);
        let ver = r32(4);
        let lut_sz = r32(8) as usize;
        let mul_c = r32(12);
        let seed_i = r32(16);
        let lshift = r32(20);
        let exp_hash = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        ensure!(
            magic == PWV5_MAGIC
                && ver == PWV5_VERSION
                && lut_sz == PWV5_LUT_SIZE
                && mul_c == PWV5_MUL_CONST
                && seed_i == PWV5_SEED_INIT
                && lshift == PWV5_LUT_SHIFT,
            "{}: incompatible PWV5 header",
            path.display()
        );
        let payload = &raw[64..64 + PWV5_LUT_SIZE * 3];
        let got_hash = xxh64(payload, 0);
        ensure!(
            got_hash == exp_hash,
            "{}: PWV5 XXH64 mismatch ({got_hash:#018x} != {exp_hash:#018x})",
            path.display()
        );
        let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_f32 = Vec::with_capacity(PWV5_LUT_SIZE);
        for i in 0..PWV5_LUT_SIZE {
            let h = u16::from_le_bytes([payload[2 * i], payload[2 * i + 1]]);
            lut_fp16.push(h);
            lut_f32.push(f16_to_f32(h));
        }
        Ok(Self { lut_fp16, lut_f32 })
    }
}

#[derive(Clone, Debug)]
pub struct Tfp5Meta {
    pub name: String,
    pub r: usize,
    pub c: usize,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: usize,
    pub su_off: usize,
    pub sv_off: usize,
    pub snr_db: f32,
    pub word_off: u64,
    pub word_count: usize,
    pub weight_xxh64: u64,
}

impl Tfp5Meta {
    fn from_bytes(b: &[u8]) -> Self {
        let end = b[0..56].iter().position(|&x| x == 0).unwrap_or(56);
        let name = std::str::from_utf8(&b[0..end]).unwrap_or("").to_string();
        let r32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Self {
            name,
            r: r32(56) as usize,
            c: r32(60) as usize,
            rate_x2: r32(72),
            flags: r32(76),
            sc_off: r32(80) as usize,
            su_off: r32(84) as usize,
            sv_off: r32(88) as usize,
            snr_db: f32::from_le_bytes(b[92..96].try_into().unwrap()),
            word_off: r64(96),
            word_count: r64(104) as usize,
            weight_xxh64: r64(112),
        }
    }
}

fn pread_exact_chunked(file: &File, mut off: u64, dst: &mut [u8], what: &str) -> Result<()> {
    let mut pos = 0usize;
    while pos < dst.len() {
        let take = (dst.len() - pos).min(PREAD_CHUNK_BYTES);
        file.read_exact_at(&mut dst[pos..pos + take], off)
            .with_context(|| format!("pread {what} off={off} len={take}"))?;
        off += take as u64;
        pos += take;
    }
    Ok(())
}

fn read_u16_vec(file: &File, byte_off: u64, count: usize, what: &str) -> Result<Vec<u16>> {
    let mut raw = vec![0u8; count * 2];
    pread_exact_chunked(file, byte_off, &mut raw, what)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

pub struct Tfq5SwigluLayerHost {
    pub e_local: usize,
    pub hidden: usize,
    pub moe_ni: usize,
    pub gt_rx2: u32,
    pub up_rx2: u32,
    pub dn_rx2: u32,
    pub gt_words_per_e: usize,
    pub up_words_per_e: usize,
    pub dn_words_per_e: usize,
    pub gt_w: Vec<u32>,
    pub up_w: Vec<u32>,
    pub dn_w: Vec<u32>,
    pub gt_sc: Vec<u16>,
    pub up_sc: Vec<u16>,
    pub dn_sc: Vec<u16>,
    pub gt_su: Vec<u16>,
    pub gt_sv: Vec<u16>,
    pub up_su: Vec<u16>,
    pub up_sv: Vec<u16>,
    pub dn_su: Vec<u16>,
    pub dn_sv: Vec<u16>,
}

struct EvictOnDrop(File);
impl Drop for EvictOnDrop {
    fn drop(&mut self) {
        crate::cluster::evict_file_cache(&self.0, 0, 0);
    }
}

impl Tfq5SwigluLayerHost {
    /// Load EP slice `[e0..e1)` from `moe_L{l:02}.tffp5` with full `XXH64` verification on every tensor!
    pub fn load_ep_slice(
        path: &Path,
        e0: usize,
        e1: usize,
        total_experts: usize,
        hidden: usize,
        moe_ni: usize,
    ) -> Result<Self> {
        ensure!(e0 <= e1 && e1 <= total_experts, "tfq5 invalid EP slice [{e0}, {e1}) / {total_experts}");
        ensure!(hidden % 128 == 0 && moe_ni % 128 == 0, "tfq5 dims ({hidden}, {moe_ni}) must be 128-aligned");
        let e_local = e1 - e0;

        let f_raw = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let guard = EvictOnDrop(f_raw);
        let file = &guard.0;

        let mut hbuf = [0u8; 64];
        file.read_exact_at(&mut hbuf, 0)?;
        let r32 = |o: usize| u32::from_le_bytes(hbuf[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(hbuf[o..o + 8].try_into().unwrap());
        let magic = r32(0);
        let ver = r32(4);
        let num_tensors = r32(8) as usize;
        let off_meta = r64(16);
        let off_scales = r64(24);
        let off_su_sv = r64(32);
        let off_weights = r64(40);
        let total_scale_halfs = r64(48) as usize;
        ensure!(
            magic == TFP5_MAGIC && ver == TFP5_VERSION && num_tensors == total_experts * 3,
            "{}: bad TFP5 header magic={magic:#x} ver={ver} num_tensors={num_tensors} (expected {})",
            path.display(),
            total_experts * 3
        );

        let mut mbuf = vec![0u8; num_tensors * 128];
        pread_exact_chunked(file, off_meta, &mut mbuf, "tfp5_meta")?;
        let metas: Vec<Tfp5Meta> = (0..num_tensors)
            .map(|i| Tfp5Meta::from_bytes(&mbuf[i * 128..(i + 1) * 128]))
            .collect();

        if e_local == 0 {
            return Ok(Self {
                e_local: 0,
                hidden,
                moe_ni,
                gt_rx2: 5,
                up_rx2: 6,
                dn_rx2: 7,
                gt_words_per_e: 0,
                up_words_per_e: 0,
                dn_words_per_e: 0,
                gt_w: Vec::new(),
                up_w: Vec::new(),
                dn_w: Vec::new(),
                gt_sc: Vec::new(),
                up_sc: Vec::new(),
                dn_sc: Vec::new(),
                gt_su: Vec::new(),
                gt_sv: Vec::new(),
                up_su: Vec::new(),
                up_sv: Vec::new(),
                dn_su: Vec::new(),
                dn_sv: Vec::new(),
            });
        }

        let all_scales = read_u16_vec(file, off_scales, total_scale_halfs, "tfp5_scales")?;
        let susv_halfs = ((off_weights - off_su_sv) / 2) as usize;
        let all_susv = read_u16_vec(file, off_su_sv, susv_halfs, "tfp5_susv")?;

        let m_gt0 = &metas[3 * e0];
        let m_up0 = &metas[3 * e0 + 1];
        let m_dn0 = &metas[3 * e0 + 2];
        let gt_rx2 = m_gt0.rate_x2;
        let up_rx2 = m_up0.rate_x2;
        let dn_rx2 = m_dn0.rate_x2;
        let n_sc = (moe_ni / 128) * (hidden / 128);
        let gt_words_per_e = n_sc * 64 * 4 * (gt_rx2 as usize);
        let up_words_per_e = n_sc * 64 * 4 * (up_rx2 as usize);
        let dn_words_per_e = n_sc * 64 * 4 * (dn_rx2 as usize);

        // Contiguous `pread` of the entire `[e0..e1)` weight region (`word_off` is strictly monotonic!)
        let first_word = m_gt0.word_off;
        let m_last = &metas[3 * (e1 - 1) + 2];
        let end_word = m_last.word_off + (m_last.word_count as u64);
        let slice_words = (end_word - first_word) as usize;
        let mut raw_w = vec![0u8; slice_words * 4];
        pread_exact_chunked(file, off_weights + first_word * 4, &mut raw_w, "tfp5_weights")?;

        let mut gt_w = Vec::with_capacity(e_local * gt_words_per_e);
        let mut up_w = Vec::with_capacity(e_local * up_words_per_e);
        let mut dn_w = Vec::with_capacity(e_local * dn_words_per_e);
        let mut gt_sc = Vec::with_capacity(e_local * n_sc);
        let mut up_sc = Vec::with_capacity(e_local * n_sc);
        let mut dn_sc = Vec::with_capacity(e_local * n_sc);
        let mut gt_su = Vec::with_capacity(e_local * hidden);
        let mut gt_sv = Vec::with_capacity(e_local * moe_ni);
        let mut up_su = Vec::with_capacity(e_local * hidden);
        let mut up_sv = Vec::with_capacity(e_local * moe_ni);
        let mut dn_su = Vec::with_capacity(e_local * moe_ni);
        let mut dn_sv = Vec::with_capacity(e_local * hidden);

        let req_flags = TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV;
        for e in e0..e1 {
            let mg = &metas[3 * e];
            let mu = &metas[3 * e + 1];
            let md = &metas[3 * e + 2];
            ensure!(
                mg.r == moe_ni && mg.c == hidden && mg.rate_x2 == gt_rx2 && mg.word_count == gt_words_per_e && (mg.flags & req_flags) == req_flags,
                "{}: bad gate meta on expert {e} ({})",
                path.display(),
                mg.name
            );
            ensure!(
                mu.r == moe_ni && mu.c == hidden && mu.rate_x2 == up_rx2 && mu.word_count == up_words_per_e && (mu.flags & req_flags) == req_flags,
                "{}: bad up meta on expert {e} ({})",
                path.display(),
                mu.name
            );
            ensure!(
                md.r == hidden && md.c == moe_ni && md.rate_x2 == dn_rx2 && md.word_count == dn_words_per_e && (md.flags & req_flags) == req_flags,
                "{}: bad down meta on expert {e} ({})",
                path.display(),
                md.name
            );

            for (m, dst_w) in [(mg, &mut gt_w), (mu, &mut up_w), (md, &mut dn_w)] {
                let rel_b0 = ((m.word_off - first_word) as usize) * 4;
                let rel_b1 = rel_b0 + m.word_count * 4;
                let slice_b = &raw_w[rel_b0..rel_b1];
                let got_h = xxh64(slice_b, 0);
                ensure!(
                    got_h == m.weight_xxh64,
                    "{}: XXH64 mismatch on {} ({got_h:#018x} != {:#018x})",
                    path.display(),
                    m.name,
                    m.weight_xxh64
                );
                dst_w.extend(slice_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }

            gt_sc.extend_from_slice(&all_scales[mg.sc_off..mg.sc_off + n_sc]);
            up_sc.extend_from_slice(&all_scales[mu.sc_off..mu.sc_off + n_sc]);
            dn_sc.extend_from_slice(&all_scales[md.sc_off..md.sc_off + n_sc]);

            gt_su.extend_from_slice(&all_susv[mg.su_off..mg.su_off + hidden]);
            gt_sv.extend_from_slice(&all_susv[mg.sv_off..mg.sv_off + moe_ni]);
            up_su.extend_from_slice(&all_susv[mu.su_off..mu.su_off + hidden]);
            up_sv.extend_from_slice(&all_susv[mu.sv_off..mu.sv_off + moe_ni]);
            dn_su.extend_from_slice(&all_susv[md.su_off..md.su_off + moe_ni]);
            dn_sv.extend_from_slice(&all_susv[md.sv_off..md.sv_off + hidden]);
        }

        Ok(Self {
            e_local,
            hidden,
            moe_ni,
            gt_rx2,
            up_rx2,
            dn_rx2,
            gt_words_per_e,
            up_words_per_e,
            dn_words_per_e,
            gt_w,
            up_w,
            dn_w,
            gt_sc,
            up_sc,
            dn_sc,
            gt_su,
            gt_sv,
            up_su,
            up_sv,
            dn_su,
            dn_sv,
        })
    }

    /// Exact CPU FP32 SwiGLU expert evaluation matching `eval_flint_kl.py` (`(F.silu(g) * u).to(bf16) @ dn.T`).
    pub fn eval_expert_f32(&self, local_e: usize, x: &[f32], lut_f32: &[f32]) -> Vec<f32> {
        let d = self.hidden;
        let ni = self.moe_ni;
        let n_sc = (ni / 128) * (d / 128);
        let g = tfq5_gemv_f32(
            &self.gt_w[local_e * self.gt_words_per_e..(local_e + 1) * self.gt_words_per_e],
            &self.gt_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.gt_su[local_e * d..(local_e + 1) * d],
            &self.gt_sv[local_e * ni..(local_e + 1) * ni],
            lut_f32,
            x,
            ni,
            d,
            self.gt_rx2,
        );
        let u = tfq5_gemv_f32(
            &self.up_w[local_e * self.up_words_per_e..(local_e + 1) * self.up_words_per_e],
            &self.up_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.up_su[local_e * d..(local_e + 1) * d],
            &self.up_sv[local_e * ni..(local_e + 1) * ni],
            lut_f32,
            x,
            ni,
            d,
            self.up_rx2,
        );
        let mut z_rne = vec![0.0f32; ni];
        for i in 0..ni {
            let silu = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
            z_rne[i] = half::bf16::from_f32(silu).to_f32();
        }
        tfq5_gemv_f32(
            &self.dn_w[local_e * self.dn_words_per_e..(local_e + 1) * self.dn_words_per_e],
            &self.dn_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.dn_su[local_e * ni..(local_e + 1) * ni],
            &self.dn_sv[local_e * d..(local_e + 1) * d],
            lut_f32,
            &z_rne,
            d,
            ni,
            self.dn_rx2,
        )
    }
}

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

#[inline]
fn funnelshift_l(lo: u32, hi: u32, off: u32) -> u32 {
    let s = off & 31;
    if s == 0 {
        hi
    } else {
        (hi << s) | (lo >> (32 - s))
    }
}

#[inline]
fn tfq5_decode_tile_lane(tw: &[u32], rate_x2: u32, lane: u32) -> [usize; 8] {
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

    let mut out = [0usize; 8];
    for pair in 0..4u32 {
        let st_e = ((bits >> (48 - pair * rate_x2)) & 0xFFFF) as u32;
        let st_o = ((bits >> (48 - pair * rate_x2 - ko)) & 0xFFFF) as u32;
        out[(2 * pair) as usize] = (st_e.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
        out[(2 * pair + 1) as usize] = (st_o.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize;
    }
    out
}

#[inline]
fn tfq5_tile_pos(lane: u32, j: u32) -> (usize, usize) {
    let g = lane >> 2;
    let t = lane & 3;
    let half_n = j >> 2;
    let pair_in_half = (j >> 1) & 1;
    let eo = j & 1;
    ((8 * half_n + g) as usize, (8 * pair_in_half + 2 * t + eo) as usize)
}

#[allow(clippy::too_many_arguments)]
pub fn tfq5_gemv_f32(
    weights: &[u32],
    scales: &[u16],
    su: &[u16],
    sv: &[u16],
    lut_f32: &[f32],
    x: &[f32],
    r: usize,
    c: usize,
    rate_x2: u32,
) -> Vec<f32> {
    let nbr = r / TFQ5_BLOCK;
    let nbc = c / TFQ5_BLOCK;
    let tw = (4 * rate_x2) as usize;
    let blk_words = TFQ5_TILES_PER_BLK * tw;

    let mut x_rot = vec![0.0f32; c];
    for bc in 0..nbc {
        let mut blk = [0.0f32; 128];
        let base = bc * 128;
        for i in 0..128 {
            blk[i] = f16_to_f32(su[base + i]) * x[base + i];
        }
        fwht128_f32(&mut blk);
        x_rot[base..base + 128].copy_from_slice(&blk);
    }

    let mut y = vec![0.0f32; r];
    let mut w_cursor = 0usize;
    for br in 0..nbr {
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
                        let idxs = tfq5_decode_tile_lane(tw_slice, rate_x2, lane);
                        for (j, &lut_idx) in idxs.iter().enumerate() {
                            let (lr, lc) = tfq5_tile_pos(lane, j as u32);
                            blk_acc[tr8 * 16 + lr] += lut_f32[lut_idx] * x_rot[xr_base + tc8 * 16 + lc];
                        }
                    }
                }
            }
            for i in 0..128 {
                y_rot[i] += sc * blk_acc[i];
            }
        }
        fwht128_f32(&mut y_rot);
        let yb = br * 128;
        for i in 0..128 {
            y[yb + i] = f16_to_f32(sv[yb + i]) * y_rot[i];
        }
    }
    y
}
