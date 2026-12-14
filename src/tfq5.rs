//! Neutral shared Asymmetric `TFQ5` (`PWV5` v5 + `TFP5` v5 3-matrix SwiGLU:
//! `e{000..E-1}.{gate,up,down}`) loader, `XXH64` validator, UMA page-cache-evicting
//! `pread` slicer (`[e0..e1)` EP across `TP = 1, 2, 3, 4, 6, 8`), and bit-exact CPU FP32
//! reference oracle (`tfq5_gemv_f32` + `eval_expert_f32`).
//!
//! Used by `GpuModel` (Qwen4-35B-A3B `Asym-TFQ5` quality ladder & future `Asym-TFQ5` MoE models).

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
    dir.join("pw_v5_tables.bin").is_file()
        && (dir.join("moe_L00.tffp5").is_file() || dir.join("moe_L02.tffp5").is_file())
}

pub fn tfq5_layer_path(dir: &Path, layer_idx: usize) -> PathBuf {
    dir.join(format!("moe_L{layer_idx:02}.tffp5"))
}

pub fn tfq5_mtp_path(dir: &Path) -> PathBuf {
    dir.join("moe_mtp.tffp5")
}

/// Sum of on-disk `.tffp5` bytes in `dir` (for footprint guards).
pub fn total_tfq5_bytes(dir: &Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tffp5"))
        .filter_map(|e| e.metadata().ok().map(|m| m.len() as usize))
        .sum()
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
    /// Per-expert `rate_x2` (length `e_local`, values in `3..=10`), supporting both uniform
    /// `Asym-TFQ5` and heterogeneous `RTAQ` / `VeloQ1` per-expert bit-rate allocation.
    pub gt_rx2: Vec<u8>,
    pub up_rx2: Vec<u8>,
    pub dn_rx2: Vec<u8>,
    /// Per-expert starting `u32` word offsets into `gt_w` / `up_w` / `dn_w` (length `e_local`).
    pub gt_word_offs: Vec<u64>,
    pub up_word_offs: Vec<u64>,
    pub dn_word_offs: Vec<u64>,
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
    /// Mean bits-per-weight across all local experts `(gt_rx2 + up_rx2 + dn_rx2) / 6.0`.
    pub fn avg_bpw(&self) -> f32 {
        if self.e_local == 0 {
            return 0.0;
        }
        let sum: u64 = (0..self.e_local)
            .map(|e| self.gt_rx2[e] as u64 + self.up_rx2[e] as u64 + self.dn_rx2[e] as u64)
            .sum();
        sum as f32 / (6.0 * self.e_local as f32)
    }

    /// True if every local expert shares one `(gt_rx2, up_rx2, dn_rx2)` triple.
    pub fn is_uniform_rates(&self) -> bool {
        if self.e_local <= 1 {
            return true;
        }
        let (g0, u0, d0) = (self.gt_rx2[0], self.up_rx2[0], self.dn_rx2[0]);
        (1..self.e_local).all(|e| self.gt_rx2[e] == g0 && self.up_rx2[e] == u0 && self.dn_rx2[e] == d0)
    }

    /// Load EP slice `[e0..e1)` from `moe_L{l:02}.tffp5` (or `moe_mtp.tffp5`) with full `XXH64`
    /// verification on every tensor and automatic page-cache eviction on UMA hosts.
    pub fn load_ep_slice(
        path: &Path,
        e0: usize,
        e1: usize,
        total_experts: usize,
        hidden: usize,
        moe_ni: usize,
    ) -> Result<Self> {
        Self::load_2d_slice(path, e0, e1, 0, moe_ni, total_experts, hidden, moe_ni)
    }

    /// Load 2D `(EP=[e0..e1), Inner-TP=[ni0..ni1))` slice from `moe_L{l:02}.tffp5` (or a pre-sliced
    /// per-rank `TFP5 v5` file shipped by `shard_plan.rs`) with full `XXH64` verification on every
    /// tensor and automatic page-cache eviction on UMA hosts.
    #[allow(clippy::too_many_arguments)]
    pub fn load_2d_slice(
        path: &Path,
        e0: usize,
        e1: usize,
        ni0: usize,
        ni1: usize,
        total_experts: usize,
        hidden: usize,
        full_moe_ni: usize,
    ) -> Result<Self> {
        ensure!(e0 <= e1 && e1 <= total_experts, "tfq5 invalid EP slice [{e0}, {e1}) / {total_experts}");
        ensure!(ni0 <= ni1 && ni1 <= full_moe_ni, "tfq5 invalid Inner-TP slice [{ni0}, {ni1}) / {full_moe_ni}");
        let e_local = e1 - e0;
        let ni_local = ni1 - ni0;
        ensure!(
            hidden % 128 == 0 && full_moe_ni % 128 == 0 && ni0 % 128 == 0 && ni_local % 128 == 0 && ni_local > 0,
            "tfq5 dims ({hidden}, {full_moe_ni}, slice [{ni0}..{ni1})) must be 128-aligned"
        );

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
        ensure!(magic == TFP5_MAGIC && ver == TFP5_VERSION,
            "{}: bad TFP5 header magic={magic:#x} ver={ver}", path.display());

        let mut mbuf = vec![0u8; num_tensors * 128];
        pread_exact_chunked(file, off_meta, &mut mbuf, "tfp5_meta")?;
        let metas: Vec<Tfp5Meta> = (0..num_tensors)
            .map(|i| Tfp5Meta::from_bytes(&mbuf[i * 128..(i + 1) * 128]))
            .collect();

        if e_local == 0 {
            return Ok(Self {
                e_local: 0, hidden, moe_ni: ni_local,
                gt_rx2: Vec::new(), up_rx2: Vec::new(), dn_rx2: Vec::new(),
                gt_word_offs: Vec::new(), up_word_offs: Vec::new(), dn_word_offs: Vec::new(),
                gt_w: Vec::new(), up_w: Vec::new(), dn_w: Vec::new(),
                gt_sc: Vec::new(), up_sc: Vec::new(), dn_sc: Vec::new(),
                gt_su: Vec::new(), gt_sv: Vec::new(), up_su: Vec::new(),
                up_sv: Vec::new(), dn_su: Vec::new(), dn_sv: Vec::new(),
            });
        }

        // Detect pre-sliced per-rank TFP5 v5 file (shipped by shard_plan.rs) vs full source file.
        let presliced = num_tensors == e_local * 3 && metas[0].r == ni_local && metas[2].c == ni_local;
        let (file_e0, file_e1, file_ni0, file_ni_full) = if presliced {
            (0usize, e_local, 0usize, ni_local)
        } else {
            ensure!(
                num_tensors == total_experts * 3 && metas[0].r == full_moe_ni && metas[2].c == full_moe_ni,
                "{}: TFP5 shape mismatch: num_tensors={num_tensors} meta0.r={} (expected full {}/{} or presliced {}/{})",
                path.display(), metas[0].r, total_experts * 3, full_moe_ni, e_local * 3, ni_local
            );
            (e0, e1, ni0, full_moe_ni)
        };

        let all_scales = read_u16_vec(file, off_scales, total_scale_halfs, "tfp5_scales")?;
        let susv_halfs = ((off_weights - off_su_sv) / 2) as usize;
        let all_susv = read_u16_vec(file, off_su_sv, susv_halfs, "tfp5_susv")?;

        let nbr_full = file_ni_full / 128;
        let nbc_h = hidden / 128;
        let br0 = file_ni0 / 128;
        let nbr_local = ni_local / 128;
        let n_sc_full = nbr_full * nbc_h;
        let n_sc_local = nbr_local * nbc_h;

        let req_flags = TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV;
        let mut tot_gt_w = 0usize;
        let mut tot_up_w = 0usize;
        let mut tot_dn_w = 0usize;
        for e in file_e0..file_e1 {
            let mg = &metas[3 * e];
            let mu = &metas[3 * e + 1];
            let md = &metas[3 * e + 2];
            for (kind, m, exp_r, exp_c) in [
                ("gate", mg, file_ni_full, hidden),
                ("up", mu, file_ni_full, hidden),
                ("down", md, hidden, file_ni_full),
            ] {
                ensure!(
                    (3..=10).contains(&m.rate_x2),
                    "{}: unsupported {kind} rate_x2={} on expert {e} ({})",
                    path.display(), m.rate_x2, m.name
                );
                let blk_w = 64 * 4 * (m.rate_x2 as usize);
                let exp_words = n_sc_full * blk_w;
                ensure!(
                    m.r == exp_r && m.c == exp_c && m.word_count == exp_words && (m.flags & req_flags) == req_flags,
                    "{}: bad {kind} meta on expert {e} ({}): shape=({},{}) words={} exp_words={} flags={:#x}",
                    path.display(), m.name, m.r, m.c, m.word_count, exp_words, m.flags
                );
            }
            tot_gt_w += n_sc_local * 64 * 4 * (mg.rate_x2 as usize);
            tot_up_w += n_sc_local * 64 * 4 * (mu.rate_x2 as usize);
            tot_dn_w += n_sc_local * 64 * 4 * (md.rate_x2 as usize);
        }

        let m_gt0 = &metas[3 * file_e0];
        let first_word = m_gt0.word_off;
        let m_last = &metas[3 * (file_e1 - 1) + 2];
        let end_word = m_last.word_off + (m_last.word_count as u64);
        let slice_words = (end_word - first_word) as usize;
        // Fast path (`direct`): when the slice spans the whole Inner-TP axis, every source tensor is
        // ONE contiguous word run and its destination order is identical to file order — so `pread`
        // straight into the final `Vec<u32>` and verify the bytes in place. That drops the staging
        // buffer (one extra full copy of the layer's 350 MB), the byte->u32 re-copy of every word
        // (14 GB re-expanded per model), and keeps the checksum on exactly the same bytes.
        let direct = br0 == 0 && nbr_local == nbr_full;
        let mut raw_w: Vec<u8> = Vec::new();
        if !direct {
            raw_w = vec![0u8; slice_words * 4];
            pread_exact_chunked(file, off_weights + first_word * 4, &mut raw_w, "tfp5_weights")?;
        }
        // `direct` path: one tensor = one contiguous word run in file order, so read it straight into
        // the destination and check the XXH64 on those same bytes (no staging copy).
        let read_verified = |dst: &mut Vec<u32>, m: &Tfp5Meta, n: usize| -> Result<()> {
            ensure!(
                n == m.word_count as usize,
                "{}: {} word_count={} != slice {n}", path.display(), m.name, m.word_count
            );
            let base = dst.len();
            dst.resize(base + n, 0);
            pread_exact_chunked(file, off_weights + m.word_off * 4,
                                bytemuck::cast_slice_mut(&mut dst[base..]), "tfp5_weights")?;
            let got_h = xxh64(bytemuck::cast_slice(&dst[base..]), 0);
            ensure!(
                got_h == m.weight_xxh64,
                "{}: XXH64 mismatch on {} ({got_h:#018x} != {:#018x})",
                path.display(), m.name, m.weight_xxh64
            );
            Ok(())
        };

        let mut gt_rx2 = Vec::with_capacity(e_local);
        let mut up_rx2 = Vec::with_capacity(e_local);
        let mut dn_rx2 = Vec::with_capacity(e_local);
        let mut gt_word_offs = Vec::with_capacity(e_local);
        let mut up_word_offs = Vec::with_capacity(e_local);
        let mut dn_word_offs = Vec::with_capacity(e_local);
        let mut gt_w = Vec::with_capacity(tot_gt_w);
        let mut up_w = Vec::with_capacity(tot_up_w);
        let mut dn_w = Vec::with_capacity(tot_dn_w);
        let mut gt_sc = Vec::with_capacity(e_local * n_sc_local);
        let mut up_sc = Vec::with_capacity(e_local * n_sc_local);
        let mut dn_sc = Vec::with_capacity(e_local * n_sc_local);
        let mut gt_su = Vec::with_capacity(e_local * hidden);
        let mut gt_sv = Vec::with_capacity(e_local * ni_local);
        let mut up_su = Vec::with_capacity(e_local * hidden);
        let mut up_sv = Vec::with_capacity(e_local * ni_local);
        let mut dn_su = Vec::with_capacity(e_local * ni_local);
        let mut dn_sv = Vec::with_capacity(e_local * hidden);

        for e in file_e0..file_e1 {
            let mg = &metas[3 * e];
            let mu = &metas[3 * e + 1];
            let md = &metas[3 * e + 2];

            // Verify XXH64 on every source tensor before extracting any Inner-TP sub-blocks.
            // (`direct` verifies each tensor right after its own `pread` instead — same bytes.)
            if !direct {
                for m in [mg, mu, md] {
                    let rel_b0 = ((m.word_off - first_word) as usize) * 4;
                    let rel_b1 = rel_b0 + m.word_count * 4;
                    let got_h = xxh64(&raw_w[rel_b0..rel_b1], 0);
                    ensure!(
                        got_h == m.weight_xxh64,
                        "{}: XXH64 mismatch on {} ({got_h:#018x} != {:#018x})",
                        path.display(), m.name, m.weight_xxh64
                    );
                }
            }

            let gt_blk_words = 64 * 4 * (mg.rate_x2 as usize);
            let up_blk_words = 64 * 4 * (mu.rate_x2 as usize);
            let dn_blk_words = 64 * 4 * (md.rate_x2 as usize);

            gt_word_offs.push(gt_w.len() as u64);
            gt_rx2.push(mg.rate_x2 as u8);
            up_word_offs.push(up_w.len() as u64);
            up_rx2.push(mu.rate_x2 as u8);
            dn_word_offs.push(dn_w.len() as u64);
            dn_rx2.push(md.rate_x2 as u8);

            // Gate & Up: [nbr_full][nbc_h] blocks -> contiguous row band [br0 .. br0 + nbr_local).
            for (m, blk_w, dst_w, dst_sc) in [
                (mg, gt_blk_words, &mut gt_w, &mut gt_sc),
                (mu, up_blk_words, &mut up_w, &mut up_sc),
            ] {
                let w0 = br0 * nbc_h * blk_w;
                let w_cnt = nbr_local * nbc_h * blk_w;
                if direct {
                    read_verified(dst_w, m, w_cnt)?;
                } else {
                    let base_b = ((m.word_off - first_word) as usize) * 4;
                    let slice_b = &raw_w[base_b + w0 * 4..base_b + (w0 + w_cnt) * 4];
                    dst_w.extend(slice_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
                }
                dst_sc.extend_from_slice(&all_scales[m.sc_off + br0 * nbc_h..m.sc_off + (br0 + nbr_local) * nbc_h]);
            }

            // Down: [nbc_h][nbr_full] blocks -> for each hidden row block `br_h`, take `bc in br0..br0+nbr_local`.
            if direct {
                // Whole Inner-TP width: the per-`br_h` bands are consecutive, so this is the whole
                // tensor in file order — one `pread`, one checksum, no re-copy.
                let n = md.word_count as usize;
                ensure!(n == nbc_h * nbr_full * dn_blk_words, "{}: bad down word_count", path.display());
                read_verified(&mut dn_w, md, n)?;
                dn_sc.extend_from_slice(&all_scales[md.sc_off..md.sc_off + n_sc_local]);
            } else {
                let dn_base_b = ((md.word_off - first_word) as usize) * 4;
                for br_h in 0..nbc_h {
                    let blk0 = br_h * nbr_full + br0;
                    let w0 = blk0 * dn_blk_words;
                    let w_cnt = nbr_local * dn_blk_words;
                    let slice_b = &raw_w[dn_base_b + w0 * 4..dn_base_b + (w0 + w_cnt) * 4];
                    dn_w.extend(slice_b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
                    dn_sc.extend_from_slice(&all_scales[md.sc_off + blk0..md.sc_off + blk0 + nbr_local]);
                }
            }

            gt_su.extend_from_slice(&all_susv[mg.su_off..mg.su_off + hidden]);
            gt_sv.extend_from_slice(&all_susv[mg.sv_off + file_ni0..mg.sv_off + file_ni0 + ni_local]);
            up_su.extend_from_slice(&all_susv[mu.su_off..mu.su_off + hidden]);
            up_sv.extend_from_slice(&all_susv[mu.sv_off + file_ni0..mu.sv_off + file_ni0 + ni_local]);
            dn_su.extend_from_slice(&all_susv[md.su_off + file_ni0..md.su_off + file_ni0 + ni_local]);
            dn_sv.extend_from_slice(&all_susv[md.sv_off..md.sv_off + hidden]);
        }

        Ok(Self {
            e_local, hidden, moe_ni: ni_local,
            gt_rx2, up_rx2, dn_rx2,
            gt_word_offs, up_word_offs, dn_word_offs,
            gt_w, up_w, dn_w, gt_sc, up_sc, dn_sc,
            gt_su, gt_sv, up_su, up_sv, dn_su, dn_sv,
        })
    }

    /// Serialize this loaded `(e_local, hidden, moe_ni)` slice into a valid self-describing `TFP5 v5`
    /// binary stream with fresh per-tensor `XXH64` digests (used by `shard_plan.rs` to ship per-rank
    /// MoE slices instead of the full 12.5–16 GB `.tffp5` corpus to every peer).
    pub fn write_tfp5(&self, w: &mut dyn std::io::Write) -> Result<()> {
        let num_tensors = self.e_local * 3;
        let n_sc = (self.moe_ni / 128) * (self.hidden / 128);
        let total_scale_halfs = num_tensors * n_sc;
        let susv_per_e = 3 * (self.hidden + self.moe_ni);
        let total_susv_halfs = self.e_local * susv_per_e;
        let total_words = self.gt_w.len() + self.up_w.len() + self.dn_w.len();

        let off_meta: u64 = 64;
        let off_scales: u64 = off_meta + (num_tensors as u64) * 128;
        let off_su_sv: u64 = off_scales + (total_scale_halfs as u64) * 2;
        let off_weights: u64 = off_su_sv + (total_susv_halfs as u64) * 2;

        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(&TFP5_MAGIC.to_le_bytes());
        hdr[4..8].copy_from_slice(&TFP5_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&(num_tensors as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&off_meta.to_le_bytes());
        hdr[24..32].copy_from_slice(&off_scales.to_le_bytes());
        hdr[32..40].copy_from_slice(&off_su_sv.to_le_bytes());
        hdr[40..48].copy_from_slice(&off_weights.to_le_bytes());
        hdr[48..56].copy_from_slice(&(total_scale_halfs as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(total_words as u64).to_le_bytes());
        w.write_all(&hdr)?;

        fn expert_words<'a>(buf: &'a [u32], offs: &[u64], rx2: &[u8], n_sc: usize, le: usize) -> &'a [u32] {
            let o = offs[le] as usize;
            let len = n_sc * 64 * 4 * (rx2[le] as usize);
            &buf[o..o + len]
        }

        let mut sc_cur = 0usize;
        let mut susv_cur = 0usize;
        let mut w_cur = 0u64;
        let flags = TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV;
        for le in 0..self.e_local {
            let specs: [(&str, usize, usize, u32, &[u32]); 3] = [
                ("gate", self.moe_ni, self.hidden, self.gt_rx2[le] as u32,
                 expert_words(&self.gt_w, &self.gt_word_offs, &self.gt_rx2, n_sc, le)),
                ("up", self.moe_ni, self.hidden, self.up_rx2[le] as u32,
                 expert_words(&self.up_w, &self.up_word_offs, &self.up_rx2, n_sc, le)),
                ("down", self.hidden, self.moe_ni, self.dn_rx2[le] as u32,
                 expert_words(&self.dn_w, &self.dn_word_offs, &self.dn_rx2, n_sc, le)),
            ];
            for (sfx, r, c, rx2, words) in specs {
                let mut m = [0u8; 128];
                let nm = format!("e{le:03}.{sfx}");
                let nb = nm.as_bytes();
                m[..nb.len().min(55)].copy_from_slice(&nb[..nb.len().min(55)]);
                let su_off = susv_cur;
                let sv_off = susv_cur + c;
                susv_cur += c + r;
                let w_bytes: &[u8] = bytemuck::cast_slice(words);
                let h64 = xxh64(w_bytes, 0);
                m[56..60].copy_from_slice(&(r as u32).to_le_bytes());
                m[60..64].copy_from_slice(&(c as u32).to_le_bytes());
                m[64..68].copy_from_slice(&(r as u32).to_le_bytes());
                m[68..72].copy_from_slice(&(c as u32).to_le_bytes());
                m[72..76].copy_from_slice(&rx2.to_le_bytes());
                m[76..80].copy_from_slice(&flags.to_le_bytes());
                m[80..84].copy_from_slice(&(sc_cur as u32).to_le_bytes());
                m[84..88].copy_from_slice(&(su_off as u32).to_le_bytes());
                m[88..92].copy_from_slice(&(sv_off as u32).to_le_bytes());
                m[92..96].copy_from_slice(&0.0f32.to_le_bytes());
                m[96..104].copy_from_slice(&w_cur.to_le_bytes());
                m[104..112].copy_from_slice(&(words.len() as u64).to_le_bytes());
                m[112..120].copy_from_slice(&h64.to_le_bytes());
                w.write_all(&m)?;
                sc_cur += n_sc;
                w_cur += words.len() as u64;
            }
        }
        // Scales: interleaved per expert (gate, up, down) matching `sc_cur` above.
        for le in 0..self.e_local {
            w.write_all(bytemuck::cast_slice(&self.gt_sc[le * n_sc..(le + 1) * n_sc]))?;
            w.write_all(bytemuck::cast_slice(&self.up_sc[le * n_sc..(le + 1) * n_sc]))?;
            w.write_all(bytemuck::cast_slice(&self.dn_sc[le * n_sc..(le + 1) * n_sc]))?;
        }
        // su/sv: per expert (gt_su, gt_sv, up_su, up_sv, dn_su, dn_sv).
        for le in 0..self.e_local {
            w.write_all(bytemuck::cast_slice(&self.gt_su[le * self.hidden..(le + 1) * self.hidden]))?;
            w.write_all(bytemuck::cast_slice(&self.gt_sv[le * self.moe_ni..(le + 1) * self.moe_ni]))?;
            w.write_all(bytemuck::cast_slice(&self.up_su[le * self.hidden..(le + 1) * self.hidden]))?;
            w.write_all(bytemuck::cast_slice(&self.up_sv[le * self.moe_ni..(le + 1) * self.moe_ni]))?;
            w.write_all(bytemuck::cast_slice(&self.dn_su[le * self.moe_ni..(le + 1) * self.moe_ni]))?;
            w.write_all(bytemuck::cast_slice(&self.dn_sv[le * self.hidden..(le + 1) * self.hidden]))?;
        }
        // Weights: per expert (gt_w, up_w, dn_w).
        for le in 0..self.e_local {
            w.write_all(bytemuck::cast_slice(expert_words(&self.gt_w, &self.gt_word_offs, &self.gt_rx2, n_sc, le)))?;
            w.write_all(bytemuck::cast_slice(expert_words(&self.up_w, &self.up_word_offs, &self.up_rx2, n_sc, le)))?;
            w.write_all(bytemuck::cast_slice(expert_words(&self.dn_w, &self.dn_word_offs, &self.dn_rx2, n_sc, le)))?;
        }
        Ok(())
    }

    /// Exact byte size `write_tfp5` produces for EP slice `[e0..e1)` and `(hidden, ni_local)` from
    /// `path`, computed from the 64-byte header + the `[3*e0..3*e1)` metadata records without reading
    /// weight payloads (supports variable per-expert `rate_x2`).
    pub fn sliced_tfp5_size(path: &Path, e0: usize, e1: usize, hidden: usize, ni_local: usize) -> Result<u64> {
        ensure!(e0 <= e1, "{}: invalid sliced_tfp5_size range [{e0}..{e1})", path.display());
        let e_local = e1 - e0;
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hbuf = [0u8; 64];
        f.read_exact_at(&mut hbuf, 0)?;
        let r32 = |o: usize| u32::from_le_bytes(hbuf[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(hbuf[o..o + 8].try_into().unwrap());
        ensure!(r32(0) == TFP5_MAGIC && r32(4) == TFP5_VERSION, "{}: bad TFP5 header", path.display());
        if e_local == 0 {
            return Ok(64);
        }
        let file_tensors = r32(8) as usize;
        let off_meta = r64(16);
        let num_tensors = e_local * 3;
        ensure!(
            e1 * 3 <= file_tensors,
            "{}: sliced_tfp5_size [{e0}..{e1}) exceeds file num_tensors={file_tensors}",
            path.display()
        );
        let mut mbuf = vec![0u8; num_tensors * 128];
        pread_exact_chunked(&f, off_meta + (3 * e0 * 128) as u64, &mut mbuf, "tfp5_slice_meta")?;
        let n_sc = (ni_local / 128) * (hidden / 128);
        let total_scale_halfs = num_tensors * n_sc;
        let total_susv_halfs = e_local * 3 * (hidden + ni_local);
        let mut total_words = 0u64;
        for i in 0..num_tensors {
            let meta = Tfp5Meta::from_bytes(&mbuf[i * 128..(i + 1) * 128]);
            ensure!(
                (3..=10).contains(&meta.rate_x2),
                "{}: unsupported rate_x2={} on tensor {}",
                path.display(), meta.rate_x2, meta.name
            );
            total_words += (n_sc as u64) * 256 * (meta.rate_x2 as u64);
        }
        Ok(64
            + (num_tensors as u64) * 128
            + (total_scale_halfs as u64) * 2
            + (total_susv_halfs as u64) * 2
            + total_words * 4)
    }

    /// Exact CPU FP32 SwiGLU expert evaluation matching `(F.silu(g) * u).to(bf16) @ dn.T`.
    pub fn eval_expert_f32(&self, local_e: usize, x: &[f32], lut_f32: &[f32]) -> Vec<f32> {
        let d = self.hidden;
        let ni = self.moe_ni;
        let n_sc = (ni / 128) * (d / 128);
        let gt_rx2 = self.gt_rx2[local_e] as u32;
        let up_rx2 = self.up_rx2[local_e] as u32;
        let dn_rx2 = self.dn_rx2[local_e] as u32;
        let gt_o = self.gt_word_offs[local_e] as usize;
        let up_o = self.up_word_offs[local_e] as usize;
        let dn_o = self.dn_word_offs[local_e] as usize;
        let g = tfq5_gemv_f32(
            &self.gt_w[gt_o..gt_o + n_sc * 256 * gt_rx2 as usize],
            &self.gt_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.gt_su[local_e * d..(local_e + 1) * d],
            &self.gt_sv[local_e * ni..(local_e + 1) * ni],
            lut_f32, x, ni, d, gt_rx2,
        );
        let u = tfq5_gemv_f32(
            &self.up_w[up_o..up_o + n_sc * 256 * up_rx2 as usize],
            &self.up_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.up_su[local_e * d..(local_e + 1) * d],
            &self.up_sv[local_e * ni..(local_e + 1) * ni],
            lut_f32, x, ni, d, up_rx2,
        );
        let mut z_rne = vec![0.0f32; ni];
        for i in 0..ni {
            let silu = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
            z_rne[i] = half::bf16::from_f32(silu).to_f32();
        }
        tfq5_gemv_f32(
            &self.dn_w[dn_o..dn_o + n_sc * 256 * dn_rx2 as usize],
            &self.dn_sc[local_e * n_sc..(local_e + 1) * n_sc],
            &self.dn_su[local_e * ni..(local_e + 1) * ni],
            &self.dn_sv[local_e * d..(local_e + 1) * d],
            lut_f32, &z_rne, d, ni, dn_rx2,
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
    if s == 0 { hi } else { (hi << s) | (lo >> (32 - s)) }
}

#[inline]
fn tfq5_decode_tile_lane(tw: &[u32], rate_x2: u32, lane: u32) -> [usize; 8] {
    let ke = rate_x2 >> 1;
    let ko = (rate_x2 + 1) >> 1;
    let nw = 4 * rate_x2;
    let vword = |idx: u32| -> u32 {
        if idx == 0 { PWV5_SEED_INIT }
        else if idx <= nw { tw[(idx - 1) as usize] }
        else { 0 }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_known_vectors() {
        // Canonical xxHash64 test vectors (seed=0)
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"hello", 0), 0x26C7_827D_889F_6DA3);
    }

    #[test]
    fn fwht128_is_orthonormal_involution() {
        let mut orig = [0.0f32; 128];
        for i in 0..128 {
            orig[i] = ((i as f32 * 0.37).sin()) * 2.5 - 0.3;
        }
        let mut v = orig;
        fwht128_f32(&mut v);
        let norm_orig: f32 = orig.iter().map(|x| x * x).sum();
        let norm_rot: f32 = v.iter().map(|x| x * x).sum();
        assert!((norm_orig - norm_rot).abs() < 1e-3);
        fwht128_f32(&mut v);
        let max_err = orig.iter().zip(v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "FWHT-128 roundtrip max_err={max_err}");
    }

    #[test]
    fn tfp5_write_and_load_2d_slice_roundtrip() {
        // Synthetic 4-expert, hidden=128, moe_ni=256 layer with HETEROGENEOUS VeloQ1 RTAQ rates:
        // e0=(3,4,5), e1=(4,4,6), e2=(4,5,7), e3=(6,6,8). Verify 2D slice (2xEP x 2xIT)
        // + write_tfp5 + sliced_tfp5_size + full reload + eval_expert_f32 preserves everything!
        let e_tot = 4usize;
        let hidden = 128usize;
        let full_ni = 256usize;
        let gt_rx2 = vec![3u8, 4, 4, 6];
        let up_rx2 = vec![4u8, 4, 5, 6];
        let dn_rx2 = vec![5u8, 6, 7, 8];
        let nbr = full_ni / 128;
        let nbc = hidden / 128;
        let n_sc = nbr * nbc;
        let build_w = |rx2: &[u8], mul: u32, xor: u32| -> (Vec<u64>, Vec<u32>) {
            let mut offs = Vec::with_capacity(rx2.len());
            let mut w = Vec::new();
            for &r in rx2 {
                offs.push(w.len() as u64);
                let cnt = n_sc * 64 * 4 * (r as usize);
                let base = w.len();
                w.extend((0..cnt).map(|i| ((base + i) as u32).wrapping_mul(mul) ^ xor));
            }
            (offs, w)
        };
        let (gt_word_offs, gt_w) = build_w(&gt_rx2, 0x9E37_79B9, 0xA5A5_1234);
        let (up_word_offs, up_w) = build_w(&up_rx2, 0x85EB_CA6B, 0x5A5A_5678);
        let (dn_word_offs, dn_w) = build_w(&dn_rx2, 0xC2B2_AE35, 0xF00D_CAFE);
        let full = Tfq5SwigluLayerHost {
            e_local: e_tot,
            hidden,
            moe_ni: full_ni,
            gt_rx2: gt_rx2.clone(),
            up_rx2: up_rx2.clone(),
            dn_rx2: dn_rx2.clone(),
            gt_word_offs,
            up_word_offs,
            dn_word_offs,
            gt_w,
            up_w,
            dn_w,
            gt_sc: (0..e_tot * n_sc).map(|i| half::f16::from_f32(0.5 + 0.05 * i as f32).to_bits()).collect(),
            up_sc: (0..e_tot * n_sc).map(|i| half::f16::from_f32(0.6 + 0.05 * i as f32).to_bits()).collect(),
            dn_sc: (0..e_tot * n_sc).map(|i| half::f16::from_f32(0.7 + 0.05 * i as f32).to_bits()).collect(),
            gt_su: (0..e_tot * hidden).map(|i| half::f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_bits()).collect(),
            gt_sv: (0..e_tot * full_ni).map(|i| half::f16::from_f32(if i % 3 == 0 { -1.0 } else { 1.0 }).to_bits()).collect(),
            up_su: (0..e_tot * hidden).map(|i| half::f16::from_f32(if i % 5 == 0 { -1.0 } else { 1.0 }).to_bits()).collect(),
            up_sv: (0..e_tot * full_ni).map(|i| half::f16::from_f32(if i % 7 == 0 { -1.0 } else { 1.0 }).to_bits()).collect(),
            dn_su: (0..e_tot * full_ni).map(|i| half::f16::from_f32(if i % 11 == 0 { -1.0 } else { 1.0 }).to_bits()).collect(),
            dn_sv: (0..e_tot * hidden).map(|i| half::f16::from_f32(if i % 13 == 0 { -1.0 } else { 1.0 }).to_bits()).collect(),
        };
        assert!(!full.is_uniform_rates());
        // (12 + 14 + 16 + 20) / (6 * 4) = 62 / 24 = 2.5833...
        assert!((full.avg_bpw() - (62.0 / 24.0)).abs() < 1e-6);

        let tmp = std::env::temp_dir().join(format!("tfp5_rt_{}.tffp5", std::process::id()));
        let tmp_slice = std::env::temp_dir().join(format!("tfp5_rt_slice_{}.tffp5", std::process::id()));
        let tmp_slice0 = std::env::temp_dir().join(format!("tfp5_rt_slice0_{}.tffp5", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            full.write_tfp5(&mut f).unwrap();
        }
        // Verify sliced_tfp5_size distinguishes lower-rate [0..2) from higher-rate [2..4)!
        let pred_sz0 = Tfq5SwigluLayerHost::sliced_tfp5_size(&tmp, 0, 2, hidden, 128).unwrap();
        let pred_sz1 = Tfq5SwigluLayerHost::sliced_tfp5_size(&tmp, 2, 4, hidden, 128).unwrap();
        assert!(pred_sz1 > pred_sz0, "higher-rate [2..4) must be strictly larger than [0..2)");

        // Slice experts [0..2), Inner-TP [0..128)
        let sliced0 = Tfq5SwigluLayerHost::load_2d_slice(&tmp, 0, 2, 0, 128, e_tot, hidden, full_ni).unwrap();
        {
            let mut f = std::fs::File::create(&tmp_slice0).unwrap();
            sliced0.write_tfp5(&mut f).unwrap();
        }
        assert_eq!(std::fs::metadata(&tmp_slice0).unwrap().len(), pred_sz0);

        // Slice experts [2..4), Inner-TP [128..256)
        let sliced = Tfq5SwigluLayerHost::load_2d_slice(&tmp, 2, 4, 128, 256, e_tot, hidden, full_ni).unwrap();
        assert_eq!(sliced.e_local, 2);
        assert_eq!(sliced.moe_ni, 128);
        assert_eq!(sliced.gt_rx2, vec![4u8, 6]);
        assert_eq!(sliced.up_rx2, vec![5u8, 6]);
        assert_eq!(sliced.dn_rx2, vec![7u8, 8]);
        {
            let mut f = std::fs::File::create(&tmp_slice).unwrap();
            sliced.write_tfp5(&mut f).unwrap();
        }
        assert_eq!(std::fs::metadata(&tmp_slice).unwrap().len(), pred_sz1);

        // Reload the sliced file as a full (e=2, ni=128) file (simulating peer node load!)
        let reloaded = Tfq5SwigluLayerHost::load_2d_slice(&tmp_slice, 0, 2, 0, 128, 2, hidden, 128).unwrap();
        assert_eq!(reloaded.gt_rx2, sliced.gt_rx2);
        assert_eq!(reloaded.up_rx2, sliced.up_rx2);
        assert_eq!(reloaded.dn_rx2, sliced.dn_rx2);
        assert_eq!(reloaded.gt_word_offs, sliced.gt_word_offs);
        assert_eq!(reloaded.up_word_offs, sliced.up_word_offs);
        assert_eq!(reloaded.dn_word_offs, sliced.dn_word_offs);
        assert_eq!(reloaded.gt_w, sliced.gt_w);
        assert_eq!(reloaded.up_w, sliced.up_w);
        assert_eq!(reloaded.dn_w, sliced.dn_w);
        assert_eq!(reloaded.gt_sc, sliced.gt_sc);
        assert_eq!(reloaded.up_sc, sliced.up_sc);
        assert_eq!(reloaded.dn_sc, sliced.dn_sc);
        assert_eq!(reloaded.gt_su, sliced.gt_su);
        assert_eq!(reloaded.gt_sv, sliced.gt_sv);
        assert_eq!(reloaded.up_su, sliced.up_su);
        assert_eq!(reloaded.up_sv, sliced.up_sv);
        assert_eq!(reloaded.dn_su, sliced.dn_su);
        assert_eq!(reloaded.dn_sv, sliced.dn_sv);

        // Verify CPU oracle eval_expert_f32 produces finite, exact-matching outputs across reload
        let lut_f32: Vec<f32> = (0..2048).map(|i| ((i as f32 / 2048.0) - 0.5) * 3.0).collect();
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
        for le in 0..2 {
            let y_s = sliced.eval_expert_f32(le, &x, &lut_f32);
            let y_r = reloaded.eval_expert_f32(le, &x, &lut_f32);
            assert!(y_s.iter().all(|v| v.is_finite()));
            assert_eq!(y_s, y_r);
        }
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&tmp_slice);
        let _ = std::fs::remove_file(&tmp_slice0);
    }

    #[test]
    fn tfp5_real_veloq1_file_smoke() {
        let Ok(dir_s) = std::env::var("GB10_TEST_MODEL_DIR") else { return; };
        let base = std::path::Path::new(&dir_s);
        let path_buf = if base.is_file() { base.to_path_buf() } else { base.join("moe_L00.tffp5") };
        if !path_buf.is_file() { return; }
        let path = path_buf.as_path();
        let (e_tot, hidden, full_ni) = (256usize, 2048usize, 512usize);
        // 1. Full TP=1 load (verifies every single XXH64 across 256×3 = 768 tensors)
        let full = Tfq5SwigluLayerHost::load_2d_slice(path, 0, e_tot, 0, full_ni, e_tot, hidden, full_ni)
            .expect("full TP=1 load of real VeloQ1 TFP5");
        assert!(!full.is_uniform_rates(), "real VeloQ1 layer should have heterogeneous RTAQ rates");
        eprintln!("[real-veloq1] loaded {} (e={}, avg_bpw={:.4})", path.display(), full.e_local, full.avg_bpw());

        // 2. Verify sliced_tfp5_size + write_tfp5 + reload across representative TP=2/3/4/6/8 slices
        let cases: &[(&str, usize, usize, usize, usize)] = &[
            ("TP2-r1", 0, 256, 256, 512),
            ("TP3-r1", 86, 171, 0, 512),
            ("TP4-r3", 0, 256, 384, 512),
            ("TP6-r5", 171, 256, 256, 512),
            ("TP8-r7", 128, 256, 384, 512),
        ];
        for &(tag, e0, e1, ni0, ni1) in cases {
            let ni_l = ni1 - ni0;
            let pred = Tfq5SwigluLayerHost::sliced_tfp5_size(path, e0, e1, hidden, ni_l).unwrap();
            let sl = Tfq5SwigluLayerHost::load_2d_slice(path, e0, e1, ni0, ni1, e_tot, hidden, full_ni).unwrap();
            let tmp = std::env::temp_dir().join(format!("veloq1_smoke_{tag}_{}.tffp5", std::process::id()));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                sl.write_tfp5(&mut f).unwrap();
            }
            let actual = std::fs::metadata(&tmp).unwrap().len();
            assert_eq!(actual, pred, "{tag}: sliced_tfp5_size={pred} != written={actual}");
            let re = Tfq5SwigluLayerHost::load_2d_slice(&tmp, 0, e1 - e0, 0, ni_l, e1 - e0, hidden, ni_l).unwrap();
            assert_eq!(re.gt_rx2, sl.gt_rx2);
            assert_eq!(re.up_rx2, sl.up_rx2);
            assert_eq!(re.dn_rx2, sl.dn_rx2);
            assert_eq!(re.gt_word_offs, sl.gt_word_offs);
            assert_eq!(re.up_word_offs, sl.up_word_offs);
            assert_eq!(re.dn_word_offs, sl.dn_word_offs);
            assert_eq!(re.gt_w, sl.gt_w);
            assert_eq!(re.up_w, sl.up_w);
            assert_eq!(re.dn_w, sl.dn_w);
            let _ = std::fs::remove_file(&tmp);
            eprintln!("[real-veloq1] {tag} e=[{e0}..{e1}) ni=[{ni0}..{ni1}): size={actual} B (exact), avg_bpw={:.4} OK", sl.avg_bpw());
        }
    }
}
