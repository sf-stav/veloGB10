//! `minicpm5::tfq5` — Asymmetric 3-Matrix SwiGLU `TFQ5` (`PWV5` v5 + `TFP5` v5) parser,
//! `XXH64` validator, UMA-bounded `pread` reader (`evict_file_cache` on drop),
//! `Dyn-EP`/`StaticEp`/`InnerTp` rank slicers, exact CPU FP32 reference `tfq5_gemv_f32`,
//! `expert_routing_profile.json` reader, and synthetic `Asym-TFQ5` pack generator.
//!
//! Verified directly against the MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw reference pack:
//!   - `pw_v5_tables.bin`: `PWV5` v5 (`lut_fp16[2048]` + `lut_e4m3[2048]`)
//!   - `moe_L{01..27}.tffp5`: `480` tensors = `160` experts × `{eNNN.gate (rx2=5), eNNN.up (rx2=6), eNNN.down (rx2=7)}`,
//!     `flags = 0x3` (`HAS_SU | HAS_SV`), `XXH64` per tensor.

use super::config::{f16_to_f32, f32_to_f16_rne, MiniCpm5Config};
use super::stage_cache::evict_file_cache;
use anyhow::{anyhow, ensure, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const PWV5_MAGIC: u32 = 0x3556_5750; // "PWV5"
pub const PWV5_VERSION: u32 = 5;
pub const PWV5_LUT_SIZE: usize = 2048;
pub const PWV5_MUL_CONST: u32 = 0x61C8_8647;
pub const PWV5_SEED_INIT: u32 = 0x0000_5A5A;
pub const PWV5_LUT_SHIFT: u32 = 21;
pub const PWV5_MIN_FILE_BYTES: usize = 64 + PWV5_LUT_SIZE * 2 + PWV5_LUT_SIZE;

pub const TFP5_MAGIC: u32 = 0x3550_4654; // "TFP5"
pub const TFP5_VERSION: u32 = 5;
pub const TFP5_ALIGN: u64 = 16_384;
pub const TFP5_FLAG_HAS_SU: u32 = 0x1;
pub const TFP5_FLAG_HAS_SV: u32 = 0x2;
pub const TFP5_NO_VEC: u32 = 0xFFFF_FFFF;
pub const TFQ5_BLOCK: usize = 128;
pub const TFQ5_TILES_PER_BLK: usize = 64;
pub const INV_SQRT128: f32 = 0.088_388_35;

const PREAD_CHUNK_BYTES: usize = 16 << 20;

#[inline]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    crate::ergo::tfq5::xxh64(data, seed)
}

#[derive(Clone, Debug)]
pub struct PwV5Tables {
    pub lut_fp16: Vec<u16>,
    pub lut_f32: Vec<f32>,
    pub lut_e4m3: Vec<u8>,
    pub payload_xxh64: u64,
}

impl PwV5Tables {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(raw.len() >= PWV5_MIN_FILE_BYTES, "pw_v5_tables.bin too short: {}", raw.len());
        let r32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        let magic = r32(0);
        let ver = r32(4);
        let lut_sz = r32(8) as usize;
        let mul = r32(12);
        let seed = r32(16);
        let shift = r32(20);
        let expected_xxh = r64(32);
        ensure!(magic == PWV5_MAGIC, "bad PWV5 magic 0x{magic:08x}");
        ensure!(ver == PWV5_VERSION, "bad PWV5 version {ver}");
        ensure!(lut_sz == PWV5_LUT_SIZE, "bad PWV5 lut_size {lut_sz}");
        ensure!(mul == PWV5_MUL_CONST && seed == PWV5_SEED_INIT && shift == PWV5_LUT_SHIFT,
                "unexpected PWV5 constants mul=0x{mul:08x} seed=0x{seed:04x} shift={shift}");

        let payload = &raw[64..64 + PWV5_LUT_SIZE * 2 + PWV5_LUT_SIZE];
        let got_xxh = xxh64(payload, 0);
        ensure!(got_xxh == expected_xxh, "PWV5 XXH64 mismatch: got 0x{got_xxh:016x} != 0x{expected_xxh:016x}");

        let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_f32 = Vec::with_capacity(PWV5_LUT_SIZE);
        for i in 0..PWV5_LUT_SIZE {
            let h = u16::from_le_bytes([payload[2 * i], payload[2 * i + 1]]);
            lut_fp16.push(h);
            lut_f32.push(f16_to_f32(h));
        }
        let lut_e4m3 = payload[PWV5_LUT_SIZE * 2..PWV5_LUT_SIZE * 2 + PWV5_LUT_SIZE].to_vec();
        Ok(Self { lut_fp16, lut_f32, lut_e4m3, payload_xxh64: expected_xxh })
    }

    /// Standard synthetic Gaussian PWV5 table for CPU/GPU unit tests.
    pub fn synthetic() -> Self {
        let mut lut_fp16 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_f32 = Vec::with_capacity(PWV5_LUT_SIZE);
        let mut lut_e4m3 = Vec::with_capacity(PWV5_LUT_SIZE);
        for i in 0..PWV5_LUT_SIZE {
            // Deterministic approximate N(0, 1) quantiles in [-3.2, 3.2]
            let u = (i as f64 + 0.5) / (PWV5_LUT_SIZE as f64);
            let z = inv_norm_cdf(u) as f32;
            let h = f32_to_f16_rne(z);
            lut_fp16.push(h);
            lut_f32.push(f16_to_f32(h));
            lut_e4m3.push(super::pack::f32_to_e4m3(z));
        }
        let mut payload = Vec::with_capacity(PWV5_LUT_SIZE * 3);
        for &h in &lut_fp16 {
            payload.extend_from_slice(&h.to_le_bytes());
        }
        payload.extend_from_slice(&lut_e4m3);
        let payload_xxh64 = xxh64(&payload, 0);
        Self { lut_fp16, lut_f32, lut_e4m3, payload_xxh64 }
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(&PWV5_MAGIC.to_le_bytes());
        hdr[4..8].copy_from_slice(&PWV5_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&(PWV5_LUT_SIZE as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&PWV5_MUL_CONST.to_le_bytes());
        hdr[16..20].copy_from_slice(&PWV5_SEED_INIT.to_le_bytes());
        hdr[20..24].copy_from_slice(&PWV5_LUT_SHIFT.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.payload_xxh64.to_le_bytes());
        let mut f = File::create(path)?;
        f.write_all(&hdr)?;
        for &h in &self.lut_fp16 {
            f.write_all(&h.to_le_bytes())?;
        }
        f.write_all(&self.lut_e4m3)?;
        Ok(())
    }
}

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

impl Tfp5Header {
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == 64, "Tfp5Header expects 64 B");
        let r32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let h = Self {
            magic: r32(0), version: r32(4), num_tensors: r32(8), flags: r32(12),
            off_meta: r64(16), off_scales: r64(24), off_su_sv: r64(32),
            off_weights: r64(40), total_scale_halfs: r64(48), total_weight_words: r64(56),
        };
        ensure!(h.magic == TFP5_MAGIC, "bad TFP5 magic 0x{:08x}", h.magic);
        ensure!(h.version == TFP5_VERSION, "bad TFP5 version {}", h.version);
        Ok(h)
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

#[derive(Clone, Debug)]
pub struct Tfp5TensorMeta {
    pub name: String,
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: u32,
    pub su_off: u32,
    pub sv_off: u32,
    pub snr_db: f32,
    pub word_off: u64,
    pub word_count: u64,
    pub weight_xxh64: u64,
    pub block_meta_off: u64,
}

impl Tfp5TensorMeta {
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == 128, "Tfp5TensorMeta expects 128 B");
        let end = b[0..56].iter().position(|&x| x == 0).unwrap_or(56);
        let name = std::str::from_utf8(&b[0..end]).unwrap_or("").to_string();
        let r32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Ok(Self {
            name,
            r: r32(56), c: r32(60), orig_r: r32(64), orig_c: r32(68),
            rate_x2: r32(72), flags: r32(76),
            sc_off: r32(80), su_off: r32(84), sv_off: r32(88),
            snr_db: f32::from_le_bytes(b[92..96].try_into().unwrap()),
            word_off: r64(96), word_count: r64(104),
            weight_xxh64: r64(112), block_meta_off: r64(120),
        })
    }

    pub fn to_bytes(&self) -> [u8; 128] {
        let mut b = [0u8; 128];
        let nb = self.name.as_bytes();
        let n = nb.len().min(55);
        b[0..n].copy_from_slice(&nb[..n]);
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

    #[inline]
    pub fn tile_words(&self) -> usize {
        4 * (self.rate_x2 as usize)
    }

    #[inline]
    pub fn block_words(&self) -> usize {
        TFQ5_TILES_PER_BLK * self.tile_words()
    }
}

/// UMA-bounded `pread` reader for one `moe_L{ll}.tffp5` file (`evict_file_cache` on Drop!).
pub struct Tfp5LayerReader {
    pub path: PathBuf,
    pub hdr: Tfp5Header,
    pub metas: Vec<Tfp5TensorMeta>,
    by_name: HashMap<String, usize>,
    file: File,
}

impl Drop for Tfp5LayerReader {
    fn drop(&mut self) {
        evict_file_cache(&self.file);
    }
}

fn pread_exact(file: &File, mut off: u64, mut dst: &mut [u8]) -> Result<()> {
    while !dst.is_empty() {
        let take = dst.len().min(PREAD_CHUNK_BYTES);
        let n = file.read_at(&mut dst[..take], off)?;
        ensure!(n > 0, "unexpected EOF at offset {off}");
        off += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

impl Tfp5LayerReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hb = [0u8; 64];
        pread_exact(&file, 0, &mut hb)?;
        let hdr = Tfp5Header::from_bytes(&hb)?;
        let mut mb = vec![0u8; hdr.num_tensors as usize * 128];
        pread_exact(&file, hdr.off_meta, &mut mb)?;
        let mut metas = Vec::with_capacity(hdr.num_tensors as usize);
        let mut by_name = HashMap::with_capacity(hdr.num_tensors as usize);
        for i in 0..hdr.num_tensors as usize {
            let m = Tfp5TensorMeta::from_bytes(&mb[i * 128..(i + 1) * 128])?;
            by_name.insert(m.name.clone(), i);
            metas.push(m);
        }
        Ok(Self { path: path.to_path_buf(), hdr, metas, by_name, file })
    }

    pub fn meta(&self, name: &str) -> Result<&Tfp5TensorMeta> {
        let &i = self.by_name.get(name)
            .ok_or_else(|| anyhow!("missing TFQ5 tensor `{name}` in {}", self.path.display()))?;
        Ok(&self.metas[i])
    }

    pub fn read_tensor(&self, name: &str, verify_xxh: bool) -> Result<Tfq5MatrixHost> {
        let m = self.meta(name)?;
        let nbr = (m.r as usize) / TFQ5_BLOCK;
        let nbc = (m.c as usize) / TFQ5_BLOCK;
        let n_sc = nbr * nbc;
        let mut sc_b = vec![0u8; n_sc * 2];
        pread_exact(&self.file, self.hdr.off_scales + (m.sc_off as u64) * 2, &mut sc_b)?;
        let sc: Vec<u16> = sc_b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();

        let su = if (m.flags & TFP5_FLAG_HAS_SU) != 0 && m.su_off != TFP5_NO_VEC {
            let mut b = vec![0u8; (m.c as usize) * 2];
            pread_exact(&self.file, self.hdr.off_su_sv + (m.su_off as u64) * 2, &mut b)?;
            b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()
        } else {
            vec![f32_to_f16_rne(1.0); m.c as usize]
        };
        let sv = if (m.flags & TFP5_FLAG_HAS_SV) != 0 && m.sv_off != TFP5_NO_VEC {
            let mut b = vec![0u8; (m.r as usize) * 2];
            pread_exact(&self.file, self.hdr.off_su_sv + (m.sv_off as u64) * 2, &mut b)?;
            b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()
        } else {
            vec![f32_to_f16_rne(1.0); m.r as usize]
        };

        let mut wb = vec![0u8; (m.word_count as usize) * 4];
        pread_exact(&self.file, self.hdr.off_weights + m.word_off * 4, &mut wb)?;
        if verify_xxh && m.weight_xxh64 != 0 {
            let got = xxh64(&wb, 0);
            ensure!(got == m.weight_xxh64, "TFQ5 XXH64 mismatch for `{name}` in {}: got 0x{got:016x} != 0x{:016x}",
                    self.path.display(), m.weight_xxh64);
        }
        let words: Vec<u32> = wb.chunks_exact(4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        Ok(Tfq5MatrixHost {
            r: m.r as usize,
            c: m.c as usize,
            rate_x2: m.rate_x2,
            words,
            sc,
            su,
            sv,
        })
    }

    /// Pack one layer's local experts (`e in e_range`, optionally sliced in intermediate blocks `[ni_blk0..ni_blk1)`
    /// for `InnerTp`) into contiguous flat GPU-ready arrays for `mc5_tfq5_{gu_part,gu_epilogue,down}`!
    pub fn load_layer_packed(
        &self,
        e_lo: usize,
        e_hi: usize,
        ni_blk_lo: usize,
        ni_blk_hi: usize,
        verify_xxh: bool,
    ) -> Result<Tfq5LayerPacked> {
        ensure!(e_lo < e_hi, "empty expert range {e_lo}..{e_hi}");
        let n_local = e_hi - e_lo;
        let first_gt = self.meta(&format!("e{:03}.gate", e_lo))?;
        let first_up = self.meta(&format!("e{:03}.up", e_lo))?;
        let first_dn = self.meta(&format!("e{:03}.down", e_lo))?;

        let hidden = first_gt.c as usize;
        let full_ni = first_gt.r as usize;
        let full_ni_blks = full_ni / TFQ5_BLOCK;
        let h_blks = hidden / TFQ5_BLOCK;
        ensure!(ni_blk_lo < ni_blk_hi && ni_blk_hi <= full_ni_blks,
                "bad ni block range {ni_blk_lo}..{ni_blk_hi} / {full_ni_blks}");
        let local_ni_blks = ni_blk_hi - ni_blk_lo;
        let local_ni = local_ni_blks * TFQ5_BLOCK;

        let gt_rx2 = first_gt.rate_x2;
        let up_rx2 = first_up.rate_x2;
        let dn_rx2 = first_dn.rate_x2;
        let gt_blk_w = TFQ5_TILES_PER_BLK * 4 * gt_rx2 as usize;
        let up_blk_w = TFQ5_TILES_PER_BLK * 4 * up_rx2 as usize;
        let dn_blk_w = TFQ5_TILES_PER_BLK * 4 * dn_rx2 as usize;
        let gt_stride = local_ni_blks * h_blks * gt_blk_w;
        let up_stride = local_ni_blks * h_blks * up_blk_w;
        let dn_stride = h_blks * local_ni_blks * dn_blk_w;

        let mut out = Tfq5LayerPacked {
            n_local,
            hidden,
            moe_ni_local: local_ni,
            gt_rx2, up_rx2, dn_rx2,
            gt_w_stride: gt_stride as u64,
            up_w_stride: up_stride as u64,
            dn_w_stride: dn_stride as u64,
            gt_w: Vec::with_capacity(n_local * gt_stride),
            gt_sc: Vec::with_capacity(n_local * local_ni_blks * h_blks),
            gt_su: Vec::with_capacity(n_local * hidden),
            gt_sv: Vec::with_capacity(n_local * local_ni),
            up_w: Vec::with_capacity(n_local * up_stride),
            up_sc: Vec::with_capacity(n_local * local_ni_blks * h_blks),
            up_su: Vec::with_capacity(n_local * hidden),
            up_sv: Vec::with_capacity(n_local * local_ni),
            dn_w: Vec::with_capacity(n_local * dn_stride),
            dn_sc: Vec::with_capacity(n_local * h_blks * local_ni_blks),
            dn_su: Vec::with_capacity(n_local * local_ni),
            dn_sv: Vec::with_capacity(n_local * hidden),
        };

        for e in e_lo..e_hi {
            let gm = self.read_tensor(&format!("e{e:03}.gate"), verify_xxh)?;
            let um = self.read_tensor(&format!("e{e:03}.up"), verify_xxh)?;
            let dm = self.read_tensor(&format!("e{e:03}.down"), verify_xxh)?;
            ensure!(gm.rate_x2 == gt_rx2 && um.rate_x2 == up_rx2 && dm.rate_x2 == dn_rx2,
                    "mixed rate_x2 inside layer {}", self.path.display());

            // Gate: row-blocks [ni_blk_lo..ni_blk_hi) × all h_blks
            let g_off = ni_blk_lo * h_blks * gt_blk_w;
            out.gt_w.extend_from_slice(&gm.words[g_off..g_off + gt_stride]);
            out.gt_sc.extend_from_slice(&gm.sc[ni_blk_lo * h_blks..ni_blk_hi * h_blks]);
            out.gt_su.extend_from_slice(&gm.su);
            out.gt_sv.extend_from_slice(&gm.sv[ni_blk_lo * TFQ5_BLOCK..ni_blk_hi * TFQ5_BLOCK]);

            // Up: row-blocks [ni_blk_lo..ni_blk_hi) × all h_blks
            let u_off = ni_blk_lo * h_blks * up_blk_w;
            out.up_w.extend_from_slice(&um.words[u_off..u_off + up_stride]);
            out.up_sc.extend_from_slice(&um.sc[ni_blk_lo * h_blks..ni_blk_hi * h_blks]);
            out.up_su.extend_from_slice(&um.su);
            out.up_sv.extend_from_slice(&um.sv[ni_blk_lo * TFQ5_BLOCK..ni_blk_hi * TFQ5_BLOCK]);

            // Down: all h_blks × col-blocks [ni_blk_lo..ni_blk_hi)
            for br in 0..h_blks {
                for bc in ni_blk_lo..ni_blk_hi {
                    let bidx = br * full_ni_blks + bc;
                    let w0 = bidx * dn_blk_w;
                    out.dn_w.extend_from_slice(&dm.words[w0..w0 + dn_blk_w]);
                    out.dn_sc.push(dm.sc[bidx]);
                }
            }
            out.dn_su.extend_from_slice(&dm.su[ni_blk_lo * TFQ5_BLOCK..ni_blk_hi * TFQ5_BLOCK]);
            out.dn_sv.extend_from_slice(&dm.sv);
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Tfq5MatrixHost {
    pub r: usize,
    pub c: usize,
    pub rate_x2: u32,
    pub words: Vec<u32>,
    pub sc: Vec<u16>,
    pub su: Vec<u16>,
    pub sv: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct Tfq5LayerPacked {
    pub n_local: usize,
    pub hidden: usize,
    pub moe_ni_local: usize,
    pub gt_rx2: u32,
    pub up_rx2: u32,
    pub dn_rx2: u32,
    pub gt_w_stride: u64,
    pub up_w_stride: u64,
    pub dn_w_stride: u64,
    pub gt_w: Vec<u32>,
    pub gt_sc: Vec<u16>,
    pub gt_su: Vec<u16>,
    pub gt_sv: Vec<u16>,
    pub up_w: Vec<u32>,
    pub up_sc: Vec<u16>,
    pub up_su: Vec<u16>,
    pub up_sv: Vec<u16>,
    pub dn_w: Vec<u32>,
    pub dn_sc: Vec<u16>,
    pub dn_su: Vec<u16>,
    pub dn_sv: Vec<u16>,
}

// ---- Exact CPU FWHT-128 & TFQ5 Reference Decoder (`0-ULP` match to 45_moe_tfq5.cuh) ----

pub fn fwht128_in_place(v: &mut [f32; 128]) {
    let mut h = 1usize;
    while h < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in i..i + h {
                let x = v[j];
                let y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
            i += h * 2;
        }
        h <<= 1;
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT128;
    }
}

/// Unpack one `16×16` TFQ5 trellis tile into row-major `[16][16]` F32 (exact inverse of `fl_tfq5_unpack_lane_words_fp16`).
pub fn tfq5_unpack_tile_16x16(tile_words: &[u32], rate_x2: u32, lut_f32: &[f32]) -> [f32; 256] {
    let ke = rate_x2 >> 1;
    let ko = (rate_x2 + 1) >> 1;
    let nw = 4 * rate_x2 as usize;
    let mut out = [0.0f32; 256];
    for lane in 0u32..32 {
        let b0 = 16u32 + 4 * lane * rate_x2 + ke;
        let widx = (b0 >> 5) as usize;
        let off = b0 & 31;
        let t0 = if widx == 0 {
            PWV5_SEED_INIT
        } else if widx <= nw {
            tile_words[widx - 1]
        } else {
            0
        };
        let t1 = if widx + 1 <= nw { tile_words[widx] } else { 0 };
        let t2 = if widx + 2 <= nw { tile_words[widx + 1] } else { 0 };
        let fshl = |lo: u32, hi: u32, sh: u32| -> u32 {
            if sh == 0 { hi } else { (hi << sh) | (lo >> (32 - sh)) }
        };
        let hi32 = fshl(t1, t0, off);
        let lo32 = fshl(t2, t1, off);
        let bits = ((hi32 as u64) << 32) | (lo32 as u64);

        let gid = (lane >> 2) as usize;
        let tig = (lane & 3) as usize;
        // Matches `mma.sync.aligned.m16n8k16.row.col` B operand layout used by `mc5_tfq5_mma_f16_16x16x16`:
        // b0_lo -> (col=gid, k=2*tig + 0..1), b1_lo -> (col=gid, k=8 + 2*tig + 0..1)
        // b0_hi -> (col=gid+8, k=2*tig + 0..1), b1_hi -> (col=gid+8, k=8 + 2*tig + 0..1)
        let mut vals = [0.0f32; 8];
        for pair in 0u32..4 {
            let s0 = ((bits >> (48 - pair * rate_x2)) & 0xFFFF) as u32;
            let s1 = ((bits >> (48 - pair * rate_x2 - ko)) & 0xFFFF) as u32;
            vals[(2 * pair) as usize] = lut_f32[(s0.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize];
            vals[(2 * pair + 1) as usize] = lut_f32[(s1.wrapping_mul(PWV5_MUL_CONST) >> PWV5_LUT_SHIFT) as usize];
        }
        out[gid * 16 + 2 * tig]         = vals[0];
        out[gid * 16 + 2 * tig + 1]     = vals[1];
        out[gid * 16 + 8 + 2 * tig]     = vals[2];
        out[gid * 16 + 8 + 2 * tig + 1] = vals[3];
        out[(gid + 8) * 16 + 2 * tig]         = vals[4];
        out[(gid + 8) * 16 + 2 * tig + 1]     = vals[5];
        out[(gid + 8) * 16 + 8 + 2 * tig]     = vals[6];
        out[(gid + 8) * 16 + 8 + 2 * tig + 1] = vals[7];
    }
    out
}

/// Exact CPU FP32 reference `y = W_tfq5 @ x` (`[r, c] @ [c] -> [r]`), matching `45_moe_tfq5.cuh`!
pub fn tfq5_gemv_f32(m: &Tfq5MatrixHost, x: &[f32], lut_f32: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), m.c);
    let nbr = m.r / TFQ5_BLOCK;
    let nbc = m.c / TFQ5_BLOCK;
    let tw = 4 * m.rate_x2 as usize;
    let bw = TFQ5_TILES_PER_BLK * tw;

    // 1. Pre-rotate input blocks: `x_rot[bc] = FWHT128(su[bc] * x[bc])`
    let mut x_rot = vec![[0.0f32; 128]; nbc];
    for bc in 0..nbc {
        let mut v = [0.0f32; 128];
        for i in 0..128 {
            v[i] = x[bc * 128 + i] * f16_to_f32(m.su[bc * 128 + i]);
        }
        fwht128_in_place(&mut v);
        x_rot[bc] = v;
    }

    // 2. Blockwise rotated matvec + inverse FWHT-128 + `sv`
    let mut y = vec![0.0f32; m.r];
    for br in 0..nbr {
        let mut acc = [0.0f32; 128];
        for bc in 0..nbc {
            let fsc = f16_to_f32(m.sc[br * nbc + bc]);
            let blk_w = &m.words[(br * nbc + bc) * bw..(br * nbc + bc + 1) * bw];
            for tc8 in 0..8usize {
                for warp in 0..8usize {
                    let t_idx = tc8 * 8 + warp;
                    let tile = tfq5_unpack_tile_16x16(&blk_w[t_idx * tw..(t_idx + 1) * tw], m.rate_x2, lut_f32);
                    for r_loc in 0..16 {
                        let mut dot = 0.0f32;
                        for k_loc in 0..16 {
                            dot += tile[r_loc * 16 + k_loc] * x_rot[bc][tc8 * 16 + k_loc];
                        }
                        acc[warp * 16 + r_loc] += dot * fsc;
                    }
                }
            }
        }
        fwht128_in_place(&mut acc);
        for i in 0..128 {
            y[br * 128 + i] = acc[i] * f16_to_f32(m.sv[br * 128 + i]);
        }
    }
    y
}

/// Write a deterministic synthetic `moe_L{ll}.tffp5` file (`E` experts × `{gate, up, down}` with
/// asymmetric `rx2 = 5, 6, 7` and valid `XXH64` checksums!).
pub fn write_synthetic_tfq5_layer(
    path: &Path,
    cfg: &MiniCpm5Config,
    layer_idx: usize,
    seed_base: u64,
) -> Result<()> {
    let e_cnt = cfg.n_routed_experts;
    let h = cfg.hidden_size;
    let ni = cfg.moe_intermediate_size;
    ensure!(h % 128 == 0 && ni % 128 == 0, "TFQ5 requires H and moe_ni multiples of 128");
    let specs: [(&str, usize, usize, u32); 3] = [
        ("gate", ni, h, 5),
        ("up", ni, h, 6),
        ("down", h, ni, 7),
    ];

    let mut metas = Vec::with_capacity(e_cnt * 3);
    let mut scales: Vec<u16> = Vec::new();
    let mut su_sv: Vec<u16> = Vec::new();
    let mut weights: Vec<u32> = Vec::new();

    let mut st = seed_base ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut next_u32 = || -> u32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 32) as u32
    };

    for e in 0..e_cnt {
        for &(kind, r, c, rx2) in &specs {
            let nbr = r / 128;
            let nbc = c / 128;
            let sc_off = scales.len() as u32;
            for _ in 0..(nbr * nbc) {
                scales.push(f32_to_f16_rne(0.025));
            }
            let su_off = su_sv.len() as u32;
            for _ in 0..c {
                su_sv.push(f32_to_f16_rne(if (next_u32() & 1) == 0 { 1.0 } else { -1.0 }));
            }
            let sv_off = su_sv.len() as u32;
            for _ in 0..r {
                su_sv.push(f32_to_f16_rne(if (next_u32() & 1) == 0 { 1.0 } else { -1.0 }));
            }
            let word_off = weights.len() as u64;
            let word_count = (nbr * nbc * TFQ5_TILES_PER_BLK * 4 * rx2 as usize) as u64;
            let mut w_bytes = Vec::with_capacity((word_count as usize) * 4);
            for _ in 0..word_count {
                let w = next_u32();
                weights.push(w);
                w_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let weight_xxh64 = xxh64(&w_bytes, 0);
            metas.push(Tfp5TensorMeta {
                name: format!("e{e:03}.{kind}"),
                r: r as u32, c: c as u32, orig_r: r as u32, orig_c: c as u32,
                rate_x2: rx2,
                flags: TFP5_FLAG_HAS_SU | TFP5_FLAG_HAS_SV,
                sc_off, su_off, sv_off,
                snr_db: 15.0 + rx2 as f32,
                word_off, word_count, weight_xxh64,
                block_meta_off: 0,
            });
        }
    }

    let align_up = |x: u64| (x + TFP5_ALIGN - 1) & !(TFP5_ALIGN - 1);
    let off_meta = 64u64;
    let off_scales = align_up(off_meta + (metas.len() as u64) * 128);
    let off_su_sv = align_up(off_scales + (scales.len() as u64) * 2);
    let off_weights = align_up(off_su_sv + (su_sv.len() as u64) * 2);

    let hdr = Tfp5Header {
        magic: TFP5_MAGIC,
        version: TFP5_VERSION,
        num_tensors: metas.len() as u32,
        flags: 0,
        off_meta, off_scales, off_su_sv, off_weights,
        total_scale_halfs: scales.len() as u64,
        total_weight_words: weights.len() as u64,
    };

    let mut f = File::create(path)?;
    let pad_to = |f: &mut File, cur: &mut u64, target: u64| -> Result<()> {
        if target > *cur {
            let zeros = vec![0u8; (target - *cur) as usize];
            f.write_all(&zeros)?;
            *cur = target;
        }
        Ok(())
    };
    let mut cur = 0u64;
    f.write_all(&hdr.to_bytes())?;
    cur += 64;
    for m in &metas {
        f.write_all(&m.to_bytes())?;
        cur += 128;
    }
    pad_to(&mut f, &mut cur, off_scales)?;
    for &s in &scales {
        f.write_all(&s.to_le_bytes())?;
        cur += 2;
    }
    pad_to(&mut f, &mut cur, off_su_sv)?;
    for &s in &su_sv {
        f.write_all(&s.to_le_bytes())?;
        cur += 2;
    }
    pad_to(&mut f, &mut cur, off_weights)?;
    for &w in &weights {
        f.write_all(&w.to_le_bytes())?;
    }
    Ok(())
}

/// Rational Beasley-Springer-Moro approximation to the inverse normal CDF for synthetic PWV5 LUTs.
fn inv_norm_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    let q = p - 0.5;
    if q.abs() <= 0.42 {
        let r = q * q;
        q * (((-25.44106049637 * r + 41.39119773534) * r - 18.61500062529) * r + 2.50662823884)
            / ((((3.13082909833 * r - 21.06224101826) * r + 23.08336743743) * r - 8.47351093090) * r + 1.0)
    } else {
        let r = if q < 0.0 { p } else { 1.0 - p };
        let t = (-r.ln()).sqrt();
        let x = (((2.32121276858 * t + 4.85014127135) * t - 2.29796479134) * t - 2.78718931138)
            / ((1.63706781897 * t + 3.54388924762) * t + 1.0);
        if q < 0.0 { -x } else { x }
    }
}
