//! `minicpm5::gpu::weights` — `ShardReader`-backed parallel GPU weight loader for:
//!   - Target `MiniCPM5-15B-A2.5B` (`Asym-TFQ5` & `RawBf16`, `FP8`/`BF16`/`BF12` dense, `BF16`/`BF12` `lm_head`)
//!   - Drafter `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` (`4/6-MSE NVFP4` / `BF12` / `BF16` + `NVFP4` draft `lm_head`!)

use crate::kimi31::gpu::vmm::{VmmArena, WeightBuf};
use crate::minicpm5::config::{
    bf16_to_f32, MiniCpm5Config, MiniCpm5DenseDtype, MiniCpm5DraftDtype, MiniCpm5DwarpConfig,
    MiniCpm5HeadDtype, MiniCpm5Index, MiniCpm5Options, MiniCpm5PackKind,
};
use crate::minicpm5::pack::{b32_pack_bf16, quantize_fp8_b32, quantize_nvfp4_b32};
use crate::minicpm5::tfq5::{PwV5Tables, Tfp5LayerReader};
use crate::minicpm5::tp::shard::{MiniCpm5DwarpRank, MiniCpm5Rank};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaDevice, CudaSlice};
use std::path::Path;
use std::sync::Arc;

/// Unified GPU dense weight matrix (FP8 E4M3 B32, lossless BF12 B32, exact BF16 B32, or 4/6-MSE NVFP4 B32).
/// Static slabs `>= 2 MiB` are backed by 2 MiB-granularity CUDA VMM huge pages (`ST-PTX-001`)!
pub enum Mc5DenseWeight {
    Fp8 {
        w8: WeightBuf<u8>,
        sc: CudaSlice<f32>,
        n: usize,
        k: usize,
        ntiles: usize,
    },
    Bf12 {
        w12: WeightBuf<u8>,
        esc_off: CudaSlice<i32>,
        esc_kv: CudaSlice<u64>,
        eb: u32,
        n: usize,
        k: usize,
        ntiles: usize,
    },
    Bf16 {
        w16: WeightBuf<u16>,
        n: usize,
        k: usize,
        ntiles: usize,
    },
    Nvfp4 {
        w4: WeightBuf<u8>,
        gs: CudaSlice<f32>,
        n: usize,
        k: usize,
        ntiles: usize,
    },
}

impl Mc5DenseWeight {
    pub fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::Fp8 { n, k, ntiles, .. }
            | Self::Bf12 { n, k, ntiles, .. }
            | Self::Bf16 { n, k, ntiles, .. }
            | Self::Nvfp4 { n, k, ntiles, .. } => (*n, *k, *ntiles),
        }
    }

    /// Base device pointer and byte length (clamped to `<= 2 MiB` for K22 RDMA-wait L2 prefetch).
    pub fn prefetch_span(&self) -> (u64, u32) {
        const MAX_PF: usize = 2 << 20;
        match self {
            Self::Fp8 { w8, .. } => (w8.device_ptr_u64(), w8.len().min(MAX_PF) as u32),
            Self::Bf12 { w12, .. } => (w12.device_ptr_u64(), w12.len().min(MAX_PF) as u32),
            Self::Bf16 { w16, .. } => (w16.device_ptr_u64(), (w16.len() * 2).min(MAX_PF) as u32),
            Self::Nvfp4 { w4, .. } => (w4.device_ptr_u64(), w4.len().min(MAX_PF) as u32),
        }
    }

    pub fn from_bf16_target(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bits: &[u16],
        n: usize,
        k: usize,
        dt: MiniCpm5DenseDtype,
    ) -> Result<Self> {
        match dt {
            MiniCpm5DenseDtype::Fp8 => {
                let (w8, sc, ntiles) = quantize_fp8_b32(bits, n, k);
                Ok(Self::Fp8 {
                    w8: WeightBuf::upload(dev, arena, &w8)?,
                    sc: dev.htod_copy(sc)?,
                    n, k, ntiles,
                })
            }
            MiniCpm5DenseDtype::Bf12 => {
                let p = crate::bf12::b32_pack_bf12(bits, n, k);
                let esc_kv = if p.esc_kv.is_empty() { vec![0u64] } else { p.esc_kv };
                Ok(Self::Bf12 {
                    w12: WeightBuf::upload(dev, arena, &p.buf)?,
                    esc_off: dev.htod_copy(p.esc_off)?,
                    esc_kv: dev.htod_copy(esc_kv)?,
                    eb: p.e_base,
                    n, k, ntiles: p.ntiles,
                })
            }
            MiniCpm5DenseDtype::Bf16 => {
                let (w16, ntiles) = b32_pack_bf16(bits, n, k);
                Ok(Self::Bf16 {
                    w16: WeightBuf::upload(dev, arena, &w16)?,
                    n, k, ntiles,
                })
            }
        }
    }

    pub fn from_bf16_head(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bits: &[u16],
        n: usize,
        k: usize,
        dt: MiniCpm5HeadDtype,
    ) -> Result<Self> {
        match dt {
            MiniCpm5HeadDtype::Bf16 => Self::from_bf16_target(dev, arena, bits, n, k, MiniCpm5DenseDtype::Bf16),
            MiniCpm5HeadDtype::Bf12 => Self::from_bf16_target(dev, arena, bits, n, k, MiniCpm5DenseDtype::Bf12),
        }
    }

    pub fn from_bf16_draft(
        dev: &Arc<CudaDevice>,
        arena: Option<&Arc<VmmArena>>,
        bits: &[u16],
        n: usize,
        k: usize,
        dt: MiniCpm5DraftDtype,
    ) -> Result<Self> {
        match dt {
            MiniCpm5DraftDtype::Nvfp4 => {
                let (w4, gs, ntiles) = quantize_nvfp4_b32(bits, n, k, 16);
                Ok(Self::Nvfp4 {
                    w4: WeightBuf::upload(dev, arena, &w4)?,
                    gs: dev.htod_copy(gs)?,
                    n, k, ntiles,
                })
            }
            MiniCpm5DraftDtype::Bf12 => Self::from_bf16_target(dev, arena, bits, n, k, MiniCpm5DenseDtype::Bf12),
            MiniCpm5DraftDtype::Bf16 => Self::from_bf16_target(dev, arena, bits, n, k, MiniCpm5DenseDtype::Bf16),
        }
    }
}

pub struct Mc5Tfq5LayerDev {
    pub gt_w: WeightBuf<u32>,
    pub gt_sc: CudaSlice<u16>,
    pub gt_su: CudaSlice<u16>,
    pub gt_sv: CudaSlice<u16>,
    pub up_w: WeightBuf<u32>,
    pub up_sc: CudaSlice<u16>,
    pub up_su: CudaSlice<u16>,
    pub up_sv: CudaSlice<u16>,
    pub dn_w: WeightBuf<u32>,
    pub dn_sc: CudaSlice<u16>,
    pub dn_su: CudaSlice<u16>,
    pub dn_sv: CudaSlice<u16>,
    pub gt_w_stride: u64,
    pub up_w_stride: u64,
    pub dn_w_stride: u64,
    pub gt_rx2: i32,
    pub up_rx2: i32,
    pub dn_rx2: i32,
    pub moe_ni_local: usize,
}

pub struct Mc5Bf16MoeLayerDev {
    pub gt_w: WeightBuf<u16>,
    pub up_w: WeightBuf<u16>,
    pub dn_w: WeightBuf<u16>,
    pub moe_ni_local: usize,
}

pub enum Mc5LayerMlpDev {
    Dense {
        gate_up: Mc5DenseWeight, // fused [2 * l0_in, H]
        down: Mc5DenseWeight,    // [H, l0_in]
    },
    Moe {
        router_w_f32: CudaSlice<f32>,    // [E, H]
        router_bias_f32: CudaSlice<f32>, // [E]
        shared_gu: Mc5DenseWeight,       // fused [2 * sh_in, H]
        shared_down: Mc5DenseWeight,     // [H, sh_in]
        experts_tfq5: Option<Mc5Tfq5LayerDev>,
        experts_bf16: Option<Mc5Bf16MoeLayerDev>,
    },
}

pub struct Mc5TargetLayerDev {
    pub in_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub wqkv: Mc5DenseWeight, // fused [(2*q_hn + 2*kv_hn)*128, H]
    pub wo: Mc5DenseWeight,   // [H, q_hn * 128]
    pub mlp: Mc5LayerMlpDev,
}

pub struct MiniCpm5ModelDev {
    pub cfg: MiniCpm5Config,
    pub rank: MiniCpm5Rank,
    pub pack_kind: MiniCpm5PackKind,
    pub pw_lut_fp16: Option<CudaSlice<u16>>,
    pub pw_lut_e4m3: Option<CudaSlice<u8>>,
    pub inv_freq: CudaSlice<f32>,
    pub q_to_kvh: CudaSlice<i32>,
    pub embed_tokens: WeightBuf<u16>, // [V, H] BF16 (2 MiB VMM huge pages!)
    pub norm: CudaSlice<u16>,         // [H] BF16
    pub lm_head: Mc5DenseWeight,      // [vn, H]
    pub lm_head_local_bf16: Vec<u16>, // cleared after optional draft head build
    pub layers: Vec<Mc5TargetLayerDev>,
}

fn slice_cols_bf16(mat: &[u16], rows: usize, cols: usize, c0: usize, cn: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows * cn);
    for r in 0..rows {
        out.extend_from_slice(&mat[r * cols + c0..r * cols + c0 + cn]);
    }
    out
}

impl MiniCpm5ModelDev {
    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        cfg: &MiniCpm5Config,
        rank: &MiniCpm5Rank,
        opts: &MiniCpm5Options,
    ) -> Result<Self> {
        let pack_kind = cfg.pack_kind(dir);
        let idx = MiniCpm5Index::open(dir)?;
        let vmm = VmmArena::new(dev).ok();
        let arena = vmm.as_ref();
        let (pw_lut_fp16, pw_lut_e4m3) = if pack_kind == MiniCpm5PackKind::AsymTfq5 {
            let pw = PwV5Tables::load(&dir.join("pw_v5_tables.bin"))?;
            (Some(dev.htod_copy(pw.lut_fp16)?), Some(dev.htod_copy(pw.lut_e4m3)?))
        } else {
            (None, None)
        };

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let q_mult = if cfg.use_gated_attention { 2 } else { 1 };
        let (embed_raw, _) = idx.read_bf16("model.embed_tokens.weight")?;
        let (norm_raw, _) = idx.read_bf16("model.norm.weight")?;

        // Check if checkpoint is already pre-sliced (`ShardFormat::MiniCpm5` on peer node)
        let lm_entry = idx.entry("lm_head.weight")?;
        let pre_sliced = rank.world > 1 && lm_entry.shape[0] == rank.vn;

        let lm_raw = if pre_sliced {
            idx.read_bf16("lm_head.weight")?.0
        } else {
            idx.read_bf16_rows("lm_head.weight", rank.v0, rank.vn)?
        };
        let lm_head = Mc5DenseWeight::from_bf16_head(dev, arena, &lm_raw, rank.vn, h, opts.head_dtype)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let in_norm = dev.htod_copy(idx.read_bf16(&format!("{p}.input_layernorm.weight"))?.0)?;
            let post_norm = dev.htod_copy(idx.read_bf16(&format!("{p}.post_attention_layernorm.weight"))?.0)?;

            // QKV fused: [q_local | k_local | v_local]
            let q_rows = rank.q_hn * q_mult * hd;
            let kv_rows = rank.kv_hn * hd;
            let q_b = if pre_sliced {
                idx.read_bf16(&format!("{p}.self_attn.q_proj.weight"))?.0
            } else {
                idx.read_bf16_rows(&format!("{p}.self_attn.q_proj.weight"), rank.q_h0 * q_mult * hd, q_rows)?
            };
            let k_b = if pre_sliced {
                idx.read_bf16(&format!("{p}.self_attn.k_proj.weight"))?.0
            } else {
                idx.read_bf16_rows(&format!("{p}.self_attn.k_proj.weight"), rank.kv_h0 * hd, kv_rows)?
            };
            let v_b = if pre_sliced {
                idx.read_bf16(&format!("{p}.self_attn.v_proj.weight"))?.0
            } else {
                idx.read_bf16_rows(&format!("{p}.self_attn.v_proj.weight"), rank.kv_h0 * hd, kv_rows)?
            };
            let mut qkv_b = Vec::with_capacity((q_rows + 2 * kv_rows) * h);
            qkv_b.extend_from_slice(&q_b);
            qkv_b.extend_from_slice(&k_b);
            qkv_b.extend_from_slice(&v_b);
            let wqkv = Mc5DenseWeight::from_bf16_target(dev, arena, &qkv_b, q_rows + 2 * kv_rows, h, opts.dense_dtype)?;

            // O_proj column-sliced
            let (o_full, o_sh) = idx.read_bf16(&format!("{p}.self_attn.o_proj.weight"))?;
            let o_b = if o_sh[1] == rank.q_hn * hd {
                o_full
            } else {
                slice_cols_bf16(&o_full, h, o_sh[1], rank.q_h0 * hd, rank.q_hn * hd)
            };
            let wo = Mc5DenseWeight::from_bf16_target(dev, arena, &o_b, h, rank.q_hn * hd, opts.dense_dtype)?;

            let mlp = if !cfg.is_moe_layer(l) {
                let g_b = if pre_sliced {
                    idx.read_bf16(&format!("{p}.mlp.gate_proj.weight"))?.0
                } else {
                    idx.read_bf16_rows(&format!("{p}.mlp.gate_proj.weight"), rank.l0_i0, rank.l0_in)?
                };
                let u_b = if pre_sliced {
                    idx.read_bf16(&format!("{p}.mlp.up_proj.weight"))?.0
                } else {
                    idx.read_bf16_rows(&format!("{p}.mlp.up_proj.weight"), rank.l0_i0, rank.l0_in)?
                };
                let mut gu_b = Vec::with_capacity(2 * rank.l0_in * h);
                gu_b.extend_from_slice(&g_b);
                gu_b.extend_from_slice(&u_b);
                let gate_up = Mc5DenseWeight::from_bf16_target(dev, arena, &gu_b, 2 * rank.l0_in, h, opts.dense_dtype)?;

                let (d_full, d_sh) = idx.read_bf16(&format!("{p}.mlp.down_proj.weight"))?;
                let d_b = if d_sh[1] == rank.l0_in {
                    d_full
                } else {
                    slice_cols_bf16(&d_full, h, d_sh[1], rank.l0_i0, rank.l0_in)
                };
                let down = Mc5DenseWeight::from_bf16_target(dev, arena, &d_b, h, rank.l0_in, opts.dense_dtype)?;
                Mc5LayerMlpDev::Dense { gate_up, down }
            } else {
                let (rw_b, _) = idx.read_bf16(&format!("{p}.mlp.gate.weight"))?;
                let rw_f32: Vec<f32> = rw_b.iter().map(|&b| bf16_to_f32(b)).collect();
                let (rb_f32, _) = idx.read_f32(&format!("{p}.mlp.gate.e_score_correction_bias"))?;

                let sg = if pre_sliced {
                    idx.read_bf16(&format!("{p}.mlp.shared_experts.gate_proj.weight"))?.0
                } else {
                    idx.read_bf16_rows(&format!("{p}.mlp.shared_experts.gate_proj.weight"), rank.sh_i0, rank.sh_in)?
                };
                let su = if pre_sliced {
                    idx.read_bf16(&format!("{p}.mlp.shared_experts.up_proj.weight"))?.0
                } else {
                    idx.read_bf16_rows(&format!("{p}.mlp.shared_experts.up_proj.weight"), rank.sh_i0, rank.sh_in)?
                };
                let mut sgu = Vec::with_capacity(2 * rank.sh_in * h);
                sgu.extend_from_slice(&sg);
                sgu.extend_from_slice(&su);
                let shared_gu = Mc5DenseWeight::from_bf16_target(dev, arena, &sgu, 2 * rank.sh_in, h, opts.dense_dtype)?;

                let (sd_full, sd_sh) = idx.read_bf16(&format!("{p}.mlp.shared_experts.down_proj.weight"))?;
                let sd_b = if sd_sh[1] == rank.sh_in {
                    sd_full
                } else {
                    slice_cols_bf16(&sd_full, h, sd_sh[1], rank.sh_i0, rank.sh_in)
                };
                let shared_down = Mc5DenseWeight::from_bf16_target(dev, arena, &sd_b, h, rank.sh_in, opts.dense_dtype)?;

                let (experts_tfq5, experts_bf16) = match pack_kind {
                    MiniCpm5PackKind::AsymTfq5 => {
                        let rdr = Tfp5LayerReader::open(&dir.join(format!("moe_L{l:02}.tffp5")))?;
                        let pk = rdr.load_layer_packed(
                            rank.e_lo, rank.e_hi, rank.moe_ni_blk_lo, rank.moe_ni_blk_hi, true,
                        )?;
                        (
                            Some(Mc5Tfq5LayerDev {
                                gt_w: WeightBuf::upload(dev, arena, &pk.gt_w)?,
                                gt_sc: dev.htod_copy(pk.gt_sc)?,
                                gt_su: dev.htod_copy(pk.gt_su)?,
                                gt_sv: dev.htod_copy(pk.gt_sv)?,
                                up_w: WeightBuf::upload(dev, arena, &pk.up_w)?,
                                up_sc: dev.htod_copy(pk.up_sc)?,
                                up_su: dev.htod_copy(pk.up_su)?,
                                up_sv: dev.htod_copy(pk.up_sv)?,
                                dn_w: WeightBuf::upload(dev, arena, &pk.dn_w)?,
                                dn_sc: dev.htod_copy(pk.dn_sc)?,
                                dn_su: dev.htod_copy(pk.dn_su)?,
                                dn_sv: dev.htod_copy(pk.dn_sv)?,
                                gt_w_stride: pk.gt_w_stride,
                                up_w_stride: pk.up_w_stride,
                                dn_w_stride: pk.dn_w_stride,
                                gt_rx2: pk.gt_rx2 as i32,
                                up_rx2: pk.up_rx2 as i32,
                                dn_rx2: pk.dn_rx2 as i32,
                                moe_ni_local: pk.moe_ni_local,
                            }),
                            None,
                        )
                    }
                    MiniCpm5PackKind::RawBf16 => {
                        let ni_off = rank.moe_ni_blk_lo * 128;
                        let ni_loc = rank.moe_ni_local();
                        let mut g_all = Vec::new();
                        let mut u_all = Vec::new();
                        let mut d_all = Vec::new();
                        for e in rank.e_lo..rank.e_hi {
                            let gb = idx.read_bf16_rows(&format!("{p}.mlp.experts.{e}.gate_proj.weight"), ni_off, ni_loc)?;
                            let ub = idx.read_bf16_rows(&format!("{p}.mlp.experts.{e}.up_proj.weight"), ni_off, ni_loc)?;
                            let (df, ds) = idx.read_bf16(&format!("{p}.mlp.experts.{e}.down_proj.weight"))?;
                            let db = slice_cols_bf16(&df, h, ds[1], ni_off, ni_loc);
                            g_all.extend_from_slice(&b32_pack_bf16(&gb, ni_loc, h).0);
                            u_all.extend_from_slice(&b32_pack_bf16(&ub, ni_loc, h).0);
                            d_all.extend_from_slice(&b32_pack_bf16(&db, h, ni_loc).0);
                        }
                        (
                            None,
                            Some(Mc5Bf16MoeLayerDev {
                                gt_w: WeightBuf::upload(dev, arena, &g_all)?,
                                up_w: WeightBuf::upload(dev, arena, &u_all)?,
                                dn_w: WeightBuf::upload(dev, arena, &d_all)?,
                                moe_ni_local: ni_loc,
                            }),
                        )
                    }
                };
                Mc5LayerMlpDev::Moe {
                    router_w_f32: dev.htod_copy(rw_f32)?,
                    router_bias_f32: dev.htod_copy(rb_f32)?,
                    shared_gu,
                    shared_down,
                    experts_tfq5,
                    experts_bf16,
                }
            };
            layers.push(Mc5TargetLayerDev { in_norm, post_norm, wqkv, wo, mlp });
        }

        let inv_freq = dev.htod_copy(cfg.rope_inv_freq())?;
        let q_to_kvh = dev.htod_copy(rank.q_to_kvh.clone())?;
        let embed_tokens = WeightBuf::upload(dev, arena, &embed_raw)?;
        if let Some(a) = arena {
            let (used, alloc) = a.stats_bytes();
            if used > 0 {
                crate::reprintln!(
                    "[minicpm5-vmm] 2 MiB huge-page weight arena: {:.2} GiB used / {:.2} GiB mapped",
                    used as f64 / (1u64 << 30) as f64,
                    alloc as f64 / (1u64 << 30) as f64
                );
            }
        }
        Ok(Self {
            cfg: cfg.clone(),
            rank: rank.clone(),
            pack_kind,
            pw_lut_fp16,
            pw_lut_e4m3,
            inv_freq,
            q_to_kvh,
            embed_tokens,
            norm: dev.htod_copy(norm_raw)?,
            lm_head,
            lm_head_local_bf16: lm_raw,
            layers,
        })
    }

    pub fn embed_ptr(&self) -> u64 {
        self.embed_tokens.device_ptr_u64()
    }
}

pub struct Mc5DwarpLayerDev {
    pub in_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub wkv_ctx: Mc5DenseWeight, // fused [2 * kv_hn * 128, H] for fast context KV projection
    pub wqkv: Mc5DenseWeight,    // fused [(q_hn + 2*kv_hn) * 128, H]
    pub wo: Mc5DenseWeight,      // [H, q_hn * 128]
    pub gate_up: Mc5DenseWeight, // [2 * inter_n, H]
    pub down: Mc5DenseWeight,    // [H, inter_n]
}

pub struct MiniCpm5DwarpDev {
    pub cfg: MiniCpm5DwarpConfig,
    pub rank: MiniCpm5DwarpRank,
    pub inv_freq: CudaSlice<f32>,
    pub q_to_kvh: CudaSlice<i32>,
    pub fc: Mc5DenseWeight,           // [H, 5 * H]
    pub hidden_norm: CudaSlice<u16>,
    pub norm: CudaSlice<u16>,
    pub draft_lm_head: Mc5DenseWeight, // [vn, H] in NVFP4 / BF12 / BF16!
    pub markov_w1: WeightBuf<u16>,    // [V, R] (2 MiB VMM huge pages!)
    pub markov_w2: WeightBuf<u16>,    // [V, R] (2 MiB VMM huge pages!)
    pub conf_w_h: CudaSlice<u16>,     // [H]
    pub conf_w_m: CudaSlice<u16>,     // [R]
    pub conf_b: f32,
    pub slot_pos_embed: CudaSlice<u16>, // [16, H]
    pub edit_gate: CudaSlice<u16>,      // [H]
    pub edit_proj: Mc5DenseWeight,      // [H, H]
    pub commit_embed: CudaSlice<u16>,   // [H]
    pub samp_fc1_w: CudaSlice<u16>,
    pub samp_fc1_b: CudaSlice<u16>,
    pub samp_fc2_w: CudaSlice<u16>,
    pub samp_fc2_b: CudaSlice<u16>,
    pub samp_to_h_w: CudaSlice<u16>,
    pub delta_down_w: CudaSlice<u16>,   // [R, H]
    pub pair_gate_w: CudaSlice<u16>,    // [H]
    pub pair_gate_b: f32,
    pub layers: Vec<Mc5DwarpLayerDev>,
}

impl MiniCpm5DwarpDev {
    pub fn load(
        dev: &Arc<CudaDevice>,
        dir: &Path,
        rank: &MiniCpm5DwarpRank,
        target_lm_head_local_bf16: &[u16],
        draft_dtype: MiniCpm5DraftDtype,
        draft_head_dtype: MiniCpm5DraftDtype,
    ) -> Result<Self> {
        let cfg = MiniCpm5DwarpConfig::from_dir(dir)?;
        let idx = MiniCpm5Index::open(dir)?;
        let vmm = VmmArena::new(dev).ok();
        let arena = vmm.as_ref();
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let r = cfg.markov_rank;
        let sd = cfg.samp_dim;
        ensure!(target_lm_head_local_bf16.len() == rank.vn * h, "draft_lm_head slice mismatch");

        let req = |name: &str| -> Result<Vec<u16>> { Ok(idx.read_bf16(name)?.0) };
        let opt = |name: &str, len: usize| -> Result<Vec<u16>> {
            if idx.entries.contains_key(name) { Ok(idx.read_bf16(name)?.0) } else { Ok(vec![0u16; len]) }
        };

        let fc = Mc5DenseWeight::from_bf16_draft(dev, arena, &req("fc.weight")?, h, 5 * h, draft_dtype)?;
        let draft_lm_head = Mc5DenseWeight::from_bf16_draft(dev, arena, target_lm_head_local_bf16, rank.vn, h, draft_head_dtype)?;
        let edit_proj = Mc5DenseWeight::from_bf16_draft(dev, arena, &opt("edit_proj.weight", h * h)?, h, h, draft_dtype)?;

        let conf_w_all = req("confidence_head.proj.weight")?;
        ensure!(conf_w_all.len() == h + r, "confidence_head.proj.weight len {} != {}", conf_w_all.len(), h + r);
        let conf_b = bf16_to_f32(req("confidence_head.proj.bias")?[0]);
        let pair_gate_b = bf16_to_f32(opt("pair_gate.bias", 1)?[0]);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let in_norm = dev.htod_copy(req(&format!("{p}.input_layernorm.weight"))?)?;
            let post_norm = dev.htod_copy(req(&format!("{p}.post_attention_layernorm.weight"))?)?;
            let q_norm = dev.htod_copy(req(&format!("{p}.self_attn.q_norm.weight"))?)?;
            let k_norm = dev.htod_copy(req(&format!("{p}.self_attn.k_norm.weight"))?)?;

            let q_b = idx.read_bf16_rows(&format!("{p}.self_attn.q_proj.weight"), rank.q_h0 * hd, rank.q_hn * hd)?;
            let k_b = idx.read_bf16_rows(&format!("{p}.self_attn.k_proj.weight"), rank.kv_h0 * hd, rank.kv_hn * hd)?;
            let v_b = idx.read_bf16_rows(&format!("{p}.self_attn.v_proj.weight"), rank.kv_h0 * hd, rank.kv_hn * hd)?;
            let mut kv_b = Vec::with_capacity(2 * rank.kv_hn * hd * h);
            kv_b.extend_from_slice(&k_b);
            kv_b.extend_from_slice(&v_b);
            let wkv_ctx = Mc5DenseWeight::from_bf16_draft(dev, arena, &kv_b, 2 * rank.kv_hn * hd, h, draft_dtype)?;
            let mut qkv_b = Vec::with_capacity((rank.q_hn + 2 * rank.kv_hn) * hd * h);
            qkv_b.extend_from_slice(&q_b);
            qkv_b.extend_from_slice(&k_b);
            qkv_b.extend_from_slice(&v_b);
            let wqkv = Mc5DenseWeight::from_bf16_draft(dev, arena, &qkv_b, (rank.q_hn + 2 * rank.kv_hn) * hd, h, draft_dtype)?;

            let (o_full, o_sh) = idx.read_bf16(&format!("{p}.self_attn.o_proj.weight"))?;
            let o_b = slice_cols_bf16(&o_full, h, o_sh[1], rank.q_h0 * hd, rank.q_hn * hd);
            let wo = Mc5DenseWeight::from_bf16_draft(dev, arena, &o_b, h, rank.q_hn * hd, draft_dtype)?;

            let g_b = idx.read_bf16_rows(&format!("{p}.mlp.gate_proj.weight"), rank.inter0, rank.inter_n)?;
            let u_b = idx.read_bf16_rows(&format!("{p}.mlp.up_proj.weight"), rank.inter0, rank.inter_n)?;
            let mut gu_b = Vec::with_capacity(2 * rank.inter_n * h);
            gu_b.extend_from_slice(&g_b);
            gu_b.extend_from_slice(&u_b);
            let gate_up = Mc5DenseWeight::from_bf16_draft(dev, arena, &gu_b, 2 * rank.inter_n, h, draft_dtype)?;

            let (d_full, d_sh) = idx.read_bf16(&format!("{p}.mlp.down_proj.weight"))?;
            let d_b = slice_cols_bf16(&d_full, h, d_sh[1], rank.inter0, rank.inter_n);
            let down = Mc5DenseWeight::from_bf16_draft(dev, arena, &d_b, h, rank.inter_n, draft_dtype)?;
            layers.push(Mc5DwarpLayerDev {
                in_norm, post_norm, q_norm, k_norm, wkv_ctx, wqkv, wo, gate_up, down,
            });
        }

        let markov_w1 = WeightBuf::upload(dev, arena, &req("markov_head.markov_w1.weight")?)?;
        let markov_w2 = WeightBuf::upload(dev, arena, &req("markov_head.markov_w2.weight")?)?;
        Ok(Self {
            inv_freq: dev.htod_copy(cfg.rope_inv_freq())?,
            q_to_kvh: dev.htod_copy(rank.q_to_kvh.clone())?,
            cfg,
            rank: rank.clone(),
            fc,
            hidden_norm: dev.htod_copy(req("hidden_norm.weight")?)?,
            norm: dev.htod_copy(req("norm.weight")?)?,
            draft_lm_head,
            markov_w1,
            markov_w2,
            conf_w_h: dev.htod_copy(conf_w_all[..h].to_vec())?,
            conf_w_m: dev.htod_copy(conf_w_all[h..h + r].to_vec())?,
            conf_b,
            slot_pos_embed: dev.htod_copy(opt("slot_pos_embed", 16 * h)?)?,
            edit_gate: dev.htod_copy(opt("edit_gate", h)?)?,
            edit_proj,
            commit_embed: dev.htod_copy(opt("commit_embed", h)?)?,
            samp_fc1_w: dev.htod_copy(opt("samp_fc1.weight", sd * 4)?)?,
            samp_fc1_b: dev.htod_copy(opt("samp_fc1.bias", sd)?)?,
            samp_fc2_w: dev.htod_copy(opt("samp_fc2.weight", sd * sd)?)?,
            samp_fc2_b: dev.htod_copy(opt("samp_fc2.bias", sd)?)?,
            samp_to_h_w: dev.htod_copy(opt("samp_to_h.weight", h * sd)?)?,
            delta_down_w: dev.htod_copy(opt("delta_down.weight", r * h)?)?,
            pair_gate_w: dev.htod_copy(opt("pair_gate.weight", h)?)?,
            pair_gate_b,
            layers,
        })
    }
}
