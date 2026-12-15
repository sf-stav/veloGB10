//! Milestone 5 (Item #9): `SEED` Shallow Prefill Emitters (`--seed-prefill auto|on|off`).
//!
//! When an optional `<model-dir>/seed_emitters.safetensors` sidecar (trained by
//! `tools/train_seed_emitters.py`) is present alongside the model weights, `SEED` runs full
//! transformer layers `0..=cut_layer` (default `cut_layer = 24`) on all `n` prompt tokens,
//! projects the cut-layer mixed hidden directly into deep-layer (`(cut_layer + 1)..L`) FullAttention
//! `(K, V, qsa_k)` and LinearAttention `(qkv_preconv, b, a)` for the bulk prefix `0..(n - frontier)`
//! (skipping all deep MoE + HC + attention/o_proj FLOPs — up to 37.5% of prefill compute!), and
//! executes exact full-precision deep layers `L(cut+1)..L` on the final `frontier` (`16`) tokens so
//! next-token logits, local attention, and frontier state remain full-precision.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use cudarc::driver::{CudaDevice, DevicePtr};
use half::bf16;

use super::*;

pub const SEED_DEFAULT_CUT_LAYER: usize = 24;
pub const SEED_DEFAULT_FRONTIER: usize = 16;

/// CLI mode for `--seed-prefill auto|on|off`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SeedPrefillMode {
    Off,
    Auto,
    On,
}

impl SeedPrefillMode {
    pub fn from_cli() -> Self {
        match crate::opts::var(crate::opt!("seed-prefill")).ok().as_deref() {
            Some(v) if v.eq_ignore_ascii_case("off") || v == "0" || v.eq_ignore_ascii_case("false") => Self::Off,
            Some(v) if v.eq_ignore_ascii_case("on") || v == "1" || v.eq_ignore_ascii_case("true") => Self::On,
            _ => Self::Auto,
        }
    }
}

/// Per-deep-layer BF16 linear emitter weights (already head-sharded to this TP rank at load).
pub(crate) enum SeedLayerEmitter {
    FullAttn {
        k_emit: W,            // [eff_nkv * hd, h]
        v_emit: W,            // [eff_nkv * hd, h]
        qsa_k_emit: Option<W>, // [indexer_head_dim, h]
    },
    LinearAttn {
        qkv_emit: W, // [eff_conv_dim, h]
        b_emit: W,   // [eff_lin_nh, h]
        a_emit: W,   // [eff_lin_nh, h]
    },
}

/// Loaded bank of `SEED` deep-layer prefill emitters (`layers[li]` is `Some` for `li > cut_layer`).
pub(crate) struct SeedEmitterBank {
    pub cut_layer: usize,
    pub frontier_tokens: usize,
    pub layers: Vec<Option<SeedLayerEmitter>>,
}

#[derive(serde::Deserialize)]
struct SeedMetaJson {
    #[serde(default = "default_cut")]
    cut_layer: usize,
    #[serde(default = "default_frontier")]
    frontier_tokens: usize,
}
fn default_cut() -> usize { SEED_DEFAULT_CUT_LAYER }
fn default_frontier() -> usize { SEED_DEFAULT_FRONTIER }

fn slice_bf16_rows(raw: &[u8], cols: usize, row0: usize, row_cnt: usize) -> Vec<bf16> {
    let start = row0 * cols * 2;
    let end = (row0 + row_cnt) * cols * 2;
    raw[start..end]
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn slice_gdn_qkv_rows(
    raw: &[u8],
    h: usize,
    full_nkh: usize,
    full_nvh: usize,
    kd: usize,
    vd: usize,
    rank: usize,
    world: usize,
) -> Vec<bf16> {
    if world <= 1 {
        return slice_bf16_rows(raw, h, 0, 2 * full_nkh * kd + full_nvh * vd);
    }
    let k_per = (full_nkh / world) * kd;
    let v_per = (full_nvh / world) * vd;
    let full_key = full_nkh * kd;
    let mut out = Vec::with_capacity((2 * k_per + v_per) * h);
    // Q band [rank*k_per .. (rank+1)*k_per)
    out.extend_from_slice(&slice_bf16_rows(raw, h, rank * k_per, k_per));
    // K band [full_key + rank*k_per ..)
    out.extend_from_slice(&slice_bf16_rows(raw, h, full_key + rank * k_per, k_per));
    // V band [2*full_key + rank*v_per ..)
    out.extend_from_slice(&slice_bf16_rows(raw, h, 2 * full_key + rank * v_per, v_per));
    out
}

impl SeedEmitterBank {
    /// Discover and load optional `<model_dir>/seed_emitters.safetensors` (+ optional `seed_emitters.json`).
    /// Returns `Ok(None)` silently when the sidecar file does not exist or `--seed-prefill off`.
    pub fn try_load(
        dev: &Arc<CudaDevice>,
        cfg: &Config,
        model_dir: &Path,
        rank: usize,
        world: usize,
    ) -> Result<Option<Self>> {
        if SeedPrefillMode::from_cli() == SeedPrefillMode::Off {
            return Ok(None);
        }
        let st_path = model_dir.join("seed_emitters.safetensors");
        if !st_path.is_file() {
            return Ok(None);
        }
        let meta: SeedMetaJson = std::fs::read_to_string(model_dir.join("seed_emitters.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(SeedMetaJson {
                cut_layer: SEED_DEFAULT_CUT_LAYER,
                frontier_tokens: SEED_DEFAULT_FRONTIER,
            });
        let n_layers = cfg.layer_types.len();
        anyhow::ensure!(
            meta.cut_layer + 1 < n_layers,
            "seed_emitters: cut_layer {} >= num_layers - 1 ({})",
            meta.cut_layer,
            n_layers.saturating_sub(1)
        );
        let st_path_str = st_path.to_string_lossy().to_string();
        let hdr = crate::exl3::shard_header(&st_path_str)?;
        let reader = crate::exl3::ShardReader::with_window(
            &model_dir.to_string_lossy(),
            crate::exl3::PREFETCH_WINDOW_UMA,
        );
        let read_bf16 = |name: &str, exp_shape: [usize; 2]| -> Result<Vec<u8>> {
            let e = hdr
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("{name}: missing in {}", st_path.display()))?;
            anyhow::ensure!(
                e.dtype == "BF16" && e.shape.as_slice() == exp_shape,
                "{name}: expected BF16 {:?}, got {} {:?}",
                exp_shape,
                e.dtype,
                e.shape
            );
            reader.read_bytes_at(&st_path_str, e.offset as u64, e.n_bytes, name)
        };

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let full_nkv = cfg.num_kv_heads;
        let (kv0, eff_nkv) = if world > 1 && full_nkv % world == 0 {
            let loc = full_nkv / world;
            (rank * loc, loc)
        } else {
            (0, full_nkv)
        };
        let full_nkh = cfg.lin_num_k_heads;
        let full_nvh = cfg.lin_num_v_heads;
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let full_conv = 2 * full_nkh * kd + full_nvh * vd;
        let (gdn_h0, eff_lin_nh, gdn_sharded) = if world > 1 && full_nkh % world == 0 && full_nvh % world == 0 {
            let loc = full_nvh / world;
            (rank * loc, loc, true)
        } else {
            (0, full_nvh, false)
        };

        let mut layers: Vec<Option<SeedLayerEmitter>> = (0..n_layers).map(|_| None).collect();
        let mut total_bytes = 0usize;

        for li in (meta.cut_layer + 1)..n_layers {
            match cfg.layer_types[li] {
                LayerType::FullAttention => {
                    let kn = format!("seed.L{li}.k_emit.weight");
                    let vn = format!("seed.L{li}.v_emit.weight");
                    let kv_raw = read_bf16(&kn, [full_nkv * hd, h])?;
                    let vv_raw = read_bf16(&vn, [full_nkv * hd, h])?;
                    let k_rows = slice_bf16_rows(&kv_raw, h, kv0 * hd, eff_nkv * hd);
                    let v_rows = slice_bf16_rows(&vv_raw, h, kv0 * hd, eff_nkv * hd);
                    total_bytes += (k_rows.len() + v_rows.len()) * 2;
                    let qsa_name = format!("seed.L{li}.qsa_k_emit.weight");
                    let qsa_k_emit = if let Some(qe) = hdr.get(&qsa_name) {
                        if qe.dtype == "BF16" && qe.shape.as_slice() == [cfg.indexer_head_dim, h] {
                            let q_raw = reader.read_bytes_at(
                                &st_path_str,
                                qe.offset as u64,
                                qe.n_bytes,
                                &qsa_name,
                            )?;
                            let q_rows = slice_bf16_rows(&q_raw, h, 0, cfg.indexer_head_dim);
                            total_bytes += q_rows.len() * 2;
                            Some(W::Bf16(dev.htod_sync_copy(&q_rows)?))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    layers[li] = Some(SeedLayerEmitter::FullAttn {
                        k_emit: W::Bf16(dev.htod_sync_copy(&k_rows)?),
                        v_emit: W::Bf16(dev.htod_sync_copy(&v_rows)?),
                        qsa_k_emit,
                    });
                }
                LayerType::LinearAttention => {
                    let qn = format!("seed.L{li}.qkv_emit.weight");
                    let bn = format!("seed.L{li}.b_emit.weight");
                    let an = format!("seed.L{li}.a_emit.weight");
                    let q_raw = read_bf16(&qn, [full_conv, h])?;
                    let b_raw = read_bf16(&bn, [full_nvh, h])?;
                    let a_raw = read_bf16(&an, [full_nvh, h])?;
                    let qkv_rows = if gdn_sharded {
                        slice_gdn_qkv_rows(&q_raw, h, full_nkh, full_nvh, kd, vd, rank, world)
                    } else {
                        slice_bf16_rows(&q_raw, h, 0, full_conv)
                    };
                    let b_rows = slice_bf16_rows(&b_raw, h, gdn_h0, eff_lin_nh);
                    let a_rows = slice_bf16_rows(&a_raw, h, gdn_h0, eff_lin_nh);
                    total_bytes += (qkv_rows.len() + b_rows.len() + a_rows.len()) * 2;
                    layers[li] = Some(SeedLayerEmitter::LinearAttn {
                        qkv_emit: W::Bf16(dev.htod_sync_copy(&qkv_rows)?),
                        b_emit: W::Bf16(dev.htod_sync_copy(&b_rows)?),
                        a_emit: W::Bf16(dev.htod_sync_copy(&a_rows)?),
                    });
                }
            }
        }
        reader.evict_all();
        dev.synchronize()?;
        eprintln!(
            "[seed-prefill] loaded {} (L0..={} full -> L{}..{} emitted, frontier={}, {:.1} MiB on rank {})",
            st_path.display(),
            meta.cut_layer,
            meta.cut_layer + 1,
            n_layers,
            meta.frontier_tokens,
            total_bytes as f64 / (1024.0 * 1024.0),
            rank
        );
        Ok(Some(Self {
            cut_layer: meta.cut_layer,
            frontier_tokens: meta.frontier_tokens.max(1),
            layers,
        }))
    }
}

impl GpuModel {
    /// True when `SEED` shallow prefill emitters should engage for this `prefill_batch_range` call.
    pub(crate) fn seed_prefill_should_engage(&self, n: usize, lo: usize, hi: usize) -> Option<(usize, usize)> {
        let bank = self.seed_emitters.as_ref()?;
        if lo != 0 || hi != self.layers.len() || xchain_active() {
            return None;
        }
        let mode = SeedPrefillMode::from_cli();
        let min_n = match mode {
            SeedPrefillMode::Off => return None,
            SeedPrefillMode::Auto => {
                // In `auto` mode, skip when DWarp/DSpark prompt-prime needs deep tap hiddens (L27..35).
                if self.df2_prime.is_some() || self.dspark_prime.is_some() || self.dflash_tap.is_some() {
                    return None;
                }
                512usize
            }
            SeedPrefillMode::On => 64usize,
        };
        if n < min_n || n <= bank.frontier_tokens {
            return None;
        }
        Some((bank.cut_layer, bank.frontier_tokens))
    }

    /// Emit deep-layer (`(cut_layer + 1)..layers.len()`) KV/QSA/GDN state for the bulk prefix
    /// `[pos_start .. pos_start + n_bulk)` directly from the cut-layer mixed hidden `h_cut` (`[h, n_bulk]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seed_emit_deep_bulk(
        &self,
        pool: &mut Pool,
        h_cut: &B,
        state: &mut BatchGpuState,
        slot: usize,
        kv_stride: usize,
        pos_start: usize,
        n_bulk: usize,
        cos: &S,
        sin: &S,
    ) {
        let Some(bank) = self.seed_emitters.as_ref() else { return; };
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nkv = self.eff_num_kv_heads();
        let hd = cfg.head_dim;
        let rdim = cfg.rotary_dim;
        let lin_nh = self.eff_lin_v_heads();
        let kd = cfg.lin_k_dim;
        let vd = cfg.lin_v_dim;
        let conv_dim = self.eff_conv_dim();
        let ck = cfg.conv_kernel;
        let np = self.pf8_pad(n_bulk);
        let stride_pack = ((conv_dim as u32) << 15) | (lin_nh as u32);
        let n_nkh = (n_bulk as i32 & 0xFFFFFF) | ((self.eff_lin_k_heads() as i32 & 0xFF) << 24);
        let (nchunk, smem) = gdn_launch(kd, vd);
        let use_tc = Self::gdn_chunk2_prefill_on() && n_bulk >= 64 && kd == 128 && vd == 128
            && self.gdn_chunk_tc_raw_fn.is_some();

        for li in (bank.cut_layer + 1)..self.layers.len() {
            let Some(emitter) = bank.layers[li].as_ref() else { continue; };
            let layer = &self.layers[li];
            match emitter {
                SeedLayerEmitter::FullAttn { k_emit, v_emit, qsa_k_emit } => {
                    let fa = layer.fa.as_ref().unwrap();
                    let mut k = pool.get_bf16(nkv * hd * np);
                    let mut v = pool.get_bf16(nkv * hd * np);
                    self.gemm_act(k_emit, h_cut, &mut k, h, nkv * hd, n_bulk);
                    self.gemm_act(v_emit, h_cut, &mut v, h, nkv * hd, n_bulk);
                    blaunch!(self, "rmsnorm_rope_b", ((n_bulk * nkv) as u32, 1, 1), (hd as u32, 1, 1), (hd * 4) as u32,
                        (d(&k), d(&fa.k_norm), d(cos), d(sin), nkv as i32, hd as i32, rdim as i32,
                         n_bulk as i32, fbits(cfg.rms_eps), 0i32, (nkv * hd) as i32));

                    let (kc_ptr, vc_ptr) = if self.kv_sealkv {
                        state.kv_ptrs(li)
                    } else {
                        let k_off = (slot * nkv * kv_stride * self.kv_k_elems_per_pos() * 2) as u64;
                        let v_off = (slot * nkv * kv_stride * self.kv_v_elems_per_pos() * 2) as u64;
                        (
                            *state.k_cache[li].as_ref().unwrap().device_ptr() + k_off,
                            *state.v_cache[li].as_ref().unwrap().device_ptr() + v_off,
                        )
                    };
                    if self.kv_sealkv {
                        let nsub = hd / 128;
                        let mut sealkv_cur_end = state.sealkv_seal_end_host[slot];
                        for off in (0..n_bulk).step_by(1024) {
                            let sub_n = (n_bulk - off).min(1024);
                            let sub_ps = pos_start + off;
                            let kp = d(&k) + (off * nkv * hd * 2) as u64;
                            let vp = d(&v) + (off * nkv * hd * 2) as u64;
                            blaunch!(self, "write_kv_prefill_sealkv_b", ((sub_n * nkv * nsub) as u32, 1, 1), (32, 1, 1), 0,
                                (kc_ptr, kp, vp, slot as i32, nkv as i32, hd as i32, sub_n as i32, sub_ps as i32));
                            let next_end = sealkv_target_end(sub_ps + sub_n);
                            if next_end > sealkv_cur_end {
                                let first_blk = (sealkv_cur_end - SEALKV_SINK_CAP) / SEALKV_BLK_TOKENS;
                                let num_new = (next_end - sealkv_cur_end) / SEALKV_BLK_TOKENS;
                                self.sealkv_seal_layer_range(kc_ptr, slot, first_blk, num_new);
                                sealkv_cur_end = next_end;
                            }
                        }
                    } else if self.kv_tq {
                        blaunch!(self, "write_kv_prefill_tq", ((n_bulk * nkv) as u32, 1, 1), (128, 1, 1),
                            if self.kv_tq_b3 { TQ_ENCODE_SMEM_BYTES_B3 } else { TQ_ENCODE_SMEM_BYTES },
                            (kc_ptr, vc_ptr, d(&k), d(&v), d(&self.tq_tables), kv_stride as i32, nkv as i32, n_bulk as i32, pos_start as i32));
                    } else if self.kv_k8v8 {
                        blaunch!(self, "write_kv_prefill_k8v8", grid(n_bulk * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n_bulk as i32, pos_start as i32));
                    } else if self.kv_nvfp4 {
                        blaunch!(self, "write_kv_prefill_nvfp4", grid(n_bulk * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n_bulk as i32, pos_start as i32));
                    } else if self.kv_k8v4 {
                        blaunch!(self, "write_kv_prefill_k8v4", grid(n_bulk * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n_bulk as i32, pos_start as i32));
                    } else if self.kv_quant {
                        blaunch!(self, "write_kv_prefill_q4", grid(n_bulk * nkv * (hd / 16)), (256, 1, 1), 0,
                            (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n_bulk as i32, pos_start as i32));
                    } else {
                        blaunch!(self, "write_kv_prefill", grid(n_bulk * nkv * hd), (256, 1, 1), 0,
                            (kc_ptr, vc_ptr, d(&k), d(&v), kv_stride as i32, nkv as i32, hd as i32, n_bulk as i32, pos_start as i32));
                    }
                    if let (Some(qe), Some(qk_buf)) = (qsa_k_emit, state.qsa_keys.get(li).and_then(|o| o.as_ref())) {
                        let hdx = cfg.indexer_head_dim;
                        let mut qk_em = pool.get_bf16(hdx * np);
                        self.gemm_act(qe, h_cut, &mut qk_em, h, hdx, n_bulk);
                        if self.kv_nvfp4 {
                            // FP8 raw keys: convert on write (slot base + pos_start chain).
                            let dst = *qk_buf.device_ptr() as u64 + (slot * kv_stride * hdx) as u64;
                            blaunch!(self, "qsa_key_write_fp8_b", grid(n_bulk * hdx), (256, 1, 1), 0,
                                (dst, d(&qk_em), 0u64, 0u64, kv_stride as i32, pos_start as i32, hdx as i32, 0i32, hdx as i32, n_bulk as i32));
                        } else {
                            let dst = *qk_buf.device_ptr() as u64 + ((slot * kv_stride + pos_start) * hdx * 2) as u64;
                            unsafe {
                                cudarc::driver::result::memcpy_dtod_async(dst, d(&qk_em), n_bulk * hdx * 2, self.stream.stream)
                                    .expect("seed qsa_k dtod");
                            }
                        }
                        pool.release_bf16(qk_em, hdx * np);
                    }
                    pool.release_bf16(k, nkv * hd * np);
                    pool.release_bf16(v, nkv * hd * np);
                }
                SeedLayerEmitter::LinearAttn { qkv_emit, b_emit, a_emit } => {
                    let la = layer.la.as_ref().unwrap();
                    let mut qkv = pool.get_bf16(conv_dim * np);
                    let mut b = pool.get_bf16(lin_nh * np);
                    let mut a = pool.get_bf16(lin_nh * np);
                    self.gemm_act(qkv_emit, h_cut, &mut qkv, h, conv_dim, n_bulk);
                    self.gemm_act(b_emit, h_cut, &mut b, h, lin_nh, n_bulk);
                    self.gemm_act(a_emit, h_cut, &mut a, h, lin_nh, n_bulk);
                    self.frontier_record_gdn(state, slot, li, pos_start, n_bulk, d(&qkv), conv_dim, d(&b), d(&a), lin_nh);

                    let conv_off = (slot * conv_dim * ck * 4) as u64;
                    let s_slot_b = self.gdn_s_slot_bytes(li);
                    let s_off = (slot * s_slot_b) as u64;
                    let conv_ptr = *state.conv_state[li].as_ref().unwrap().device_ptr() + conv_off;
                    let s_ptr = *state.s_state[li].as_ref().unwrap().device_ptr() + s_off;

                    let convo = pool.get_bf16(conv_dim * n_bulk);
                    blaunch!(self, "conv1d_prefill", grid(conv_dim * n_bulk), (256, 1, 1), 0,
                        (d(&convo), d(&qkv), conv_ptr, d(&la.conv1d),
                         conv_dim as i32, ck as i32, n_bulk as i32, 0u64, 0u64, 0u64, conv_dim as i32));
                    blaunch!(self, "conv1d_prefill_state", grid(conv_dim), (256, 1, 1), 0,
                        (conv_ptr, d(&qkv), conv_dim as i32, ck as i32, (n_bulk - 1) as i32, n_bulk as i32, 0u64, conv_dim as i32, 0u64));

                    let core = pool.get_bf16(lin_nh * vd * n_bulk);
                    let gdn_mode = self.gdn_layer_mode(li);
                    if use_tc {
                        let s_tmp = if gdn_mode != GdnStateMode::Fp32 {
                            let tmp = pool.get(lin_nh * kd * vd);
                            let unpack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                            blaunch!(self, "gdn_q8_unpack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), unpack_smem,
                                (d(&tmp), s_ptr, lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                            Some(tmp)
                        } else { None };
                        let s_work_ptr = s_tmp.as_ref().map(|t| *t.device_ptr()).unwrap_or(s_ptr);
                        let kds = kd + 4;
                        let qs = pool.get(n_bulk * lin_nh * kds);
                        let ks = pool.get(n_bulk * lin_nh * kds);
                        let vs = pool.get(n_bulk * lin_nh * vd);
                        let ps = pool.get(n_bulk * lin_nh * 2);
                        blaunch!(self, "gdn_prep_b", (n_bulk as u32, lin_nh as u32, 1), (kd as u32, 1, 1), (2 * kd * 4) as u32,
                            (d(&convo), d(&b), d(&a), stride_pack as i32, (kd as i32) | ((vd as i32) << 16),
                             d(&la.a_log), d(&la.dt_bias), n_nkh, d(&qs), d(&ks), d(&vs), d(&ps)));
                        let f = self.gdn_chunk_tc_raw_fn.unwrap();
                        let mut a_core = d(&core);
                        let mut a_st = s_work_ptr;
                        let mut a_qs = d(&qs);
                        let mut a_ks = d(&ks);
                        let mut a_vs = d(&vs);
                        let mut a_ps = d(&ps);
                        let mut a_kdvd = (kd as i32) | ((vd as i32) << 16);
                        let mut a_n = n_nkh;
                        let mut args: [*mut std::ffi::c_void; 8] = [
                            &mut a_core as *mut u64 as *mut _, &mut a_st as *mut u64 as *mut _,
                            &mut a_qs as *mut u64 as *mut _, &mut a_ks as *mut u64 as *mut _,
                            &mut a_vs as *mut u64 as *mut _, &mut a_ps as *mut u64 as *mut _,
                            &mut a_kdvd as *mut i32 as *mut _, &mut a_n as *mut i32 as *mut _,
                        ];
                        let mut cf = cudarc::driver::sys::CUlaunchConfig {
                            gridDimX: (lin_nh * (vd / 64)) as u32, gridDimY: 1, gridDimZ: 1,
                            blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                            sharedMemBytes: 83204,
                            hStream: self.stream.stream,
                            attrs: std::ptr::null_mut(), numAttrs: 0,
                        };
                        let r = unsafe { cudarc::driver::sys::cuLaunchKernelEx(&mut cf, f, args.as_mut_ptr(), std::ptr::null_mut()) };
                        assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "seed gdn_chunk_tc_b failed: {r:?}");
                        if let Some(tmp) = s_tmp {
                            let pack_smem = ((kd * 33 + kd + 32) * 4) as u32;
                            blaunch!(self, "gdn_q8_pack_slot_b", ((lin_nh * (vd / 32)) as u32, 1, 1), (kd as u32, 1, 1), pack_smem,
                                (s_ptr, d(&tmp), lin_nh as i32, kd as i32, vd as i32, gdn_mode.kernel_mode_id()));
                            pool.release(tmp, lin_nh * kd * vd);
                        }
                        pool.release(qs, n_bulk * lin_nh * kds);
                        pool.release(ks, n_bulk * lin_nh * kds);
                        pool.release(vs, n_bulk * lin_nh * vd);
                        pool.release(ps, n_bulk * lin_nh * 2);
                    } else {
                        let kname = match gdn_mode {
                            GdnStateMode::Fp32 => "delta_step_prefill",
                            GdnStateMode::Ruiz => "delta_step_prefill_ruiz",
                            GdnStateMode::Q8Ef => "delta_step_prefill_q8ef",
                        };
                        blaunch!(self, kname, ((lin_nh * nchunk) as u32, 1, 1), (kd as u32, 1, 1), smem,
                            (d(&core), d(&convo), s_ptr, d(&b), d(&a), stride_pack as i32,
                             (kd as i32) | ((vd as i32) << 16), d(&la.a_log), d(&la.dt_bias), n_nkh, 0u64, 0u64));
                    }
                    pool.release_bf16(core, lin_nh * vd * n_bulk);
                    pool.release_bf16(convo, conv_dim * n_bulk);
                    pool.release_bf16(qkv, conv_dim * np);
                    pool.release_bf16(b, lin_nh * np);
                    pool.release_bf16(a, lin_nh * np);
                }
            }
        }
        // Advance SealKV seal_end watermark for the emitted bulk range.
        if self.kv_sealkv {
            let target = sealkv_target_end(pos_start + n_bulk);
            if target > state.sealkv_seal_end_host[slot] {
                self.sealkv_set_seal_end(state, slot, target);
            }
        }
    }
}

#[cfg(test)]
mod seed_prefill_tests {
    use super::*;

    #[test]
    fn seed_emitter_sidecar_load_and_tp_shard_roundtrip() {
        use safetensors::tensor::{Dtype, TensorView};
        let dev = CudaDevice::new(0).expect("CUDA device");
        let tmp = std::env::temp_dir().join(format!("seed_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        let cfg_path = tmp.join("config.json");
        std::fs::write(&cfg_path, r#"{"model_type":"qwen4_exp","hidden_size":64,"head_dim":32,"num_key_value_heads":2,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"indexer_head_dim":16,"num_hidden_layers":4}"#).unwrap();
        let mut cfg = Config::from_config_json(cfg_path.to_str().unwrap()).unwrap();
        cfg.layer_types = vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ];
        // Cut after layer 1 -> emit layers 2 (GDN) and 3 (FA)
        std::fs::write(tmp.join("seed_emitters.json"), r#"{"cut_layer":1,"frontier_tokens":8}"#).unwrap();

        let mk = |n: usize, v: f32| -> Vec<u8> {
            (0..n).flat_map(|i| bf16::from_f32(v + (i % 7) as f32 * 0.01).to_le_bytes()).collect()
        };
        let full_conv = 2 * 2 * 16 + 4 * 16; // 128
        let qkv_b = mk(full_conv * 64, 0.1);
        let b_b = mk(4 * 64, 0.2);
        let a_b = mk(4 * 64, 0.3);
        let k_b = mk(2 * 32 * 64, 0.4);
        let v_b = mk(2 * 32 * 64, 0.5);
        let qsa_b = mk(16 * 64, 0.6);

        let tensors = vec![
            ("seed.L2.qkv_emit.weight", TensorView::new(Dtype::BF16, vec![full_conv, 64], &qkv_b).unwrap()),
            ("seed.L2.b_emit.weight", TensorView::new(Dtype::BF16, vec![4, 64], &b_b).unwrap()),
            ("seed.L2.a_emit.weight", TensorView::new(Dtype::BF16, vec![4, 64], &a_b).unwrap()),
            ("seed.L3.k_emit.weight", TensorView::new(Dtype::BF16, vec![64, 64], &k_b).unwrap()),
            ("seed.L3.v_emit.weight", TensorView::new(Dtype::BF16, vec![64, 64], &v_b).unwrap()),
            ("seed.L3.qsa_k_emit.weight", TensorView::new(Dtype::BF16, vec![16, 64], &qsa_b).unwrap()),
        ];
        let st_bytes = safetensors::serialize(tensors, None).unwrap();
        std::fs::write(tmp.join("seed_emitters.safetensors"), st_bytes).unwrap();

        // TP=1 load
        let b1 = SeedEmitterBank::try_load(&dev, &cfg, &tmp, 0, 1).unwrap().expect("loaded TP=1");
        assert_eq!(b1.cut_layer, 1);
        assert_eq!(b1.frontier_tokens, 8);
        assert!(b1.layers[0].is_none() && b1.layers[1].is_none());
        assert!(matches!(b1.layers[2], Some(SeedLayerEmitter::LinearAttn { .. })));
        assert!(matches!(b1.layers[3], Some(SeedLayerEmitter::FullAttn { qsa_k_emit: Some(_), .. })));

        // TP=2 rank=1 sharded load (halves KV heads + GDN heads cleanly!)
        let b2 = SeedEmitterBank::try_load(&dev, &cfg, &tmp, 1, 2).unwrap().expect("loaded TP=2 rank 1");
        match b2.layers[2].as_ref().unwrap() {
            SeedLayerEmitter::LinearAttn { qkv_emit: W::Bf16(q), b_emit: W::Bf16(b), a_emit: W::Bf16(a) } => {
                assert_eq!(q.len(), (full_conv / 2) * 64);
                assert_eq!(b.len(), 2 * 64);
                assert_eq!(a.len(), 2 * 64);
            }
            _ => panic!("expected sharded LinearAttn emitter"),
        }
        match b2.layers[3].as_ref().unwrap() {
            SeedLayerEmitter::FullAttn { k_emit: W::Bf16(k), v_emit: W::Bf16(v), qsa_k_emit: Some(W::Bf16(qk)) } => {
                assert_eq!(k.len(), 32 * 64);
                assert_eq!(v.len(), 32 * 64);
                assert_eq!(qk.len(), 16 * 64);
            }
            _ => panic!("expected sharded FullAttn emitter"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
        eprintln!("[seed-prefill test] sidecar load + TP=1/TP=2 head-sharding PASS!");
    }
}
