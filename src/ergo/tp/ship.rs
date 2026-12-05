//! `ergo::tp::ship` — Per-rank pre-sliced shard planner (`ShardFormat::Ergo`) for Velo-Fabric
//! RoCEv2 shard shipping across `TP ∈ {2, 3, 4, 6, 8}`.
//!
//! Cuts 8-box distribution volume of `Amazon-FMR/Ergo` from `626 GB × 7 = 4.38 TB` down to
//! `~82 GB` per peer (7.6× less network + NVMe traffic!) by slicing every rank's exact owned
//! rows/columns (including strided 3D MXFP4 `up_proj` / `down_proj` inner slices for `InnerTp`,
//! or exact expert ranges for `Ep`) directly from the source safetensors byte offsets!

use super::shard::{EpMirrorPlan, ErgoRank, SUPPORTED_WORLDS};
use crate::ergo::config::{
    detect_ergo_pack_kind, is_ergo_dir, ErgoConfig, ErgoIndex, ErgoMoeLayout, ErgoPackKind,
    ErgoTensorEntry,
};
use crate::ergo::tfq5::{tfq5_layer_path, Tfq5LayerReader, TFQ5_BLOCK, TFQ5_TILES_PER_BLK};
use crate::shard_plan::{Piece, PlanFile, PlanSrc, RankPlan, ShardFormat, ShardInfo, PLAN_VERSION, SHARD_FILE};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Resolve the active Ergo shard-shipping deal (`"ergo-inner-tp"`, `"ergo-ep"`, or `"ergo-ep-c<N>"`)
/// from the registered CLI options so EP / Two-Chord Circulant EP runs ship the exact right shards!
pub fn deal_from_opts() -> String {
    let raw = crate::opts::get(crate::opt!("ergo-moe-layout")).unwrap_or_default();
    let layout = if raw.trim().is_empty() {
        ErgoMoeLayout::InnerTp
    } else {
        ErgoMoeLayout::parse(&raw).unwrap_or(ErgoMoeLayout::InnerTp)
    };
    let mir: usize = crate::opts::get(crate::opt!("ergo-ep-mirror"))
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    if layout == ErgoMoeLayout::Ep && mir > 0 {
        format!("ergo-ep-ch{mir}")
    } else {
        format!("ergo-{}", layout.as_str())
    }
}

/// Parse an Ergo shard-shipping deal string into `(ErgoMoeLayout, ep_mirror)`.
pub fn parse_deal(deal: &str) -> (ErgoMoeLayout, usize) {
    let d = deal.trim().to_ascii_lowercase();
    if let Some(rest) = d
        .strip_prefix("ergo-ep-ch")
        .or_else(|| d.strip_prefix("ergo-ep-c"))
        .or_else(|| d.strip_prefix("ergo-ep-r"))
        .or_else(|| d.strip_prefix("ergo-ep-m"))
    {
        let m = rest.parse::<usize>().unwrap_or(0);
        return (ErgoMoeLayout::Ep, m);
    }
    if d == "ep" || d == "ergo-ep" {
        return (ErgoMoeLayout::Ep, 0);
    }
    (ErgoMoeLayout::InnerTp, 0)
}

pub fn applies(dir: &Path, world: usize) -> bool {
    if world < 2 || !SUPPORTED_WORLDS.contains(&world) {
        return false;
    }
    if !is_ergo_dir(dir) {
        return false;
    }
    let Ok(cfg) = ErgoConfig::from_dir(dir) else { return false };
    ErgoRank::new(0, world, &cfg, ErgoMoeLayout::InnerTp).is_ok()
}

fn dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        "BF16" | "F16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => bail!("ergo ship: unsupported dtype {other}"),
    }
}

fn whole_piece(e: &ErgoTensorEntry, src: &Path) -> Piece {
    Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: e.shape.clone(),
        src: src.to_path_buf(),
        off: e.offset,
        len: e.n_bytes as u64,
        rows: 1,
        stride: 0,
    }
}

/// Contiguous outer-dim slice `[r0 .. r0 + rn)` of an N-D row-major tensor.
fn row_slice_piece(e: &ErgoTensorEntry, src: &Path, r0: usize, rn: usize) -> Result<Piece> {
    let eb = dtype_bytes(&e.dtype)?;
    ensure!(!e.shape.is_empty() && r0 + rn <= e.shape[0], "row_slice out of bounds for {}", e.name);
    let inner: usize = e.shape[1..].iter().product();
    let mut sh = e.shape.clone();
    sh[0] = rn;
    let byte_off = e.offset + (r0 * inner * eb) as u64;
    let byte_len = (rn * inner * eb) as u64;
    Ok(Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: sh,
        src: src.to_path_buf(),
        off: byte_off,
        len: byte_len,
        rows: 1,
        stride: 0,
    })
}

/// Strided column slice `[c0 .. c0 + cn)` along the LAST dim of a 2D `[R, C]` (or flattened `[R_outer, C]`) tensor.
fn col_slice_piece(e: &ErgoTensorEntry, src: &Path, c0: usize, cn: usize) -> Result<Piece> {
    let eb = dtype_bytes(&e.dtype)?;
    ensure!(e.shape.len() >= 2, "col_slice expects >=2D for {}", e.name);
    let last = *e.shape.last().unwrap();
    ensure!(c0 + cn <= last, "col_slice {c0}..+{cn} > {last} for {}", e.name);
    let outer: usize = e.shape[..e.shape.len() - 1].iter().product();
    let mut sh = e.shape.clone();
    *sh.last_mut().unwrap() = cn;
    Ok(Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: sh,
        src: src.to_path_buf(),
        off: e.offset + (c0 * eb) as u64,
        len: (outer * cn * eb) as u64,
        rows: outer as u64,
        stride: (last * eb) as u64,
    })
}

/// Strided middle-dim slice `[m0 .. m0 + mn)` along dim 1 of a 3D `[E, M, K]` tensor (e.g. `up_proj` Inner-TP).
fn mid_slice_3d_piece(e: &ErgoTensorEntry, src: &Path, m0: usize, mn: usize) -> Result<Piece> {
    let eb = dtype_bytes(&e.dtype)?;
    ensure!(e.shape.len() == 3, "mid_slice_3d expects 3D for {}", e.name);
    let (d0, d1, d2) = (e.shape[0], e.shape[1], e.shape[2]);
    ensure!(m0 + mn <= d1, "mid_slice_3d {m0}..+{mn} > {d1} for {}", e.name);
    Ok(Piece {
        name: e.name.clone(),
        dtype: e.dtype.clone(),
        shape: vec![d0, mn, d2],
        src: src.to_path_buf(),
        off: e.offset + (m0 * d2 * eb) as u64,
        len: (d0 * mn * d2 * eb) as u64,
        rows: d0 as u64,
        stride: (d1 * d2 * eb) as u64,
    })
}

/// Build the per-rank `RankPlan` for `Amazon-FMR/Ergo` (native MXFP4 OR TensorFold `TFQ5`,
/// `InnerTp`, `Ep`, or Buddy-Mirrored `EP`).
pub fn plan(dir: &Path, world: usize, rank_idx: usize, layout: ErgoMoeLayout) -> Result<RankPlan> {
    plan_with_mirror(dir, world, rank_idx, layout, 0)
}

/// Build the per-rank `RankPlan` with explicit `ep_mirror` count (used by `ShardFormat::Ergo`).
pub fn plan_with_mirror(
    dir: &Path,
    world: usize,
    rank_idx: usize,
    layout: ErgoMoeLayout,
    ep_mirror: usize,
) -> Result<RankPlan> {
    let cfg = ErgoConfig::from_dir(dir)?;
    let pack_kind = detect_ergo_pack_kind(dir, &cfg)?;
    let rk = ErgoRank::new_for_pack(rank_idx, world, &cfg, layout, pack_kind)?;
    let idx = ErgoIndex::open(dir)?;
    let ep_plan = if layout == ErgoMoeLayout::Ep {
        Some(EpMirrorPlan::build_from_index(&idx, &cfg, world, rank_idx, ep_mirror)?)
    } else {
        None
    };

    let mut segs: BTreeMap<String, Vec<Piece>> = BTreeMap::new();
    let mut pre_sliced: BTreeMap<String, String> = BTreeMap::new();

    for (name, entry) in &idx.entries {
        let src_path = dir.join(&entry.shard);
        if name == "output.weight" || name == "tok_embeddings.weight" {
            let p = row_slice_piece(entry, &src_path, rk.v0, rk.vn)?;
            segs.entry("seg/global.safetensors".into()).or_default().push(p);
            pre_sliced.insert(name.clone(), format!("rows:{}..{}", rk.v0, rk.v0 + rk.vn));
            continue;
        }
        if name == "norm.weight" {
            segs.entry("seg/global.safetensors".into()).or_default().push(whole_piece(entry, &src_path));
            continue;
        }
        if let Some(rest) = name.strip_prefix("layers.") {
            if let Some((l_str, sub)) = rest.split_once('.') {
                if let Ok(l) = l_str.parse::<usize>() {
                    let seg = format!("seg/L{l:02}.safetensors");
                    let mir_pair = ep_plan.as_ref().filter(|ep| ep.mir_n > 0);
                    let mir2_pair = ep_plan.as_ref().filter(|ep| ep.mir2_n > 0);
                    let mut extra_mirs: Vec<Piece> = Vec::new();
                    let mut push_ep_mirs = |entry: &ErgoTensorEntry| -> Result<()> {
                        if let Some(ep) = mir_pair {
                            let mut mp = row_slice_piece(entry, &src_path, ep.mir_e_first, ep.mir_n)?;
                            mp.name = format!("{name}_mir");
                            extra_mirs.push(mp);
                        }
                        if let Some(ep) = mir2_pair {
                            let mut mp2 = row_slice_piece(entry, &src_path, ep.mir2_e_first, ep.mir2_n)?;
                            mp2.name = format!("{name}_mir2");
                            extra_mirs.push(mp2);
                        }
                        Ok(())
                    };
                    let (piece, tag): (Piece, Option<String>) = match sub {
                        "attention.wo.weight" => {
                            let c0 = rk.q_h0 * rk.head_dim;
                            let cn = rk.q_dim();
                            (col_slice_piece(entry, &src_path, c0, cn)?, Some(format!("cols:{c0}..{}", c0 + cn)))
                        }
                        "feed_forward.up.weight" => {
                            (row_slice_piece(entry, &src_path, rk.dense_c0, rk.dense_cn)?,
                             Some(format!("rows:{}..{}", rk.dense_c0, rk.dense_c0 + rk.dense_cn)))
                        }
                        "feed_forward.down.weight" => {
                            (col_slice_piece(entry, &src_path, rk.dense_c0, rk.dense_cn)?,
                             Some(format!("cols:{}..{}", rk.dense_c0, rk.dense_c0 + rk.dense_cn)))
                        }
                        // shared_up_proj is stored [H, shared_inter] -> slice last dim!
                        "feed_forward.shared_up_proj" => {
                            (col_slice_piece(entry, &src_path, rk.shared_c0, rk.shared_cn)?,
                             Some(format!("cols:{}..{}", rk.shared_c0, rk.shared_c0 + rk.shared_cn)))
                        }
                        // shared_down_proj is stored [shared_inter, H] -> slice first dim!
                        "feed_forward.shared_down_proj" => {
                            (row_slice_piece(entry, &src_path, rk.shared_c0, rk.shared_cn)?,
                             Some(format!("rows:{}..{}", rk.shared_c0, rk.shared_c0 + rk.shared_cn)))
                        }
                        "feed_forward.up_proj" => match layout {
                            ErgoMoeLayout::InnerTp => (
                                mid_slice_3d_piece(entry, &src_path, rk.moe_i0, rk.moe_ns)?,
                                Some(format!("inner:{}..{}", rk.moe_i0, rk.moe_i0 + rk.moe_ns)),
                            ),
                            ErgoMoeLayout::Ep => {
                                push_ep_mirs(entry)?;
                                (
                                    row_slice_piece(entry, &src_path, rk.e_first, rk.n_local_experts)?,
                                    Some(format!("experts:{}..{}", rk.e_first, rk.e_first + rk.n_local_experts)),
                                )
                            }
                        },
                        "feed_forward.up_proj_scale" => match layout {
                            ErgoMoeLayout::InnerTp => (
                                mid_slice_3d_piece(entry, &src_path, rk.moe_i0, rk.moe_ns)?,
                                Some(format!("inner:{}..{}", rk.moe_i0, rk.moe_i0 + rk.moe_ns)),
                            ),
                            ErgoMoeLayout::Ep => {
                                push_ep_mirs(entry)?;
                                (
                                    row_slice_piece(entry, &src_path, rk.e_first, rk.n_local_experts)?,
                                    Some(format!("experts:{}..{}", rk.e_first, rk.e_first + rk.n_local_experts)),
                                )
                            }
                        },
                        "feed_forward.down_proj" => match layout {
                            ErgoMoeLayout::InnerTp => (
                                col_slice_piece(entry, &src_path, rk.moe_i0 / 2, rk.moe_ns / 2)?,
                                Some(format!("inner:{}..{}", rk.moe_i0, rk.moe_i0 + rk.moe_ns)),
                            ),
                            ErgoMoeLayout::Ep => {
                                push_ep_mirs(entry)?;
                                (
                                    row_slice_piece(entry, &src_path, rk.e_first, rk.n_local_experts)?,
                                    Some(format!("experts:{}..{}", rk.e_first, rk.e_first + rk.n_local_experts)),
                                )
                            }
                        },
                        "feed_forward.down_proj_scale" => match layout {
                            ErgoMoeLayout::InnerTp => (
                                col_slice_piece(entry, &src_path, rk.moe_i0 / 32, rk.moe_ns / 32)?,
                                Some(format!("inner:{}..{}", rk.moe_i0, rk.moe_i0 + rk.moe_ns)),
                            ),
                            ErgoMoeLayout::Ep => {
                                push_ep_mirs(entry)?;
                                (
                                    row_slice_piece(entry, &src_path, rk.e_first, rk.n_local_experts)?,
                                    Some(format!("experts:{}..{}", rk.e_first, rk.e_first + rk.n_local_experts)),
                                )
                            }
                        },
                        "feed_forward.expert_output_norm.scale" => match layout {
                            ErgoMoeLayout::InnerTp => (whole_piece(entry, &src_path), None),
                            ErgoMoeLayout::Ep => {
                                push_ep_mirs(entry)?;
                                (
                                    row_slice_piece(entry, &src_path, rk.e_first, rk.n_local_experts)?,
                                    Some(format!("experts:{}..{}", rk.e_first, rk.e_first + rk.n_local_experts)),
                                )
                            }
                        },
                        _ => (whole_piece(entry, &src_path), None),
                    };
                    if let Some(t) = tag {
                        pre_sliced.insert(name.clone(), t);
                    }
                    let list = segs.entry(seg).or_default();
                    list.push(piece);
                    list.extend(extra_mirs);
                    continue;
                }
            }
        }
        segs.entry("seg/global.safetensors".into()).or_default().push(whole_piece(entry, &src_path));
    }

    // Zero-extra-disk monotonic `.tffp5` segment pieces for TensorFold `TFQ5` packs!
    if pack_kind == ErgoPackKind::Tfq5 {
        let h = cfg.hidden_size;
        let full_i = cfg.moe_intermediate_size;
        let n_exp = cfg.num_experts;
        let nbc_up = h / TFQ5_BLOCK;
        let nbc_full = full_i / TFQ5_BLOCK;
        let nbr_dn = h / TFQ5_BLOCK;
        let n_sc_mat = nbc_full * nbc_up; // (I/128)*(H/128)
        let n_sc_exp = 2 * n_sc_mat;
        let su_sv_exp = 2 * (h + full_i);

        for l in cfg.num_dense_blocks..cfg.num_hidden_layers {
            let tffp5_src = tfq5_layer_path(dir, l);
            let reader = Tfq5LayerReader::open(&tffp5_src)?;
            reader.verify_matches_cfg(&cfg)?;
            let up_rate_x2 = reader.metas[0].rate_x2 as usize;
            let down_rate_x2 = reader.metas[1].rate_x2 as usize;
            let up_blk_words = TFQ5_TILES_PER_BLK * 4 * up_rate_x2;
            let dn_blk_words = TFQ5_TILES_PER_BLK * 4 * down_rate_x2;
            let up_w_mat = n_sc_mat * up_blk_words;
            let dn_w_mat = n_sc_mat * dn_blk_words;
            let w_exp = up_w_mat + dn_w_mat;
            let seg = format!("seg/L{l:02}.safetensors");
            let list = segs.entry(seg).or_default();
            let pfx = format!("layers.{l}.feed_forward");

            match layout {
                ErgoMoeLayout::Ep => {
                    let ep = ep_plan.as_ref().unwrap();
                    let mut ranges: Vec<(&'static str, usize, usize)> = vec![("", ep.e_first, ep.n_owned)];
                    if ep.mir_n > 0 {
                        ranges.push(("_mir", ep.mir_e_first, ep.mir_n));
                    }
                    if ep.mir2_n > 0 {
                        ranges.push(("_mir2", ep.mir2_e_first, ep.mir2_n));
                    }
                    ranges.sort_by_key(|&(_, e0, _)| e0);

                    // Section 0 (only when asymmetric up_rate_x2 != down_rate_x2, preserving exact hashes on uniform packs!):
                    // ship 256-byte metas[0..2] (`off_meta = 64 < off_scales`) so peers know exact `(up_rate_x2, down_rate_x2)`.
                    if up_rate_x2 != down_rate_x2 {
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_meta01"),
                            dtype: "U8".into(),
                            shape: vec![256],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_meta,
                            len: 256,
                            rows: 1,
                            stride: 0,
                        });
                    }

                    // Section 1: scales (strictly ascending)
                    for &(suf, e0, en) in &ranges {
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_scales{suf}"),
                            dtype: "U16".into(),
                            shape: vec![en, n_sc_exp],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_scales + (e0 * n_sc_exp * 2) as u64,
                            len: (en * n_sc_exp * 2) as u64,
                            rows: 1,
                            stride: 0,
                        });
                    }
                    // Section 2: su_sv (strictly ascending)
                    for &(suf, e0, en) in &ranges {
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_su_sv{suf}"),
                            dtype: "U16".into(),
                            shape: vec![en, su_sv_exp],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_su_sv + (e0 * su_sv_exp * 2) as u64,
                            len: (en * su_sv_exp * 2) as u64,
                            rows: 1,
                            stride: 0,
                        });
                    }
                    // Section 3: weights (strictly ascending)
                    for &(suf, e0, en) in &ranges {
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_weights{suf}"),
                            dtype: "U32".into(),
                            shape: vec![en, w_exp],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_weights + (e0 * w_exp * 4) as u64,
                            len: (en * w_exp * 4) as u64,
                            rows: 1,
                            stride: 0,
                        });
                    }
                    pre_sliced.insert(format!("{pfx}.tfq5_weights"), format!("ep:{}..+{}", ep.e_first, ep.n_owned));
                }
                ErgoMoeLayout::InnerTp => {
                    ensure!(rk.moe_i0 % TFQ5_BLOCK == 0 && rk.moe_ns % TFQ5_BLOCK == 0);
                    let br0 = rk.moe_i0 / TFQ5_BLOCK;
                    let nbr_sub = rk.moe_ns / TFQ5_BLOCK;

                    // Section 1 (`off_scales`): `tfq5_up_scales` + per-expert `tfq5_dn_scales_e{e:03}`
                    list.push(Piece {
                        name: format!("{pfx}.tfq5_up_scales"),
                        dtype: "U16".into(),
                        shape: vec![n_exp, nbr_sub, nbc_up],
                        src: tffp5_src.clone(),
                        off: reader.hdr.off_scales + (br0 * nbc_up * 2) as u64,
                        len: (n_exp * nbr_sub * nbc_up * 2) as u64,
                        rows: n_exp as u64,
                        stride: (n_sc_exp * 2) as u64,
                    });
                    for e in 0..n_exp {
                        let md = &reader.metas[2 * e + 1];
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_dn_scales_e{e:03}"),
                            dtype: "U16".into(),
                            shape: vec![nbr_dn, nbr_sub],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_scales + ((md.sc_off as usize + br0) * 2) as u64,
                            len: (nbr_dn * nbr_sub * 2) as u64,
                            rows: nbr_dn as u64,
                            stride: (nbc_full * 2) as u64,
                        });
                    }

                    // Section 2 (`off_su_sv`): all 4 strided `[E, ...]` vectors inside 12 MiB span
                    let su_sv_stride = (su_sv_exp * 2) as u64;
                    list.push(Piece {
                        name: format!("{pfx}.tfq5_up_su"),
                        dtype: "U16".into(),
                        shape: vec![n_exp, h],
                        src: tffp5_src.clone(),
                        off: reader.hdr.off_su_sv,
                        len: (n_exp * h * 2) as u64,
                        rows: n_exp as u64,
                        stride: su_sv_stride,
                    });
                    list.push(Piece {
                        name: format!("{pfx}.tfq5_up_sv"),
                        dtype: "U16".into(),
                        shape: vec![n_exp, rk.moe_ns],
                        src: tffp5_src.clone(),
                        off: reader.hdr.off_su_sv + ((h + rk.moe_i0) * 2) as u64,
                        len: (n_exp * rk.moe_ns * 2) as u64,
                        rows: n_exp as u64,
                        stride: su_sv_stride,
                    });
                    list.push(Piece {
                        name: format!("{pfx}.tfq5_dn_su"),
                        dtype: "U16".into(),
                        shape: vec![n_exp, rk.moe_ns],
                        src: tffp5_src.clone(),
                        off: reader.hdr.off_su_sv + ((h + full_i + rk.moe_i0) * 2) as u64,
                        len: (n_exp * rk.moe_ns * 2) as u64,
                        rows: n_exp as u64,
                        stride: su_sv_stride,
                    });
                    list.push(Piece {
                        name: format!("{pfx}.tfq5_dn_sv"),
                        dtype: "U16".into(),
                        shape: vec![n_exp, h],
                        src: tffp5_src.clone(),
                        off: reader.hdr.off_su_sv + ((h + 2 * full_i) * 2) as u64,
                        len: (n_exp * h * 2) as u64,
                        rows: n_exp as u64,
                        stride: su_sv_stride,
                    });

                    // Section 3 (`off_weights`): strictly ascending alternating (up_w, dn_w) per expert!
                    let up_sub_words = nbr_sub * nbc_up * up_blk_words;
                    let dn_row_words_full = nbc_full * dn_blk_words;
                    let dn_row_words_sub = nbr_sub * dn_blk_words;
                    for e in 0..n_exp {
                        let mu = &reader.metas[2 * e];
                        let md = &reader.metas[2 * e + 1];
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_up_w_e{e:03}"),
                            dtype: "U32".into(),
                            shape: vec![up_sub_words],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_weights
                                + (mu.word_off + (br0 * nbc_up * up_blk_words) as u64) * 4,
                            len: (up_sub_words * 4) as u64,
                            rows: 1,
                            stride: 0,
                        });
                        list.push(Piece {
                            name: format!("{pfx}.tfq5_dn_w_e{e:03}"),
                            dtype: "U32".into(),
                            shape: vec![nbr_dn, dn_row_words_sub],
                            src: tffp5_src.clone(),
                            off: reader.hdr.off_weights
                                + (md.word_off + (br0 * dn_blk_words) as u64) * 4,
                            len: (nbr_dn * dn_row_words_sub * 4) as u64,
                            rows: nbr_dn as u64,
                            stride: (dn_row_words_full * 4) as u64,
                        });
                    }
                    pre_sliced.insert(
                        format!("{pfx}.tfq5_inner"),
                        format!("inner:{}..{}", rk.moe_i0, rk.moe_i0 + rk.moe_ns),
                    );
                }
            }
        }
    }

    let mut files = Vec::new();
    let mut weight_map = BTreeMap::new();
    let mut total_bytes = 0u64;

    for (logical, pieces) in segs {
        for p in &pieces {
            weight_map.insert(p.name.clone(), logical.clone());
            total_bytes += p.len;
        }
        files.push(PlanFile { logical, src: PlanSrc::Segment(pieces) });
    }

    let index_json = serde_json::json!({
        "metadata": { "total_size": total_bytes },
        "weight_map": weight_map,
    });
    files.push(PlanFile {
        logical: "model.safetensors.index.json".into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&index_json)?),
    });

    for sidecar in [
        "config.json",
        "generation_config.json",
        "pw_v5_tables.bin",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ] {
        let sp = dir.join(sidecar);
        if sp.is_file() {
            files.push(PlanFile { logical: sidecar.into(), src: PlanSrc::Whole(sp) });
        }
    }

    let deal = if layout == ErgoMoeLayout::Ep && ep_mirror > 0 {
        format!("ergo-ep-c{ep_mirror}")
    } else {
        format!("ergo-{}", layout.as_str())
    };
    let presliced_vec: Vec<String> = pre_sliced.keys().cloned().collect();
    let info = ShardInfo {
        plan_version: PLAN_VERSION,
        format: ShardFormat::Ergo.name().into(),
        world,
        rank: rank_idx,
        deal: deal.clone(),
        source_model: dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "ergo".into()),
        presliced: presliced_vec.clone(),
    };
    files.push(PlanFile {
        logical: SHARD_FILE.into(),
        src: PlanSrc::Bytes(serde_json::to_vec_pretty(&info)?),
    });

    idx.evict_all();
    Ok(RankPlan {
        format: ShardFormat::Ergo,
        world,
        rank: rank_idx,
        deal,
        files,
        presliced: presliced_vec,
    })
}
