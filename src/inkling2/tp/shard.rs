//! The split of one TP rank (the design: PLAN/INKLING2_TP2_REPORT.md "Design"): what rank `r` of `W` holds, and the
//! host-side slicing of the pack's tensors at load.
//!
//! * attention: query heads [r*24/W, (r+1)*24/W), KV heads [r*8/W, ..) (group 3 kept on one rank): the fused projection
//!   rows of those heads (q, gate, r, sink, k, the dynamic-conv taps kd, v, vd), their q / r clip scales and k / v conv
//!   taps, and the matching wo columns (input width 24/W * 128); `rel_logits_proj` (per layer, not per head) replicated.
//! * MoE: every expert, an inner-width slice of whole 128-channel blocks (1,152 = 9 blocks: 5 / 4 at W = 2, 3 / 2 / 2 / 2
//!   at W = 4; the NVFP4 F128 fragments and the prefill down GEMM need K % 128, the MXFP8 blocks K % 32); router, norms,
//!   convs, AttnRes, MessageGates, embeddings replicated.
//! * LM head: vocabulary rows [v0, v0 + vn) (whole 128-row blocks except the last rank's tail).
//!
//! Two partial sums per layer visit cross the link: wo's output and the MoE combine's output, [m][2304] fp32 each.

use anyhow::{bail, ensure, Result};
use std::sync::atomic::{AtomicU8, Ordering};

pub const QH: usize = 24;
pub const KVH: usize = 8;
pub const HD: usize = 128;
pub const DREL: usize = 16;
/// MoE inner block (Drop 3 #3b: 64-channel granule, 1,152 = 18 blocks: exact 576/576 at TP2,
/// 320/320/256/256 at TP4, 192/192/128x6 at TP8 — cuts rank-0 straggler from 2.0x -> 1.5x at TP8).
pub const IBLK: usize = 64;

/// Wave 1 (C24): shard remainder placement policy (`--shard-balance light-head|uniform`).
/// `LightHead` (default): Rank 0 head NEVER takes an MoE or KV remainder block; KV remainders land on
/// ranks `1..1+rem_kv` and MoE remainders land on ranks `(world - rem_moe)..world` (anti-correlated at TP3/TP6!).
/// `Uniform`: legacy lower-ranks-first (`0..rem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardBalance { LightHead, Uniform }

/// 0 = LightHead (default), 1 = Uniform (legacy).
static SHARD_BALANCE: AtomicU8 = AtomicU8::new(0);
/// Optional bitmask of ranks designated to hold MoE remainder blocks (`--tp-heavy-ranks 1,3,6,7`; 0 = policy default).
static HEAVY_RANKS_MASK: AtomicU8 = AtomicU8::new(0);

pub fn shard_balance() -> ShardBalance {
    if SHARD_BALANCE.load(Ordering::Relaxed) == 1 { ShardBalance::Uniform } else { ShardBalance::LightHead }
}

pub fn heavy_ranks_mask() -> u8 { HEAVY_RANKS_MASK.load(Ordering::Relaxed) }

/// Parse `--shard-balance light-head|uniform` (default `light-head`) and optional `--tp-heavy-ranks <csv>`
/// (e.g. `1,3,6,7` for heterogeneous Spark+GX10 or calibrated clusters). Must be called BEFORE shard planning / load.
pub fn set_shard_balance_from_args(args: &[String]) -> Result<ShardBalance> {
    let raw = crate::arg_value(args, "--shard-balance");
    let bal = match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("light-head" | "light_head" | "calibrated") => ShardBalance::LightHead,
        Some("uniform" | "legacy") => ShardBalance::Uniform,
        Some(other) => bail!("--shard-balance {other}: expected light-head or uniform"),
    };
    SHARD_BALANCE.store(u8::from(bal == ShardBalance::Uniform), Ordering::Relaxed);
    let mut mask = 0u8;
    if let Some(csv) = crate::arg_value(args, "--tp-heavy-ranks") {
        for tok in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let r: usize = tok.parse().map_err(|_| anyhow::anyhow!("--tp-heavy-ranks: invalid rank '{tok}'"))?;
            ensure!(r < 8, "--tp-heavy-ranks: rank {r} out of range 0..7");
            mask |= 1u8 << r;
        }
    }
    HEAVY_RANKS_MASK.store(mask, Ordering::Relaxed);
    Ok(bal)
}

#[inline]
fn moe_has_rem(world: usize, rem: usize, r: usize, bal: ShardBalance, heavy_mask: u8) -> bool {
    if rem == 0 { return false; }
    if heavy_mask != 0 && (heavy_mask.count_ones() as usize) == rem && (heavy_mask as usize) < (1usize << world) {
        return (heavy_mask & (1u8 << r)) != 0;
    }
    match bal {
        ShardBalance::LightHead => r >= world - rem,
        ShardBalance::Uniform => r < rem,
    }
}

#[inline]
fn kv_has_rem(world: usize, rem_kv: usize, r: usize, bal: ShardBalance) -> bool {
    if rem_kv == 0 { return false; }
    match bal {
        // Rank 0 head stays light; KV remainders take ranks 1..1+rem_kv (disjoint from MoE remainders at world - rem_moe..world).
        ShardBalance::LightHead => r >= 1 && r <= rem_kv && r < world,
        ShardBalance::Uniform => r < rem_kv,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    /// query heads [h0, h0 + nq)
    pub h0: usize,
    pub nq: usize,
    /// KV heads [g0, g0 + nkv)
    pub g0: usize,
    pub nkv: usize,
    /// GQA group size (`nq / nkv`: 3 for Mini, 6 for Small)
    pub gqa: usize,
    /// MoE inner channels [c0, c1) (inner-TP for NVFP4/MXFP8; full `[0, inter)` for EP-sharded EXL3)
    pub c0: usize,
    pub c1: usize,
    /// Owned global expert range `[e0, e1)` (`0..n_experts` for inner-TP / TP1; `[r*E/W, (r+1)*E/W)` for EXL3 EP)
    pub e0: usize,
    pub e1: usize,
    /// vocabulary rows [v0, v0 + vn)
    pub v0: usize,
    pub vn: usize,
}

/// The inner-channel range of `rank` of `world` over `inner` channels, in whole `IBLK` (64) blocks.
/// Respects `--shard-balance` (`LightHead` default puts remainder blocks on non-head ranks `world - rem .. world`,
/// cutting head Rank-0 MoE compute -20% and head warm boot -12 GiB on Inkling-2-Small TP=8) and `--tp-heavy-ranks`.
pub fn inner_range(inner: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    inner_range_iblk(inner, world, rank, IBLK)
}

/// The inner-channel range of `rank` of `world` over `inner` channels, in whole `iblk`-channel blocks
/// (`iblk = 64` for NVFP4/MXFP8; `iblk = 128` for TFQ5 / VeloQ1 `128x128` Hadamard blocks).
pub fn inner_range_iblk(inner: usize, world: usize, rank: usize, iblk: usize) -> Result<(usize, usize)> {
    inner_range_with_iblk(inner, world, rank, iblk, shard_balance(), heavy_ranks_mask())
}

pub fn inner_range_with(inner: usize, world: usize, rank: usize, bal: ShardBalance, heavy_mask: u8) -> Result<(usize, usize)> {
    inner_range_with_iblk(inner, world, rank, IBLK, bal, heavy_mask)
}

pub fn inner_range_with_iblk(
    inner: usize,
    world: usize,
    rank: usize,
    iblk: usize,
    bal: ShardBalance,
    heavy_mask: u8,
) -> Result<(usize, usize)> {
    ensure!(iblk > 0 && inner % iblk == 0, "MoE inner {inner} is not a multiple of {iblk}");
    let nb = inner / iblk;
    ensure!(nb >= world, "MoE inner {inner}: {nb} blocks of {iblk} cannot split over {world} ranks");
    let (base, rem) = (nb / world, nb % world);
    let start: usize = (0..rank).map(|r| base + moe_has_rem(world, rem, r, bal, heavy_mask) as usize).sum();
    let n = base + moe_has_rem(world, rem, rank, bal, heavy_mask) as usize;
    Ok((start * iblk, (start + n) * iblk))
}

/// Contiguous expert-parallel range `[e0, e1)` of `rank` of `world` over `n_experts` (EXL3 Small: 384 divides evenly by 1/2/3/4/6/8).
pub fn expert_range(n_experts: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    ensure!(world >= 1 && rank < world && n_experts % world == 0,
            "inkling2 EP: {n_experts} experts do not divide evenly over world {world}");
    let per = n_experts / world;
    Ok((rank * per, (rank + 1) * per))
}

/// The vocabulary range of `rank` of `world` over `v` rows (whole 128-row blocks; the last rank takes the tail).
pub fn vocab_range(v: usize, world: usize, rank: usize) -> (usize, usize) {
    let per = v.div_ceil(world).div_ceil(128) * 128;
    let v0 = (rank * per).min(v);
    let v1 = ((rank + 1) * per).min(v);
    (v0, v1 - v0)
}

impl Rank {
    pub fn solo(inner: usize, vocab: usize) -> Rank {
        Rank { rank: 0, world: 1, h0: 0, nq: QH, g0: 0, nkv: KVH, gqa: QH / KVH, c0: 0, c1: inner, e0: 0, e1: 128, v0: 0, vn: vocab }
    }
    pub fn solo_for_cfg(cfg: &crate::inkling2::config::Inkling2Config) -> Rank {
        Rank {
            rank: 0, world: 1,
            h0: 0, nq: cfg.heads, g0: 0, nkv: cfg.kv_heads, gqa: cfg.gqa_group(),
            c0: 0, c1: cfg.inter, e0: 0, e1: cfg.n_experts,
            v0: 0, vn: cfg.unpadded_vocab,
        }
    }
    pub fn new(rank: usize, world: usize, inner: usize, vocab: usize) -> Result<Rank> {
        Self::with_geom(rank, world, QH, KVH, 128, inner, vocab, false)
    }
    pub fn for_cfg(rank: usize, world: usize, cfg: &crate::inkling2::config::Inkling2Config, ep_experts: bool) -> Result<Rank> {
        Self::with_geom_iblk(rank, world, cfg.heads, cfg.kv_heads, cfg.n_experts, cfg.inter, cfg.unpadded_vocab, ep_experts, IBLK)
    }
    pub fn for_pack(
        rank: usize,
        world: usize,
        cfg: &crate::inkling2::config::Inkling2Config,
        is_exl3: bool,
        is_tfq5: bool,
    ) -> Result<Rank> {
        let ep_experts = is_exl3 && !is_tfq5;
        let iblk = if is_tfq5 { 128 } else { IBLK };
        Self::with_geom_iblk(rank, world, cfg.heads, cfg.kv_heads, cfg.n_experts, cfg.inter, cfg.unpadded_vocab, ep_experts, iblk)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn with_geom(rank: usize, world: usize, qh: usize, kvh: usize, n_experts: usize, inner: usize, vocab: usize, ep_experts: bool) -> Result<Rank> {
        Self::with_geom_iblk(rank, world, qh, kvh, n_experts, inner, vocab, ep_experts, IBLK)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn with_geom_iblk(
        rank: usize,
        world: usize,
        qh: usize,
        kvh: usize,
        n_experts: usize,
        inner: usize,
        vocab: usize,
        ep_experts: bool,
        iblk: usize,
    ) -> Result<Rank> {
        ensure!(matches!(world, 1 | 2 | 3 | 4 | 6 | 8) && rank < world, "inkling2 TP: rank {rank} of world {world} (TP1 / TP2 / TP3 / TP4 / TP6 / TP8)");
        ensure!(qh % kvh == 0 && kvh == KVH, "inkling2 TP: unsupported attention geometry {qh}Q/{kvh}KV (expected 8 KV heads)");
        let gqa = qh / kvh;
        // Split by whole KV heads (GQA group kept intact on every rank: zero KV duplication and bit-exact per-head kernels):
        // LightHead (C24 default): Rank 0 head stays light (TP3 [2,3,3] KV, TP6 [1,2,2,1,1,1] KV), anti-correlated with MoE!
        // Uniform (legacy): TP3 [3,3,2] KV, TP6 [2,2,1,1,1,1] KV. TP2 [4,4], TP4 [2x4], TP8 [1x8].
        let bal = shard_balance();
        let (base_kv, rem_kv) = (kvh / world, kvh % world);
        let g0: usize = (0..rank).map(|r| base_kv + kv_has_rem(world, rem_kv, r, bal) as usize).sum();
        let nkv = base_kv + kv_has_rem(world, rem_kv, rank, bal) as usize;
        let (h0, nq) = (g0 * gqa, nkv * gqa);
        let (c0, c1, e0, e1) = if ep_experts {
            let (e0, e1) = expert_range(n_experts, world, rank)?;
            (0, inner, e0, e1)
        } else {
            let (c0, c1) = inner_range_iblk(inner, world, rank, iblk)?;
            (c0, c1, 0, n_experts)
        };
        let (v0, vn) = vocab_range(vocab, world, rank);
        Ok(Rank { rank, world, h0, nq, g0, nkv, gqa, c0, c1, e0, e1, v0, vn })
    }
    pub fn is_solo(&self) -> bool { self.world == 1 }
    /// K / V row width of this rank (cache rows, k / v conv rings).
    pub fn kvw(&self) -> usize { self.nkv * HD }
    pub fn inner(&self) -> usize { self.c1 - self.c0 }
    pub fn n_local_experts(&self) -> usize { self.e1 - self.e0 }
    pub fn describe(&self) -> String {
        format!("rank {}/{}: query heads {}..{} ({}, GQA-{}), KV heads {}..{} ({}), MoE experts {}..{} ({}) x inner {}..{} ({}), vocabulary rows {}..{}",
                self.rank, self.world, self.h0, self.h0 + self.nq, self.nq, self.gqa, self.g0, self.g0 + self.nkv, self.nkv,
                self.e0, self.e1, self.e1 - self.e0, self.c0, self.c1, self.c1 - self.c0, self.v0, self.v0 + self.vn)
    }
}

/// Rows [r0, r1) of a row-major `[rows][k]` matrix.
pub fn rows(v: &[f32], k: usize, r0: usize, r1: usize) -> Vec<f32> { v[r0 * k..r1 * k].to_vec() }

/// Columns [c0, c1) of a row-major `[n][k]` matrix.
pub fn cols(v: &[f32], k: usize, c0: usize, c1: usize) -> Vec<f32> {
    let n = v.len() / k;
    let mut o = Vec::with_capacity(n * (c1 - c0));
    for r in 0..n { o.extend_from_slice(&v[r * k + c0..r * k + c1]); }
    o
}

/// Byte columns [c0, c1) of a row-major `[n][row_bytes]` byte matrix.
pub fn byte_cols(v: &[u8], row_bytes: usize, c0: usize, c1: usize) -> Vec<u8> {
    let n = v.len() / row_bytes;
    let mut o = Vec::with_capacity(n * (c1 - c0));
    for r in 0..n { o.extend_from_slice(&v[r * row_bytes + c0..r * row_bytes + c1]); }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_split_whole_blocks() {
        assert_eq!(inner_range_with(1152, 1, 0, ShardBalance::LightHead, 0).unwrap(), (0, 1152));
        assert_eq!(inner_range_with(1152, 2, 0, ShardBalance::LightHead, 0).unwrap(), (0, 576));
        assert_eq!(inner_range_with(1152, 2, 1, ShardBalance::LightHead, 0).unwrap(), (576, 1152));
        // C24 LightHead (default): Rank 0 stays light; remainder blocks land on upper ranks
        let w4_lh: Vec<_> = (0..4).map(|r| inner_range_with(1152, 4, r, ShardBalance::LightHead, 0).unwrap()).collect();
        assert_eq!(w4_lh, vec![(0, 256), (256, 512), (512, 832), (832, 1152)]);
        let w8_lh: Vec<_> = (0..8).map(|r| inner_range_with(1152, 8, r, ShardBalance::LightHead, 0).unwrap()).collect();
        assert_eq!(w8_lh, vec![(0, 128), (128, 256), (256, 384), (384, 512), (512, 640), (640, 768), (768, 960), (960, 1152)]);
        // Inkling-2-Small (inter=2304, TP8): Rank 0..3 get 256-ch (light head!), Rank 4..7 get 320-ch
        let sm8_lh: Vec<_> = (0..8).map(|r| inner_range_with(2304, 8, r, ShardBalance::LightHead, 0).unwrap()).collect();
        assert_eq!(sm8_lh.iter().map(|(a, b)| b - a).collect::<Vec<_>>(), vec![256, 256, 256, 256, 320, 320, 320, 320]);
        // Calibrated heavy mask {1,3,6,7} = 0b11001010 -> exact 320-ch on fastest non-head ranks
        let sm8_cal: Vec<_> = (0..8).map(|r| inner_range_with(2304, 8, r, ShardBalance::LightHead, (1<<1)|(1<<3)|(1<<6)|(1<<7)).unwrap()).collect();
        assert_eq!(sm8_cal.iter().map(|(a, b)| b - a).collect::<Vec<_>>(), vec![256, 320, 256, 320, 256, 256, 320, 320]);
        assert_eq!(sm8_cal.last().unwrap().1, 2304);
        // Uniform (legacy) keeps lower-ranks-first
        let w4: Vec<_> = (0..4).map(|r| inner_range_with(1152, 4, r, ShardBalance::Uniform, 0).unwrap()).collect();
        assert_eq!(w4, vec![(0, 320), (320, 640), (640, 896), (896, 1152)]);
        for (a, b) in &w4 { assert_eq!((b - a) % 64, 0); }
        let w8: Vec<_> = (0..8).map(|r| inner_range_with(1152, 8, r, ShardBalance::Uniform, 0).unwrap()).collect();
        assert_eq!(w8, vec![(0, 192), (192, 384), (384, 512), (512, 640), (640, 768), (768, 896), (896, 1024), (1024, 1152)]);
        for (a, b) in &w8 { assert_eq!((b - a) % 64, 0); }
        let w3: Vec<_> = (0..3).map(|r| inner_range(1152, 3, r).unwrap()).collect();
        assert_eq!(w3, vec![(0, 384), (384, 768), (768, 1152)]);
        let w6: Vec<_> = (0..6).map(|r| inner_range(1152, 6, r).unwrap()).collect();
        assert_eq!(w6, vec![(0, 192), (192, 384), (384, 576), (576, 768), (768, 960), (960, 1152)]);
        let r3: Vec<_> = (0..3).map(|r| Rank::new(r, 3, 1152, 200_058).unwrap()).collect();
        assert_eq!(r3.iter().map(|x| (x.g0, x.nkv, x.h0, x.nq)).collect::<Vec<_>>(), vec![(0, 2, 0, 6), (2, 3, 6, 9), (5, 3, 15, 9)]);
        let r6: Vec<_> = (0..6).map(|r| Rank::new(r, 6, 1152, 200_058).unwrap()).collect();
        assert_eq!(r6.iter().map(|x| (x.g0, x.nkv, x.h0, x.nq)).collect::<Vec<_>>(), vec![(0, 1, 0, 3), (1, 2, 3, 6), (3, 2, 9, 6), (5, 1, 15, 3), (6, 1, 18, 3), (7, 1, 21, 3)]);
        assert!(inner_range(1100, 2, 0).is_err());
    }

    #[test]
    fn vocab_split_covers_once() {
        for w in [1usize, 2, 3, 4, 6, 8] {
            let mut next = 0;
            for r in 0..w {
                let (v0, n) = vocab_range(200058, w, r);
                assert_eq!(v0, next);
                if r + 1 < w { assert_eq!(n % 128, 0); }
                next = v0 + n;
            }
            assert_eq!(next, 200058);
        }
    }

    #[test]
    fn rank_geometry() {
        let r = Rank::new(1, 2, 1152, 200058).unwrap();
        assert_eq!((r.h0, r.nq, r.g0, r.nkv, r.kvw()), (12, 12, 4, 4, 512));
        // TP3 LightHead: whole-KV-head split [2,3,3] KV = [6,9,9] Q (light head!), exact [384,384,384] MoE.
        let r3_0 = Rank::new(0, 3, 1152, 200058).unwrap();
        let r3_1 = Rank::new(1, 3, 1152, 200058).unwrap();
        let r3_2 = Rank::new(2, 3, 1152, 200058).unwrap();
        assert_eq!((r3_0.h0, r3_0.nq, r3_0.g0, r3_0.nkv, r3_0.kvw(), r3_0.inner()), (0, 6, 0, 2, 256, 384));
        assert_eq!((r3_1.h0, r3_1.nq, r3_1.g0, r3_1.nkv, r3_1.kvw(), r3_1.inner()), (6, 9, 2, 3, 384, 384));
        assert_eq!((r3_2.h0, r3_2.nq, r3_2.g0, r3_2.nkv, r3_2.kvw(), r3_2.inner()), (15, 9, 5, 3, 384, 384));
        let r = Rank::new(0, 4, 1152, 200058).unwrap();
        assert_eq!((r.h0, r.nq, r.g0, r.nkv, r.kvw(), r.inner()), (0, 6, 0, 2, 256, 256));
        // TP6 LightHead: whole-KV-head split [1,2,2,1,1,1] KV = [3,6,6,3,3,3] Q, exact [192 x 6] MoE.
        let tp6: Vec<_> = (0..6).map(|rk| Rank::new(rk, 6, 1152, 200058).unwrap()).collect();
        assert_eq!(tp6.iter().map(|x| x.nkv).collect::<Vec<_>>(), vec![1, 2, 2, 1, 1, 1]);
        assert_eq!(tp6.iter().map(|x| x.nq).collect::<Vec<_>>(), vec![3, 6, 6, 3, 3, 3]);
        assert_eq!(tp6.iter().map(|x| x.inner()).collect::<Vec<_>>(), vec![192; 6]);
        let r = Rank::new(0, 8, 1152, 200058).unwrap();
        assert_eq!((r.h0, r.nq, r.g0, r.nkv, r.kvw(), r.inner()), (0, 3, 0, 1, 128, 128));
        assert!(Rank::new(0, 5, 1152, 200058).is_err());
        assert!(Rank::new(0, 7, 1152, 200058).is_err());
        assert_eq!(cols(&[1., 2., 3., 4., 5., 6.], 3, 1, 3), vec![2., 3., 5., 6.]);
        assert_eq!(byte_cols(&[1, 2, 3, 4], 2, 1, 2), vec![2, 4]);
    }

    #[test]
    fn inner_split_128_blocks_tfq5() {
        for bal in [ShardBalance::LightHead, ShardBalance::Uniform] {
            for w in [1usize, 2, 3, 4, 6, 8] {
                let ranges: Vec<(usize, usize)> = (0..w)
                    .map(|r| inner_range_with_iblk(2304, w, r, 128, bal, 0).unwrap())
                    .collect();
                let mut cur = 0usize;
                for &(c0, c1) in &ranges {
                    assert_eq!(c0, cur, "gap/overlap for w={w} bal={bal:?}");
                    assert_eq!(c0 % 128, 0);
                    assert_eq!((c1 - c0) % 128, 0);
                    assert!(c1 > c0);
                    cur = c1;
                }
                assert_eq!(cur, 2304, "incomplete coverage for w={w} bal={bal:?}");
                if matches!(w, 1 | 2 | 3 | 6) {
                    let widths: Vec<usize> = ranges.iter().map(|&(a, b)| b - a).collect();
                    assert!(widths.iter().all(|&x| x == 2304 / w), "w={w} expected exact balance, got {widths:?}");
                }
            }
        }
        // LightHead check for TP=4 and TP=8 on Inkling-2-Small (inter=2304 = 18 * 128):
        let w4: Vec<usize> = (0..4).map(|r| {
            let (a, b) = inner_range_with_iblk(2304, 4, r, 128, ShardBalance::LightHead, 0).unwrap();
            b - a
        }).collect();
        assert_eq!(w4, vec![512, 512, 640, 640]);
        let w8: Vec<usize> = (0..8).map(|r| {
            let (a, b) = inner_range_with_iblk(2304, 8, r, 128, ShardBalance::LightHead, 0).unwrap();
            b - a
        }).collect();
        assert_eq!(w8, vec![256, 256, 256, 256, 256, 256, 384, 384]);
        // Non-128-aligned inner must be rejected
        assert!(inner_range_iblk(2304 - 64, 2, 0, 128).is_err());
        // Rank::with_geom_iblk for Inkling-2-Small TFQ5 (48Q/8KV, 384E, 2304 inner)
        for w in [1usize, 2, 3, 4, 6, 8] {
            let rks: Vec<Rank> = (0..w)
                .map(|r| Rank::with_geom_iblk(r, w, 48, 8, 384, 2304, 200_058, false, 128).unwrap())
                .collect();
            for rk in &rks {
                assert_eq!((rk.e0, rk.e1), (0, 384));
                assert_eq!(rk.c0 % 128, 0);
                assert_eq!(rk.inner() % 128, 0);
            }
            assert_eq!(rks.last().unwrap().c1, 2304);
        }
    }
}
