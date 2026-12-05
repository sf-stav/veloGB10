//! Per-rank tensor-parallel geometry for `FlintForCausalLM` across `TP = 1, 2, 3, 4, 6, 8`:
//!
//!   * **Attention (`32` Q heads, `4` KV heads, `gqa = 8`, `head_dim = 128`)**:
//!     - Q heads `[h0, h0 + nh)` split balanced (`[32]`, `[16, 16]`, `[11, 11, 10]`, `[8×4]`, `[6,6,5,5,5,5]`, `[4×8]`).
//!       Notice `nh * 128` is an exact multiple of `128` on EVERY world (`TP = 1..8`)!
//!     - KV heads `[kv0, kv0 + nkv)` = minimal contiguous range `[(h0 / 8) ..= ((h0 + nh - 1) / 8)]` covering
//!       the rank's Q heads, with `q_to_local_kvh[lh] = ((h0 + lh) / 8) - kv0`.
//!   * **Dense MLP (`L0..=1`, `intermediate_size = 6144 = 48 * 128`)**:
//!     - Inner channels `[d0, d1)` split in `128`-channel blocks (`6144, 3072, 2048, 1536, 1024, 768`).
//!   * **Shared Expert (`L2..=48`, `shared_expert_intermediate_size = 1024 = 16 * 64`)**:
//!     - Inner channels `[s0, s1)` split in `64`-channel blocks (`1024, 512, 384/320, 256, 192/128, 128`).
//!   * **Routed Experts (`L2..=48`, `num_experts = 256`, `moe_intermediate_size = 512`)**:
//!     - Expert Parallelism (`[e0, e1)`) across BOTH `ModelOptNvfp4` and `StockBf16`: whole 2D expert
//!       tensors shipped per rank (`1/W` memory & bandwidth, `K = 2048` and `K = 512` both `% 128 == 0`!).
//!   * **Vocab-parallel `lm_head` (`vocab_size = 150,144 = 1173 * 128`)**:
//!     - Rows `[v0, v0 + vn)` split in `128`-row blocks.

use crate::flint::config::{FlintConfig, PackFormat};
use anyhow::{ensure, Result};

pub const HEAD_DIM: usize = 128;
pub const IBLK_DENSE: usize = 128;
pub const IBLK_SHARED: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    pub format: PackFormat,
    pub h0: usize,
    pub nh: usize,
    pub kv0: usize,
    pub nkv: usize,
    pub q_to_local_kvh: Vec<i32>,
    pub d0: usize,
    pub d1: usize,
    pub s0: usize,
    pub s1: usize,
    pub e0: usize,
    pub e1: usize,
    pub v0: usize,
    pub vn: usize,
}

pub fn split_balanced(total: usize, world: usize, rank: usize) -> (usize, usize) {
    let (base, rem) = (total / world, total % world);
    let start: usize = (0..rank).map(|r| base + (r < rem) as usize).sum();
    let len = base + (rank < rem) as usize;
    (start, start + len)
}

pub fn split_blocks(total: usize, blk: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    ensure!(total % blk == 0, "flint TP: width {total} not divisible by block {blk}");
    let nb = total / blk;
    ensure!(nb >= world, "flint TP: {nb} blocks of {blk} cannot split over {world} ranks");
    let (b0, b1) = split_balanced(nb, world, rank);
    Ok((b0 * blk, b1 * blk))
}

pub fn vocab_range(v: usize, world: usize, rank: usize) -> (usize, usize) {
    let per = v.div_ceil(world).div_ceil(128) * 128;
    let v0 = (rank * per).min(v);
    let v1 = ((rank + 1) * per).min(v);
    (v0, v1 - v0)
}

impl Rank {
    pub fn solo(cfg: &FlintConfig) -> Self {
        let gqa = cfg.gqa_group_size();
        let q_to_local_kvh: Vec<i32> = (0..cfg.num_attention_heads).map(|h| (h / gqa) as i32).collect();
        Self {
            rank: 0,
            world: 1,
            format: cfg.pack_format,
            h0: 0,
            nh: cfg.num_attention_heads,
            kv0: 0,
            nkv: cfg.num_key_value_heads,
            q_to_local_kvh,
            d0: 0,
            d1: cfg.intermediate_size,
            s0: 0,
            s1: cfg.shared_expert_intermediate_size,
            e0: 0,
            e1: cfg.num_experts,
            v0: 0,
            vn: cfg.vocab_size,
        }
    }

    pub fn new(rank: usize, world: usize, cfg: &FlintConfig) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4 | 6 | 8) && rank < world,
            "flint TP: rank {rank}/{world} (supported worlds: 1, 2, 3, 4, 6, 8)"
        );
        if world == 1 {
            return Ok(Self::solo(cfg));
        }
        let gqa = cfg.gqa_group_size();
        let (h0, h1) = split_balanced(cfg.num_attention_heads, world, rank);
        let nh = h1 - h0;
        ensure!(nh > 0, "flint TP: zero Q heads on rank {rank}/{world}");
        let kv0 = h0 / gqa;
        let kv1_incl = (h1 - 1) / gqa;
        let nkv = kv1_incl - kv0 + 1;
        let q_to_local_kvh: Vec<i32> = (0..nh).map(|lh| (((h0 + lh) / gqa) - kv0) as i32).collect();

        let (d0, d1) = split_blocks(cfg.intermediate_size, IBLK_DENSE, world, rank)?;
        let (s0, s1) = split_blocks(cfg.shared_expert_intermediate_size, IBLK_SHARED, world, rank)?;
        let (e0, e1) = split_balanced(cfg.num_experts, world, rank);
        let (v0, vn) = vocab_range(cfg.vocab_size, world, rank);

        Ok(Self {
            rank,
            world,
            format: cfg.pack_format,
            h0,
            nh,
            kv0,
            nkv,
            q_to_local_kvh,
            d0,
            d1,
            s0,
            s1,
            e0,
            e1,
            v0,
            vn,
        })
    }

    #[inline]
    pub fn is_solo(&self) -> bool {
        self.world == 1
    }
    #[inline]
    pub fn dense_inner(&self) -> usize {
        self.d1 - self.d0
    }
    #[inline]
    pub fn shared_inner(&self) -> usize {
        self.s1 - self.s0
    }
    #[inline]
    pub fn local_experts(&self) -> usize {
        self.e1 - self.e0
    }

    pub fn describe(&self) -> String {
        format!(
            "rank {}/{} ({}): Q {}..{} ({}) KV {}..{} ({}), dense {}..{}, shared {}..{}, experts {}..{} ({}), vocab {}..{}",
            self.rank,
            self.world,
            self.format.label(),
            self.h0,
            self.h0 + self.nh,
            self.nh,
            self.kv0,
            self.kv0 + self.nkv,
            self.nkv,
            self.d0,
            self.d1,
            self.s0,
            self.s1,
            self.e0,
            self.e1,
            self.local_experts(),
            self.v0,
            self.v0 + self.vn,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn all_topologies_cover_flint_v1_1_exactly() {
        let mut lt = vec!["sliding_attention"; 49];
        for &l in &[0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48] {
            lt[l] = "full_attention";
        }
        let v = json!({
            "model_type": "flint",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 49,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "layer_types": lt,
            "mlp_only_layers": [0, 1],
            "no_rope_layer_indices": [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48],
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 1024,
            "num_experts": 256,
            "num_experts_per_tok": 6,
            "vocab_size": 150144
        });
        let cfg = FlintConfig::from_values(&v, None, None, None).unwrap();
        for w in [1usize, 2, 3, 4, 6, 8] {
            let ranks: Vec<Rank> = (0..w).map(|r| Rank::new(r, w, &cfg).unwrap()).collect();
            assert_eq!(ranks.iter().map(|r| r.nh).sum::<usize>(), 32, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.dense_inner()).sum::<usize>(), 6144, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.shared_inner()).sum::<usize>(), 1024, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.local_experts()).sum::<usize>(), 256, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.vn).sum::<usize>(), 150_144, "w={w}");
            for r in &ranks {
                assert_eq!((r.nh * 128) % 128, 0, "o_proj K multiple of 128 at w={w}");
                assert_eq!(r.dense_inner() % 128, 0);
                assert_eq!(r.shared_inner() % 64, 0);
                assert!(r.q_to_local_kvh.iter().all(|&k| k >= 0 && (k as usize) < r.nkv));
            }
        }
    }
}
