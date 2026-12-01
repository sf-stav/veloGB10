//! Per-rank tensor-parallel geometry for `inclusionAI/Ling-3.2-air` across TP=1/2/3/4/6/8:
//!
//!   * **Attention heads (32 total, both 35 KDA and 7+1 MLA layers):**
//!     Sharded cleanly by whole heads — zero cross-rank head comm, zero KV duplication!
//!     - TP1: `[32]`
//!     - TP2: `[16, 16]`
//!     - TP3: `[11, 11, 10]`
//!     - TP4: `[8, 8, 8, 8]`
//!     - TP6: `[6, 6, 5, 5, 5, 5]`
//!     - TP8: `[4 × 8]`
//!   * **Dense MLP (L0–1, `intermediate_size = 6144`):**
//!     Sharded on inner channels in 128-channel blocks across every world (exact 3072 / 2048 / 1536 / 1024 / 768).
//!   * **Shared Expert (L2–42, `inter = 768`) & ModelOpt NVFP4 Routed Experts (`inter = 768`):**
//!     Sharded on inner channels in 64-channel blocks (`768 = 12 × 64` — compatible with NVFP4 group-16,
//!     MXFP8 group-32, and F128 + 64-k half-block kernel!):
//!     - TP2: `[384, 384]`
//!     - TP3: `[256, 256, 256]`
//!     - TP4: `[192, 192, 192, 192]`
//!     - TP6: `[128 × 6]`
//!     - TP8: `[128×4, 64×4]`
//!   * **Stock block-128 FP8 Routed Experts (512 experts):**
//!     Uses **Expert Parallelism (EP)** (`512` experts split `[e0, e1)` across ranks) so every expert's
//!     `128×128` FP8 scale blocks remain 100% intact with zero mid-block splitting!
//!     - TP2: `[256, 256]`, TP3: `[171, 171, 170]`, TP4: `[128×4]`, TP6: `[86×2, 85×4]`, TP8: `[64×8]`.
//!   * **Vocabulary (`lm_head`, `157,184` rows):**
//!     Vocab-parallel in 128-row blocks (`[v0, v0 + vn)`).

use crate::ling32::config::{Ling32Config, PackFormat};
use anyhow::{ensure, Result};

pub const HEAD_DIM: usize = 128;
/// 32-channel MoE inner blocks (`768 = 24 * 32`) give 100% EXACT balance on EVERY topology including TP8 (`96 x 8`!)
/// instead of uneven `[128x4, 64x4]` (-25% MoE weight reads on ranks 0..3 at TP8!).
pub const IBLK_MOE: usize = 32;
pub const IBLK_DENSE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    pub format: PackFormat,
    /// Attention heads `[h0, h0 + nh)` (both KDA and MLA).
    pub h0: usize,
    pub nh: usize,
    /// Dense MLP (L0–1) inner channels `[d0, d1)`.
    pub d0: usize,
    pub d1: usize,
    /// Shared expert & NVFP4 routed expert inner channels `[c0, c1)`.
    pub c0: usize,
    pub c1: usize,
    /// Routed expert ownership `[e0, e1)` (full `0..E` under NVFP4 inner-TP; partitioned under Stock FP8 EP).
    pub e0: usize,
    pub e1: usize,
    /// Vocab-parallel `lm_head` rows `[v0, v0 + vn)`.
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
    ensure!(total % blk == 0, "ling32 TP: width {total} not divisible by block {blk}");
    let nb = total / blk;
    ensure!(nb >= world, "ling32 TP: {nb} blocks of {blk} cannot split over {world} ranks");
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
    pub fn solo(cfg: &Ling32Config) -> Self {
        Self {
            rank: 0,
            world: 1,
            format: cfg.pack_format,
            h0: 0,
            nh: cfg.num_attention_heads,
            d0: 0,
            d1: cfg.intermediate_size,
            c0: 0,
            c1: cfg.moe_intermediate_size,
            e0: 0,
            e1: cfg.num_experts,
            v0: 0,
            vn: cfg.vocab_size,
        }
    }

    pub fn new(rank: usize, world: usize, cfg: &Ling32Config) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4 | 6 | 8) && rank < world,
            "ling32 TP: rank {rank}/{world} (supported worlds: 1, 2, 3, 4, 6, 8)"
        );
        if world == 1 {
            return Ok(Self::solo(cfg));
        }
        let (h0, h1) = split_balanced(cfg.num_attention_heads, world, rank);
        let (d0, d1) = split_blocks(cfg.intermediate_size, IBLK_DENSE, world, rank)?;
        let (c0, c1, e0, e1) = match cfg.pack_format {
            PackFormat::ModelOptMixed => {
                // Inner-width TP on all 512 NVFP4 experts (64-ch blocks) + shared expert
                let (c0, c1) = split_blocks(cfg.moe_intermediate_size, IBLK_MOE, world, rank)?;
                (c0, c1, 0, cfg.num_experts)
            }
            PackFormat::StockFp8B128 => {
                // Expert-parallel on the 512 block-128 FP8 routed experts (zero split of 128x128 scale blocks!).
                // Shared expert (inter=768 = 6*128): sharded in 128-ch blocks where possible, else replicated on rank 0.
                let (e0, e1) = split_balanced(cfg.num_experts, world, rank);
                let (c0, c1) = if cfg.moe_shared_expert_intermediate_size / 128 >= world {
                    split_blocks(cfg.moe_shared_expert_intermediate_size, 128, world, rank)?
                } else if rank == 0 {
                    (0, cfg.moe_shared_expert_intermediate_size)
                } else {
                    (0, 0)
                };
                (c0, c1, e0, e1)
            }
        };
        let (v0, vn) = vocab_range(cfg.vocab_size, world, rank);
        Ok(Self {
            rank,
            world,
            format: cfg.pack_format,
            h0,
            nh: h1 - h0,
            d0,
            d1,
            c0,
            c1,
            e0,
            e1,
            v0,
            vn,
        })
    }

    pub fn is_solo(&self) -> bool { self.world == 1 }
    pub fn dense_inner(&self) -> usize { self.d1 - self.d0 }
    pub fn moe_inner(&self) -> usize { self.c1 - self.c0 }
    pub fn local_experts(&self) -> usize { self.e1 - self.e0 }
    pub fn kda_proj(&self) -> usize { self.nh * HEAD_DIM }

    pub fn describe(&self) -> String {
        format!(
            "rank {}/{} ({}): attn heads {}..{} ({}), dense {}..{}, moe_inner {}..{}, experts {}..{} ({}), vocab {}..{}",
            self.rank, self.world, self.format.name(),
            self.h0, self.h0 + self.nh, self.nh,
            self.d0, self.d1, self.c0, self.c1,
            self.e0, self.e1, self.local_experts(),
            self.v0, self.v0 + self.vn
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_topologies_cover_modelopt_and_stock_exactly() {
        for fmt in [PackFormat::ModelOptMixed, PackFormat::StockFp8B128] {
            let cfg = Ling32Config::stock_ling32_air(fmt);
            for w in [1usize, 2, 3, 4, 6, 8] {
                let ranks: Vec<Rank> = (0..w).map(|r| Rank::new(r, w, &cfg).unwrap()).collect();
                assert_eq!(ranks.iter().map(|r| r.nh).sum::<usize>(), 32, "{fmt:?} w={w}");
                assert_eq!(ranks.iter().map(|r| r.dense_inner()).sum::<usize>(), 6144, "{fmt:?} w={w}");
                assert_eq!(ranks.iter().map(|r| r.vn).sum::<usize>(), 157_184, "{fmt:?} w={w}");
                match fmt {
                    PackFormat::ModelOptMixed => {
                        assert_eq!(ranks.iter().map(|r| r.moe_inner()).sum::<usize>(), 768, "w={w}");
                        assert!(ranks.iter().all(|r| r.moe_inner() % 32 == 0 && r.local_experts() == 512));
                        if w == 8 {
                            assert!(ranks.iter().all(|r| r.moe_inner() == 96), "TP8 must be 100% balanced 96x8");
                        }
                    }
                    PackFormat::StockFp8B128 => {
                        assert_eq!(ranks.iter().map(|r| r.local_experts()).sum::<usize>(), 512, "w={w}");
                        assert_eq!(ranks.iter().map(|r| r.moe_inner()).sum::<usize>(), 768, "w={w}");
                        assert!(ranks.iter().all(|r| r.moe_inner() % 128 == 0));
                    }
                }
            }
        }
    }
}
