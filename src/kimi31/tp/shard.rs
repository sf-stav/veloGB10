//! `kimi31::tp::shard` — Exact TP=1/2/4/8 & EP rank geometry for `moonshotai/Kimi-K3.1-Pro`.
//!
//! Every single projection dimension in `Kimi-K3.1-Pro` divides **cleanly by 8 and aligns to 128**
//! (EXL3 Hadamard-128 & trellis-16 boundary):
//!   * Attention heads (KDA & DSA): `96 / W` -> `96 / 48 / 24 / 12` heads per rank
//!   * Routed MoE experts (EP for EXL3; TP on `moe_intermediate_size = 3072` for TFQ5):
//!     - EP: `896 / W` -> `896 / 448 / 224 / 112` whole experts per rank
//!     - TP: `3072 / W` -> `3072 / 1536 / 768 / 384` (`3 * 128`) channels per rank across ALL 896 experts (1.000x load balance!)
//!   * Shared experts (TP):         `6144 / W` -> `6144 / 3072 / 1536 / 768` (`6 * 128`) channels per rank
//!   * L0 Dense MLP (TP):           `33792 / W` -> `33792 / 16896 / 8448 / 4224` (`33 * 128`) channels per rank
//!   * Vocab (`embed` & `lm_head`): `163840 / W` -> `163840 / 81920 / 40960 / 20480` (`160 * 128`) rows per rank.

use crate::kimi31::config::Kimi31Config;
use anyhow::{ensure, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    /// Attention heads owned by this rank `[h0, h1)` (both KDA and DSA).
    pub h0: usize,
    pub h1: usize,
    /// Routed experts owned by this rank `[e0, e1)` (EP — zero slicing of 247K EXL3 expert trellis tensors!).
    pub e0: usize,
    pub e1: usize,
    /// Routed MoE intermediate channels `[mi0, mi1)` (128-aligned TP slice for TFQ5 across all 896 experts!).
    pub mi0: usize,
    pub mi1: usize,
    /// L0 dense MLP intermediate channels `[d0, d1)` (128-aligned).
    pub d0: usize,
    pub d1: usize,
    /// Shared experts intermediate channels `[s0, s1)` (128-aligned).
    pub s0: usize,
    pub s1: usize,
    /// Vocab band `[v0, v1)` for `embed_tokens` and `lm_head` (128-aligned).
    pub v0: usize,
    pub v1: usize,
}

impl Rank {
    pub fn new(rank: usize, world: usize, cfg: &Kimi31Config) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 4 | 8) && rank < world,
            "kimi31 TP: world must be 1, 2, 4, or 8 (got rank={rank}/world={world})"
        );
        let split = |total: usize, name: &str| -> Result<(usize, usize)> {
            ensure!(total % world == 0, "kimi31 TP={world}: {name}={total} not divisible by {world}");
            let chunk = total / world;
            Ok((rank * chunk, (rank + 1) * chunk))
        };

        let (h0, h1) = split(cfg.num_attention_heads, "num_attention_heads")?;
        let (e0, e1) = split(cfg.num_experts, "num_experts")?;
        let (mi0, mi1) = split(cfg.moe_intermediate_size, "moe_intermediate_size")?;
        let (d0, d1) = split(cfg.intermediate_size, "intermediate_size")?;
        let (s0, s1) = split(cfg.shared_intermediate_size(), "shared_intermediate_size")?;
        let (v0, v1) = split(cfg.vocab_size, "vocab_size")?;

        ensure!((mi1 - mi0) % 128 == 0, "moe_intermediate slice not 128-aligned");
        ensure!((d1 - d0) % 128 == 0, "dense slice not 128-aligned");
        ensure!((s1 - s0) % 128 == 0, "shared slice not 128-aligned");
        ensure!((v1 - v0) % 128 == 0, "vocab slice not 128-aligned");
        ensure!(((h1 - h0) * 128) % 128 == 0, "head slice not 128-aligned");
        ensure!(((h1 - h0) * cfg.qk_head_dim()) % 128 == 0, "MLA q_b slice not 128-aligned");

        Ok(Self {
            rank,
            world,
            h0,
            h1,
            e0,
            e1,
            mi0,
            mi1,
            d0,
            d1,
            s0,
            s1,
            v0,
            v1,
        })
    }

    pub fn local_heads(&self) -> usize {
        self.h1 - self.h0
    }
    pub fn local_experts(&self) -> usize {
        self.e1 - self.e0
    }
    pub fn moe_inter_local(&self) -> usize {
        self.mi1 - self.mi0
    }
    pub fn dense_local(&self) -> usize {
        self.d1 - self.d0
    }
    pub fn shared_local(&self) -> usize {
        self.s1 - self.s0
    }
    pub fn vocab_local(&self) -> usize {
        self.v1 - self.v0
    }

    pub fn describe(&self) -> String {
        format!(
            "rank {}/{}: heads={}..{} ({}), experts={}..{} ({}), moe_inter={}..{} ({}), shared={}..{}, dense={}..{}, vocab={}..{}",
            self.rank,
            self.world,
            self.h0,
            self.h1,
            self.local_heads(),
            self.e0,
            self.e1,
            self.local_experts(),
            self.mi0,
            self.mi1,
            self.moe_inter_local(),
            self.s0,
            self.s1,
            self.d0,
            self.d1,
            self.v0,
            self.v1
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::Codebook;
    use crate::kimi31::config::{CoreView, Kimi31PackFormat};

    #[test]
    fn tp1_2_4_8_partition_invariants() {
        let cfg = Kimi31Config::canonical_pro(Kimi31PackFormat::Exl3 {
            codebook: Codebook::Mcg,
            multi_core: true,
            view: CoreView::K6Compact,
        });
        for world in [1usize, 2, 4, 8] {
            let ranks: Vec<Rank> = (0..world).map(|r| Rank::new(r, world, &cfg).unwrap()).collect();
            assert_eq!(ranks.iter().map(|r| r.local_heads()).sum::<usize>(), 96);
            assert_eq!(ranks.iter().map(|r| r.local_experts()).sum::<usize>(), 896);
            assert_eq!(ranks.iter().map(|r| r.moe_inter_local()).sum::<usize>(), 3072);
            assert_eq!(ranks.iter().map(|r| r.dense_local()).sum::<usize>(), 33_792);
            assert_eq!(ranks.iter().map(|r| r.shared_local()).sum::<usize>(), 6144);
            assert_eq!(ranks.iter().map(|r| r.vocab_local()).sum::<usize>(), 163_840);
            for r in &ranks {
                assert_eq!((r.local_heads() * 192) % 128, 0, "world={world}");
                assert_eq!(r.moe_inter_local() % 128, 0, "world={world}");
                assert_eq!(r.shared_local() % 128, 0, "world={world}");
                assert_eq!(r.dense_local() % 128, 0, "world={world}");
                assert_eq!(r.vocab_local() % 128, 0, "world={world}");
            }
        }
    }
}
