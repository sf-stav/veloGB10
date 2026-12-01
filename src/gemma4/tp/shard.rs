//! `gemma4::tp::shard` — Full-topology (`TP1 / TP2 / TP3 / TP4 / TP6 / TP8`) sharding plan for
//! Gemma 4 on Velo-Fabric, supporting heterogeneous sliding (`16 KV, HD=256`) and global
//! (`4 KV, HD=512` on 31B; `2 KV` on 26B-A4B) attention heads, 128-aligned EXL3 MLP & vocab
//! slicing, DeepSpeed-Ulysses sequence-parallel head geometry, and declarative `ShardSpecPlan`
//! integration for `dist::ship`.
//!
//! # Why Gemma 4 shards so cleanly on Velo-Fabric (TP1 / TP2 / TP3 / TP4 / TP6 / TP8)
//! - `hidden_size = 5376 = 42 × 128` (`21.5 KiB`/row FP32 — dual-rail split at batch=1!)
//! - `intermediate_size = 21504 = 168 × 128`: divides **EXACTLY** on 128-boundaries across
//!   ALL six worlds `{1, 2, 3, 4, 6, 8}` (`168 / {1,2,3,4,6,8} = {168, 84, 56, 42, 28, 21}`)!
//! - `vocab_size = 262144 = 2048 × 128`: exact 128-aligned vocab-parallel `lm_head` across all worlds.
//! - `head_dim = 256` (2×128) and `global_head_dim = 512` (4×128): EVERY single head is a whole
//!   multiple of 128, so even uneven Q/KV head splits on TP3 & TP6 remain **100% 128-aligned**
//!   for EXL3 trellis blocks!
//! - Global KV heads (`4` on 31B, `2` on 26B-A4B):
//!   - TP1/TP2/TP4 (31B): zero KV duplication (`4`, `2`, `1` KV head/rank).
//!   - TP8 (31B): `4 < 8` → clean 2× KV replication (ranks `2k, 2k+1` share global KV head `k`,
//!     each owns `4` distinct Q heads, zero extra collectives).
//!   - TP3/TP6 (31B): uneven Q/KV splits with exact whole-group ownership where `n_kv >= W`,
//!     or minimal KV replication where `W > n_kv` (e.g., TP6 global: 4 KV heads across 6 ranks).

use crate::dist::plan::{Pattern, ShardSpecPlan, TensorSpec};
use crate::gemma4::config::{LayerType, TextConfig};
use anyhow::{ensure, Result};

/// Supported Velo-Fabric topologies for Gemma 4.
pub const SUPPORTED_WORLDS: [usize; 6] = [1, 2, 3, 4, 6, 8];

/// Per-rank head assignment for one attention kind (sliding OR global).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSlice {
    /// Query heads `[q0, q0 + nq)` owned by this rank.
    pub q0: usize,
    pub nq: usize,
    /// KV heads `[kv0, kv0 + nkv)` materialized on this rank.
    /// When `kv_replicated` is false (`world <= total_kv`), disjoint across ranks.
    /// When `kv_replicated` is true (`world > total_kv`), consecutive ranks share a KV head so
    /// every rank's Q heads map cleanly onto its local KV heads `[0..nkv)` with zero cross-rank KV fetch.
    pub kv0: usize,
    pub nkv: usize,
    /// Global GQA ratio (`total_q / total_kv`). Local Q head `lq` attends to local KV head
    /// `((q0 + lq) / gqa) - kv0`.
    pub gqa: usize,
    pub head_dim: usize,
    pub kv_replicated: bool,
}

impl HeadSlice {
    #[inline]
    pub const fn q_dim(self) -> usize { self.nq * self.head_dim }
    #[inline]
    pub const fn kv_dim(self) -> usize { self.nkv * self.head_dim }
    #[inline]
    pub const fn q_col_start(self) -> usize { self.q0 * self.head_dim }
    #[inline]
    pub const fn kv_col_start(self) -> usize { self.kv0 * self.head_dim }
    /// Local KV head index for local Q head `lq in 0..self.nq`.
    #[inline]
    pub const fn local_kv_for_q(self, lq: usize) -> usize {
        (self.q0 + lq) / self.gqa - self.kv0
    }
}

/// Complete sharding geometry of one Gemma 4 rank across `{1, 2, 3, 4, 6, 8}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
    pub sliding: HeadSlice,
    pub global: HeadSlice,
    /// MLP inner channels `[c0, c1)` (128-aligned for 31B EXL3; 64-aligned for 26B-A4B `I=2112`).
    pub c0: usize,
    pub c1: usize,
    /// Vocabulary rows `[v0, v0 + vn)` (128-aligned for EXL3 `lm_head`).
    pub v0: usize,
    pub vn: usize,
    /// Expert-parallel local expert range `[e0, e1)` (`0..0` for dense models).
    pub e0: usize,
    pub e1: usize,
}

/// Partition `total_q` query heads and `total_kv` KV heads across `world` ranks.
///
/// Two cases:
/// 1. `world <= total_kv`: split by whole KV heads (`base = total_kv / world`, first `rem` ranks
///    get `base + 1` KV heads, zero KV duplication). Each rank owns the exact `gqa * nkv` Q heads
///    belonging to its KV heads!
/// 2. `world > total_kv` (e.g., TP6/TP8 on 31B's 4 global KV heads, or TP3/4/6/8 on 26B-A4B's 2
///    global KV heads): split Q heads evenly (`base_q = total_q / world`, first `rem_q` get `+1`),
///    and give each rank the exact contiguous span of KV heads `[q0/gqa ..= (q0+nq-1)/gqa]` that
///    its Q heads need (typically 1 KV head/rank on TP8, 1–2 on TP6).
pub fn partition_heads(
    total_q: usize,
    total_kv: usize,
    head_dim: usize,
    rank: usize,
    world: usize,
) -> Result<HeadSlice> {
    ensure!(SUPPORTED_WORLDS.contains(&world) && rank < world,
            "gemma4 HeadPlan: invalid rank {rank} for world {world}");
    ensure!(total_q % total_kv == 0, "total_q {total_q} not divisible by total_kv {total_kv}");
    let gqa = total_q / total_kv;

    if world <= total_kv {
        let (base, rem) = (total_kv / world, total_kv % world);
        let kv0: usize = (0..rank).map(|r| base + usize::from(r < rem)).sum();
        let nkv = base + usize::from(rank < rem);
        let q0 = kv0 * gqa;
        let nq = nkv * gqa;
        Ok(HeadSlice { q0, nq, kv0, nkv, gqa, head_dim, kv_replicated: false })
    } else {
        ensure!(total_q >= world, "gemma4 HeadPlan: {total_q} Q heads < world {world}");
        let (base_q, rem_q) = (total_q / world, total_q % world);
        let q0: usize = (0..rank).map(|r| base_q + usize::from(r < rem_q)).sum();
        let nq = base_q + usize::from(rank < rem_q);
        let kv0 = q0 / gqa;
        let kv_last = (q0 + nq - 1) / gqa;
        let nkv = kv_last - kv0 + 1;
        Ok(HeadSlice { q0, nq, kv0, nkv, gqa, head_dim, kv_replicated: true })
    }
}

/// 128-aligned slice `[start, end)` of `dim` across `world` ranks.
pub fn aligned128_range(dim: usize, rank: usize, world: usize) -> Result<(usize, usize)> {
    let r = crate::dist::placement::aligned_shard_range(dim, rank, world, 128)?;
    Ok((r.start, r.end))
}

/// 64-aligned slice `[start, end)` of `dim` across `world` ranks (required by 26B-A4B shared MLP
/// `I=2112 = 33*64` and DFlash-26B `I=5632 = 88*64` on TP8 where `704 = 11*64`).
pub fn aligned64_range(dim: usize, rank: usize, world: usize) -> Result<(usize, usize)> {
    let r = crate::dist::placement::aligned_shard_range(dim, rank, world, 64)?;
    Ok((r.start, r.end))
}

/// Even contiguous expert-parallel partition `[e0, e1)` of `num_experts` across `world` ranks.
pub fn partition_experts(num_experts: usize, rank: usize, world: usize) -> (usize, usize) {
    if num_experts == 0 {
        return (0, 0);
    }
    let base = num_experts / world;
    let rem = num_experts % world;
    let e0: usize = (0..rank).map(|r| base + usize::from(r < rem)).sum();
    let n = base + usize::from(rank < rem);
    (e0, e0 + n)
}

impl Rank {
    pub fn solo(cfg: &TextConfig) -> Result<Self> {
        Self::new(0, 1, cfg)
    }

    pub fn new(rank: usize, world: usize, cfg: &TextConfig) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world) && rank < world,
                "gemma4 TP: rank {rank}/{world} (supported worlds: 1, 2, 3, 4, 6, 8)");
        let sliding = partition_heads(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, rank, world)?;
        let global = partition_heads(cfg.num_attention_heads, cfg.num_global_key_value_heads, cfg.global_head_dim, rank, world)?;
        let (c0, c1) = if cfg.intermediate_size % 128 == 0 {
            aligned128_range(cfg.intermediate_size, rank, world)?
        } else {
            aligned64_range(cfg.intermediate_size, rank, world)?
        };
        let (v0, v1) = aligned128_range(cfg.vocab_size, rank, world)?;
        let (e0, e1) = if cfg.enable_moe_block {
            partition_experts(cfg.num_experts, rank, world)
        } else {
            (0, 0)
        };
        Ok(Self {
            rank,
            world,
            sliding,
            global,
            c0,
            c1,
            v0,
            vn: v1 - v0,
            e0,
            e1,
        })
    }

    #[inline]
    pub const fn is_solo(&self) -> bool { self.world == 1 }
    #[inline]
    pub const fn inner(&self) -> usize { self.c1 - self.c0 }
    #[inline]
    pub const fn local_experts(&self) -> usize { self.e1 - self.e0 }
    #[inline]
    pub fn heads_for(&self, lt: LayerType) -> HeadSlice {
        match lt { LayerType::Sliding => self.sliding, LayerType::Full => self.global }
    }

    pub fn describe(&self) -> String {
        let moe_s = if self.e1 > self.e0 {
            format!("; MoE experts {}..{} ({})", self.e0, self.e1, self.local_experts())
        } else {
            String::new()
        };
        format!(
            "rank {}/{}: sliding Q {}..{} ({}) KV {}..{} ({}); global Q {}..{} ({}) KV {}..{} ({}{}); MLP {}..{} ({}){moe_s}; vocab {}..{} ({})",
            self.rank, self.world,
            self.sliding.q0, self.sliding.q0 + self.sliding.nq, self.sliding.nq,
            self.sliding.kv0, self.sliding.kv0 + self.sliding.nkv, self.sliding.nkv,
            self.global.q0, self.global.q0 + self.global.nq, self.global.nq,
            self.global.kv0, self.global.kv0 + self.global.nkv, self.global.nkv,
            if self.global.kv_replicated { ", repl" } else { "" },
            self.c0, self.c1, self.inner(),
            self.v0, self.v0 + self.vn, self.vn,
        )
    }
}

/// DeepSpeed-Ulysses sequence-parallel attention geometry for arbitrary world `W ∈ {2,3,4,6,8}`.
///
/// During SP prefill, each rank projects Q/K/V on its local `1/W` token slice using WHOLE Q/K/V
/// or sharded Q/K/V depending on layer type:
/// - Sliding layers (`16 KV >= W` for all `W <= 8`): zero-duplication Ulysses A2A transpose!
///   Each rank receives full-sequence Q/K/V for its `sliding.nq` Q heads and `sliding.nkv` KV heads,
///   runs local flash attention (with bidirectional vision mask!), then A2A-transposes attention
///   outputs back to sequence-sharded layout!
/// - Global layers (`4 KV`): zero-duplication Ulysses on TP2/TP3/TP4; on TP6/TP8 where global KV
///   is replicated, SP uses BF16 `x` all-gather + sharded Q/K/O + FP32 `ao` reduce-scatter (still
///   keeping all norms, residuals, GeGLU, and `layer_scalar` 100% 1/W sequence-parallel!).
#[derive(Clone, Debug)]
pub struct UlyssesPlan {
    pub world: usize,
    pub max_q_heads: usize,
    pub max_kv_heads: usize,
    pub head_dim: usize,
    pub per_rank_q: Vec<(usize, usize)>,
    pub per_rank_kv: Vec<(usize, usize)>,
    /// True when Ulysses A2A beats AG+RS for sliding layers at this world (`W >= 3`, matching Inkling-2).
    pub ulysses_sliding_on: bool,
    /// True when Ulysses A2A is zero-duplication for global layers (`world <= num_global_kv && world >= 3`).
    pub ulysses_global_on: bool,
}

impl UlyssesPlan {
    pub fn build(cfg: &TextConfig, world: usize) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world));
        let mut per_rank_q = Vec::with_capacity(world);
        let mut per_rank_kv = Vec::with_capacity(world);
        let mut max_q = 0usize;
        let mut max_kv = 0usize;
        for r in 0..world {
            let hs = partition_heads(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, r, world)?;
            per_rank_q.push((hs.q0, hs.nq));
            per_rank_kv.push((hs.kv0, hs.nkv));
            max_q = max_q.max(hs.nq);
            max_kv = max_kv.max(hs.nkv);
        }
        Ok(Self {
            world,
            max_q_heads: max_q,
            max_kv_heads: max_kv,
            head_dim: cfg.head_dim,
            per_rank_q,
            per_rank_kv,
            ulysses_sliding_on: world >= 3 && world <= cfg.num_key_value_heads,
            ulysses_global_on: world >= 3 && world <= cfg.num_global_key_value_heads,
        })
    }

    /// Per-peer A2A slice bytes for `m_tok` local tokens (padded to 16 B alignment for Velo-Fabric `TP_LEN_FLAG_A2A`).
    pub fn a2a_qkv_slice_bytes(&self, m_tok: usize, elem_bytes: usize) -> usize {
        let raw = m_tok * (self.max_q_heads + 2 * self.max_kv_heads) * self.head_dim * elem_bytes;
        (raw + 15) & !15
    }

    /// Per-peer A2A slice bytes for the reverse attention-output transpose (`[m_tok, max_q_heads, hd]`).
    pub fn a2a_out_slice_bytes(&self, m_tok: usize, elem_bytes: usize) -> usize {
        let raw = m_tok * self.max_q_heads * self.head_dim * elem_bytes;
        (raw + 15) & !15
    }
}

/// Declarative `ShardSpecPlan` preset for Gemma 4 (integrates with `crate::dist::ship`).
/// Note: Vision tower stays replicated on rank 0 (and tiny on peers if shipped whole), while
/// MLP (`gate_proj`, `up_proj`, `down_proj`), `lm_head`, and attention projections follow 128-aligned TP.
pub fn gemma4_shard_spec() -> ShardSpecPlan {
    ShardSpecPlan::new("gemma4")
        .rule(Pattern::contains("vision_tower"), TensorSpec::Replicate)
        .rule(Pattern::contains("embed_vision"), TensorSpec::Replicate)
        .rule(Pattern::contains("norm"), TensorSpec::Replicate)
        .rule(Pattern::contains("layer_scalar"), TensorSpec::Replicate)
        .rule(Pattern::contains("embed_tokens"), TensorSpec::Replicate)
        .rule(Pattern::contains("gate_proj"), TensorSpec::ShardCol { align: 128 })
        .rule(Pattern::contains("up_proj"), TensorSpec::ShardCol { align: 128 })
        .rule(Pattern::contains("down_proj"), TensorSpec::ShardRow { align: 128 })
        .rule(Pattern::contains("lm_head"), TensorSpec::ShardCol { align: 128 })
        .with_default(TensorSpec::Replicate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::xport::LoopbackFabric;
    use crate::gemma4::config::Gemma4Config;
    use crate::gemma4::cpu::{apply_rope_head, gelu_pytorch_tanh, matmul_nt, rms_norm, rms_norm_unscaled, softcap, CpuCache, CpuLayer, CpuModel};

    fn cfg_31b() -> TextConfig {
        let mut lt = Vec::new();
        for i in 0..60 { lt.push(if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" }); }
        let j = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 5376, "intermediate_size": 21504, "num_hidden_layers": 60,
                "num_attention_heads": 32, "num_key_value_heads": 16, "num_global_key_value_heads": 4,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144,
                "max_position_embeddings": 262144, "sliding_window": 1024, "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0, "attention_k_eq_v": true, "layer_types": lt
            }
        });
        Gemma4Config::from_json(&j, None, None).unwrap().text
    }

    #[test]
    fn head_plan_tiles_all_six_velo_fabric_worlds_with_128_exl3_alignment() {
        let cfg = cfg_31b();
        for &w in &SUPPORTED_WORLDS {
            let ranks: Vec<Rank> = (0..w).map(|r| Rank::new(r, w, &cfg).unwrap()).collect();
            // Sliding Q & KV tile disjointly and 128-aligned
            assert_eq!(ranks.iter().map(|r| r.sliding.nq).sum::<usize>(), 32, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.sliding.nkv).sum::<usize>(), 16, "w={w}");
            // Global Q tiles disjointly across all 32 Q heads; every rank's Q heads map inside its local KV slice
            assert_eq!(ranks.iter().map(|r| r.global.nq).sum::<usize>(), 32, "w={w}");
            for r in &ranks {
                assert_eq!(r.sliding.q_dim() % 128, 0, "w={w}");
                assert_eq!(r.sliding.kv_dim() % 128, 0, "w={w}");
                assert_eq!(r.global.q_dim() % 128, 0, "w={w}");
                assert_eq!(r.global.kv_dim() % 128, 0, "w={w}");
                assert_eq!(r.inner(), 21504 / w, "MLP inner must divide EXACTLY for w={w}");
                assert_eq!(r.inner() % 128, 0, "MLP inner 128-aligned for w={w}");
                assert_eq!(r.vn % 128, 0, "vocab 128-aligned for w={w}");
                for lq in 0..r.sliding.nq {
                    assert!(r.sliding.local_kv_for_q(lq) < r.sliding.nkv);
                }
                for lq in 0..r.global.nq {
                    assert!(r.global.local_kv_for_q(lq) < r.global.nkv);
                }
            }
            assert_eq!(ranks.iter().map(|r| r.vn).sum::<usize>(), 262_144, "w={w}");
            // TP2/TP4 zero global KV duplication; TP6/TP8 replicated
            if w <= 4 {
                assert!(ranks.iter().all(|r| !r.global.kv_replicated));
                assert_eq!(ranks.iter().map(|r| r.global.nkv).sum::<usize>(), 4);
            } else {
                assert!(ranks.iter().all(|r| r.global.kv_replicated));
            }
        }
    }

    #[test]
    fn head_plan_accommodates_gemma4_26b_a4b_moe_two_global_kv_heads() {
        for &w in &SUPPORTED_WORLDS {
            let mut sum_q = 0;
            for r in 0..w {
                let g = partition_heads(16, 2, 512, r, w).unwrap();
                sum_q += g.nq;
                assert_eq!(g.q_dim() % 128, 0);
                assert_eq!(g.kv_dim() % 128, 0);
                for lq in 0..g.nq {
                    assert!(g.local_kv_for_q(lq) < g.nkv);
                }
            }
            assert_eq!(sum_q, 16, "26B-A4B global Q heads tile at w={w}");
        }
    }

    #[test]
    fn head_and_expert_plan_tiles_gemma4_26b_a4b_across_all_six_worlds() {
        let mut lt = Vec::new();
        for i in 0..30 { lt.push(if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" }); }
        let j = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 2816, "intermediate_size": 2112, "num_hidden_layers": 30,
                "num_attention_heads": 16, "num_key_value_heads": 8, "num_global_key_value_heads": 2,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144,
                "max_position_embeddings": 262144, "sliding_window": 1024, "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0, "attention_k_eq_v": true, "layer_types": lt,
                "enable_moe_block": true, "num_experts": 128, "top_k_experts": 8, "moe_intermediate_size": 704
            }
        });
        let cfg = Gemma4Config::from_json(&j, None, None).unwrap().text;
        for &w in &SUPPORTED_WORLDS {
            let ranks: Vec<Rank> = (0..w).map(|r| Rank::new(r, w, &cfg).unwrap()).collect();
            assert_eq!(ranks.iter().map(|r| r.sliding.nq).sum::<usize>(), 16, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.sliding.nkv).sum::<usize>(), 8, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.global.nq).sum::<usize>(), 16, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.inner()).sum::<usize>(), 2112, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.local_experts()).sum::<usize>(), 128, "w={w}");
            assert_eq!(ranks.iter().map(|r| r.vn).sum::<usize>(), 262_144, "w={w}");
            let mut prev_c = 0usize;
            let mut prev_e = 0usize;
            for r in &ranks {
                assert_eq!(r.c0, prev_c, "contiguous MLP range w={w}");
                assert_eq!(r.inner() % 64, 0, "64-aligned MLP inner w={w}");
                prev_c = r.c1;
                assert_eq!(r.e0, prev_e, "contiguous expert range w={w}");
                assert!(r.local_experts() > 0, "non-empty expert slice w={w}");
                prev_e = r.e1;
                assert_eq!(r.vn % 128, 0, "128-aligned vocab w={w}");
            }
            assert_eq!(prev_c, 2112);
            assert_eq!(prev_e, 128);
        }
    }

    /// Full end-to-end multi-rank Velo-Fabric loopback test across ALL 6 topologies `{1, 2, 3, 4, 6, 8}`:
    /// runs a complete 2-layer heterogeneous Gemma 4 forward (1 sliding + 1 global `k_eq_v` with
    /// replicated KV heads at TP6/TP8, 4-norm sandwich, GeGLU, `layer_scalar`, vocab-parallel softcapped
    /// `lm_head`) and verifies:
    /// 1. Every rank produces BITWISE-IDENTICAL logits on every world `{1, 2, 3, 4, 6, 8}`.
    /// 2. Logits match the TP=1 CPU reference within FP32 accumulation tolerance (< 1e-4).
    #[test]
    fn velo_fabric_loopback_gemma4_bit_exact_across_tp_1_2_3_4_6_8() {
        // Construct a test model whose dims divide across {1,2,3,4,6,8}:
        // hidden=24, inter=48 (divisible by 1,2,3,4,6,8), 12 Q / 6 sliding KV / 4 global KV? Wait:
        // 12 % 4 == 0, 12 % 6 == 0, and 24 Q / 12 sliding KV / 4 global KV works for ALL {1,2,3,4,6,8}!
        let j = serde_json::json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 16, "intermediate_size": 48, "num_hidden_layers": 2,
                "num_attention_heads": 24, "num_key_value_heads": 12, "num_global_key_value_heads": 4,
                "head_dim": 4, "global_head_dim": 8, "vocab_size": 48,
                "max_position_embeddings": 32, "sliding_window": 4, "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0, "attention_k_eq_v": true,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional" },
                    "sliding_attention": { "rope_theta": 10000.0, "rope_type": "default" }
                }
            }
        });
        let cfg = Gemma4Config::from_json(&j, None, None).unwrap();
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 23 + seed * 37) % 89) as f32 - 44.0) * 0.012).collect()
        };
        let ones = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| 0.92 + ((i * 7 + seed * 13) % 17) as f32 * 0.01).collect()
        };
        let model = CpuModel {
            cfg: cfg.clone(),
            embed_tokens: mk(48 * 16, 1),
            layers: vec![
                CpuLayer {
                    layer_type: LayerType::Sliding,
                    input_norm: ones(16, 1), post_attn_norm: ones(16, 2),
                    pre_ffn_norm: ones(16, 3), post_ffn_norm: ones(16, 4),
                    q_norm: ones(4, 5), k_norm: ones(4, 6), layer_scalar: 0.96,
                    wq: mk(24 * 4 * 16, 10), wk: mk(12 * 4 * 16, 11), wv: Some(mk(12 * 4 * 16, 12)), wo: mk(16 * 24 * 4, 13),
                    w_gate: mk(48 * 16, 14), w_up: mk(48 * 16, 15), w_down: mk(16 * 48, 16),
                },
                CpuLayer {
                    layer_type: LayerType::Full,
                    input_norm: ones(16, 21), post_attn_norm: ones(16, 22),
                    pre_ffn_norm: ones(16, 23), post_ffn_norm: ones(16, 24),
                    q_norm: ones(8, 25), k_norm: ones(8, 26), layer_scalar: 1.04,
                    wq: mk(24 * 8 * 16, 30), wk: mk(4 * 8 * 16, 31), wv: None, wo: mk(16 * 24 * 8, 33),
                    w_gate: mk(48 * 16, 34), w_up: mk(48 * 16, 35), w_down: mk(16 * 48, 36),
                },
            ],
            final_norm: ones(16, 99),
            lm_head: mk(48 * 16, 2),
        };

        let toks = [2u32, 9, 17, 31];
        let mut ref_cache = CpuCache::new(2);
        let (ref_logits, _) = model.forward(&toks, None, &mut ref_cache, &[]).unwrap();
        let d = 16usize;
        let inter = 48usize;
        let vocab = 48usize;
        let eps = cfg.text.rms_norm_eps;

        let slice_rows = |mat: &[f32], k: usize, r0: usize, n: usize| -> Vec<f32> {
            mat[r0 * k..(r0 + n) * k].to_vec()
        };
        let slice_cols = |mat: &[f32], rows: usize, k: usize, c0: usize, n: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(rows * n);
            for r in 0..rows { out.extend_from_slice(&mat[r * k + c0..r * k + c0 + n]); }
            out
        };

        for &world in &SUPPORTED_WORLDS {
            let fab = LoopbackFabric::new(world).unwrap();
            std::thread::scope(|sc| {
                let handles: Vec<_> = (0..world).map(|r| {
                    let f = fab.clone();
                    let m = &model;
                    let tcfg = &cfg.text;
                    sc.spawn(move || {
                        let sl_h = partition_heads(24, 12, 4, r, world).unwrap();
                        let gl_h = partition_heads(24, 4, 8, r, world).unwrap();
                        let c_per = inter / world;
                        let (c0, cn) = (r * c_per, c_per);
                        let v_per = vocab / world;
                        let (v0, vn) = (r * v_per, v_per);

                        let seq = toks.len();
                        let scale = tcfg.embed_scale();
                        let mut h = vec![0.0f32; seq * d];
                        for (i, &tk) in toks.iter().enumerate() {
                            for j in 0..d { h[i * d + j] = m.embed_tokens[tk as usize * d + j] * scale; }
                        }
                        let mut xn = vec![0.0f32; seq * d];
                        let mut tmp = vec![0.0f32; d];

                        for (l, layer) in m.layers.iter().enumerate() {
                            let hs = if layer.layer_type == LayerType::Sliding { sl_h } else { gl_h };
                            let hd = hs.head_dim;
                            let rope = tcfg.layer_rope(l);
                            let is_sl = layer.layer_type == LayerType::Sliding;
                            for i in 0..seq { rms_norm(&h[i * d..(i + 1) * d], &layer.input_norm, eps, &mut xn[i * d..(i + 1) * d]); }

                            let wq_l = slice_rows(&layer.wq, d, hs.q_col_start(), hs.q_dim());
                            let wk_l = slice_rows(&layer.wk, d, hs.kv_col_start(), hs.kv_dim());
                            let wo_l = slice_cols(&layer.wo, d, 24 * hd, hs.q_col_start(), hs.q_dim());
                            let mut q = matmul_nt(&xn, seq, d, &wq_l, hs.q_dim());
                            let k_raw = matmul_nt(&xn, seq, d, &wk_l, hs.kv_dim());
                            let v_raw = match &layer.wv {
                                Some(wv) => matmul_nt(&xn, seq, d, &slice_rows(wv, d, hs.kv_col_start(), hs.kv_dim()), hs.kv_dim()),
                                None => k_raw.clone(),
                            };
                            let mut k = vec![0.0f32; seq * hs.kv_dim()];
                            let mut v = vec![0.0f32; seq * hs.kv_dim()];
                            let mut hb = vec![0.0f32; hd];
                            for i in 0..seq {
                                for hh in 0..hs.nq {
                                    let s = (i * hs.nq + hh) * hd;
                                    rms_norm(&q[s..s + hd], &layer.q_norm, eps, &mut hb);
                                    apply_rope_head(&mut hb, i, rope);
                                    q[s..s + hd].copy_from_slice(&hb);
                                }
                                for hh in 0..hs.nkv {
                                    let s = (i * hs.nkv + hh) * hd;
                                    rms_norm(&k_raw[s..s + hd], &layer.k_norm, eps, &mut hb);
                                    apply_rope_head(&mut hb, i, rope);
                                    k[s..s + hd].copy_from_slice(&hb);
                                    rms_norm_unscaled(&v_raw[s..s + hd], eps, &mut v[s..s + hd]);
                                }
                            }
                            let mut aout = vec![0.0f32; seq * hs.q_dim()];
                            for i in 0..seq {
                                let lo = if is_sl { i.saturating_sub(tcfg.sliding_window - 1) } else { 0 };
                                let mut scs = vec![0.0f32; i - lo + 1];
                                for hh in 0..hs.nq {
                                    let kvh = hs.local_kv_for_q(hh);
                                    let qv = &q[(i * hs.nq + hh) * hd..(i * hs.nq + hh + 1) * hd];
                                    let mut mx = f32::NEG_INFINITY;
                                    for (si, pos) in (lo..=i).enumerate() {
                                        let koff = (pos * hs.nkv + kvh) * hd;
                                        let mut dot = 0.0f32;
                                        for j in 0..hd { dot += qv[j] * k[koff + j]; }
                                        scs[si] = dot;
                                        if dot > mx { mx = dot; }
                                    }
                                    let mut sum = 0.0f32;
                                    for x in &mut scs { *x = (*x - mx).exp(); sum += *x; }
                                    let inv = 1.0 / sum;
                                    let ov = &mut aout[(i * hs.nq + hh) * hd..(i * hs.nq + hh + 1) * hd];
                                    for (si, pos) in (lo..=i).enumerate() {
                                        let p = scs[si] * inv;
                                        let koff = (pos * hs.nkv + kvh) * hd;
                                        for j in 0..hd { ov[j] += p * v[koff + j]; }
                                    }
                                }
                            }
                            // Row-parallel O proj -> Velo-Fabric canonical FP32 all-reduce -> post_attn_norm -> residual
                            let mut ao = matmul_nt(&aout, seq, hs.q_dim(), &wo_l, d);
                            f.all_reduce_host_f32(r, &mut ao).unwrap();
                            for i in 0..seq {
                                rms_norm(&ao[i * d..(i + 1) * d], &layer.post_attn_norm, eps, &mut tmp);
                                for j in 0..d { h[i * d + j] += tmp[j]; }
                            }
                            // Pre-FFN norm -> col-parallel gate/up -> GeGLU -> row-parallel down -> all-reduce -> post_ffn_norm -> residual * layer_scalar
                            for i in 0..seq { rms_norm(&h[i * d..(i + 1) * d], &layer.pre_ffn_norm, eps, &mut xn[i * d..(i + 1) * d]); }
                            let wg_l = slice_rows(&layer.w_gate, d, c0, cn);
                            let wu_l = slice_rows(&layer.w_up, d, c0, cn);
                            let wd_l = slice_cols(&layer.w_down, d, inter, c0, cn);
                            let g = matmul_nt(&xn, seq, d, &wg_l, cn);
                            let u = matmul_nt(&xn, seq, d, &wu_l, cn);
                            let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| gelu_pytorch_tanh(a) * b).collect();
                            let mut mlp = matmul_nt(&act, seq, cn, &wd_l, d);
                            f.all_reduce_host_f32(r, &mut mlp).unwrap();
                            for i in 0..seq {
                                rms_norm(&mlp[i * d..(i + 1) * d], &layer.post_ffn_norm, eps, &mut tmp);
                                for j in 0..d { h[i * d + j] = (h[i * d + j] + tmp[j]) * layer.layer_scalar; }
                            }
                        }
                        // Vocab-parallel LM head + softcap + all-gather last row
                        for i in 0..seq { rms_norm(&h[i * d..(i + 1) * d], &m.final_norm, eps, &mut xn[i * d..(i + 1) * d]); }
                        let wl_l = slice_rows(&m.lm_head, d, v0, vn);
                        let mut local_last = matmul_nt(&xn[(seq - 1) * d..], 1, d, &wl_l, vn);
                        for x in &mut local_last { *x = softcap(*x, 30.0); }
                        f.all_gather_host_f32(r, &local_last).unwrap()
                    })
                }).collect();
                let outs: Vec<Vec<f32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                // 1. Bit-identical across EVERY rank!
                for r in 1..world {
                    assert_eq!(
                        outs[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        outs[r].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "world {world}: rank {r} logits not bit-identical to rank 0"
                    );
                }
                // 2. Matches TP=1 reference!
                let ref_last = &ref_logits[(toks.len() - 1) * vocab..];
                let max_diff = outs[0].iter().zip(ref_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff < 1e-4, "world {world}: max_diff vs TP1 = {max_diff}");
            });
        }
    }
}
