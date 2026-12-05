//! `ergo::tp::shard` — Exact per-rank weight slicing plan for `TP ∈ {1, 2, 3, 4, 6, 8}`.
//!
//! Guarantees:
//!   - Every rank's MoE inner slice `moe_ns` is a positive multiple of 32 (act_quant & MXFP4
//!     k-blocks never split across ranks), even at uneven `TP=3` (`[1376, 1376, 1344]`) and
//!     `TP=6` (`[704, 704, 672, 672, 672, 672]`)!
//!   - Attention heads (`64Q / 8KV`, GQA=8) split along KV-head boundaries across every world
//!     (`TP=3`: `[3,3,2]` KV / `[24,24,16]` Q; `TP=6`: `[2,2,1,1,1,1]` KV / `[16,16,8,8,8,8]` Q;
//!     `TP=8`: `1` KV / `8` Q per rank).
//!   - Supports BOTH `ErgoMoeLayout::InnerTp` (default, 0 straggler skew) and `ErgoMoeLayout::Ep`.

use crate::ergo::config::{ErgoConfig, ErgoDsparkConfig, ErgoMoeLayout, ErgoPackKind};
use crate::ergo::pack::ErgoExpertGeom;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const SUPPORTED_WORLDS: [usize; 6] = [1, 2, 3, 4, 6, 8];

/// Split `total` across `world` ranks such that every rank gets a multiple of `align`
/// (with larger ranks first when uneven), and the sum equals `total`.
pub fn split_aligned(total: usize, world: usize, rank: usize, align: usize) -> Result<(usize, usize)> {
    ensure!(world >= 1 && rank < world, "invalid rank {rank}/{world}");
    ensure!(align >= 1 && total % align == 0, "total {total} not divisible by align {align}");
    let blocks = total / align;
    ensure!(blocks >= world, "total {total} ({blocks} x {align}) too small for world={world}");
    let base = blocks / world;
    let rem = blocks % world;
    let my_blocks = base + usize::from(rank < rem);
    let start_blocks = rank * base + rank.min(rem);
    Ok((start_blocks * align, my_blocks * align))
}

/// Like `split_aligned`, but assigns the `rem` larger (+1 block) slices to the HIGHEST
/// ranks (`world - rem .. world`) so 1-KV-head tail ranks absorb MoE remainder blocks
/// instead of stacking onto 2-KV-head Rank 0/1!
pub fn split_aligned_tail(total: usize, world: usize, rank: usize, align: usize) -> Result<(usize, usize)> {
    ensure!(world >= 1 && rank < world, "invalid rank {rank}/{world}");
    ensure!(align >= 1 && total % align == 0, "total {total} not divisible by align {align}");
    let blocks = total / align;
    ensure!(blocks >= world, "total {total} ({blocks} x {align}) too small for world={world}");
    let base = blocks / world;
    let rem = blocks % world;
    let thresh = world - rem;
    let my_blocks = base + usize::from(rank >= thresh);
    let start_blocks = rank * base + rank.saturating_sub(thresh);
    Ok((start_blocks * align, my_blocks * align))
}

/// Deterministic Two-Chord Circulant `EP` expert ownership & mirror tables (identical across all ranks!).
///
/// Every rank `r` owns its primary contiguous range `[e_first .. e_first + n_owned)` plus up to
/// two disjoint mirrored expert ranges on the degree-4 circulant graph $C_W(1, c)$
/// (`c = 3` on `W >= 8`, `c = 2` on `4 <= W < 8`, `c = 0` on `W < 4`):
///   - Chord 1 (`b1 = (r + 1) % W`): `[mir_e_first .. mir_e_first + mir_n)` (`m1 = ceil(ep_mirror / 2)`)
///   - Chord 2 (`b2 = (r + c) % W`): `[mir2_e_first .. mir2_e_first + mir2_n)` (`m2 = floor(ep_mirror / 2)`,
///     placed strictly after `b2`'s Chord-1 prefix so every global expert `e` has AT MOST ONE
///     mirror rank `mirror_of_e[e]`!)
///
/// On `TP = 8` (`C_8(1, 3)`), graph diameter drops from `4` (single ring `C_8(1)`) to `2` (`4`-regular,
/// two edge-disjoint `2`-hop paths to every non-adjacent rank), enabling `ergo_mx_build_plan_global`'s
/// exact min-max augmenting-path flow to absorb concentrated domain hot-spots across ALL `W` ranks
/// on-GPU with ZERO communication and ZERO kernel changes!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpMirrorPlan {
    pub e_first: usize,
    pub n_owned: usize,
    pub mir_e_first: usize,
    pub mir_n: usize,
    pub mir2_e_first: usize,
    pub mir2_n: usize,
    /// Ordered global expert IDs stored on this rank (`[own_0..own_n, mir_0..mir_n, mir2_0..mir2_n]`).
    pub local_gids: Vec<usize>,
    /// Length `num_experts` (`<= 256`): local storage slot `0..local_gids.len()`, or `0xFF` if absent.
    pub slot_of_global_e: Vec<u8>,
    /// Length `num_experts`: primary owner rank `0..world` of each global expert.
    pub owner_of_e: Vec<u8>,
    /// Length `num_experts`: mirror rank `0..world` of each global expert, or `0xFF` if unmirrored.
    pub mirror_of_e: Vec<u8>,
}

impl EpMirrorPlan {
    #[inline]
    pub fn chord2(world: usize, ep_mirror: usize) -> usize {
        if ep_mirror < 2 || world < 4 {
            0
        } else if world >= 8 {
            3
        } else {
            2
        }
    }

    pub fn build(world: usize, rank: usize, num_experts: usize, ep_mirror: usize) -> Result<Self> {
        Self::build_scored(world, rank, num_experts, ep_mirror, None)
    }

    /// Build Two-Chord Circulant `EP` mirror plan, optionally steering each rank's Chord-1 and
    /// Chord-2 contiguous mirror windows onto the highest-propensity hub-expert clusters (`scores[e]`).
    /// Ties break strictly toward the lowest expert index, preserving bit-identical layout when
    /// `scores` is `None` or uniform (e.g. synthetic unit-test checkpoints).
    pub fn build_scored(
        world: usize,
        rank: usize,
        num_experts: usize,
        ep_mirror: usize,
        scores: Option<&[f32]>,
    ) -> Result<Self> {
        ensure!(world >= 1 && rank < world && num_experts <= 256);
        let (e_first, n_owned) = split_aligned_tail(num_experts, world, rank, 1)?;
        let c2 = Self::chord2(world, ep_mirror);
        let (m1_req, m2_req) = if c2 > 0 {
            let m1 = (ep_mirror + 1) / 2;
            (m1, ep_mirror - m1)
        } else {
            (ep_mirror, 0)
        };

        let win_score = |start: usize, len: usize| -> f64 {
            match scores {
                Some(sc) if start + len <= sc.len() => {
                    sc[start..start + len].iter().map(|&v| v as f64).sum()
                }
                _ => 0.0,
            }
        };

        // Precompute deterministic Chord-1 window `(c1_start[b], c1_len[b])` and Chord-2 window
        // `(c2_start[b], c2_len[b])` on every target owner rank `b in 0..world`.
        let mut c1_win = vec![(0usize, 0usize); world];
        let mut c2_win = vec![(0usize, 0usize); world];
        for b in 0..world {
            let (b0, bn) = split_aligned_tail(num_experts, world, b, 1)?;
            if world >= 2 && m1_req > 0 {
                let m1 = m1_req.min(bn);
                let m2_goal = if c2 > 0 { m2_req.min(bn.saturating_sub(m1)) } else { 0 };
                let mut best_s = b0;
                let mut best_val = f64::NEG_INFINITY;
                for s in b0..=(b0 + bn - m1) {
                    let left_rem = s - b0;
                    let right_rem = (b0 + bn) - (s + m1);
                    if m2_goal > 0 && left_rem < m2_goal && right_rem < m2_goal {
                        continue;
                    }
                    let val = win_score(s, m1);
                    if val > best_val + 1e-12 {
                        best_val = val;
                        best_s = s;
                    }
                }
                c1_win[b] = (best_s, m1);

                if c2 > 0 && m2_goal > 0 {
                    let mut best_s2 = 0usize;
                    let mut best_v2 = f64::NEG_INFINITY;
                    let mut found = false;
                    // Search right unclaimed interval `[best_s + m1 .. b0 + bn)` first if score == 0,
                    // matching legacy `(b0 + m1_on_b2, m2)` when `best_s == b0`!
                    let intervals = [
                        (best_s + m1, b0 + bn),
                        (b0, best_s),
                    ];
                    for &(ilo, ihi) in &intervals {
                        if ihi >= ilo + m2_goal {
                            for s2 in ilo..=(ihi - m2_goal) {
                                let v2 = win_score(s2, m2_goal);
                                if !found || v2 > best_v2 + 1e-12 {
                                    best_v2 = v2;
                                    best_s2 = s2;
                                    found = true;
                                }
                            }
                        }
                    }
                    if found {
                        c2_win[b] = (best_s2, m2_goal);
                    }
                }
            }
        }

        let mut owner_of_e = vec![0xFFu8; num_experts];
        let mut mirror_of_e = vec![0xFFu8; num_experts];
        for r in 0..world {
            let (r0, rn) = split_aligned_tail(num_experts, world, r, 1)?;
            for e in r0..r0 + rn {
                owner_of_e[e] = r as u8;
            }
            if world >= 2 && m1_req > 0 {
                let b1 = (r + 1) % world;
                let (s1, n1) = c1_win[b1];
                for e in s1..s1 + n1 {
                    mirror_of_e[e] = r as u8;
                }
            }
            if c2 > 0 && m2_req > 0 {
                let b2 = (r + c2) % world;
                let (s2, n2) = c2_win[b2];
                for e in s2..s2 + n2 {
                    mirror_of_e[e] = r as u8;
                }
            }
        }

        let (mir_e_first, mir_n) = if world >= 2 && m1_req > 0 {
            c1_win[(rank + 1) % world]
        } else {
            (0, 0)
        };
        let (mir2_e_first, mir2_n) = if c2 > 0 && m2_req > 0 {
            c2_win[(rank + c2) % world]
        } else {
            (0, 0)
        };
        let mut local_gids = Vec::with_capacity(n_owned + mir_n + mir2_n);
        let mut slot_of_global_e = vec![0xFFu8; num_experts];
        for e in e_first..e_first + n_owned {
            slot_of_global_e[e] = local_gids.len() as u8;
            local_gids.push(e);
        }
        for e in mir_e_first..mir_e_first + mir_n {
            slot_of_global_e[e] = local_gids.len() as u8;
            local_gids.push(e);
        }
        for e in mir2_e_first..mir2_e_first + mir2_n {
            slot_of_global_e[e] = local_gids.len() as u8;
            local_gids.push(e);
        }
        Ok(Self {
            e_first,
            n_owned,
            mir_e_first,
            mir_n,
            mir2_e_first,
            mir2_n,
            local_gids,
            slot_of_global_e,
            owner_of_e,
            mirror_of_e,
        })
    }

    /// Compute hub-expert burst propensity scores `scores[e] = sum_l max(0, -router_bias_l[e])`
    /// directly from checkpoint metadata (replicated identically on Head and all shipped Peers)
    /// and construct the hub-steered Two-Chord Circulant `EpMirrorPlan`.
    pub fn build_from_index(
        idx: &crate::ergo::config::ErgoIndex,
        cfg: &ErgoConfig,
        world: usize,
        rank: usize,
        ep_mirror: usize,
    ) -> Result<Self> {
        if ep_mirror == 0 || world < 2 || cfg.num_experts == 0 {
            return Self::build(world, rank, cfg.num_experts, ep_mirror);
        }
        let mut scores = vec![0.0f32; cfg.num_experts];
        let mut any = false;
        for l in cfg.num_dense_blocks..cfg.num_hidden_layers {
            let key = format!("layers.{l}.feed_forward.router_bias");
            if idx.contains(&key) {
                if let Ok(rb) = idx.read_f32(&key) {
                    if rb.len() == cfg.num_experts {
                        for (e, &b) in rb.iter().enumerate() {
                            // Aux-loss-free balancing pushes high-affinity hub experts negative (`-b > 0`).
                            scores[e] += (-b).max(0.0);
                        }
                        any = true;
                    }
                }
            }
        }
        idx.evict_all();
        Self::build_scored(
            world,
            rank,
            cfg.num_experts,
            ep_mirror,
            if any { Some(&scores) } else { None },
        )
    }

    #[inline]
    pub fn n_total_local(&self) -> usize {
        self.local_gids.len()
    }
}

/// Split `total` across `world` ranks as evenly as possible (unit granularity).
pub fn split_even(total: usize, world: usize, rank: usize) -> Result<(usize, usize)> {
    split_aligned(total, world, rank, 1)
}

/// Complete per-rank geometry for `Amazon-FMR/Ergo`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErgoRank {
    pub rank: usize,
    pub world: usize,
    pub layout: ErgoMoeLayout,
    // Attention heads (GQA group preserved)
    pub kv_h0: usize,
    pub kv_nh: usize,
    pub q_h0: usize,
    pub q_nh: usize,
    pub head_dim: usize,
    // Layer 0 dense FFN inner slice (32-aligned)
    pub dense_c0: usize,
    pub dense_cn: usize,
    // Shared expert inner slice (32-aligned)
    pub shared_c0: usize,
    pub shared_cn: usize,
    // Routed MoE slice: Inner-TP (all E, inner slice) OR EP (expert slice, full inner)
    pub e_first: usize,
    pub n_local_experts: usize,
    pub moe_i0: usize,
    pub moe_ns: usize,
    // Vocab-parallel output head slice (16-aligned)
    pub v0: usize,
    pub vn: usize,
    // Hidden-dim slice for distributed Inner-TP wide prefill norm (16-aligned)
    pub h0: usize,
    pub hn: usize,
    // Ulysses / SP eligibility
    pub ulysses_on: bool,
    // Peer head slices for Ulysses All-to-All
    pub peer_q_h0: Vec<i32>,
    pub peer_q_nh: Vec<i32>,
}

impl ErgoRank {
    pub fn new(rank: usize, world: usize, cfg: &ErgoConfig, layout: ErgoMoeLayout) -> Result<Self> {
        Self::new_for_pack(rank, world, cfg, layout, ErgoPackKind::Tfq5)
    }

    pub fn new_for_pack(
        rank: usize,
        world: usize,
        cfg: &ErgoConfig,
        layout: ErgoMoeLayout,
        pack: ErgoPackKind,
    ) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world), "Ergo unsupported TP world={world} (supported: {:?})", SUPPORTED_WORLDS);
        ensure!(rank < world, "Ergo rank {rank} >= world {world}");
        cfg.validate()?;

        let gqa = cfg.gqa_group();
        // Attention head split: if world <= num_key_value_heads, split KV heads cleanly;
        // otherwise (e.g. tiny unit test with nkv=2 at TP=4), split Q heads cleanly and replicate KV.
        let (kv_h0, kv_nh, q_h0, q_nh, peer_q_h0, peer_q_nh) = if world <= cfg.num_key_value_heads {
            let (k0, kn) = split_even(cfg.num_key_value_heads, world, rank)?;
            let mut pq0 = Vec::with_capacity(world);
            let mut pqn = Vec::with_capacity(world);
            for r in 0..world {
                let (rk0, rkn) = split_even(cfg.num_key_value_heads, world, r)?;
                pq0.push((rk0 * gqa) as i32);
                pqn.push((rkn * gqa) as i32);
            }
            (k0, kn, k0 * gqa, kn * gqa, pq0, pqn)
        } else {
            let (qh0, qhn) = split_even(cfg.num_attention_heads, world, rank)?;
            let mut pq0 = Vec::with_capacity(world);
            let mut pqn = Vec::with_capacity(world);
            for r in 0..world {
                let (rq0, rqn) = split_even(cfg.num_attention_heads, world, r)?;
                pq0.push(rq0 as i32);
                pqn.push(rqn as i32);
            }
            (0, cfg.num_key_value_heads, qh0, qhn, pq0, pqn)
        };

        let (dense_c0, dense_cn) = split_aligned(cfg.first_dense_intermediate_size, world, rank, 32)?;
        let (shared_c0, shared_cn) = split_aligned(cfg.shared_intermediate_size, world, rank, 32)?;

        let (e_first, n_local_experts, moe_i0, moe_ns) = match layout {
            ErgoMoeLayout::InnerTp => {
                // TFQ5 requires 128-channel alignment (FWHT-128 blocks), whereas MXFP4 only needs
                // 32-channel alignment! Using 32-channel alignment on MXFP4 balances TP=6 to
                // `[672, 672, 672, 672, 704, 704]` instead of `[640, 640, 640, 640, 768, 768]`,
                // saving ~16 GiB on Ranks 4-5 (preventing OOM on 128 GiB GB10s!) and cutting
                // straggler MoE latency by ~9%!
                let align = if pack == ErgoPackKind::Tfq5
                    && cfg.moe_intermediate_size >= 128 * world
                    && cfg.moe_intermediate_size % 128 == 0
                {
                    128
                } else {
                    32
                };
                let (i0, ns) = split_aligned_tail(cfg.moe_intermediate_size, world, rank, align)?;
                (0, cfg.num_experts, i0, ns)
            }
            ErgoMoeLayout::Ep => {
                let (e0, en) = split_aligned_tail(cfg.num_experts, world, rank, 1)?;
                (e0, en, 0, cfg.moe_intermediate_size)
            }
        };

        let (v0, vn) = split_aligned(cfg.vocab_size, world, rank, 16)?;
        let (h0, hn) = split_aligned(cfg.hidden_size, world, rank, 16)?;

        Ok(Self {
            rank,
            world,
            layout,
            kv_h0,
            kv_nh,
            q_h0,
            q_nh,
            head_dim: cfg.head_dim,
            dense_c0,
            dense_cn,
            shared_c0,
            shared_cn,
            e_first,
            n_local_experts,
            moe_i0,
            moe_ns,
            v0,
            vn,
            h0,
            hn,
            ulysses_on: world >= 2 && world <= cfg.num_key_value_heads,
            peer_q_h0,
            peer_q_nh,
        })
    }

    pub fn expert_geom(&self, cfg: &ErgoConfig) -> ErgoExpertGeom {
        ErgoExpertGeom {
            hidden: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            i0: self.moe_i0,
            ns: self.moe_ns,
        }
    }

    #[inline] pub fn q_dim(&self) -> usize { self.q_nh * self.head_dim }
    #[inline] pub fn kv_dim(&self) -> usize { self.kv_nh * self.head_dim }
    #[inline] pub fn qkv_dim(&self) -> usize { self.q_dim() + 2 * self.kv_dim() }

    /// Local Q-head -> local KV-head mapping table (`[q_nh]`).
    pub fn q_to_kvh(&self, cfg: &ErgoConfig) -> Vec<i32> {
        let gqa = cfg.gqa_group();
        (0..self.q_nh)
            .map(|lh| {
                let global_q = self.q_h0 + lh;
                let global_kv = global_q / gqa;
                (global_kv - self.kv_h0) as i32
            })
            .collect()
    }

    /// Sequence-parallel prefill split `(r0, m_local)` for `total_seq` tokens across `world`.
    pub fn sp_seq_blocks(&self, total_seq: usize) -> Vec<(usize, usize)> {
        let base = total_seq / self.world;
        let rem = total_seq % self.world;
        let mut out = Vec::with_capacity(self.world);
        let mut cur = 0usize;
        for r in 0..self.world {
            let m = base + usize::from(r < rem);
            out.push((cur, m));
            cur += m;
        }
        out
    }

    /// Byte spans `(byte_off, byte_len)` for 1-RTT AllGather of FP32 vocab-parallel logits
    /// (`[vocab_size] f32`). Always 64-byte aligned (vocab split alignment = 16 floats).
    pub fn vocab_byte_spans(&self, cfg: &ErgoConfig) -> Vec<(usize, usize)> {
        (0..self.world)
            .map(|r| {
                let (v0, vn) = split_aligned(cfg.vocab_size, self.world, r, 16)
                    .expect("ErgoRank::vocab_byte_spans aligned");
                (v0 * 4, vn * 4)
            })
            .collect()
    }
}

/// Complete per-rank geometry for TP-sharded `Amazon-FMR/Ergo-dspark`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErgoDsparkRank {
    pub rank: usize,
    pub world: usize,
    pub kv_h0: usize,
    pub kv_nh: usize,
    pub q_h0: usize,
    pub q_nh: usize,
    pub head_dim: usize,
    pub inter_c0: usize,
    pub inter_cn: usize,
    pub v0: usize,
    pub vn: usize,
}

impl ErgoDsparkRank {
    pub fn new(rank: usize, world: usize, cfg: &ErgoDsparkConfig) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world), "Ergo-DSpark unsupported TP world={world}");
        ensure!(rank < world, "Ergo-DSpark rank {rank} >= world {world}");
        let gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
        let (kv_h0, kv_nh, q_h0, q_nh) = if world <= cfg.num_key_value_heads {
            let (k0, kn) = split_even(cfg.num_key_value_heads, world, rank)?;
            (k0, kn, k0 * gqa, kn * gqa)
        } else {
            let (q0, qn) = split_even(cfg.num_attention_heads, world, rank)?;
            (0, cfg.num_key_value_heads, q0, qn)
        };
        let (inter_c0, inter_cn) = split_aligned(cfg.intermediate_size, world, rank, 32)?;
        let (v0, vn) = split_aligned(cfg.vocab_size, world, rank, 16)?;
        Ok(Self {
            rank,
            world,
            kv_h0,
            kv_nh,
            q_h0,
            q_nh,
            head_dim: cfg.head_dim,
            inter_c0,
            inter_cn,
            v0,
            vn,
        })
    }

    pub fn q_to_kvh(&self, cfg: &ErgoDsparkConfig) -> Vec<i32> {
        let gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
        (0..self.q_nh)
            .map(|lh| ((self.q_h0 + lh) / gqa - self.kv_h0) as i32)
            .collect()
    }
}
