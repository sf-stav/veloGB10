//! `minicpm5::tp::shard` — Exact sharding geometry for `MiniCPM5-15B-A2.5B` AND
//! `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` across ALL 6 supported worlds:
//!   `TP ∈ {1, 2, 3, 4, 6, 8}`
//!
//! Key invariants (verified mechanically for every world):
//!   - Every dense GEMM `K` dimension (`attn_out_local`, `l0_inter_local`, `shared_inter_local`,
//!     `dwarp_inter_local`) is strictly a multiple of `32` (`K % 32 == 0` for B32 Tensor Cores!).
//!   - Attention `32Q / 2KV` splits cleanly across ALL 6 worlds:
//!       * `TP=1`: `32Q / 2KV` (`gqa=16`, power-of-2 TC!)
//!       * `TP=2`: `16Q / 1KV` (`gqa=16`, power-of-2 TC!)
//!       * `TP=3`: `Q=[12, 10, 10]` (rank 0 -> KV0, rank 1 -> KV0+KV1, rank 2 -> KV1; `nkv_local=[1, 2, 1]`)
//!       * `TP=4`: `8Q / 1KV` (`gqa=8`, power-of-2 TC! Ranks {0,1} share KV0, {2,3} share KV1 -> CP-KV=2!)
//!       * `TP=6`: `Q=[6, 6, 4, 6, 6, 4]` (`1KV` per rank — ZERO cross-KV split!)
//!       * `TP=8`: `4Q / 1KV` (`gqa=4`, power-of-2 TC! Ranks {0..3} share KV0, {4..7} share KV1 -> CP-KV=4!)
//!   - `shared_experts` (`inter=512`, `16` groups of `32`):
//!       * `TP=1`: `[512]`
//!       * `TP=2`: `[256, 256]`
//!       * `TP=3`: `[192, 160, 160]`
//!       * `TP=4`: `[128, 128, 128, 128]`
//!       * `TP=6`: `[96, 96, 96, 96, 64, 64]`
//!       * `TP=8`: `[64 × 8]`
//!   - `L0` dense & `DWarp-v1` MLP (`inter=8192`, `256` groups of `32`): balanced multiple-of-32 slices!
//!   - Routed MoE (`160` experts, `moe_ni=512`):
//!       * `DynEp` (default): all ranks hold all `160` experts (`5.2 GB`), GPU LPT splits active experts with 0 straggler!
//!       * `StaticEp`: contiguous `[e_lo, e_hi)` expert slice (`E / TP` experts per rank).
//!       * `InnerTp`: `moe_ni` sliced in 128-row TFQ5 blocks (requires `moe_ni_blks % TP == 0`, i.e., `TP ∈ {1, 2, 4}`).
//!   - Vocab-parallel `lm_head` (target & draft): balanced 16-row-aligned slices across all ranks!

use crate::minicpm5::config::{MiniCpm5Config, MiniCpm5DwarpConfig, MiniCpm5MoeLayout};
use anyhow::{bail, ensure, Result};

pub const SUPPORTED_WORLDS: &[usize] = &[1, 2, 3, 4, 6, 8];

/// Split `total` (which MUST be a multiple of `gran`) across `world` ranks into contiguous
/// multiples of `gran`, returning `(offset, len)` for `rank`.
pub fn split_aligned(total: usize, world: usize, rank: usize, gran: usize) -> Result<(usize, usize)> {
    ensure!(rank < world && world >= 1, "bad rank {rank}/{world}");
    ensure!(total % gran == 0, "total={total} not divisible by gran={gran}");
    let units = total / gran;
    ensure!(units >= world, "cannot split {units} units of {gran} across world={world}");
    let base = units / world;
    let rem = units % world;
    let u_off = rank * base + rank.min(rem);
    let u_len = base + usize::from(rank < rem);
    Ok((u_off * gran, u_len * gran))
}

/// Exact Q-head & KV-head partitioning for `32Q / 2KV` (or general `nq / nkv`) across `TP ∈ {1,2,3,4,6,8}`.
/// Returns `(q_h0, q_hn, kv_h0, kv_hn, q_to_local_kvh, cp_subgroup_rank, cp_subgroup_size)`.
pub fn split_attention_heads(
    nq: usize,
    nkv: usize,
    world: usize,
    rank: usize,
) -> Result<(usize, usize, usize, usize, Vec<i32>, usize, usize)> {
    ensure!(nq % nkv == 0 && rank < world, "bad attn split nq={nq} nkv={nkv} r={rank}/{world}");
    let gqa_global = nq / nkv;

    // Special clean split for world == 6 on nkv == 2: 3 ranks per KV head, zero cross-KV boundary!
    let (q_h0, q_hn) = if world == 6 && nkv == 2 && nq == 32 {
        // Group 0 (ranks 0,1,2) -> Q 0..16 ([6, 6, 4]), Group 1 (ranks 3,4,5) -> Q 16..32 ([6, 6, 4])
        let grp = rank / 3;
        let sub = rank % 3;
        let lens = [6usize, 6, 4];
        let offs = [0usize, 6, 12];
        (grp * 16 + offs[sub], lens[sub])
    } else if world == 3 && nq == 32 {
        // [12, 10, 10] (sum=32; all multiples of 2 so q_out_local = 2*q_hn*128 is clean!)
        let lens = [12usize, 10, 10];
        let offs = [0usize, 12, 22];
        (offs[rank], lens[rank])
    } else if nq % world == 0 {
        let per = nq / world;
        (rank * per, per)
    } else {
        let base = nq / world;
        let rem = nq % world;
        (rank * base + rank.min(rem), base + usize::from(rank < rem))
    };

    let kv_first = q_h0 / gqa_global;
    let kv_last = (q_h0 + q_hn - 1) / gqa_global;
    let kv_h0 = kv_first;
    let kv_hn = kv_last - kv_first + 1;

    let mut q_to_kvh = Vec::with_capacity(q_hn);
    for h in 0..q_hn {
        let global_h = q_h0 + h;
        let gk = global_h / gqa_global;
        q_to_kvh.push((gk - kv_h0) as i32);
    }

    // Subgroup CP-KV eligibility: when `world > nkv` and `world % nkv == 0` (TP=4 -> 2/grp, TP=6 -> 3/grp, TP=8 -> 4/grp)
    let (cp_rank, cp_size) = if world > nkv && world % nkv == 0 && kv_hn == 1 {
        let grp_sz = world / nkv;
        (rank % grp_sz, grp_sz)
    } else {
        (0, 1)
    };

    Ok((q_h0, q_hn, kv_h0, kv_hn, q_to_kvh, cp_rank, cp_size))
}

/// Complete per-rank sharding descriptor for `MiniCPM5MoEForCausalLM`.
#[derive(Clone, Debug)]
pub struct MiniCpm5Rank {
    pub rank: usize,
    pub world: usize,
    pub moe_layout: MiniCpm5MoeLayout,

    // Attention
    pub q_h0: usize,
    pub q_hn: usize,
    pub kv_h0: usize,
    pub kv_hn: usize,
    pub q_to_kvh: Vec<i32>,
    /// Power-of-2 GQA shift (`Some(2|3|4)` -> fast Flash-GQA TC kernel; `None` -> FA2/general kernel for TP=3,6).
    pub uniform_gqa_shift: Option<i32>,
    /// Subgroup CP-KV rank & group size (`4` at TP=8, `2` at TP=4, `3` at TP=6, `1` otherwise).
    pub cp_rank: usize,
    pub cp_size: usize,

    // Dense L0 MLP (`inter = 8192`)
    pub l0_i0: usize,
    pub l0_in: usize,

    // Shared Expert MLP (`inter = 512`)
    pub sh_i0: usize,
    pub sh_in: usize,

    // Routed MoE (`E = 160`, `moe_ni = 512`)
    pub e_lo: usize,
    pub e_hi: usize,
    pub moe_ni_blk_lo: usize,
    pub moe_ni_blk_hi: usize,

    // Vocab-Parallel `lm_head` & `embed_tokens`
    pub v0: usize,
    pub vn: usize,
    pub vocab_spans: Vec<(usize, usize)>,
}

impl MiniCpm5Rank {
    pub fn new(rank: usize, world: usize, cfg: &MiniCpm5Config, moe_layout: MiniCpm5MoeLayout) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world), "unsupported TP world={world}; expected one of {:?}", SUPPORTED_WORLDS);
        ensure!(rank < world, "rank {rank} >= world {world}");

        let (q_h0, q_hn, kv_h0, kv_hn, q_to_kvh, cp_rank, cp_size) =
            split_attention_heads(cfg.num_attention_heads, cfg.num_key_value_heads, world, rank)?;

        let uniform_gqa_shift = if q_hn % kv_hn == 0 {
            let gqa = q_hn / kv_hn;
            let is_uniform = (0..q_hn).all(|h| q_to_kvh[h] == (h / gqa) as i32);
            if is_uniform && (gqa == 4 || gqa == 8 || gqa == 16) {
                Some(gqa.trailing_zeros() as i32)
            } else {
                None
            }
        } else {
            None
        };

        let (l0_i0, l0_in) = split_aligned(cfg.intermediate_size, world, rank, 32)?;
        let (sh_i0, sh_in) = split_aligned(cfg.moe_intermediate_size, world, rank, 32)?;

        let full_ni_blks = cfg.moe_intermediate_size / 128;
        let (e_lo, e_hi, moe_ni_blk_lo, moe_ni_blk_hi) = match moe_layout {
            MiniCpm5MoeLayout::DynEp => (0, cfg.n_routed_experts, 0, full_ni_blks),
            MiniCpm5MoeLayout::StaticEp => {
                let (off, len) = split_aligned(cfg.n_routed_experts, world, rank, 1)?;
                (off, off + len, 0, full_ni_blks)
            }
            MiniCpm5MoeLayout::InnerTp => {
                if full_ni_blks % world != 0 {
                    bail!(
                        "--minicpm5-moe-layout inner-tp requires moe_ni_blks ({full_ni_blks}) divisible by TP={world}; use dyn-ep (default) or static-ep"
                    );
                }
                let per = full_ni_blks / world;
                (0, cfg.n_routed_experts, rank * per, (rank + 1) * per)
            }
        };

        // Vocab-parallel lm_head: 16-row aligned (`vocab_size = 130,560 = 8,160 * 16`, divisible by 1,2,3,4,6,8!)
        let v_gran = if cfg.vocab_size % 16 == 0 { 16 } else { 1 };
        let mut vocab_spans = Vec::with_capacity(world);
        for r in 0..world {
            vocab_spans.push(split_aligned(cfg.vocab_size, world, r, v_gran)?);
        }
        let (v0, vn) = vocab_spans[rank];

        Ok(Self {
            rank, world, moe_layout,
            q_h0, q_hn, kv_h0, kv_hn, q_to_kvh, uniform_gqa_shift, cp_rank, cp_size,
            l0_i0, l0_in, sh_i0, sh_in,
            e_lo, e_hi, moe_ni_blk_lo, moe_ni_blk_hi,
            v0, vn, vocab_spans,
        })
    }

    #[inline]
    pub fn n_local_experts(&self) -> usize {
        self.e_hi - self.e_lo
    }

    #[inline]
    pub fn moe_ni_local(&self) -> usize {
        (self.moe_ni_blk_hi - self.moe_ni_blk_lo) * 128
    }

    /// Deterministic LPT Dyn-EP owner assignment (EXACT CPU mirror of `mc5_moe_plan_tiles` in `40_router_dynep.cuh`!).
    pub fn dyn_ep_assign_owners(exp_cnt: &[usize], tp_size: usize) -> Vec<usize> {
        let e_cnt = exp_cnt.len();
        let mut owner = vec![usize::MAX; e_cnt];
        if tp_size <= 1 {
            for e in 0..e_cnt {
                if exp_cnt[e] > 0 { owner[e] = 0; }
            }
            return owner;
        }
        let mut active: Vec<usize> = (0..e_cnt).filter(|&e| exp_cnt[e] > 0).collect();
        active.sort_by(|&a, &b| exp_cnt[b].cmp(&exp_cnt[a]).then_with(|| a.cmp(&b)));
        let mut rload = vec![0usize; tp_size];
        for e in active {
            let mut best_r = 0;
            for r in 1..tp_size {
                if rload[r] < rload[best_r] { best_r = r; }
            }
            owner[e] = best_r;
            rload[best_r] += 8 + exp_cnt[e];
        }
        owner
    }
}

/// Complete per-rank sharding descriptor for `MiniCPM5-15B-A2.5B-DotH-DWarp-v1`.
#[derive(Clone, Debug)]
pub struct MiniCpm5DwarpRank {
    pub rank: usize,
    pub world: usize,
    pub q_h0: usize,
    pub q_hn: usize,
    pub kv_h0: usize,
    pub kv_hn: usize,
    pub q_to_kvh: Vec<i32>,
    pub uniform_gqa_shift: Option<i32>,
    pub inter0: usize,
    pub inter_n: usize,
    pub v0: usize,
    pub vn: usize,
    pub vocab_spans: Vec<(usize, usize)>,
}

impl MiniCpm5DwarpRank {
    pub fn new(rank: usize, world: usize, cfg: &MiniCpm5DwarpConfig) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world), "unsupported DWarp TP world={world}");
        ensure!(rank < world, "rank {rank} >= world {world}");
        let (q_h0, q_hn, kv_h0, kv_hn, q_to_kvh, _, _) =
            split_attention_heads(cfg.num_attention_heads, cfg.num_key_value_heads, world, rank)?;
        let uniform_gqa_shift = if q_hn % kv_hn == 0 {
            let gqa = q_hn / kv_hn;
            let is_uniform = (0..q_hn).all(|h| q_to_kvh[h] == (h / gqa) as i32);
            if is_uniform && (gqa == 4 || gqa == 8 || gqa == 16) {
                Some(gqa.trailing_zeros() as i32)
            } else {
                None
            }
        } else {
            None
        };
        let (inter0, inter_n) = split_aligned(cfg.intermediate_size, world, rank, 32)?;
        let v_gran = if cfg.vocab_size % 16 == 0 { 16 } else { 1 };
        let mut vocab_spans = Vec::with_capacity(world);
        for r in 0..world {
            vocab_spans.push(split_aligned(cfg.vocab_size, world, r, v_gran)?);
        }
        let (v0, vn) = vocab_spans[rank];
        Ok(Self {
            rank, world, q_h0, q_hn, kv_h0, kv_hn, q_to_kvh, uniform_gqa_shift,
            inter0, inter_n, v0, vn, vocab_spans,
        })
    }
}
