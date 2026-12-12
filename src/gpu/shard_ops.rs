//! Host-side TP shard-at-load ops: `LoadShardOp`, per-family shard-factor / op selection (hy_v3, qwen), the
//! `shard_raw_*` and `host_shard_*` byte-band helpers. Twins of the GPU-side sharders in `tp_shard.rs`: the byte math must stay identical.
//! Map: `mod.rs`.

use super::*;

// -----------------------------------------------------------------------------------------------
// TP=2 SHARD-AT-LOAD (hy_v3): host-side twins of the GPU-side sharders below (`shard_nvfp4_col_segs`,
// `shard_nvfp4_row`). They run between `repack_nvfp4_mma` and the upload inside the loader, so the
// byte math is IDENTICAL to the post-load path it replaces — 16-row tile bands for column-parallel,
// per-tile k-block ranges for row-parallel. hy_v3's 169.6 GB cannot be loaded whole and sharded at
// attach; qwen families never take these (they fit, and keep the proven post-load path).
// -----------------------------------------------------------------------------------------------

/// Which shard (if any) a tensor gets at load. Mirrors `tp_shard_weights`'s per-site choices.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LoadShardOp {
    None,
    /// Column-parallel, whole-M single segment (dense FFN gate/up, quantized LM head, MoE experts).
    Col,
    /// Column-parallel over output-row segments (equal per-rank split).
    ColSegs(Vec<(usize, usize, bool)>),
    /// Column-parallel over explicit per-rank `(row_off, row_take)` slices (uneven TP=3/TP=6 splits & KV-head replication).
    ColSlices(Vec<(usize, usize)>),
    /// Row-parallel (equal per-rank K split).
    Row,
    /// Row-parallel over an explicit per-rank `(k_off, k_take)` slice (uneven TP=3/TP=6 K splits).
    RowSlice(usize, usize),
}

/// Evenly partition `total` elements (a multiple of `align`) across `world` ranks into `align`-aligned
/// contiguous spans, returning `(off, cnt)` for `rank`. Matches `(rank * total/world, total/world)`
/// bit-for-bit whenever `total % (align * world) == 0`.
pub(super) fn tile_span(total: usize, align: usize, rank: usize, world: usize) -> (usize, usize) {
    debug_assert!(align > 0 && world > 0 && rank < world && total % align == 0);
    let nb = total / align;
    let base = nb / world;
    let rem = nb % world;
    let off = (rank * base + rank.min(rem)) * align;
    let cnt = (base + usize::from(rank < rem)) * align;
    (off, cnt)
}

/// Per-rank dense-FFN intermediate span `(off, cnt)`. Uses 128-aligned partitions whenever
/// `intermediate_size % 128 == 0 && intermediate_size / 128 >= world` (unlocking TP=3 `[5888,5760,5760]`
/// and TP=6 `[2944x4,2816x2]` on 27B while staying compatible with NVFP4, OMMA-64, FP8, and FP8Blk-128),
/// falling back to exact 32-aligned equal splits or replicated `(0, intermediate_size)`.
pub(super) fn ffn_span_for(cfg: &Config, rank: usize, world: usize) -> (usize, usize) {
    let inter = cfg.intermediate_size;
    if world > 1 && inter % 128 == 0 && inter / 128 >= world {
        tile_span(inter, 128, rank, world)
    } else if world > 1 && inter % (32 * world) == 0 {
        let take = inter / world;
        (rank * take, take)
    } else {
        (0, inter)
    }
}

pub(super) fn ffn_shard_factor_for(cfg: &Config, world: usize, _mixers: bool) -> usize {
    let inter = cfg.intermediate_size;
    if world > 1 && ((inter % 128 == 0 && inter / 128 >= world) || inter % (32 * world) == 0) {
        world
    } else {
        1
    }
}

/// Per-rank full-attention `(q_span, kv_span)` as `((q0, q_cnt), (kv0, kv_cnt))`.
/// Supports:
/// 1. Equal whole-head split (`nh % w == 0 && nkv % w == 0`, e.g. TP=2/4 on 27B/9B);
/// 2. KV-head replication (`nh % w == 0 && w > nkv && w % nkv == 0`, unlocking TP=8 `3Q/1KV` on 27B and TP=4/8 on 35B);
/// 3. Uneven KV-group split (`nkv >= w && nh % nkv == 0`, unlocking TP=3 `[12,6,6]Q / [2,1,1]KV` on 27B/9B);
/// 4. Uneven Q-per-KV split with KV replication (`w > nkv && nh % nkv == 0 && nh >= w`, unlocking TP=3 `[4,4,8]Q / 1KV`
///    and TP=6 `[3,3,2,3,3,2]Q / 1KV` on Qwen4-35B `16Q/2KV`).
pub(super) fn attn_span_for(cfg: &Config, rank: usize, world: usize, mixers: bool) -> ((usize, usize), (usize, usize)) {
    let (nh, nkv) = (cfg.num_heads, cfg.num_kv_heads);
    if world > 1 && mixers && nkv > 0 && nh > 0 {
        if nh % world == 0 && nkv % world == 0 {
            let (qh, kvh) = (nh / world, nkv / world);
            return ((rank * qh, qh), (rank * kvh, kvh));
        }
        if nh % world == 0 && world > nkv && world % nkv == 0 {
            let qh = nh / world;
            let kv0 = rank / (world / nkv);
            return ((rank * qh, qh), (kv0, 1));
        }
        if nkv >= world && nh % nkv == 0 {
            let (kv0, kvc) = tile_span(nkv, 1, rank, world);
            let gqa = nh / nkv;
            return ((kv0 * gqa, kvc * gqa), (kv0, kvc));
        }
        if world > nkv && nh % nkv == 0 && nh >= world {
            let gqa = nh / nkv;
            let max_rpk = world.div_ceil(nkv);
            if gqa >= max_rpk {
                // Partition `world` ranks across `nkv` KV heads: first `world % nkv` KV heads get
                // `base + 1` ranks, remaining KV heads get `base` ranks; within each KV head split
                // its `gqa` Q heads via `tile_span`. Every rank owns 1 contiguous KV head and
                // `>= 1` contiguous Q heads (`q_cnt * head_dim` stays 16/64/128-aligned for hd >= 128).
                let base_r = world / nkv;
                let rem_r = world % nkv;
                let big_ranks = rem_r * (base_r + 1);
                let (kv_idx, sub_r, rpk) = if rank < big_ranks {
                    (rank / (base_r + 1), rank % (base_r + 1), base_r + 1)
                } else {
                    let tail = rank - big_ranks;
                    (rem_r + tail / base_r, tail % base_r, base_r)
                };
                let (sub_q0, q_cnt) = tile_span(gqa, 1, sub_r, rpk);
                return ((kv_idx * gqa + sub_q0, q_cnt), (kv_idx, 1));
            }
        }
    }
    ((0, nh), (0, nkv))
}

/// Attention factor (> 1 whenever `attn_span_for` shards Q/O across ranks).
pub(super) fn attn_shard_factor_for(cfg: &Config, world: usize, mixers: bool) -> usize {
    let (nh, nkv) = (cfg.num_heads, cfg.num_kv_heads);
    if world > 1 && mixers && nkv > 0 && nh > 0
        && ((nh % world == 0 && nkv % world == 0)
            || (nh % world == 0 && world > nkv && world % nkv == 0)
            || (nkv >= world && nh % nkv == 0)
            || (world > nkv && nh % nkv == 0 && nh >= world && (nh / nkv) >= world.div_ceil(nkv)))
    {
        world
    } else {
        1
    }
}

/// Per-rank GDN key-head span `(k0, k_cnt)` (unlocks uneven K-head grouping `[6,5,5]` at TP=3 and `[3,3,3,3,2,2]` at TP=6).
pub(super) fn gdn_k_span_for(cfg: &Config, rank: usize, world: usize, mixers: bool) -> (usize, usize) {
    let (nk, nv) = (cfg.lin_num_k_heads, cfg.lin_num_v_heads);
    if world > 1 && mixers && nk >= world && nk > 0 && nv % nk == 0 {
        tile_span(nk, 1, rank, world)
    } else {
        (0, nk)
    }
}

/// Per-rank GDN value-head span `(v0, v_cnt)` preserving the exact `nv / nk` grouping per key head.
pub(super) fn gdn_v_span_for(cfg: &Config, rank: usize, world: usize, mixers: bool) -> (usize, usize) {
    let (nk, nv) = (cfg.lin_num_k_heads, cfg.lin_num_v_heads);
    if world > 1 && mixers && nk >= world && nk > 0 && nv % nk == 0 {
        let (k0, kcnt) = tile_span(nk, 1, rank, world);
        let vpk = nv / nk;
        (k0 * vpk, kcnt * vpk)
    } else {
        (0, nv)
    }
}

/// GDN factor (fused in_proj per-head col + conv/state + out_proj row).
pub(super) fn gdn_shard_factor_for(cfg: &Config, world: usize, mixers: bool) -> usize {
    let (nk, nv) = (cfg.lin_num_k_heads, cfg.lin_num_v_heads);
    if world > 1 && mixers && nk >= world && nk > 0 && nv % nk == 0 {
        world
    } else {
        1
    }
}

/// Per-rank vocab-parallel LM-head span `(v0, v_cnt)`: equal 16-aligned split when `vocab % (16*world) == 0`
/// (TP=2/4/8 byte-identical), otherwise 128-aligned (or 16-aligned) `tile_span` (unlocks TP=3 and TP=6!).
pub(super) fn vocab_span_for(cfg: &Config, rank: usize, world: usize, mixers: bool) -> (usize, usize) {
    let v = cfg.vocab_size;
    if world > 1 && mixers {
        if v % (16 * world) == 0 {
            let take = v / world;
            return (rank * take, take);
        }
        if v % 128 == 0 && v / 128 >= world {
            return tile_span(v, 128, rank, world);
        }
        if v % 16 == 0 && v / 16 >= world {
            return tile_span(v, 16, rank, world);
        }
    }
    (0, v)
}

/// LM-head vocab-parallel factor.
pub(super) fn vocab_shard_factor_for(cfg: &Config, world: usize, mixers: bool) -> usize {
    let v = cfg.vocab_size;
    if world > 1 && mixers
        && (v % (16 * world) == 0
            || (v % 128 == 0 && v / 128 >= world)
            || (v % 16 == 0 && v / 16 >= world))
    {
        world
    } else {
        1
    }
}

/// MoE expert-band factor (the stacked [ne·M_e, K] column band). Gated on `mixers` — the post-load
/// path keeps the shipped flag as the outer gate for experts.
pub(super) fn experts_shard_factor_for(cfg: &Config, world: usize, mixers: bool) -> usize {
    if world > 1 && mixers && cfg.num_experts % world == 0 { world } else { 1 }
}

/// 2D Inner-TP × EP MoE partition `(ep_world, it_world, (e0, e1), (ni0, ni1))` for formats that
/// support independent `ni_align`-aligned inner-channel slicing (`Asym-TFQ5` and per-expert
/// ModelOpt `NVFP4`, both `ni_align = 128`).
///
/// Prefers Inner-TP over EP to eliminate routed-expert straggler imbalance:
///   - `TP=2` (`ne=256, ni=512`): `it=2 × ep=1` (`e=[0..256), ni=256` — 0 stragglers)
///   - `TP=3` (`ne=256, ni=512`): `it=1 × ep=3` (`e=[86,85,85], ni=512` — 3× sharded)
///   - `TP=4` (`ne=256, ni=512`): `it=4 × ep=1` (`e=[0..256), ni=128` — 0 stragglers)
///   - `TP=6` (`ne=256, ni=512`): `it=2 × ep=3` (`e=[86,85,85], ni=256` — 6× sharded)
///   - `TP=8` (`ne=256, ni=512`): `it=4 × ep=2` (`e=[128,128], ni=128` — 8× sharded, 2-way EP)
pub(crate) fn moe_2d_span_for(
    num_experts: usize,
    moe_ni: usize,
    ni_align: usize,
    rank: usize,
    world: usize,
    mixers: bool,
) -> (usize, usize, (usize, usize), (usize, usize)) {
    if world <= 1 || !mixers || num_experts == 0 {
        return (1, 1, (0, num_experts), (0, moe_ni));
    }
    let mut best_it = 1usize;
    if ni_align > 0 && moe_ni >= ni_align && moe_ni % ni_align == 0 {
        for it in 1..=world {
            if world % it == 0
                && moe_ni % (ni_align * it) == 0
                && num_experts >= world / it
            {
                best_it = it;
            }
        }
    }
    let ep_world = world / best_it;
    if num_experts < ep_world {
        return (1, 1, (0, num_experts), (0, moe_ni));
    }
    let ep_rank = rank / best_it;
    let it_rank = rank % best_it;
    let (e0, e_cnt) = tile_span(num_experts, 1, ep_rank, ep_world);
    let ni_cnt = moe_ni / best_it;
    let ni0 = it_rank * ni_cnt;
    (ep_world, best_it, (e0, e0 + e_cnt), (ni0, ni0 + ni_cnt))
}

/// Per-rank shared-expert intermediate span `(s0, s_cnt)`. Equal 16-aligned split when
/// `si % (16*world) == 0` (TP=2/4/8 byte-identical), otherwise 32-aligned `tile_span`
/// (unlocks TP=3 `[192,160,160]` and TP=6 `[96×4,64×2]` on `si=512`).
pub(super) fn shared_expert_span_for(cfg: &Config, rank: usize, world: usize, mixers: bool) -> (usize, usize) {
    let si = cfg.shared_expert_intermediate_size;
    if world > 1 && mixers && si > 0 {
        if si % (16 * world) == 0 {
            let take = si / world;
            return (rank * take, take);
        }
        if si % 32 == 0 && si / 32 >= world {
            return tile_span(si, 32, rank, world);
        }
    }
    (0, si)
}

/// E8 shared-expert factor (the fused [2·si, h] gate+up col + [h, si] down row).
pub(super) fn shared_expert_shard_factor_for(cfg: &Config, world: usize, mixers: bool) -> usize {
    let si = cfg.shared_expert_intermediate_size;
    if world > 1 && mixers && si > 0 && (si % (16 * world) == 0 || (si % 32 == 0 && si / 32 >= world)) {
        world
    } else {
        1
    }
}

/// True iff every rank's E8 shared-expert `(s0, scnt)` span is 128-aligned (required by `W::Fp8Blk`
/// 128×128 block-scale slicing; false on Qwen4 `si=512` at TP=3/6/8 where `Fp8Blk` stays replicated).
pub(super) fn shared_expert_blk_aligned(cfg: &Config, world: usize, mixers: bool) -> bool {
    world > 1 && (0..world).all(|r| {
        let (s0, scnt) = shared_expert_span_for(cfg, r, world, mixers);
        s0 % 128 == 0 && scnt % 128 == 0
    })
}

/// True iff every rank's E8 shared-expert `(s0, scnt)` span is 32-aligned (required by NVFP4 `RowSlice`).
pub(super) fn shared_expert_nvfp4_aligned(cfg: &Config, world: usize, mixers: bool) -> bool {
    world > 1 && (0..world).all(|r| {
        let (s0, scnt) = shared_expert_span_for(cfg, r, world, mixers);
        s0 % 32 == 0 && scnt % 32 == 0
    })
}

/// Key for the parallel-assembly results map: the `gwn` name-group joined by a control char that
/// never appears in tensor names. One entry per fused (or single) weight the pipeline produced.
pub(super) fn akey(names: &[String]) -> String { names.join("\u{1f}") }

/// hy_v3 main-layer stacked expert tensor? (`model.layers.<i>.mlp.experts.*`, i < num_layers).
/// The MTP block at `model.layers.80` is deliberately excluded — the loader skips it wholesale.
pub(super) fn is_hy3_main_expert(stem: &str, cfg: &Config) -> bool {
    let Some(rest) = stem.strip_prefix("model.layers.") else { return false };
    let Some((idx, tail)) = rest.split_once('.') else { return false };
    let Ok(i) = idx.parse::<usize>() else { return false };
    i < cfg.num_layers && tail.starts_with("mlp.experts.")
}

/// The load-time shard for a tensor, derived from its name(s) — the loader's `gwn` sees exactly
/// what the site requested (one name, or the three q/k/v names of a fused attention qkv).
/// Only ever called with `sal.is_some()` (hy_v3 + TP + mixer sharding); anything the plan does
/// NOT shard (router, embed, norms, expert_bias, bf16 LM head) maps to `None` and stays
/// replicated on both ranks. `quantized` tells it the tensor's actual format (the LM head
/// shards only when quantized — attach_tp's rule; hy_v3's is bf16 and stays whole).
///
/// E8 (revised, shared expert only): the shared_mlp gate/up/down are sharded like dense L0 —
/// the FUSED [2·si, h] gate+up column-parallel, the down row-parallel — so each rank reads HALF
/// the shared weights and the rank-local partial folds into the (already paid) MoE all-reduce
/// (moe_batch's fold_shared path, composed with E12's fold). The fused gate+up cannot take a
/// plain M-split (rank 0 would get all gates, rank 1 all ups, breaking the gate[i]·up[i] pairing
/// SiLU needs), so the ColSegs split PAIRS the rows: rank r keeps gate rows [r·si/2, (r+1)·si/2)
/// AND up rows [si + r·si/2, si + (r+1)·si/2) — one rank owns gate[i]·up[i] for its i-half, and
/// the local tensor is the standard [gate_local | up_local] fused layout with si_local = si/2.
/// --e8-no-shard=1 restores the replicated shared expert (the fold then runs the replicated
/// path — byte-identical to the pre-E8 bf16 output).
pub(super) fn hy3_load_shard_op(names: &[String], cfg: &Config, quantized: bool, world: usize) -> LoadShardOp {
    // E8 escape: --e8-no-shard=1 keeps the shared expert replicated (byte-identical path).
    let e8_on = crate::opts::var(crate::opt!("e8-no-shard")).map_or(true, |v| v != "1");
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    // The MTP block (layers.num_layers) is REPLICATED under TP — barrier-free drafting requires
    // full-width weights on both ranks, so no shard op applies to it.
    let layer_idx = names[0].trim_start_matches("model.layers.").split('.').next()
        .and_then(|i| i.parse::<usize>().ok());
    if layer_idx.map_or(false, |i| i >= cfg.num_layers) { return LoadShardOp::None; }
    // Fused attention qkv: [q (nh·hd·qmul) | k (nkv·hd) | v (nkv·hd)] — head-split per segment.
    // Replicate (None) when the head counts do not divide `world` (kv_heads=2 at world=4).
    if names.len() == 3 && names[0].starts_with("model.layers.")
        && names[0].ends_with("self_attn.q_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
        return LoadShardOp::ColSegs(vec![
            (0, nh * hd * qmul, true),
            (nh * hd * qmul, nkv * hd, true),
            (nh * hd * qmul + nkv * hd, nkv * hd, true)]);
    }
    // E8: the SHARED expert's FUSED gate+up ([gate (si) | up (si)] rows, fused by the loader from
    // the two names) — column-parallel with PAIRED segments so gate[i]·up[i] stay on one rank
    // (see the fn comment). The local tensor keeps the fused layout with si_local = si/world rows of
    // gate + si/world of up. Quantized only: the bf16 loader path cannot slice.
    if e8_on && quantized && names.len() == 2
        && names[0].ends_with("mlp.shared_mlp.gate_proj.weight") {
        if shared_expert_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let si = cfg.shared_expert_intermediate_size;
        return LoadShardOp::ColSegs(vec![(0, si, true), (si, si, true)]);
    }
    if names.len() != 1 { return LoadShardOp::None; }
    let n = &names[0];
    if !n.starts_with("model.layers.") {
        // Outside the layer stack: a QUANTIZED LM head shards vocab-parallel (attach_tp's rule);
        // the hy3 recipe keeps it bf16, so it stays replicated here.
        if n == "lm_head.weight" && quantized && vocab_shard_factor_for(cfg, world, true) > 1 {
            return LoadShardOp::Col;
        }
        return LoadShardOp::None;
    }
    if n.ends_with("self_attn.o_proj.weight") {
        return if attn_shard_factor_for(cfg, world, true) > 1 { LoadShardOp::Row } else { LoadShardOp::None };
    }
    if n.ends_with(".mlp.gate_proj.weight") || n.ends_with(".mlp.up_proj.weight") {
        return if ffn_shard_factor_for(cfg, world, false) > 1 { LoadShardOp::Col } else { LoadShardOp::None };
    }
    if n.ends_with(".mlp.down_proj.weight") {
        return if ffn_shard_factor_for(cfg, world, false) > 1 { LoadShardOp::Row } else { LoadShardOp::None };
    }
    // E8: the shared expert's DOWN is row-parallel (each rank computes 1/world of the shared output's
    // K). Quantized only; --e8-no-shard=1 keeps it replicated too.
    if e8_on && quantized && n.ends_with("mlp.shared_mlp.down_proj.weight") {
        return if shared_expert_shard_factor_for(cfg, world, true) > 1 { LoadShardOp::Row } else { LoadShardOp::None };
    }
    if n.contains("linear_attn") {
        panic!("shard-at-load: GDN mixer sharding is not implemented at load (hy_v3 has none — \
                this is a qwen tensor reaching the hy3-only path; use the post-load shard)");
    }
    LoadShardOp::None   // router, embed, norms, expert_bias: replicated
}

/// TP=2 shard-at-load op for the QWEN family (the hy_v3 twin is `hy3_load_shard_op`). Mirrors
/// attach_tp's `tp_shard_weights` site map so the loader's host-side slicing is byte-identical
/// to the in-place shard it replaces: dense FFN gate/up col-parallel + down row-parallel; MoE
/// experts col (the contiguous expert band); fused attention qkv per-head col-segs + o_proj row;
/// fused GDN in_proj per-head col-segs + out_proj row; the LM head vocab-parallel (quantized);
/// everything else (router, shared expert, norms, embed, the MTP head) replicated.
pub(crate) fn qwen_load_shard_op(names: &[String], cfg: &Config, quantized: bool, world: usize) -> LoadShardOp {
    qwen_load_shard_op_rank(names, cfg, quantized, 0, world)
}

pub(crate) fn qwen_load_shard_op_rank(names: &[String], cfg: &Config, quantized: bool, rank: usize, world: usize) -> LoadShardOp {
    let op = qwen_load_shard_op_inner(names, cfg, quantized, rank, world);
    if crate::opts::var(crate::opt!("load-shard-trace")).is_ok() {
        eprintln!("[shard-op] names0={} n_names={} quant={} rank={rank} world={} -> {:?}",
                  names[0], names.len(), quantized, world, op);
    }
    op
}

fn qwen_load_shard_op_inner(names: &[String], cfg: &Config, quantized: bool, rank: usize, world: usize) -> LoadShardOp {
    // Load-time slicing only operates on quantized tensors; BF16 (`--dense-dtype bf16` / raw BF16)
    // stays replicated at load rather than panicking in the bf16 assembly arm.
    if !quantized { return LoadShardOp::None; }
    let e8_on = crate::opts::var(crate::opt!("e8-no-shard")).map_or(true, |v| v != "1");
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let n = &names[0];
    // The MTP head is REPLICATED under TP (barrier-free drafting needs full-width weights).
    if n.starts_with("mtp.") { return LoadShardOp::None; }
    // Fused attention qkv: [q (nh·hd·qmul) | k (nkv·hd) | v (nkv·hd)] — head-split / KV-replicated per `attn_span_for`.
    if names.len() == 3 && n.ends_with("self_attn.q_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
        let ((q0, qcnt), (kv0, kvcnt)) = attn_span_for(cfg, rank, world, true);
        let q_full = nh * hd * qmul;
        let kv_full = nkv * hd;
        return LoadShardOp::ColSlices(vec![
            (q0 * hd * qmul, qcnt * hd * qmul),
            (q_full + kv0 * hd, kvcnt * hd),
            (q_full + kv_full + kv0 * hd, kvcnt * hd),
        ]);
    }
    // Split quantized attention projections (mixed CHALICE-NVFP4 + Gold-BF16 QDA fallback, e.g. VeloQ1):
    if names.len() == 1 && n.ends_with("self_attn.q_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
        let ((q0, qcnt), _) = attn_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(q0 * hd * qmul, qcnt * hd * qmul)]);
    }
    if names.len() == 1 && (n.ends_with("self_attn.k_proj.weight") || n.ends_with("self_attn.v_proj.weight")) {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (_, (kv0, kvcnt)) = attn_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(kv0 * hd, kvcnt * hd)]);
    }
    // E8: fused Qwen shared_expert gate+up ([gate (si) | up (si)] -> paired local slices).
    if e8_on && names.len() == 2 && n.ends_with(".mlp.shared_expert.gate_proj.weight") {
        if shared_expert_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let si = cfg.shared_expert_intermediate_size;
        let (s0, scnt) = shared_expert_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(s0, scnt), (si + s0, scnt)]);
    }
    // E8: unfused Qwen shared_expert gate/up (mixed-dtype QDA layers such as VeloQ1 NVFP4+FP8/BF16).
    if e8_on && names.len() == 1
        && (n.ends_with(".mlp.shared_expert.gate_proj.weight")
            || n.ends_with(".mlp.shared_expert.up_proj.weight"))
    {
        if shared_expert_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (s0, scnt) = shared_expert_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(s0, scnt)]);
    }
    // Fused GDN in_proj: [qkv | z | b | a] — per-head col-slices via `gdn_k_span_for`/`gdn_v_span_for`; b/a whole.
    if names.len() == 4 && n.ends_with("linear_attn.in_proj_qkv.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (lin_nv, kd, vd) = (cfg.lin_num_v_heads, cfg.lin_k_dim, cfg.lin_v_dim);
        let (kdim, vdim) = (cfg.key_dim(), cfg.value_dim());
        let cdim = kdim * 2 + vdim;
        let (k0, kcnt) = gdn_k_span_for(cfg, rank, world, true);
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![
            (k0 * kd, kcnt * kd),
            (kdim + k0 * kd, kcnt * kd),
            (2 * kdim + v0 * vd, vcnt * vd),
            (cdim + v0 * vd, vcnt * vd),
            (cdim + vdim, lin_nv),
            (cdim + vdim + lin_nv, lin_nv),
        ]);
    }
    if n.ends_with("linear_attn.in_proj_qkv.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (kd, vd) = (cfg.lin_k_dim, cfg.lin_v_dim);
        let kdim = cfg.key_dim();
        let (k0, kcnt) = gdn_k_span_for(cfg, rank, world, true);
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![
            (k0 * kd, kcnt * kd),
            (kdim + k0 * kd, kcnt * kd),
            (2 * kdim + v0 * vd, vcnt * vd),
        ]);
    }
    if n.ends_with("linear_attn.in_proj_z.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(v0 * cfg.lin_v_dim, vcnt * cfg.lin_v_dim)]);
    }
    // ModelOpt per-expert NVFP4 fused gate_up (`names = [e0.gate, e0.up, e1.gate, e1.up, ...]`)
    // and down (`names = [e0.down, e1.down, ...]`): 2D Inner-TP slices `[ni0..ni1)` inside each expert.
    if names.len() >= 2 && n.contains(".mlp.experts.") && n.ends_with(".gate_proj.weight") {
        let (_ep_w, it_w, _es, (ni0, ni1)) = moe_2d_span_for(cfg.num_experts, cfg.moe_intermediate_size, 128, rank, world, true);
        if it_w > 1 {
            let mi = cfg.moe_intermediate_size;
            let ni_cnt = ni1 - ni0;
            let mut slices = Vec::with_capacity(names.len());
            for idx in 0..names.len() {
                slices.push((idx * mi + ni0, ni_cnt));
            }
            return LoadShardOp::ColSlices(slices);
        }
        return LoadShardOp::None;
    }
    if names.len() >= 1 && n.contains(".mlp.experts.") && n.ends_with(".down_proj.weight") {
        let (_ep_w, it_w, _es, (ni0, ni1)) = moe_2d_span_for(cfg.num_experts, cfg.moe_intermediate_size, 128, rank, world, true);
        if it_w > 1 {
            return LoadShardOp::RowSlice(ni0, ni1 - ni0);
        }
        return LoadShardOp::None;
    }
    if names.len() != 1 { return LoadShardOp::None; }
    if n == "lm_head.weight" {
        if vocab_shard_factor_for(cfg, world, true) > 1 {
            let (v0, vcnt) = vocab_span_for(cfg, rank, world, true);
            return LoadShardOp::ColSlices(vec![(v0, vcnt)]);
        }
        return LoadShardOp::None;
    }
    if n.ends_with("embed_tokens.weight") { return LoadShardOp::None; }
    if n.ends_with("self_attn.o_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) > 1 {
            let ((q0, qcnt), _) = attn_span_for(cfg, rank, world, true);
            return LoadShardOp::RowSlice(q0 * hd, qcnt * hd);
        }
        return LoadShardOp::None;
    }
    if n.ends_with("linear_attn.out_proj.weight") {
        if gdn_shard_factor_for(cfg, world, true) > 1 {
            let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
            return LoadShardOp::RowSlice(v0 * cfg.lin_v_dim, vcnt * cfg.lin_v_dim);
        }
        return LoadShardOp::None;
    }
    if n.contains(".mlp.experts.gate_up_proj.weight") || n.contains(".mlp.experts.down_proj.weight") {
        return if experts_shard_factor_for(cfg, world, true) > 1 { LoadShardOp::Col } else { LoadShardOp::None };
    }
    if e8_on && n.ends_with(".mlp.shared_expert.down_proj.weight") {
        if shared_expert_shard_factor_for(cfg, world, true) > 1 {
            let (s0, scnt) = shared_expert_span_for(cfg, rank, world, true);
            return LoadShardOp::RowSlice(s0, scnt);
        }
        return LoadShardOp::None;
    }
    if n.ends_with(".mlp.gate_proj.weight") || n.ends_with(".mlp.up_proj.weight") {
        if ffn_shard_factor_for(cfg, world, false) > 1 {
            let (f0, fcnt) = ffn_span_for(cfg, rank, world);
            return LoadShardOp::ColSlices(vec![(f0, fcnt)]);
        }
        return LoadShardOp::None;
    }
    if n.ends_with(".mlp.down_proj.weight") {
        if ffn_shard_factor_for(cfg, world, false) > 1 {
            let (f0, fcnt) = ffn_span_for(cfg, rank, world);
            return LoadShardOp::RowSlice(f0, fcnt);
        }
        return LoadShardOp::None;
    }
    // router, norms, conv1d, a_log, dt_bias, expert_bias: replicated.
    LoadShardOp::None
}

/// Slice a FUSED RAW NVFP4 tensor (packed [m, k/2] + scales [m, k/16] + per-tile gs) to rank r's
/// TP shard by `op` — the RAW-side twin of the post-load repacked-layout sharders, byte-identical
/// to repacking then slicing (the 16-row-tile independence of both repacks; the OMMA shard
/// invariant is gated by the CPU test in src/mxfp4.rs). Economy mode NEEDS this: it never
/// materializes the standard MMA repack, so the old post-repack slice had nothing to slice.
pub(super) fn shard_raw_nvfp4(qw: &[u8], sc: &[u8], gsv: &[f32], m: usize, k: usize,
                   op: &LoadShardOp, rank: usize, world: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>, usize, usize) {
    let pw = k / 2;                 // packed bytes per row
    let nblk = k / 16;              // scale bytes per row
    match op {
        LoadShardOp::None => (qw.to_vec(), sc.to_vec(), gsv.to_vec(), m, k),
        LoadShardOp::Col => {
            let (r0, take) = col_band(m, rank, world);
            (qw[r0*pw..(r0+take)*pw].to_vec(), sc[r0*nblk..(r0+take)*nblk].to_vec(),
             gsv[r0/16..(r0+take)/16].to_vec(), take, k)
        }
        LoadShardOp::ColSegs(segs) => {
            let mut q = Vec::new(); let mut s = Vec::new(); let mut g = Vec::new();
            let mut mo = 0usize;
            for &(off, cnt, split) in segs {
                let take = if split { cnt / world } else { cnt };
                let r0 = off + if split { rank * take } else { 0 };
                q.extend_from_slice(&qw[r0*pw..(r0+take)*pw]);
                s.extend_from_slice(&sc[r0*nblk..(r0+take)*nblk]);
                g.extend_from_slice(&gsv[r0/16..(r0+take)/16]);
                mo += take;
            }
            (q, s, g, mo, k)
        }
        LoadShardOp::ColSlices(slices) => {
            let mut q = Vec::new(); let mut s = Vec::new(); let mut g = Vec::new();
            let mut mo = 0usize;
            for &(r0, take) in slices {
                assert!(r0 % 16 == 0 && take % 16 == 0, "nvfp4 ColSlices ({r0}, {take}) not 16-row aligned");
                q.extend_from_slice(&qw[r0*pw..(r0+take)*pw]);
                s.extend_from_slice(&sc[r0*nblk..(r0+take)*nblk]);
                g.extend_from_slice(&gsv[r0/16..(r0+take)/16]);
                mo += take;
            }
            (q, s, g, mo, k)
        }
        LoadShardOp::Row => {
            let kblk = nblk / world;
            let (kb0, kb1) = (rank * kblk, (rank + 1) * kblk);
            let mut q = Vec::with_capacity(m * (k / 2 / world));
            let mut s = Vec::with_capacity(m * kblk);
            for r in 0..m {
                q.extend_from_slice(&qw[r*pw + kb0*8..r*pw + kb1*8]);   // 16 elements = 8 packed bytes
                s.extend_from_slice(&sc[r*nblk + kb0..r*nblk + kb1]);
            }
            (q, s, gsv.to_vec(), m, k / world)   // ROW: K splits by world
        }
        &LoadShardOp::RowSlice(k0, k_take) => {
            assert!(k0 % 32 == 0 && k_take % 32 == 0, "nvfp4 RowSlice ({k0}, {k_take}) not 32-aligned");
            let (kb0, kb1) = (k0 / 16, (k0 + k_take) / 16);
            let kblk = kb1 - kb0;
            let mut q = Vec::with_capacity(m * (k_take / 2));
            let mut s = Vec::with_capacity(m * kblk);
            for r in 0..m {
                q.extend_from_slice(&qw[r*pw + kb0*8..r*pw + kb1*8]);
                s.extend_from_slice(&sc[r*nblk + kb0..r*nblk + kb1]);
            }
            (q, s, gsv.to_vec(), m, k_take)
        }
    }
}

/// The rows [r0, r0 + take) a column-parallel (`LoadShardOp::Col`) shard gives rank `rank` of `world`
/// out of `m` output rows — the ONE definition the load-time slicer (`shard_raw_nvfp4`) and the B32
/// shard shipper (`shard_plan`, pre-sliced NVFP4 expert bands) share.
pub(crate) fn col_band(m: usize, rank: usize, world: usize) -> (usize, usize) {
    let take = m / world;
    (rank * take, take)
}

/// RAW-side FP8 twin of `shard_raw_nvfp4` (data [m, k] + per-row f32 scales).
pub(super) fn shard_raw_fp8(qw: &[u8], rs: &[f32], m: usize, k: usize,
                 op: &LoadShardOp, rank: usize, world: usize) -> (Vec<u8>, Vec<f32>, usize, usize) {
    match op {
        LoadShardOp::None => (qw.to_vec(), rs.to_vec(), m, k),
        LoadShardOp::Col => {
            let take = m / world;
            let r0 = rank * take;
            (qw[r0*k..(r0+take)*k].to_vec(), rs[r0..r0+take].to_vec(), take, k)
        }
        LoadShardOp::ColSegs(segs) => {
            // per-segment slices, exactly like the NVFP4 twin (the fused FP8 qkv/in_proj)
            let mut q = Vec::new(); let mut r2 = Vec::new();
            let mut mo = 0usize;
            for &(off, cnt, split) in segs {
                let take = if split { cnt / world } else { cnt };
                let r0 = off + if split { rank * take } else { 0 };
                q.extend_from_slice(&qw[r0*k..(r0+take)*k]);
                r2.extend_from_slice(&rs[r0..r0+take]);
                mo += take;
            }
            (q, r2, mo, k)
        }
        LoadShardOp::ColSlices(slices) => {
            let mut q = Vec::new(); let mut r2 = Vec::new();
            let mut mo = 0usize;
            for &(r0, take) in slices {
                q.extend_from_slice(&qw[r0*k..(r0+take)*k]);
                r2.extend_from_slice(&rs[r0..r0+take]);
                mo += take;
            }
            (q, r2, mo, k)
        }
        LoadShardOp::Row => {
            let k0 = rank * (k / world);
            let k_local = k / world;
            let mut q = Vec::with_capacity(m * k_local);
            for r in 0..m { q.extend_from_slice(&qw[r*k + k0..r*k + k0 + k_local]); }
            (q, rs.to_vec(), m, k_local)
        }
        &LoadShardOp::RowSlice(k0, k_local) => {
            let mut q = Vec::with_capacity(m * k_local);
            for r in 0..m { q.extend_from_slice(&qw[r*k + k0..r*k + k0 + k_local]); }
            (q, rs.to_vec(), m, k_local)
        }
    }
}

/// RAW-side shard twin for Qwen block-128 FP8: slices the fused RAW [M,K] codes AND the flat
/// [(M/128)*nb_k] scale matrix, preserving the w = code·scale_inv[row-band, k-block] pairing.
/// Col/ColSegs split M → scale BANDS split (asserts 128-row alignment: a 16-row tile must never
/// straddle a band, which holds for every Qwen tensor — segment offsets are head multiples of
/// 256 and rank splits are 128-multiples). Row splits K → scale k-blocks split. Byte-identical
/// contract to shard_raw_fp8: the caller repacks to MMA order afterwards.
pub(super) fn shard_raw_fp8_blk(qw: &[u8], sc: &[f32], m: usize, k: usize, nb_k: usize,
                     op: &LoadShardOp, rank: usize, world: usize)
                     -> (Vec<u8>, Vec<f32>, usize, usize, usize) {
    let bands = m / 128;
    let seg_pick = |rows: &[(usize, usize)]| -> (Vec<u8>, Vec<f32>, usize) {
        let mut q = Vec::new(); let mut s = Vec::new(); let mut mo = 0usize;
        for &(r0, take) in rows {
            assert!(r0 % 128 == 0 && take % 128 == 0,
                    "fp8-blk shard segment (off {r0}, take {take}) not 128-aligned — tiles would straddle scale bands");
            q.extend_from_slice(&qw[r0 * k..(r0 + take) * k]);
            s.extend_from_slice(&sc[(r0 / 128) * nb_k..((r0 + take) / 128) * nb_k]);
            mo += take;
        }
        (q, s, mo)
    };
    match op {
        LoadShardOp::None => (qw.to_vec(), sc.to_vec(), m, k, nb_k),
        LoadShardOp::Col => {
            let take = m / world;
            let (q, s, mo) = seg_pick(&[(rank * take, take)]);
            (q, s, mo, k, nb_k)
        }
        LoadShardOp::ColSegs(segs) => {
            let mut rows = Vec::new();
            for &(off, cnt, split) in segs {
                let take = if split { cnt / world } else { cnt };
                let r0 = off + if split { rank * take } else { 0 };
                rows.push((r0, take));
            }
            let (q, s, mo) = seg_pick(&rows);
            (q, s, mo, k, nb_k)
        }
        LoadShardOp::ColSlices(slices) => {
            let (q, s, mo) = seg_pick(slices);
            (q, s, mo, k, nb_k)
        }
        LoadShardOp::Row => {
            assert!(nb_k % world == 0, "fp8-blk row shard: nb_k={nb_k} won't split across world {world}");
            let k0 = rank * (k / world);
            let k_local = k / world;
            let nb_local = nb_k / world;
            let kb0 = rank * nb_local;
            let mut q = Vec::with_capacity(m * k_local);
            for r in 0..m { q.extend_from_slice(&qw[r * k + k0..r * k + k0 + k_local]); }
            let mut s = Vec::with_capacity(bands * nb_local);
            for b in 0..bands { s.extend_from_slice(&sc[b * nb_k + kb0..b * nb_k + kb0 + nb_local]); }
            (q, s, m, k_local, nb_local)
        }
        &LoadShardOp::RowSlice(k0, k_local) => {
            assert!(k0 % 128 == 0 && k_local % 128 == 0, "fp8-blk RowSlice ({k0}, {k_local}) not 128-aligned");
            let kb0 = k0 / 128;
            let nb_local = k_local / 128;
            let mut q = Vec::with_capacity(m * k_local);
            for r in 0..m { q.extend_from_slice(&qw[r * k + k0..r * k + k0 + k_local]); }
            let mut s = Vec::with_capacity(bands * nb_local);
            for b in 0..bands { s.extend_from_slice(&sc[b * nb_k + kb0..b * nb_k + kb0 + nb_local]); }
            (q, s, m, k_local, nb_local)
        }
    }
}

/// Host-side twin of `shard_nvfp4_col_segs`: slice 16-row tile bands out of the MMA-repacked
/// (wt, st, gsv) triple. Returns the sharded triple + local M.
pub(crate) fn host_shard_nvfp4_col_segs(wt: &[u8], st: &[u8], gsv: &[f32], k: usize,
                             segs: &[(usize, usize, bool)], rank: usize, world: usize)
    -> (Vec<u8>, Vec<u8>, Vec<f32>, usize) {
    let nblk = k / 16;
    let qpt = nblk * 128;            // qweight bytes per output tile
    let spt = nblk * 16;             // scale bytes per output tile
    let (mut q_new, mut s_new, mut g_new) = (Vec::new(), Vec::new(), Vec::new());
    let mut m_local = 0usize;
    for &(off, cnt, split) in segs {
        assert!(off % 16 == 0, "load col-shard seg (off {off}) not tile-aligned");
        let take = if split { cnt / world } else { cnt };
        if split { assert!(cnt % (16 * world) == 0, "load col-shard seg (off {off}, cnt {cnt}) won't split at 16-row tiles across world {world}"); }
        else     { assert!(cnt % 16 == 0, "load col-shard unsplit seg (off {off}, cnt {cnt}) not tile-aligned"); }
        let tile_lo = (off + if split { rank * take } else { 0 }) / 16;
        let ntl = take / 16;
        q_new.extend_from_slice(&wt[tile_lo * qpt..(tile_lo + ntl) * qpt]);
        s_new.extend_from_slice(&st[tile_lo * spt..(tile_lo + ntl) * spt]);
        g_new.extend_from_slice(&gsv[tile_lo..tile_lo + ntl]);
        m_local += take;
    }
    (q_new, s_new, g_new, m_local)
}

/// Host-side twin of `shard_nvfp4_row`: keep k-blocks [rank·nblk/world, +nblk/world) of every output tile.
/// gs is per output tile (K-independent) → copied unchanged. Returns (wt, st, k_local).
pub(crate) fn host_shard_nvfp4_row(wt: &[u8], st: &[u8], m: usize, k: usize, rank: usize, world: usize)
    -> (Vec<u8>, Vec<u8>, usize) {
    assert!((k / 16) % world == 0 && (k / world) % 32 == 0, "load row-shard: k={k} won't split into 32-aligned slices across world {world}");
    let k_local = k / world;
    let nblk_full = k / 16;
    let nblk_local = k_local / 16;
    let tiles = m / 16;
    let kb_lo = rank * nblk_local;
    let mut q_new = Vec::with_capacity(tiles * nblk_local * 128);
    let mut s_new = Vec::with_capacity(tiles * nblk_local * 16);
    for mt in 0..tiles {
        let q_src = (mt * nblk_full + kb_lo) * 128;
        q_new.extend_from_slice(&wt[q_src..q_src + nblk_local * 128]);
        let s_src = (mt * nblk_full + kb_lo) * 16;
        s_new.extend_from_slice(&st[s_src..s_src + nblk_local * 16]);
    }
    (q_new, s_new, k_local)
}

/// Per-tensor host-side BF16 TP sharding op for stock BF16 (`Qwen/Qwen4-35B-A3B`), stock FP8
/// (`Qwen/Qwen4-35B-A3B-FP8`, whose Attention/GDN/dense layers are BF16), and `--dense-dtype bf16`.
/// Mirrors `qwen_load_shard_op_rank`'s head/channel splits for `AttnIn::Split`, `GdnIn::Split`,
/// and unfused/BF16 `shared_expert`. `lm_head.weight` is vocab-sharded separately (E7) so
/// `df2_full_head` borrow keeps working; `mtp.*`, `in_proj_b/a`, routers, norms, and embeddings stay replicated.
pub(super) fn qwen_bf16_shard_op_rank(name: &str, cfg: &Config, rank: usize, world: usize) -> LoadShardOp {
    if world <= 1 || name.starts_with("mtp.") {
        return LoadShardOp::None;
    }
    let e8_on = crate::opts::var(crate::opt!("e8-no-shard")).map_or(true, |v| v != "1");
    let hd = cfg.head_dim;
    let qmul = if cfg.attn_out_gate() { 2 } else { 1 };
    if name.ends_with(".self_attn.q_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let ((q0, qcnt), _) = attn_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(q0 * hd * qmul, qcnt * hd * qmul)]);
    }
    if name.ends_with(".self_attn.k_proj.weight") || name.ends_with(".self_attn.v_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (_, (kv0, kvcnt)) = attn_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(kv0 * hd, kvcnt * hd)]);
    }
    if name.ends_with(".self_attn.o_proj.weight") {
        if attn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let ((q0, qcnt), _) = attn_span_for(cfg, rank, world, true);
        return LoadShardOp::RowSlice(q0 * hd, qcnt * hd);
    }
    if name.ends_with(".linear_attn.in_proj_qkv.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (kd, vd) = (cfg.lin_k_dim, cfg.lin_v_dim);
        let kdim = cfg.key_dim();
        let (k0, kcnt) = gdn_k_span_for(cfg, rank, world, true);
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![
            (k0 * kd, kcnt * kd),
            (kdim + k0 * kd, kcnt * kd),
            (2 * kdim + v0 * vd, vcnt * vd),
        ]);
    }
    if name.ends_with(".linear_attn.in_proj_z.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let vd = cfg.lin_v_dim;
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(v0 * vd, vcnt * vd)]);
    }
    if name.ends_with(".linear_attn.out_proj.weight") {
        if gdn_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let vd = cfg.lin_v_dim;
        let (v0, vcnt) = gdn_v_span_for(cfg, rank, world, true);
        return LoadShardOp::RowSlice(v0 * vd, vcnt * vd);
    }
    if e8_on && (name.ends_with(".mlp.shared_expert.gate_proj.weight")
                 || name.ends_with(".mlp.shared_expert.up_proj.weight"))
    {
        if shared_expert_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (s0, scnt) = shared_expert_span_for(cfg, rank, world, true);
        return LoadShardOp::ColSlices(vec![(s0, scnt)]);
    }
    if e8_on && name.ends_with(".mlp.shared_expert.down_proj.weight") {
        if shared_expert_shard_factor_for(cfg, world, true) <= 1 { return LoadShardOp::None; }
        let (s0, scnt) = shared_expert_span_for(cfg, rank, world, true);
        return LoadShardOp::RowSlice(s0, scnt);
    }
    LoadShardOp::None
}

/// Host-side 2D BF16 row-major `[m, k]` slice for `LoadShardOp::ColSlices` / `RowSlice`.
pub(super) fn shard_bf16_2d(bv: &[half::bf16], m: usize, k: usize, op: &LoadShardOp) -> Vec<half::bf16> {
    assert_eq!(bv.len(), m * k, "shard_bf16_2d len mismatch");
    match op {
        LoadShardOp::ColSlices(slices) => {
            let total_rows: usize = slices.iter().map(|&(_, t)| t).sum();
            let mut out = Vec::with_capacity(total_rows * k);
            for &(r0, take) in slices {
                out.extend_from_slice(&bv[r0 * k..(r0 + take) * k]);
            }
            out
        }
        &LoadShardOp::RowSlice(k0, k_local) => {
            let mut out = Vec::with_capacity(m * k_local);
            for r in 0..m {
                out.extend_from_slice(&bv[r * k + k0..r * k + k0 + k_local]);
            }
            out
        }
        _ => bv.to_vec(),
    }
}

/// Host-side 2D (EP × Inner-TP) slicer for stacked 3D BF16 MoE weights:
///   - `is_gate_up == true`:  `bv` is `[ne, 2*mi, h]` → `[e1-e0, 2*(ni1-ni0), h]` (paired gate|up)
///   - `is_gate_up == false`: `bv` is `[ne, h, mi]`   → `[e1-e0, h, ni1-ni0]`
pub(super) fn shard_bf16_moe_3d(
    bv: &[half::bf16], ne: usize, mi: usize, h: usize, is_gate_up: bool,
    e0: usize, e1: usize, ni0: usize, ni1: usize,
) -> Vec<half::bf16> {
    let e_span = e1 - e0;
    let ni_local = ni1 - ni0;
    if is_gate_up {
        assert_eq!(bv.len(), ne * 2 * mi * h, "shard_bf16_moe_3d gate_up len");
        let mut out = Vec::with_capacity(e_span * 2 * ni_local * h);
        for e in e0..e1 {
            let base = e * 2 * mi * h;
            out.extend_from_slice(&bv[base + ni0 * h..base + ni1 * h]);
            out.extend_from_slice(&bv[base + (mi + ni0) * h..base + (mi + ni1) * h]);
        }
        out
    } else {
        assert_eq!(bv.len(), ne * h * mi, "shard_bf16_moe_3d down len");
        let mut out = Vec::with_capacity(e_span * h * ni_local);
        for e in e0..e1 {
            let base = e * h * mi;
            for r in 0..h {
                let row = base + r * mi;
                out.extend_from_slice(&bv[row + ni0..row + ni1]);
            }
        }
        out
    }
}

// ---- Launch-argument bit-packings (public PR #21) -------------------------------------------------
// Several kernels take a geometry tuple packed into one word (the 12-argument launch cap). The fields
// are fixed-width and the kernels unpack them with fixed masks, so a value one past its width lands in
// the NEIGHBOURING field: a wrong cache stride, i.e. reads and writes at the wrong device addresses.
// These checks were debug_assert! (compiled out of every served build); they are release asserts now,
// and each packing has ONE function so the layout and its bound cannot drift apart.
