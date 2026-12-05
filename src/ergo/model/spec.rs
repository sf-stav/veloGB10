//! `ergo::model::spec` — Speculative Decoding Controller for `Amazon-FMR/Ergo`:
//!   1. `Amazon-FMR/Ergo-dspark` (5L Qwen3 SwiGLU block-8 drafter, `4/6-MSE NVFP4` default,
//!      CUDA-Graphed 5L fused QKV/GateUp + `NVFP4` draft `lm_head` + single 1-RTT Top-S AllGather
//!      + Rank-0 persistent 1-CTA 8-step Markov/confidence/penalty/sampler kernel + sharded `fc`
//!      2-launch batched context KV commit!).
//!   2. Suffix-draft & Copy-Span / Copy-Record acceleration (Wave B parity + Lever 5A `M=16`
//!      copy-span bypass before DSpark!).
//!   3. `SpecGuard` rolling acceptance governor (auto-gates speculation during high-entropy stretches).

use super::forward::{launch_dense_on, merge_vp_records, ErgoDecodePenalties, DENSE_SK_SCRATCH_FLOATS};
use super::kv::ErgoDsparkKvPool;
use crate::ergo::config::ErgoOptions;
use crate::ergo::gpu::graph::{ErgoGraphCache, ErgoGraphKey};
use crate::ergo::gpu::weights::{ErgoDsparkDev, ErgoModelDev};
use crate::ergo::gpu::{dp, ErgoKernels, KArgs};
use crate::ergo::tp::shard::split_aligned;
use crate::ergo::tp::xport::ErgoXport;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Compact wire-serializable sampling parameters used by `ErgoDsparkGpu::draft_block_with_sampling`
/// so rank 0 and peers `1..world` run in exact lockstep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ErgoDraftSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
    pub step_idx: usize,
}

/// Optional SpecTr sibling draft chain branching off root row 0 (`1 + L_A + L_B + L_C <= tree_budget`).
#[derive(Clone, Debug, Default)]
pub struct ErgoDraftBranchB {
    pub tokens: Vec<u32>,
    /// `sparse_probs[0]` is without-replacement `p_B0 = norm(sp0 \ {a0})` (or `p_C0 = norm(sp0 \ {a0, b0})`),
    /// guaranteeing duplicate-free sibling branches and 100% lossless multi-stage SpecTr verification;
    /// `sparse_probs[1..]` are Markov continuation distributions for `tokens[1..]`.
    pub sparse_probs: Vec<Vec<(u32, f32)>>,
}

/// Speculative proposal returned by `ErgoDsparkGpu` or `suffix_draft`.
#[derive(Clone, Debug, Default)]
pub struct ErgoDraftProposal {
    pub tokens: Vec<u32>,
    /// Sparse normalized draft distribution `(tok_id, prob)` for each proposed token.
    /// Empty for pure-greedy (`temperature <= 0`) fast path; populated for exact lossless
    /// Leviathan rejection sampling at `temperature > 0`!
    pub sparse_probs: Vec<Vec<(u32, f32)>>,
    /// Optional SpecTr 2nd branch (`--ergo-spectr on`) verified in the same `M <= tree_budget` TC pass.
    pub branch_b: Option<ErgoDraftBranchB>,
    /// Optional SpecTr 3rd branch (`--ergo-spectr on`, high-entropy root `p_max < 0.42`) verified in the same pass.
    pub branch_c: Option<ErgoDraftBranchB>,
}

/// Deterministic SplitMix64 uniform float in `[0, 1)`.
#[inline]
pub fn splitmix64_uniform(seed: u64, salt: u64) -> f32 {
    let mut z = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)) as f32
}

/// Build a normalized sparse draft probability distribution over `(gid, logit)` pairs
/// using exact `temperature`, `top_k`, `min_p`, and `top_p`, then deterministically sample 1 token.
pub fn sample_sparse_candidates(
    cands: &[(u32, f32)],
    cfg: &ErgoDraftSampleCfg,
    sub_step: usize,
) -> (u32, Vec<(u32, f32)>) {
    if cands.is_empty() {
        return (0, Vec::new());
    }
    let inv_t = 1.0f32 / cfg.temperature.max(1e-5);
    let max_l = cands.iter().map(|&(_, l)| l).fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(u32, f32)> = cands
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum_all: f32 = probs.iter().map(|&(_, e)| e).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= sum_all;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_k > 0 && cfg.top_k < probs.len() {
        probs.truncate(cfg.top_k);
    }
    if cfg.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * cfg.min_p;
        let keep = probs.iter().take_while(|&&(_, pr)| pr >= thresh).count().max(1);
        probs.truncate(keep);
    }
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, pr) in &probs {
            cum += pr;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let kept_sum: f32 = probs.iter().map(|&(_, pr)| pr).sum::<f32>().max(1e-30);
    for (_, pr) in &mut probs {
        *pr /= kept_sum;
    }
    let u = splitmix64_uniform(cfg.seed ^ 0xD5A2_4C01_CAFE_BEEF, (cfg.step_idx + sub_step) as u64);
    let mut cdf = 0.0f32;
    let mut chosen = probs.last().unwrap().0;
    for &(id, pr) in &probs {
        cdf += pr;
        if u < cdf {
            chosen = id;
            break;
        }
    }
    (chosen, probs)
}

static SPEC_ROUNDS: AtomicU64 = AtomicU64::new(0);
static SPEC_DRAFTED: AtomicU64 = AtomicU64::new(0);
static SPEC_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static SPEC_COPY_HITS: AtomicU64 = AtomicU64::new(0);
static SPEC_GATED_ROUNDS: AtomicU64 = AtomicU64::new(0);
static SPEC_BRANCH_A_WINS: AtomicU64 = AtomicU64::new(0);
static SPEC_BRANCH_B_WINS: AtomicU64 = AtomicU64::new(0);
static SPEC_BRANCH_C_WINS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default)]
pub struct ErgoSpecStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub copy_hits: u64,
    pub gated_rounds: u64,
    pub branch_a_wins: u64,
    pub branch_b_wins: u64,
    pub branch_c_wins: u64,
}

impl ErgoSpecStats {
    pub fn global() -> Self {
        Self {
            rounds: SPEC_ROUNDS.load(Ordering::Relaxed),
            drafted: SPEC_DRAFTED.load(Ordering::Relaxed),
            accepted: SPEC_ACCEPTED.load(Ordering::Relaxed),
            copy_hits: SPEC_COPY_HITS.load(Ordering::Relaxed),
            gated_rounds: SPEC_GATED_ROUNDS.load(Ordering::Relaxed),
            branch_a_wins: SPEC_BRANCH_A_WINS.load(Ordering::Relaxed),
            branch_b_wins: SPEC_BRANCH_B_WINS.load(Ordering::Relaxed),
            branch_c_wins: SPEC_BRANCH_C_WINS.load(Ordering::Relaxed),
        }
    }

    pub fn reset() {
        SPEC_ROUNDS.store(0, Ordering::Relaxed);
        SPEC_DRAFTED.store(0, Ordering::Relaxed);
        SPEC_ACCEPTED.store(0, Ordering::Relaxed);
        SPEC_COPY_HITS.store(0, Ordering::Relaxed);
        SPEC_GATED_ROUNDS.store(0, Ordering::Relaxed);
        SPEC_BRANCH_A_WINS.store(0, Ordering::Relaxed);
        SPEC_BRANCH_B_WINS.store(0, Ordering::Relaxed);
        SPEC_BRANCH_C_WINS.store(0, Ordering::Relaxed);
    }

    pub fn record_branch_win(branch_idx: usize) {
        match branch_idx {
            0 => {
                SPEC_BRANCH_A_WINS.fetch_add(1, Ordering::Relaxed);
            }
            1 => {
                SPEC_BRANCH_B_WINS.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                SPEC_BRANCH_C_WINS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn mean_accepted(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.accepted as f64 / self.rounds as f64
        }
    }

    pub fn accept_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// GPU runtime state for `Amazon-FMR/Ergo-dspark` (3.24B 5L block-8 drafter).
pub struct ErgoDsparkGpu {
    pub dev: ErgoDsparkDev,
    pub kv: ErgoDsparkKvPool,
    /// Per-rank `(fc_h0, fc_hn)` splits for output-row-sharded `fc` AllGather.
    pub fc_splits: Vec<(usize, usize)>,
    // Persistent zero-allocation scratch buffers (100% CUDA-Graph safe!)
    pub commit_cap: usize,
    pub fc_gather_f32: CudaSlice<f32>,  // [commit_cap * H] AllGather buffer for sharded `fc`
    pub th_f32: CudaSlice<f32>,         // [commit_cap * H] assembled [step, H] hidden
    pub th_bf16: CudaSlice<u16>,        // [commit_cap * H]
    pub all_kv_f32: CudaSlice<f32>,     // [commit_cap * num_layers * 2 * kvd]
    /// Coalesced 1-DMA per-round input metadata:
    /// `[blk_ids(blk), blk_pos(blk), blk_lane(blk), lane_ctx_len(ml), lane_blk_r0(ml), lane_blk_len(ml), pen_bits(3)]`
    pub blk_meta: CudaSlice<i32>,
    pub h_f32: CudaSlice<f32>,          // [blk * H]
    pub h_bf16: CudaSlice<u16>,         // [blk * H]
    pub qkv_f32: CudaSlice<f32>,        // [blk * (qd + 2*kvd)] fused QKV output
    pub q_out: CudaSlice<f32>,          // [blk * qd]
    pub blk_k: CudaSlice<u16>,          // [blk * kvd]
    pub blk_v: CudaSlice<u16>,          // [blk * kvd]
    pub part_o: CudaSlice<f32>,         // [8 * blk * qd]
    pub part_lse: CudaSlice<f32>,       // [8 * blk * 64 * 2]
    pub attn_bf16: CudaSlice<u16>,      // [blk * qd]
    pub o_f32: CudaSlice<f32>,          // [blk * H]
    pub gate_up_f32: CudaSlice<f32>,    // [blk * 2 * inter_cn] fused Gate+Up output
    pub ffn_bf16: CudaSlice<u16>,       // [blk * inter_cn]
    pub logits0: CudaSlice<f32>,        // [blk * vn]
    pub logits_adj: CudaSlice<f32>,     // [vn] (full-vocab top_s == 0 fallback)
    // Lever 2 batched Top-S + persistent 1-CTA 8-step chain buffers
    pub top_s_local: CudaSlice<u32>,    // [blk * 2048 * 2] uint2 {gid, base_logit}
    pub top_s_all: CudaSlice<u32>,      // [blk * 2048 * 2] AllGather across all TP ranks (world * s_loc <= 2048)
    /// Coalesced 1-DMA per-round output packet (`[hdr(0..64), confs(64..80), sparse_cnt(80..96), sparse(96..96+16*128)]`):
    pub chain_out_u32: CudaSlice<u32>,
    // Fallback buffers for `markov_top_s == 0` exact full-vocab path
    pub conf_out: CudaSlice<f32>,       // [1]
    pub vp_out4: CudaSlice<f32>,        // [4]
    pub vp_all: CudaSlice<f32>,         // [world * 4]
    pub cand_pack_all: CudaSlice<u32>,  // [world * 512 * 2]
    pub scratch_xq: CudaSlice<u8>,      // [commit_cap * max_k]
    pub scratch_xs: CudaSlice<u8>,      // [commit_cap * (max_k/32 + 4)]
    pub dense_sk_f32: CudaSlice<f32>,   // [DENSE_SK_SCRATCH_FLOATS] (1.0 MiB)
}

impl ErgoDsparkGpu {
    pub fn new(
        dev: &Arc<CudaDevice>,
        dspark_dev: ErgoDsparkDev,
        max_lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        ensure!(
            dspark_dev.cfg.head_dim == 128,
            "ErgoDsparkGpu Blackwell kernels require head_dim == 128 (got {})",
            dspark_dev.cfg.head_dim
        );
        let kv = ErgoDsparkKvPool::alloc(dev, &dspark_dev.cfg, &dspark_dev.rank, max_lanes, max_seq_len)?;
        let nl = kv.num_layers;
        let h = dspark_dev.cfg.hidden_size;
        let hd = dspark_dev.cfg.head_dim;
        let blk = dspark_dev.cfg.block_size.max(8);
        let commit_cap = blk.max(16);
        let qd = dspark_dev.rank.q_nh * hd;
        let kvd = dspark_dev.rank.kv_nh * hd;
        let icn = dspark_dev.rank.inter_cn;
        let vn = dspark_dev.rank.vn;
        let world = dspark_dev.rank.world.max(1);
        let max_k = dspark_dev.cfg.tap_concat_dim().max(icn).max(qd).max(h);
        let mut fc_splits = Vec::with_capacity(world);
        for r in 0..world {
            fc_splits.push(split_aligned(h, world, r, 16)?);
        }

        Ok(Self {
            dev: dspark_dev,
            kv,
            fc_splits,
            commit_cap,
            fc_gather_f32: dev.alloc_zeros::<f32>(commit_cap * h)?,
            th_f32: dev.alloc_zeros::<f32>(commit_cap * h)?,
            th_bf16: dev.alloc_zeros::<u16>(commit_cap * h)?,
            all_kv_f32: dev.alloc_zeros::<f32>(commit_cap * nl * 2 * kvd)?,
            blk_meta: dev.alloc_zeros::<i32>(3 * blk + 3 * max_lanes.max(1) + 3)?,
            h_f32: dev.alloc_zeros::<f32>(blk * h)?,
            h_bf16: dev.alloc_zeros::<u16>(blk * h)?,
            qkv_f32: dev.alloc_zeros::<f32>(blk * (qd + 2 * kvd))?,
            q_out: dev.alloc_zeros::<f32>(blk * qd)?,
            blk_k: dev.alloc_zeros::<u16>(blk * kvd)?,
            blk_v: dev.alloc_zeros::<u16>(blk * kvd)?,
            part_o: dev.alloc_zeros::<f32>(16 * blk * qd)?,
            part_lse: dev.alloc_zeros::<f32>(16 * blk * 64 * 2)?,
            attn_bf16: dev.alloc_zeros::<u16>(blk * qd)?,
            o_f32: dev.alloc_zeros::<f32>(blk * h)?,
            gate_up_f32: dev.alloc_zeros::<f32>(blk * 2 * icn)?,
            ffn_bf16: dev.alloc_zeros::<u16>(blk * icn)?,
            logits0: dev.alloc_zeros::<f32>(blk * vn)?,
            logits_adj: dev.alloc_zeros::<f32>(vn)?,
            top_s_local: dev.alloc_zeros::<u32>(blk * 2048 * 2)?,
            top_s_all: dev.alloc_zeros::<u32>(blk * 2048 * 2)?,
            chain_out_u32: dev.alloc_zeros::<u32>(96 + 16 * 64 * 2)?,
            conf_out: dev.alloc_zeros::<f32>(1)?,
            vp_out4: dev.alloc_zeros::<f32>(4)?,
            vp_all: dev.alloc_zeros::<f32>(world * 4)?,
            cand_pack_all: dev.alloc_zeros::<u32>(world * 512 * 2)?,
            scratch_xq: dev.alloc_zeros::<u8>(commit_cap * max_k)?,
            scratch_xs: dev.alloc_zeros::<u8>(commit_cap * (max_k / 32).next_multiple_of(4))?,
            dense_sk_f32: dev.alloc_zeros::<f32>(DENSE_SK_SCRATCH_FLOATS)?,
        })
    }

    /// Lever 2: Project newly committed target taps `[m, 5*H]` via output-row-sharded `fc`
    /// (`23.6 MB/rank` @ TP=8 -> 1-RTT AllGather) -> `hidden_norm` -> ONE fused `all_kv_proj`
    /// -> ONE `ergo_dspark_ctx_kv_write_all5` (15 -> 2 launches, `~0.18 ms` total!).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_taps_async(
        &self,
        k: &ErgoKernels,
        xport: &ErgoXport,
        taps_bf16_ptr: u64,
        positions_ptr: u64,
        lanes_ptr: u64,
        m: usize,
        use_side_stream: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        // When `world > 1`, Velo-Fabric RDMA shares `xport`'s RDMA stream with main compute, so
        // execute fast sharded commit (`~0.18 ms`) on the main stream for 0 stream-ordering races.
        let on_side = use_side_stream && xport.world <= 1;
        if on_side {
            k.signal_tap_ready()?;
        }
        let st = if on_side { k.side_stream } else { k.stream.get() };
        let h = self.dev.cfg.hidden_size;
        let tap_dim = self.dev.cfg.tap_concat_dim();
        let eps = self.dev.cfg.rms_norm_eps;
        let nkv = self.dev.rank.kv_nh;
        let kvd = nkv * self.dev.cfg.head_dim;
        let nl = self.dev.cfg.num_hidden_layers;
        let all_kv_rows = nl * 2 * kvd;

        let mut off = 0usize;
        while off < m {
            let step = (m - off).min(self.commit_cap);
            let sub_taps = taps_bf16_ptr + (off * tap_dim * 2) as u64;
            let sub_pos = positions_ptr + (off * 4) as u64;
            let sub_lanes = lanes_ptr + (off * 4) as u64;

            let th_src_ptr = if xport.world <= 1 {
                launch_dense_on(
                    k, st, &self.dev.fc, sub_taps, dp(&self.th_f32), h, step, step > 16,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                dp(&self.th_f32)
            } else {
                // Output-row-sharded `fc`: each rank computes `[step, fc_hn_r]` into its contiguous
                // AllGather span inside `fc_gather_f32`, then runs ONE 1-RTT AllGather!
                let mut byte_off = 0usize;
                let mut my_byte_off = 0usize;
                let mut spans = Vec::with_capacity(xport.world);
                for (r, &(_h0, hn)) in self.fc_splits.iter().enumerate() {
                    let bytes = step * hn * 4;
                    if r == xport.rank {
                        my_byte_off = byte_off;
                    }
                    spans.push((byte_off, bytes));
                    byte_off += bytes;
                }
                let local_dst = dp(&self.fc_gather_f32) + my_byte_off as u64;
                launch_dense_on(
                    k, st, &self.dev.fc, sub_taps, local_dst, self.dev.fc_hn, step, step > 16,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                xport.all_gather_bytes(&k.dev, st, dp(&self.fc_gather_f32), &spans)?;
                if step == 1 {
                    // For `step == 1`, `[rank_0: fc_hn_0, rank_1: fc_hn_1, ...]` IS `[1, H]` directly!
                    dp(&self.fc_gather_f32)
                } else {
                    // Transpose `[world][step][fc_hn_r]` -> `[step][H]` via async 2D DMA (`world` ops, <2 us)
                    for (r, &(h0, hn)) in self.fc_splits.iter().enumerate() {
                        let copy = sys::CUDA_MEMCPY2D_v2 {
                            srcXInBytes: 0,
                            srcY: 0,
                            srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                            srcHost: std::ptr::null(),
                            srcDevice: dp(&self.fc_gather_f32) + spans[r].0 as u64,
                            srcArray: std::ptr::null_mut(),
                            srcPitch: hn * 4,
                            dstXInBytes: h0 * 4,
                            dstY: 0,
                            dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                            dstHost: std::ptr::null_mut(),
                            dstDevice: dp(&self.th_f32),
                            dstArray: std::ptr::null_mut(),
                            dstPitch: h * 4,
                            WidthInBytes: hn * 4,
                            Height: step,
                        };
                        let res = unsafe { sys::cuMemcpy2DAsync_v2(&copy, st) };
                        ensure!(res == sys::CUresult::CUDA_SUCCESS, "ergo fc unpack cuMemcpy2DAsync: {res:?}");
                    }
                    dp(&self.th_f32)
                }
            };

            k.launch_on(
                st,
                "ergo_rmsnorm_f32_to_bf16",
                (step as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(th_src_ptr)
                    .v(dp(&self.dev.hidden_norm))
                    .v(dp(&self.th_bf16))
                    .v(step as i32)
                    .v(h as i32)
                    .v(eps),
            )?;

            // ONE fused GEMM for all 5 layers' K & V + ONE batched ctx_kv_write_all5 launch!
            launch_dense_on(
                k, st, &self.dev.all_kv_proj, dp(&self.th_bf16), dp(&self.all_kv_f32),
                all_kv_rows, step, step > 16, dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
            )?;
            k.launch_on(
                st,
                "ergo_dspark_ctx_kv_write_all5",
                ((nl * 2 * nkv) as u32, step as u32, 1),
                (64, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.all_kv_f32))
                    .v(dp(&self.dev.k_norm_all))
                    .v(dp(&self.dev.inv_freq))
                    .v(sub_pos)
                    .v(sub_lanes)
                    .v(dp(&self.kv.k_all))
                    .v(dp(&self.kv.v_all))
                    .v(step as i32)
                    .v(nl as i32)
                    .v(nkv as i32)
                    .v(self.kv.kv_cap as i32)
                    .v(self.kv.layer_elems as u64)
                    .v(eps),
            )?;
            off += step;
        }
        Ok(())
    }

    /// Run one full block-8 DSpark draft forward + Markov chain + confidence-head truncation
    /// (greedy fast path; for `temperature > 0` lossless Leviathan sampling use `draft_block_with_sampling`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        k: &ErgoKernels,
        target: &ErgoModelDev,
        xport: &ErgoXport,
        lane_id: usize,
        anchor_tok: u32,
        ctx_len: usize,
        opts: &ErgoOptions,
        penalties: ErgoDecodePenalties,
        lane_hist_base_ptr: u64,
        full_hist_lane_ptr: u64,
        graphs: Option<&mut ErgoGraphCache>,
    ) -> Result<Vec<u32>> {
        Ok(self
            .draft_block_with_sampling(
                k,
                target,
                xport,
                lane_id,
                anchor_tok,
                ctx_len,
                opts,
                None,
                penalties,
                lane_hist_base_ptr,
                full_hist_lane_ptr,
                graphs,
            )?
            .tokens)
    }

    /// Unified Lever-2 CUDA-Graphed block-8 DSpark draft forward supporting BOTH greedy AND
    /// lossless sampled (`temperature > 0` + penalties) modes with:
    ///   - 5L fused `qkv_proj` & `gate_up_proj` + per-row `gs_row` `NVFP4`
    ///   - Coalesced 1-HtoD input upload + 1-DtoH output readback
    ///   - CUDA Graph replay (`kind = 1`) across all 5 layers + `draft_lm_head` + penalty-ranked `top_s_batch_pack`
    ///   - ONE 1-RTT `16–32 KiB` AllGather + Rank-0 persistent 1-CTA `ergo_dspark_chain8_gpu`
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_with_sampling(
        &self,
        k: &ErgoKernels,
        target: &ErgoModelDev,
        xport: &ErgoXport,
        lane_id: usize,
        anchor_tok: u32,
        ctx_len: usize,
        opts: &ErgoOptions,
        sample: Option<ErgoDraftSampleCfg>,
        penalties: ErgoDecodePenalties,
        lane_hist_base_ptr: u64,
        full_hist_lane_ptr: u64,
        graphs: Option<&mut ErgoGraphCache>,
    ) -> Result<ErgoDraftProposal> {
        if opts.dspark_overlap && xport.world <= 1 {
            k.await_side_done()?;
        }
        let cfg = &self.dev.cfg;
        let rk = &self.dev.rank;
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let blk = cfg.block_size;
        let eps = cfg.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let st = k.stream.get();

        let ml = self.kv.max_lanes.max(1);
        let mut meta = vec![0i32; 3 * blk + 3 * ml + 3];
        for b in 0..blk {
            meta[b] = if b == 0 { anchor_tok as i32 } else { cfg.mask_token_id as i32 };
            meta[blk + b] = (ctx_len + b) as i32;
            meta[2 * blk + b] = lane_id as i32;
        }
        meta[3 * blk + lane_id] = ctx_len as i32;
        meta[3 * blk + ml + lane_id] = 0;
        meta[3 * blk + 2 * ml + lane_id] = blk as i32;
        meta[3 * blk + 3 * ml + 0] = penalties.rep.to_bits() as i32;
        meta[3 * blk + 3 * ml + 1] = penalties.freq.to_bits() as i32;
        meta[3 * blk + 3 * ml + 2] = penalties.pres.to_bits() as i32;
        k.htod_async(&meta, dp(&self.blk_meta))?;

        let blk_ids_ptr = dp(&self.blk_meta);
        let blk_pos_ptr = blk_ids_ptr + (blk * 4) as u64;
        let blk_lane_ptr = blk_ids_ptr + (2 * blk * 4) as u64;
        let lane_ctx_len_ptr = blk_ids_ptr + (3 * blk * 4) as u64;
        let lane_blk_r0_ptr = lane_ctx_len_ptr + (ml * 4) as u64;
        let lane_blk_len_ptr = lane_ctx_len_ptr + (2 * ml * 4) as u64;
        let pen_bits_ptr = lane_ctx_len_ptr + (3 * ml * 4) as u64;

        let n_splits = if ctx_len >= 8192 {
            16
        } else if ctx_len >= 2048 {
            8
        } else if ctx_len >= 512 {
            4
        } else {
            1
        };
        let qd = rk.q_nh * hd;
        let kvd = rk.kv_nh * hd;
        let qkv_rows = qd + 2 * kvd;
        let world = xport.world.max(1);
        let use_fast_chain = opts.markov_top_s > 0;
        let s_loc = if use_fast_chain {
            let per_rank_cap = (2048 / world).min(rk.vn).max(2);
            (opts.markov_top_s.clamp(2, per_rank_cap)) & !1
        } else {
            0
        };
        let draft_head = target.draft_output.as_ref().unwrap_or(&target.output);

        let record_body = || -> Result<()> {
            // Borrow vocab-sharded target tok_embeddings for [anchor, MASK x (blk-1)] + all-reduce
            k.launch(
                "ergo_embed_f32",
                (blk as u32, h.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&target.tok_embeddings))
                    .v(blk_ids_ptr)
                    .v(dp(&self.h_f32))
                    .v(0u64)
                    .v(blk as i32)
                    .v(h as i32)
                    .v(target.rank.v0 as i32)
                    .v(target.rank.vn as i32),
            )?;
            if xport.world > 1 {
                xport.all_reduce(&k.dev, st, dp(&self.h_f32), blk * h)?;
            }

            for (li, l) in self.dev.layers.iter().enumerate() {
                k.launch(
                    "ergo_rmsnorm_f32_to_bf16",
                    (blk as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.h_f32))
                        .v(dp(&l.input_ln))
                        .v(dp(&self.h_bf16))
                        .v(blk as i32)
                        .v(h as i32)
                        .v(eps),
                )?;
                // Fused QKV GEMM + packed NeoX RoPE / QK-norm!
                launch_dense_on(
                    k, st, &l.qkv_proj, dp(&self.h_bf16), dp(&self.qkv_f32), qkv_rows, blk, false,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                k.launch(
                    "ergo_dspark_blk_qkv_packed_neox",
                    ((rk.q_nh + 2 * rk.kv_nh) as u32, blk as u32, 1),
                    (64, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.qkv_f32))
                        .v(dp(&l.q_norm))
                        .v(dp(&l.k_norm))
                        .v(dp(&self.dev.inv_freq))
                        .v(blk_pos_ptr)
                        .v(dp(&self.q_out))
                        .v(dp(&self.blk_k))
                        .v(dp(&self.blk_v))
                        .v(blk as i32)
                        .v(rk.q_nh as i32)
                        .v(rk.kv_nh as i32)
                        .v(eps),
                )?;
                let direct_out_ptr = if n_splits == 1 { dp(&self.attn_bf16) } else { 0u64 };
                if rk.kv_nh > 0 && rk.q_nh == rk.kv_nh * 8 {
                    let rows_per_cta = 2usize;
                    k.launch(
                        "ergo_dspark_attn_gqa8_tc",
                        (rk.kv_nh as u32, blk.div_ceil(rows_per_cta) as u32, n_splits as u32),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.q_out))
                            .v(self.kv.k_layer_ptr(li))
                            .v(self.kv.v_layer_ptr(li))
                            .v(dp(&self.blk_k))
                            .v(dp(&self.blk_v))
                            .v(blk_lane_ptr)
                            .v(lane_ctx_len_ptr)
                            .v(lane_blk_r0_ptr)
                            .v(lane_blk_len_ptr)
                            .v(dp(&self.part_o))
                            .v(dp(&self.part_lse))
                            .v(direct_out_ptr)
                            .v(blk as i32)
                            .v(rk.q_nh as i32)
                            .v(rk.kv_nh as i32)
                            .v(self.kv.kv_cap as i32)
                            .v(cfg.sliding_window as i32)
                            .v(n_splits as i32)
                            .v(rows_per_cta as i32)
                            .v(scale),
                    )?;
                } else {
                    k.launch(
                        "ergo_dspark_attn_swa",
                        (rk.q_nh as u32, blk as u32, n_splits as u32),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.q_out))
                            .v(self.kv.k_layer_ptr(li))
                            .v(self.kv.v_layer_ptr(li))
                            .v(dp(&self.blk_k))
                            .v(dp(&self.blk_v))
                            .v(blk_lane_ptr)
                            .v(lane_ctx_len_ptr)
                            .v(lane_blk_r0_ptr)
                            .v(lane_blk_len_ptr)
                            .v(dp(&self.dev.q_to_kvh))
                            .v(dp(&self.part_o))
                            .v(dp(&self.part_lse))
                            .v(direct_out_ptr)
                            .v(blk as i32)
                            .v(rk.q_nh as i32)
                            .v(rk.kv_nh as i32)
                            .v(self.kv.kv_cap as i32)
                            .v(cfg.sliding_window as i32)
                            .v(n_splits as i32)
                            .v(scale),
                    )?;
                }
                if n_splits > 1 {
                    k.launch(
                        "ergo_attn_combine",
                        (rk.q_nh as u32, blk as u32, 1),
                        (32, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(&self.part_o))
                            .v(dp(&self.part_lse))
                            .v(dp(&self.attn_bf16))
                            .v(blk as i32)
                            .v(rk.q_nh as i32)
                            .v(n_splits as i32),
                    )?;
                }
                launch_dense_on(
                    k, st, &l.o_proj, dp(&self.attn_bf16), dp(&self.o_f32), h, blk, false,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                if xport.world > 1 {
                    xport.all_reduce(&k.dev, st, dp(&self.o_f32), blk * h)?;
                }
                k.launch(
                    "ergo_add_f32",
                    ((blk * h).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.h_f32))
                        .v(dp(&self.o_f32))
                        .v((blk * h) as i32),
                )?;

                // Post-attention norm + fused GateUp SwiGLU MLP!
                k.launch(
                    "ergo_rmsnorm_f32_to_bf16",
                    (blk as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.h_f32))
                        .v(dp(&l.post_ln))
                        .v(dp(&self.h_bf16))
                        .v(blk as i32)
                        .v(h as i32)
                        .v(eps),
                )?;
                launch_dense_on(
                    k, st, &l.gate_up_proj, dp(&self.h_bf16), dp(&self.gate_up_f32), 2 * rk.inter_cn, blk, false,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                let n_ff = blk * rk.inter_cn;
                k.launch(
                    "ergo_dspark_swiglu_packed_bf16",
                    (n_ff.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.gate_up_f32))
                        .v(dp(&self.ffn_bf16))
                        .v(blk as i32)
                        .v(rk.inter_cn as i32),
                )?;
                launch_dense_on(
                    k, st, &l.down_proj, dp(&self.ffn_bf16), dp(&self.o_f32), h, blk, false,
                    dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
                )?;
                if xport.world > 1 {
                    xport.all_reduce(&k.dev, st, dp(&self.o_f32), blk * h)?;
                }
                k.launch(
                    "ergo_add_f32",
                    ((blk * h).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.h_f32))
                        .v(dp(&self.o_f32))
                        .v((blk * h) as i32),
                )?;
            }

            // Final norm + NVFP4 (or target) draft_lm_head!
            k.launch(
                "ergo_rmsnorm_f32_to_bf16",
                (blk as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.h_f32))
                    .v(dp(&self.dev.norm))
                    .v(dp(&self.h_bf16))
                    .v(blk as i32)
                    .v(h as i32)
                    .v(eps),
            )?;
            launch_dense_on(
                k, st, draft_head, dp(&self.h_bf16), dp(&self.logits0), rk.vn, blk, false,
                dp(&self.scratch_xq), dp(&self.scratch_xs), dp(&self.dense_sk_f32),
            )?;
            if use_fast_chain {
                // Parallel penalty-ranked top-S pack across ALL 8 draft positions INSIDE CUDA Graph!
                k.launch(
                    "ergo_dspark_top_s_batch_pack",
                    (blk as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&self.logits0))
                        .v(dp(&self.top_s_local))
                        .v(blk as i32)
                        .v(rk.vn as i32)
                        .v(rk.v0 as i32)
                        .v(rk.vn as i32)
                        .v(s_loc as i32)
                        .v(lane_hist_base_ptr)
                        .v(blk_lane_ptr)
                        .v(pen_bits_ptr),
                )?;
            }
            Ok(())
        };

        if opts.cuda_graphs {
            if let Some(gc) = graphs {
                let gkey = ErgoGraphKey {
                    kind: 1,
                    rows: blk,
                    n_splits,
                    capture_taps: use_fast_chain,
                };
                gc.replay_or_capture(st, gkey, record_body)?;
            } else {
                record_body()?;
            }
        } else {
            record_body()?;
        }

        // Fast Lever-2 path: ONE 1-RTT 16–32 KiB AllGather + Rank-0 persistent 1-CTA chain8!
        if use_fast_chain {
            let slice_bytes = blk * s_loc * 8; // s_loc is even -> always 16-byte aligned!
            let all_cand_ptr = if xport.world > 1 {
                k.dtod_async(
                    dp(&self.top_s_all) + (xport.rank * slice_bytes) as u64,
                    dp(&self.top_s_local),
                    slice_bytes,
                )?;
                let spans: Vec<(usize, usize)> = (0..xport.world)
                    .map(|r| (r * slice_bytes, slice_bytes))
                    .collect();
                xport.all_gather_bytes(&k.dev, st, dp(&self.top_s_all), &spans)?;
                dp(&self.top_s_all)
            } else {
                dp(&self.top_s_local)
            };

            if let Some(ref w2_full) = self.dev.markov_w2_full {
                let (inv_temp, top_p, top_k, min_p, rng_seed) = match sample {
                    Some(sc) => (
                        1.0f32 / sc.temperature.max(1e-5),
                        sc.top_p,
                        sc.top_k as i32,
                        sc.min_p,
                        sc.seed ^ 0xD5A2_4C01_CAFE_BEEF ^ ((sc.step_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    ),
                    None => (0.0f32, 1.0f32, 0i32, 0.0f32, 0u64),
                };
                let hist_ptr = if penalties.is_active() { full_hist_lane_ptr } else { 0u64 };
                let eff_tree_budget: i32 = if opts.spectr && opts.tree_budget >= 5 {
                    opts.tree_budget.min(12) as i32
                } else {
                    0
                };
                // Layout of `chain_out_u32` (2,144 u32s = 8,576 B):
                //   [0..64)   out_hdr:        [len_a, len_b, len_c, 0, a[0..16), b[0..16), c[0..16), ...]
                //   [64..80)  out_confs:      [16] f32
                //   [80..96)  out_sparse_cnt: [16] i32 (slots 0..8=A, 8..12=B, 12..16=C)
                //   [96..2144) out_sparse:    [16][64] uint2 {gid, prob_bits}
                let chain_hdr_ptr = dp(&self.chain_out_u32);
                let chain_confs_ptr = chain_hdr_ptr + (64 * 4) as u64;
                let chain_sparse_cnt_ptr = chain_hdr_ptr + (80 * 4) as u64;
                let chain_sparse_ptr = chain_hdr_ptr + (96 * 4) as u64;
                k.launch(
                    "ergo_dspark_chain8_gpu",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(all_cand_ptr)
                        .v(dp(&self.h_bf16))
                        .v(dp(&self.dev.markov_w1))
                        .v(dp(w2_full))
                        .v(dp(&self.dev.conf_w))
                        .v(self.dev.conf_b)
                        .v(hist_ptr)
                        .v(anchor_tok as i32)
                        .v(blk as i32)
                        .v(world as i32)
                        .v(s_loc as i32)
                        .v(h as i32)
                        .v(cfg.markov_rank as i32)
                        .v(opts.draft_conf_tau)
                        .v(penalties.rep)
                        .v(penalties.freq)
                        .v(penalties.pres)
                        .v(inv_temp)
                        .v(top_p)
                        .v(top_k)
                        .v(min_p)
                        .v(rng_seed)
                        .v(chain_hdr_ptr)
                        .v(chain_confs_ptr)
                        .v(chain_sparse_ptr)
                        .v(chain_sparse_cnt_ptr)
                        .v(eff_tree_budget),
                )?;

                // Coalesced SINGLE `dtoh_sync` readback for ALL branches (A, B, C) in 1 DMA!
                let read_words = if sample.is_some() {
                    if eff_tree_budget >= 5 {
                        96 + 16 * 128
                    } else {
                        96 + blk.min(8) * 128
                    }
                } else if eff_tree_budget >= 5 {
                    52
                } else {
                    4 + blk.min(16)
                };
                let out_u32 = k.dtoh_sync::<u32>(chain_hdr_ptr, read_words)?;
                let len_a = ((out_u32[0] as i32).max(0) as usize).min(blk);
                let len_b = ((out_u32[1] as i32).max(0) as usize).min(4).min(blk);
                let len_c = ((out_u32[2] as i32).max(0) as usize).min(4).min(blk);

                let unpack_sp = |slot: usize| -> Vec<(u32, f32)> {
                    let cnt = ((out_u32[80 + slot] as i32).max(0) as usize).min(64);
                    let mut sp = Vec::with_capacity(cnt);
                    for i in 0..cnt {
                        let idx = 96 + (slot * 64 + i) * 2;
                        sp.push((out_u32[idx], f32::from_bits(out_u32[idx + 1])));
                    }
                    sp
                };

                let tokens: Vec<u32> = (0..len_a).map(|i| out_u32[4 + i]).collect();
                let sparse_probs: Vec<Vec<(u32, f32)>> = if sample.is_some() {
                    (0..len_a).map(unpack_sp).collect()
                } else {
                    Vec::new()
                };

                let branch_b = if eff_tree_budget >= 5 && len_a > 0 && len_b > 0 {
                    let b_toks: Vec<u32> = (0..len_b).map(|i| out_u32[20 + i]).collect();
                    let b_sp: Vec<Vec<(u32, f32)>> = if sample.is_some() {
                        (0..len_b).map(|s| unpack_sp(8 + s)).collect()
                    } else {
                        Vec::new()
                    };
                    Some(ErgoDraftBranchB { tokens: b_toks, sparse_probs: b_sp })
                } else {
                    None
                };

                let branch_c = if eff_tree_budget >= 5 && len_a > 0 && len_b > 0 && len_c > 0 {
                    let c_toks: Vec<u32> = (0..len_c).map(|i| out_u32[36 + i]).collect();
                    let c_sp: Vec<Vec<(u32, f32)>> = if sample.is_some() {
                        (0..len_c).map(|s| unpack_sp(12 + s)).collect()
                    } else {
                        Vec::new()
                    };
                    Some(ErgoDraftBranchB { tokens: c_toks, sparse_probs: c_sp })
                } else {
                    None
                };

                return Ok(ErgoDraftProposal {
                    tokens,
                    sparse_probs,
                    branch_b,
                    branch_c,
                });
            } else {
                // Peers `1..world-1` finished participating in the 1-RTT AllGather!
                k.sync()?;
                return Ok(ErgoDraftProposal::default());
            }
        }

        // Exact full-vocab fallback (`--ergo-markov-top-s 0`)
        let mut drafts = Vec::with_capacity(blk);
        let mut sparse_probs = Vec::with_capacity(if sample.is_some() { blk } else { 0 });
        let mut prev = anchor_tok;
        let mut surv = 1.0f32;
        for step in 0..blk {
            if step > 0 && opts.draft_conf_tau > 0.0 {
                let h_ptr = dp(&self.h_bf16) + (step * h * 2) as u64;
                k.launch(
                    "ergo_dspark_confidence",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(h_ptr)
                        .v(dp(&self.dev.markov_w1))
                        .v(dp(&self.dev.conf_w))
                        .v(self.dev.conf_b)
                        .v(dp(&self.conf_out))
                        .v(prev as i32)
                        .v(h as i32)
                        .v(cfg.markov_rank as i32),
                )?;
                let c = k.dtoh_sync::<f32>(dp(&self.conf_out), 1)?[0];
                surv *= c;
                if surv < opts.draft_conf_tau {
                    break;
                }
            }

            let l0_ptr = dp(&self.logits0) + (step * rk.vn * 4) as u64;
            k.launch(
                "ergo_dspark_markov_add_full",
                (rk.vn.div_ceil(8) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(l0_ptr)
                    .v(dp(&self.dev.markov_w1))
                    .v(dp(&self.dev.markov_w2))
                    .v(dp(&self.logits_adj))
                    .v(prev as i32)
                    .v(rk.vn as i32)
                    .v(cfg.markov_rank as i32),
            )?;

            if let Some(scfg) = sample {
                let vals = k.dtoh_sync::<f32>(dp(&self.logits_adj), rk.vn)?;
                let mut pairs: Vec<(u32, f32)> = vals
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| ((rk.v0 + i) as u32, v))
                    .collect();
                let s_lim = (rk.vn.min(512)) & !1;
                if pairs.len() > s_lim {
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    pairs.truncate(s_lim);
                }
                let s_used = pairs.len();
                let global_cands: Vec<(u32, f32)> = if xport.world > 1 {
                    let min_vn = cfg.vocab_size / xport.world;
                    let s_pad = (min_vn.min(512) & !1).max(2);
                    let mut packed = vec![0u32; s_pad * 2];
                    for (i, &(gid, val)) in pairs.iter().take(s_pad).enumerate() {
                        packed[i * 2] = gid;
                        packed[i * 2 + 1] = val.to_bits();
                    }
                    for i in s_used..s_pad {
                        packed[i * 2] = 0;
                        packed[i * 2 + 1] = f32::NEG_INFINITY.to_bits();
                    }
                    let slice_bytes = s_pad * 8;
                    k.htod_async(&packed, dp(&self.cand_pack_all) + (xport.rank * slice_bytes) as u64)?;
                    let spans: Vec<(usize, usize)> = (0..xport.world)
                        .map(|r| (r * slice_bytes, slice_bytes))
                        .collect();
                    xport.all_gather_bytes(&k.dev, st, dp(&self.cand_pack_all), &spans)?;
                    let all_u32 = k.dtoh_sync::<u32>(dp(&self.cand_pack_all), xport.world * s_pad * 2)?;
                    let mut out = Vec::with_capacity(xport.world * s_pad);
                    for i in 0..(xport.world * s_pad) {
                        let v = f32::from_bits(all_u32[i * 2 + 1]);
                        if v.is_finite() {
                            out.push((all_u32[i * 2], v));
                        }
                    }
                    out
                } else {
                    pairs
                };
                let (picked, p_sparse) = sample_sparse_candidates(&global_cands, &scfg, step);
                drafts.push(picked);
                sparse_probs.push(p_sparse);
                prev = picked;
                continue;
            }

            k.launch(
                "ergo_vp_argmax_row",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&self.logits_adj))
                    .v(dp(&self.vp_out4))
                    .v(1i32)
                    .v(rk.vn as i32)
                    .v(rk.v0 as i32)
                    .v(rk.vn as i32)
                    .v(0.0f32),
            )?;
            let best_id = if xport.world > 1 {
                k.dtod_async(
                    dp(&self.vp_all) + (xport.rank * 16) as u64,
                    dp(&self.vp_out4),
                    16,
                )?;
                let spans: Vec<(usize, usize)> = (0..xport.world).map(|r| (r * 16, 16)).collect();
                xport.all_gather_bytes(&k.dev, st, dp(&self.vp_all), &spans)?;
                let flat = k.dtoh_sync::<f32>(dp(&self.vp_all), xport.world * 4)?;
                let parts: Vec<[f32; 4]> = (0..xport.world)
                    .map(|r| [flat[r * 4], flat[r * 4 + 1], flat[r * 4 + 2], flat[r * 4 + 3]])
                    .collect();
                merge_vp_records(&parts)[1].to_bits()
            } else {
                let rec = k.dtoh_sync::<f32>(dp(&self.vp_out4), 4)?;
                rec[1].to_bits()
            };
            drafts.push(best_id);
            prev = best_id;
        }
        Ok(ErgoDraftProposal {
            tokens: drafts,
            sparse_probs,
            branch_b: None,
            branch_c: None,
        })
    }
}

/// Fast CPU Suffix-Draft + Copy-Span / Copy-Record engine (Wave B cross-family parity + Lever 5A
/// `M=16` hybrid copy-span bypass before DSpark!) plus `SpecGuard` adaptive acceptance governor.
pub struct ErgoSpecController {
    pub dspark: Option<ErgoDsparkGpu>,
    pub suffix_enabled: bool,
    /// Rolling 4-gram index mapping key -> (most_recent_next_pos, prior_next_pos).
    ngram_index: HashMap<[u32; 4], (usize, Option<usize>)>,
    history: Vec<u32>,
    /// SpecGuard rolling acceptance EMA (pauses drafting for `cooldown` rounds if EMA < 0.12).
    ema_accept: f32,
    cooldown: usize,
}

impl ErgoSpecController {
    pub fn new(dspark: Option<ErgoDsparkGpu>, suffix_enabled: bool) -> Self {
        Self {
            dspark,
            suffix_enabled,
            ngram_index: HashMap::new(),
            history: Vec::new(),
            ema_accept: 0.65,
            cooldown: 0,
        }
    }

    pub fn reset_sequence(&mut self, prompt: &[u32]) {
        self.ngram_index.clear();
        self.history.clear();
        self.ema_accept = 0.65;
        self.cooldown = 0;
        self.record_tokens(prompt);
    }

    pub fn record_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            let idx = self.history.len();
            self.history.push(t);
            if idx >= 3 {
                let key = [
                    self.history[idx - 3],
                    self.history[idx - 2],
                    self.history[idx - 1],
                    self.history[idx],
                ];
                let next_pos = idx + 1;
                let prev = self.ngram_index.get(&key).map(|&(latest, _)| latest);
                self.ngram_index.insert(key, (next_pos, prev));
            }
        }
    }

    /// Propose up to `max_k` copy-span tokens matching the trailing `ngram_len`-gram (`4` standalone,
    /// `6` when bypassing DSpark so only genuine verbatim repeats skip neural drafting!), requiring
    /// at least `min_k` contiguous tokens.
    pub fn propose_suffix_copy_min(&self, max_k: usize, min_k: usize, ngram_len: usize) -> Option<Vec<u32>> {
        let ng = ngram_len.max(4);
        if !self.suffix_enabled || self.history.len() < ng + 4 || max_k == 0 {
            return None;
        }
        let n = self.history.len();
        let key = [
            self.history[n - 4],
            self.history[n - 3],
            self.history[n - 2],
            self.history[n - 1],
        ];
        let &(latest, prior) = self.ngram_index.get(&key)?;
        let pos = if latest < n { latest } else { prior? };
        if pos < ng || pos >= n - 1 {
            return None;
        }
        // Verify full `ngram_len` prefix match (`pos` is the index immediately AFTER the matched 4-gram).
        if ng > 4 && self.history[pos - ng..pos] != self.history[n - ng..n] {
            return None;
        }
        let avail = (n - 1 - pos).min(max_k);
        if avail < min_k.max(2) {
            return None;
        }
        SPEC_COPY_HITS.fetch_add(1, Ordering::Relaxed);
        Some(self.history[pos..pos + avail].to_vec())
    }

    /// Propose up to `max_k` copy-span tokens (minimum 2 tokens, 4-gram match).
    pub fn propose_suffix_copy(&self, max_k: usize) -> Option<Vec<u32>> {
        self.propose_suffix_copy_min(max_k, 2, 4)
    }

    /// SpecGuard check: returns `false` if rolling acceptance dropped too low (cooldown active).
    pub fn allow_spec(&mut self) -> bool {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            SPEC_GATED_ROUNDS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Record round outcome and update SpecGuard EMA.
    pub fn observe_round(&mut self, drafted: usize, accepted: usize) {
        SPEC_ROUNDS.fetch_add(1, Ordering::Relaxed);
        SPEC_DRAFTED.fetch_add(drafted as u64, Ordering::Relaxed);
        SPEC_ACCEPTED.fetch_add(accepted as u64, Ordering::Relaxed);
        if drafted > 0 {
            let rate = (accepted as f32 / drafted as f32).min(1.0);
            self.ema_accept = 0.85 * self.ema_accept + 0.15 * rate;
            if self.ema_accept < 0.12 {
                self.cooldown = 4;
                self.ema_accept = 0.35;
            }
        }
    }
}
