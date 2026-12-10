//! `kimi31::model::scratch` — Pre-allocated GPU scratch arena for Kimi-K3.1-Pro forward passes
//! (up to `max_m` tokens per chunk, e.g., `max_m = 64` for prefill chunks and `M = 1` for decode).

use crate::kimi31::config::Kimi31Config;
use crate::kimi31::tp::shard::Rank;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

/// Default solo prefill chunk size (TP=8 uses `512`, TP=4 uses `256` for 6-9x MoE amortization).
pub const MAX_M: usize = 64;
/// Bounded DSA Lightning Indexer score rows (reused via streaming sub-batches when `m > 64`).
pub const IDX_SCORE_ROWS: usize = 64;
/// Bounded EXL3 dense scratch rows (reused via chunked loop when `m > 64`).
pub const EXL3_SCRATCH_M: usize = 64;

pub struct Scratch {
    pub max_m: usize,
    pub compute_m: usize,
    pub max_score_stride: usize,
    pub idx_score_rows: usize,
    // Block AttnRes stream
    pub res_prefix: CudaSlice<u16>,     // [max_m, H] BF16
    pub res_blocks: CudaSlice<u16>,     // [max_m, num_res_blocks, H] BF16
    pub norm_out: CudaSlice<u16>,       // [max_m, H] BF16
    pub delta_bf16: CudaSlice<u16>,     // [max_m, H] BF16
    pub allreduce_f32: CudaSlice<f32>,  // [max_m, H] F32 (for Velo-Fabric RDMA AllReduce)
    // EXL3 shared dense workspace
    pub exl3_a_h128: CudaSlice<u16>,    // [max_m, max_K] F16
    pub exl3_c_raw: CudaSlice<f32>,     // [max_m, max_N] F32
    pub exl3_a_h128_multi: CudaSlice<u16>, // [5, 16, H] F16 (Fused-5 KDA qkvgf K6 prep, 1.15 MB)
    pub shared_exl3_a_h128: CudaSlice<u16>, // [max_m, max(H, shared_loc)] F16 (aux_stream Shared-Expert overlap)
    pub shared_exl3_c_raw: CudaSlice<f32>,  // max(max_m * max(H, shared_loc), 16 * 16 * shared_loc) F32
    // Track C: SM121a NVFP4 OMMA prefill activation scratch (main + aux_stream disjoint, ~2.2 MiB each)
    pub nv4_pf_xq: CudaSlice<u32>,
    pub nv4_pf_xs: CudaSlice<u32>,
    pub shared_nv4_pf_xq: CudaSlice<u32>,
    pub shared_nv4_pf_xs: CudaSlice<u32>,
    // W5-A: 0-ULP power-of-2 scaled FP16 activation buffers for NVFP4 decode/verify (`M <= 32`, <1 MiB)
    pub nv4_dec_max_k: usize,
    pub nv4_dec_x_f16: CudaSlice<u16>,
    pub nv4_dec_x_sc: CudaSlice<f32>,
    pub shared_nv4_dec_max_k: usize,
    pub shared_nv4_dec_x_f16: CudaSlice<u16>,
    pub shared_nv4_dec_x_sc: CudaSlice<f32>,
    // KDA workspace
    pub kda_q: CudaSlice<u16>,          // [max_m, H_loc * 128]
    pub kda_k: CudaSlice<u16>,          // [max_m, H_loc * 128]
    pub kda_v: CudaSlice<u16>,          // [max_m, H_loc * 128]
    pub kda_q_c: CudaSlice<u16>,        // [max_m, H_loc * 128]
    pub kda_k_c: CudaSlice<u16>,        // [max_m, H_loc * 128]
    pub kda_v_c: CudaSlice<u16>,        // [max_m, H_loc * 128]
    pub kda_g: CudaSlice<u16>,          // [max_m, H_loc * 128]
    pub kda_fa: CudaSlice<u16>,         // [max_m, 128]
    pub kda_fb: CudaSlice<u16>,         // [max_m, H_loc * 128]
    pub kda_beta: CudaSlice<u16>,       // [max_m, H_loc]
    pub kda_out: CudaSlice<u16>,        // [max_m, H_loc * 128]
    // DSA / NoPE MLA workspace
    pub dsa_qa: CudaSlice<u16>,         // [max_m, 1536]
    pub dsa_qa_norm: CudaSlice<u16>,    // [max_m, 1536]
    pub dsa_qb: CudaSlice<u16>,         // [max_m, H_loc * 192]
    pub dsa_kva: CudaSlice<u16>,        // [max_m, 576]
    pub dsa_g: CudaSlice<u16>,          // [max_m, H_loc * 128]
    pub dsa_q_abs: CudaSlice<f32>,      // [max_m, H_loc * 576]
    pub dsa_o_lat: CudaSlice<f32>,      // [max_m, H_loc * 512]
    pub dsa_split_o: CudaSlice<f32>,    // [256 * H_loc * 512] F32 (M*split_k <= 256: 16*16 or 64*4)
    pub dsa_split_ml: CudaSlice<f32>,   // [256 * H_loc * 2] F32
    pub dsa_attn_out: CudaSlice<u16>,   // [max_m, H_loc * 128]
    pub idx_q: CudaSlice<u16>,          // [max_m, 4096]
    pub idx_q_i8: CudaSlice<u8>,        // [256, 4096] INT8 (W8-1 prefill s8 TC indexer, 1 MiB L2-hot!)
    pub idx_hw_eff: CudaSlice<f32>,     // [256, 32] F32 (`head_w * q_sc` folded, 32 KiB!)
    pub idx_k_raw: CudaSlice<u16>,      // [max_m, 128]
    pub idx_hw: CudaSlice<u16>,         // [max_m, 32]
    pub idx_scores: CudaSlice<f32>,     // [max_m, max_score_stride]
    pub idx_sel: CudaSlice<i32>,        // [max_m, index_topk]
    pub idx_cnt: CudaSlice<i32>,        // [max_m]
    // W4: Certified [k_min, k_max] page-bounds DSA pruning scratch (~1.4 MiB @ 256K)
    pub idx_max_pages: usize,
    pub idx_page_ub: CudaSlice<f32>,    // [idx_score_rows, idx_max_pages]
    pub idx_seed_pages: CudaSlice<i32>, // [idx_score_rows, 16]
    pub idx_seed_mask: CudaSlice<u8>,   // [idx_score_rows, idx_max_pages]
    pub idx_page_state: CudaSlice<u8>,  // [idx_score_rows, idx_max_pages]
    pub idx_seed_scores: CudaSlice<f32>,// [idx_score_rows, 4096]
    // Dense MLP / Shared Expert / Latent MoE workspace
    pub mlp_gate: CudaSlice<u16>,       // [max_m, max(dense_loc, shared_loc)]
    pub mlp_up: CudaSlice<u16>,         // [max_m, max(dense_loc, shared_loc)]
    pub mlp_mid: CudaSlice<u16>,        // [max_m, max(dense_loc, shared_loc)]
    pub shared_out: CudaSlice<u16>,     // [max_m, H]
    pub moe_norm_slice_bf16: CudaSlice<u16>, // [max_m, H / world] BF16 (K-slice input for routed_down + gate_w)
    pub moe_lat_router_bf16: CudaSlice<u16>, // [max_m * (D_lat + E)] BF16 (fused 1-shot AllReduce: [0..m*D_lat)=latent_in, [m*D_lat..)=router_logits)
    pub topk_ids: CudaSlice<i32>,       // [max_m, topk]
    pub topk_w: CudaSlice<f32>,         // [max_m, topk]
    pub moe_rank_prices: CudaSlice<f32>,// [8] F32 K18 RankCast per-rank load prices
    pub latent_norm: CudaSlice<u16>,    // [max_m, D_lat]
    pub moe_sorted_pairs: CudaSlice<i32>, // [max_m * topk] grouped local (token, slot) pair indices
    pub moe_tile_loc: CudaSlice<i32>,     // [max_m * topk] local expert ID per grouped tile
    pub moe_tile_start: CudaSlice<i32>,   // [max_m * topk] start offset in moe_sorted_pairs
    pub moe_tile_len: CudaSlice<i32>,     // [max_m * topk] pair count (1..=16) per grouped tile
    pub moe_ntiles: CudaSlice<i32>,       // [1] active grouped tile count
    pub moe_in_h128: CudaSlice<u16>,    // [max_m * topk, D_lat] F16 (or pre-swizzled E4M3 for TFQ5 prefill)
    pub moe_in_w3_h128: CudaSlice<u16>, // [max_m * topk, D_lat] F16 (w3, fused prep)
    pub moe_in_sc1: CudaSlice<f32>,     // [max_m * topk, D_lat / 128] F32 (TFQ5 w1 activation scales)
    pub moe_in_sc3: CudaSlice<f32>,     // [max_m * topk, D_lat / 128] F32 (TFQ5 w3 activation scales)
    pub moe_g_raw: CudaSlice<f32>,      // [max_m * topk, I_moe] F32
    pub moe_u_raw: CudaSlice<f32>,      // [max_m * topk, I_moe] F32
    pub moe_mid_h128: CudaSlice<u16>,   // [max_m * topk, I_moe] F16 (or pre-swizzled E4M3 for TFQ5 prefill)
    pub moe_mid_sc: CudaSlice<f32>,     // [max_m * topk, I_moe / 128] F32 (TFQ5 w2 activation scales)
    pub moe_w2_raw: CudaSlice<f32>,     // [32 * topk, D_lat] F32 for TFQ5 (prefill uses Q14.17!)
    pub moe_out_q1417: CudaSlice<i32>,  // [max_m, D_lat] I32 (W3 self-zeroing Q14.17 prefill accumulator)
    pub moe_out_f32: CudaSlice<f32>,    // [max_m, D_lat] F32
    pub moe_out_bf16: CudaSlice<u16>,   // [max_m, D_lat] BF16
    pub routed_up_local: CudaSlice<u16>,// [max_m, H / world] BF16 (N-sliced routed_expert_up_proj)
    // W3: Chunkwise Split-FP16 WY Tensor-Core KDA prefill workspace (~28.6 MiB on TP=8)
    pub wy_max_sub: usize,
    pub wy_q_prep: CudaSlice<f32>,
    pub wy_k_prep: CudaSlice<f32>,
    pub wy_v_prep: CudaSlice<f32>,
    pub wy_g_log: CudaSlice<f32>,
    pub wy_rate_prep: CudaSlice<f32>,
    pub wy_w_buf: CudaSlice<f32>,
    pub wy_u_buf: CudaSlice<f32>,
    pub wy_p_buf: CudaSlice<f32>,
    pub wy_k_dec: CudaSlice<f32>,
    pub wy_q_dec: CudaSlice<f32>,
    pub wy_exp_g63: CudaSlice<f32>,
    pub wy_y_tmp: CudaSlice<f32>,
    // W6: SpecTree DFS KDA arrivals + tree topology & compaction scratch (< 1 KiB)
    pub kda_dfs_arrivals: CudaSlice<u32>,
    pub tree_parents: CudaSlice<i32>,
    pub tree_anc_masks: CudaSlice<u16>,
    pub tree_commit_path: CudaSlice<i32>,
    pub dsa_compact_ptrs: CudaSlice<u64>,
    // Output head & token meta
    pub logits_bf16: CudaSlice<u16>,    // [max_m, V_local]
    pub argmax_val: CudaSlice<f32>,     // [max_m]
    pub argmax_idx: CudaSlice<i32>,     // [max_m]
    pub topk_val: CudaSlice<f32>,       // [64] top-64 local vocab candidate logits
    pub topk_idx: CudaSlice<i32>,       // [64] top-64 local vocab global token IDs
    pub token_ids: CudaSlice<i32>,      // [max_m]
    pub cache_pos: CudaSlice<i32>,      // [max_m]
    pub kv_lens: CudaSlice<i32>,        // [max_m]
    pub kv_bases: CudaSlice<i32>,       // [max_m] K21 per-token shared-arena KV base slot
    // K21 packed multi-lane descriptors (<= 4 lanes, ~400 B GPU RAM, 1 tiny HtoD per packed forward)
    pub lane_tok_start: CudaSlice<i32>,
    pub lane_tok_len: CudaSlice<i32>,
    pub lane_kv_base: CudaSlice<i32>,
    pub lane_rec_tbls: CudaSlice<u64>,
    pub lane_q_conv_tbls: CudaSlice<u64>,
    pub lane_k_conv_tbls: CudaSlice<u64>,
    pub lane_v_conv_tbls: CudaSlice<u64>,
    pub lane_base_rec: CudaSlice<u64>,
    pub lane_log_sk: CudaSlice<u64>,
    pub lane_log_sg: CudaSlice<u64>,
    pub lane_log_delta: CudaSlice<u64>,
    pub lane_snap_q: CudaSlice<u64>,
    pub lane_snap_k: CudaSlice<u64>,
    pub lane_snap_v: CudaSlice<u64>,
    pub lane_tap_ptrs: CudaSlice<u64>,     // [MAX_LANES] fc_in_slice ptrs for CUDA-graphed packed tap capture
    pub packed_row_lane: CudaSlice<i32>,   // [MAX_VERIFY] packed row -> lane index
    pub packed_row_off: CudaSlice<i32>,    // [MAX_VERIFY] packed row -> local offset in lane
    // Full-vocab GPU sparse penalties & JSON-schema FSM logit mask buffers
    pub pen_cap: usize,
    pub d_pen_rows: CudaSlice<i32>,
    pub d_pen_toks: CudaSlice<u32>,
    pub d_pen_cnts: CudaSlice<i32>,
    pub d_pen_rep: CudaSlice<f32>,
    pub d_pen_freq: CudaSlice<f32>,
    pub d_pen_pres: CudaSlice<f32>,
    pub schema_cap_words: usize,
    pub d_schema_words: CudaSlice<u32>,
    pub d_schema_flags: CudaSlice<i32>,
}

impl Scratch {
    pub fn alloc(dev: &Arc<CudaDevice>, cfg: &Kimi31Config, rank: &Rank, max_m: usize, max_seq_len: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let h_loc = rank.local_heads();
        let d_lat = cfg.routed_expert_hidden_size;
        // W1: TP-sharded TFQ5 only materializes `moe_inter_local = 3072/W` intermediate channels (8x smaller scratch!).
        let i_moe = if cfg.pack_format.is_tfq5() {
            rank.moe_inter_local()
        } else {
            cfg.moe_intermediate_size
        };
        let topk = cfg.num_experts_per_token;
        let mlp_max = rank.dense_local().max(rank.shared_local());
        let shared_loc = rank.shared_local();
        let max_k = h.max(mlp_max).max(h_loc * 128).max(d_lat);
        let max_n = rank.vocab_local().max(mlp_max).max(h_loc * 192).max(h).max(4096);
        // W8-3b: When `max_m = 8192` (`2 × 4096` ping-pong), ONLY the 6 cross-microbatch buffers need `max_m`
        // (+679 MiB), while all per-microbatch compute buffers stay capped at `compute_m = 4096` (0 extra RAM!).
        let compute_m = max_m.min(4096);
        let exl3_m = compute_m.min(EXL3_SCRATCH_M);
        let nv4_nmt = (compute_m + 15) / 16;
        let nv4_nks = ((max_k + 63) / 64).max(1);
        let shared_nv4_nks = ((h.max(shared_loc) + 63) / 64).max(1);
        let shared_c_raw_elems = (exl3_m * h.max(shared_loc)).max(16 * 16 * shared_loc.max(128));
        let logits_rows = crate::kimi31::model::state::MAX_VERIFY.min(compute_m).max(1);
        let max_score_stride = max_seq_len.max(1);
        // Cap `idx_scores` (~80 MiB @ 327K -> 64 rows = 2x fewer prefill sub-batches) while always
        // guaranteeing >= `MAX_VERIFY` (32) rows even at 512K-1M context!
        let idx_rows = compute_m
            .min((20_971_520 / max_score_stride).clamp(crate::kimi31::model::state::MAX_VERIFY, IDX_SCORE_ROWS))
            .max(1);
        let idx_max_pages = ((max_score_stride + crate::kimi31::model::state::DSA_PAGE_SIZE - 1)
            / crate::kimi31::model::state::DSA_PAGE_SIZE)
            .max(1);
        let is_tfq5 = cfg.pack_format.is_tfq5();
        let moe_in_u16 = if is_tfq5 {
            (compute_m * topk * (d_lat / 2)).max(32 * topk * d_lat)
        } else {
            compute_m * topk * d_lat
        };
        let moe_mid_u16 = if is_tfq5 {
            (compute_m * topk * (i_moe / 2)).max(32 * topk * i_moe)
        } else {
            compute_m * topk * i_moe
        };
        let moe_w2_elems = if is_tfq5 {
            32 * topk * d_lat
        } else {
            compute_m * topk * d_lat
        };
        // W3: WY KDA sub-chunk cap (multiple of 64; 512 on TP>=4 = 28.6 MiB on TP=8, 256 on TP<=2)
        let wy_max_sub = if compute_m >= 128 {
            let cap = if rank.world >= 4 { 512 } else { 256 };
            ((compute_m.min(cap) + 63) / 64) * 64
        } else {
            64
        };
        let wy_max_chk = wy_max_sub / 64;
        let wy_tok_elems = wy_max_sub * h_loc * 128;

        Ok(Self {
            max_m,
            compute_m,
            max_score_stride,
            idx_score_rows: idx_rows,
            res_prefix: dev.alloc_zeros::<u16>(max_m * h)?,
            res_blocks: dev.alloc_zeros::<u16>(max_m * cfg.num_residual_blocks() * h)?,
            norm_out: dev.alloc_zeros::<u16>(max_m * h)?,
            delta_bf16: dev.alloc_zeros::<u16>(max_m * h)?,
            allreduce_f32: dev.alloc_zeros::<f32>(compute_m.min(512) * h)?,
            exl3_a_h128: dev.alloc_zeros::<u16>(exl3_m * max_k)?,
            exl3_c_raw: dev.alloc_zeros::<f32>(exl3_m * max_n)?,
            exl3_a_h128_multi: dev.alloc_zeros::<u16>(5 * 16 * h)?,
            shared_exl3_a_h128: dev.alloc_zeros::<u16>(exl3_m * h.max(shared_loc))?,
            shared_exl3_c_raw: dev.alloc_zeros::<f32>(shared_c_raw_elems)?,
            nv4_pf_xq: dev.alloc_zeros::<u32>((nv4_nmt * nv4_nks * 128).max(1))?,
            nv4_pf_xs: dev.alloc_zeros::<u32>((nv4_nmt * nv4_nks * 16).max(1))?,
            shared_nv4_pf_xq: dev.alloc_zeros::<u32>((nv4_nmt * shared_nv4_nks * 128).max(1))?,
            shared_nv4_pf_xs: dev.alloc_zeros::<u32>((nv4_nmt * shared_nv4_nks * 16).max(1))?,
            nv4_dec_max_k: max_k,
            nv4_dec_x_f16: dev.alloc_zeros::<u16>(crate::kimi31::model::state::MAX_VERIFY * max_k)?,
            nv4_dec_x_sc: dev.alloc_zeros::<f32>(crate::kimi31::model::state::MAX_VERIFY)?,
            shared_nv4_dec_max_k: h.max(shared_loc),
            shared_nv4_dec_x_f16: dev.alloc_zeros::<u16>(crate::kimi31::model::state::MAX_VERIFY * h.max(shared_loc))?,
            shared_nv4_dec_x_sc: dev.alloc_zeros::<f32>(crate::kimi31::model::state::MAX_VERIFY)?,
            kda_q: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_k: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_v: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_q_c: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_k_c: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_v_c: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_g: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_fa: dev.alloc_zeros::<u16>(compute_m * 128)?,
            kda_fb: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            kda_beta: dev.alloc_zeros::<u16>(compute_m * h_loc)?,
            kda_out: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            dsa_qa: dev.alloc_zeros::<u16>(compute_m * cfg.q_lora_rank)?,
            dsa_qa_norm: dev.alloc_zeros::<u16>(compute_m * cfg.q_lora_rank)?,
            dsa_qb: dev.alloc_zeros::<u16>(compute_m * h_loc * 192)?,
            dsa_kva: dev.alloc_zeros::<u16>(compute_m * 640)?, // 576 (BF16) or 640 (EXL3 128-padded)
            dsa_g: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            dsa_q_abs: dev.alloc_zeros::<f32>(compute_m * h_loc * 576)?,
            dsa_o_lat: dev.alloc_zeros::<f32>(compute_m * h_loc * 512)?,
            dsa_split_o: dev.alloc_zeros::<f32>(256 * h_loc * 512)?,
            dsa_split_ml: dev.alloc_zeros::<f32>(256 * h_loc * 2)?,
            dsa_attn_out: dev.alloc_zeros::<u16>(compute_m * h_loc * 128)?,
            idx_q: dev.alloc_zeros::<u16>(compute_m * 4096)?,
            idx_q_i8: dev.alloc_zeros::<u8>(256 * 4096)?,
            idx_hw_eff: dev.alloc_zeros::<f32>(256 * 32)?,
            idx_k_raw: dev.alloc_zeros::<u16>(compute_m * 128)?,
            idx_hw: dev.alloc_zeros::<u16>(compute_m * 32)?,
            idx_scores: dev.alloc_zeros::<f32>(idx_rows * max_score_stride)?,
            idx_sel: dev.alloc_zeros::<i32>(compute_m * cfg.dsa.index_topk)?,
            idx_cnt: dev.alloc_zeros::<i32>(compute_m)?,
            idx_max_pages,
            idx_page_ub: dev.alloc_zeros::<f32>(idx_rows * idx_max_pages)?,
            idx_seed_pages: dev.alloc_zeros::<i32>(idx_rows * 16)?,
            idx_seed_mask: dev.alloc_zeros::<u8>(idx_rows * idx_max_pages)?,
            idx_page_state: dev.alloc_zeros::<u8>(idx_rows * idx_max_pages)?,
            idx_seed_scores: dev.alloc_zeros::<f32>(idx_rows * 4096)?,
            mlp_gate: dev.alloc_zeros::<u16>(compute_m * mlp_max)?,
            mlp_up: dev.alloc_zeros::<u16>(compute_m * mlp_max)?,
            mlp_mid: dev.alloc_zeros::<u16>(compute_m * mlp_max)?,
            shared_out: dev.alloc_zeros::<u16>(compute_m * h)?,
            moe_norm_slice_bf16: dev.alloc_zeros::<u16>(compute_m * (h / rank.world))?,
            moe_lat_router_bf16: dev.alloc_zeros::<u16>(max_m * (d_lat + cfg.num_experts))?,
            topk_ids: dev.alloc_zeros::<i32>(compute_m * topk)?,
            topk_w: dev.alloc_zeros::<f32>(compute_m * topk)?,
            moe_rank_prices: dev.alloc_zeros::<f32>(8)?,
            latent_norm: dev.alloc_zeros::<u16>(compute_m * d_lat)?,
            moe_sorted_pairs: dev.alloc_zeros::<i32>(compute_m * topk)?,
            moe_tile_loc: dev.alloc_zeros::<i32>(compute_m * topk)?,
            moe_tile_start: dev.alloc_zeros::<i32>(compute_m * topk)?,
            moe_tile_len: dev.alloc_zeros::<i32>(compute_m * topk)?,
            moe_ntiles: dev.alloc_zeros::<i32>(1)?,
            moe_in_h128: dev.alloc_zeros::<u16>(moe_in_u16)?,
            moe_in_w3_h128: dev.alloc_zeros::<u16>(moe_in_u16)?,
            moe_in_sc1: dev.alloc_zeros::<f32>(compute_m * topk * (d_lat / 128))?,
            moe_in_sc3: dev.alloc_zeros::<f32>(compute_m * topk * (d_lat / 128))?,
            moe_g_raw: dev.alloc_zeros::<f32>(compute_m * topk * i_moe)?,
            moe_u_raw: dev.alloc_zeros::<f32>(compute_m * topk * i_moe)?,
            moe_mid_h128: dev.alloc_zeros::<u16>(moe_mid_u16)?,
            moe_mid_sc: dev.alloc_zeros::<f32>(compute_m * topk * (i_moe / 128))?,
            moe_w2_raw: dev.alloc_zeros::<f32>(moe_w2_elems)?,
            moe_out_q1417: dev.alloc_zeros::<i32>(compute_m * d_lat)?,
            moe_out_f32: dev.alloc_zeros::<f32>(compute_m * d_lat)?,
            moe_out_bf16: dev.alloc_zeros::<u16>(max_m * d_lat)?,
            routed_up_local: dev.alloc_zeros::<u16>(compute_m * (h / rank.world))?,
            wy_max_sub,
            wy_q_prep: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_k_prep: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_v_prep: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_g_log: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_rate_prep: dev.alloc_zeros::<f32>(wy_max_sub * h_loc)?,
            wy_w_buf: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_u_buf: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_p_buf: dev.alloc_zeros::<f32>(wy_max_chk * h_loc * 4096)?,
            wy_k_dec: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_q_dec: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            wy_exp_g63: dev.alloc_zeros::<f32>(wy_max_chk * h_loc * 128)?,
            wy_y_tmp: dev.alloc_zeros::<f32>(wy_tok_elems)?,
            kda_dfs_arrivals: dev.alloc_zeros::<u32>(h_loc.max(1))?,
            tree_parents: dev.alloc_zeros::<i32>(crate::kimi31::dspark::tree::MAX_TREE_NODES)?,
            tree_anc_masks: dev.alloc_zeros::<u16>(crate::kimi31::dspark::tree::MAX_TREE_NODES)?,
            tree_commit_path: dev.alloc_zeros::<i32>(crate::kimi31::dspark::tree::MAX_TREE_NODES)?,
            dsa_compact_ptrs: dev.alloc_zeros::<u64>(cfg.dsa.dsa_layers.len().max(1))?,
            logits_bf16: dev.alloc_zeros::<u16>(logits_rows * rank.vocab_local())?,
            argmax_val: dev.alloc_zeros::<f32>(max_m)?,
            argmax_idx: dev.alloc_zeros::<i32>(max_m)?,
            topk_val: dev.alloc_zeros::<f32>(crate::kimi31::model::state::MAX_VERIFY * 64)?,
            topk_idx: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_VERIFY * 64)?,
            token_ids: dev.alloc_zeros::<i32>(max_m)?,
            cache_pos: dev.alloc_zeros::<i32>(max_m)?,
            kv_lens: dev.alloc_zeros::<i32>(max_m)?,
            kv_bases: dev.alloc_zeros::<i32>(max_m)?,
            lane_tok_start: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_LANES)?,
            lane_tok_len: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_LANES)?,
            lane_kv_base: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_LANES)?,
            lane_rec_tbls: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_q_conv_tbls: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_k_conv_tbls: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_v_conv_tbls: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_base_rec: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_log_sk: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_log_sg: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_log_delta: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_snap_q: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_snap_k: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_snap_v: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            lane_tap_ptrs: dev.alloc_zeros::<u64>(crate::kimi31::model::state::MAX_LANES)?,
            packed_row_lane: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_VERIFY)?,
            packed_row_off: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_VERIFY)?,
            pen_cap: 16_384,
            d_pen_rows: dev.alloc_zeros::<i32>(16_384)?,
            d_pen_toks: dev.alloc_zeros::<u32>(16_384)?,
            d_pen_cnts: dev.alloc_zeros::<i32>(16_384)?,
            d_pen_rep: dev.alloc_zeros::<f32>(max_m)?,
            d_pen_freq: dev.alloc_zeros::<f32>(max_m)?,
            d_pen_pres: dev.alloc_zeros::<f32>(max_m)?,
            schema_cap_words: crate::kimi31::model::state::MAX_VERIFY
                * crate::json_schema::vocab_words(cfg.vocab_size),
            d_schema_words: dev.alloc_zeros::<u32>(
                (crate::kimi31::model::state::MAX_VERIFY
                    * crate::json_schema::vocab_words(cfg.vocab_size))
                .max(1),
            )?,
            d_schema_flags: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_VERIFY)?,
        })
    }
}
