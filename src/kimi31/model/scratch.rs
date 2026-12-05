//! `kimi31::model::scratch` — Pre-allocated GPU scratch arena for Kimi-K3.1-Pro forward passes
//! (up to `max_m` tokens per chunk, e.g., `max_m = 64` for prefill chunks and `M = 1` for decode).

use crate::kimi31::config::Kimi31Config;
use crate::kimi31::tp::shard::Rank;
use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice};
use std::sync::Arc;

/// Maximum tokens per prefill/verify chunk (`Scratch::max_m`).
pub const MAX_M: usize = 64;

pub struct Scratch {
    pub max_m: usize,
    pub max_score_stride: usize,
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
    pub idx_k_raw: CudaSlice<u16>,      // [max_m, 128]
    pub idx_hw: CudaSlice<u16>,         // [max_m, 32]
    pub idx_scores: CudaSlice<f32>,     // [max_m, max_score_stride]
    pub idx_sel: CudaSlice<i32>,        // [max_m, index_topk]
    pub idx_cnt: CudaSlice<i32>,        // [max_m]
    // Dense MLP / Shared Expert / Latent MoE workspace
    pub mlp_gate: CudaSlice<u16>,       // [max_m, max(dense_loc, shared_loc)]
    pub mlp_up: CudaSlice<u16>,         // [max_m, max(dense_loc, shared_loc)]
    pub mlp_mid: CudaSlice<u16>,        // [max_m, max(dense_loc, shared_loc)]
    pub shared_out: CudaSlice<u16>,     // [max_m, H]
    pub moe_norm_slice_bf16: CudaSlice<u16>, // [max_m, H / world] BF16 (K-slice input for routed_down + gate_w)
    pub moe_lat_router_bf16: CudaSlice<u16>, // [max_m * (D_lat + E)] BF16 (fused 1-shot AllReduce: [0..m*D_lat)=latent_in, [m*D_lat..)=router_logits)
    pub topk_ids: CudaSlice<i32>,       // [max_m, topk]
    pub topk_w: CudaSlice<f32>,         // [max_m, topk]
    pub latent_norm: CudaSlice<u16>,    // [max_m, D_lat]
    pub moe_sorted_pairs: CudaSlice<i32>, // [max_m * topk] grouped local (token, slot) pair indices
    pub moe_tile_loc: CudaSlice<i32>,     // [max_m * topk] local expert ID per grouped tile
    pub moe_tile_start: CudaSlice<i32>,   // [max_m * topk] start offset in moe_sorted_pairs
    pub moe_tile_len: CudaSlice<i32>,     // [max_m * topk] pair count (1..=16) per grouped tile
    pub moe_ntiles: CudaSlice<i32>,       // [1] active grouped tile count
    pub moe_in_h128: CudaSlice<u16>,    // [max_m * topk, D_lat] F16 (w1)
    pub moe_in_w3_h128: CudaSlice<u16>, // [max_m * topk, D_lat] F16 (w3, fused prep)
    pub moe_g_raw: CudaSlice<f32>,      // [max_m * topk, I_moe] F32
    pub moe_u_raw: CudaSlice<f32>,      // [max_m * topk, I_moe] F32
    pub moe_mid_h128: CudaSlice<u16>,   // [max_m * topk, I_moe] F16
    pub moe_w2_raw: CudaSlice<f32>,     // [max_m * topk, D_lat] F32
    pub moe_out_f32: CudaSlice<f32>,    // [max_m, D_lat] F32
    pub moe_out_bf16: CudaSlice<u16>,   // [max_m, D_lat] BF16
    pub routed_up_local: CudaSlice<u16>,// [max_m, H / world] BF16 (N-sliced routed_expert_up_proj)
    // Output head & token meta
    pub logits_bf16: CudaSlice<u16>,    // [max_m, V_local]
    pub argmax_val: CudaSlice<f32>,     // [max_m]
    pub argmax_idx: CudaSlice<i32>,     // [max_m]
    pub topk_val: CudaSlice<f32>,       // [64] top-64 local vocab candidate logits
    pub topk_idx: CudaSlice<i32>,       // [64] top-64 local vocab global token IDs
    pub token_ids: CudaSlice<i32>,      // [max_m]
    pub cache_pos: CudaSlice<i32>,      // [max_m]
    pub kv_lens: CudaSlice<i32>,        // [max_m]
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
        let i_moe = cfg.moe_intermediate_size;
        let topk = cfg.num_experts_per_token;
        let mlp_max = rank.dense_local().max(rank.shared_local());
        let shared_loc = rank.shared_local();
        let max_k = h.max(mlp_max).max(h_loc * 128).max(d_lat);
        let max_n = rank.vocab_local().max(mlp_max).max(h_loc * 192).max(h).max(4096);
        let shared_c_raw_elems = (max_m * h.max(shared_loc)).max(16 * 16 * shared_loc.max(128));
        let max_score_stride = max_seq_len.min(131_072);

        Ok(Self {
            max_m,
            max_score_stride,
            res_prefix: dev.alloc_zeros::<u16>(max_m * h)?,
            res_blocks: dev.alloc_zeros::<u16>(max_m * cfg.num_residual_blocks() * h)?,
            norm_out: dev.alloc_zeros::<u16>(max_m * h)?,
            delta_bf16: dev.alloc_zeros::<u16>(max_m * h)?,
            allreduce_f32: dev.alloc_zeros::<f32>(max_m * h)?,
            exl3_a_h128: dev.alloc_zeros::<u16>(max_m * max_k)?,
            exl3_c_raw: dev.alloc_zeros::<f32>(max_m * max_n)?,
            exl3_a_h128_multi: dev.alloc_zeros::<u16>(5 * 16 * h)?,
            shared_exl3_a_h128: dev.alloc_zeros::<u16>(max_m * h.max(shared_loc))?,
            shared_exl3_c_raw: dev.alloc_zeros::<f32>(shared_c_raw_elems)?,
            kda_q: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_k: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_v: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_q_c: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_k_c: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_v_c: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_g: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_fa: dev.alloc_zeros::<u16>(max_m * 128)?,
            kda_fb: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            kda_beta: dev.alloc_zeros::<u16>(max_m * h_loc)?,
            kda_out: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            dsa_qa: dev.alloc_zeros::<u16>(max_m * cfg.q_lora_rank)?,
            dsa_qa_norm: dev.alloc_zeros::<u16>(max_m * cfg.q_lora_rank)?,
            dsa_qb: dev.alloc_zeros::<u16>(max_m * h_loc * 192)?,
            dsa_kva: dev.alloc_zeros::<u16>(max_m * 640)?, // 576 (BF16) or 640 (EXL3 128-padded)
            dsa_g: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            dsa_q_abs: dev.alloc_zeros::<f32>(max_m * h_loc * 576)?,
            dsa_o_lat: dev.alloc_zeros::<f32>(max_m * h_loc * 512)?,
            dsa_split_o: dev.alloc_zeros::<f32>(256 * h_loc * 512)?,
            dsa_split_ml: dev.alloc_zeros::<f32>(256 * h_loc * 2)?,
            dsa_attn_out: dev.alloc_zeros::<u16>(max_m * h_loc * 128)?,
            idx_q: dev.alloc_zeros::<u16>(max_m * 4096)?,
            idx_k_raw: dev.alloc_zeros::<u16>(max_m * 128)?,
            idx_hw: dev.alloc_zeros::<u16>(max_m * 32)?,
            idx_scores: dev.alloc_zeros::<f32>(max_m * max_score_stride)?,
            idx_sel: dev.alloc_zeros::<i32>(max_m * cfg.dsa.index_topk)?,
            idx_cnt: dev.alloc_zeros::<i32>(max_m)?,
            mlp_gate: dev.alloc_zeros::<u16>(max_m * mlp_max)?,
            mlp_up: dev.alloc_zeros::<u16>(max_m * mlp_max)?,
            mlp_mid: dev.alloc_zeros::<u16>(max_m * mlp_max)?,
            shared_out: dev.alloc_zeros::<u16>(max_m * h)?,
            moe_norm_slice_bf16: dev.alloc_zeros::<u16>(max_m * (h / rank.world))?,
            moe_lat_router_bf16: dev.alloc_zeros::<u16>(max_m * (d_lat + cfg.num_experts))?,
            topk_ids: dev.alloc_zeros::<i32>(max_m * topk)?,
            topk_w: dev.alloc_zeros::<f32>(max_m * topk)?,
            latent_norm: dev.alloc_zeros::<u16>(max_m * d_lat)?,
            moe_sorted_pairs: dev.alloc_zeros::<i32>(max_m * topk)?,
            moe_tile_loc: dev.alloc_zeros::<i32>(max_m * topk)?,
            moe_tile_start: dev.alloc_zeros::<i32>(max_m * topk)?,
            moe_tile_len: dev.alloc_zeros::<i32>(max_m * topk)?,
            moe_ntiles: dev.alloc_zeros::<i32>(1)?,
            moe_in_h128: dev.alloc_zeros::<u16>(max_m * topk * d_lat)?,
            moe_in_w3_h128: dev.alloc_zeros::<u16>(max_m * topk * d_lat)?,
            moe_g_raw: dev.alloc_zeros::<f32>(max_m * topk * i_moe)?,
            moe_u_raw: dev.alloc_zeros::<f32>(max_m * topk * i_moe)?,
            moe_mid_h128: dev.alloc_zeros::<u16>(max_m * topk * i_moe)?,
            moe_w2_raw: dev.alloc_zeros::<f32>(max_m * topk * d_lat)?,
            moe_out_f32: dev.alloc_zeros::<f32>(max_m * d_lat)?,
            moe_out_bf16: dev.alloc_zeros::<u16>(max_m * d_lat)?,
            routed_up_local: dev.alloc_zeros::<u16>(max_m * (h / rank.world))?,
            logits_bf16: dev.alloc_zeros::<u16>(max_m * rank.vocab_local())?,
            argmax_val: dev.alloc_zeros::<f32>(max_m)?,
            argmax_idx: dev.alloc_zeros::<i32>(max_m)?,
            topk_val: dev.alloc_zeros::<f32>(crate::kimi31::model::state::MAX_VERIFY * 64)?,
            topk_idx: dev.alloc_zeros::<i32>(crate::kimi31::model::state::MAX_VERIFY * 64)?,
            token_ids: dev.alloc_zeros::<i32>(max_m)?,
            cache_pos: dev.alloc_zeros::<i32>(max_m)?,
            kv_lens: dev.alloc_zeros::<i32>(max_m)?,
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
