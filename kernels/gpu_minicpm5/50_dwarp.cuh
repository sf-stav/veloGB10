// =============================================================================
// kernels/gpu_minicpm5/50_dwarp.cuh — `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` Kernels
//   - Sampling conditioner MLP (`samp_fc1 -> SiLU -> samp_fc2 -> SiLU -> samp_to_h`)
//   - Block input builder (`anchor/mask + Carry-Over Edit + Pivot-Tree commit_embed
//     + slot_pos_embed + samp_h`) across batched `c = 1..32` lanes (`total_rows <= 64`)
//   - Context KV write (k_norm + NeoX RoPE `theta=5e6` -> ring `[lanes][kv_cap][nkv][128]`)
//   - Block Q/K/V prep (`q_norm` + `k_norm` + NeoX RoPE `theta=5e6`)
//   - Bidirectional-Block GQA Tensor Core + general warp-per-head attention with
//     per-row `intra_mask` bitmask (supports both chain `B=8/16` AND Pivot-Tree!)
//   - CP Trilinear Markov prep (`delta_down`, `pair_gate`, `conf_h`) + Batched Multi-Lane
//     Markov decoder + `confidence_head([h_fin; w1[prev]])` + `T=0`/`T>0` Top-K/Top-P/Min-P
//     sampler & sparse distribution exporter for exact Leviathan verification!
//
// Strictly 0 `.local` stack frames, 100% PDL (`MC5_PDL_ENTRY()`).
// =============================================================================
#pragma once

__device__ __forceinline__ float mc5_gpu_u01(uint64_t seed, int step) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(step + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float mc5_penalize_one(
    float l, int cnt, float rep_pen, float freq_pen, float pres_pen
) {
    if (cnt <= 0) return l;
    if (rep_pen != 1.0f) {
        l = (l > 0.0f) ? __fdiv_rn(l, rep_pen) : __fmul_rn(l, rep_pen);
    }
    if (freq_pen != 0.0f) l = __fmaf_rn(-(float)cnt, freq_pen, l);
    if (pres_pen != 0.0f) l = __fsub_rn(l, pres_pen);
    return l;
}

__device__ __forceinline__ float mc5_block_sum256(float v) {
    __shared__ float s8[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = mc5_warp_sum(v);
    if (lane == 0) s8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s8[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
        if (lane == 0) s8[0] = t;
    }
    __syncthreads();
    return s8[0];
}

// 1. Sampling Conditioner MLP: `[t, t^2, is_samp, top_p]` -> `samp_h[lane, H]`
//    Matches `MiniCPM5DWarpV1.encode_sampling` exactly!
//    Grid: (num_lanes, ceil(H / 256), 1), Block: 256 (samp_dim = 128, H = 2048).
//    Early-exits inactive physical lanes (`lane_temp[lid] < -0.5f`) so solo decode runs only 1 lane!
extern "C" __global__ void __launch_bounds__(256) mc5_dwarp_encode_sampling(
    const float* __restrict__ lane_temp,       // [num_lanes] (< -0.5f => inactive lane, skip!)
    const float* __restrict__ lane_top_p,      // [num_lanes]
    const __nv_bfloat16* __restrict__ fc1_w,   // [128, 4]
    const __nv_bfloat16* __restrict__ fc1_b,   // [128]
    const __nv_bfloat16* __restrict__ fc2_w,   // [128, 128]
    const __nv_bfloat16* __restrict__ fc2_b,   // [128]
    const __nv_bfloat16* __restrict__ to_h_w,  // [H, 128]
    float* __restrict__ samp_h_out,            // [num_lanes, H] F32
    int num_lanes, int H, int samp_dim
) {
    MC5_PDL_ENTRY();
    __shared__ float s_z1[128];
    __shared__ float s_z2[128];
    const int lid = (int)blockIdx.x, h_blk = (int)blockIdx.y, tid = (int)threadIdx.x;
    if (lid >= num_lanes) return;
    const float raw_t = lane_temp[lid];
    if (raw_t < -0.5f) return;

    const float t_norm = fminf(2.0f, fmaxf(0.0f, raw_t));
    const float is_samp = (t_norm > 1.0e-4f) ? 1.0f : 0.0f;
    const float tp_norm = fminf(1.0f, fmaxf(0.0f, lane_top_p[lid]));
    const float f0 = mc5_bf16_round(t_norm);
    const float f1 = mc5_bf16_round(__fmul_rn(t_norm, t_norm));
    const float f2 = is_samp;
    const float f3 = mc5_bf16_round(tp_norm);

    if (tid < samp_dim) {
        const __nv_bfloat16* w = fc1_w + tid * 4;
        float acc = __bfloat162float(fc1_b[tid]);
        acc = __fmaf_rn(f0, __bfloat162float(w[0]), acc);
        acc = __fmaf_rn(f1, __bfloat162float(w[1]), acc);
        acc = __fmaf_rn(f2, __bfloat162float(w[2]), acc);
        acc = __fmaf_rn(f3, __bfloat162float(w[3]), acc);
        s_z1[tid] = mc5_bf16_round(mc5_silu(mc5_bf16_round(acc)));
    }
    __syncthreads();

    if (tid < samp_dim) {
        const __nv_bfloat16* w = fc2_w + (size_t)tid * samp_dim;
        float acc = __bfloat162float(fc2_b[tid]);
        for (int j = 0; j < samp_dim; ++j) {
            acc = __fmaf_rn(s_z1[j], __bfloat162float(w[j]), acc);
        }
        s_z2[tid] = mc5_bf16_round(mc5_silu(mc5_bf16_round(acc)));
    }
    __syncthreads();

    const int i_start = h_blk * 256 + tid;
    const int i_step  = (int)gridDim.y * 256;
    float* dst = samp_h_out + (size_t)lid * H;
    for (int i = i_start; i < H; i += i_step) {
        const __nv_bfloat16* w = to_h_w + (size_t)i * samp_dim;
        float acc = 0.0f;
        for (int j = 0; j < samp_dim; ++j) {
            acc = __fmaf_rn(s_z2[j], __bfloat162float(__ldg(&w[j])), acc);
        }
        dst[i] = mc5_bf16_round(acc);
    }
}

// 2. DWarp Block Input Builder (matches `MiniCPM5DWarpV1.forward_sequence` lines 401-418!)
//    Supports batched `c = 1..32` lanes (`total_rows <= 64`), Carry-Over Edit, Pivot-Tree commit,
//    `slot_pos_embed[depth]`, and `samp_h[lane]`.
//    Grid: (total_rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) mc5_dwarp_block_in(
    const __nv_bfloat16* __restrict__ embed_table,    // [V_full, H] BF16 (or target embed)
    const int32_t* __restrict__ row_tok_id,           // [total_rows] (anchor_tok for slot 0, mask_id=5 for slots 1..B-1)
    const int32_t* __restrict__ row_depth,            // [total_rows] in [0..15]
    const int32_t* __restrict__ row_lane,             // [total_rows]
    const float* __restrict__ edit_proj_out,          // nullable [total_rows, H] F32 (`edit_proj(edit_emb)`)
    const float* __restrict__ edit_mask,              // nullable [total_rows] F32 {0.0, 1.0}
    const __nv_bfloat16* __restrict__ edit_gate,      // [H] BF16
    const int32_t* __restrict__ commit_tok_id,        // nullable [total_rows] (-1 or unused if commit_mask==0)
    const float* __restrict__ commit_mask,            // nullable [total_rows] F32 {0.0, 1.0}
    const __nv_bfloat16* __restrict__ commit_embed,   // [H] BF16
    const __nv_bfloat16* __restrict__ slot_pos_embed, // [16, H] BF16
    const float* __restrict__ samp_h,                 // [num_lanes, H] F32
    __nv_bfloat16* __restrict__ h_out_bf16,           // [total_rows, H] BF16 (unlocks ST-TP-004 fused AR+ResNorm!)
    int total_rows, int H, int v_off, int v_local
) {
    MC5_PDL_ENTRY();
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= total_rows) return;

    const int tok = row_tok_id[row];
    const int rel = tok - v_off;
    const bool tok_hit = (rel >= 0 && rel < v_local);
    const __nv_bfloat16* tok_emb = tok_hit ? (embed_table + (size_t)rel * H) : nullptr;

    const int depth = min(15, max(0, row_depth[row]));
    const int lid   = row_lane[row];
    const float em  = (edit_mask != nullptr && edit_proj_out != nullptr) ? edit_mask[row] : 0.0f;
    const float cm  = (commit_mask != nullptr && commit_tok_id != nullptr) ? commit_mask[row] : 0.0f;
    const int ctok  = (cm != 0.0f) ? commit_tok_id[row] : -1;
    const int crel  = ctok - v_off;
    const bool c_hit = (cm != 0.0f && crel >= 0 && crel < v_local);
    const __nv_bfloat16* c_emb = c_hit ? (embed_table + (size_t)crel * H) : nullptr;

    const __nv_bfloat16* sp_emb = slot_pos_embed + (size_t)depth * H;
    const float* sh = samp_h + (size_t)lid * H;
    const float* ep = (em != 0.0f) ? (edit_proj_out + (size_t)row * H) : nullptr;
    __nv_bfloat16* dst = h_out_bf16 + (size_t)row * H;

    for (int i = tid; i < H; i += 256) {
        float h = tok_hit ? __bfloat162float(tok_emb[i]) : 0.0f;
        if (em != 0.0f) {
            const float g = __fmul_rn(tanhf(__bfloat162float(edit_gate[i])), em);
            h = mc5_bf16_round(__fmaf_rn(g, ep[i], h));
        }
        if (cm != 0.0f) {
            const float ce = (c_hit ? __bfloat162float(c_emb[i]) : 0.0f);
            const float cv = mc5_bf16_round(__fadd_rn(ce, __bfloat162float(commit_embed[i])));
            h = mc5_bf16_round(__fmaf_rn(cv, cm, __fmul_rn(h, __fsub_rn(1.0f, cm))));
        }
        h = mc5_bf16_round(__fadd_rn(h, __bfloat162float(sp_emb[i])));
        h = mc5_bf16_round(__fadd_rn(h, sh[i]));
        dst[i] = __float2bfloat16_rn(h);
    }
}

// 3. DWarp Context KV Write: `k_norm` (eps=1e-6) + NeoX RoPE (`theta=5e6`) -> per-lane ring!
//    Grid: (2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) mc5_dwarp_ctx_kv_write(
    const float* __restrict__ kv_in,     // [rows][2 * nkv * 128] F32 (packed [K | V])
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] BF16
    const float* __restrict__ inv_freq,  // [64] F32
    const int32_t* __restrict__ row_pos, // [rows]
    const int32_t* __restrict__ row_lane,// [rows]
    __nv_bfloat16* __restrict__ ctx_k,   // [lanes][kv_cap][nkv * 128]
    __nv_bfloat16* __restrict__ ctx_v,   // [lanes][kv_cap][nkv * 128]
    int rows, int nkv, int kv_cap, float eps
) {
    MC5_PDL_ENTRY();
    const int hb = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (hb >= 2 * nkv || row >= rows) return;

    const bool is_k = (hb < nkv);
    const int kvh   = is_k ? hb : (hb - nkv);
    const float* src = kv_in + ((size_t)row * (2 * nkv) + hb) * 128;
    float v0 = mc5_bf16_round(src[tid]);
    float v1 = mc5_bf16_round(src[tid + 64]);

    if (is_k) {
        const float ss = mc5_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(mc5_bf16_round(__fmul_rn(v0, inv)), __bfloat162float(k_norm_w[tid]));
        v1 = __fmul_rn(mc5_bf16_round(__fmul_rn(v1, inv)), __bfloat162float(k_norm_w[tid + 64]));
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        mc5_sincos(theta, s, c);
        mc5_neox_rope(v0, v1, c, s);
    }

    const int pos = row_pos[row];
    const int lid = row_lane[row];
    const int slot = pos % kv_cap;
    __nv_bfloat16* dst = (is_k ? ctx_k : ctx_v) + (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128;
    dst[tid]      = __float2bfloat16_rn(v0);
    dst[tid + 64] = __float2bfloat16_rn(v1);
}

// 4. DWarp Block Q/K/V Prep: `q_norm`/`k_norm` (eps=1e-6) + NeoX RoPE (`theta=5e6`)
//    `qkv_in` per row: `[Q (nq*128) | K (nkv*128) | V (nkv*128)]`.
//    Grid: (nq + 2 * nkv, rows, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) mc5_dwarp_blk_qkv_neox(
    const float* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const float* __restrict__ inv_freq,         // [64]
    const int32_t* __restrict__ row_pos,        // [rows]
    float* __restrict__ q_out,                  // [rows][nq * 128] F32 (rounded BF16)
    __nv_bfloat16* __restrict__ blk_k,          // [rows][nkv * 128]
    __nv_bfloat16* __restrict__ blk_v,          // [rows][nkv * 128]
    int rows, int nq, int nkv, float eps
) {
    MC5_PDL_ENTRY();
    const int head = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int total_h = nq + 2 * nkv;
    if (head >= total_h || row >= rows) return;

    const float* src = qkv_in + ((size_t)row * total_h + head) * 128;
    float v0 = mc5_bf16_round(src[tid]);
    float v1 = mc5_bf16_round(src[tid + 64]);

    if (head < nq + nkv) {
        const __nv_bfloat16* nw = (head < nq) ? q_norm_w : k_norm_w;
        const float ss = mc5_sum64(__fmaf_rn(v0, v0, __fmul_rn(v1, v1)));
        const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / 128.0f, eps));
        v0 = __fmul_rn(mc5_bf16_round(__fmul_rn(v0, inv)), __bfloat162float(nw[tid]));
        v1 = __fmul_rn(mc5_bf16_round(__fmul_rn(v1, inv)), __bfloat162float(nw[tid + 64]));
        const float theta = __fmul_rn((float)row_pos[row], inv_freq[tid]);
        float s, c;
        mc5_sincos(theta, s, c);
        mc5_neox_rope(v0, v1, c, s);
    }

    if (head < nq) {
        float* dst = q_out + ((size_t)row * nq + head) * 128;
        dst[tid]      = mc5_bf16_round(v0);
        dst[tid + 64] = mc5_bf16_round(v1);
    } else if (head < nq + nkv) {
        const int kvh = head - nq;
        __nv_bfloat16* dst = blk_k + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
    } else {
        const int kvh = head - nq - nkv;
        __nv_bfloat16* dst = blk_v + ((size_t)row * nkv + kvh) * 128;
        dst[tid]      = __float2bfloat16_rn(v0);
        dst[tid + 64] = __float2bfloat16_rn(v1);
    }
}

// 5A. DWarp Flash-GQA Tensor Core Attention over `[ctx_kv_ring ; blk_kv]` with `intra_mask`!
//     Supports `gqa in {4, 8, 16}` (`gqa_shift in {2, 3, 4}`), batched `c = 1..32` lanes,
//     chain (`0xFFFF`) AND Pivot-Tree (`intra_mask[row]`), and Split-KV!
//     Grid: (nkv, ceil(rows / rows_per_cta), n_splits), Block: 128.
extern "C" __global__ void __launch_bounds__(128) mc5_dwarp_attn_gqa_tc(
    const float* __restrict__ q,             // [rows][nq * 128]
    const __nv_bfloat16* __restrict__ ctx_k, // [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ ctx_v, // [lanes][kv_cap][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_k, // [rows][nkv * 128]
    const __nv_bfloat16* __restrict__ blk_v, // [rows][nkv * 128]
    const int32_t* __restrict__ row_lane,    // [rows]
    const int32_t* __restrict__ lane_ctx_len,// [lanes] (== anchor_pos, strictly < anchor_pos!)
    const int32_t* __restrict__ lane_blk_r0, // [lanes]
    const int32_t* __restrict__ lane_blk_len,// [lanes] (<= 16)
    const uint16_t* __restrict__ intra_mask, // nullable [rows]: bit b = can attend to blk_r0 + b
    float* __restrict__ part_o,              // [n_splits][rows][nq][128]
    float* __restrict__ part_lse,            // [n_splits][rows][nq][2]
    __nv_bfloat16* __restrict__ direct_out,  // nullable [rows][nq * 128] BF16 when n_splits == 1
    int rows, int nq, int nkv, int kv_cap, int n_splits, int rows_per_cta, int gqa_shift, float scale
) {
    MC5_PDL_ENTRY();
    __shared__ uint16_t sQ[16][136];
    __shared__ uint16_t sK[32][136];
    __shared__ uint16_t sV[32][136];
    __shared__ float    sS[16][32];
    __shared__ uint16_t sP[16][32];
    __shared__ float    sM[16];
    __shared__ float    sL[16];
    __shared__ float    sAlpha[16];
    __shared__ uint16_t sMask[16];

    const int kvh = blockIdx.x, r0 = blockIdx.y * rows_per_cta, sp = blockIdx.z;
    if (kvh >= nkv || r0 >= rows || sp >= n_splits) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int gqa = 1 << gqa_shift, gqa_mask = gqa - 1;
    const int q_base_h = kvh * gqa;
    const int n_r = min(rows_per_cta, rows - r0);
    const int q_row_cnt = n_r * gqa;

    const int lid     = row_lane[r0];
    const int ctx_len = lane_ctx_len[lid];
    const int br0     = lane_blk_r0[lid];
    const int blen    = lane_blk_len[lid];

    const int min_pos = (ctx_len > kv_cap) ? (ctx_len - kv_cap) : 0;
    const int ctx_cnt = max(0, ctx_len - min_pos);
    const int chunk   = (ctx_cnt + n_splits - 1) / n_splits;
    const int p_lo    = min_pos + sp * chunk;
    const int p_hi    = min(ctx_len, p_lo + chunk);
    const int n_ctx   = max(0, p_hi - p_lo);
    const bool do_blk = (sp == n_splits - 1 && blen > 0);
    const int total_keys = n_ctx + (do_blk ? blen : 0);

    if (total_keys <= 0) {
        for (int qr = warp; qr < q_row_cnt; qr += 4) {
            const int r_idx = r0 + (qr >> gqa_shift);
            const int h_idx = q_base_h + (qr & gqa_mask);
            if (n_splits == 1 && direct_out != nullptr) {
                *reinterpret_cast<uint2*>(direct_out + ((size_t)r_idx * nq + h_idx) * 128 + lane * 4) = make_uint2(0u, 0u);
            } else {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                const size_t o_base  = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
                if (lane == 0) { part_lse[lse_idx + 0] = -3.402823466e+38f; part_lse[lse_idx + 1] = 0.0f; }
                *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        return;
    }

    if (tid < 16) {
        sM[tid] = -3.402823466e+38f; sL[tid] = 0.0f; sAlpha[tid] = 0.0f;
        if (tid < q_row_cnt) {
            const int r_idx = r0 + (tid >> gqa_shift);
            sMask[tid] = (intra_mask != nullptr) ? intra_mask[r_idx] : 0xFFFFu;
        } else {
            sMask[tid] = 0u;
        }
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qr = idx >> 6, d2 = (idx & 63) * 2;
        uint32_t packed = 0u;
        if (qr < q_row_cnt) {
            const int r_idx = r0 + (qr >> gqa_shift);
            const int h_idx = q_base_h + (qr & gqa_mask);
            const float2 q2 = *reinterpret_cast<const float2*>(q + ((size_t)r_idx * nq + h_idx) * 128 + d2);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(q2.x, q2.y);
            packed = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint32_t*>(&sQ[qr][d2]) = packed;
    }
    __syncthreads();

    float o_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[c][i] = 0.0f;

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        for (int qidx = tid; qidx < 32 * 32; qidx += 128) {
            const int tk = qidx >> 5, d4 = (qidx & 31) * 4, ki = k0 + tk;
            if (ki >= total_keys) {
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = make_uint2(0u, 0u);
            } else if (ki < n_ctx) {
                const int slot = (p_lo + ki) % kv_cap;
                const size_t off = (((size_t)lid * kv_cap + slot) * nkv + kvh) * 128 + d4;
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ctx_k) + off);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ctx_v) + off);
            } else {
                const int b = ki - n_ctx;
                const size_t off = ((size_t)(br0 + b) * nkv + kvh) * 128 + d4;
                *reinterpret_cast<uint2*>(&sK[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(blk_k) + off);
                *reinterpret_cast<uint2*>(&sV[tk][d4]) = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(blk_v) + off);
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        const int kb_row = warp * 8 + gid;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[gid][k + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[gid + 8][k + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kb_row][k + 8 + 2 * tig]);
            mc5_mma_bf16(sc, a0, a1, a2, a3, b0, b1);
        }
        sS[gid][warp * 8 + 2 * tig]         = __fmul_rn(sc[0], scale);
        sS[gid][warp * 8 + 2 * tig + 1]     = __fmul_rn(sc[1], scale);
        sS[gid + 8][warp * 8 + 2 * tig]     = __fmul_rn(sc[2], scale);
        sS[gid + 8][warp * 8 + 2 * tig + 1] = __fmul_rn(sc[3], scale);
        __syncthreads();

        const int ki_lane = k0 + lane;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            bool valid = (r < q_row_cnt) && (ki_lane < total_keys);
            if (valid && ki_lane >= n_ctx) {
                const int b = ki_lane - n_ctx;
                valid = (b < 16) && (((sMask[r] >> b) & 1u) != 0u);
            }
            const float sv = valid ? sS[r][lane] : -3.402823466e+38f;
            const float tile_m = mc5_warp_max(sv);
            const float m_old = sM[r];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old > -1e37f && m_new > -1e37f) ? expf(__fsub_rn(m_old, m_new)) : 0.f;
            const float pv = (valid && m_new > -1e37f) ? expf(__fsub_rn(sv, m_new)) : 0.f;
            const float tile_l = mc5_warp_sum(pv);
            const __nv_bfloat16 pb = __float2bfloat16_rn(pv);
            sP[r][lane] = *reinterpret_cast<const uint16_t*>(&pb);
            if (lane == 0) { sM[r] = m_new; sL[r] = __fmaf_rn(sL[r], alpha, tile_l); sAlpha[r] = alpha; }
        }
        __syncthreads();

        const float a_hi = sAlpha[gid], a_lo = sAlpha[gid + 8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[c][0] = __fmul_rn(o_acc[c][0], a_hi);
            o_acc[c][1] = __fmul_rn(o_acc[c][1], a_hi);
            o_acc[c][2] = __fmul_rn(o_acc[c][2], a_lo);
            o_acc[c][3] = __fmul_rn(o_acc[c][3], a_lo);
        }
        #pragma unroll
        for (int kb = 0; kb < 32; kb += 16) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 2 * tig]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 2 * tig]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sP[gid][kb + 8 + 2 * tig]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sP[gid + 8][kb + 8 + 2 * tig]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + gid;
                const uint32_t vb0 = (uint32_t)sV[kb + 2 * tig][col]     | ((uint32_t)sV[kb + 2 * tig + 1][col] << 16);
                const uint32_t vb1 = (uint32_t)sV[kb + 8 + 2 * tig][col] | ((uint32_t)sV[kb + 9 + 2 * tig][col] << 16);
                mc5_mma_bf16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    auto emit = [&](int qr, int i0, int i1) {
        if (qr >= q_row_cnt) return;
        const int r_idx = r0 + (qr >> gqa_shift);
        const int h_idx = q_base_h + (qr & gqa_mask);
        if (n_splits == 1 && direct_out != nullptr) {
            const float inv_l = (sL[qr] > 0.f) ? (1.0f / sL[qr]) : 0.f;
            __nv_bfloat16* dst = direct_out + ((size_t)r_idx * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                dst[col + 0] = __float2bfloat16_rn(__fmul_rn(o_acc[c][i0], inv_l));
                dst[col + 1] = __float2bfloat16_rn(__fmul_rn(o_acc[c][i1], inv_l));
            }
        } else {
            const size_t o_base = (((size_t)sp * rows + r_idx) * nq + h_idx) * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = warp * 32 + c * 8 + 2 * tig;
                part_o[o_base + col + 0] = o_acc[c][i0];
                part_o[o_base + col + 1] = o_acc[c][i1];
            }
            if (warp == 0 && tig == 0) {
                const size_t lse_idx = (((size_t)sp * rows + r_idx) * nq + h_idx) * 2;
                part_lse[lse_idx + 0] = sM[qr];
                part_lse[lse_idx + 1] = sL[qr];
            }
        }
    };
    emit(gid, 0, 1);
    emit(gid + 8, 2, 3);
}

// 5B. General Warp-Per-Head DWarp Attention (handles TP=3, TP=6 & arbitrary heterogeneous batches)
//     Grid: (nq, rows, n_splits), Block: 32.
extern "C" __global__ void __launch_bounds__(32) mc5_dwarp_attn_general(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ ctx_k, const __nv_bfloat16* __restrict__ ctx_v,
    const __nv_bfloat16* __restrict__ blk_k, const __nv_bfloat16* __restrict__ blk_v,
    const int32_t* __restrict__ row_lane, const int32_t* __restrict__ lane_ctx_len,
    const int32_t* __restrict__ lane_blk_r0, const int32_t* __restrict__ lane_blk_len,
    const int32_t* __restrict__ q_to_kvh, const uint16_t* __restrict__ intra_mask,
    float* __restrict__ part_o, float* __restrict__ part_lse, __nv_bfloat16* __restrict__ direct_out,
    int rows, int nq, int nkv, int kv_cap, int n_splits, float scale
) {
    MC5_PDL_ENTRY();
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    if (h >= nq || row >= rows || sp >= n_splits) return;

    const int lid = row_lane[row], ctx_len = lane_ctx_len[lid];
    const int br0 = lane_blk_r0[lid], blen = lane_blk_len[lid], kvh = q_to_kvh[h];
    const uint16_t imask = (intra_mask != nullptr) ? intra_mask[row] : 0xFFFFu;

    const int min_pos = (ctx_len > kv_cap) ? (ctx_len - kv_cap) : 0;
    const int ctx_cnt = max(0, ctx_len - min_pos);
    const int chunk   = (ctx_cnt + n_splits - 1) / n_splits;
    const int p_lo    = min_pos + sp * chunk;
    const int p_hi    = min(ctx_len, p_lo + chunk);
    const bool do_blk = (sp == n_splits - 1 && blen > 0);

    const float4 q4 = *reinterpret_cast<const float4*>(q + ((size_t)row * nq + h) * 128 + lane * 4);
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, m_max=-3.402823466e+38f, l_sum=0.f;

    auto attend = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint2 kr = *reinterpret_cast<const uint2*>(kp);
        const uint2 vr = *reinterpret_cast<const uint2*>(vp);
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
        float dot = __fmaf_rn(q4.x, kf0.x, __fmul_rn(q4.y, kf0.y));
        dot = __fmaf_rn(q4.z, kf1.x, __fmaf_rn(q4.w, kf1.y, dot));
        const float sc = __fmul_rn(mc5_warp_sum(dot), scale);
        const float m_new = fmaxf(m_max, sc);
        const float alpha = (m_max > -1e37f) ? expf(__fsub_rn(m_max, m_new)) : 0.f;
        const float beta  = expf(__fsub_rn(sc, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, beta);
        m_max = m_new;
        a0 = __fmaf_rn(a0, alpha, __fmul_rn(beta, vf0.x));
        a1 = __fmaf_rn(a1, alpha, __fmul_rn(beta, vf0.y));
        a2 = __fmaf_rn(a2, alpha, __fmul_rn(beta, vf1.x));
        a3 = __fmaf_rn(a3, alpha, __fmul_rn(beta, vf1.y));
    };

    for (int p = p_lo; p < p_hi; ++p) {
        const size_t off = (((size_t)lid * kv_cap + (p % kv_cap)) * nkv + kvh) * 128 + lane * 4;
        attend(ctx_k + off, ctx_v + off);
    }
    if (do_blk) {
        for (int b = 0; b < blen; ++b) {
            if (((imask >> b) & 1u) == 0u) continue;
            const size_t off = ((size_t)(br0 + b) * nkv + kvh) * 128 + lane * 4;
            attend(blk_k + off, blk_v + off);
        }
    }

    if (n_splits == 1 && direct_out != nullptr) {
        const float inv = (l_sum > 0.f) ? (1.0f / l_sum) : 0.f;
        __nv_bfloat16* dst = direct_out + ((size_t)row * nq + h) * 128 + lane * 4;
        dst[0] = __float2bfloat16_rn(__fmul_rn(a0, inv));
        dst[1] = __float2bfloat16_rn(__fmul_rn(a1, inv));
        dst[2] = __float2bfloat16_rn(__fmul_rn(a2, inv));
        dst[3] = __float2bfloat16_rn(__fmul_rn(a3, inv));
    } else {
        const size_t lse_idx = (((size_t)sp * rows + row) * nq + h) * 2;
        const size_t o_base  = (((size_t)sp * rows + row) * nq + h) * 128;
        *reinterpret_cast<float4*>(part_o + o_base + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) { part_lse[lse_idx + 0] = m_max; part_lse[lse_idx + 1] = l_sum; }
    }
}

// 6. CP Trilinear Precomputation per Slot:
//    - `dd_out[row, rank] = delta_down(fin_pred[row])` (`rank = 256`)
//    - `pg_out[row]       = 1.0 + tanh(dot(pair_gate_w, fin_pred[row]) + pair_gate_b)`
//    - `conf_h_out[row]   = dot(conf_w[0..H], fin_pred[row]) + conf_b`
//    Weight-reuse grid: `(total_rows + ceil(rank / 8), 1, 1)`, Block: `256` (`8` warps).
//      - CTAs `0..total_rows`: compute `pg_out[row]` & `conf_h_out[row]` (reads 8 KB/row).
//      - CTAs `total_rows .. total_rows + ceil(rank/8)`: each warp owns 1 `r in 0..rank`,
//        reads `delta_down_w[r]` ONCE via coalesced `uint4` (8 BF16s) and dots ALL `total_rows`!
//        (8x less DRAM traffic vs reading 1.05 MB `delta_down_w` per row!)
extern "C" __global__ void __launch_bounds__(256) mc5_dwarp_trilinear_prep(
    const __nv_bfloat16* __restrict__ fin_pred,     // [total_rows, H] BF16
    const __nv_bfloat16* __restrict__ delta_down_w, // [rank, H] BF16
    const __nv_bfloat16* __restrict__ pair_gate_w,  // [H] BF16
    float pair_gate_b,
    const __nv_bfloat16* __restrict__ conf_w_h,     // [H] BF16 (first H cols of confidence_head.proj.weight)
    float conf_b,
    float* __restrict__ dd_out,                     // [total_rows, rank] F32
    float* __restrict__ pg_out,                     // [total_rows] F32
    float* __restrict__ conf_h_out,                 // [total_rows] F32
    int total_rows, int H, int rank
) {
    MC5_PDL_ENTRY();
    const int bx = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (bx < total_rows) {
        const __nv_bfloat16* hr = fin_pred + (size_t)bx * H;
        float pg_acc = 0.0f, cf_acc = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float hv = __bfloat162float(__ldg(&hr[i]));
            pg_acc = __fmaf_rn(hv, __bfloat162float(__ldg(&pair_gate_w[i])), pg_acc);
            cf_acc = __fmaf_rn(hv, __bfloat162float(__ldg(&conf_w_h[i])), cf_acc);
        }
        const float pg_tot = mc5_block_sum256(pg_acc);
        __syncthreads();
        const float cf_tot = mc5_block_sum256(cf_acc);
        if (tid == 0) {
            pg_out[bx]     = __fadd_rn(1.0f, tanhf(__fadd_rn(pg_tot, pair_gate_b)));
            conf_h_out[bx] = __fadd_rn(cf_tot, conf_b);
        }
        return;
    }

    const int r = (bx - total_rows) * 8 + warp;
    if (r >= rank) return;
    const __nv_bfloat16* wr = delta_down_w + (size_t)r * H;

    if ((H & 7) == 0) {
        const int n8 = H >> 3;
        for (int row0 = 0; row0 < total_rows; row0 += 8) {
            const int nr = min(8, total_rows - row0);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = lane; k < n8; k += 32) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr) + k);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < nr) {
                        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(fin_pred + (size_t)(row0 + ri) * H) + k);
                        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                        const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
                        const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
                        float s = acc[ri];
                        s = __fmaf_rn(h0.x, w0.x, s); s = __fmaf_rn(h0.y, w0.y, s);
                        s = __fmaf_rn(h1.x, w1.x, s); s = __fmaf_rn(h1.y, w1.y, s);
                        s = __fmaf_rn(h2.x, w2.x, s); s = __fmaf_rn(h2.y, w2.y, s);
                        s = __fmaf_rn(h3.x, w3.x, s); s = __fmaf_rn(h3.y, w3.y, s);
                        acc[ri] = s;
                    }
                }
            }
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < nr) {
                    const float tot = mc5_warp_sum(acc[ri]);
                    if (lane == 0) dd_out[(size_t)(row0 + ri) * rank + r] = tot;
                }
            }
        }
    } else {
        for (int row = 0; row < total_rows; ++row) {
            const __nv_bfloat16* hr = fin_pred + (size_t)row * H;
            float dot = 0.0f;
            for (int i = lane; i < H; i += 32) dot = __fmaf_rn(__bfloat162float(hr[i]), __bfloat162float(wr[i]), dot);
            dot = mc5_warp_sum(dot);
            if (lane == 0) dd_out[(size_t)row * rank + r] = dot;
        }
    }
}

// 7. Batched Multi-Lane CP Trilinear Markov + Confidence Head + T=0 / T>0 Sampler!
//    Runs ALL `num_lanes <= 32` lanes in parallel (1 CTA of 256 threads per lane)!
//    Consumes gathered Top-S candidates `all_cand[tp_size][total_rows][s_loc]` (`uint2 = {gid, bitcast(base_logit)}`).
//    Outputs per lane:
//      - `out_drafts[lane, B_max]`: drafted token IDs
//      - `out_lens[lane]`: number of tokens drafted (`1..B_lane`, adaptive early stop via `conf_head`)
//      - `out_confs[lane, B_max]`: per-slot `sigmoid(conf_logit)` probabilities
//      - `out_sparse[lane, B_max, 64]`: exact `T > 0` filtered `(gid, prob)` pairs for exact Leviathan verify!
//      - `out_sparse_cnt[lane, B_max]`: count of sparse entries per slot
//    Grid: (num_lanes, 1, 1), Block: 256. Zero `.local` stack frames!
extern "C" __global__ void __launch_bounds__(256) mc5_dwarp_markov_decode_batch(
    const uint2* __restrict__ all_cand,          // [tp_size][total_rows][s_loc]
    const __nv_bfloat16* __restrict__ markov_w1, // [V, rank] BF16
    const __nv_bfloat16* __restrict__ markov_w2, // [V, rank] BF16
    const __nv_bfloat16* __restrict__ conf_w_m,  // [rank] BF16 (last `rank` cols of confidence_head.proj.weight)
    const float* __restrict__ dd_all,            // [total_rows, rank] F32
    const float* __restrict__ pg_all,            // [total_rows] F32
    const float* __restrict__ conf_h_all,        // [total_rows] F32
    const int32_t* __restrict__ lane_blk_r0,     // [num_lanes]
    const int32_t* __restrict__ lane_blk_len,    // [num_lanes] (<= 16)
    const int32_t* __restrict__ lane_anchor_tok, // [num_lanes]
    const float* __restrict__ lane_inv_temp,     // [num_lanes] (0.0f => greedy T=0)
    const int32_t* __restrict__ lane_top_k,      // [num_lanes]
    const float* __restrict__ lane_top_p,        // [num_lanes]
    const float* __restrict__ lane_min_p,        // [num_lanes]
    const float* __restrict__ lane_rep_pen,      // [num_lanes]
    const float* __restrict__ lane_freq_pen,     // [num_lanes]
    const float* __restrict__ lane_pres_pen,     // [num_lanes]
    const uint64_t* __restrict__ lane_rng_seed,  // [num_lanes]
    const int32_t* __restrict__ row_lane,        // nullable [total_rows] physical lane id per row
    const int32_t* __restrict__ lane_hist_full,  // nullable [max_lanes][V] i32
    int32_t* __restrict__ out_drafts,            // [num_lanes][16]
    int32_t* __restrict__ out_lens,              // [num_lanes]
    float* __restrict__ out_confs,               // [num_lanes][16]
    uint2* __restrict__ out_sparse,              // [num_lanes][16][64]
    int32_t* __restrict__ out_sparse_cnt,        // [num_lanes][16]
    int num_lanes, int total_rows, int tp_size, int s_loc, int rank, int V,
    float conf_tau, float conf_bias_offset
) {
    MC5_PDL_ENTRY();
    __shared__ float s_a[256];
    __shared__ int   s_cid[512];
    __shared__ float s_cval[512];
    __shared__ float s_cprob[512];
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    __shared__ int   sm_idx[8];
    __shared__ int   s_drafted[16];
    __shared__ int   s_prev;
    __shared__ int   s_stop;
    __shared__ int   s_kept;
    __shared__ int   s_done_sel;
    __shared__ float s_cum_p;
    __shared__ float s_p_max;

    const int lid = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (lid >= num_lanes) return;

    const int br0  = lane_blk_r0[lid];
    const int blen = min(16, lane_blk_len[lid]);
    const int n_cand = min(512, tp_size * s_loc);
    const float inv_temp = lane_inv_temp[lid];
    const int top_k      = lane_top_k[lid];
    const float top_p    = lane_top_p[lid];
    const float min_p    = lane_min_p[lid];
    const float rep_pen  = lane_rep_pen[lid];
    const float freq_pen = lane_freq_pen[lid];
    const float pres_pen = lane_pres_pen[lid];
    const bool has_pen   = (lane_hist_full != nullptr) && (rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f);
    const int phys_lid   = (row_lane != nullptr) ? row_lane[br0] : lid;
    const int32_t* h_full = has_pen ? (lane_hist_full + (size_t)phys_lid * V) : nullptr;
    const uint64_t seed  = lane_rng_seed[lid];

    if (tid == 0) {
        s_prev = lane_anchor_tok[lid];
        s_stop = 0;
        out_lens[lid] = 0;
    }
    __syncthreads();

    for (int k = 0; k < blen; ++k) {
        const int row = br0 + k;
        const int prev = min(V - 1, max(0, s_prev));
        const float pg = pg_all[row];

        // 1. Load w1[prev], compute CP Trilinear latent `a` AND `confidence_head([h_fin; w1[prev]])`
        float cf_m = 0.0f;
        if (tid < rank) {
            const float w1v = __bfloat162float(markov_w1[(size_t)prev * rank + tid]);
            const float ddv = dd_all[(size_t)row * rank + tid];
            s_a[tid]  = __fmul_rn(pg, __fmul_rn(w1v, __fadd_rn(1.0f, ddv)));
            cf_m      = __fmul_rn(w1v, __bfloat162float(conf_w_m[tid]));
        }
        const float cf_m_tot = mc5_block_sum256(cf_m);
        if (tid == 0) {
            const float conf_logit = __fadd_rn(__fadd_rn(conf_h_all[row], cf_m_tot), conf_bias_offset);
            const float p_conf = mc5_sigmoid(conf_logit);
            out_confs[(size_t)lid * 16 + k] = p_conf;
            if (k > 0 && conf_tau > 0.0f && p_conf < conf_tau) {
                s_stop = 1;
            }
        }
        __syncthreads();
        if (s_stop) break;

        // 2. Score all Top-S gathered candidates: `base_val + dot(a, w2[gid])` (+ inline penalties)
        for (int c = warp; c < n_cand; c += 8) {
            const int rk = c / s_loc;
            const int li = c - rk * s_loc;
            const uint2 entry = all_cand[((size_t)rk * total_rows + row) * s_loc + li];
            const int gid = (int)entry.x;
            float val = -INFINITY;
            if (gid >= 0 && gid < V) {
                const float base_l = __uint_as_float(entry.y);
                const __nv_bfloat16* w2r = markov_w2 + (size_t)gid * rank;
                float dot = 0.0f;
                for (int d = lane; d < rank; d += 32) {
                    dot = __fmaf_rn(__bfloat162float(w2r[d]), s_a[d], dot);
                }
                dot = mc5_warp_sum(dot);
                if (lane == 0) {
                    val = __fadd_rn(base_l, dot);
                    if (has_pen) {
                        int cnt = h_full[gid];
                        for (int j = 0; j < k; ++j) if (s_drafted[j] == gid) cnt += 1;
                        val = mc5_penalize_one(val, cnt, rep_pen, freq_pen, pres_pen);
                    }
                }
            }
            if (lane == 0) { s_cid[c] = gid; s_cval[c] = val; }
        }
        __syncthreads();

        // 3. Greedy (T == 0) OR Exact Filtered Sparse Sampling (T > 0)
        if (inv_temp <= 0.0f) {
            float bv = -INFINITY; int bi = 0x7FFFFFFF;
            for (int c = tid; c < n_cand; c += 256) {
                const int gid = s_cid[c]; const float v = s_cval[c];
                if (gid >= 0 && (v > bv || (v == bv && gid < bi))) { bv = v; bi = gid; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float mv = sm_v[0]; int mi = sm_i[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
                }
                if (mi == 0x7FFFFFFF) mi = 0;
                s_drafted[k] = mi;
                s_prev = mi;
                out_drafts[(size_t)lid * 16 + k] = mi;
                out_lens[lid] = k + 1;
                out_sparse_cnt[(size_t)lid * 16 + k] = 0;
            }
            __syncthreads();
        } else {
            float bv = -INFINITY;
            for (int c = tid; c < n_cand; c += 256) {
                if (s_cid[c] >= 0) bv = fmaxf(bv, s_cval[c]);
            }
            bv = mc5_warp_max(bv);
            if (lane == 0) sm_v[warp] = bv;
            __syncthreads();
            if (tid == 0) {
                float mv = sm_v[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) mv = fmaxf(mv, sm_v[w]);
                sm_v[0] = mv;
            }
            __syncthreads();
            const float max_v = sm_v[0];

            float l_sum = 0.0f;
            for (int c = tid; c < n_cand; c += 256) {
                const float w = (s_cid[c] >= 0) ? expf(__fmul_rn(__fsub_rn(s_cval[c], max_v), inv_temp)) : 0.0f;
                s_cprob[c] = w;
                l_sum = __fadd_rn(l_sum, w);
            }
            const float tot_w = mc5_block_sum256(l_sum);
            const int m_cap = (top_k > 0 && top_k < 64) ? top_k : 64;
            const float inv_tot = (tot_w > 0.0f) ? (1.0f / tot_w) : 0.0f;
            const size_t sp_base = ((size_t)lid * 16 + k) * 64;

            if (tid == 0) { s_done_sel = 0; s_kept = 0; s_cum_p = 0.0f; s_p_max = 0.0f; }
            __syncthreads();

            for (int it = 0; it < m_cap; ++it) {
                if (s_done_sel) break;
                float bw = -1.0f; int bg = 0x7FFFFFFF; int bx = -1;
                for (int c = tid; c < n_cand; c += 256) {
                    const int gid = s_cid[c]; const float w = s_cprob[c];
                    if (gid >= 0 && (w > bw || (w == bw && gid < bg))) { bw = w; bg = gid; bx = c; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ow = __shfl_xor_sync(0xFFFFFFFFu, bw, o);
                    const int   og = __shfl_xor_sync(0xFFFFFFFFu, bg, o);
                    const int   ox = __shfl_xor_sync(0xFFFFFFFFu, bx, o);
                    if (ow > bw || (ow == bw && og < bg)) { bw = ow; bg = og; bx = ox; }
                }
                if (lane == 0) { sm_v[warp] = bw; sm_i[warp] = bg; sm_idx[warp] = bx; }
                __syncthreads();
                if (tid == 0) {
                    float best_w = sm_v[0]; int best_gid = sm_i[0]; int best_idx = sm_idx[0];
                    #pragma unroll
                    for (int w = 1; w < 8; ++w) {
                        if (sm_v[w] > best_w || (sm_v[w] == best_w && sm_i[w] < best_gid)) {
                            best_w = sm_v[w]; best_gid = sm_i[w]; best_idx = sm_idx[w];
                        }
                    }
                    if (best_idx < 0 || best_w <= 0.0f) {
                        s_done_sel = 1;
                    } else {
                        s_cprob[best_idx] = -1.0f;
                        const float pn = best_w * inv_tot;
                        const int kept = s_kept;
                        if (kept == 0) s_p_max = pn;
                        if (min_p > 0.0f && kept > 0 && pn < min_p * s_p_max) {
                            s_done_sel = 1;
                        } else {
                            out_sparse[sp_base + kept] = make_uint2((uint32_t)best_gid, __float_as_uint(best_w));
                            s_cum_p += pn;
                            s_kept = kept + 1;
                            if (top_p < 1.0f && s_cum_p >= top_p) s_done_sel = 1;
                        }
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                const int kept = s_kept;
                float sum_k = 0.0f;
                for (int i = 0; i < kept; ++i) sum_k += __uint_as_float(out_sparse[sp_base + i].y);
                const float inv_k = (sum_k > 0.0f) ? (1.0f / sum_k) : 1.0f;
                for (int i = 0; i < kept; ++i) {
                    out_sparse[sp_base + i].y = __float_as_uint(__uint_as_float(out_sparse[sp_base + i].y) * inv_k);
                }
                const float u = mc5_gpu_u01(seed, k);
                float cdf = 0.0f;
                int picked = (kept > 0) ? (int)out_sparse[sp_base].x : 0;
                for (int i = 0; i < kept; ++i) {
                    cdf += __uint_as_float(out_sparse[sp_base + i].y);
                    if (u < cdf || i + 1 == kept) { picked = (int)out_sparse[sp_base + i].x; break; }
                }
                s_drafted[k] = picked;
                s_prev = picked;
                out_drafts[(size_t)lid * 16 + k] = picked;
                out_lens[lid] = k + 1;
                out_sparse_cnt[(size_t)lid * 16 + k] = kept;
            }
            __syncthreads();
        }
    }
}
