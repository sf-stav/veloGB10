// 70_moe.cuh — Native Blackwell `sm_121a` NVFP4 (`W4A4`) MoE kernels for Gemma-4-26B-A4B-it:
//   - `g4_moe_router_topk`: exact `Gemma4TextRouter` (unscaled RMSNorm * scale * rsqrt(H) ->
//     BF16 proj -> softmax -> deterministic top-K -> renorm * per_expert_scale), 100% batch-invariant.
//   - Decode / Verify (`rows = 1..=32`, 100% CUDA-Graph capturable, 0 host sync, 0 bit diffs N=1 vs N=16):
//       `g4_moe_dec_plan`, `g4_moe_dec_quant_gu`, `g4_moe_dec_gemv_gu`,
//       `g4_moe_dec_geglu_quant_dn`, `g4_moe_dec_gemv_dn`, `g4_moe_combine`.
//   - Prefill Grouped MoE (`rows >= 33`, 4-stage `cp.async` 128x128 OMMA, BF16 gate+up -> fused GeGLU+quant):
//       `g4_moe_pf_count_plan`, `g4_moe_pf_scatter`, `g4_moe_pf_quant_gu`,
//       `g4_moe_pf_gemm_gu_bf16`, `g4_moe_pf_geglu_quant_dn`, `g4_moe_pf_gemm_dn`, `g4_moe_combine`.
//   - `g4_moe_combine_post_norm_scalar`: fused `post_ffn_norm_1(mlp) + post_ffn_norm_2(moe) ->
//     post_ffn_norm -> + residual -> * layer_scalar` (1 launch, 0 intermediate DRAM buffers).
#pragma once

// =============================================================================
// 1. Exact Gemma4TextRouter (`grid = (rows, 1, 1)`, `block = (256, 1, 1)`)
//    Works identically on decode (1..=32), prefill (33..=2048), and SP 1/W rows!
//    Supports `H <= 4096`, `E <= 256`, `top_k <= 16` (`26B-A4B`: H=2816, E=128, top_k=8).
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_moe_router_topk(
    const float* __restrict__ hidden,           // [rows, H] f32
    const __nv_bfloat16* __restrict__ r_scale,  // [H] bf16 (router.scale)
    const __nv_bfloat16* __restrict__ r_proj,   // [E, H] bf16 (router.proj.weight)
    const __nv_bfloat16* __restrict__ e_scale,  // [E] bf16 (router.per_expert_scale)
    int* __restrict__ topk_ids,                 // [rows, top_k] i32
    float* __restrict__ topk_w,                 // [rows, top_k] f32
    int rows, int H, int E, int top_k, float eps
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_x[4096];
    __shared__ float sh_scores[256];

    // Step 1: Unscaled RMSNorm(hidden[row], eps) * router.scale * rsqrt(H) -> sh_x[0..H]
    const float4* x4 = reinterpret_cast<const float4*>(hidden + (size_t)row * H);
    const uint2* sc4 = reinterpret_cast<const uint2*>(r_scale);
    const int h4 = H >> 2;
    float ss = 0.f;
    for (int j = tid; j < h4; j += 256) {
        const float4 v = x4[j];
        ss = __fmaf_rn(v.x, v.x, ss);
        ss = __fmaf_rn(v.y, v.y, ss);
        ss = __fmaf_rn(v.z, v.z, ss);
        ss = __fmaf_rn(v.w, v.w, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss), (float)H), eps)) * rsqrtf((float)H);
    float4* sh4 = reinterpret_cast<float4*>(sh_x);
    for (int j = tid; j < h4; j += 256) {
        const float4 v = x4[j];
        const uint2 su = sc4[j];
        const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
        const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));
        sh4[j] = make_float4(
            v.x * inv * s01.x,
            v.y * inv * s01.y,
            v.z * inv * s23.x,
            v.w * inv * s23.y
        );
    }
    __syncthreads();

    // Step 2: 8 warps compute expert_scores[0..E] = sh_x @ r_proj^T (fixed k-order!)
    for (int e = warp; e < E; e += 8) {
        const uint2* w4 = reinterpret_cast<const uint2*>(r_proj + (size_t)e * H);
        float acc = 0.f;
        for (int j = lane; j < h4; j += 32) {
            const float4 xv = sh4[j];
            const uint2 wu = __ldg(w4 + j);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            acc = __fmaf_rn(xv.x, w01.x, acc);
            acc = __fmaf_rn(xv.y, w01.y, acc);
            acc = __fmaf_rn(xv.z, w23.x, acc);
            acc = __fmaf_rn(xv.w, w23.y, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) sh_scores[e] = acc;
    }
    __syncthreads();

    // Step 3: Warp 0 computes exact softmax, deterministic top-K (tie-break lowest id),
    // renormalizes top-K weights, and multiplies by router.per_expert_scale[idx].
    if (warp == 0) {
        float mx = -1e38f;
        for (int e = lane; e < E; e += 32) {
            mx = fmaxf(mx, sh_scores[e]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        float sm = 0.f;
        for (int e = lane; e < E; e += 32) {
            const float p = expf(sh_scores[e] - mx);
            sh_scores[e] = p;
            sm += p;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sm += __shfl_xor_sync(0xffffffffu, sm, off);
        }
        const float inv_sm = (sm > 0.f) ? (1.0f / sm) : 0.f;
        for (int e = lane; e < E; e += 32) {
            sh_scores[e] *= inv_sm;
        }
        __syncwarp();

        __shared__ int sel_id[16];
        __shared__ float sel_w[16];
        float top_sum = 0.f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.f;
            int bi = E;
            for (int e = lane; e < E; e += 32) {
                const float v = sh_scores[e];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sel_id[k] = bi;
                sel_w[k] = bv;
                sh_scores[bi] = -2.f; // mask out picked expert
                top_sum += bv;
            }
            __syncwarp();
        }
        top_sum = __shfl_sync(0xffffffffu, top_sum, 0);
        const float inv_top = (top_sum > 0.f) ? (1.0f / top_sum) : 0.f;
        if (lane < top_k) {
            const int id = sel_id[lane];
            const float w = sel_w[lane] * inv_top * __bfloat162float(e_scale[id]);
            topk_ids[(size_t)row * top_k + lane] = id;
            topk_w[(size_t)row * top_k + lane] = w;
        }
    }
}

// =============================================================================
// 2. Decode / Verify MoE (`rows = 1..=32`, 100% CUDA-Graph capturable & bit-invariant!)
// =============================================================================

// Single-CTA planner (`grid = (1, 1, 1)`, `block = (128, 1, 1)`):
// Scans `topk_ids[0 .. rows * top_k]` for local experts `[e0, e0 + e_loc)` and emits:
//   - `ecnt[el]` (count of tokens routed to local expert el)
//   - `poff[el]` (8-row-padded start slot in `[0..max_slots)`)
//   - `pair_tok[slot]` = token row `0..rows-1` (for valid slots; `-1` for padding)
//   - `tok_k_slot[row * top_k + k]` = slot index (or `-1` if expert not on this rank)
//   - `grp_el[g]`, `grp_lg[g]` for every active 8-row group `g in 0..total_grps[0]`!
extern "C" __global__ void __launch_bounds__(128) g4_moe_dec_plan(
    const int* __restrict__ topk_ids,  // [rows * top_k]
    int* __restrict__ ecnt,            // [e_loc]
    int* __restrict__ poff,            // [e_loc]
    int* __restrict__ pair_tok,        // [max_slots]
    int* __restrict__ tok_k_slot,      // [rows * top_k]
    int* __restrict__ grp_el,          // [max_grps]
    int* __restrict__ grp_lg,          // [max_grps]
    int* __restrict__ total_grps,      // [1]
    int rows, int top_k, int e0, int e_loc
) {
    G4_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int n_pairs = rows * top_k; // <= 256

    __shared__ int sh_cnt[128];
    __shared__ int sh_off[128];
    __shared__ int sh_cur[128];
    if (tid < 128) {
        sh_cnt[tid] = 0;
        sh_off[tid] = 0;
        sh_cur[tid] = 0;
    }
    __syncthreads();

    // Count local expert hits
    for (int i = tid; i < n_pairs; i += 128) {
        const int eid = topk_ids[i];
        const int el = eid - e0;
        if (el >= 0 && el < e_loc) {
            atomicAdd(&sh_cnt[el], 1);
        }
    }
    __syncthreads();

    // Thread 0 builds compact 8-row-padded prefix sums + group table (e_loc <= 128 -> < 1 us!)
    if (tid == 0) {
        int slot_cur = 0;
        int grp_cur = 0;
        for (int el = 0; el < e_loc; ++el) {
            const int c = sh_cnt[el];
            ecnt[el] = c;
            sh_off[el] = slot_cur;
            poff[el] = slot_cur;
            if (c > 0) {
                const int ng = (c + 7) >> 3;
                for (int lg = 0; lg < ng; ++lg) {
                    grp_el[grp_cur] = el;
                    grp_lg[grp_cur] = lg;
                    grp_cur++;
                }
                slot_cur += ng * 8;
            }
        }
        total_grps[0] = grp_cur;
    }
    __syncthreads();

    // Deterministic scatter in ascending pair index (thread 0 for <= 256 pairs -> < 1 us & deterministic slot order!)
    if (tid == 0) {
        for (int i = 0; i < n_pairs; ++i) {
            const int eid = topk_ids[i];
            const int el = eid - e0;
            if (el >= 0 && el < e_loc) {
                const int pos = sh_cur[el]++;
                const int slot = sh_off[el] + pos;
                pair_tok[slot] = i / top_k;
                tok_k_slot[i] = slot;
            } else {
                tok_k_slot[i] = -1;
            }
        }
    }
}

// Gather `e_in[pair_tok]` + online NVFP4 quant+pack into `(Bp_gu, SFB_gu)` for active 8-row groups.
// Grid: (nks_h, max_grps, 1), block: 256. Works for BOTH decode & prefill!
extern "C" __global__ void __launch_bounds__(256) g4_moe_quant_gu(
    const __nv_bfloat16* __restrict__ e_in, // [rows, H] bf16
    const int* __restrict__ ecnt,           // [e_loc]
    const int* __restrict__ poff,           // [e_loc]
    const int* __restrict__ pair_tok,       // [ppad]
    const int* __restrict__ grp_el,         // [max_grps]
    const int* __restrict__ grp_lg,         // [max_grps]
    const int* __restrict__ total_grps,     // [1]
    const float* __restrict__ gu_x_gs,      // [e_loc]
    uint32_t* __restrict__ Bp,              // [max_grps, nks_h, 64] u32
    uint32_t* __restrict__ SFB,             // [max_grps, nks_h, 8] u32 (compact 32 B!)
    int H
) {
    G4_PDL_ENTRY();
    const int grp = blockIdx.y;
    if (grp >= total_grps[0]) return;
    const int ks = blockIdx.x;
    const int nks = gridDim.x;
    const int n = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int el = grp_el[grp];
    const int lg = grp_lg[grp];
    const int loc_r = lg * 8 + n;
    const int cnt = ecnt[el];
    const float x_gs = gu_x_gs[el];

    __shared__ float sh[8][64];
    if (loc_r < cnt) {
        const int tok = pair_tok[poff[el] + loc_r];
        const uint32_t bu = *reinterpret_cast<const uint32_t*>(e_in + (size_t)tok * H + (size_t)ks * 64 + lane * 2);
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu));
        sh[n][lane * 2 + 0] = fv.x * x_gs;
        sh[n][lane * 2 + 1] = fv.y * x_gs;
    } else {
        sh[n][lane * 2 + 0] = 0.0f;
        sh[n][lane * 2 + 1] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = g4_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1];
    const uint8_t s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0,
            sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1,
            sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)grp * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)grp * nks + ks) * 64 + lane * 2 + 1] = b1;
    if (t == 0) {
        const uint32_t sfb = (uint32_t)sc[g][0]
            | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16)
            | ((uint32_t)sc[g][3] << 24);
        SFB[((size_t)grp * nks + ks) * 8 + g] = sfb;
    }
}

// Decode / Verify OMMA GEMV for stacked MoE experts (`gate+up` OR `down`, 8-row group per `blockIdx.y`).
// `IS_GU == true`: `out_scale` has 2 floats/expert (`gate` for `mt*16 < E_inter`, `up` for `>= E_inter`).
// `IS_GU == false`: `out_scale` has 1 float/expert (`down`).
// Grid: (M_out / 16, max_grps, 1), block: 128 (4 warps/tile, fixed k-order -> 100% bit-invariant!).
template <bool IS_GU>
__device__ __forceinline__ void g4_moe_dec_gemv_body(
    const uint8_t* __restrict__ Aimg,       // [e_loc, M_out/16, nks, 512 B]
    const uint8_t* __restrict__ SFA,        // [e_loc, M_out/16, nks, 64 B]
    const float* __restrict__ out_scale,    // [e_loc * 2] if IS_GU else [e_loc]
    const uint32_t* __restrict__ Bp,        // [max_grps, nks, 64] u32
    const uint32_t* __restrict__ SFB,       // [max_grps, nks, 8] u32
    const int* __restrict__ ecnt,           // [e_loc]
    const int* __restrict__ poff,           // [e_loc]
    const int* __restrict__ grp_el,         // [max_grps]
    const int* __restrict__ grp_lg,         // [max_grps]
    const int* __restrict__ total_grps,     // [1]
    float* __restrict__ Out,                // [ppad, M_out] f32
    int M_out, int nks
) {
    const int grp = blockIdx.y;
    if (grp >= total_grps[0]) return;
    const int mt = blockIdx.x;
    const int el = grp_el[grp];
    const int lg = grp_lg[grp];
    const int cnt = ecnt[el];
    const int base_slot = poff[el] + lg * 8;
    const int valid_rows = cnt - lg * 8;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_tiles_m = M_out >> 4;

    const uint32_t* wt = reinterpret_cast<const uint32_t*>(Aimg)
        + ((size_t)el * n_tiles_m + mt) * nks * 128;
    const uint32_t* sfa_base = reinterpret_cast<const uint32_t*>(SFA)
        + ((size_t)el * n_tiles_m + mt) * nks * 16;
    const uint32_t* bp_g = Bp + (size_t)grp * nks * 64;
    const uint32_t* sfb_g = SFB + (size_t)grp * nks * 8;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ks = warp; ks < nks; ks += 4) {
        const uint4 av = g4_ldw4(wt + (size_t)ks * 128 + lane * 4);
        const uint32_t sfa = (t <= 1) ? g4_ldw1(sfa_base + (size_t)ks * 16 + g * 2 + t) : 0u;
        const uint2 bv = __ldg(reinterpret_cast<const uint2*>(bp_g + ((size_t)ks * 32 + lane) * 2));
        const uint32_t sfb = (t == 0) ? __ldg(sfb_g + (size_t)ks * 8 + g) : 0u;
        g4_mxf4_mma(av.x, av.y, av.z, av.w, bv.x, bv.y, sfa, sfb,
                    acc[0], acc[1], acc[2], acc[3]);
    }

    __shared__ float sh[4][4][32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh[i][warp][lane] = acc[i];
    __syncthreads();

    const int i = warp;
    const int r = 2 * t + (i & 1);
    const int feat = mt * 16 + g + ((i >= 2) ? 8 : 0);
    if (r < valid_rows && feat < M_out) {
        float v = sh[i][0][lane];
        v += sh[i][1][lane];
        v += sh[i][2][lane];
        v += sh[i][3][lane];
        const float os = IS_GU
            ? out_scale[el * 2 + (feat >= (M_out >> 1) ? 1 : 0)]
            : out_scale[el];
        Out[(size_t)(base_slot + r) * M_out + feat] = v * os;
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_moe_dec_gemv_gu(
    const uint8_t* __restrict__ Aimg, const uint8_t* __restrict__ SFA, const float* __restrict__ out_scale,
    const uint32_t* __restrict__ Bp, const uint32_t* __restrict__ SFB,
    const int* __restrict__ ecnt, const int* __restrict__ poff,
    const int* __restrict__ grp_el, const int* __restrict__ grp_lg, const int* __restrict__ total_grps,
    float* __restrict__ Out, int M_out, int nks
) {
    G4_PDL_ENTRY();
    g4_moe_dec_gemv_body<true>(Aimg, SFA, out_scale, Bp, SFB, ecnt, poff, grp_el, grp_lg, total_grps, Out, M_out, nks);
}

extern "C" __global__ void __launch_bounds__(128, 6) g4_moe_dec_gemv_dn(
    const uint8_t* __restrict__ Aimg, const uint8_t* __restrict__ SFA, const float* __restrict__ out_scale,
    const uint32_t* __restrict__ Bp, const uint32_t* __restrict__ SFB,
    const int* __restrict__ ecnt, const int* __restrict__ poff,
    const int* __restrict__ grp_el, const int* __restrict__ grp_lg, const int* __restrict__ total_grps,
    float* __restrict__ Out, int M_out, int nks
) {
    G4_PDL_ENTRY();
    g4_moe_dec_gemv_body<false>(Aimg, SFA, out_scale, Bp, SFB, ecnt, poff, grp_el, grp_lg, total_grps, Out, M_out, nks);
}

// Fused GeGLU(gate, up) + per-expert NVFP4 quant+pack into `(Bp_dn, SFB_dn)`.
// Accepts F32 (`in_is_f32 == 1`, decode) OR BF16 (`in_is_f32 == 0`, prefill) stacked `[ppad, 2*E_inter]`!
// Grid: (nks_e, max_grps, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) g4_moe_geglu_quant_dn(
    const void* __restrict__ gu_void,       // [ppad, 2*E_inter] f32 or bf16
    const int* __restrict__ ecnt,           // [e_loc]
    const int* __restrict__ poff,           // [e_loc]
    const int* __restrict__ grp_el,         // [max_grps]
    const int* __restrict__ grp_lg,         // [max_grps]
    const int* __restrict__ total_grps,     // [1]
    const float* __restrict__ dn_x_gs,      // [e_loc]
    uint32_t* __restrict__ Bp,              // [max_grps, nks_e, 64] u32
    uint32_t* __restrict__ SFB,             // [max_grps, nks_e, 8] u32
    int E_inter, int in_is_f32
) {
    G4_PDL_ENTRY();
    const int grp = blockIdx.y;
    if (grp >= total_grps[0]) return;
    const int ks = blockIdx.x;
    const int nks = gridDim.x;
    const int n = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int el = grp_el[grp];
    const int lg = grp_lg[grp];
    const int loc_r = lg * 8 + n;
    const int cnt = ecnt[el];
    const float x_gs = dn_x_gs[el];

    __shared__ float sh[8][64];
    if (loc_r < cnt) {
        const size_t slot = (size_t)(poff[el] + loc_r);
        const size_t g_off = slot * (size_t)(2 * E_inter) + (size_t)ks * 64 + lane * 2;
        const size_t u_off = g_off + (size_t)E_inter;
        if (in_is_f32) {
            const float2 gv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(gu_void) + g_off);
            const float2 uv = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(gu_void) + u_off);
            sh[n][lane * 2 + 0] = __fmul_rn(g4_gelu_tanh(gv.x), uv.x) * x_gs;
            sh[n][lane * 2 + 1] = __fmul_rn(g4_gelu_tanh(gv.y), uv.y) * x_gs;
        } else {
            const uint32_t gu = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(gu_void) + g_off);
            const uint32_t uu = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(gu_void) + u_off);
            const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
            const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu));
            sh[n][lane * 2 + 0] = __fmul_rn(g4_gelu_tanh(gv.x), uv.x) * x_gs;
            sh[n][lane * 2 + 1] = __fmul_rn(g4_gelu_tanh(gv.y), uv.y) * x_gs;
        }
    } else {
        sh[n][lane * 2 + 0] = 0.0f;
        sh[n][lane * 2 + 1] = 0.0f;
    }
    __syncthreads();

    __shared__ uint8_t sc[8][4];
    if (lane < 4) {
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sh[n][lane * 16 + i]));
        sc[n][lane] = g4_e4m3_ceil(amax * (1.0f / 6.0f));
    }
    __syncthreads();

    uint32_t b0 = 0, b1 = 0;
    const uint8_t s0 = sc[g][t >> 1];
    const uint8_t s1 = sc[g][2 + (t >> 1)];
    const float inv0 = (s0 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s0));
    const float inv1 = (s1 == 0) ? 0.f : (1.0f / g4_ue4m3_f(s1));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][8 * t + 2 * j] * inv0,
            sh[g][8 * t + 2 * j + 1] * inv0);
        b0 |= cb << (8 * j);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned cb = (unsigned)g4_cvt_e2m1x2(
            sh[g][32 + 8 * t + 2 * j] * inv1,
            sh[g][32 + 8 * t + 2 * j + 1] * inv1);
        b1 |= cb << (8 * j);
    }
    Bp[((size_t)grp * nks + ks) * 64 + lane * 2 + 0] = b0;
    Bp[((size_t)grp * nks + ks) * 64 + lane * 2 + 1] = b1;
    if (t == 0) {
        const uint32_t sfb = (uint32_t)sc[g][0]
            | ((uint32_t)sc[g][1] << 8)
            | ((uint32_t)sc[g][2] << 16)
            | ((uint32_t)sc[g][3] << 24);
        SFB[((size_t)grp * nks + ks) * 8 + g] = sfb;
    }
}

// Deterministic, zero-atomic MoE weighted combine for BOTH decode and prefill!
// Sums `k = 0..top_k` in FIXED ascending `k` order -> 100% bit-invariant N=1 vs N=16!
// Grid: (H / 256, rows, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) g4_moe_combine(
    const float* __restrict__ dn_out,     // [ppad, H] f32
    const int* __restrict__ tok_k_slot,   // [rows, top_k] i32 (-1 if remote expert)
    const float* __restrict__ topk_w,     // [rows, top_k] f32
    float* __restrict__ moe_out,          // [rows, H] f32
    int rows, int H, int top_k
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (row >= rows || j >= H) return;
    float acc = 0.0f;
    const int base = row * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int s = tok_k_slot[base + k];
        if (s >= 0) {
            acc = __fmaf_rn(topk_w[base + k], dn_out[(size_t)s * H + j], acc);
        }
    }
    moe_out[(size_t)row * H + j] = acc;
}

// =============================================================================
// 3. Prefill Grouped MoE (`rows >= 33`): parallel count+plan, scatter, & 128x128 OMMA
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_moe_pf_count_plan(
    const int* __restrict__ topk_ids,  // [rows * top_k]
    int* __restrict__ ecnt,            // [e_loc]
    int* __restrict__ poff,            // [e_loc]
    int* __restrict__ ecur,            // [e_loc] (zeroed here for scatter!)
    int* __restrict__ grp_el,          // [max_grps]
    int* __restrict__ grp_lg,          // [max_grps]
    int* __restrict__ tmap_e,          // [max_tiles]
    int* __restrict__ tmap_bn,         // [max_tiles]
    int* __restrict__ total_grps,      // [1]
    int* __restrict__ total_tiles,     // [1]
    int n_pairs, int e0, int e_loc
) {
    G4_PDL_ENTRY();
    const int tid = threadIdx.x;
    __shared__ int sh_cnt[128];
    if (tid < 128) sh_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int el = topk_ids[i] - e0;
        if (el >= 0 && el < e_loc) {
            atomicAdd(&sh_cnt[el], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int slot_cur = 0;
        int grp_cur = 0;
        int tile_cur = 0;
        for (int el = 0; el < e_loc; ++el) {
            const int c = sh_cnt[el];
            ecnt[el] = c;
            poff[el] = slot_cur;
            ecur[el] = 0;
            if (c > 0) {
                const int ng = (c + 7) >> 3;
                for (int lg = 0; lg < ng; ++lg) {
                    grp_el[grp_cur] = el;
                    grp_lg[grp_cur] = lg;
                    grp_cur++;
                }
                const int nt = (c + 127) >> 7;
                for (int t = 0; t < nt; ++t) {
                    tmap_e[tile_cur] = el;
                    tmap_bn[tile_cur] = t * 128;
                    tile_cur++;
                }
                slot_cur += ng * 8;
            }
        }
        total_grps[0] = grp_cur;
        total_tiles[0] = tile_cur;
    }
}

extern "C" __global__ void __launch_bounds__(256) g4_moe_pf_scatter(
    const int* __restrict__ topk_ids,  // [n_pairs]
    const int* __restrict__ poff,      // [e_loc]
    int* __restrict__ ecur,            // [e_loc]
    int* __restrict__ pair_tok,        // [ppad]
    int* __restrict__ tok_k_slot,      // [n_pairs]
    int n_pairs, int top_k, int e0, int e_loc
) {
    G4_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_pairs) return;
    const int el = topk_ids[i] - e0;
    if (el >= 0 && el < e_loc) {
        const int pos = atomicAdd(&ecur[el], 1);
        const int slot = poff[el] + pos;
        pair_tok[slot] = i / top_k;
        tok_k_slot[i] = slot;
    } else {
        tok_k_slot[i] = -1;
    }
}

// Grouped 128x128 4-stage `cp.async` Blackwell OMMA prefill GEMM across active MoE tiles!
// Grid: (max_tiles, M_out.div_ceil(128), 1), block: 256, smem: 36,864 B (2 CTAs/SM!).
template <bool IS_GU, bool OUT_BF16>
__device__ __forceinline__ void g4_moe_pf_gemm_body(
    const uint8_t* __restrict__ Aimg,       // [e_loc, M_out/16, nks, 512 B]
    const uint8_t* __restrict__ SFA,        // [e_loc, M_out/16, nks, 64 B]
    const float* __restrict__ out_scale,    // [e_loc * 2] if IS_GU else [e_loc]
    const uint32_t* __restrict__ Bp,        // [total_grps, nks, 64] u32
    const uint32_t* __restrict__ SFB,       // [total_grps, nks, 8] u32
    const int* __restrict__ ecnt,           // [e_loc]
    const int* __restrict__ poff,           // [e_loc]
    const int* __restrict__ tmap_e,         // [max_tiles]
    const int* __restrict__ tmap_bn,        // [max_tiles]
    const int* __restrict__ total_tiles,    // [1]
    void* __restrict__ OutVoid,             // [ppad, M_out] bf16 or f32
    int M_out, int K
) {
    const int tidx = blockIdx.x;
    if (tidx >= total_tiles[0]) return;
    const int bm = blockIdx.y * G4_PF_BM;
    if (bm >= M_out) return;

    const int el = tmap_e[tidx];
    const int bn = tmap_bn[tidx];
    const int Nt = ecnt[el];
    const int p0 = poff[el];
    const int g_base = p0 >> 3;
    const int nks = K >> 6;
    const int n_tiles_m = M_out >> 4;

    const uint32_t* Wt = reinterpret_cast<const uint32_t*>(Aimg) + (size_t)el * n_tiles_m * nks * 128;
    const uint32_t* SFAw = reinterpret_cast<const uint32_t*>(SFA) + (size_t)el * n_tiles_m * nks * 16;
    const uint32_t* Bp_e = Bp + (size_t)g_base * nks * 64;
    const uint32_t* SFBw_e = SFB + (size_t)g_base * nks * 8;

    const int tid = threadIdx.x;
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    extern __shared__ uint8_t g4_moe_smem[];
    uint8_t* smem = g4_moe_smem;
    auto load_stage = [&](int s, int ks) {
        uint8_t* base = smem + s * G4_PF_STAGE_BYTES;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            if (idx >= 576) break;
            if (idx < 256) {
                const int sl = idx >> 5, ch = idx & 31;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + sl * 512 + ch * 16;
                if (mt * 16 < M_out)
                    g4_cp16(dst, Wt + ((size_t)mt * nks + ks) * 128 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 512) {
                const int j = idx - 256, q = j >> 4, ch = j & 15;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + G4_PF_STAGE_A + q * 256 + ch * 16;
                if (qg * 8 < Nt)
                    g4_cp16(dst, Bp_e + ((size_t)qg * nks + ks) * 64 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else if (idx < 544) {
                const int j = idx - 512, sl = j >> 2, ch = j & 3;
                const int mt = (bm >> 4) + sl;
                uint8_t* dst = base + G4_PF_STAGE_A + G4_PF_STAGE_B + sl * 64 + ch * 16;
                if (mt * 16 < M_out)
                    g4_cp16(dst, SFAw + ((size_t)mt * nks + ks) * 16 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const int j = idx - 544, q = j >> 1, ch = j & 1;
                const int qg = (bn >> 3) + q;
                uint8_t* dst = base + G4_PF_STAGE_A + G4_PF_STAGE_B + G4_PF_STAGE_SFA + q * 32 + ch * 16;
                if (qg * 8 < Nt)
                    g4_cp16(dst, SFBw_e + ((size_t)qg * nks + ks) * 8 + ch * 4);
                else
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        g4_cp_commit();
    };

    load_stage(0, 0);
    if (nks > 1) load_stage(1, 1);
    if (nks > 2) load_stage(2, 2);

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    for (int kt = 0; kt < nks; ++kt) {
        const int s = kt % G4_PF_NSTAGES;
        const int committed = (kt + 3 < nks) ? (kt + 3) : nks;
        const int need = committed - kt - 1;
        if (need <= 0) g4_cp_wait<0>();
        else if (need == 1) g4_cp_wait<1>();
        else g4_cp_wait<2>();
        __syncthreads();
        if (kt + 3 < nks) load_stage((kt + 3) % G4_PF_NSTAGES, kt + 3);

        const uint8_t* st = smem + s * G4_PF_STAGE_BYTES;
        const uint32_t* sfa_s = reinterpret_cast<const uint32_t*>(st + G4_PF_STAGE_A + G4_PF_STAGE_B);
        const uint32_t* sfb_s = reinterpret_cast<const uint32_t*>(st + G4_PF_STAGE_A + G4_PF_STAGE_B + G4_PF_STAGE_SFA);

        uint32_t a[2][4], b[8][2], sfa[2], sfb[8];
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            const uint4* p = reinterpret_cast<const uint4*>(st + ((wm * 2 + ma) * 128 + lane * 4) * 4);
            a[ma][0] = p->x; a[ma][1] = p->y; a[ma][2] = p->z; a[ma][3] = p->w;
        }
        #pragma unroll
        for (int na = 0; na < 8; ++na) {
            const uint2* p = reinterpret_cast<const uint2*>(st + G4_PF_STAGE_A + ((wn * 8 + na) * 32 + lane) * 8);
            b[na][0] = p->x; b[na][1] = p->y;
        }
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            sfa[ma] = (t <= 1) ? sfa_s[(wm * 2 + ma) * 16 + g * 2 + t] : 0u;
        #pragma unroll
        for (int na = 0; na < 8; ++na)
            sfb[na] = (t == 0) ? sfb_s[(wn * 8 + na) * 8 + g] : 0u;
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma)
            #pragma unroll
            for (int na = 0; na < 8; ++na)
                g4_mxf4_mma(a[ma][0], a[ma][1], a[ma][2], a[ma][3],
                            b[na][0], b[na][1], sfa[ma], sfb[na],
                            acc[ma][na][0], acc[ma][na][1], acc[ma][na][2], acc[ma][na][3]);
    }

    const float os0 = IS_GU ? out_scale[el * 2 + 0] : out_scale[el];
    const float os1 = IS_GU ? out_scale[el * 2 + 1] : out_scale[el];
    const int half_m = M_out >> 1;

    if constexpr (OUT_BF16) {
        __nv_bfloat16* Out = reinterpret_cast<__nv_bfloat16*>(OutVoid) + (size_t)p0 * M_out;
        __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int TSTRIDE = 136;
        __syncthreads();
        #pragma unroll
        for (int ma = 0; ma < 2; ++ma) {
            #pragma unroll
            for (int na = 0; na < 8; ++na) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                    const int tl = wn * 64 + na * 8 + 2 * t + (c & 1);
                    const float os = (IS_GU && (bm + fl) >= half_m) ? os1 : os0;
                    tile[tl * TSTRIDE + fl] = __float2bfloat16_rn(acc[ma][na][c] * os);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 256;
            const int tl = idx >> 4;
            const int f8 = (idx & 15) * 8;
            const int tok = bn + tl;
            const int feat = bm + f8;
            if (tok >= Nt) continue;
            if (feat + 7 < M_out) {
                *reinterpret_cast<uint4*>(Out + (size_t)tok * M_out + feat) =
                    *reinterpret_cast<const uint4*>(tile + tl * TSTRIDE + f8);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (feat + e < M_out) Out[(size_t)tok * M_out + feat + e] = tile[tl * TSTRIDE + f8 + e];
                }
            }
        }
    } else {
        float* Out = reinterpret_cast<float*>(OutVoid) + (size_t)p0 * M_out;
        float* tile = reinterpret_cast<float*>(smem);
        constexpr int TSTRIDE = 136;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (wn == half) {
                #pragma unroll
                for (int ma = 0; ma < 2; ++ma) {
                    #pragma unroll
                    for (int na = 0; na < 8; ++na) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int fl = wm * 32 + ma * 16 + g + 8 * (c >= 2);
                            const int tl = na * 8 + 2 * t + (c & 1);
                            const float os = (IS_GU && (bm + fl) >= half_m) ? os1 : os0;
                            tile[tl * TSTRIDE + fl] = acc[ma][na][c] * os;
                        }
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 256;
                const int tl = idx >> 5;
                const int f4 = (idx & 31) * 4;
                const int tok = bn + half * 64 + tl;
                const int feat = bm + f4;
                if (tok >= Nt) continue;
                if (feat + 3 < M_out) {
                    *reinterpret_cast<float4*>(Out + (size_t)tok * M_out + feat) =
                        *reinterpret_cast<const float4*>(tile + tl * TSTRIDE + f4);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (feat + e < M_out) Out[(size_t)tok * M_out + feat + e] = tile[tl * TSTRIDE + f4 + e];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) g4_moe_pf_gemm_gu_bf16(
    const uint8_t* __restrict__ Aimg, const uint8_t* __restrict__ SFA, const float* __restrict__ out_scale,
    const uint32_t* __restrict__ Bp, const uint32_t* __restrict__ SFB,
    const int* __restrict__ ecnt, const int* __restrict__ poff,
    const int* __restrict__ tmap_e, const int* __restrict__ tmap_bn, const int* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ Out, int M_out, int K
) {
    G4_PDL_ENTRY();
    g4_moe_pf_gemm_body<true, true>(Aimg, SFA, out_scale, Bp, SFB, ecnt, poff, tmap_e, tmap_bn, total_tiles, Out, M_out, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) g4_moe_pf_gemm_dn(
    const uint8_t* __restrict__ Aimg, const uint8_t* __restrict__ SFA, const float* __restrict__ out_scale,
    const uint32_t* __restrict__ Bp, const uint32_t* __restrict__ SFB,
    const int* __restrict__ ecnt, const int* __restrict__ poff,
    const int* __restrict__ tmap_e, const int* __restrict__ tmap_bn, const int* __restrict__ total_tiles,
    float* __restrict__ Out, int M_out, int K
) {
    G4_PDL_ENTRY();
    g4_moe_pf_gemm_body<false, false>(Aimg, SFA, out_scale, Bp, SFB, ecnt, poff, tmap_e, tmap_bn, total_tiles, Out, M_out, K);
}

// =============================================================================
// 4. Fused Gemma4 MoE Post-Norm + Combine + Residual + Layer Scalar
//    h1 = RMSNorm(mlp_out, w_post1, eps)
//    h2 = RMSNorm(moe_out, w_post2, eps)
//    res = (res + RMSNorm(h1 + h2, w_post, eps)) * layer_scalar
//    Grid: (rows, 1, 1), block: 256. 0 intermediate DRAM buffers, 0 spills!
// =============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_moe_combine_post_norm_scalar(
    float* __restrict__ res,                    // [rows, H] f32 (in/out)
    const float* __restrict__ mlp_out,          // [rows, H] f32
    const float* __restrict__ moe_out,          // [rows, H] f32
    const __nv_bfloat16* __restrict__ w_post1,  // [H] bf16 (post_feedforward_layernorm_1)
    const __nv_bfloat16* __restrict__ w_post2,  // [H] bf16 (post_feedforward_layernorm_2)
    const __nv_bfloat16* __restrict__ w_post,   // [H] bf16 (post_feedforward_layernorm)
    int rows, int dim, float eps, float layer_scalar
) {
    G4_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int d4 = dim >> 2;
    const float4* m1_4 = reinterpret_cast<const float4*>(mlp_out + (size_t)row * dim);
    const float4* m2_4 = reinterpret_cast<const float4*>(moe_out + (size_t)row * dim);
    float4* r4 = reinterpret_cast<float4*>(res + (size_t)row * dim);
    const uint2* w1_4 = reinterpret_cast<const uint2*>(w_post1);
    const uint2* w2_4 = reinterpret_cast<const uint2*>(w_post2);
    const uint2* wp_4 = reinterpret_cast<const uint2*>(w_post);

    // 26B-A4B has dim = 2816 -> d4 = 704 -> 3 chunks of 256 (fits up to dim = 4096 -> 4 chunks)
    float4 reg1[4], reg2[4];
    float ss1 = 0.f, ss2 = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = k * 256 + threadIdx.x;
        if (j < d4) {
            const float4 v1 = m1_4[j];
            const float4 v2 = m2_4[j];
            reg1[k] = v1;
            reg2[k] = v2;
            ss1 = __fmaf_rn(v1.x, v1.x, ss1);
            ss1 = __fmaf_rn(v1.y, v1.y, ss1);
            ss1 = __fmaf_rn(v1.z, v1.z, ss1);
            ss1 = __fmaf_rn(v1.w, v1.w, ss1);
            ss2 = __fmaf_rn(v2.x, v2.x, ss2);
            ss2 = __fmaf_rn(v2.y, v2.y, ss2);
            ss2 = __fmaf_rn(v2.z, v2.z, ss2);
            ss2 = __fmaf_rn(v2.w, v2.w, ss2);
        }
    }
    const float inv1 = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss1), (float)dim), eps));
    const float inv2 = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss2), (float)dim), eps));

    float ss_sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = k * 256 + threadIdx.x;
        if (j < d4) {
            const uint2 u1 = w1_4[j];
            const float2 g1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
            const float2 g1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
            const uint2 u2 = w2_4[j];
            const float2 g2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
            const float2 g2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
            const float4 v1 = reg1[k], v2 = reg2[k];
            const float4 s = make_float4(
                __fadd_rn(__fmul_rn(__fmul_rn(v1.x, inv1), g1_01.x), __fmul_rn(__fmul_rn(v2.x, inv2), g2_01.x)),
                __fadd_rn(__fmul_rn(__fmul_rn(v1.y, inv1), g1_01.y), __fmul_rn(__fmul_rn(v2.y, inv2), g2_01.y)),
                __fadd_rn(__fmul_rn(__fmul_rn(v1.z, inv1), g1_23.x), __fmul_rn(__fmul_rn(v2.z, inv2), g2_23.x)),
                __fadd_rn(__fmul_rn(__fmul_rn(v1.w, inv1), g1_23.y), __fmul_rn(__fmul_rn(v2.w, inv2), g2_23.y))
            );
            reg1[k] = s;
            ss_sum = __fmaf_rn(s.x, s.x, ss_sum);
            ss_sum = __fmaf_rn(s.y, s.y, ss_sum);
            ss_sum = __fmaf_rn(s.z, s.z, ss_sum);
            ss_sum = __fmaf_rn(s.w, s.w, ss_sum);
        }
    }
    const float inv_p = rsqrtf(__fadd_rn(__fdiv_rn(g4_block_sum256(ss_sum), (float)dim), eps));

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = k * 256 + threadIdx.x;
        if (j < d4) {
            const uint2 up = wp_4[j];
            const float2 gp_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up.x));
            const float2 gp_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up.y));
            const float4 s = reg1[k];
            const float4 rv = r4[j];
            r4[j] = make_float4(
                __fmul_rn(__fadd_rn(rv.x, __fmul_rn(__fmul_rn(s.x, inv_p), gp_01.x)), layer_scalar),
                __fmul_rn(__fadd_rn(rv.y, __fmul_rn(__fmul_rn(s.y, inv_p), gp_01.y)), layer_scalar),
                __fmul_rn(__fadd_rn(rv.z, __fmul_rn(__fmul_rn(s.z, inv_p), gp_23.x)), layer_scalar),
                __fmul_rn(__fadd_rn(rv.w, __fmul_rn(__fmul_rn(s.w, inv_p), gp_23.y)), layer_scalar)
            );
        }
    }
}
