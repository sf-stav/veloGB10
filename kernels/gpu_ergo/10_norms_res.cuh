// =============================================================================
// kernels/gpu_ergo/10_norms_res.cuh — Ergo FP32 residual stream, sandwich
// RMSNorms (plain w*x, eps=1e-12), static ErgoResidual gated blend, DSpark tap
// capture, non-gated ReLU^2, shared-expert norm + combine, and vocab-sharded
// F32 token embedding gather. ZERO .local stack frames.
// =============================================================================
#pragma once

// Vocab-sharded F32 embedding lookup -> FP32 residual stream (and optional BF16 output).
// Out-of-shard token IDs write 0.0f so a single TP all-reduce assembles the full hidden.
// Grid: (rows, ceil(H / 256)), Block: 256.
extern "C" __global__ void __launch_bounds__(256) ergo_embed_f32(
    const float* __restrict__ table,   // [v_local][H] F32
    const int* __restrict__ ids,       // [rows] global token IDs
    float* __restrict__ out_f32,       // [rows][H] F32
    __nv_bfloat16* __restrict__ out_bf16, // optional [rows][H] BF16 (null if unused)
    int rows, int H, int v0, int vn
) {
    ERGO_PDL_ENTRY();
    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (row >= rows || col >= H) return;
    const int tok = ids[row];
    float v = 0.0f;
    if (tok >= v0 && tok < v0 + vn) {
        v = table[(size_t)(tok - v0) * H + col];
    }
    if (out_f32) out_f32[(size_t)row * H + col] = v;
    if (out_bf16) out_bf16[(size_t)row * H + col] = __float2bfloat16(v);
}

// Standalone FP32 RMSNorm -> BF16 (used for layer-0 pre-attn norm & final norm).
// Grid: rows, Block: 256. Two-pass over global memory (H=8192 = 32 KB fits in L1!).
extern "C" __global__ void __launch_bounds__(256) ergo_rmsnorm_f32_to_bf16(
    const float* __restrict__ x,       // [rows][H] F32
    const float* __restrict__ w,       // [H] F32 (plain gain w*x)
    __nv_bfloat16* __restrict__ out,   // [rows][H] BF16
    int rows, int H, float eps
) {
    ERGO_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * H;
    __nv_bfloat16* yr = out + (size_t)row * H;
    float ss = 0.0f;
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(xr + c);
        ss = __fmaf_rn(v.x, v.x, ss);
        ss = __fmaf_rn(v.y, v.y, ss);
        ss = __fmaf_rn(v.z, v.z, ss);
        ss = __fmaf_rn(v.w, v.w, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ergo_block_sum256(ss), (float)H), eps));
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(xr + c);
        const float4 g = *reinterpret_cast<const float4*>(w + c);
        yr[c + 0] = __float2bfloat16(__fmul_rn(__fmul_rn(v.x, inv), g.x));
        yr[c + 1] = __float2bfloat16(__fmul_rn(__fmul_rn(v.y, inv), g.y));
        yr[c + 2] = __float2bfloat16(__fmul_rn(__fmul_rn(v.z, inv), g.z));
        yr[c + 3] = __float2bfloat16(__fmul_rn(__fmul_rn(v.w, inv), g.w));
    }
}

// FUSED post_norm + static ErgoResidual gated blend + optional DSpark tap write + next_pre_norm
// + optional fused block-32 FP8 MXFP4 act_quant (plain or k-permuted, 0-ULP identical to
// ergo_mx_act_quant / ergo_mx_act_quant_p — eliminates 63 launches + 63 global round-trips!).
// Grid: rows, Block: 256. Zero .local stack frames (H=8192 stays L1-resident across the 3 passes).
extern "C" __global__ void __launch_bounds__(256) ergo_post_norm_res_pre_norm(
    const float* __restrict__ branch,       // [rows][H] F32 sublayer output
    float* __restrict__ residual,           // [rows][H] F32 residual stream (updated in place)
    const float* __restrict__ post_w,       // [H] F32 post_{attention,ffn}_norm.weight
    const float* __restrict__ branch_coeff, // [H] F32 precomputed sigmoid(scale)
    const float* __restrict__ res_coeff,    // [H] F32 precomputed sqrt_gate(scale)
    const float* __restrict__ next_pre_w,   // [H] F32 next sublayer norm (or final norm)
    __nv_bfloat16* __restrict__ next_bf16,  // [rows][H] BF16 output for next sublayer / lm_head
    __nv_bfloat16* __restrict__ tap_out,    // optional [rows][tap_ld] BF16 DSpark tap slot (null if not a tap layer)
    int tap_off, int tap_ld,                // offset into tap row (tap_idx * H) and stride (5 * H)
    int rows, int H, float eps,
    uint8_t* __restrict__ next_mx_q,        // optional [rows][H] FP8 E4M3 quantized next_bf16 (null if unused)
    uint8_t* __restrict__ next_mx_s,        // optional [rows][lds] UE8M0 block-32 scales
    int next_mx_lds, int next_mx_kperm,     // lds stride and k-permute flag (0=plain decode, 1=wide prefill)
    const float* __restrict__ shared_raw,   // optional [rows][H] F32 shared expert output (eliminates 63 launches!)
    const float* __restrict__ shared_scale  // optional [H] F32 shared_expert_output_norm.scale
) {
    ERGO_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* br = branch + (size_t)row * H;
    const float* sr_sh = shared_raw ? (shared_raw + (size_t)row * H) : nullptr;
    float* rr = residual + (size_t)row * H;
    __nv_bfloat16* nr = next_bf16 + (size_t)row * H;
    __nv_bfloat16* tr = tap_out ? (tap_out + (size_t)row * tap_ld + tap_off) : nullptr;

    // Optional Pass 0: RMS of shared expert output (0-ULP identical to ergo_shared_norm_add_f32!)
    float inv_sh = 0.0f;
    if (sr_sh != nullptr) {
        float ss_sh = 0.0f;
        for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
            const float4 s = *reinterpret_cast<const float4*>(sr_sh + c);
            ss_sh = __fmaf_rn(s.x, s.x, ss_sh);
            ss_sh = __fmaf_rn(s.y, s.y, ss_sh);
            ss_sh = __fmaf_rn(s.z, s.z, ss_sh);
            ss_sh = __fmaf_rn(s.w, s.w, ss_sh);
        }
        inv_sh = rsqrtf(__fadd_rn(__fdiv_rn(ergo_block_sum256(ss_sh), (float)H), eps));
    }

    auto load_branch4 = [&](int c) -> float4 {
        const float4 b0 = *reinterpret_cast<const float4*>(br + c);
        if (sr_sh == nullptr) return b0;
        const float4 s  = *reinterpret_cast<const float4*>(sr_sh + c);
        const float4 sc = *reinterpret_cast<const float4*>(shared_scale + c);
        float4 y;
        y.x = ergo_bf16_round(__fadd_rn(b0.x, ergo_bf16_round(__fmul_rn(__fmul_rn(s.x, inv_sh), sc.x))));
        y.y = ergo_bf16_round(__fadd_rn(b0.y, ergo_bf16_round(__fmul_rn(__fmul_rn(s.y, inv_sh), sc.y))));
        y.z = ergo_bf16_round(__fadd_rn(b0.z, ergo_bf16_round(__fmul_rn(__fmul_rn(s.z, inv_sh), sc.z))));
        y.w = ergo_bf16_round(__fadd_rn(b0.w, ergo_bf16_round(__fmul_rn(__fmul_rn(s.w, inv_sh), sc.w))));
        return y;
    };

    // Pass 1: RMS of branch
    float ss_b = 0.0f;
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 b = load_branch4(c);
        ss_b = __fmaf_rn(b.x, b.x, ss_b);
        ss_b = __fmaf_rn(b.y, b.y, ss_b);
        ss_b = __fmaf_rn(b.z, b.z, ss_b);
        ss_b = __fmaf_rn(b.w, b.w, ss_b);
    }
    const float inv_b = rsqrtf(__fadd_rn(__fdiv_rn(ergo_block_sum256(ss_b), (float)H), eps));

    // Pass 2: Blend into FP32 residual, emit optional BF16 tap, accumulate RMS of updated residual
    float ss_r = 0.0f;
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 b  = load_branch4(c);
        const float4 pw = *reinterpret_cast<const float4*>(post_w + c);
        const float4 bc = *reinterpret_cast<const float4*>(branch_coeff + c);
        const float4 rc = *reinterpret_cast<const float4*>(res_coeff + c);
        const float4 r0 = *reinterpret_cast<const float4*>(rr + c);

        float4 r1;
        r1.x = __fmaf_rn(bc.x, __fmul_rn(__fmul_rn(b.x, inv_b), pw.x), __fmul_rn(rc.x, r0.x));
        r1.y = __fmaf_rn(bc.y, __fmul_rn(__fmul_rn(b.y, inv_b), pw.y), __fmul_rn(rc.y, r0.y));
        r1.z = __fmaf_rn(bc.z, __fmul_rn(__fmul_rn(b.z, inv_b), pw.z), __fmul_rn(rc.z, r0.z));
        r1.w = __fmaf_rn(bc.w, __fmul_rn(__fmul_rn(b.w, inv_b), pw.w), __fmul_rn(rc.w, r0.w));
        *reinterpret_cast<float4*>(rr + c) = r1;

        if (tr) {
            tr[c + 0] = __float2bfloat16(r1.x);
            tr[c + 1] = __float2bfloat16(r1.y);
            tr[c + 2] = __float2bfloat16(r1.z);
            tr[c + 3] = __float2bfloat16(r1.w);
        }
        ss_r = __fmaf_rn(r1.x, r1.x, ss_r);
        ss_r = __fmaf_rn(r1.y, r1.y, ss_r);
        ss_r = __fmaf_rn(r1.z, r1.z, ss_r);
        ss_r = __fmaf_rn(r1.w, r1.w, ss_r);
    }
    const float inv_r = rsqrtf(__fadd_rn(__fdiv_rn(ergo_block_sum256(ss_r), (float)H), eps));

    // Pass 3: Next sublayer pre-norm -> BF16 (+ optional 0-ULP fused block-32 MXFP4 act_quant!)
    if (!next_mx_q) {
        for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
            const float4 r1 = *reinterpret_cast<const float4*>(rr + c);
            const float4 nw = *reinterpret_cast<const float4*>(next_pre_w + c);
            nr[c + 0] = __float2bfloat16(__fmul_rn(__fmul_rn(r1.x, inv_r), nw.x));
            nr[c + 1] = __float2bfloat16(__fmul_rn(__fmul_rn(r1.y, inv_r), nw.y));
            nr[c + 2] = __float2bfloat16(__fmul_rn(__fmul_rn(r1.z, inv_r), nw.z));
            nr[c + 3] = __float2bfloat16(__fmul_rn(__fmul_rn(r1.w, inv_r), nw.w));
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int gpr = H >> 5;
        uint8_t* qr = next_mx_q + (size_t)row * H;
        uint8_t* sr = next_mx_s + (size_t)row * next_mx_lds;
        const int k_dst = next_mx_kperm
            ? (((lane & 15) >> 2) * 8 + (lane >> 4) * 4 + (lane & 3))
            : lane;
        for (int grp = warp; grp < gpr; grp += 8) {
            const int c = grp * 32 + lane;
            const __nv_bfloat16 bn = __float2bfloat16(__fmul_rn(__fmul_rn(rr[c], inv_r), next_pre_w[c]));
            nr[c] = bn;
            const float v = __bfloat162float(bn);
            float amax = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            }
            amax = fmaxf(amax, 1e-4f);
            const float sc = ergo_pow2_scale_e4m3(amax);
            qr[grp * 32 + k_dst] = ergo_cvt_e4m3(v, sc);
            if (lane == 0) sr[grp] = ergo_e8m0_of(sc);
        }
    }
}

// Non-gated ReLU^2 activation (FP32 input -> BF16 output) for Layer-0 dense & shared expert.
// Exact match to ergo_naive_reference.py `_relu2`: square(max(x, 0)) in FP32, rounded to BF16.
extern "C" __global__ void __launch_bounds__(256) ergo_relu2_f32_to_bf16(
    const float* __restrict__ inp,
    __nv_bfloat16* __restrict__ out,
    int total
) {
    ERGO_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const float x = inp[i];
    const float r = x > 0.0f ? __fmul_rn(x, x) : 0.0f;
    out[i] = __float2bfloat16(r);
}

// Shared expert output RMSNorm (eps=1e-12, BF16 round) + add onto routed MoE FP32 output.
// Exact match to ergo_naive_reference.py `_moe_ffn`: (routed + shared_normed.bf16().float()).
extern "C" __global__ void __launch_bounds__(256) ergo_shared_norm_add_f32(
    const float* __restrict__ shared_raw,   // [rows][H] F32 (after TP all-reduce if sharded)
    const float* __restrict__ shared_scale, // [H] F32 shared_expert_output_norm.scale
    float* __restrict__ routed_inout,       // [rows][H] F32 (in: routed sum; out: bf16_r(routed + shared))
    int rows, int H, float eps
) {
    ERGO_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* sr = shared_raw + (size_t)row * H;
    float* rr = routed_inout + (size_t)row * H;

    float ss = 0.0f;
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 s = *reinterpret_cast<const float4*>(sr + c);
        ss = __fmaf_rn(s.x, s.x, ss);
        ss = __fmaf_rn(s.y, s.y, ss);
        ss = __fmaf_rn(s.z, s.z, ss);
        ss = __fmaf_rn(s.w, s.w, ss);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ergo_block_sum256(ss), (float)H), eps));
    for (int c = threadIdx.x * 4; c < H; c += 256 * 4) {
        const float4 s  = *reinterpret_cast<const float4*>(sr + c);
        const float4 sc = *reinterpret_cast<const float4*>(shared_scale + c);
        const float4 r  = *reinterpret_cast<const float4*>(rr + c);
        float4 y;
        y.x = ergo_bf16_round(__fadd_rn(r.x, ergo_bf16_round(__fmul_rn(__fmul_rn(s.x, inv), sc.x))));
        y.y = ergo_bf16_round(__fadd_rn(r.y, ergo_bf16_round(__fmul_rn(__fmul_rn(s.y, inv), sc.y))));
        y.z = ergo_bf16_round(__fadd_rn(r.z, ergo_bf16_round(__fmul_rn(__fmul_rn(s.z, inv), sc.z))));
        y.w = ergo_bf16_round(__fadd_rn(r.w, ergo_bf16_round(__fmul_rn(__fmul_rn(s.w, inv), sc.w))));
        *reinterpret_cast<float4*>(rr + c) = y;
    }
}

// Utility casts & adds (all PDL, zero local)
extern "C" __global__ void __launch_bounds__(256) ergo_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n
) {
    ERGO_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) ergo_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n
) {
    ERGO_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) ergo_add_f32(
    float* __restrict__ dst, const float* __restrict__ src, int n
) {
    ERGO_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}
