// gpu_inkling2/85_lanes.cuh — lane-batched decode entries with DEVICE-SIDE positions (leg S4). Section of
// gpu_inkling2.cu.
//
// A decode step carries one row per active lane. The per-sequence ops (attention prep, attention, its combine,
// the two short convs) used to loop over the lanes on the host with each lane's position passed by value, so a
// step could not be one CUDA graph and every lane cost its own launches. These entries do all rows in ONE launch
// and read everything that changes from step to step from device memory:
//   rinfo [4][IKL_RI] i32: ids (row r), positions p_r, lane index of row r, and t_r = the row's index inside its
//         lane's run of consecutive rows (S7: a lane may carry up to 16 consecutive rows, e.g. a speculative
//         verify; t_r = 0 for a plain decode row). One upload per step.
//   tab   [lanes][slots] InkLaneSlot: each lane's K / V caches, conv rings and cache mask (written once at boot).
// Each row runs the SAME device body as the per-lane kernels (10_attn.cuh / 20_conv.cuh). The convs (attention
// prep, sconv) run the M-row body with t = t_r on arguments rebased to the lane's first row (so a row reads the
// earlier rows of its own run from the call's inputs, exactly like the per-segment kernels); the attention runs
// every row as its own M = 1 call at p_r (split computed from p_r exactly as k1.rs `attn_split`), so EVERY row of
// a multi-row run is bit-identical to a 1-row decode of that token at that position (S7: the verify rows).

struct InkLaneSlot {
    __half* kc; __half* vc;
    float* ring[4];          // k-in, v-in, attn-out, mlp-out conv input rings [32][C]
    unsigned cap_mask; unsigned pad;
    float* ks; float* vs;    // nullptr = FP16 KV; non-null = per-(slot, kv_head) FP32 scales for E4M3 KV
    unsigned long long pad2;  // 80 B = k1.rs LANE_SLOT_U64 (10) x 8
};
static_assert(sizeof(InkLaneSlot) == 80, "InkLaneSlot must match LANE_SLOT_U64");

#define IKL_MAXS 18          // max attention splits of one row (chunk >= span / 16: <= 17)
#define IKL_PSTR (24 * 64)   // per-row stride of the split partials (pm / pl: floats; pacc: x 128)
#define IKL_RI 48            // rinfo row capacity (k1.rs LANES_MAXR)
#define IKL_POS(ri, r) ((ri)[IKL_RI + (r)])
#define IKL_LANE(ri, r) ((ri)[2 * IKL_RI + (r)])
#define IKL_T(ri, r) ((ri)[3 * IKL_RI + (r)])

__device__ __forceinline__ int ikl_np2(int x) { return x <= 1 ? 1 : 1 << (32 - __clz(x - 1)); }
// k1.rs attn_split(p0, m = 1, window) with optional GLOBAL_ZCAP split cap (`max_s`: 1..=16; 0 -> 16): chunk, c0, nsplit
__device__ __forceinline__ void ikl_split_cap(int p0, int window, int max_s, int& chunk, int& c0, int& nsplit) {
    const int cap = (max_s > 0 && max_s < 16) ? max_s : 16;
    const int kmin = window > 0 ? max(0, p0 + 1 - window) : 0;
    const int span = p0 + 16 - kmin;
    chunk = max(64, ikl_np2((span + cap - 1) / cap));
    c0 = kmin / chunk;
    nsplit = p0 / chunk - c0 + 1;
}
__device__ __forceinline__ void ikl_split(int p0, int window, int& chunk, int& c0, int& nsplit) {
    ikl_split_cap(p0, window, 16, chunk, c0, nsplit);
}

// S7: the multi-row (verify) twin of ika_attn_body for ONE lane's run of M <= 16 consecutive rows that share the
// split chunk size: the CTA covers ABSOLUTE chunk c0(row 0) + bx, the run's rows share every K / V subtile load, and
// each row keeps its own decode split (c0_r, nsplit_r from its own position, k1.rs attn_split): it only writes
// for chunks inside its own range, at its own slot (or finalizes in place when its nsplit is 1). Visible keys,
// subtile order and arithmetic per row are those of a 1-row decode at that position (a key the CTA range adds is
// outside the row's window / causal range or chunk: masked, and an all-masked subtile is skipped), so every row is
// bit-identical to the 1-row decode. (Same body text as ika_attn_body except the epilogue's row gating / slot.)
__device__ __forceinline__ void ika_attn_mr_body(const InkAttnArgs& a, const int bx) {
    const int bz = 0;
    extern __shared__ __align__(16) unsigned char smraw[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = blockIdx.y;
    const int t0 = bz * 16;
    const int mt = min(16, a.M - t0);
    const int nq = 3 * mt;
    const int qcap = 3 * min(16, a.M);                                // same for every CTA of the launch
    float* sQ = reinterpret_cast<float*>(smraw);                     // [qcap][128]
    float* sR = sQ + qcap * IKA_HD;                                   // [qcap][16]
    float* sP = sR + qcap * IKA_DREL;                                 // [16][80] proj columns
    __half* sK0 = reinterpret_cast<__half*>(sP + IKA_DREL * 80);      // [2][64][136]
    __half* sK1 = sK0 + IKA_SUB * IKA_KSTR;
    __half* sV0 = sK1 + IKA_SUB * IKA_KSTR;                           // [2][64][128]
    __half* sV1 = sV0 + IKA_SUB * IKA_HD;

    for (int i = threadIdx.x; i < nq * IKA_HD; i += blockDim.x) {
        const int qi = i / IKA_HD, d = i % IKA_HD;
        const int t = t0 + qi / 3, h = 3 * kvh + qi % 3;
        sQ[i] = a.Qf[((size_t)t * 24 + h) * IKA_HD + d];
    }
    for (int i = threadIdx.x; i < nq * IKA_DREL; i += blockDim.x) {
        const int qi = i / IKA_DREL, d = i % IKA_DREL;
        const int t = t0 + qi / 3, h = 3 * kvh + qi % 3;
        sR[i] = a.Rf[((size_t)t * 24 + h) * IKA_DREL + d];
    }
    const int P0 = a.p0 + t0, P1 = P0 + mt - 1;
    const int kmin = a.window ? max(0, P0 - a.window + 1) : 0;
    const long long cs = (long long)((a.c0 & 0xFFFF) + bx) * a.chunk;
    const int lo = (int)max((long long)kmin, cs);
    const int hi = (int)min((long long)P1 + 1, cs + a.chunk);       // exclusive
    const float scale = rsqrtf((float)IKA_HD);
    const bool fp8_kv = a.ks != nullptr;

    float m_run[IKA_QPW], l_run[IKA_QPW], acc[IKA_QPW][4];
    #pragma unroll
    for (int j = 0; j < IKA_QPW; ++j) {
        m_run[j] = -INFINITY; l_run[j] = 0.f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) acc[j][d] = 0.f;
    }
    const int kb0 = (lo / IKA_SUB) * IKA_SUB;
    auto stage_kv_fp16 = [&](int kb_cur, int buf) {
        __half* dstK = buf ? sK1 : sK0;
        __half* dstV = buf ? sV1 : sV0;
        for (int i = threadIdx.x; i < IKA_SUB * 16; i += blockDim.x) {
            const int r = i >> 4, ch = i & 15, kp = kb_cur + r;
            const bool ok = kp >= lo && kp < hi;
            const size_t base = (size_t)((ok ? kp : lo) & a.cap_mask) * 1024 + kvh * IKA_HD + 8 * ch;
            ika_cp16(dstK + r * IKA_KSTR + 8 * ch, a.kc + base, ok);
            ika_cp16(dstV + r * IKA_HD + 8 * ch, a.vc + base, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto stage_kv_fp8 = [&](int kb_cur, int buf) {
        __half* dstK = buf ? sK1 : sK0;
        __half* dstV = buf ? sV1 : sV0;
        const uint8_t* kc8 = reinterpret_cast<const uint8_t*>(a.kc);
        const uint8_t* vc8 = reinterpret_cast<const uint8_t*>(a.vc);
        for (int i = threadIdx.x; i < IKA_SUB * 32; i += blockDim.x) {
            const int r = i >> 5, w4 = i & 31, kp = kb_cur + r;
            __half2 k01 = __float2half2_rn(0.f), k23 = __float2half2_rn(0.f);
            __half2 v01 = __float2half2_rn(0.f), v23 = __float2half2_rn(0.f);
            if (kp >= lo && kp < hi) {
                const unsigned slot = (unsigned)(kp & a.cap_mask);
                const size_t base = (size_t)slot * 1024 + kvh * IKA_HD + 4 * w4;
                const uint32_t kq = *reinterpret_cast<const uint32_t*>(kc8 + base);
                const uint32_t vq = *reinterpret_cast<const uint32_t*>(vc8 + base);
                const __half2 ksc = __float2half2_rn(a.ks[(size_t)slot * (1024 / IKA_HD) + kvh]);
                const __half2 vsc = __float2half2_rn(a.vs[(size_t)slot * (1024 / IKA_HD) + kvh]);
                const uint32_t kh0 = ika_e4m3x2_to_f16x2((uint16_t)(kq & 0xFFFFu));
                const uint32_t kh1 = ika_e4m3x2_to_f16x2((uint16_t)(kq >> 16));
                const uint32_t vh0 = ika_e4m3x2_to_f16x2((uint16_t)(vq & 0xFFFFu));
                const uint32_t vh1 = ika_e4m3x2_to_f16x2((uint16_t)(vq >> 16));
                k01 = __hmul2(*reinterpret_cast<const __half2*>(&kh0), ksc);
                k23 = __hmul2(*reinterpret_cast<const __half2*>(&kh1), ksc);
                v01 = __hmul2(*reinterpret_cast<const __half2*>(&vh0), vsc);
                v23 = __hmul2(*reinterpret_cast<const __half2*>(&vh1), vsc);
            }
            *reinterpret_cast<__half2*>(dstK + r * IKA_KSTR + 4 * w4) = k01;
            *reinterpret_cast<__half2*>(dstK + r * IKA_KSTR + 4 * w4 + 2) = k23;
            *reinterpret_cast<__half2*>(dstV + r * IKA_HD + 4 * w4) = v01;
            *reinterpret_cast<__half2*>(dstV + r * IKA_HD + 4 * w4 + 2) = v23;
        }
    };
    if (!fp8_kv && kb0 < hi) stage_kv_fp16(kb0, 0);
    int stage = 0;
    for (int kb = kb0; kb < hi; kb += IKA_SUB, stage ^= 1) {
        const bool has_next = (kb + IKA_SUB) < hi;
        if (!fp8_kv) {
            if (has_next) stage_kv_fp16(kb + IKA_SUB, stage ^ 1);
            if (has_next) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else {
            stage_kv_fp8(kb, stage);
        }
        // proj columns for distances dmin .. dmin+79 (dmin = P0 - (kb + 63)); skip when dmin >= ext (bias == 0)
        const int dmin = P0 - (kb + IKA_SUB - 1);
        const bool has_rel = dmin < a.ext;
        if (has_rel) {
            for (int i = threadIdx.x; i < IKA_DREL * 80; i += blockDim.x) {
                const int dd = i / 80, c = i % 80;
                const int dist = dmin + c;
                sP[i] = (dist >= 0 && dist < a.ext) ? a.proj[(size_t)dd * a.ext + dist] : 0.f;
            }
        }
        __syncthreads();
        const __half* sK = stage ? sK1 : sK0;
        const __half* sV = stage ? sV1 : sV0;
        #pragma unroll
        for (int j = 0; j < IKA_QPW; ++j) {
            const int qi = warp + 8 * j;
            if (qi >= nq) break;
            const int P = P0 + qi / 3;
            const float* q = sQ + qi * IKA_HD;
            const float* rr = sR + qi * IKA_DREL;
            float s[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int r = lane + 32 * u, kp = kb + r;
                const __half2* kr = reinterpret_cast<const __half2*>(sK + r * IKA_KSTR);
                float dot = 0.f;
                #pragma unroll 16
                for (int d2 = 0; d2 < IKA_HD / 2; ++d2) {
                    const float2 kf = __half22float2(kr[d2]);
                    dot = fmaf(q[2 * d2], kf.x, dot);
                    dot = fmaf(q[2 * d2 + 1], kf.y, dot);
                }
                const int dist = P - kp;
                float b = 0.f;
                if (has_rel) {
                    const int col = dist - dmin;
                    #pragma unroll
                    for (int dd = 0; dd < IKA_DREL; ++dd) b = fmaf(rr[dd], sP[dd * 80 + col], b);
                }
                const bool ok = kp >= lo && kp < hi && dist >= 0 && (a.window == 0 || dist < a.window);
                s[u] = ok ? fmaf(dot, scale, b) : -INFINITY;
            }
            const float msub = ika_wmax(fmaxf(s[0], s[1]));
            if (msub == -INFINITY) continue;          // nothing visible here: state untouched
            const float mnew = fmaxf(m_run[j], msub);
            const float fold = __expf(m_run[j] - mnew); // m_run = -inf -> 0
            const float e0 = __expf(s[0] - mnew), e1 = __expf(s[1] - mnew);
            l_run[j] = l_run[j] * fold + ika_wsum(e0 + e1);
            m_run[j] = mnew;
            float o0 = acc[j][0] * fold, o1 = acc[j][1] * fold, o2 = acc[j][2] * fold, o3 = acc[j][3] * fold;
            #pragma unroll 8
            for (int r = 0; r < IKA_SUB; ++r) {
                const float pr = __shfl_sync(0xffffffffu, r < 32 ? e0 : e1, r & 31);
                const uint2 vv = *reinterpret_cast<const uint2*>(sV + r * IKA_HD + 4 * lane);
                const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                o0 = fmaf(pr, va.x, o0); o1 = fmaf(pr, va.y, o1); o2 = fmaf(pr, vb.x, o2); o3 = fmaf(pr, vb.y, o3);
            }
            acc[j][0] = o0; acc[j][1] = o1; acc[j][2] = o2; acc[j][3] = o3;
        }
        if (has_next) __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < IKA_QPW; ++j) {
        const int qi = warp + 8 * j;
        if (qi >= nq) break;
        const int t = t0 + qi / 3, h = 3 * kvh + qi % 3;
        int rch, rc0, nsplit;
        ikl_split_cap(a.p0 + t, a.window, a.c0 >> 16, rch, rc0, nsplit);
        const int slot = (a.c0 & 0xFFFF) + bx - rc0;
        if (slot < 0 || slot >= nsplit) continue;            // not one of this row's chunks: the decode has no such CTA
        if (nsplit == 1) {
            const float* y = a.Y + (size_t)t * a.ldy;
            const float sink = y[a.os + h];
            const float m = fmaxf(m_run[j], sink);
            const float fold = __expf(m_run[j] - m);
            const float inv = 1.0f / (l_run[j] * fold + __expf(sink - m));
            const float4 gt = *reinterpret_cast<const float4*>(y + a.og + h * IKA_HD + 4 * lane);
            uint16_t* o = a.out + (size_t)t * 24 * IKA_HD + h * IKA_HD + 4 * lane;
            const float w = fold * inv;
            uint2 pk;
            pk.x = (uint32_t)ika_f2b(acc[j][0] * w * ika_sig(gt.x)) | ((uint32_t)ika_f2b(acc[j][1] * w * ika_sig(gt.y)) << 16);
            pk.y = (uint32_t)ika_f2b(acc[j][2] * w * ika_sig(gt.z)) | ((uint32_t)ika_f2b(acc[j][3] * w * ika_sig(gt.w)) << 16);
            *reinterpret_cast<uint2*>(o) = pk;
        } else {
            const size_t pi = (size_t)t * IKL_PSTR + (size_t)h * nsplit + slot;   // the lanes partial layout
            if (lane == 0) { a.pm[pi] = m_run[j]; a.pl[pi] = l_run[j]; }
            *reinterpret_cast<float4*>(a.pacc + pi * IKA_HD + 4 * lane) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
    }
}

#define IKL_MR_TC_QLS 128
#define IKL_MR_TC_SMEM (2 * 64 * IKT_KS * 2 * 2 + IKT_NB * IKT_PJS * 2 + 3 * 16 * IKT_NB * 4 + 3 * 16 * IKL_MR_TC_QLS * 2)

// Wave 3A: Blackwell Tensor-Core 3Q Multi-Row Verify Attention (ika_attn_mr_tc_body).
// Single tile covers all M <= 16 verify rows (3 * M <= 48 queries across 3 warps = 96 threads):
//   - Exact 2-pass hi+lo FP16 Q/P MMA + 2-pass BF16 bias MMA (101,120 B SMEM <= 101,376 B GB10 cap).
//   - 2-stage double-buffered cp.async.cg (FP16 KV) and FP8 E4M3 KV dequant; emits exact lanes split partials.
__device__ __forceinline__ void ika_attn_mr_tc_body(const InkAttnArgs& a, const int bx) {
    extern __shared__ __align__(16) unsigned char smraw[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int kvh = blockIdx.y;
    const int max_s = (a.c0 >> 16) & 0xFFFF;
    const int c0_base = a.c0 & 0xFFFF;
    const int mt = min(16, a.M);
    const int nq = 3 * mt;
    const int ra = 16 * warp + gid, rb = ra + 8;
    const int qa = min(ra, nq - 1), qb = min(rb, nq - 1);
    const bool wlive = 16 * warp < nq;
    const int P0 = a.p0, P1 = P0 + mt - 1;
    const int Pa = P0 + qa / 3, Pb = P0 + qb / 3;
    const float scale = rsqrtf((float)IKA_HD);
    const bool fp8_kv = a.ks != nullptr;

    // 101,120 B (SP=false) / 88,832 B (SP=true) dynamic smem:
    // sK[2][64][136] + sV[2][64][136] + sPJ[80][24] + sB[3][16][80] (+ sQl[3][16][128] if !SP)
    __half* sK0 = reinterpret_cast<__half*>(smraw);
    __half* sK1 = sK0 + 64 * IKT_KS;
    __half* sV0 = sK1 + 64 * IKT_KS;
    __half* sV1 = sV0 + 64 * IKT_KS;
    uint16_t* sPJ = reinterpret_cast<uint16_t*>(sV1 + 64 * IKT_KS);
    float* sB = reinterpret_cast<float*>(sPJ + IKT_NB * IKT_PJS);
    __half* sQl = reinterpret_cast<__half*>(sB + 3 * 16 * IKT_NB);
    float* myB = sB + warp * 16 * IKT_NB;
    __half* myQl = sQl + warp * 16 * IKL_MR_TC_QLS;

    uint32_t qh[8][4], rh[4], rl[4];
    {
        const float* qra = a.Qf + ((size_t)(qa / 3) * 24 + 3 * kvh + qa % 3) * IKA_HD;
        const float* qrb = a.Qf + ((size_t)(qb / 3) * 24 + 3 * kvh + qb % 3) * IKA_HD;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qra + 16 * kk + 2 * tig);
            const float2 x1 = *reinterpret_cast<const float2*>(qrb + 16 * kk + 2 * tig);
            const float2 x2 = *reinterpret_cast<const float2*>(qra + 16 * kk + 8 + 2 * tig);
            const float2 x3 = *reinterpret_cast<const float2*>(qrb + 16 * kk + 8 + 2 * tig);
            uint32_t l0, l1, l2, l3;
            ika_split_h(x0.x, x0.y, qh[kk][0], l0);
            ika_split_h(x1.x, x1.y, qh[kk][1], l1);
            ika_split_h(x2.x, x2.y, qh[kk][2], l2);
            ika_split_h(x3.x, x3.y, qh[kk][3], l3);
            *reinterpret_cast<uint32_t*>(myQl + gid * IKL_MR_TC_QLS + 16 * kk + 2 * tig) = l0;
            *reinterpret_cast<uint32_t*>(myQl + (gid + 8) * IKL_MR_TC_QLS + 16 * kk + 2 * tig) = l1;
            *reinterpret_cast<uint32_t*>(myQl + gid * IKL_MR_TC_QLS + 16 * kk + 8 + 2 * tig) = l2;
            *reinterpret_cast<uint32_t*>(myQl + (gid + 8) * IKL_MR_TC_QLS + 16 * kk + 8 + 2 * tig) = l3;
        }
        const float* rra = a.Rf + ((size_t)(qa / 3) * 24 + 3 * kvh + qa % 3) * IKA_DREL;
        const float* rrb = a.Rf + ((size_t)(qb / 3) * 24 + 3 * kvh + qb % 3) * IKA_DREL;
        const float2 y0 = *reinterpret_cast<const float2*>(rra + 2 * tig);
        const float2 y1 = *reinterpret_cast<const float2*>(rrb + 2 * tig);
        const float2 y2 = *reinterpret_cast<const float2*>(rra + 8 + 2 * tig);
        const float2 y3 = *reinterpret_cast<const float2*>(rrb + 8 + 2 * tig);
        ika_split_b(y0.x, y0.y, rh[0], rl[0]);
        ika_split_b(y1.x, y1.y, rh[1], rl[1]);
        ika_split_b(y2.x, y2.y, rh[2], rl[2]);
        ika_split_b(y3.x, y3.y, rh[3], rl[3]);
    }

    const int kmin = a.window ? max(0, P0 - a.window + 1) : 0;
    const long long cs = (long long)(c0_base + bx) * a.chunk;
    const int lo = (int)max((long long)kmin, cs);
    const int hi = (int)min((long long)P1 + 1, cs + a.chunk);

    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n)
        #pragma unroll
        for (int r = 0; r < 4; ++r) o[n][r] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;

    const int kb0 = (lo / IKA_SUB) * IKA_SUB;
    auto stage_kv_fp16 = [&](int kb_cur, int buf) {
        __half* dstK = buf ? sK1 : sK0;
        __half* dstV = buf ? sV1 : sV0;
        for (int i = threadIdx.x; i < 64 * 16; i += 96) {
            const int r = i >> 4, ch = i & 15, kp = kb_cur + r;
            const bool ok = kp >= lo && kp < hi;
            const size_t g = (size_t)((ok ? kp : lo) & a.cap_mask) * 1024 + kvh * IKA_HD + 8 * ch;
            ika_cp16(dstK + r * IKT_KS + 8 * ch, a.kc + g, ok);
            ika_cp16(dstV + r * IKT_KS + 8 * ch, a.vc + g, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto stage_kv_fp8 = [&](int kb_cur, int buf) {
        __half* dstK = buf ? sK1 : sK0;
        __half* dstV = buf ? sV1 : sV0;
        const uint8_t* kc8 = reinterpret_cast<const uint8_t*>(a.kc);
        const uint8_t* vc8 = reinterpret_cast<const uint8_t*>(a.vc);
        for (int i = threadIdx.x; i < 64 * 32; i += 96) {
            const int r = i >> 5, w4 = i & 31, kp = kb_cur + r;
            __half2 k01 = __float2half2_rn(0.f), k23 = __float2half2_rn(0.f);
            __half2 v01 = __float2half2_rn(0.f), v23 = __float2half2_rn(0.f);
            if (kp >= lo && kp < hi) {
                const unsigned slot = (unsigned)(kp & a.cap_mask);
                const size_t g = (size_t)slot * 1024 + kvh * IKA_HD + 4 * w4;
                const uint32_t kq = *reinterpret_cast<const uint32_t*>(kc8 + g);
                const uint32_t vq = *reinterpret_cast<const uint32_t*>(vc8 + g);
                const __half2 ksc = __float2half2_rn(a.ks[(size_t)slot * (1024 / IKA_HD) + kvh]);
                const __half2 vsc = __float2half2_rn(a.vs[(size_t)slot * (1024 / IKA_HD) + kvh]);
                const uint32_t kh0 = ika_e4m3x2_to_f16x2((uint16_t)(kq & 0xFFFFu));
                const uint32_t kh1 = ika_e4m3x2_to_f16x2((uint16_t)(kq >> 16));
                const uint32_t vh0 = ika_e4m3x2_to_f16x2((uint16_t)(vq & 0xFFFFu));
                const uint32_t vh1 = ika_e4m3x2_to_f16x2((uint16_t)(vq >> 16));
                k01 = __hmul2(*reinterpret_cast<const __half2*>(&kh0), ksc);
                k23 = __hmul2(*reinterpret_cast<const __half2*>(&kh1), ksc);
                v01 = __hmul2(*reinterpret_cast<const __half2*>(&vh0), vsc);
                v23 = __hmul2(*reinterpret_cast<const __half2*>(&vh1), vsc);
            }
            *reinterpret_cast<__half2*>(dstK + r * IKT_KS + 4 * w4) = k01;
            *reinterpret_cast<__half2*>(dstK + r * IKT_KS + 4 * w4 + 2) = k23;
            *reinterpret_cast<__half2*>(dstV + r * IKT_KS + 4 * w4) = v01;
            *reinterpret_cast<__half2*>(dstV + r * IKT_KS + 4 * w4 + 2) = v23;
        }
    };

    if (!fp8_kv && kb0 < hi) stage_kv_fp16(kb0, 0);
    int stage = 0;
    for (int kb = kb0; kb < hi; kb += IKA_SUB, stage ^= 1) {
        const bool has_next = (kb + IKA_SUB) < hi;
        if (!fp8_kv) {
            if (has_next) stage_kv_fp16(kb + IKA_SUB, stage ^ 1);
            if (has_next) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else {
            stage_kv_fp8(kb, stage);
        }
        const int dmin = P0 - (kb + IKA_SUB - 1);
        const bool has_rel = dmin < a.ext;
        if (has_rel) {
            for (int i = threadIdx.x; i < IKT_NB * IKA_DREL; i += 96) {
                const int dd = i / IKT_NB, c = i % IKT_NB, dist = dmin + c;
                const float v = (dist >= 0 && dist < a.ext) ? a.proj[(size_t)dd * a.ext + dist] : 0.f;
                sPJ[c * IKT_PJS + dd] = (uint16_t)(__float_as_uint(v) >> 16);
            }
        }
        __syncthreads();
        const __half* sK = stage ? sK1 : sK0;
        const __half* sV = stage ? sV1 : sV0;
        if (wlive) {
            // Relative-position bias tile [16 rows][80 distances] via BF16 TC MMA (skipped bit-exact when dmin >= ext)
            if (has_rel) {
                #pragma unroll
                for (int n = 0; n < IKT_NB / 8; n += 2) {
                    uint32_t b0, b1, b2, b3;
                    ika_ldsm4(b0, b1, b2, b3, sPJ + (8 * n + (lane >> 4) * 8 + (lane & 7)) * IKT_PJS + ((lane >> 3) & 1) * 8);
                    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
                    ika_mma_bf(c0, rh[0], rh[1], rh[2], rh[3], b0, b1);
                    ika_mma_bf(c0, rl[0], rl[1], rl[2], rl[3], b0, b1);
                    ika_mma_bf(c1, rh[0], rh[1], rh[2], rh[3], b2, b3);
                    ika_mma_bf(c1, rl[0], rl[1], rl[2], rl[3], b2, b3);
                    *reinterpret_cast<float2*>(myB + gid * IKT_NB + 8 * n + 2 * tig) = make_float2(c0[0], c0[1]);
                    *reinterpret_cast<float2*>(myB + (gid + 8) * IKT_NB + 8 * n + 2 * tig) = make_float2(c0[2], c0[3]);
                    *reinterpret_cast<float2*>(myB + gid * IKT_NB + 8 * n + 8 + 2 * tig) = make_float2(c1[0], c1[1]);
                    *reinterpret_cast<float2*>(myB + (gid + 8) * IKT_NB + 8 * n + 8 + 2 * tig) = make_float2(c1[2], c1[3]);
                }
                __syncwarp();
            }
            // S = Q K^T (exact 2-pass hi+lo FP16 Tensor Core MMA)
            float s[8][4];
            #pragma unroll
            for (int n = 0; n < 8; ++n)
                #pragma unroll
                for (int r = 0; r < 4; ++r) s[n][r] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t ql[4];
                ika_ldsm4(ql[0], ql[1], ql[2], ql[3], myQl + ((lane & 7) + ((lane >> 3) & 1) * 8) * IKL_MR_TC_QLS + 16 * kk + (lane >> 4) * 8);
                #pragma unroll
                for (int n = 0; n < 8; n += 2) {
                    uint32_t b0, b1, b2, b3;
                    ika_ldsm4(b0, b1, b2, b3, sK + (8 * n + (lane >> 4) * 8 + (lane & 7)) * IKT_KS + 16 * kk + ((lane >> 3) & 1) * 8);
                    ika_mma_h(s[n],     qh[kk][0], qh[kk][1], qh[kk][2], qh[kk][3], b0, b1);
                    ika_mma_h(s[n],     ql[0],     ql[1],     ql[2],     ql[3],     b0, b1);
                    ika_mma_h(s[n + 1], qh[kk][0], qh[kk][1], qh[kk][2], qh[kk][3], b2, b3);
                    ika_mma_h(s[n + 1], ql[0],     ql[1],     ql[2],     ql[3],     b2, b3);
                }
            }
            float mxa = -INFINITY, mxb = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 8; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int kp = kb + 8 * n + 2 * tig + e;
                    const bool kin = kp >= lo && kp < hi;
                    const int da = Pa - kp, db = Pb - kp;
                    const bool oka = kin && da >= 0 && (a.window == 0 || da < a.window);
                    const bool okb = kin && db >= 0 && (a.window == 0 || db < a.window);
                    s[n][e]     = oka ? fmaf(s[n][e],     scale, has_rel ? myB[gid * IKT_NB + (da - dmin)] : 0.f)       : -INFINITY;
                    s[n][2 + e] = okb ? fmaf(s[n][2 + e], scale, has_rel ? myB[(gid + 8) * IKT_NB + (db - dmin)] : 0.f) : -INFINITY;
                    mxa = fmaxf(mxa, s[n][e]);
                    mxb = fmaxf(mxb, s[n][2 + e]);
                }
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1)); mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1)); mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
            const float mna = mxa == -INFINITY ? m_a : fmaxf(m_a, mxa);
            const float mnb = mxb == -INFINITY ? m_b : fmaxf(m_b, mxb);
            const float fa = mxa == -INFINITY ? 1.f : __expf(m_a - mna);
            const float fb = mxb == -INFINITY ? 1.f : __expf(m_b - mnb);
            float sa = 0.f, sb = 0.f;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                s[n][0] = mxa == -INFINITY ? 0.f : __expf(s[n][0] - mna);
                s[n][1] = mxa == -INFINITY ? 0.f : __expf(s[n][1] - mna);
                s[n][2] = mxb == -INFINITY ? 0.f : __expf(s[n][2] - mnb);
                s[n][3] = mxb == -INFINITY ? 0.f : __expf(s[n][3] - mnb);
                sa += s[n][0] + s[n][1];
                sb += s[n][2] + s[n][3];
            }
            sa += __shfl_xor_sync(0xffffffffu, sa, 1); sa += __shfl_xor_sync(0xffffffffu, sa, 2);
            sb += __shfl_xor_sync(0xffffffffu, sb, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
            if (mxa != -INFINITY) { l_a = l_a * fa + sa; m_a = mna; }
            if (mxb != -INFINITY) { l_b = l_b * fb + sb; m_b = mnb; }
            #pragma unroll
            for (int n = 0; n < 16; ++n) { o[n][0] *= fa; o[n][1] *= fa; o[n][2] *= fb; o[n][3] *= fb; }
            // O += P V (exact 2-pass hi+lo FP16 Tensor Core MMA)
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t ph[4], pl[4];
                ika_split_h(s[2 * kk][0],     s[2 * kk][1],     ph[0], pl[0]);
                ika_split_h(s[2 * kk][2],     s[2 * kk][3],     ph[1], pl[1]);
                ika_split_h(s[2 * kk + 1][0], s[2 * kk + 1][1], ph[2], pl[2]);
                ika_split_h(s[2 * kk + 1][2], s[2 * kk + 1][3], ph[3], pl[3]);
                #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b0, b1, b2, b3;
                    ika_ldsm4t(b0, b1, b2, b3, sV + (16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7)) * IKT_KS + 8 * n + (lane >> 4) * 8);
                    ika_mma_h(o[n],     ph[0], ph[1], ph[2], ph[3], b0, b1);
                    ika_mma_h(o[n],     pl[0], pl[1], pl[2], pl[3], b0, b1);
                    ika_mma_h(o[n + 1], ph[0], ph[1], ph[2], ph[3], b2, b3);
                    ika_mma_h(o[n + 1], pl[0], pl[1], pl[2], pl[3], b2, b3);
                }
            }
        }
        if (has_next) __syncthreads();
    }
    if (!wlive) return;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = half ? rb : ra;
        if (r >= nq) continue;
        const int t = r / 3, h = 3 * kvh + r % 3;
        int rch, rc0, nsplit;
        ikl_split_cap(a.p0 + t, a.window, max_s, rch, rc0, nsplit);
        const int slot = c0_base + bx - rc0;
        if (slot < 0 || slot >= nsplit) continue;
        const float mr = half ? m_b : m_a, lr = half ? l_b : l_a;
        if (nsplit == 1) {
            const float* y = a.Y + (size_t)t * a.ldy;
            const float sink = y[a.os + h];
            const float m = fmaxf(mr, sink);
            const float fold = __expf(mr - m);
            const float w = fold / (lr * fold + __expf(sink - m));
            uint16_t* op = a.out + (size_t)t * 24 * IKA_HD + h * IKA_HD;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int dcol = 8 * n + 2 * tig;
                const float2 gt = *reinterpret_cast<const float2*>(y + a.og + h * IKA_HD + dcol);
                const float v0 = o[n][2 * half] * w * ika_sig(gt.x), v1 = o[n][2 * half + 1] * w * ika_sig(gt.y);
                *reinterpret_cast<uint32_t*>(op + dcol) = (uint32_t)ika_f2b(v0) | ((uint32_t)ika_f2b(v1) << 16);
            }
        } else {
            const size_t pi = (size_t)t * IKL_PSTR + (size_t)h * nsplit + slot;
            if (tig == 0) { a.pm[pi] = mr; a.pl[pi] = lr; }
            #pragma unroll
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(a.pacc + pi * IKA_HD + 8 * n + 2 * tig) = make_float2(o[n][2 * half], o[n][2 * half + 1]);
        }
    }
}
// S7: the run of consecutive rows that row `row` belongs to (start s, length L <= 16) and whether the multi-row
// kernel takes it (L >= 2 and every row of the run has the same split chunk); otherwise each row is its own decode.
__device__ __forceinline__ bool ikl_run_mr(const int* __restrict__ rinfo, int row, int n, int window, int max_s, int& s, int& L) {
    s = row - IKL_T(rinfo, row);
    L = 1;
    while (s + L < n && IKL_T(rinfo, s + L) == L) ++L;
    if (L < 2) return false;
    int ch0, c, ns;
    ikl_split_cap(IKL_POS(rinfo, s), window, max_s, ch0, c, ns);
    for (int r = 1; r < L; ++r) { int ch; ikl_split_cap(IKL_POS(rinfo, s + r), window, max_s, ch, c, ns); if (ch != ch0) return false; }
    return true;
}

// grid (n rows), block 1024. `a` carries the layer's constants; Y / Qf / Rf are row 0 of the step.
extern "C" __global__ __launch_bounds__(1024) void ink_attn_prep_lanes(const InkPrepArgs a, const InkLaneSlot* __restrict__ tab,
        int slot, int nslots, const int* __restrict__ rinfo) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.x, t = IKL_T(rinfo, row), r0 = row - t;
    const InkLaneSlot s = tab[IKL_LANE(rinfo, row) * nslots + slot];
    InkPrepArgs b = a;
    b.Y = a.Y + (size_t)r0 * a.ldy;
    b.Qf = a.Qf + (size_t)r0 * 24 * IKA_HD;
    b.Rf = a.Rf + (size_t)r0 * 24 * IKA_DREL;
    b.ring_k = s.ring[0]; b.ring_v = s.ring[1]; b.ring_write = 1;
    b.kc = s.kc; b.vc = s.vc; b.cap_mask = s.cap_mask;
    b.ks = s.ks; b.vs = s.vs;
    b.p0 = IKL_POS(rinfo, row) - t; b.M = t + 1;
    ika_attn_prep_body(b, t);
}

// grid (IKL_MAXS, 8 kv heads, n rows), block 256, smem attn_smem(1). CTAs past the row's split count exit.
// a.chunk carries GLOBAL_ZCAP split cap (0 -> 16, else 1..=16).
extern "C" __global__ __launch_bounds__(256) void ink_attn_lanes(const InkAttnArgs a, const InkLaneSlot* __restrict__ tab,
        int slot, int nslots, const int* __restrict__ rinfo) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.z;
    const int p = IKL_POS(rinfo, row);
    const int max_s = a.chunk;
    int chunk, c0, nsplit;
    ikl_split_cap(p, a.window, max_s, chunk, c0, nsplit);
    if (nsplit > IKL_MAXS) __trap();
    if ((int)blockIdx.x >= nsplit) return;
    { int rs, rl; if (a.c0 == 0 && ikl_run_mr(rinfo, row, gridDim.z, a.window, max_s, rs, rl)) return; }  // S7: the run is ink_attn_lanes_mr's (a.c0 = 1: mr off)
    const InkLaneSlot s = tab[IKL_LANE(rinfo, row) * nslots + slot];
    InkAttnArgs b = a;
    b.Qf = a.Qf + (size_t)row * 24 * IKA_HD;
    b.Rf = a.Rf + (size_t)row * 24 * IKA_DREL;
    b.kc = s.kc; b.vc = s.vc; b.cap_mask = s.cap_mask;
    b.ks = s.ks; b.vs = s.vs;
    b.p0 = p; b.M = 1; b.chunk = chunk; b.c0 = c0;
    b.Y = a.Y + (size_t)row * a.ldy;
    b.out = a.out + (size_t)row * 24 * IKA_HD;
    b.pm = a.pm + (size_t)row * IKL_PSTR; b.pl = a.pl + (size_t)row * IKL_PSTR; b.pacc = a.pacc + (size_t)row * IKL_PSTR * IKA_HD;
    ika_attn_body(b, nsplit, blockIdx.x, 0);
}

// grid (n rows, 24), block 128: merge the split partials of rows that used more than one split.
extern "C" __global__ __launch_bounds__(128) void ink_attn_combine_lanes(const InkAttnArgs a, const int* __restrict__ rinfo) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.x;
    const int p = IKL_POS(rinfo, row);
    int chunk, c0, nsplit;
    ikl_split_cap(p, a.window, a.chunk, chunk, c0, nsplit);
    if (nsplit <= 1) return;
    InkAttnArgs b = a;
    b.Y = a.Y + (size_t)row * a.ldy;
    b.out = a.out + (size_t)row * 24 * IKA_HD;
    b.pm = a.pm + (size_t)row * IKL_PSTR; b.pl = a.pl + (size_t)row * IKL_PSTR; b.pacc = a.pacc + (size_t)row * IKL_PSTR * IKA_HD;
    ika_attn_combine_body(b, nsplit, 0);
}

// grid (ceil(C / 256), n rows), block 256: static conv + residual of each row on its lane's ring `ri`.
extern "C" __global__ __launch_bounds__(256) void ink_sconv_lanes(const float* __restrict__ x, int ldx,
        const InkLaneSlot* __restrict__ tab, int slot, int nslots, int ri, const float* __restrict__ w,
        const float* __restrict__ base, float* __restrict__ out, int C, const int* __restrict__ rinfo, float div) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.y, t = IKL_T(rinfo, row), r0 = row - t;
    float* ring = tab[IKL_LANE(rinfo, row) * nslots + slot].ring[ri];
    ika_sconv_body(x + (size_t)r0 * ldx, ldx, ring, 31, 1, w, base ? base + (size_t)r0 * C : nullptr, out + (size_t)r0 * C,
                   C, IKL_POS(rinfo, row) - t, div, t);
}

// S7: grid (IKL_MAXS + 1, 8 kv heads, n rows), block 256, smem attn_smem(16). The CTA whose z is the FIRST row of a
// multi-row run (ikl_run_mr) serves the whole run with ika_attn_mr_body (absolute chunk c0(first row) + x); every
// other CTA exits. The per-row ink_attn_lanes skips exactly these runs; ink_attn_combine_lanes merges per row.
extern "C" __global__ __launch_bounds__(256) void ink_attn_lanes_mr(const InkAttnArgs a, const InkLaneSlot* __restrict__ tab,
        int slot, int nslots, const int* __restrict__ rinfo) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.z;
    if (IKL_T(rinfo, row) != 0) return;
    const int max_s = a.chunk;
    int s, L;
    if (!ikl_run_mr(rinfo, row, gridDim.z, a.window, max_s, s, L)) return;
    const int p = IKL_POS(rinfo, row);
    int chunk, c0, nsplit;
    ikl_split_cap(p, a.window, max_s, chunk, c0, nsplit);
    int cl, c0l, nsl;
    ikl_split_cap(p + L - 1, a.window, max_s, cl, c0l, nsl);
    if (c0l + nsl - c0 > IKL_MAXS + 1) __trap();
    if ((int)blockIdx.x >= c0l + nsl - c0) return;
    const InkLaneSlot sl = tab[IKL_LANE(rinfo, row) * nslots + slot];
    InkAttnArgs b = a;
    b.Qf = a.Qf + (size_t)row * 24 * IKA_HD;
    b.Rf = a.Rf + (size_t)row * 24 * IKA_DREL;
    b.kc = sl.kc; b.vc = sl.vc; b.cap_mask = sl.cap_mask;
    b.ks = sl.ks; b.vs = sl.vs;
    b.p0 = p; b.M = L; b.chunk = chunk; b.c0 = (c0 & 0xFFFF) | ((max_s & 0xFFFF) << 16);
    b.Y = a.Y + (size_t)row * a.ldy;
    b.out = a.out + (size_t)row * 24 * IKA_HD;
    b.pm = a.pm + (size_t)row * IKL_PSTR; b.pl = a.pl + (size_t)row * IKL_PSTR; b.pacc = a.pacc + (size_t)row * IKL_PSTR * IKA_HD;
    ika_attn_mr_body(b, blockIdx.x);
}

extern "C" __global__ __launch_bounds__(96) void ink_attn_lanes_mr_tc(const InkAttnArgs a, const InkLaneSlot* __restrict__ tab,
        int slot, int nslots, const int* __restrict__ rinfo) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.z;
    if (IKL_T(rinfo, row) != 0) return;
    const int max_s = a.chunk;
    int s, L;
    if (!ikl_run_mr(rinfo, row, gridDim.z, a.window, max_s, s, L)) return;
    const int p = IKL_POS(rinfo, row);
    int chunk, c0, nsplit;
    ikl_split_cap(p, a.window, max_s, chunk, c0, nsplit);
    int cl, c0l, nsl;
    ikl_split_cap(p + L - 1, a.window, max_s, cl, c0l, nsl);
    if (c0l + nsl - c0 > IKL_MAXS + 1) __trap();
    if ((int)blockIdx.x >= c0l + nsl - c0) return;
    const InkLaneSlot sl = tab[IKL_LANE(rinfo, row) * nslots + slot];
    InkAttnArgs b = a;
    b.Qf = a.Qf + (size_t)row * 24 * IKA_HD;
    b.Rf = a.Rf + (size_t)row * 24 * IKA_DREL;
    b.kc = sl.kc; b.vc = sl.vc; b.cap_mask = sl.cap_mask;
    b.ks = sl.ks; b.vs = sl.vs;
    b.p0 = p; b.M = L; b.chunk = chunk; b.c0 = (c0 & 0xFFFF) | ((max_s & 0xFFFF) << 16);
    b.Y = a.Y + (size_t)row * a.ldy;
    b.out = a.out + (size_t)row * 24 * IKA_HD;
    b.pm = a.pm + (size_t)row * IKL_PSTR; b.pl = a.pl + (size_t)row * IKL_PSTR; b.pacc = a.pacc + (size_t)row * IKL_PSTR * IKA_HD;
    ika_attn_mr_tc_body(b, blockIdx.x);
}
