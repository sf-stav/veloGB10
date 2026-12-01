// gpu_inkling2/a5_dflash2.cuh — Native CUDA DFlash2 block-diffusion drafter for Inkling-2 (--draft-dir).
// Section of gpu_inkling2.cu, band a5-af, kernels `ink_df2_*`.
//
// Features:
//   * 2-tap dynamic causal grouped convolutions (pre-attention and pre-MLP on block rows);
//   * Non-causal block attention over a fixed 2,048-position KV ring (~40 MiB/stream BF16, ~20 MiB FP8);
//   * Deterministic per-position top-16 candidate extractor + low-rank bilinear GPU candidate selector
//     emitting both drafted tokens and calibrated per-draft acceptance chances for depth planning.

// -----------------------------------------------------------------------------
// 1. 2-tap dynamic causal grouped convolution (block rows 0..B-1, row-major [B][D]).
//    base_w: [2][2][D] (mode 0 = prepare / mode 1 = finish; tap 0 = t-1, tap 1 = t)
//    dyn_k:  [B][2 * n_groups * 2] fp32 (output of kernel_projection: [mode 0: ng*2 | mode 1: ng*2])
//    mode: 0 (prepare: y = x_t * w1 + x_{t-1} * w0) or 1 (finish: same layout on mode-1 slice).
//    grid (ceil(D/256), B, 1), block 256.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink_df2_conv2_dyn(
        const uint16_t* __restrict__ x, const float* __restrict__ base_w, const float* __restrict__ dyn_k,
        int ldd, uint16_t* __restrict__ out, int B, int D, int gsize, int mode) {
    INK2_PDL_ENTRY();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= D || r >= B) return;
    const int ng = D / gsize;
    const int g = c / gsize;
    const int d_off = mode * ng * 2 + g * 2;
    const float dw0 = dyn_k[(size_t)r * ldd + d_off + 0];
    const float dw1 = dyn_k[(size_t)r * ldd + d_off + 1];
    const float* bw = base_w + (size_t)mode * 2 * D;
    const float w0 = bw[c] + dw0;
    const float w1 = bw[D + c] + dw1;
    const float x1 = ika_b2f(x[(size_t)r * D + c]);
    const float x0 = r > 0 ? ika_b2f(x[(size_t)(r - 1) * D + c]) : 0.f;
    out[(size_t)r * D + c] = ika_f2b(fmaf(x1, w1, x0 * w0));
}

// -----------------------------------------------------------------------------
// 2. Context KV ring writer: writes K (RMSNorm + RoPE at absolute pos) & V into fixed ring
//    [RING_CAP][nkv][128] at slot = pos & (RING_CAP - 1). Supports BF16 or FP8 E4M3 (ks != nullptr).
//    grid (rows, nkv, 1), block 32 (1 warp per KV head).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void ink_df2_ctx_kv(
        const float* __restrict__ yk, int ldk, const float* __restrict__ yv, int ldv,
        const float* __restrict__ kn, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
        float* __restrict__ ks, float* __restrict__ vs,
        int nkv, unsigned ring_mask, int p0, float eps, float theta) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int pos = p0 + r;
    const float* kr = yk + (size_t)r * ldk + h * 128;
    const float* vr = yv + (size_t)r * ldv + h * 128;
    float k[4], v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        k[i] = ika_b2f(ika_f2b(kr[lane + 32 * i]));
        v[i] = vr[lane + 32 * i];
    }
    ink6_head_norm_rope(k, kn, eps, pos, theta, true);
    const unsigned slot = (unsigned)pos & ring_mask;
    const size_t row = ((size_t)slot * nkv + h) * 128;
    if (ks == nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kc[row + lane + 32 * i] = ika_f2b(k[i]);
            vc[row + lane + 32 * i] = ika_f2b(v[i]);
        }
    } else {
        const float kamax = ika_wmax(fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3]))));
        const float vamax = ika_wmax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const float ksc = fmaxf(kamax * (1.0f / 448.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 448.0f), 1e-12f);
        const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
        uint8_t* kc8 = reinterpret_cast<uint8_t*>(kc) + row;
        uint8_t* vc8 = reinterpret_cast<uint8_t*>(vc) + row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kc8[lane + 32 * i] = (uint8_t)(ika_f32x2_to_e4m3x2(k[i] * kinv, 0.f) & 0xFFu);
            vc8[lane + 32 * i] = (uint8_t)(ika_f32x2_to_e4m3x2(v[i] * vinv, 0.f) & 0xFFu);
        }
        if (lane == 0) {
            ks[(size_t)slot * nkv + h] = ksc;
            vs[(size_t)slot * nkv + h] = vsc;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Generic block Q/K/V head norm + RoPE for DFlash2 (arbitrary nh, nkv, hd=128, B <= 16).
//    y: [B][ldy] = [q (nh*128) | k (nkv*128) | v (nkv*128)].
//    grid (B, 1, 1), block 256 (8 warps).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink_df2_qk_rope(
        const float* __restrict__ y, int ldy, int nh, int nkv,
        const float* __restrict__ qn, const float* __restrict__ kn,
        float* __restrict__ qf, uint16_t* __restrict__ bk, uint16_t* __restrict__ bv,
        int p0, float eps, float theta) {
    INK2_PDL_ENTRY();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = p0 + r;
    const float* yr = y + (size_t)r * ldy;
    for (int h = w; h < nh; h += 8) {
        float q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ika_b2f(ika_f2b(yr[h * 128 + lane + 32 * i]));
        ink6_head_norm_rope(q, qn, eps, pos, theta, true);
        #pragma unroll
        for (int i = 0; i < 4; ++i) qf[((size_t)r * nh + h) * 128 + lane + 32 * i] = ika_b2f(ika_f2b(q[i]));
    }
    const int ko = nh * 128, vo = (nh + nkv) * 128;
    for (int h = w; h < nkv; h += 8) {
        float k[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = ika_b2f(ika_f2b(yr[ko + h * 128 + lane + 32 * i]));
        ink6_head_norm_rope(k, kn, eps, pos, theta, true);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bk[((size_t)r * nkv + h) * 128 + lane + 32 * i] = ika_f2b(k[i]);
            bv[((size_t)r * nkv + h) * 128 + lane + 32 * i] = ika_f2b(yr[vo + h * 128 + lane + 32 * i]);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Non-causal block attention over fixed 2048-position ring + B block rows (B <= 16).
//    Supports any nh (multiple of nkv) with 1 CTA per (kv head, q-subtile of up to 4 Q heads, split).
//    grid (nh_groups, S splits, 1) where nh_groups = nkv * ceil(gqa / 4), block 256 (8 warps).
//    Warps handle block rows r = w (and w + 8 when B > 8).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink_df2_attn_ring(
        const float* __restrict__ qf, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
        const float* __restrict__ ks, const float* __restrict__ vs,
        unsigned ring_mask, const uint16_t* __restrict__ bk, const uint16_t* __restrict__ bv,
        int nh, int nkv, int B, int lo, int P, int per,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    INK2_PDL_ENTRY();
    __shared__ __align__(16) uint16_t sk[32][128];
    __shared__ __align__(16) uint16_t sv[32][128];
    const int gqa = nh / nkv;
    const int q_chunks = (gqa + 3) >> 2;
    const int kvh = blockIdx.x / q_chunks;
    const int qc = blockIdx.x % q_chunks;
    const int h0 = kvh * gqa + qc * 4;
    const int nqh = min(4, kvh * gqa + gqa - h0);
    const int s = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nctx = P - lo, ntot = nctx + B;
    const int t0 = s * per, t1 = min(ntot, t0 + per);
    const float sc = 0.08838834764831845f * 1.4426950408889634f;
    const int npass = (B > 8) ? 2 : 1;

    float q[2][4][4];
    float m[2][4], lsum[2][4], acc[2][4][4];
    #pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
        const int row = ps * 8 + w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[ps][j] = -INFINITY; lsum[ps][j] = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[ps][j][i] = 0.f;
                q[ps][j][i] = (row < B && j < nqh) ? qf[((size_t)row * nh + (h0 + j)) * 128 + lane * 4 + i] * sc : 0.f;
            }
        }
    }

    for (int tb = t0; tb < t1; tb += 32) {
        const int nk = min(32, t1 - tb);
        __syncthreads();
        for (int e = threadIdx.x; e < 32 * 16; e += 256) {
            const int kk = e >> 4, ch = e & 15;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < nk) {
                const int t = tb + kk;
                if (t < nctx) {
                    const unsigned slot = (unsigned)(lo + t) & ring_mask;
                    const size_t row = ((size_t)slot * nkv + kvh) * 128;
                    if (ks == nullptr) {
                        kv = *reinterpret_cast<const uint4*>(kc + row + ch * 8);
                        vv = *reinterpret_cast<const uint4*>(vc + row + ch * 8);
                    } else {
                        const uint2 kq = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + row + ch * 8);
                        const uint2 vq = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + row + ch * 8);
                        const float ksc = ks[(size_t)slot * nkv + kvh], vsc = vs[(size_t)slot * nkv + kvh];
                        auto dq4 = [](uint32_t q4, float scf) -> uint2 {
                            const uint32_t hh0 = ika_e4m3x2_to_f16x2((uint16_t)(q4 & 0xFFFFu));
                            const uint32_t hh1 = ika_e4m3x2_to_f16x2((uint16_t)(q4 >> 16));
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hh0));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hh1));
                            return make_uint2((uint32_t)ika_f2b(f0.x * scf) | ((uint32_t)ika_f2b(f0.y * scf) << 16),
                                              (uint32_t)ika_f2b(f1.x * scf) | ((uint32_t)ika_f2b(f1.y * scf) << 16));
                        };
                        const uint2 ka = dq4(kq.x, ksc), kb_ = dq4(kq.y, ksc);
                        const uint2 va = dq4(vq.x, vsc), vb = dq4(vq.y, vsc);
                        kv = make_uint4(ka.x, ka.y, kb_.x, kb_.y);
                        vv = make_uint4(va.x, va.y, vb.x, vb.y);
                    }
                } else {
                    const size_t row = ((size_t)(t - nctx) * nkv + kvh) * 128;
                    kv = *reinterpret_cast<const uint4*>(bk + row + ch * 8);
                    vv = *reinterpret_cast<const uint4*>(bv + row + ch * 8);
                }
            }
            *reinterpret_cast<uint4*>(&sk[kk][ch * 8]) = kv;
            *reinterpret_cast<uint4*>(&sv[kk][ch * 8]) = vv;
        }
        __syncthreads();
        for (int ps = 0; ps < npass; ++ps) {
            const int row = ps * 8 + w;
            if (row >= B) continue;
            float d[4][32];
            #pragma unroll
            for (int kk = 0; kk < 32; ++kk) {
                const uint2 kr = *reinterpret_cast<const uint2*>(&sk[kk][lane * 4]);
                const float k0 = ika_b2f(kr.x & 0xffff), k1 = ika_b2f(kr.x >> 16), k2 = ika_b2f(kr.y & 0xffff), k3 = ika_b2f(kr.y >> 16);
                #pragma unroll
                for (int j = 0; j < 4; ++j) d[j][kk] = fmaf(q[ps][j][0], k0, fmaf(q[ps][j][1], k1, fmaf(q[ps][j][2], k2, q[ps][j][3] * k3)));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int o = 16; o >= 1; o >>= 1) {
                    const bool up = (lane & o) != 0;
                    #pragma unroll
                    for (int kk = 0; kk < o; ++kk) {
                        const float send = up ? d[j][kk] : d[j][kk + o];
                        const float keep = up ? d[j][kk + o] : d[j][kk];
                        d[j][kk] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                    }
                }
            }
            float p_lane[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv_ = lane < nk ? d[j][0] : -INFINITY;
                const float mt = ika_wmax(sv_);
                const float mn = fmaxf(m[ps][j], mt);
                const float p = lane < nk ? exp2f(sv_ - mn) : 0.f;
                const float corr = exp2f(m[ps][j] - mn);
                lsum[ps][j] = lsum[ps][j] * corr + ika_wsum(p);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[ps][j][i] *= corr;
                m[ps][j] = mn;
                p_lane[j] = p;
            }
            for (int kk = 0; kk < nk; ++kk) {
                const uint2 vr = *reinterpret_cast<const uint2*>(&sv[kk][lane * 4]);
                const float v0 = ika_b2f(vr.x & 0xffff), v1 = ika_b2f(vr.x >> 16), v2 = ika_b2f(vr.y & 0xffff), v3 = ika_b2f(vr.y >> 16);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p = __shfl_sync(0xffffffffu, p_lane[j], kk);
                    acc[ps][j][0] = fmaf(p, v0, acc[ps][j][0]); acc[ps][j][1] = fmaf(p, v1, acc[ps][j][1]);
                    acc[ps][j][2] = fmaf(p, v2, acc[ps][j][2]); acc[ps][j][3] = fmaf(p, v3, acc[ps][j][3]);
                }
            }
        }
    }
    for (int ps = 0; ps < npass; ++ps) {
        const int row = ps * 8 + w;
        if (row >= B) continue;
        for (int j = 0; j < nqh; ++j) {
            const int h = h0 + j;
            const size_t qi = ((size_t)s * B + row) * nh + h;
            if (lane == 0) { pm[qi] = m[ps][j]; pl[qi] = lsum[ps][j]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) pacc[qi * 128 + lane * 4 + i] = acc[ps][j][i];
        }
    }
}

// Merge S splits -> out bf16 [B][nh * 128]. grid (nh, B, 1), block 128.
extern "C" __global__ __launch_bounds__(128) void ink_df2_attn_comb(
        const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
        int nh, int B, int S, uint16_t* __restrict__ out) {
    INK2_PDL_ENTRY();
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pm[((size_t)s * B + r) * nh + h]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const size_t qi = ((size_t)s * B + r) * nh + h;
        const float mm = pm[qi];
        if (mm == -INFINITY) continue;
        const float c = exp2f(mm - M);
        L = fmaf(pl[qi], c, L);
        a = fmaf(pacc[qi * 128 + d], c, a);
    }
    out[((size_t)r * nh + h) * 128 + d] = ika_f2b(a / L);
}

// -----------------------------------------------------------------------------
// 5. Deterministic per-position top-16 candidate extractor (logit desc, id asc).
//    logits: [L][ldo] fp32 (local vocab shard of length N, global offset voff).
//    Outputs per row: top_val[L][16], top_id[L][16]. grid (L, 1, 1), block 256.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink_df2_top16(
        const float* __restrict__ logits, int ldo, int N, int voff,
        float* __restrict__ top_val, int* __restrict__ top_id) {
    INK2_PDL_ENTRY();
    const int row = blockIdx.x;
    const float* xr = logits + (size_t)row * ldo;
    __shared__ float sv[256];
    __shared__ int si[256];
    float bv[16];
    int bi[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { bv[k] = -INFINITY; bi[k] = 0x7fffffff; }
    for (int i = threadIdx.x; i < N; i += 256) {
        const float v = xr[i];
        const int id = voff + i;
        if (v > bv[15] || (v == bv[15] && id < bi[15])) {
            int pos = 15;
            while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && id < bi[pos - 1]))) {
                bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v; bi[pos] = id;
        }
    }
    // Iteratively extract global top-16 across the 256 threads in O(16 * log2(256))
    int cur = 0;
    for (int k = 0; k < 16; ++k) {
        sv[threadIdx.x] = (cur < 16) ? bv[cur] : -INFINITY;
        si[threadIdx.x] = (cur < 16) ? bi[cur] : 0x7fffffff;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                const float x = sv[threadIdx.x], y = sv[threadIdx.x + s];
                const int ix = si[threadIdx.x], iy = si[threadIdx.x + s];
                if (y > x || (y == x && iy < ix)) { sv[threadIdx.x] = y; si[threadIdx.x] = iy; }
            }
            __syncthreads();
        }
        const int win_id = si[0];
        if (threadIdx.x == 0) {
            top_val[(size_t)row * 16 + k] = sv[0];
            top_id[(size_t)row * 16 + k] = win_id;
        }
        if (cur < 16 && bi[cur] == win_id) ++cur;
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 6. Low-rank bilinear GPU candidate selector walk (DFlash2).
//    For j = 0..L-1: score[c] = unary[j][c] + dot(hp[j] + pred_cb[prev_tok], succ_cb[cand_id[j][c]]),
//    picks greedy or temperature-sampled token, emits calibrated acceptance chance conf[j] = softmax_max(score).
//    grid (1, 1, 1), block 256 (16 warps? No: 8 warps = 256 threads, each warp handles 2 candidates).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void ink_df2_sel_walk(
        const int* __restrict__ cand_id, const float* __restrict__ unary,
        const float* __restrict__ hp, const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
        int anchor, int L, int rank, float inv_t, unsigned long long seed,
        int* __restrict__ out_toks, float* __restrict__ out_conf) {
    INK2_PDL_ENTRY();
    __shared__ float s_sc[16];
    __shared__ int s_prev;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        out_toks[0] = anchor;
        s_prev = anchor;
    }
    __syncthreads();
    for (int j = 0; j < L; ++j) {
        const int prev = s_prev;
        const uint16_t* pr = pred_cb + (size_t)prev * rank;
        const float* hpr = hp + (size_t)j * rank;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = warp * 2 + u;
            const int cid = cand_id[(size_t)j * 16 + c];
            const uint16_t* sr = succ_cb + (size_t)cid * rank;
            float dot = 0.f;
            for (int r = lane; r < rank; r += 32) {
                dot = fmaf(hpr[r] + ika_b2f(pr[r]), ika_b2f(sr[r]), dot);
            }
            dot = ika_wsum(dot);
            if (lane == 0) s_sc[c] = unary[(size_t)j * 16 + c] + dot;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const float it = inv_t > 0.f ? inv_t : 1.0f;
            float mx = -INFINITY;
            int best_c = 0;
            for (int c = 0; c < 16; ++c) {
                if (s_sc[c] > mx || (s_sc[c] == mx && cand_id[(size_t)j * 16 + c] < cand_id[(size_t)j * 16 + best_c])) {
                    mx = s_sc[c]; best_c = c;
                }
            }
            float sum = 0.f;
            for (int c = 0; c < 16; ++c) sum += __expf((s_sc[c] - mx) * it);
            const float top_p = 1.0f / fmaxf(sum, 1.0f);
            int pick_c = best_c;
            if (inv_t > 0.f) {
                const double u = ink6_u01(seed, (unsigned long long)j);
                double acc = 0.0;
                for (int c = 0; c < 16; ++c) {
                    acc += (double)__expf((s_sc[c] - mx) * it) / (double)sum;
                    if (u < acc) { pick_c = c; break; }
                }
            }
            const int tok = cand_id[(size_t)j * 16 + pick_c];
            out_toks[j + 1] = tok;
            out_conf[j] = top_p;
            s_prev = tok;
        }
        __syncthreads();
    }
}
