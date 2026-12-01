// gpu_inkling2/40_msggate.cuh — MessageGate (K1). Section of gpu_inkling2.cu.
//
// MessageGate(h, m) = (1 - tanh(F z)) * h + tanh(G z) * m,  z = down(cat(rms(h), rms(m)))  (rank 64)
//   1. ink_rms2_cat_bf16: cat(rms(h), rms(m)) as bf16 [M][2D] (D9: the bf16 reference feeds `down` a bf16
//      cast of the concat; rms eps = config eps).
//   2. ink_proj_dec / ink_proj_wide (05): z = down . cat, fp32 [M][64] (down stored B32); at decode as nzs
//      cross-CTA k-slices (partials at z + s * zsl, summed in ascending slice order here: 4 tiles alone would
//      leave the 590 KB weight on 4 CTAs).
//   3. ink_msggate_out: forget / gain in fp32 (D9: F, G are in the fp32 keep-list) from the stored bf16
//      weights [D][64], then the gate. grid (D / 256, ceil(M / 16)), block 256: one channel per thread, up
//      to 16 rows per CTA; z rows staged in shared memory. Each output sums r = 0..63 in order (fixed).

// grid (M), block 256. Vectorized float4 loads + uint2 bf16x4 stores (D % 4 == 0).
extern "C" __global__ __launch_bounds__(256) void ink_rms2_cat_bf16(const float* __restrict__ h, const float* __restrict__ m,
        uint16_t* __restrict__ out, int D, float eps) {
    INK2_PDL_ENTRY();
    __shared__ float red[8 * 2];
    const int t = blockIdx.x;
    const int D4 = D >> 2;
    const float4* hr = reinterpret_cast<const float4*>(h + (size_t)t * D);
    const float4* mr = reinterpret_cast<const float4*>(m + (size_t)t * D);
    float ss[2] = {0.f, 0.f};
    for (int c4 = threadIdx.x; c4 < D4; c4 += 256) {
        const float4 a = hr[c4], b = mr[c4];
        ss[0] = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss[0]))));
        ss[1] = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss[1]))));
    }
    ika_bsum<2, 8>(ss, red);
    const float ra = rsqrtf(ss[0] / (float)D + eps), rb = rsqrtf(ss[1] / (float)D + eps);
    uint2* oa = reinterpret_cast<uint2*>(out + (size_t)t * 2 * D);
    uint2* ob = reinterpret_cast<uint2*>(out + (size_t)t * 2 * D + D);
    for (int c4 = threadIdx.x; c4 < D4; c4 += 256) {
        const float4 a = hr[c4], b = mr[c4];
        oa[c4] = make_uint2((uint32_t)ika_f2b(a.x * ra) | ((uint32_t)ika_f2b(a.y * ra) << 16),
                            (uint32_t)ika_f2b(a.z * ra) | ((uint32_t)ika_f2b(a.w * ra) << 16));
        ob[c4] = make_uint2((uint32_t)ika_f2b(b.x * rb) | ((uint32_t)ika_f2b(b.y * rb) << 16),
                            (uint32_t)ika_f2b(b.z * rb) | ((uint32_t)ika_f2b(b.w * rb) << 16));
    }
}

// S4: rows-per-CTA template. MT = 16 is the K1 kernel (block 256); MT = 1 / 4 serve decode steps of <= 4 rows with
// 64-channel CTAs (36 instead of 9) and only the live rows' FMAs. A row's arithmetic is the same for every MT (its z
// is summed over the slices in ascending order, its f / g chains run r = 0..63), so the outputs are bit-identical.
template <int MT>
__device__ __forceinline__ void ika_msggate_out(const float* __restrict__ z,
        const uint16_t* __restrict__ wf, const uint16_t* __restrict__ wg,
        const float* __restrict__ h, const float* __restrict__ m, float* __restrict__ out, int D, int M, int nzs, int zsl) {
    __shared__ float sz[MT][64];
    const int t0 = blockIdx.y * MT, mt = min(MT, M - t0);
    for (int i = threadIdx.x; i < MT * 64; i += blockDim.x) {
        const int r = i >> 6;
        float acc = 0.f;
        for (int sl = 0; sl < nzs; ++sl) acc += r < mt ? z[(size_t)sl * zsl + (size_t)(t0 + r) * 64 + (i & 63)] : 0.f;  // fixed order
        sz[r][i & 63] = acc;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float f[MT], g[MT];
    #pragma unroll
    for (int r = 0; r < MT; ++r) { f[r] = 0.f; g[r] = 0.f; }
    const uint4* pf = reinterpret_cast<const uint4*>(wf + (size_t)c * 64);
    const uint4* pg = reinterpret_cast<const uint4*>(wg + (size_t)c * 64);
    // 2-way pipelined streaming loads (ika_ldw4) keeping exact r = 0..63 FMA order
    uint4 a_cur = ika_ldw4(pf), b_cur = ika_ldw4(pg);
    #pragma unroll 4
    for (int q = 0; q < 8; ++q) {
        const uint4 a_nxt = (q + 1 < 8) ? ika_ldw4(pf + q + 1) : make_uint4(0, 0, 0, 0);
        const uint4 b_nxt = (q + 1 < 8) ? ika_ldw4(pg + q + 1) : make_uint4(0, 0, 0, 0);
        const uint32_t aw[4] = {a_cur.x, a_cur.y, a_cur.z, a_cur.w}, bw[4] = {b_cur.x, b_cur.y, b_cur.z, b_cur.w};
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float wfv = ika_b2f((uint16_t)(aw[e >> 1] >> (16 * (e & 1))));
            const float wgv = ika_b2f((uint16_t)(bw[e >> 1] >> (16 * (e & 1))));
            const int r = q * 8 + e;
            #pragma unroll
            for (int row = 0; row < MT; ++row) {
                f[row] = fmaf(sz[row][r], wfv, f[row]);
                g[row] = fmaf(sz[row][r], wgv, g[row]);
            }
        }
        a_cur = a_nxt;
        b_cur = b_nxt;
    }
    #pragma unroll
    for (int row = 0; row < MT; ++row) {
        if (row >= mt) break;
        const size_t i = (size_t)(t0 + row) * D + c;
        out[i] = (1.0f - tanhf(f[row])) * h[i] + tanhf(g[row]) * m[i];
    }
}
#define INK_MSGGATE_OUT(NAME, MT)                                                                                  \
extern "C" __global__ __launch_bounds__(256) void NAME(const float* __restrict__ z,                                \
        const uint16_t* __restrict__ wf, const uint16_t* __restrict__ wg,                                           \
        const float* __restrict__ h, const float* __restrict__ m, float* __restrict__ out, int D, int M, int nzs, int zsl) { INK2_PDL_ENTRY(); \
    ika_msggate_out<MT>(z, wf, wg, h, m, out, D, M, nzs, zsl);                                                      \
}
INK_MSGGATE_OUT(ink_msggate_out, 16)
INK_MSGGATE_OUT(ink_msggate_out_m1, 1)
INK_MSGGATE_OUT(ink_msggate_out_m4, 4)
INK_MSGGATE_OUT(ink_msggate_out_m8, 8)

// S7: the three attention-input MessageGates of a loop layer (q / k / v streams) in ONE launch per stage: grid.z =
// the gate (0..2), each z running exactly the single-gate body on its own pointers (bit-identical outputs; 3x fewer
// launches of these latency-bound kernels at decode / verify widths).
struct InkMsg3 {
    const float* h[3]; const float* m[3]; uint16_t* cat[3];      // rms2cat
    const uint16_t* down[3]; float* z[3];                        // down GEMV (cross-CTA k-slices)
    const uint16_t* wf[3]; const uint16_t* wg[3]; float* out[3]; // gate epilogue
};
extern "C" __global__ __launch_bounds__(256) void ink_rms2_cat_bf16_x3(const InkMsg3 p, int D, float eps) {
    INK2_PDL_ENTRY();
    const int z = blockIdx.z;
    __shared__ float red[8 * 2];
    const int t = blockIdx.x;
    const int D4 = D >> 2;
    const float4* hr = reinterpret_cast<const float4*>(p.h[z] + (size_t)t * D);
    const float4* mr = reinterpret_cast<const float4*>(p.m[z] + (size_t)t * D);
    float ss[2] = {0.f, 0.f};
    for (int c4 = threadIdx.x; c4 < D4; c4 += 256) {
        const float4 a = hr[c4], b = mr[c4];
        ss[0] = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss[0]))));
        ss[1] = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss[1]))));
    }
    ika_bsum<2, 8>(ss, red);
    const float ra = rsqrtf(ss[0] / (float)D + eps), rb = rsqrtf(ss[1] / (float)D + eps);
    uint2* oa = reinterpret_cast<uint2*>(p.cat[z] + (size_t)t * 2 * D);
    uint2* ob = reinterpret_cast<uint2*>(p.cat[z] + (size_t)t * 2 * D + D);
    for (int c4 = threadIdx.x; c4 < D4; c4 += 256) {
        const float4 a = hr[c4], b = mr[c4];
        oa[c4] = make_uint2((uint32_t)ika_f2b(a.x * ra) | ((uint32_t)ika_f2b(a.y * ra) << 16),
                            (uint32_t)ika_f2b(a.z * ra) | ((uint32_t)ika_f2b(a.w * ra) << 16));
        ob[c4] = make_uint2((uint32_t)ika_f2b(b.x * rb) | ((uint32_t)ika_f2b(b.y * rb) << 16),
                            (uint32_t)ika_f2b(b.z * rb) | ((uint32_t)ika_f2b(b.w * rb) << 16));
    }
}
extern "C" __global__ __launch_bounds__(256) void ink_msg_down_x3(const InkMsg3 p, int M, int K, int ntiles, int ysl) {
    INK2_PDL_ENTRY();
    const int z = blockIdx.z;
    const uint16_t* X = p.cat[z];
    if (M <= 16) ink_proj_dec_body<8>(p.down[z], X, X, X, 1 << 30, 1 << 30, p.z[z], 64, M, K, ntiles, ysl);
    else ink_proj_dec3_body<8>(p.down[z], X, X, X, 1 << 30, 1 << 30, p.z[z], 64, M, K, ntiles, ysl);
}
#define INK_MSGGATE_OUT_X3(NAME, MT)                                                                               \
extern "C" __global__ __launch_bounds__(256) void NAME(const InkMsg3 p, int D, int M, int nzs, int zsl) {          \
    INK2_PDL_ENTRY();                                                                                              \
    const int z = blockIdx.z;                                                                                      \
    ika_msggate_out<MT>(p.z[z], p.wf[z], p.wg[z], p.h[z], p.m[z], p.out[z], D, M, nzs, zsl);                       \
}
INK_MSGGATE_OUT_X3(ink_msggate_out_x3, 16)
INK_MSGGATE_OUT_X3(ink_msggate_out_m1_x3, 1)
INK_MSGGATE_OUT_X3(ink_msggate_out_m4_x3, 4)
INK_MSGGATE_OUT_X3(ink_msggate_out_m8_x3, 8)
