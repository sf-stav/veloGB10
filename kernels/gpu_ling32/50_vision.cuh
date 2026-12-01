// gpu_ling32/50_vision.cuh: Ling-3.2 vision projector (`linear_proj`: Linear(4608->2560) + GELU + Linear(2560->2560))
// and image embedding splice into the text token stream.

__device__ __forceinline__ float l32_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// Add bias + exact GELU in-place on [N, D] f32.
extern "C" __global__ void ling32_vis_bias_gelu(
        float* __restrict__ x, const float* __restrict__ bias, int N, int D) {
    LING32_PDL_ENTRY();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D || t >= N) return;
    const size_t idx = (size_t)t * D + d;
    x[idx] = l32_gelu_exact(x[idx] + bias[d]);
}

// Add bias and convert [N, D] f32 -> BF16.
extern "C" __global__ void ling32_vis_bias_bf16(
        const float* __restrict__ x, const float* __restrict__ bias,
        __nv_bfloat16* __restrict__ out, int N, int D) {
    LING32_PDL_ENTRY();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D || t >= N) return;
    const size_t idx = (size_t)t * D + d;
    out[idx] = __float2bfloat16_rn(x[idx] + bias[d]);
}

// Splice `n_vis` BF16 vision embeddings [n_vis, D] into hidden_states [M, D] starting at row `row_start`.
extern "C" __global__ void ling32_vis_splice(
        __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ vis_emb,
        int row_start, int n_vis, int D) {
    LING32_PDL_ENTRY();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (d >= D || i >= n_vis) return;
    hidden[(size_t)(row_start + i) * D + d] = vis_emb[(size_t)i * D + d];
}
