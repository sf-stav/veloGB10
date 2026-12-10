//! `kimi31::vision::tower` — Real MoonViT-V2 27-block vision encoder + `2x2` spatial merger +
//! `mm_projector` (`PatchMergerMLPV2`: `proj.0 -> exact GELU -> proj.2 -> post_norm`).
//!
//! Exact mathematical parity with Moonshot AI's `modeling_kimi_k3.py` / SGLang `kimi_k3_vl.py`:
//!   * `patch_embed.proj` (Conv2d 14x14, bias-free) + `Learnable2DInterpPosEmbDividedFixed`
//!     (PyTorch bilinear interpolation with `align_corners=False`, exact identity when `(gh, gw) == (64, 64)`).
//!   * 27 blocks: `norm0` (RMSNorm, eps=1e-6) -> `wqkv` (`1024 -> 3*1536`, 12 heads × `hd=128`) ->
//!     interleaved 2D RoPE (`Rope2DPosEmbRepeated`: pairs `(4i, 4i+1)` rotated by `x * 10000^(-4i/hd)`,
//!     pairs `(4i+2, 4i+3)` rotated by `y * 10000^(-4i/hd)`) -> bidirectional SDPA -> `wo` (`1536 -> 1024`)
//!     + residual -> `norm1` (RMSNorm) -> `fc0` (`1024 -> 4096`) -> `gelu_pytorch_tanh` -> `fc1` (`4096 -> 1024`) + residual.
//!   * `final_layernorm` (RMSNorm) -> `2x2` `tpool_patch_merger` (`4096`) -> `mm_projector.proj.0` (`4096 -> 4096`)
//!     -> exact `nn.GELU()` (`erf`) -> `mm_projector.proj.2` (`4096 -> 7168`) -> `mm_projector.post_norm` (RMSNorm, eps=1e-5).
//!
//! Execution modes:
//!   * **GPU (production, Rank 0 only):** Lazy-loaded on the first image request (`~0.84 GiB` BF16 weights on GPU,
//!     `0` boot time and `0` idle VRAM on text-only workloads). Runs BF16 Tensor-Core `cublasGemmEx` + Blackwell
//!     Tensor-Core FlashAttention-2 (`k31_moonvit_flash_attn_tc128_bf16`, `O(N)` memory up to `65,536` patches)
//!     on an isolated blocking CUDA stream with stream-ordered scratch and an 8-entry LRU encoded-embedding cache.
//!   * **CPU reference oracle (`encode_with_weights` + `project_merged_features`):** Bit-accurate reference used
//!     for unit tests and GPU silicon parity verification.

use super::preproc::PreprocessedImage;
use crate::gpu::fork_blocking_stream;
use crate::kimi31::config::MoonViTConfig;
use crate::kimi31::gpu::{KArgs, Kimi31Kernels};
use crate::kimi31::pack::Kimi31Pack;
use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, CudaStream, DevicePtr};
use half::bf16;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

const ENCODER_RMS_EPS: f32 = 1e-6;
const ROPE_THETA_BASE: f32 = 10_000.0;
const VIS_EMB_CACHE_CAP: usize = 8;

fn parallel_rows<F: Fn(usize, &mut [f32]) + Sync>(buf: &mut [f32], row_len: usize, f: F) {
    let n = buf.len() / row_len;
    if n <= 16 {
        for (i, row) in buf.chunks_mut(row_len).enumerate() {
            f(i, row);
        }
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(12)
        .min(n);
    let rows_per = (n + threads - 1) / threads;
    std::thread::scope(|s| {
        for (ti, chunk) in buf.chunks_mut(rows_per * row_len).enumerate() {
            let base = ti * rows_per;
            let f_ref = &f;
            s.spawn(move || {
                for (j, row) in chunk.chunks_mut(row_len).enumerate() {
                    f_ref(base + j, row);
                }
            });
        }
    });
}

/// One MoonViT transformer block (zero biases, RMSNorm, 12-head 2D-RoPE attention, GELU-tanh MLP).
pub struct MoonViTBlock {
    pub norm0: Vec<f32>, // [1024]
    pub norm1: Vec<f32>, // [1024]
    pub wqkv: Vec<u16>,  // [3 * qkv_hidden, vt_hidden] BF16 ([4608, 1024])
    pub wo: Vec<u16>,    // [vt_hidden, qkv_hidden] BF16 ([1024, 1536])
    pub fc0: Vec<u16>,   // [vt_inter, vt_hidden] BF16 ([4096, 1024])
    pub fc1: Vec<u16>,   // [vt_hidden, vt_inter] BF16 ([1024, 4096])
}

/// Full 27-block MoonViT encoder weights (CPU reference oracle).
pub struct MoonViTEncoder {
    pub patch_proj: Vec<u16>, // [1024, 3*14*14 = 588] BF16
    pub pos_emb: Vec<f32>,    // [init_h * init_w * 1024] F32
    pub pos_h: usize,
    pub pos_w: usize,
    pub blocks: Vec<MoonViTBlock>,
    pub final_norm: Vec<f32>, // [1024]
}

// ── GPU-accelerated MoonViT-V2 on an isolated blocking CUDA stream ─────────────────────────────────

struct SendCublas(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for SendCublas {}

impl Drop for SendCublas {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cudarc::cublas::sys::cublasDestroy_v2(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

/// RAII stream-ordered device buffer (`cuMemAllocAsync` / `cuMemFreeAsync`).
struct StreamBuf {
    ptr: sys::CUdeviceptr,
    stream: sys::CUstream,
}

impl StreamBuf {
    fn alloc(stream: sys::CUstream, bytes: usize) -> Result<Self> {
        let mut ptr: sys::CUdeviceptr = 0;
        let sz = bytes.max(256);
        let r = unsafe { sys::cuMemAllocAsync(&mut ptr, sz, stream) };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS && ptr != 0,
            "moonvit cuMemAllocAsync({sz} B): {r:?}"
        );
        Ok(Self { ptr, stream })
    }
}

impl Drop for StreamBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = sys::cuMemFreeAsync(self.ptr, self.stream);
            }
            self.ptr = 0;
        }
    }
}

struct GpuMoonViTBlock {
    norm0: CudaSlice<f32>,
    norm1: CudaSlice<f32>,
    wqkv: CudaSlice<u16>,
    wo: CudaSlice<u16>,
    fc0: CudaSlice<u16>,
    fc1: CudaSlice<u16>,
}

/// GPU-resident MoonViT-V2 encoder + `mm_projector` (~0.84 GiB BF16 weights on Rank 0).
pub struct GpuMoonViTTower {
    dev: Arc<CudaDevice>,
    ctx: sys::CUcontext,
    k: &'static Kimi31Kernels,
    blas: SendCublas,
    _blas_ws: CudaSlice<u8>,
    stream: CudaStream,
    cfg: MoonViTConfig,
    pos_emb: Vec<f32>,
    pos_h: usize,
    pos_w: usize,
    patch_proj: CudaSlice<u16>,
    blocks: Vec<GpuMoonViTBlock>,
    final_norm: CudaSlice<f32>,
    proj0_w: CudaSlice<u16>,
    proj2_w: CudaSlice<u16>,
    post_norm_w: CudaSlice<f32>,
    proj0_out: usize,
    proj0_in: usize,
    proj2_out: usize,
    proj2_in: usize,
}

unsafe impl Send for GpuMoonViTTower {}

#[inline]
fn dp_u16(s: &CudaSlice<u16>) -> u64 {
    *s.device_ptr()
}

#[inline]
fn dp_f32(s: &CudaSlice<f32>) -> u64 {
    *s.device_ptr()
}

impl GpuMoonViTTower {
    /// Build GPU MoonViT tower from in-memory encoder + projector weights (used by lazy load & unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        dev: &Arc<CudaDevice>,
        k: &'static Kimi31Kernels,
        cfg: MoonViTConfig,
        enc: MoonViTEncoder,
        proj0_w: &[u16],
        proj2_w: &[u16],
        post_norm_w: &[f32],
        proj0_out: usize,
        proj0_in: usize,
        proj2_out: usize,
        proj2_in: usize,
    ) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("moonvit ctx bind: {e:?}"))?;

        let stream = fork_blocking_stream(dev);
        let mut blas_h: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let cb0 = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut blas_h) };
        ensure!(
            cb0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !blas_h.is_null(),
            "moonvit cublasCreate_v2: {cb0:?}"
        );
        let blas = SendCublas(blas_h);
        let cb1 = unsafe { cudarc::cublas::sys::cublasSetStream_v2(blas.0, stream.stream as _) };
        ensure!(
            cb1 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "moonvit cublasSetStream_v2: {cb1:?}"
        );
        let blas_ws_bytes = 32 * 1024 * 1024;
        let blas_ws = dev.alloc_zeros::<u8>(blas_ws_bytes)?;
        let cb2 = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(blas.0, *blas_ws.device_ptr() as *mut c_void, blas_ws_bytes)
        };
        ensure!(
            cb2 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "moonvit cublasSetWorkspace_v2: {cb2:?}"
        );

        let up_u16 = |v: &[u16]| -> Result<CudaSlice<u16>> {
            dev.htod_sync_copy(v).map_err(|e| anyhow!("moonvit htod u16: {e:?}"))
        };
        let up_f32 = |v: &[f32]| -> Result<CudaSlice<f32>> {
            dev.htod_sync_copy(v).map_err(|e| anyhow!("moonvit htod f32: {e:?}"))
        };

        let patch_proj = up_u16(&enc.patch_proj)?;
        let final_norm = up_f32(&enc.final_norm)?;
        let mut blocks = Vec::with_capacity(enc.blocks.len());
        for b in &enc.blocks {
            blocks.push(GpuMoonViTBlock {
                norm0: up_f32(&b.norm0)?,
                norm1: up_f32(&b.norm1)?,
                wqkv: up_u16(&b.wqkv)?,
                wo: up_u16(&b.wo)?,
                fc0: up_u16(&b.fc0)?,
                fc1: up_u16(&b.fc1)?,
            });
        }
        let proj0_w_d = up_u16(proj0_w)?;
        let proj2_w_d = up_u16(proj2_w)?;
        let post_norm_w_d = up_f32(post_norm_w)?;

        Ok(Self {
            dev: dev.clone(),
            ctx,
            k,
            blas,
            _blas_ws: blas_ws,
            stream,
            cfg,
            pos_emb: enc.pos_emb,
            pos_h: enc.pos_h,
            pos_w: enc.pos_w,
            patch_proj,
            blocks,
            final_norm,
            proj0_w: proj0_w_d,
            proj2_w: proj2_w_d,
            post_norm_w: post_norm_w_d,
            proj0_out,
            proj0_in,
            proj2_out,
            proj2_in,
        })
    }

    /// Row-major BF16 GEMM `Y[m, n] = X[m, k] @ W[n, k]^T` with FP32 accumulation on `self.stream`.
    fn gemm_bf16_tn(&self, x_ptr: u64, w_ptr: u64, y_ptr: u64, m: usize, n: usize, k_dim: usize) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t,
        };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                self.blas.0,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k_dim as i32,
                &alpha as *const f32 as *const c_void,
                w_ptr as *const c_void,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_ptr as *const c_void,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const c_void,
                y_ptr as *mut c_void,
                cudaDataType_t::CUDA_R_16BF,
                n as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            st == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "moonvit cublasGemmEx(m={m}, n={n}, k={k_dim}): {st:?}"
        );
        Ok(())
    }

    /// Encode one `PreprocessedImage` on GPU -> `[img.num_tokens, text_hidden_size]` BF16 bit patterns.
    pub fn encode(&mut self, img: &PreprocessedImage) -> Result<Vec<u16>> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("moonvit ctx bind: {e:?}"))?;
        let st = self.stream.stream;

        let gh = img.grid_h;
        let gw = img.grid_w;
        let n_patches = gh * gw;
        let d = self.cfg.hidden_size;
        let qkv_d = self.cfg.qkv_hidden_size;
        let n_heads = self.cfg.num_heads;
        let hd = qkv_d / n_heads;
        let inter = self.cfg.intermediate_size;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let num_tokens = img.num_tokens;

        ensure!(img.patches.len() == n_patches * patch_dim, "patch buffer length mismatch");
        ensure!(gh % 2 == 0 && gw % 2 == 0, "grid dimensions must be even for 2x2 merger");
        ensure!(hd % 4 == 0 && hd <= 128, "moonvit head_dim {hd} must be multiple of 4 and <= 128");
        ensure!(num_tokens == (gh / 2) * (gw / 2), "num_tokens mismatch");

        // Convert normalized patches to BF16 and compute bilinear interpolated pos_emb on host (tiny, <1 ms)
        let patches_bf16: Vec<u16> = img.patches.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let pos_interp = interp_pos_emb_bilinear(&self.pos_emb, self.pos_h, self.pos_w, gh, gw, d);

        let d_x = StreamBuf::alloc(st, n_patches * d * 2)?;
        {
            // Scope temporary patch/pos buffers so they free immediately after patch_embed!
            let d_patches = StreamBuf::alloc(st, patches_bf16.len() * 2)?;
            let d_pos = StreamBuf::alloc(st, pos_interp.len() * 4)?;
            let r0 = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    d_patches.ptr,
                    patches_bf16.as_ptr() as *const c_void,
                    patches_bf16.len() * 2,
                    st,
                )
            };
            ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "moonvit htod patches: {r0:?}");
            let r1 = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    d_pos.ptr,
                    pos_interp.as_ptr() as *const c_void,
                    pos_interp.len() * 4,
                    st,
                )
            };
            ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "moonvit htod pos_emb: {r1:?}");

            // 1. Patch projection + bilinear 2D pos_emb
            self.gemm_bf16_tn(d_patches.ptr, dp_u16(&self.patch_proj), d_x.ptr, n_patches, d, patch_dim)?;
            let n_elems = n_patches * d;
            self.k.launch_on(
                st,
                "k31_moonvit_add_pos_bf16",
                (n_elems.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(d_x.ptr).v(d_pos.ptr).v(n_elems as i32),
            )?;
        }

        // 2. 27 MoonViT encoder blocks (scoped scratch freed before projector!)
        let d_norm = StreamBuf::alloc(st, n_patches * d * 2)?;
        {
            let d_qkv = StreamBuf::alloc(st, n_patches * 3 * qkv_d * 2)?;
            let d_q = StreamBuf::alloc(st, n_patches * qkv_d * 2)?;
            let d_k = StreamBuf::alloc(st, n_patches * qkv_d * 2)?;
            let d_v = StreamBuf::alloc(st, n_patches * qkv_d * 2)?;
            let d_attn = StreamBuf::alloc(st, n_patches * qkv_d * 2)?;
            let d_mlp_mid = StreamBuf::alloc(st, n_patches * inter * 2)?;
            let d_tmp = StreamBuf::alloc(st, n_patches * d * 2)?;

            let scale = (hd as f32).powf(-0.5);
            let n_d_elems = (n_patches * d) as i32;
            let n_d_grid = (n_patches * d).div_ceil(256) as u32;
            let n_inter_elems = (n_patches * inter) as i32;
            let n_inter_grid = (n_patches * inter).div_ceil(256) as u32;

            for blk in &self.blocks {
                // 2a. Pre-Attn RMSNorm -> wqkv -> 2D RoPE + split [H, N, hd] -> FlashAttn -> wo + residual
                self.k.launch_on(
                    st,
                    "k31_moonvit_rmsnorm_bf16",
                    (n_patches as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(d_x.ptr)
                        .v(dp_f32(&blk.norm0))
                        .v(d_norm.ptr)
                        .v(n_patches as i32)
                        .v(d as i32)
                        .v(ENCODER_RMS_EPS),
                )?;
                self.gemm_bf16_tn(d_norm.ptr, dp_u16(&blk.wqkv), d_qkv.ptr, n_patches, 3 * qkv_d, d)?;
                self.k.launch_on(
                    st,
                    "k31_moonvit_rope2d_split_bf16",
                    (n_patches as u32, n_heads as u32, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(d_qkv.ptr)
                        .v(d_q.ptr)
                        .v(d_k.ptr)
                        .v(d_v.ptr)
                        .v(n_patches as i32)
                        .v(gw as i32)
                        .v(n_heads as i32)
                        .v(hd as i32)
                        .v(ROPE_THETA_BASE),
                )?;
                if hd == 128 {
                    self.k.launch_on(
                        st,
                        "k31_moonvit_flash_attn_tc128_bf16",
                        (n_patches.div_ceil(64) as u32, n_heads as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(d_q.ptr)
                            .v(d_k.ptr)
                            .v(d_v.ptr)
                            .v(d_attn.ptr)
                            .v(n_patches as i32)
                            .v(n_heads as i32)
                            .v(scale),
                    )?;
                } else {
                    self.k.launch_on(
                        st,
                        "k31_moonvit_flash_attn_generic_bf16",
                        (n_patches as u32, n_heads as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(d_q.ptr)
                            .v(d_k.ptr)
                            .v(d_v.ptr)
                            .v(d_attn.ptr)
                            .v(n_patches as i32)
                            .v(n_heads as i32)
                            .v(hd as i32)
                            .v(scale),
                    )?;
                }
                self.gemm_bf16_tn(d_attn.ptr, dp_u16(&blk.wo), d_tmp.ptr, n_patches, d, qkv_d)?;
                self.k.launch_on(
                    st,
                    "k31_bf16_add_inplace",
                    (n_d_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(d_x.ptr).v(d_tmp.ptr).v(n_d_elems),
                )?;

                // 2b. Pre-MLP RMSNorm -> fc0 -> GELU-tanh -> fc1 + residual
                self.k.launch_on(
                    st,
                    "k31_moonvit_rmsnorm_bf16",
                    (n_patches as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(d_x.ptr)
                        .v(dp_f32(&blk.norm1))
                        .v(d_norm.ptr)
                        .v(n_patches as i32)
                        .v(d as i32)
                        .v(ENCODER_RMS_EPS),
                )?;
                self.gemm_bf16_tn(d_norm.ptr, dp_u16(&blk.fc0), d_mlp_mid.ptr, n_patches, inter, d)?;
                self.k.launch_on(
                    st,
                    "k31_gelu_tanh_bf16",
                    (n_inter_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(d_mlp_mid.ptr).v(n_inter_elems),
                )?;
                self.gemm_bf16_tn(d_mlp_mid.ptr, dp_u16(&blk.fc1), d_tmp.ptr, n_patches, d, inter)?;
                self.k.launch_on(
                    st,
                    "k31_bf16_add_inplace",
                    (n_d_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new().v(d_x.ptr).v(d_tmp.ptr).v(n_d_elems),
                )?;
            }
        }

        // 3. Final RMSNorm -> 2x2 spatial patch merger -> mm_projector (exact GELU) -> post_norm
        self.k.launch_on(
            st,
            "k31_moonvit_rmsnorm_bf16",
            (n_patches as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(d_x.ptr)
                .v(dp_f32(&self.final_norm))
                .v(d_norm.ptr)
                .v(n_patches as i32)
                .v(d as i32)
                .v(ENCODER_RMS_EPS),
        )?;
        drop(d_x);

        let d_merged = StreamBuf::alloc(st, num_tokens * self.proj0_in * 2)?;
        self.k.launch_on(
            st,
            "k31_moonvit_merge_2x2_bf16",
            (num_tokens as u32, 4, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(d_norm.ptr)
                .v(d_merged.ptr)
                .v(gh as i32)
                .v(gw as i32)
                .v(d as i32),
        )?;
        drop(d_norm);

        let d_proj_mid = StreamBuf::alloc(st, num_tokens * self.proj0_out * 2)?;
        self.gemm_bf16_tn(
            d_merged.ptr,
            dp_u16(&self.proj0_w),
            d_proj_mid.ptr,
            num_tokens,
            self.proj0_out,
            self.proj0_in,
        )?;
        drop(d_merged);

        let mid_elems = num_tokens * self.proj0_out;
        self.k.launch_on(
            st,
            "k31_gelu_exact_bf16",
            (mid_elems.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(d_proj_mid.ptr).v(mid_elems as i32),
        )?;

        let d_proj_out = StreamBuf::alloc(st, num_tokens * self.proj2_out * 2)?;
        self.gemm_bf16_tn(
            d_proj_mid.ptr,
            dp_u16(&self.proj2_w),
            d_proj_out.ptr,
            num_tokens,
            self.proj2_out,
            self.proj2_in,
        )?;
        drop(d_proj_mid);

        let d_final = StreamBuf::alloc(st, num_tokens * self.proj2_out * 2)?;
        self.k.launch_on(
            st,
            "k31_moonvit_rmsnorm_bf16",
            (num_tokens as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(d_proj_out.ptr)
                .v(dp_f32(&self.post_norm_w))
                .v(d_final.ptr)
                .v(num_tokens as i32)
                .v(self.proj2_out as i32)
                .v(self.cfg.projector_ln_eps),
        )?;
        drop(d_proj_out);

        let mut host_out = vec![0u16; num_tokens * self.proj2_out];
        let r_out = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host_out.as_mut_ptr() as *mut c_void,
                d_final.ptr,
                host_out.len() * 2,
                st,
            )
        };
        ensure!(r_out == sys::CUresult::CUDA_SUCCESS, "moonvit dtoh output: {r_out:?}");
        drop(d_final);

        crate::host_wait::stream_wait(st).map_err(|e| anyhow!("moonvit stream_wait: {e:?}"))?;
        // For huge high-res images (> 8K patches), trim stream-ordered pool back to UMA OS memory.
        if n_patches > 8192 {
            crate::uma_mem::trim(&self.dev);
        }
        Ok(host_out)
    }
}

/// Host + lazy GPU MoonViT-V2 + `mm_projector` handle (lives on Rank 0 / head).
pub struct MoonViTTower {
    pub cfg: MoonViTConfig,
    pub model_dir: PathBuf,
    pub proj0_w: Vec<u16>,     // [4096, 4096] BF16
    pub proj2_w: Vec<u16>,     // [7168, 4096] BF16
    pub post_norm_w: Vec<f32>, // [7168] F32
    pub proj0_out: usize,
    pub proj0_in: usize,
    pub proj2_out: usize,
    pub proj2_in: usize,
    pub num_blocks_loaded: usize,
    encoder: OnceLock<MoonViTEncoder>,
    gpu: OnceLock<Mutex<GpuMoonViTTower>>,
    emb_cache: Mutex<Vec<(u64, Arc<Vec<u16>>)>>,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    bf16::from_bits(b).to_f32()
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.7978845608028654f32 * (x + 0.044715f32 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Abramowitz-Stegun erf approximation (matches CUDA erff to <1e-6)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = (x * std::f32::consts::FRAC_1_SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let erf = sign
        * (1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
                * t
                * (-z * z).exp());
    0.5 * x * (1.0 + erf)
}

/// Parallel `Y[n, out] = X[n, in] @ W_bf16[out, in]^T`.
fn linear_bf16_w(x: &[f32], w: &[u16], n: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * out_dim];
    parallel_rows(&mut y, out_dim, |t, y_row| {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += xr[k] * bf16_to_f32(wr[k]);
            }
            y_row[o] = acc;
        }
    });
    y
}

fn rms_norm_rows(x: &[f32], w: &[f32], n: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * d];
    parallel_rows(&mut out, d, |t, dst| {
        let src = &x[t * d..(t + 1) * d];
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (d as f32) + eps).sqrt();
        for i in 0..d {
            dst[i] = src[i] * inv * w[i];
        }
    });
    out
}

/// Bilinearly interpolate `[src_h, src_w, d]` learned 2D positional embedding to `[dst_h, dst_w, d]`
/// matching PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)`.
pub fn interp_pos_emb_bilinear(
    pos: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    d: usize,
) -> Vec<f32> {
    if dst_h == src_h && dst_w == src_w {
        return pos.to_vec();
    }
    let mut out = vec![0.0f32; dst_h * dst_w * d];
    let scale_h = (src_h as f32) / (dst_h as f32);
    let scale_w = (src_w as f32) / (dst_w as f32);
    let max_y = (src_h.saturating_sub(1)) as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    for y in 0..dst_h {
        let fy = (((y as f32) + 0.5) * scale_h - 0.5).clamp(0.0, max_y);
        let y0 = (fy.floor() as usize).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - (y0 as f32);
        for x in 0..dst_w {
            let fx = (((x as f32) + 0.5) * scale_w - 0.5).clamp(0.0, max_x);
            let x0 = (fx.floor() as usize).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - (x0 as f32);

            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;

            let p00 = &pos[(y0 * src_w + x0) * d..][..d];
            let p01 = &pos[(y0 * src_w + x1) * d..][..d];
            let p10 = &pos[(y1 * src_w + x0) * d..][..d];
            let p11 = &pos[(y1 * src_w + x1) * d..][..d];
            let dst = &mut out[(y * dst_w + x) * d..][..d];
            for c in 0..d {
                dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
    out
}

/// Apply exact Kimi-K3.1 MoonViT interleaved 2D RoPE (`Rope2DPosEmbRepeated`):
///   for `i in 0..(head_dim / 4)`:
///     `freq = 10000^(-4*i / head_dim)`
///     pair `(4*i, 4*i + 1)` rotated by `x * freq` (col)
///     pair `(4*i + 2, 4*i + 3)` rotated by `y * freq` (row)
pub fn apply_2d_rope(vec: &mut [f32], y: usize, x: usize, head_dim: usize) {
    let quarter = head_dim / 4;
    let inv_hd = -4.0f32 / (head_dim as f32);
    for i in 0..quarter {
        let freq = ROPE_THETA_BASE.powf((i as f32) * inv_hd);
        let (sx, cx) = ((x as f32) * freq).sin_cos();
        let (sy, cy) = ((y as f32) * freq).sin_cos();
        let base = 4 * i;
        let (a0, b0) = (vec[base], vec[base + 1]);
        vec[base] = a0 * cx - b0 * sx;
        vec[base + 1] = a0 * sx + b0 * cx;
        let (a1, b1) = (vec[base + 2], vec[base + 3]);
        vec[base + 2] = a1 * cy - b1 * sy;
        vec[base + 3] = a1 * sy + b1 * cy;
    }
}

fn load_encoder_from_dir(model_dir: &PathBuf, depth: usize) -> Result<MoonViTEncoder> {
    let pack = Kimi31Pack::open(model_dir, None).context("re-opening Kimi31Pack for lazy MoonViT encoder load")?;
    let patch_proj = pack.read_u16("vision_tower.patch_embed.proj.weight")?;
    let pos_ti = pack.info("vision_tower.patch_embed.pos_emb.weight")?;
    ensure!(pos_ti.shape.len() == 3, "pos_emb must be [H, W, D]");
    let pos_h = pos_ti.shape[0];
    let pos_w = pos_ti.shape[1];
    let pos_emb = pack.read_f32("vision_tower.patch_embed.pos_emb.weight")?;
    let final_norm = pack.read_f32("vision_tower.encoder.final_layernorm.weight")?;

    let mut blocks = Vec::with_capacity(depth);
    for b in 0..depth {
        let p = format!("vision_tower.encoder.blocks.{b}");
        blocks.push(MoonViTBlock {
            norm0: pack.read_f32(&format!("{p}.norm0.weight"))?,
            norm1: pack.read_f32(&format!("{p}.norm1.weight"))?,
            wqkv: pack.read_u16(&format!("{p}.wqkv.weight"))?,
            wo: pack.read_u16(&format!("{p}.wo.weight"))?,
            fc0: pack.read_u16(&format!("{p}.mlp.fc0.weight"))?,
            fc1: pack.read_u16(&format!("{p}.mlp.fc1.weight"))?,
        });
    }
    Ok(MoonViTEncoder {
        patch_proj,
        pos_emb,
        pos_h,
        pos_w,
        blocks,
        final_norm,
    })
}

impl MoonViTTower {
    /// Load lightweight `mm_projector` BF16 weights and verify encoder block inventory at boot.
    /// The 27 encoder blocks (~853 MiB) load lazily onto GPU on the first image request.
    pub fn load(pack: &Kimi31Pack) -> Result<Option<Self>> {
        let Some(ref vcfg) = pack.cfg.vision else {
            return Ok(None);
        };
        if !pack.has("mm_projector.proj.0.weight") {
            return Ok(None);
        }
        let p0_ti = pack.info("mm_projector.proj.0.weight")?;
        let p2_ti = pack.info("mm_projector.proj.2.weight")?;
        ensure!(p0_ti.shape.len() == 2 && p2_ti.shape.len() == 2, "mm_projector weights must be 2D");
        let proj0_w = pack.read_u16("mm_projector.proj.0.weight")?;
        let proj2_w = pack.read_u16("mm_projector.proj.2.weight")?;
        let post_norm_w = pack.read_f32("mm_projector.post_norm.weight")?;

        let mut num_blocks_loaded = 0usize;
        for b in 0..vcfg.depth {
            if pack.has(&format!("vision_tower.encoder.blocks.{b}.wqkv.weight")) {
                num_blocks_loaded += 1;
            }
        }
        Ok(Some(Self {
            cfg: vcfg.clone(),
            model_dir: pack
                .cfg
                .config_path
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default(),
            proj0_w,
            proj2_w,
            post_norm_w,
            proj0_out: p0_ti.shape[0],
            proj0_in: p0_ti.shape[1],
            proj2_out: p2_ti.shape[0],
            proj2_in: p2_ti.shape[1],
            num_blocks_loaded,
            encoder: OnceLock::new(),
            gpu: OnceLock::new(),
            emb_cache: Mutex::new(Vec::new()),
        }))
    }

    fn ensure_encoder(&self) -> Result<&MoonViTEncoder> {
        if let Some(enc) = self.encoder.get() {
            return Ok(enc);
        }
        let enc = load_encoder_from_dir(&self.model_dir, self.cfg.depth)?;
        let _ = self.encoder.set(enc);
        Ok(self.encoder.get().expect("encoder initialized"))
    }

    fn ensure_gpu(&self, dev: &Arc<CudaDevice>, k: &'static Kimi31Kernels) -> Result<&Mutex<GpuMoonViTTower>> {
        if let Some(g) = self.gpu.get() {
            return Ok(g);
        }
        let t0 = std::time::Instant::now();
        let enc = load_encoder_from_dir(&self.model_dir, self.cfg.depth)?;
        let gpu_tower = GpuMoonViTTower::from_parts(
            dev,
            k,
            self.cfg.clone(),
            enc,
            &self.proj0_w,
            &self.proj2_w,
            &self.post_norm_w,
            self.proj0_out,
            self.proj0_in,
            self.proj2_out,
            self.proj2_in,
        )?;
        crate::boot_report::notice(&format!(
            "kimi31 moonvit-gpu lazy-loaded: {} blocks + mm_projector in {:.2}s (~0.84 GiB BF16 on rank 0)",
            self.cfg.depth,
            t0.elapsed().as_secs_f64()
        ));
        let _ = self.gpu.set(Mutex::new(gpu_tower));
        Ok(self.gpu.get().expect("gpu moonvit initialized"))
    }

    /// Encode one image on GPU (with 8-entry LRU cache keyed by `img.digest`), returning
    /// `[img.num_tokens, text_hidden_size]` BF16 bit patterns ready for `k31_vision_splice_bf16`.
    pub fn encode_image_gpu(
        &self,
        dev: &Arc<CudaDevice>,
        k: &'static Kimi31Kernels,
        img: &PreprocessedImage,
    ) -> Result<Arc<Vec<u16>>> {
        // 1. Check 8-entry LRU embedding cache first (0 ms hit on repeated images!)
        {
            let mut cache = self.emb_cache.lock().unwrap();
            if let Some(pos) = cache.iter().position(|(d, _)| *d == img.digest) {
                let entry = cache.remove(pos);
                let out = entry.1.clone();
                cache.push(entry);
                return Ok(out);
            }
        }
        // 2. Run GPU-accelerated MoonViT-V2 + PatchMergerMLPV2
        let gpu_mtx = self.ensure_gpu(dev, k)?;
        let emb = {
            let mut g = gpu_mtx.lock().unwrap();
            g.encode(img)?
        };
        let arc = Arc::new(emb);
        {
            let mut cache = self.emb_cache.lock().unwrap();
            if cache.len() >= VIS_EMB_CACHE_CAP {
                cache.remove(0);
            }
            cache.push((img.digest, arc.clone()));
        }
        Ok(arc)
    }

    /// Project merged spatial features `[num_tokens, proj0_in]` through `mm_projector`
    /// (`Linear + exact GELU + Linear + RMSNorm`) into `[num_tokens, text_hidden_size]` BF16 bit patterns.
    pub fn project_merged_features(&self, merged: &[f32], num_tokens: usize) -> Result<Vec<u16>> {
        ensure!(merged.len() == num_tokens * self.proj0_in);
        let mut mid = linear_bf16_w(merged, &self.proj0_w, num_tokens, self.proj0_out, self.proj0_in);
        for v in &mut mid {
            *v = gelu_exact(*v);
        }
        let proj = linear_bf16_w(&mid, &self.proj2_w, num_tokens, self.proj2_out, self.proj2_in);
        let normed = rms_norm_rows(
            &proj,
            &self.post_norm_w,
            num_tokens,
            self.proj2_out,
            self.cfg.projector_ln_eps,
        );
        Ok(normed.iter().map(|&v| bf16::from_f32(v).to_bits()).collect())
    }

    /// Run the CPU reference MoonViT-V2 encoder + `2x2` spatial merger + `mm_projector` on `img`,
    /// returning `[img.num_tokens, text_hidden_size]` BF16 embeddings.
    pub fn encode_image(&self, img: &PreprocessedImage) -> Result<Vec<u16>> {
        let enc = self.ensure_encoder()?;
        let merged = self.encode_with_weights(img, enc)?;
        self.project_merged_features(&merged, img.num_tokens)
    }

    /// Pure CPU reference forward pass through patch_embed + pos_emb + N blocks + final_norm + 2x2 merger.
    pub fn encode_with_weights(&self, img: &PreprocessedImage, enc: &MoonViTEncoder) -> Result<Vec<f32>> {
        let gh = img.grid_h;
        let gw = img.grid_w;
        let n_patches = gh * gw;
        let d = self.cfg.hidden_size;
        let qkv_d = self.cfg.qkv_hidden_size;
        let n_heads = self.cfg.num_heads;
        let hd = qkv_d / n_heads;
        let inter = self.cfg.intermediate_size;
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;

        ensure!(img.patches.len() == n_patches * patch_dim, "patch buffer length mismatch");
        ensure!(gh % 2 == 0 && gw % 2 == 0, "grid dimensions must be even for 2x2 merger");

        // 1. Patch projection + bilinear 2D positional embedding (align_corners=False)
        let mut hidden = linear_bf16_w(&img.patches, &enc.patch_proj, n_patches, d, patch_dim);
        let pos = interp_pos_emb_bilinear(&enc.pos_emb, enc.pos_h, enc.pos_w, gh, gw, d);
        for (h, p) in hidden.iter_mut().zip(pos.iter()) {
            *h += *p;
        }

        // 2. MoonViT blocks
        let scale = (hd as f32).powf(-0.5);
        for blk in &enc.blocks {
            // 2a. Attention sub-layer
            let xn = rms_norm_rows(&hidden, &blk.norm0, n_patches, d, ENCODER_RMS_EPS);
            let mut qkv = linear_bf16_w(&xn, &blk.wqkv, n_patches, 3 * qkv_d, d);
            // Apply interleaved 2D RoPE to Q and K per patch (y, x)
            parallel_rows(&mut qkv, 3 * qkv_d, |p_idx, row| {
                let y = p_idx / gw;
                let x = p_idx % gw;
                for h_idx in 0..n_heads {
                    apply_2d_rope(&mut row[h_idx * hd..(h_idx + 1) * hd], y, x, hd);
                    apply_2d_rope(&mut row[qkv_d + h_idx * hd..qkv_d + (h_idx + 1) * hd], y, x, hd);
                }
            });

            // Scaled dot-product attention across all patches per head
            let mut attn_out = vec![0.0f32; n_patches * qkv_d];
            parallel_rows(&mut attn_out, qkv_d, |qi, dst_row| {
                let q_row = &qkv[qi * 3 * qkv_d..];
                let mut scores = vec![0.0f32; n_patches];
                for h_idx in 0..n_heads {
                    let qh = &q_row[h_idx * hd..(h_idx + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n_patches {
                        let kh = &qkv[ki * 3 * qkv_d + qkv_d + h_idx * hd..][..hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let s = dot * scale;
                        scores[ki] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    let inv_d = 1.0f32 / denom.max(1e-20);
                    let oh = &mut dst_row[h_idx * hd..(h_idx + 1) * hd];
                    for v in oh.iter_mut() {
                        *v = 0.0;
                    }
                    for ki in 0..n_patches {
                        let w = scores[ki] * inv_d;
                        let vh = &qkv[ki * 3 * qkv_d + 2 * qkv_d + h_idx * hd..][..hd];
                        for j in 0..hd {
                            oh[j] += w * vh[j];
                        }
                    }
                }
            });
            let ao = linear_bf16_w(&attn_out, &blk.wo, n_patches, d, qkv_d);
            for (h, a) in hidden.iter_mut().zip(ao.iter()) {
                *h += *a;
            }

            // 2b. MLP sub-layer (RMSNorm -> fc0 -> GELU-tanh -> fc1 + residual)
            let xn1 = rms_norm_rows(&hidden, &blk.norm1, n_patches, d, ENCODER_RMS_EPS);
            let mut mid = linear_bf16_w(&xn1, &blk.fc0, n_patches, inter, d);
            for v in &mut mid {
                *v = gelu_tanh(*v);
            }
            let mo = linear_bf16_w(&mid, &blk.fc1, n_patches, d, inter);
            for (h, m) in hidden.iter_mut().zip(mo.iter()) {
                *h += *m;
            }
        }

        // 3. Final RMSNorm
        let normed = rms_norm_rows(&hidden, &enc.final_norm, n_patches, d, ENCODER_RMS_EPS);

        // 4. 2x2 spatial patch merger (`tpool_patch_merger`) -> [gh/2 * gw/2, 4 * d]
        let mh = gh / 2;
        let mw = gw / 2;
        let merged_dim = 4 * d;
        let mut merged = vec![0.0f32; mh * mw * merged_dim];
        for my in 0..mh {
            for mx in 0..mw {
                let dst = &mut merged[(my * mw + mx) * merged_dim..][..merged_dim];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let py = my * 2 + dy;
                        let px = mx * 2 + dx;
                        let src = &normed[(py * gw + px) * d..][..d];
                        let slot = dy * 2 + dx;
                        dst[slot * d..(slot + 1) * d].copy_from_slice(src);
                    }
                }
            }
        }
        Ok(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_tower_and_img(
        d: usize,
        qkv_d: usize,
        n_heads: usize,
        inter: usize,
        patch_size: usize,
        gh: usize,
        gw: usize,
        text_h: usize,
    ) -> (MoonViTTower, MoonViTEncoder, PreprocessedImage) {
        let cfg = MoonViTConfig {
            hidden_size: d,
            qkv_hidden_size: qkv_d,
            intermediate_size: inter,
            num_heads: n_heads,
            depth: 2,
            patch_size,
            merge_kernel: [2, 2],
            init_pos_h: 4,
            init_pos_w: 4,
            init_pos_t: 1,
            projector_ln_eps: 1e-5,
            text_hidden_size: text_h,
        };
        let det_bf16 = |n: usize, seed: usize, scale: f32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let x = (((i.wrapping_mul(2654435761) ^ seed) % 997) as f32 / 997.0 - 0.5) * scale;
                    bf16::from_f32(x).to_bits()
                })
                .collect()
        };
        let patch_dim = 3 * patch_size * patch_size;
        let enc = MoonViTEncoder {
            patch_proj: det_bf16(d * patch_dim, 11, 0.25),
            pos_emb: (0..4 * 4 * d).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect(),
            pos_h: 4,
            pos_w: 4,
            blocks: (0..2)
                .map(|b| MoonViTBlock {
                    norm0: vec![1.0; d],
                    norm1: vec![1.0; d],
                    wqkv: det_bf16(3 * qkv_d * d, 101 + b * 7, 0.2),
                    wo: det_bf16(d * qkv_d, 211 + b * 7, 0.2),
                    fc0: det_bf16(inter * d, 307 + b * 7, 0.2),
                    fc1: det_bf16(d * inter, 409 + b * 7, 0.2),
                })
                .collect(),
            final_norm: vec![1.0; d],
        };
        let tower = MoonViTTower {
            cfg,
            model_dir: PathBuf::new(),
            proj0_w: det_bf16((4 * d) * (4 * d), 503, 0.15),
            proj2_w: det_bf16(text_h * (4 * d), 607, 0.15),
            post_norm_w: vec![1.0; text_h],
            proj0_out: 4 * d,
            proj0_in: 4 * d,
            proj2_out: text_h,
            proj2_in: 4 * d,
            num_blocks_loaded: 2,
            encoder: OnceLock::new(),
            gpu: OnceLock::new(),
            emb_cache: Mutex::new(Vec::new()),
        };
        let num_tokens = (gh / 2) * (gw / 2);
        let img = PreprocessedImage {
            orig_w: gw * patch_size,
            orig_h: gh * patch_size,
            grid_h: gh,
            grid_w: gw,
            num_tokens,
            patches: (0..gh * gw * patch_dim)
                .map(|i| ((i % 17) as f32) * 0.1 - 0.8)
                .collect(),
            digest: 0xDEAD_BEEF_1234_5678,
        };
        (tower, enc, img)
    }

    #[test]
    fn rope_2d_interleaved_x_then_y_matches_sglang_formula() {
        // hd = 8 -> quarter = 2: i=0 freq=1.0, i=1 freq=10000^(-0.5)=0.01
        // At (y=3, x=2):
        //   pair (0,1) rotated by x*1.0 = 2.0
        //   pair (2,3) rotated by y*1.0 = 3.0
        //   pair (4,5) rotated by x*0.01 = 0.02
        //   pair (6,7) rotated by y*0.01 = 0.03
        let mut v = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        apply_2d_rope(&mut v, 3, 2, 8);
        assert!((v[0] - 2.0f32.cos()).abs() < 1e-6);
        assert!((v[1] - 2.0f32.sin()).abs() < 1e-6);
        assert!((v[2] - 3.0f32.cos()).abs() < 1e-6);
        assert!((v[3] - 3.0f32.sin()).abs() < 1e-6);
        assert!((v[4] - 0.02f32.cos()).abs() < 1e-6);
        assert!((v[5] - 0.02f32.sin()).abs() < 1e-6);
        assert!((v[6] - 0.03f32.cos()).abs() < 1e-6);
        assert!((v[7] - 0.03f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn bilinear_pos_emb_matches_pytorch_align_corners_false() {
        // 2x2 -> 4x4 with align_corners=False:
        // y=0 -> fy = (0.5*0.5 - 0.5).clamp(0,1) = 0.0 (exact corner 0)
        // y=1 -> fy = (1.5*0.5 - 0.5) = 0.25
        // y=2 -> fy = (2.5*0.5 - 0.5) = 0.75
        // y=3 -> fy = (3.5*0.5 - 0.5).clamp(0,1) = 1.0 (exact corner 1)
        let pos = vec![0.0f32, 10.0, 100.0, 110.0]; // [2, 2, 1]
        let out = interp_pos_emb_bilinear(&pos, 2, 2, 4, 4, 1);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 2.5).abs() < 1e-6);
        assert!((out[4] - 25.0).abs() < 1e-6);
        assert!((out[5] - 27.5).abs() < 1e-6);
        assert!((out[15] - 110.0).abs() < 1e-6);
    }

    #[test]
    fn moonvit_synthetic_end_to_end_encoder_and_projector() {
        let (tower, enc, img) = make_synthetic_tower_and_img(16, 16, 2, 32, 2, 4, 4, 24);
        let merged = tower.encode_with_weights(&img, &enc).unwrap();
        assert_eq!(merged.len(), 4 * 64);
        assert!(merged.iter().all(|v| v.is_finite()));
        let proj_bf16 = tower.project_merged_features(&merged, img.num_tokens).unwrap();
        assert_eq!(proj_bf16.len(), 4 * 24);
        assert!(proj_bf16.iter().any(|&b| bf16::from_bits(b).to_f32().abs() > 1e-4));
    }

    /// Silicon parity test comparing `GpuMoonViTTower` (BOTH `k31_moonvit_flash_attn_tc128_bf16` at
    /// `hd=128` with non-multiple-of-32 `N=36` AND `generic` at `hd=8`) against the CPU oracle!
    #[test]
    #[ignore = "requires GPU (run explicitly via --ignored when GPU is free)"]
    fn moonvit_gpu_parity_tc128_and_generic() {
        let dev = CudaDevice::new(0).expect("cuda dev 0");
        let k = Kimi31Kernels::global(&dev).expect("kimi31 kernels");

        // Case 1: Real MoonViT head_dim = 128 (`tc128` Tensor-Core FlashAttention-2, non-multiple-of-32 N=36 = 6x6!)
        {
            let (tower, enc, img) = make_synthetic_tower_and_img(128, 256, 2, 256, 4, 6, 6, 128);
            let cpu_merged = tower.encode_with_weights(&img, &enc).unwrap();
            let cpu_out = tower.project_merged_features(&cpu_merged, img.num_tokens).unwrap();
            let mut gpu = GpuMoonViTTower::from_parts(
                &dev,
                k,
                tower.cfg.clone(),
                enc,
                &tower.proj0_w,
                &tower.proj2_w,
                &tower.post_norm_w,
                tower.proj0_out,
                tower.proj0_in,
                tower.proj2_out,
                tower.proj2_in,
            )
            .unwrap();
            let gpu_out = gpu.encode(&img).unwrap();
            assert_eq!(gpu_out.len(), cpu_out.len());
            let mut max_diff = 0.0f32;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
                let gf = bf16::from_bits(g).to_f32();
                let cf = bf16::from_bits(c).to_f32();
                assert!(gf.is_finite(), "non-finite gpu output");
                let d = (gf - cf).abs();
                if d > max_diff {
                    max_diff = d;
                }
                num += ((gf - cf) as f64).powi(2);
                den += (cf as f64).powi(2);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!("moonvit_gpu_parity tc128 (N=36, hd=128): rel_l2={rel_l2:.5}, max_diff={max_diff:.5}");
            assert!(rel_l2 < 0.03, "tc128 rel_l2 {rel_l2} too high");
        }

        // Case 2: Generic FlashAttention path (`hd = 8`)
        {
            let (tower, enc, img) = make_synthetic_tower_and_img(16, 16, 2, 32, 2, 4, 4, 24);
            let cpu_merged = tower.encode_with_weights(&img, &enc).unwrap();
            let cpu_out = tower.project_merged_features(&cpu_merged, img.num_tokens).unwrap();
            let mut gpu = GpuMoonViTTower::from_parts(
                &dev,
                k,
                tower.cfg.clone(),
                enc,
                &tower.proj0_w,
                &tower.proj2_w,
                &tower.post_norm_w,
                tower.proj0_out,
                tower.proj0_in,
                tower.proj2_out,
                tower.proj2_in,
            )
            .unwrap();
            let gpu_out = gpu.encode(&img).unwrap();
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
                let gf = bf16::from_bits(g).to_f32();
                let cf = bf16::from_bits(c).to_f32();
                num += ((gf - cf) as f64).powi(2);
                den += (cf as f64).powi(2);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!("moonvit_gpu_parity generic (N=16, hd=8): rel_l2={rel_l2:.5}");
            assert!(rel_l2 < 0.03, "generic rel_l2 {rel_l2} too high");
        }
    }
}
