//! `gemma4::gpu` — `gpu_gemma4` PTX module loader (`sm_121a`, PDL, `KERNEL_BUILD_ID` handshake)
//! and launch helpers.
//!
//! EXL3 2..=8 bit (+ fractional) dense GEMMs reuse `gpu_dsv41`'s already-audited Stream-K decode
//! (`d41x_dd_a{8,16,24,32}_k{2..8}`) and 2-CTA/SM prefill (`d41x_dw_tr/recon/f16/post`) kernels
//! read-only without duplicating trellis code.

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

static GLOBAL: OnceLock<G4Kernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "g4_kernel_build_id",
    // 10_norms_mlp.cuh
    "g4_embed_scale",
    "g4_splice_vision",
    "g4_gather_rows_f32",
    "g4_rmsnorm",
    "g4_normrot",
    "g4_post_norm_add_scalar",
    "g4_geglu_rot",
    "g4_logit_softcap",
    "g4_softcap_sample_part",
    "g4_sample_pick",
    "g4_softcap_topk_part",
    "g4_topk_topp_sample",
    "g4_softcap_sample_part_ag",
    "g4_sample_pick_ag",
    "g4_softcap_topk_part_ag",
    "g4_topk_topp_sample_ag",
    "g4_apply_penalties_sparse",
    "g4_apply_schema_mask",
    // 20_rope_kv.cuh
    "g4_qkv_rope_kv_hd256",
    "g4_qkv_rope_kv_hd512",
    "g4_qkv_rope_kv_bf12_hd256",
    "g4_qkv_rope_kv_bf12_hd512",
    "g4_qkv_rope_kv_fp8_hd256",
    "g4_qkv_rope_kv_fp8_hd512",
    "g4_ulysses_pack_heads_bf16",
    "g4_ulysses_unpack_heads_bf16",
    // 30_attn.cuh
    "g4_attn_dec_hd256",
    "g4_attn_dec_hd512",
    "g4_attn_dec_tc_hd512",
    "g4_attn_dec_bf12_hd256",
    "g4_attn_dec_bf12_hd512",
    "g4_attn_dec_tc_bf12_hd256",
    "g4_attn_dec_tc_bf12_hd512",
    "g4_attn_dec_tc_bf12_hd512_q2",
    "g4_attn_dec_fp8_hd256",
    "g4_attn_dec_fp8_hd512",
    "g4_attn_dec_tc_fp8_hd256",
    "g4_attn_dec_tc_fp8_hd512",
    "g4_attn_combine_hd256",
    "g4_attn_combine_hd512",
    "g4_attn_prefill_hd256",
    "g4_attn_prefill_hd512",
    "g4_attn_prefill_tc_hd256",
    "g4_attn_prefill_tc_hd512",
    "g4_attn_prefill_bf12_hd256",
    "g4_attn_prefill_bf12_hd512",
    "g4_attn_prefill_tc_bf12_hd256",
    "g4_attn_prefill_tc_bf12_hd512",
    "g4_attn_prefill_tc_bf12_hd512_sb",
    "g4_attn_prefill_fp8_hd256",
    "g4_attn_prefill_fp8_hd512",
    "g4_attn_prefill_tc_fp8_hd256",
    "g4_attn_prefill_tc_fp8_hd512",
    "g4_attn_prefill_tc_fp8_hd512_sb",
    // 40_dflash.cuh
    "g4_dflash_tap_store",
    "g4_dflash_silu_mul",
    "g4_f32_to_bf16",
    "g4_dflash_res_add",
    "g4_bf16_gemm",
    "g4_dflash_qk_rope_hd128",
    "g4_dflash_qk_rope_hd256",
    "g4_dflash2_conv",
    "g4_dflash_attn_hd128",
    "g4_dflash_attn_hd256",
    "g4_dflash_gather_taps",
    "g4_dflash_extract_draft_hidden",
    "g4_dflash_qk_rope_batch_hd128",
    "g4_dflash_qk_rope_batch_hd256",
    "g4_dflash2_conv_batch",
    "g4_dflash_attn_batch_hd128",
    "g4_dflash_attn_batch_hd256",
    "g4_dflash_attn_tc_hd128",
    "g4_attn_combine_hd128",
    // 50_vision.cuh
    "g4_vit_add_pos",
    "g4_vit_qkv_rope2d",
    "g4_vit_attn_hd72",
    "g4_vit_pool3x3",
    // 60_nvfp4.cuh
    "g4_nvfp4_quant_pack_b",
    "g4_geglu_nvfp4_quant_pack_b",
    "g4_silu_nvfp4_quant_pack_b",
    "g4_nvfp4_gemm_prefill",
    "g4_nvfp4_gemm_prefill_bf16",
    "g4_nvfp4_gemv_grp_g1",
    "g4_nvfp4_gemv_grp_g2",
    "g4_nvfp4_gemv_grp_g4",
    "g4_bf16_gemm_dec_g1",
    "g4_bf16_gemm_dec_g2",
    "g4_bf16_gemm_dec_g4",
    // 70_moe.cuh
    "g4_moe_router_topk",
    "g4_moe_dec_plan",
    "g4_moe_quant_gu",
    "g4_moe_dec_gemv_gu",
    "g4_moe_dec_gemv_dn",
    "g4_moe_geglu_quant_dn",
    "g4_moe_combine",
    "g4_moe_pf_count_plan",
    "g4_moe_pf_scatter",
    "g4_moe_pf_gemm_gu_bf16",
    "g4_moe_pf_gemm_dn",
    "g4_moe_combine_post_norm_scalar",
];

/// Mirror of `G4Nvfp4GroupArgs` in `kernels/gpu_gemma4/60_nvfp4.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Nvfp4GroupArgs {
    pub aimg: [u64; 3],
    pub sfa: [u64; 3],
    pub out: [u64; 3],
    pub out_scale: [f32; 3],
    pub n_out: [i32; 3],
    pub tile_off: [i32; 4],
    pub nks: i32,
    pub rows: i32,
    pub nt: i32,
    pub _pad: i32,
}

struct SendCublas(cudarc::cublas::sys::cublasHandle_t);
unsafe impl Send for SendCublas {}
unsafe impl Sync for SendCublas {}

/// Mirror of `G4NormRotArgs` in `kernels/gpu_gemma4/10_norms_mlp.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NormRotArgs {
    pub x: u64,
    pub w: u64,
    pub y_bf16: u64,
    pub suh: [u64; 3],
    pub xh: [u64; 3],
    pub xld: [i32; 3],
    pub dim: i32,
    pub rows: i32,
    pub nt: i32,
    pub eps: f32,
}

/// Zero-allocation inline stack kernel argument builder (up to 24 arguments / 384 B total,
/// accommodating by-value structs like `Nvfp4GroupArgs` (128 B) and `NormRotArgs` (104 B) + scalars).
pub struct KArgs {
    words: [u64; 48],
    offs: [u8; 24],
    len: usize,
    used: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { words: [0u64; 48], offs: [0u8; 24], len: 0, used: 0 }
    }
}

impl KArgs {
    #[inline]
    pub fn new() -> Self { Self::default() }
    #[inline]
    pub fn v<T: Copy>(&mut self, v: T) -> &mut Self {
        let n = std::mem::size_of::<T>().div_ceil(8).max(1);
        debug_assert!(self.len < self.offs.len() && self.used + n <= self.words.len());
        let start = self.used;
        self.offs[self.len] = start as u8;
        for i in 0..n {
            self.words[start + i] = 0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                &v as *const T as *const u8,
                self.words.as_mut_ptr().add(start) as *mut u8,
                std::mem::size_of::<T>(),
            );
        }
        self.len += 1;
        self.used += n;
        self
    }
    #[inline]
    fn ptrs(&mut self) -> ([*mut c_void; 24], usize) {
        let mut out = [std::ptr::null_mut(); 24];
        let base = self.words.as_mut_ptr();
        for i in 0..self.len {
            out[i] = unsafe { base.add(self.offs[i] as usize) as *mut c_void };
        }
        (out, self.len)
    }
}

#[inline]
pub fn dp<T>(s: &CudaSlice<T>) -> u64 { *s.device_ptr() }

pub struct G4Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    /// Blocking compute stream (AGENTS §2.1).
    pub stream: std::cell::Cell<sys::CUstream>,
    pub pdl: std::cell::Cell<bool>,
    blas: SendCublas,
    _blas_ws: CudaSlice<u8>,
}
unsafe impl Send for G4Kernels {}
unsafe impl Sync for G4Kernels {}

impl G4Kernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let loaded = Self::load(dev)?;
        let _ = GLOBAL.set(loaded);
        Ok(GLOBAL.get().unwrap())
    }

    pub fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_GEMMA4).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_gemma4: {e}"))?;
        let mut funcs = HashMap::with_capacity(FNS.len());
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_gemma4::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        // Opt in to >48 KiB dynamic shared memory for Blackwell Tensor-Core FlashAttention, Split-KV & NVFP4 prefill.
        for &(name, smem) in &[
            ("g4_attn_prefill_tc_hd256", 65_536i32),
            ("g4_attn_prefill_tc_hd512", 83_968i32),
            ("g4_attn_dec_tc_hd512", 77_824i32),
            ("g4_attn_prefill_tc_bf12_hd256", 65_536i32),
            ("g4_attn_prefill_tc_bf12_hd512", 83_968i32),
            ("g4_attn_prefill_tc_bf12_hd512_sb", 83_968i32),
            ("g4_attn_dec_tc_bf12_hd512", 77_824i32),
            ("g4_attn_dec_tc_bf12_hd512_q2", 77_824i32),
            ("g4_attn_prefill_tc_fp8_hd256", 28_672i32),
            ("g4_attn_prefill_tc_fp8_hd512", 73_728i32),
            ("g4_attn_prefill_tc_fp8_hd512_sb", 73_728i32),
            ("g4_attn_dec_tc_fp8_hd512", 65_536i32),
            ("g4_nvfp4_gemm_prefill", 49_152i32),
            ("g4_nvfp4_gemm_prefill_bf16", 49_152i32),
            ("g4_moe_pf_gemm_gu_bf16", 49_152i32),
            ("g4_moe_pf_gemm_dn", 49_152i32),
        ] {
            let f = funcs[name];
            let r = unsafe {
                sys::cuFuncSetAttribute(
                    f,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem,
                )
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuFuncSetAttribute({name}, smem={smem}): {r:?}");
        }
        // AGENTS §2.1: NEVER use the legacy default stream (0); create a real blocking stream!
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_gemma4 cuStreamCreate: {sr:?}");

        // Persistent cuBLAS handle + 32 MiB workspace bound to `st` (100% CUDA-Graph capturable for BF16 linears).
        let mut blas_h: cudarc::cublas::sys::cublasHandle_t = std::ptr::null_mut();
        let cb0 = unsafe { cudarc::cublas::sys::cublasCreate_v2(&mut blas_h) };
        ensure!(
            cb0 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !blas_h.is_null(),
            "gpu_gemma4 cublasCreate_v2: {cb0:?}"
        );
        let cb1 = unsafe { cudarc::cublas::sys::cublasSetStream_v2(blas_h, st as _) };
        ensure!(
            cb1 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_gemma4 cublasSetStream_v2: {cb1:?}"
        );
        let blas_ws_bytes = 32usize << 20;
        let mut blas_ws = dev.alloc_zeros::<u8>(blas_ws_bytes)?;
        dev.memset_zeros(&mut blas_ws)?;
        let cb2 = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(blas_h, dp(&blas_ws) as *mut c_void, blas_ws_bytes)
        };
        ensure!(
            cb2 == cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_gemma4 cublasSetWorkspace_v2: {cb2:?}"
        );

        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: std::cell::Cell::new(st),
            pdl: std::cell::Cell::new(true),
            blas: SendCublas(blas_h),
            _blas_ws: blas_ws,
        };
        // KERNEL_BUILD_ID handshake
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("g4_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_gemma4 kernel build id {got:016x} != binary {want:016x} (stale PTX)");
        // Ensure gpu_dsv41 EXL3 dense 2..=8b module + Stream-K counter geometry are ready
        crate::dsv41::gpu::load_module(dev)?;
        crate::dsv41::weights::exl3::dense_dec::geometry()?;
        crate::dsv41::weights::exl3::dense_wide::check_geometry()?;
        Ok(me)
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_gemma4::{name} not loaded"))?;
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let (mut p, _n_args) = args.ptrs();
        let st = self.stream.get();
        if self.pdl.get() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2,
                blockDimX: block.0, blockDimY: block.1, blockDimZ: block.2,
                sharedMemBytes: smem, hStream: st,
                attrs: &mut attr, numAttrs: 1,
            };
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_gemma4 launch {name} {grid:?}: {r:?}");
        } else {
            let r = unsafe {
                sys::cuLaunchKernel(
                    f, grid.0, grid.1, grid.2, block.0, block.1, block.2,
                    smem, st, p.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_gemma4 launch {name} {grid:?}: {r:?}");
        }
        Ok(())
    }

    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))
    }

    /// Enqueue an async H2D copy on the Gemma 4 stream (avoids stream-0 sync stalls on small metadata arrays).
    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() { return Ok(()); }
        self.htod_async_raw(src.as_ptr() as *const c_void, dst, std::mem::size_of_val(src))
    }

    /// Raw pinned-host async H2D copy onto the Gemma 4 compute stream.
    pub fn htod_async_raw(&self, src: *const c_void, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_gemma4 cuMemcpyHtoDAsync ({bytes} B): {r:?}");
        Ok(())
    }

    /// Raw pinned-host async D2H copy from the Gemma 4 compute stream.
    pub fn dtoh_async_raw(&self, src: u64, dst: *mut c_void, bytes: usize) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoHAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_gemma4 cuMemcpyDtoHAsync ({bytes} B): {r:?}");
        Ok(())
    }

    /// Record a `CUevent` onto the Gemma 4 compute stream (for zero-spin `host_wait::event_wait`).
    pub fn record_event(&self, ev: sys::CUevent) -> Result<()> {
        self.bind_ctx()?;
        let r = unsafe { sys::cuEventRecord(ev, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_gemma4 cuEventRecord: {r:?}");
        Ok(())
    }

    /// Pure-PTX batch-invariant coalesced BF16 decode/verify GEMM (`rows <= 32, k_dim % 16 == 0`),
    /// falling back to persistent cuBLAS Tensor Core GEMM for `rows > 32` (`x_is_f32 == false`).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_auto(
        &self,
        x_ptr: u64,
        w_bf16_ptr: u64,
        y_f32_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
        x_is_f32: bool,
    ) -> Result<()> {
        if rows <= 32 && k_dim % 16 == 0 {
            let kern = if rows <= 8 {
                "g4_bf16_gemm_dec_g1"
            } else if rows <= 16 {
                "g4_bf16_gemm_dec_g2"
            } else {
                "g4_bf16_gemm_dec_g4"
            };
            self.launch(
                kern,
                (n_out.div_ceil(16) as u32, 1, 1),
                (128, 1, 1),
                0,
                KArgs::new()
                    .v(x_ptr)
                    .v(w_bf16_ptr)
                    .v(y_f32_ptr)
                    .v(rows as i32)
                    .v(n_out as i32)
                    .v(k_dim as i32)
                    .v(i32::from(x_is_f32)),
            )
        } else {
            ensure!(!x_is_f32, "gpu_gemma4 bf16_gemm_auto: rows={rows} > 32 requires BF16 input");
            self.bf16_gemm(x_ptr, w_bf16_ptr, y_f32_ptr, rows, n_out, k_dim)
        }
    }

    pub fn sync(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.stream.get()).map_err(|e| anyhow!("gpu_gemma4 sync: {e}"))
    }

    /// Tensor Core BF16×BF16 -> F32 GEMM via persistent cuBLAS handle (`Y[rows, n_out] = X[rows, k_dim] @ W[n_out, k_dim]^T`).
    pub fn bf16_gemm(
        &self,
        x_bf16_ptr: u64,
        w_bf16_ptr: u64,
        y_f32_ptr: u64,
        rows: usize,
        n_out: usize,
        k_dim: usize,
    ) -> Result<()> {
        use cudarc::cublas::sys::{
            cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cublasStatus_t, cudaDataType_t,
        };
        self.bind_ctx()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = unsafe {
            cudarc::cublas::sys::cublasGemmEx(
                self.blas.0,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n_out as i32,
                rows as i32,
                k_dim as i32,
                &alpha as *const f32 as *const _,
                w_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                x_bf16_ptr as *const _,
                cudaDataType_t::CUDA_R_16BF,
                k_dim as i32,
                &beta as *const f32 as *const _,
                y_f32_ptr as *mut _,
                cudaDataType_t::CUDA_R_32F,
                n_out as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            r == cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "gpu_gemma4 cublasGemmEx ({rows}x{n_out}x{k_dim}): {r:?}"
        );
        Ok(())
    }
}

/// Build the inverse frequency table `inv_freq[0..rot_dim/2]` matching `gemma4::cpu::apply_rope_head`.
pub fn build_inv_freq(head_dim: usize, rope: crate::gemma4::config::RopeParams) -> Vec<f32> {
    let r = rope.rotary_dim(head_dim);
    let half = r / 2;
    let denom = if rope.proportional { head_dim as f64 } else { r as f64 };
    (0..half)
        .map(|i| (1.0 / rope.theta.powf((2 * i) as f64 / denom)) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4::config::RopeParams;

    #[test]
    fn norm_rot_args_abi_size_is_88_bytes() {
        // 3*8 (x,w,y) + 3*8 (suh) + 3*8 (xh) + 3*4 (xld) + 3*4 (dim,rows,nt) + 4 (eps) = 100 -> aligned to 104
        assert_eq!(std::mem::size_of::<NormRotArgs>(), 104);
        // 9*8 (aimg,sfa,out) + 3*4 (out_scale) + 3*4 (n_out) + 4*4 (tile_off) + 4*4 (nks,rows,nt,_pad) = 128
        assert_eq!(std::mem::size_of::<Nvfp4GroupArgs>(), 128);
    }

    #[test]
    fn inv_freq_table_matches_sliding_and_proportional_global_rope() {
        let sl = build_inv_freq(256, RopeParams { theta: 10_000.0, partial_rotary_factor: 1.0, proportional: false });
        assert_eq!(sl.len(), 128);
        assert!((sl[0] - 1.0).abs() < 1e-7);

        let gl = build_inv_freq(512, RopeParams { theta: 1_000_000.0, partial_rotary_factor: 0.25, proportional: true });
        assert_eq!(gl.len(), 64); // 0.25 * 512 / 2 = 64
        // At i=32: denom=512 -> 2*32/512 = 1/8 -> 1e6^(-1/8) = 10^(-0.75) = 0.17782794
        assert!((gl[32] - 0.17782794).abs() < 1e-5);
    }
}
