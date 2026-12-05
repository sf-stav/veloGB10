//! `kimi31::gpu` — `gpu_kimi31` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake,
//! PDL launch wrapper, and unified EXL3 (MCG + MUL1) / BF16 / MXFP4 weight loader & dispatch.

pub mod stage;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

static GLOBAL: OnceLock<Kimi31Kernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "kimi31_kernel_build_id",
    // 00_common
    "k31_rmsnorm_bf16",
    "k31_layernorm_bf16",
    "k31_situ_mul_bf16",
    "k31_sigmoid_gate_elemwise_bf16",
    "k31_bf16_add_inplace",
    "k31_bf16_add_slice_inplace",
    "k31_bf16_to_f32",
    "k31_f32_to_bf16",
    "k31_embed_gather_bf16",
    "k31_argmax_bf16",
    "k31_topk64_bf16",
    "k31_apply_penalties_sparse",
    "k31_apply_schema_mask",
    // 10_exl3_mcg_mul1
    "k31_exl3_prep_h128",
    "k31_exl3_prep_h128_qkvgf",
    "k31_exl3_post_h128",
    "k31_exl3_dense_gemm",
    "k31_exl3_dense_gemm_k6",
    "k31_exl3_dense_k6_fast",
    "k31_exl3_dense_k6_fast_qkvgf",
    "k31_exl3_dense_gemm_m64",
    "k31_exl3_moe_prep_in",
    "k31_exl3_moe_prep_w13",
    "k31_exl3_moe_proj",
    "k31_exl3_moe_w13_proj",
    "k31_exl3_moe_plan",
    "k31_exl3_moe_w13_grouped",
    "k31_exl3_moe_w2_grouped",
    "k31_exl3_moe_w13_grouped_k2",
    "k31_exl3_moe_w2_grouped_k2",
    "k31_exl3_moe_situ_prep_w2",
    "k31_exl3_moe_post_reduce",
    "k31_bf16_gemm",
    "k31_bf16_gemm_m8",
    "k31_bf16_gemm_m16",
    "k31_mxfp4_moe_proj",
    // 20_attnres
    "k31_attnres_mix_norm",
    // 30_kda
    "k31_kda_conv1d_silu",
    "k31_kda_conv1d_silu_qkv",
    "k31_kda_recurrent",
    "k31_kda_o_norm_sigmoid",
    "k31_kda_rollback_all",
    // 40_dsa
    "k31_dsa_prep_kv",
    "k31_dsa_prep_kv_bf12",
    "k31_dsa_indexer_prep",
    "k31_dsa_indexer_score",
    "k31_dsa_select_topk",
    "k31_dsa_absorb_q",
    "k31_dsa_sparse_attn",
    "k31_dsa_sparse_attn_bf12",
    "k31_dsa_sparse_attn_mh_split",
    "k31_dsa_sparse_attn_mh_split_bf12",
    "k31_dsa_sparse_attn_reduce",
    "k31_dsa_project_v_gate",
    // 50_moe_router
    "k31_moe_router_topk",
    // 60_moonvit
    "k31_gelu_tanh_bf16",
    "k31_vision_splice_bf16",
    // 70_dspark
    "k31_dspark_tap_add_bf16",
    "k31_dspark_slice_cols_bf16",
    "k31_dspark_rmsnorm_bf16",
    "k31_dspark_qknorm_rope_bf16",
    "k31_dspark_qknorm_rope_ptr_bf16",
    "k31_dspark_ring_store_v_bf16",
    "k31_dspark_ring_store_v_ptr_bf16",
    "k31_dspark_swa_attn_bf16",
    "k31_dspark_swa_attn_ptr_bf16",
    "k31_dspark_swiglu_bf16",
    "k31_dspark_add_bf16",
    "k31_dspark_add_argmax_bf16",
    "k31_dspark_add_topk64_bf16",
    "k31_dspark_shortlist_markov_bf16",
    "k31_dspark_markov_chain_rank0_bf16",
    "k31_bf16_transpose",
    "k31_dspark_confidence_bf16",
];

pub struct KArgs {
    vals: [u64; 32],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 32], len: 0 }
    }
}

impl KArgs {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn v<T: Copy>(&mut self, v: T) -> &mut Self {
        debug_assert!(std::mem::size_of::<T>() <= 8 && self.len < self.vals.len());
        let mut word = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                &v as *const T as *const u8,
                &mut word as *mut u64 as *mut u8,
                std::mem::size_of::<T>(),
            );
        }
        self.vals[self.len] = word;
        self.len += 1;
        self
    }

    #[inline]
    fn ptrs(&mut self) -> ([*mut c_void; 32], usize) {
        let mut out = [std::ptr::null_mut(); 32];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

#[inline]
pub fn dp<T>(s: &cudarc::driver::CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

pub struct Kimi31Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: sys::CUstream,
    pub aux_stream: sys::CUstream,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
}
unsafe impl Send for Kimi31Kernels {}
unsafe impl Sync for Kimi31Kernels {}

impl Kimi31Kernels {
    pub fn global(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let loaded = Self::load(dev)?;
        let _ = GLOBAL.set(loaded);
        Ok(GLOBAL.get().expect("GLOBAL initialized"))
    }

    pub fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_KIMI31).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_kimi31: {e}"))?;
        let mut funcs = HashMap::new();
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_kimi31::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_kimi31 cuStreamCreate: {sr:?}");

        let mut aux_st: sys::CUstream = std::ptr::null_mut();
        let ar = unsafe { sys::cuStreamCreate(&mut aux_st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(ar == sys::CUresult::CUDA_SUCCESS && !aux_st.is_null(), "gpu_kimi31 aux cuStreamCreate: {ar:?}");

        let mut ev_fork: sys::CUevent = std::ptr::null_mut();
        let mut ev_join: sys::CUevent = std::ptr::null_mut();
        let ef = unsafe { sys::cuEventCreate(&mut ev_fork, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        let ej = unsafe { sys::cuEventCreate(&mut ev_join, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(ef == sys::CUresult::CUDA_SUCCESS && ej == sys::CUresult::CUDA_SUCCESS, "gpu_kimi31 cuEventCreate: {ef:?}/{ej:?}");

        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: st,
            aux_stream: aux_st,
            ev_fork,
            ev_join,
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("kimi31_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_kimi31 build id {got:016x} != binary {want:016x} (stale PTX)");
        Ok(me)
    }

    pub fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream, name, grid, block, smem, args)
    }

    pub fn launch_on(
        &self,
        stream: sys::CUstream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self
            .funcs
            .get(name)
            .ok_or_else(|| anyhow!("gpu_kimi31: unknown kernel {name}"))?;
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let (mut ptrs, _) = args.ptrs();
        let r = unsafe {
            sys::cuLaunchKernel(
                f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                stream,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel({name}): {r:?}");
        Ok(())
    }

    /// Fork `aux_stream` from `self.stream` (CUDA-Graph-capture native fork!).
    pub fn fork_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_fork, self.stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_fork): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.aux_stream, self.ev_fork, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(aux, ev_fork): {r1:?}");
        Ok(())
    }

    /// Join `aux_stream` back into `self.stream` (CUDA-Graph-capture native join!).
    pub fn join_aux(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_join, self.aux_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_join): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.stream, self.ev_join, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(main, ev_join): {r1:?}");
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        crate::host_wait::stream_wait(self.stream).map_err(|e| anyhow!("gpu_kimi31 stream_wait: {e:?}"))
    }

    pub fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let r = unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async: {r:?}");
        Ok(())
    }

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync_v2: {r:?}");
        Ok(())
    }

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))?;
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync_v2: {r:?}");
        Ok(())
    }
}
