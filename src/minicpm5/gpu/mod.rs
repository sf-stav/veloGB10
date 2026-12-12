//! `minicpm5::gpu` — Blackwell `sm_121a` PTX loader (`gpu_minicpm5.ptx`), always-on PDL
//! (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`), `KERNEL_BUILD_ID` handshake,
//! dual-stream compute + DWarp side-stream overlap, bounded LRU `GraphCache`, UMA `mem`
//! pressure governor, and `ShardReader`-backed parallel weight loader.

pub mod graph;
pub mod mem;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

static GLOBAL: OnceLock<MiniCpm5Kernels> = OnceLock::new();

/// Exact 16-byte ABI mirror of `Mc5MoeTile` in `kernels/gpu_minicpm5/00_abi.cuh`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mc5MoeTile {
    pub expert_id: i32,
    pub tok_off: i32,
    pub tok_cnt: i32,
    pub blk_mask: i32,
}
const _: () = assert!(std::mem::size_of::<Mc5MoeTile>() == 16);

/// All 70 `__global__` kernels compiled in `kernels/gpu_minicpm5.cu` -> `src/ptx/gpu_minicpm5.ptx`.
pub const FNS: &[&str] = &[
    "mc5_kernel_build_id",
    // 10_norms_rope.cuh
    "mc5_rmsnorm_f32_to_bf16",
    "mc5_res_add_rmsnorm",
    "mc5_res_add_bf16_rmsnorm",
    "mc5_embed_lookup",
    "mc5_swiglu_packed_f32_to_bf16",
    "mc5_f32_to_bf16",
    "mc5_bf16_to_f32",
    "mc5_add_f32",
    "mc5_capture_tap_bf16",
    "mc5_rmsnorm_bf16_to_bf16",
    "mc5_res_add_f32_to_bf16_rmsnorm",
    "mc5_res_add_bf16_to_bf16_rmsnorm",
    "mc5_capture_tap_bf16_direct",
    // 20_dense_gemm.cuh
    "mc5_fp8_b32_dec_ks1",
    "mc5_fp8_b32_dec_ks2",
    "mc5_fp8_b32_dec_ks4",
    "mc5_fp8_b32_dec_ks8",
    "mc5_fp8_b32_dec_sk",
    "mc5_fp8_b32_wide",
    "mc5_quant_x_bf16_to_e4m3_b128",
    "mc5_fp8_b32_wide_w8a8",
    "mc5_bf12_dec_ks1",
    "mc5_bf12_dec_ks2",
    "mc5_bf12_dec_ks4",
    "mc5_bf12_dec_ks8",
    "mc5_bf12_dec_sk",
    "mc5_bf12_wide",
    "mc5_bf16_dec_ks1",
    "mc5_bf16_dec_ks2",
    "mc5_bf16_dec_ks4",
    "mc5_bf16_dec_ks8",
    "mc5_bf16_dec_sk",
    "mc5_bf16_wide",
    "mc5_nvfp4_b32_dec_ks1",
    "mc5_nvfp4_b32_dec_ks2",
    "mc5_nvfp4_b32_dec_ks4",
    "mc5_nvfp4_b32_dec_ks8",
    "mc5_nvfp4_b32_dec_sk",
    "mc5_nvfp4_b32_wide",
    // 30_attn_sealkv.cuh
    "mc5_qkv_split_rope_kv_bf16",
    "mc5_qkv_split_rope_kv_sealkv",
    "mc5_sealkv_seal_blocks_k4v2",
    "mc5_sealkv_seal_blocks_k2v2",
    "mc5_attn_combine_gated",
    "mc5_attn_gqa_tc_bf16",
    "mc5_attn_fa2_tc_bf16",
    "mc5_attn_gqa_tc_sealkv_k4v2",
    "mc5_attn_fa2_tc_sealkv_k4v2",
    "mc5_attn_gqa_tc_sealkv_k2v2",
    "mc5_attn_fa2_tc_sealkv_k2v2",
    "mc5_sealkv_dequant_rot_k4v2",
    "mc5_sealkv_dequant_rot_k2v2",
    "mc5_attn_prefill_gqa_tc_bf16",
    "mc5_attn_prefill_gqa_tc_sealkv_rot",
    "mc5_attn_dec_bf16",
    "mc5_kv_relocate_slots",
    // 40_router_dynep.cuh
    "mc5_router_proj_f32",
    "mc5_router_proj_f32_wide",
    "mc5_router_proj_f32_dec",
    "mc5_router_sigmoid_topk",
    "mc5_router_sigmoid_topk_warp32",
    "mc5_moe_plan_tiles",
    "mc5_moe_weighted_combine_shared",
    "mc5_q1615_finalize_shared",
    // 45_moe_tfq5.cuh
    "mc5_tfq5_gu_part",
    "mc5_tfq5_gu_epilogue",
    "mc5_tfq5_down",
    "mc5_tfq5_prep_gu_fp8",
    "mc5_tfq5_gu_swiglu_wide_fp8",
    "mc5_tfq5_gu_wide_fp8",
    "mc5_tfq5_gu_epilogue_fp8",
    "mc5_tfq5_down_wide_fp8",
    "mc5_tfq5_down_wide_fp8_q1615",
    "mc5_bf16_moe_gu_swiglu",
    "mc5_bf16_moe_down",
    // 50_dwarp.cuh
    "mc5_dwarp_encode_sampling",
    "mc5_dwarp_block_in",
    "mc5_dwarp_ctx_kv_write",
    "mc5_dwarp_blk_qkv_neox",
    "mc5_dwarp_attn_gqa_tc",
    "mc5_dwarp_attn_general",
    "mc5_dwarp_trilinear_prep",
    "mc5_dwarp_markov_decode_batch",
    // 60_sample_verify.cuh
    "mc5_hist_clear",
    "mc5_hist_bump",
    "mc5_apply_penalties_batch",
    "mc5_vp_argmax_row",
    "mc5_vp_top_s_extract_batch",
    "mc5_dwarp_top_s_extract",
];

#[derive(Default)]
pub struct KArgs {
    slots: Vec<[u8; 8]>,
}

impl KArgs {
    pub fn new() -> Self {
        Self { slots: Vec::with_capacity(24) }
    }
    #[inline]
    pub fn ptr(&mut self, p: u64) -> &mut Self {
        self.slots.push(p.to_ne_bytes());
        self
    }
    #[inline]
    pub fn i32(&mut self, v: i32) -> &mut Self {
        let mut s = [0u8; 8];
        s[..4].copy_from_slice(&v.to_ne_bytes());
        self.slots.push(s);
        self
    }
    #[inline]
    pub fn u32(&mut self, v: u32) -> &mut Self {
        let mut s = [0u8; 8];
        s[..4].copy_from_slice(&v.to_ne_bytes());
        self.slots.push(s);
        self
    }
    #[inline]
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.slots.push(v.to_ne_bytes());
        self
    }
    #[inline]
    pub fn f32(&mut self, v: f32) -> &mut Self {
        let mut s = [0u8; 8];
        s[..4].copy_from_slice(&v.to_ne_bytes());
        self.slots.push(s);
        self
    }
    fn ptrs(&mut self) -> Vec<*mut c_void> {
        self.slots.iter_mut().map(|s| s.as_mut_ptr() as *mut c_void).collect()
    }
}

pub struct MiniCpm5Kernels {
    ctx: sys::CUcontext,
    _module: sys::CUmodule,
    funcs: HashMap<&'static str, sys::CUfunction>,
    pub stream: sys::CUstream,
    pub side_stream: sys::CUstream,
    ev_tap: sys::CUevent,
    ev_side: sys::CUevent,
    pub pdl: bool,
}

unsafe impl Send for MiniCpm5Kernels {}
unsafe impl Sync for MiniCpm5Kernels {}

impl MiniCpm5Kernels {
    pub fn get(dev: &Arc<CudaDevice>) -> Result<&'static Self> {
        if let Some(k) = GLOBAL.get() {
            return Ok(k);
        }
        let built = Self::load(dev)?;
        let _ = GLOBAL.set(built);
        Ok(GLOBAL.get().expect("MiniCpm5Kernels OnceLock"))
    }

    pub fn preload(dev: &Arc<CudaDevice>) -> Result<()> {
        let _ = Self::get(dev)?;
        Ok(())
    }

    fn load(dev: &Arc<CudaDevice>) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("mc5 ctx bind: {e}"))?;

        let ptx_c = CString::new(crate::ptx_embed::GPU_MINICPM5)
            .map_err(|_| anyhow!("GPU_MINICPM5 contains interior NUL"))?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        let r = unsafe { sys::cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const c_void) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS && !module.is_null(), "cuModuleLoadData gpu_minicpm5: {r:?}");

        let mut funcs = HashMap::with_capacity(FNS.len());
        for &name in FNS {
            let cname = CString::new(name)?;
            let mut f: sys::CUfunction = std::ptr::null_mut();
            let rf = unsafe { sys::cuModuleGetFunction(&mut f, module, cname.as_ptr()) };
            ensure!(rf == sys::CUresult::CUDA_SUCCESS && !f.is_null(), "gpu_minicpm5 missing `{name}`: {rf:?}");
            funcs.insert(name, f);
        }

        let mut stream: sys::CUstream = std::ptr::null_mut();
        let mut side_stream: sys::CUstream = std::ptr::null_mut();
        let mut ev_tap: sys::CUevent = std::ptr::null_mut();
        let mut ev_side: sys::CUevent = std::ptr::null_mut();
        unsafe {
            ensure!(sys::cuStreamCreate(&mut stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) == sys::CUresult::CUDA_SUCCESS, "cuStreamCreate");
            ensure!(sys::cuStreamCreate(&mut side_stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) == sys::CUresult::CUDA_SUCCESS, "cuStreamCreate side");
            ensure!(sys::cuEventCreate(&mut ev_tap, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) == sys::CUresult::CUDA_SUCCESS, "cuEventCreate");
            ensure!(sys::cuEventCreate(&mut ev_side, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) == sys::CUresult::CUDA_SUCCESS, "cuEventCreate side");
        }

        let me = Self { ctx, _module: module, funcs, stream, side_stream, ev_tap, ev_side, pdl: true };

        // Handshake KERNEL_BUILD_ID (guards against stale PTX!)
        let d_id: CudaSlice<u64> = dev.alloc_zeros(1)?;
        let mut ka = KArgs::new();
        ka.ptr(*d_id.device_ptr());
        me.launch("mc5_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, &mut ka)?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&d_id)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_minicpm5 KERNEL_BUILD_ID {got:016x} != binary {want:016x} (stale PTX!)");
        Ok(me)
    }

    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("mc5 ctx bind: {e}"))
    }

    pub fn launch_on(
        &self,
        st: sys::CUstream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_minicpm5::{name} not loaded"))?;
        self.bind_ctx()?;
        let mut p = args.ptrs();
        if self.pdl {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2,
                blockDimX: block.0, blockDimY: block.1, blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: st,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_minicpm5 launch {name} {grid:?}: {r:?}");
        } else {
            let r = unsafe {
                sys::cuLaunchKernel(
                    f, grid.0, grid.1, grid.2, block.0, block.1, block.2,
                    smem, st, p.as_mut_ptr(), std::ptr::null_mut(),
                )
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_minicpm5 launch {name} {grid:?}: {r:?}");
        }
        Ok(())
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        self.launch_on(self.stream, name, grid, block, smem, args)
    }

    pub fn sync(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.stream).map_err(|e| anyhow!("mc5 stream_wait: {e}"))
    }

    pub fn sync_side(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.side_stream).map_err(|e| anyhow!("mc5 side stream_wait: {e}"))
    }

    pub fn signal_tap_ready(&self) -> Result<()> {
        unsafe {
            ensure!(sys::cuEventRecord(self.ev_tap, self.stream) == sys::CUresult::CUDA_SUCCESS, "cuEventRecord tap");
            ensure!(sys::cuStreamWaitEvent(self.side_stream, self.ev_tap, 0) == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent tap");
        }
        Ok(())
    }

    pub fn await_side_done(&self) -> Result<()> {
        unsafe {
            ensure!(sys::cuEventRecord(self.ev_side, self.side_stream) == sys::CUresult::CUDA_SUCCESS, "cuEventRecord side");
            ensure!(sys::cuStreamWaitEvent(self.stream, self.ev_side, 0) == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent side");
        }
        Ok(())
    }

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() { return Ok(()); }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(src);
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream)
        };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS,
            "mc5 htod_async(dst=0x{dst:x}, bytes={bytes}, len={}): {r:?}",
            src.len()
        );
        Ok(())
    }

    pub fn dtoh_sync<T: Default + Clone>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        self.sync()?;
        let mut out = vec![T::default(); n];
        if n > 0 {
            let r = unsafe {
                sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>())
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 dtoh_sync: {r:?}");
        }
        Ok(out)
    }

    pub fn memset_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "mc5 memset_async: {r:?}");
        Ok(())
    }
}
