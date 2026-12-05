//! `ergo::gpu` — Blackwell `sm_121a` PTX loader (`gpu_ergo.ptx`), always-on PDL
//! (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`), `KERNEL_BUILD_ID` handshake,
//! dual-stream compute + DSpark side-stream overlap, bounded LRU `GraphCache`, UMA `mem`
//! pressure governor, and `ShardReader`-backed parallel weight loader.

pub mod graph;
pub mod mem;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

static GLOBAL: OnceLock<ErgoKernels> = OnceLock::new();

/// All 91 `__global__` kernels compiled in `kernels/gpu_ergo.cu` -> `src/ptx/gpu_ergo.ptx`.
pub const FNS: &[&str] = &[
    "ergo_kernel_build_id",
    // 10_norms_res.cuh
    "ergo_embed_f32",
    "ergo_rmsnorm_f32_to_bf16",
    "ergo_post_norm_res_pre_norm",
    "ergo_relu2_f32_to_bf16",
    "ergo_shared_norm_add_f32",
    "ergo_f32_to_bf16",
    "ergo_bf16_to_f32",
    "ergo_add_f32",
    // 20_dense_gemm.cuh
    "ergo_dense_sk_reduce",
    "ergo_bf12_dec_ks1",
    "ergo_bf12_dec_ks2",
    "ergo_bf12_dec_ks4",
    "ergo_bf12_dec_ks8",
    "ergo_bf12_dec_sk",
    "ergo_bf12_wide",
    "ergo_bf16_dec_ks1",
    "ergo_bf16_dec_ks2",
    "ergo_bf16_dec_ks4",
    "ergo_bf16_dec_ks8",
    "ergo_bf16_wide",
    "ergo_mxfp8_gemm",
    "ergo_nvfp4_b32_dec_ks1",
    "ergo_nvfp4_b32_dec_ks2",
    "ergo_nvfp4_b32_dec_ks4",
    "ergo_nvfp4_b32_dec_ks8",
    "ergo_nvfp4_b32_dec_sk",
    "ergo_nvfp4_b32_wide",
    "ergo_apply_penalties",
    "ergo_vp_argmax_row",
    "ergo_hist_clear",
    "ergo_hist_bump",
    "ergo_apply_penalties_batch",
    "ergo_vp_top_s_extract_batch",
    // 30_attn.cuh
    "ergo_qk_norm_rope_kv_bf16",
    "ergo_qk_norm_rope_kv_bf12",
    "ergo_qk_norm_rope_kv_fp8",
    "ergo_attn_dec_bf16",
    "ergo_attn_dec_bf12",
    "ergo_attn_dec_fp8",
    "ergo_attn_combine",
    "ergo_attn_prefill_bf16",
    "ergo_attn_prefill_bf12",
    "ergo_attn_prefill_fp8",
    "ergo_attn_gqa8_tc_bf16",
    "ergo_attn_gqa8_tc_bf12",
    "ergo_attn_gqa8_tc_fp8",
    "ergo_attn_fa2_tc_bf16",
    "ergo_attn_fa2_tc_bf12",
    "ergo_attn_fa2_tc_fp8",
    "ergo_qk_norm_rope_kv_sealkv",
    "ergo_sealkv_seal_blocks_k4v2",
    "ergo_sealkv_seal_blocks_k2v2",
    "ergo_attn_combine_sealkv",
    "ergo_attn_gqa8_tc_sealkv_k4v2",
    "ergo_attn_fa2_tc_sealkv_k4v2",
    "ergo_attn_gqa8_tc_sealkv_k2v2",
    "ergo_attn_fa2_tc_sealkv_k2v2",
    "ergo_kv_copy_slots",
    "ergo_ulysses_pack_heads_bf16",
    "ergo_ulysses_unpack_heads_bf16",
    "ergo_sp_slice_f32",
    // 40_moe_mxfp4.cuh
    "ergo_router_proj_f32",
    "ergo_router_sigmoid_topk",
    "ergo_mx_act_quant",
    "ergo_mx_act_quant_p",
    "ergo_mx_build_plan_global",
    "ergo_mx_up_g1",
    "ergo_mx_down_g1",
    "ergo_mx_up_g2",
    "ergo_mx_down_g2",
    "ergo_mx_up_g3",
    "ergo_mx_down_g3",
    "ergo_mx_up_g4",
    "ergo_mx_down_g4",
    "ergo_mx_plan_w",
    "ergo_mx_up_w",
    "ergo_mx_down_w",
    "ergo_expert_out_norm_bf16",
    "ergo_expert_weighted_combine",
    "ergo_inner_tp_sqsum",
    "ergo_inner_tp_norm_combine_sharded",
    "ergo_router_topk_and_plan_global",
    "ergo_expert_norm_combine_fused",
    // 45_moe_tfq5.cuh
    "ergo_tfq5_prep_up_x",
    "ergo_tfq5_up_g1",
    "ergo_tfq5_up_g2",
    "ergo_tfq5_up_g1_sk2",
    "ergo_tfq5_up_sk2_epilogue",
    "ergo_tfq5_down_g1",
    "ergo_tfq5_down_g2",
    "ergo_tfq5_up_w_fp8",
    "ergo_tfq5_down_w_fp8",
    "ergo_tfq5_up_w_fp16",
    "ergo_tfq5_down_w_fp16",
    // 50_dspark.cuh
    "ergo_dspark_ctx_kv_write",
    "ergo_dspark_blk_qkv_neox",
    "ergo_dspark_attn_swa",
    "ergo_dspark_attn_gqa8_tc",
    "ergo_dspark_silu_mul_bf16",
    "ergo_dspark_markov_add_full",
    "ergo_dspark_top_s_extract",
    "ergo_dspark_shortlist_argmax",
    "ergo_dspark_markov_shortlist",
    "ergo_dspark_confidence",
    "ergo_dspark_vp_residual",
    "ergo_dspark_ctx_kv_write_all5",
    "ergo_dspark_blk_qkv_packed_neox",
    "ergo_dspark_swiglu_packed_bf16",
    "ergo_dspark_top_s_batch_pack",
    "ergo_dspark_chain8_gpu",
];

// ---- Exact `#[repr(C)]` ABI mirrors of `kernels/gpu_ergo/40_moe_mxfp4.cuh` --

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoMxUpArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub xq: u64,
    pub xs: u64,
    pub ids: u64,
    pub hq: u64,
    pub hs: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub nkb: i32,
    pub slice: i32,
    pub ldx: i32,
    pub ldxs: i32,
    pub ldh: i32,
    pub ldhs: i32,
    pub pad0: i32,
    pub pad1: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoMxUpArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoMxDownArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub hq: u64,
    pub hs: u64,
    pub ids: u64,
    pub route_out: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub nkb: i32,
    pub dim: i32,
    pub ldh: i32,
    pub ldhs: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoMxDownArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoMxPlanWArgs {
    pub ids: u64,
    pub cnt: u64,
    pub off: u64,
    pub list: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub slot_of_e: u64,
    pub owner_of_e: u64,
    pub mirror_of_e: u64,
    pub route_local_slot: u64,
    pub rows: i32,
    pub top_k: i32,
    pub e_first: i32,
    pub n_local: i32,
    pub max_tiles: i32,
    pub tt: i32,
    pub my_rank: i32,
    pub world: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoMxPlanWArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoMxWideArgs {
    pub w: u64,
    pub e_stride: u64,
    pub mt_stride: u64,
    pub aq: u64,
    pub as_: u64,
    pub list: u64,
    pub off: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub hq: u64,
    pub hs: u64,
    pub route_out: u64,
    pub top_k: i32,
    pub nkb: i32,
    pub slice: i32,
    pub dim: i32,
    pub lda: i32,
    pub ldas: i32,
    pub ldh: i32,
    pub ldhs: i32,
}

// ---- Exact `#[repr(C)]` ABI mirrors of `kernels/gpu_ergo/45_moe_tfq5.cuh` ---

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoTfq5PrepUpXArgs {
    pub up_su: u64,
    pub x_bf16: u64,
    pub plan: u64,
    pub x_rot: u64,
    pub x_scale: u64,
    pub top_k: i32,
    pub hidden: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoTfq5PrepUpXArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoTfq5UpArgs {
    pub up_w: u64,
    pub up_scales: u64,
    pub up_sv: u64,
    pub down_su: u64,
    pub lut_fp16: u64,
    pub x_rot: u64,
    pub x_scale: u64,
    pub plan: u64,
    pub act_rot: u64,
    pub act_scale: u64,
    pub up_w_stride: u64,
    pub top_k: i32,
    pub hidden: i32,
    pub moe_ns: i32,
    pub rate_x2: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoTfq5UpArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoTfq5DownArgs {
    pub down_w: u64,
    pub down_scales: u64,
    pub down_sv: u64,
    pub lut_fp16: u64,
    pub act_rot: u64,
    pub act_scale: u64,
    pub plan: u64,
    pub route_out: u64,
    pub dn_w_stride: u64,
    pub top_k: i32,
    pub hidden: i32,
    pub moe_ns: i32,
    pub rate_x2: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoTfq5DownArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ErgoTfq5WideArgs {
    pub w: u64,
    pub scales: u64,
    pub su: u64,
    pub sv: u64,
    pub next_su: u64,
    pub lut: u64,
    pub inp: u64,
    pub inp_scale: u64,
    pub list: u64,
    pub off: u64,
    pub tile_e: u64,
    pub tile_s: u64,
    pub n_tiles: u64,
    pub out: u64,
    pub out_scale: u64,
    pub w_stride: u64,
    pub top_k: i32,
    pub n_out: i32,
    pub k_in: i32,
    pub rate_x2: i32,
}
const _: () = assert!(std::mem::size_of::<ErgoTfq5WideArgs>() == 144);

#[inline]
pub fn dp<T>(s: &CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

/// Zero-allocation stack kernel argument builder (up to 32 arguments, supports by-value structs).
pub struct KArgs {
    storage: [u8; 512],
    offsets: [usize; 32],
    count: usize,
    cursor: usize,
}

impl KArgs {
    pub fn new() -> Self {
        Self {
            storage: [0u8; 512],
            offsets: [0; 32],
            count: 0,
            cursor: 0,
        }
    }

    pub fn v<T: Copy>(&mut self, val: T) -> &mut Self {
        let align = std::mem::align_of::<T>().max(1);
        let size = std::mem::size_of::<T>();
        let off = (self.cursor + align - 1) & !(align - 1);
        assert!(self.count < 32 && off + size <= self.storage.len(), "KArgs overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&val as *const T) as *const u8,
                self.storage.as_mut_ptr().add(off),
                size,
            );
        }
        self.offsets[self.count] = off;
        self.count += 1;
        self.cursor = off + size;
        self
    }

    fn ptrs(&mut self) -> ([*mut c_void; 32], usize) {
        let mut out = [std::ptr::null_mut(); 32];
        let base = self.storage.as_mut_ptr();
        for i in 0..self.count {
            out[i] = unsafe { base.add(self.offsets[i]) as *mut c_void };
        }
        (out, self.count)
    }
}

impl Default for KArgs {
    fn default() -> Self {
        Self::new()
    }
}

pub struct ErgoKernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    /// Primary blocking compute stream (AGENTS §2.1: never stream 0).
    pub stream: std::cell::Cell<sys::CUstream>,
    /// Secondary blocking side stream for overlapping DSpark commit KV projection with target verify.
    pub side_stream: sys::CUstream,
    pub ev_tap_ready: sys::CUevent,
    pub ev_side_done: sys::CUevent,
    pub ev_graph_fork: sys::CUevent,
    pub ev_graph_join: sys::CUevent,
    pub pdl: std::cell::Cell<bool>,
}
unsafe impl Send for ErgoKernels {}
unsafe impl Sync for ErgoKernels {}

impl ErgoKernels {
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
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ergo ctx bind: {e}"))?;
        let ptx = CString::new(crate::ptx_embed::GPU_ERGO).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_ergo: {e}"))?;
        let mut funcs = HashMap::with_capacity(FNS.len());
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_ergo::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }

        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_ergo cuStreamCreate: {sr:?}");

        let mut side: sys::CUstream = std::ptr::null_mut();
        let sr2 = unsafe { sys::cuStreamCreate(&mut side, 0) };
        ensure!(sr2 == sys::CUresult::CUDA_SUCCESS && !side.is_null(), "gpu_ergo side stream: {sr2:?}");

        let mut ev1: sys::CUevent = std::ptr::null_mut();
        let mut ev2: sys::CUevent = std::ptr::null_mut();
        let mut ev3: sys::CUevent = std::ptr::null_mut();
        let mut ev4: sys::CUevent = std::ptr::null_mut();
        let efl = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        ensure!(unsafe { sys::cuEventCreate(&mut ev1, efl) } == sys::CUresult::CUDA_SUCCESS, "ev1");
        ensure!(unsafe { sys::cuEventCreate(&mut ev2, efl) } == sys::CUresult::CUDA_SUCCESS, "ev2");
        ensure!(unsafe { sys::cuEventCreate(&mut ev3, efl) } == sys::CUresult::CUDA_SUCCESS, "ev3");
        ensure!(unsafe { sys::cuEventCreate(&mut ev4, efl) } == sys::CUresult::CUDA_SUCCESS, "ev4");

        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: std::cell::Cell::new(st),
            side_stream: side,
            ev_tap_ready: ev1,
            ev_side_done: ev2,
            ev_graph_fork: ev3,
            ev_graph_join: ev4,
            pdl: std::cell::Cell::new(true),
        };

        // KERNEL_BUILD_ID handshake
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("ergo_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(
            got == want,
            "gpu_ergo kernel build id {got:016x} != binary {want:016x} (stale PTX)"
        );
        Ok(me)
    }

    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ergo ctx bind: {e}"))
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
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_ergo::{name} not loaded"))?;
        self.bind_ctx()?;
        let (mut p, _) = args.ptrs();
        if self.pdl.get() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue {
                    programmaticStreamSerializationAllowed: 1,
                },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: st,
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_ergo launch {name} {grid:?}: {r:?}");
        } else {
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
                    st,
                    p.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "gpu_ergo launch {name} {grid:?}: {r:?}");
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
        self.launch_on(self.stream.get(), name, grid, block, smem, args)
    }

    /// Synchronize the primary compute stream using `crate::host_wait::stream_wait` (spin-sleep, zero CPU burn).
    pub fn sync(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.stream.get())
            .map_err(|e| anyhow!("ergo stream_wait: {e}"))
    }

    pub fn sync_side(&self) -> Result<()> {
        self.bind_ctx()?;
        crate::host_wait::stream_wait(self.side_stream)
            .map_err(|e| anyhow!("ergo side stream_wait: {e}"))
    }

    /// Signal the side stream that DSpark tap buffer is populated.
    pub fn signal_tap_ready(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_tap_ready, self.stream.get()) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord tap_ready: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.side_stream, self.ev_tap_ready, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent tap_ready: {r1:?}");
        Ok(())
    }

    /// Make primary compute stream wait for overlapped DSpark commit KV projection to finish.
    pub fn await_side_done(&self) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_side_done, self.side_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord side_done: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.stream.get(), self.ev_side_done, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent side_done: {r1:?}");
        Ok(())
    }

    /// CUDA-Graph-safe fork: put `side_stream` into DAG dependency on `st` (concurrent branch).
    pub fn fork_side_on(&self, st: sys::CUstream) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_graph_fork, st) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord graph_fork: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.side_stream, self.ev_graph_fork, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent graph_fork: {r1:?}");
        Ok(())
    }

    /// CUDA-Graph-safe join: make `st` wait for `side_stream`'s concurrent branch to complete.
    pub fn join_side_on(&self, st: sys::CUstream) -> Result<()> {
        let r0 = unsafe { sys::cuEventRecord(self.ev_graph_join, self.side_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord graph_join: {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(st, self.ev_graph_join, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent graph_join: {r1:?}");
        Ok(())
    }

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                src.as_ptr() as *const c_void,
                std::mem::size_of_val(src),
                self.stream.get(),
            )
        };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "ergo htod_async: {r:?}");
        Ok(())
    }

    pub fn dtoh_sync<T: Default + Clone>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        self.sync()?;
        let mut out = vec![T::default(); n];
        if n > 0 {
            let r = unsafe {
                sys::cuMemcpyDtoH_v2(
                    out.as_mut_ptr() as *mut c_void,
                    src,
                    n * std::mem::size_of::<T>(),
                )
            };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "ergo dtoh_sync: {r:?}");
        }
        Ok(out)
    }

    pub fn memset_zero_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "ergo memset_zero_async: {r:?}");
        Ok(())
    }

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "ergo dtod_async: {r:?}");
        Ok(())
    }
}
