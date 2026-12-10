//! `kimi31::gpu` — `gpu_kimi31` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake,
//! PDL launch wrapper, and unified EXL3 (MCG + MUL1) / BF16 / MXFP4 weight loader & dispatch.

pub mod stage;
pub mod vmm;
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
    "k31_pack_topk_ar",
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
    // 12_nvfp4_dense
    "k31_nv4_gemm",
    "k31_nv4_gemm_ks4",
    "k31_nv4_gemm_ks8",
    "k31_nv4_kda_qkvg",
    "k31_nv4_gemm_pf",
    "k31_nv4_quant_x_omma",
    "k31_nv4_gemm_pf_omma",
    "k31_bf16_to_f16_pow2_scaled",
    "k31_nv4_gemm_f16",
    "k31_nv4_gemm_ks4_f16",
    "k31_nv4_gemm_ks8_f16",
    "k31_nv4_mseg6_f16",
    "k31_nv4_gemm_f16_m32",
    "k31_nv4_mseg6_f16_m32",
    "k31_nv4_gemm_ks4_f16_m32",
    "k31_nv4_gemm_ks8_f16_m32",
    // 14_bf12_gemm
    "k31_bf12_gemm_ks1",
    "k31_bf12_gemm_ks4",
    "k31_bf12_gemm_ks8",
    "k31_bf12_gemm_pf",
    // 15_tfq5_moe
    "k31_tfq5_moe_plan_dec",
    "k31_tfq5_moe_prep_w13",
    "k31_tfq5_moe_w13_grouped",
    "k31_tfq5_moe_situ_prep_w2",
    "k31_tfq5_moe_w2_grouped",
    "k31_tfq5_moe_post_reduce",
    "k31_tfq5_moe_post_reduce_bf16",
    "k31_tfq5_moe_plan_w64",
    "k31_tfq5_moe_prep_w13_fp8",
    "k31_tfq5_moe_w13_narrow_fp8",
    "k31_tfq5_moe_w13_wide_fp8",
    "k31_tfq5_moe_situ_prep_w2_fp8",
    "k31_tfq5_moe_w2_narrow_fp8",
    "k31_tfq5_moe_w2_wide_fp8",
    "k31_tfq5_moe_plan_w64_sb",
    "k31_tfq5_moe_prep_w13_fp8_sb",
    "k31_tfq5_moe_w13_narrow_fp8_sb",
    "k31_tfq5_moe_w13_wide_fp8_sb",
    "k31_tfq5_moe_situ_prep_w2_fp8_sb",
    "k31_tfq5_moe_w2_narrow_fp8_q1417_sb",
    "k31_tfq5_moe_w2_wide_fp8_q1417_sb",
    "k31_q1417_to_bf16_zero",
    "k31_tfq5_moe_w2_narrow_fp8_f16x2_sb",
    "k31_tfq5_moe_w2_wide_fp8_f16x2_sb",
    "k31_f16_to_bf16_zero",
    // 20_attnres
    "k31_attnres_mix_norm",
    // 30_kda
    "k31_kda_conv1d_silu",
    "k31_kda_conv1d_silu_qkv",
    "k31_kda_conv1d_silu_qkv_packed",
    "k31_kda_recurrent",
    "k31_kda_recurrent_packed",
    "k31_kda_o_norm_sigmoid",
    "k31_kda_rollback_all",
    "k31_kda_snap_pack_i8",
    "k31_kda_snap_unpack_i8",
    "k31_kda_wy_prep",
    "k31_kda_wy_update_conv_hist",
    "k31_kda_wy_intra",
    "k31_kda_wy_inter",
    "k31_kda_wy_final",
    "k31_kda_tree_dfs_decode",
    "k31_kda_commit_path_all",
    // 40_dsa
    "k31_dsa_prep_kv",
    "k31_dsa_prep_kv_bf12",
    "k31_dsa_prep_kv_nvfp4",
    "k31_dsa_indexer_prep",
    "k31_dsa_indexer_prep_i8",
    "k31_dsa_indexer_score",
    "k31_dsa_indexer_score_tc",
    "k31_dsa_indexer_score_tc_i8",
    "k31_dsa_indexer_score_tc_packed",
    "k31_dsa_indexer_score_tc_packed_i8",
    "k31_dsa_select_topk",
    "k31_dsa_select_topk_radix",
    "k31_dsa_select_topk_radix_packed",
    "k31_dsa_page_bounds_build",
    "k31_dsa_page_bounds_build_i8",
    "k31_dsa_page_ub",
    "k31_dsa_page_pick_seeds",
    "k31_dsa_indexer_score_tc_seed",
    "k31_dsa_indexer_score_tc_seed_i8",
    "k31_dsa_page_certify_prune",
    "k31_dsa_indexer_score_tc_pruned",
    "k31_dsa_indexer_score_tc_pruned_i8",
    "k31_dsa_select_topk_radix_pruned",
    "k31_dsa_quant_q_i8",
    "k31_dsa_indexer_score_tc_s8_64",
    "k31_dsa_indexer_score_tc_s8_128x128_db",
    "k31_dsa_indexer_score_tc_seed_s8",
    "k31_dsa_indexer_score_tc_pruned_s8_64",
    "k31_dsa_select_topk_tree",
    "k31_dsa_compact_tree_rows",
    "k31_dsa_absorb_q",
    "k31_dsa_sparse_attn",
    "k31_dsa_sparse_attn_bf12",
    "k31_dsa_sparse_attn_nvfp4",
    "k31_dsa_sparse_attn_mh_split",
    "k31_dsa_sparse_attn_mh_split_bf12",
    "k31_dsa_sparse_attn_mh_split_nvfp4",
    "k31_dsa_absorb_q_tc",
    "k31_dsa_project_v_gate_tc",
    "k31_dsa_sparse_attn_tc_bf16",
    "k31_dsa_sparse_attn_tc_bf12",
    "k31_dsa_sparse_attn_tc_nvfp4",
    "k31_dsa_sparse_attn_reduce",
    "k31_dsa_project_v_gate",
    // 50_moe_router
    "k31_moe_router_topk",
    "k31_moe_router_rankcast_prices",
    "k31_moe_router_topk_rankcast",
    // 60_moonvit
    "k31_gelu_tanh_bf16",
    "k31_gelu_exact_bf16",
    "k31_vision_splice_bf16",
    "k31_vision_zero_rows_bf16",
    "k31_moonvit_add_pos_bf16",
    "k31_moonvit_rmsnorm_bf16",
    "k31_moonvit_rope2d_split_bf16",
    "k31_moonvit_merge_2x2_bf16",
    "k31_moonvit_flash_attn_tc128_bf16",
    "k31_moonvit_flash_attn_generic_bf16",
    // 70_dspark
    "k31_dspark_tap_add_bf16",
    "k31_dspark_tap_add_slice_bf16",
    "k31_dspark_tap_add_slice_packed_bf16",
    "k31_dspark_pack_fc_rows_bf16",
    "k31_dspark_k_ingest_packed_bf16",
    "k31_dspark_v_ingest_packed_bf16",
    "k31_dspark_qknorm_rope_packed_bf16",
    "k31_dspark_swa_attn_packed_bf16",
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
    "k31_quant_rows_bf16_to_fp8",
    "k31_dspark_markov_chain_rank0_fp8",
    "k31_dspark_markov_chain_packed_fp8",
    "k31_bf16_transpose",
    "k31_dspark_confidence_bf16",
    "k31_dspark_k_ingest_archive_ptr_bf16",
    "k31_dspark_v_ingest_archive_ptr_bf16",
    "k31_dspark_freelong_select",
    "k31_dspark_freelong_pack_ring",
];

pub struct KArgs {
    vals: [u64; 48],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 48], len: 0 }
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
    fn ptrs(&mut self) -> ([*mut c_void; 48], usize) {
        let mut out = [std::ptr::null_mut(); 48];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

pub trait DevAddr {
    fn dev_addr(&self) -> u64;
}

impl<T> DevAddr for cudarc::driver::CudaSlice<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        *self.device_ptr()
    }
}

impl<T> DevAddr for vmm::WeightBuf<T> {
    #[inline]
    fn dev_addr(&self) -> u64 {
        self.device_ptr_u64()
    }
}

#[inline]
pub fn dp<S: DevAddr>(s: &S) -> u64 {
    s.dev_addr()
}

pub struct Kimi31Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: sys::CUstream,
    pub aux_stream: sys::CUstream,
    pub comm_stream: sys::CUstream,
    ev_fork: sys::CUevent,
    ev_join: sys::CUevent,
    ev_comp_done: [sys::CUevent; 2],
    ev_comm_done: [sys::CUevent; 2],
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
        // W3/W6/W8: Opt-in dynamic shared memory (> 48 KiB) for WY KDA prefill, 2-slot DFS Tree-KDA, & 128x128 INT8 DSA
        for &(name, smem_bytes) in &[
            ("k31_kda_wy_intra", 93_440i32),
            ("k31_kda_wy_inter", 49_664i32),
            ("k31_kda_wy_final", 49_152i32),
            ("k31_kda_tree_dfs_decode", 32_768i32),
            ("k31_dsa_indexer_score_tc_s8_128x128_db", 49_664i32),
        ] {
            if let Some(&f) = funcs.get(name) {
                let r = unsafe {
                    sys::cuFuncSetAttribute(
                        f,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_bytes,
                    )
                };
                ensure!(
                    r == sys::CUresult::CUDA_SUCCESS,
                    "cuFuncSetAttribute({name}, max_dynamic_smem={smem_bytes}): {r:?}"
                );
            }
        }
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_kimi31 cuStreamCreate: {sr:?}");

        let mut aux_st: sys::CUstream = std::ptr::null_mut();
        let ar = unsafe { sys::cuStreamCreate(&mut aux_st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(ar == sys::CUresult::CUDA_SUCCESS && !aux_st.is_null(), "gpu_kimi31 aux cuStreamCreate: {ar:?}");

        // W8-3: High-priority non-blocking RDMA communication stream for 2-microbatch prefill ping-pong!
        // Ensures 4-CTA/rail Q8_128 RS+AG immediately preempts onto 4-8 SMs while main_stream keeps 40+ SMs busy.
        let (mut lo_prio, mut hi_prio) = (0i32, 0i32);
        let pr = unsafe { sys::cuCtxGetStreamPriorityRange(&mut lo_prio, &mut hi_prio) };
        let mut comm_st: sys::CUstream = std::ptr::null_mut();
        let cr = if pr == sys::CUresult::CUDA_SUCCESS && hi_prio < lo_prio {
            unsafe {
                sys::cuStreamCreateWithPriority(
                    &mut comm_st,
                    sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                    hi_prio,
                )
            }
        } else {
            unsafe { sys::cuStreamCreate(&mut comm_st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) }
        };
        ensure!(cr == sys::CUresult::CUDA_SUCCESS && !comm_st.is_null(), "gpu_kimi31 comm cuStreamCreate: {cr:?}");

        let mut ev_fork: sys::CUevent = std::ptr::null_mut();
        let mut ev_join: sys::CUevent = std::ptr::null_mut();
        let ef = unsafe { sys::cuEventCreate(&mut ev_fork, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        let ej = unsafe { sys::cuEventCreate(&mut ev_join, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(ef == sys::CUresult::CUDA_SUCCESS && ej == sys::CUresult::CUDA_SUCCESS, "gpu_kimi31 cuEventCreate: {ef:?}/{ej:?}");

        let mut ev_comp_done = [std::ptr::null_mut(); 2];
        let mut ev_comm_done = [std::ptr::null_mut(); 2];
        for i in 0..2 {
            let r0 = unsafe { sys::cuEventCreate(&mut ev_comp_done[i], sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            let r1 = unsafe { sys::cuEventCreate(&mut ev_comm_done[i], sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            ensure!(r0 == sys::CUresult::CUDA_SUCCESS && r1 == sys::CUresult::CUDA_SUCCESS, "gpu_kimi31 pingpong cuEventCreate[{i}]: {r0:?}/{r1:?}");
        }

        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: st,
            aux_stream: aux_st,
            comm_stream: comm_st,
            ev_fork,
            ev_join,
            ev_comp_done,
            ev_comm_done,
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

    /// W8-3: Signal `comm_stream` that microbatch `slot` (`0` or `1`) finished compute on `self.stream`.
    pub fn main_to_comm(&self, slot: usize) -> Result<()> {
        let ev = self.ev_comp_done[slot];
        let r0 = unsafe { sys::cuEventRecord(ev, self.stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_comp_done[{slot}]): {r0:?}");
        let r1 = unsafe { sys::cuStreamWaitEvent(self.comm_stream, ev, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(comm, ev_comp_done[{slot}]): {r1:?}");
        Ok(())
    }

    /// W8-3: Record completion of microbatch `slot`'s RDMA AllReduce on `comm_stream`.
    pub fn record_comm_done(&self, slot: usize) -> Result<()> {
        let ev = self.ev_comm_done[slot];
        let r0 = unsafe { sys::cuEventRecord(ev, self.comm_stream) };
        ensure!(r0 == sys::CUresult::CUDA_SUCCESS, "cuEventRecord(ev_comm_done[{slot}]): {r0:?}");
        Ok(())
    }

    /// W8-3: Make `self.stream` wait for microbatch `slot`'s RDMA AllReduce on `comm_stream`.
    pub fn wait_comm_done(&self, slot: usize) -> Result<()> {
        let ev = self.ev_comm_done[slot];
        let r1 = unsafe { sys::cuStreamWaitEvent(self.stream, ev, 0) };
        ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitEvent(main, ev_comm_done[{slot}]): {r1:?}");
        Ok(())
    }

    pub fn sync_comm(&self) -> Result<()> {
        crate::host_wait::stream_wait(self.comm_stream).map_err(|e| anyhow!("gpu_kimi31 comm stream_wait: {e:?}"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use std::collections::HashSet;

    #[test]
    fn dsa_indexer_tc_and_radix_match_reference_on_gpu() {
        let dev = CudaDevice::new(0).expect("CUDA device 0");
        let k = Kimi31Kernels::global(&dev).expect("load kimi31 kernels");

        let m = 8usize;
        let kv_len = 16_384usize;
        let score_stride = kv_len;
        let topk = 2048usize;

        // Deterministic pseudo-random BF16 Q [M, 32, 128], W [M, 32], K [kv_len, 128]
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next_bf16 = || -> u16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((s >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) - 0.5) * 2.0;
            bf16::from_f32(f).to_bits()
        };
        let h_q: Vec<u16> = (0..m * 32 * 128).map(|_| next_bf16()).collect();
        let h_w: Vec<u16> = (0..m * 32).map(|_| next_bf16()).collect();
        let h_k: Vec<u16> = (0..kv_len * 128).map(|_| next_bf16()).collect();
        let h_lens: Vec<i32> = (0..m).map(|i| (kv_len - (m - 1 - i)) as i32).collect();

        let d_q = dev.htod_sync_copy(&h_q).unwrap();
        let d_w = dev.htod_sync_copy(&h_w).unwrap();
        let d_k = dev.htod_sync_copy(&h_k).unwrap();
        let d_lens = dev.htod_sync_copy(&h_lens).unwrap();
        let d_sc_ref = dev.alloc_zeros::<f32>(m * score_stride).unwrap();
        let d_sc_tc = dev.alloc_zeros::<f32>(m * score_stride).unwrap();
        let d_sel_ref = dev.alloc_zeros::<i32>(m * topk).unwrap();
        let d_sel_rad = dev.alloc_zeros::<i32>(m * topk).unwrap();
        let d_cnt_ref = dev.alloc_zeros::<i32>(m).unwrap();
        let d_cnt_rad = dev.alloc_zeros::<i32>(m).unwrap();

        // 1. Reference scalar score + binary-search select
        k.launch(
            "k31_dsa_indexer_score",
            (((kv_len + 3) / 4) as u32, m as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_w)).v(dp(&d_k)).v(dp(&d_lens)).v(dp(&d_sc_ref))
                .v(m as i32).v(score_stride as i32),
        ).unwrap();
        k.launch(
            "k31_dsa_select_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_sc_ref)).v(dp(&d_lens)).v(dp(&d_sel_ref)).v(dp(&d_cnt_ref))
                .v(m as i32).v(score_stride as i32).v(topk as i32),
        ).unwrap();

        // 2. K14 Tensor-Core shared-K score + 2-3 pass radix select
        k.launch(
            "k31_dsa_indexer_score_tc",
            (((kv_len + 31) / 32) as u32, ((m + 15) / 16) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_q)).v(dp(&d_w)).v(dp(&d_k)).v(dp(&d_lens)).v(dp(&d_sc_tc))
                .v(m as i32).v(score_stride as i32),
        ).unwrap();
        k.launch(
            "k31_dsa_select_topk_radix",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_sc_tc)).v(dp(&d_lens)).v(dp(&d_sel_rad)).v(dp(&d_cnt_rad))
                .v(m as i32).v(score_stride as i32).v(topk as i32),
        ).unwrap();
        k.sync().unwrap();

        let sc_ref = dev.dtoh_sync_copy(&d_sc_ref).unwrap();
        let sc_tc = dev.dtoh_sync_copy(&d_sc_tc).unwrap();
        let mut max_diff = 0.0f32;
        for t in 0..m {
            let kl = h_lens[t] as usize;
            for j in 0..kl {
                let d = (sc_ref[t * score_stride + j] - sc_tc[t * score_stride + j]).abs();
                if d > max_diff { max_diff = d; }
            }
        }
        assert!(max_diff < 2e-3, "TC score max_diff={max_diff} exceeds 2e-3");

        let sel_ref = dev.dtoh_sync_copy(&d_sel_ref).unwrap();
        let sel_rad = dev.dtoh_sync_copy(&d_sel_rad).unwrap();
        let cnt_ref = dev.dtoh_sync_copy(&d_cnt_ref).unwrap();
        let cnt_rad = dev.dtoh_sync_copy(&d_cnt_rad).unwrap();
        let mut min_overlap = topk;
        for t in 0..m {
            assert_eq!(cnt_ref[t], topk as i32);
            assert_eq!(cnt_rad[t], topk as i32);
            let s_ref: HashSet<i32> = sel_ref[t * topk..(t + 1) * topk].iter().copied().collect();
            let s_rad: HashSet<i32> = sel_rad[t * topk..(t + 1) * topk].iter().copied().collect();
            assert_eq!(s_rad.len(), topk, "duplicate indices in radix top-K!");
            let ov = s_ref.intersection(&s_rad).count();
            if ov < min_overlap { min_overlap = ov; }
        }
        assert!(min_overlap >= topk - 4, "radix top-K overlap {min_overlap}/{topk} too low");

        // 3. Microbenchmark OLD vs K14 at M=8, kv_len=16384 (20 iters)
        let iters = 20usize;
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            k.launch("k31_dsa_indexer_score", (((kv_len + 3) / 4) as u32, m as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_w)).v(dp(&d_k)).v(dp(&d_lens)).v(dp(&d_sc_ref))
                    .v(m as i32).v(score_stride as i32)).unwrap();
            k.launch("k31_dsa_select_topk", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sc_ref)).v(dp(&d_lens)).v(dp(&d_sel_ref)).v(dp(&d_cnt_ref))
                    .v(m as i32).v(score_stride as i32).v(topk as i32)).unwrap();
        }
        k.sync().unwrap();
        let old_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            k.launch("k31_dsa_indexer_score_tc", (((kv_len + 31) / 32) as u32, ((m + 15) / 16) as u32, 1), (128, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_w)).v(dp(&d_k)).v(dp(&d_lens)).v(dp(&d_sc_tc))
                    .v(m as i32).v(score_stride as i32)).unwrap();
            k.launch("k31_dsa_select_topk_radix", (m as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_sc_tc)).v(dp(&d_lens)).v(dp(&d_sel_rad)).v(dp(&d_cnt_rad))
                    .v(m as i32).v(score_stride as i32).v(topk as i32)).unwrap();
        }
        k.sync().unwrap();
        let new_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!(
            "K14 DSA Indexer (M={m}, kv={kv_len}): max_diff={max_diff:.6} overlap={min_overlap}/{topk} | OLD={old_ms:.3} ms -> K14={new_ms:.3} ms ({:.2}x faster, {:.2} ms/step saved x24 layers!)",
            old_ms / new_ms.max(1e-6),
            (old_ms - new_ms) * 24.0
        );
    }

    #[test]
    fn kda_statetier_i8_pack_unpack_accuracy_on_gpu() {
        let dev = CudaDevice::new(0).expect("cuda dev");
        let k = Kimi31Kernels::global(&dev).expect("kimi31 ptx");
        let rows = 12 * 128usize; // 1 full KDA layer on TP=8
        let n = rows * 128;
        let mut h_src = vec![0.0f32; n];
        for r in 0..rows {
            let mag = match r % 4 {
                0 => 0.0f32,     // exact zero row
                1 => 1e-12f32,   // tiny sub-FP16 row (BF16 scale must not underflow!)
                2 => 1.5f32,     // normal KDA state row
                _ => 12.0f32,    // large row
            };
            for c in 0..128 {
                let x = (((r * 131 + c * 17) as f32) * 0.13).sin();
                h_src[r * 128 + c] = x * mag;
            }
        }
        let d_src = dev.htod_sync_copy(&h_src).unwrap();
        let d_q = dev.alloc_zeros::<i8>(n).unwrap();
        let d_sc = dev.alloc_zeros::<u16>(rows).unwrap();
        let d_dst = dev.alloc_zeros::<f32>(n).unwrap();

        k.launch(
            "k31_kda_snap_pack_i8",
            (rows as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_src)).v(dp(&d_q)).v(dp(&d_sc)).v(rows as i32),
        ).unwrap();
        k.launch(
            "k31_kda_snap_unpack_i8",
            (rows as u32, 1, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_q)).v(dp(&d_sc)).v(dp(&d_dst)).v(rows as i32),
        ).unwrap();
        k.sync().unwrap();

        let h_dst = dev.dtoh_sync_copy(&d_dst).unwrap();
        let mut sig_p = 0.0f64;
        let mut err_p = 0.0f64;
        let mut tiny_sig = 0.0f64;
        let mut tiny_err = 0.0f64;
        for r in 0..rows {
            for c in 0..128 {
                let a = h_src[r * 128 + c];
                let b = h_dst[r * 128 + c];
                assert!(b.is_finite(), "non-finite unpacked KDA value");
                if r % 4 == 0 {
                    assert_eq!(b, 0.0f32, "zero row must stay exact 0");
                } else if r % 4 == 1 {
                    tiny_sig += (a as f64) * (a as f64);
                    tiny_err += ((a - b) as f64) * ((a - b) as f64);
                } else {
                    sig_p += (a as f64) * (a as f64);
                    err_p += ((a - b) as f64) * ((a - b) as f64);
                }
            }
        }
        let snr_db = 10.0 * (sig_p / err_p.max(1e-30)).log10();
        let tiny_snr_db = 10.0 * (tiny_sig / tiny_err.max(1e-60)).log10();
        println!("K16 StateTier INT8 KDA Snapshot: SNR={snr_db:.2} dB, tiny(1e-12) SNR={tiny_snr_db:.2} dB (3.94x compression)");
        assert!(snr_db > 40.0, "KDA StateTier SNR {snr_db:.2} dB < 40 dB");
        assert!(tiny_snr_db > 40.0, "KDA StateTier tiny-row SNR {tiny_snr_db:.2} dB < 40 dB");
    }

    #[test]
    fn moe_router_rankcast_reduces_skew_and_keeps_top12_exact() {
        let dev = CudaDevice::new(0).expect("cuda dev");
        let k = Kimi31Kernels::global(&dev).expect("kimi31 ptx");
        let (m, e, topk, world) = (128usize, 896usize, 16usize, 8usize);
        // Synthetic logits skewed heavily toward rank 0 (experts 0..112)
        let mut h_logits = vec![0u16; m * e];
        for r in 0..m {
            for j in 0..e {
                let rank_boost = if j < 112 { 0.45f32 } else { 0.0f32 };
                let base = (((r * 131 + j * 17) as f32) * 0.037).sin() * 0.5 + rank_boost;
                h_logits[r * e + j] = bf16::from_f32(base).to_bits();
            }
        }
        let d_logits = dev.htod_sync_copy(&h_logits).unwrap();
        let d_bias = dev.alloc_zeros::<f32>(e).unwrap();
        let d_ids_base = dev.alloc_zeros::<i32>(m * topk).unwrap();
        let d_w_base = dev.alloc_zeros::<f32>(m * topk).unwrap();
        let d_ids_rc = dev.alloc_zeros::<i32>(m * topk).unwrap();
        let d_w_rc = dev.alloc_zeros::<f32>(m * topk).unwrap();
        let d_prices = dev.alloc_zeros::<f32>(world).unwrap();

        k.launch(
            "k31_moe_router_topk",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits)).v(dp(&d_bias)).v(dp(&d_ids_base)).v(dp(&d_w_base))
                .v(m as i32).v(e as i32).v(topk as i32).v(1.0f32),
        ).unwrap();
        k.launch(
            "k31_moe_router_rankcast_prices",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_ids_base)).v(dp(&d_prices))
                .v((m * topk) as i32).v(e as i32).v(world as i32).v(0.12f32),
        ).unwrap();
        k.launch(
            "k31_moe_router_topk_rankcast",
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_logits)).v(dp(&d_bias)).v(dp(&d_prices))
                .v(dp(&d_ids_rc)).v(dp(&d_w_rc))
                .v(m as i32).v(e as i32).v(topk as i32).v(12i32).v(world as i32).v(1.0f32),
        ).unwrap();
        k.sync().unwrap();

        let ids_b = dev.dtoh_sync_copy(&d_ids_base).unwrap();
        let ids_r = dev.dtoh_sync_copy(&d_ids_rc).unwrap();
        let w_r = dev.dtoh_sync_copy(&d_w_rc).unwrap();
        let skew_of = |ids: &[i32]| -> f64 {
            let mut cnt = [0usize; 8];
            for &id in ids { cnt[(id as usize) / 112] += 1; }
            (*cnt.iter().max().unwrap() as f64) / ((ids.len() as f64) / 8.0)
        };
        for row in 0..m {
            assert_eq!(&ids_b[row * topk..row * topk + 12], &ids_r[row * topk..row * topk + 12], "top-12 must stay exact!");
            let s: f32 = w_r[row * topk..(row + 1) * topk].iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "weights sum={s} != 1.0");
        }
        let sb = skew_of(&ids_b);
        let sr = skew_of(&ids_r);
        println!("K18 RankCast GPU test: skew {sb:.3}x -> {sr:.3}x (top-12 100% exact!)");
        assert!(sr < sb, "RankCast did not reduce skew: {sb:.3}x -> {sr:.3}x");
    }

    #[test]
    fn dsa_nvfp4_mla_kv_parity_and_speed_on_gpu() {
        let dev = CudaDevice::new(0).expect("cuda dev");
        let k = Kimi31Kernels::global(&dev).expect("kimi31 ptx");
        let (n_tok, m, h_loc, topk, split_k) = (2048usize, 8usize, 12usize, 2048usize, 16usize);
        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) - 0.5) * 2.0
        };
        let h_kva: Vec<u16> = (0..n_tok * 576).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let h_norm: Vec<u16> = (0..512).map(|_| bf16::from_f32(1.0 + 0.1 * next_f()).to_bits()).collect();
        let h_pos: Vec<i32> = (0..n_tok as i32).collect();
        let h_q: Vec<f32> = (0..m * h_loc * 576).map(|_| next_f() * 0.5).collect();
        let h_sel: Vec<i32> = (0..m).flat_map(|_| 0..topk as i32).collect();
        let h_cnt: Vec<i32> = vec![topk as i32; m];

        let d_kva = dev.htod_sync_copy(&h_kva).unwrap();
        let d_norm = dev.htod_sync_copy(&h_norm).unwrap();
        let d_pos = dev.htod_sync_copy(&h_pos).unwrap();
        let d_q = dev.htod_sync_copy(&h_q).unwrap();
        let d_sel = dev.htod_sync_copy(&h_sel).unwrap();
        let d_cnt = dev.htod_sync_copy(&h_cnt).unwrap();

        let d_kv12 = dev.alloc_zeros::<u8>(n_tok * 864).unwrap();
        let d_b12 = dev.alloc_zeros::<u16>(n_tok).unwrap();
        let d_kv4 = dev.alloc_zeros::<u8>(n_tok * 384).unwrap();
        let d_b4 = dev.alloc_zeros::<u16>(n_tok).unwrap();
        let d_sp_o = dev.alloc_zeros::<f32>(m * split_k * h_loc * 512).unwrap();
        let d_sp_ml = dev.alloc_zeros::<f32>(m * split_k * h_loc * 2).unwrap();
        let d_o12 = dev.alloc_zeros::<f32>(m * h_loc * 512).unwrap();
        let d_o4 = dev.alloc_zeros::<f32>(m * h_loc * 512).unwrap();
        let scale = (192.0f32).powf(-0.5);

        k.launch("k31_dsa_prep_kv_bf12", (n_tok as u32, 1, 1), (512, 1, 1), 0,
            KArgs::new().v(dp(&d_kva)).v(dp(&d_norm)).v(dp(&d_kv12)).v(dp(&d_b12)).v(dp(&d_pos))
                .v(n_tok as i32).v(576i32).v(1e-6f32)).unwrap();
        k.launch("k31_dsa_prep_kv_nvfp4", (n_tok as u32, 1, 1), (512, 1, 1), 0,
            KArgs::new().v(dp(&d_kva)).v(dp(&d_norm)).v(dp(&d_kv4)).v(dp(&d_b4)).v(dp(&d_pos))
                .v(n_tok as i32).v(576i32).v(1e-6f32)).unwrap();

        k.launch("k31_dsa_sparse_attn_mh_split_bf12", (1, m as u32, split_k as u32), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_q)).v(dp(&d_kv12)).v(dp(&d_b12)).v(dp(&d_sel)).v(dp(&d_cnt))
                .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale)).unwrap();
        k.launch("k31_dsa_sparse_attn_reduce", (h_loc as u32, m as u32, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_o12)).v(m as i32).v(h_loc as i32).v(split_k as i32)).unwrap();

        k.launch("k31_dsa_sparse_attn_mh_split_nvfp4", (1, m as u32, split_k as u32), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_q)).v(dp(&d_kv4)).v(dp(&d_b4)).v(dp(&d_sel)).v(dp(&d_cnt))
                .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale)).unwrap();
        k.launch("k31_dsa_sparse_attn_reduce", (h_loc as u32, m as u32, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(dp(&d_o4)).v(m as i32).v(h_loc as i32).v(split_k as i32)).unwrap();
        k.sync().unwrap();

        let o12 = dev.dtoh_sync_copy(&d_o12).unwrap();
        let o4 = dev.dtoh_sync_copy(&d_o4).unwrap();
        let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in o12.iter().zip(o4.iter()) {
            assert!(b.is_finite());
            dot += (a as f64) * (b as f64);
            n1 += (a as f64) * (a as f64);
            n2 += (b as f64) * (b as f64);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-30);
        // Microbenchmark 30 iters of BF12 vs NVFP4-MLA
        let iters = 30usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            k.launch("k31_dsa_sparse_attn_mh_split_bf12", (1, m as u32, split_k as u32), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_kv12)).v(dp(&d_b12)).v(dp(&d_sel)).v(dp(&d_cnt))
                    .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale)).unwrap();
        }
        k.sync().unwrap();
        let bf12_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            k.launch("k31_dsa_sparse_attn_mh_split_nvfp4", (1, m as u32, split_k as u32), (256, 1, 1), 0,
                KArgs::new().v(dp(&d_q)).v(dp(&d_kv4)).v(dp(&d_b4)).v(dp(&d_sel)).v(dp(&d_cnt))
                    .v(dp(&d_sp_o)).v(dp(&d_sp_ml)).v(m as i32).v(h_loc as i32).v(topk as i32).v(split_k as i32).v(scale)).unwrap();
        }
        k.sync().unwrap();
        let fp4_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("K19 NVFP4-MLA (386 vs 866 B/tok, 2.24x smaller): cos_sim={cos:.5} | BF12={bf12_ms:.3}ms -> NVFP4={fp4_ms:.3}ms ({:.2}x)", bf12_ms / fp4_ms.max(1e-6));
        assert!(cos > 0.990, "NVFP4-MLA attention cos_sim={cos:.5} < 0.990");
    }
}
