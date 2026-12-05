//! `ling32::gpu` — `gpu_ling32` PTX loader (`sm_121a`), KERNEL_BUILD_ID handshake, PDL launch wrapper,
//! `host_wait::stream_wait` sync, and unified ModelOpt MXFP8+NVFP4 / Stock FP8-b128 weights & dispatch.

pub mod stage;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};

static GLOBAL: OnceLock<Ling32Kernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "ling32_kernel_build_id",
    // 00_common
    "ling32_bf16_to_f16",
    "ling32_f32_to_bf16",
    "ling32_f32_to_f16",
    "ling32_bf16_to_f32",
    "ling32_act_quant_mx8",
    "ling32_act_quant_nv4",
    // 10_weights_mx8_nv4
    "ling32_mx8_gemm",
    "ling32_mx8_gemm_w1",
    "ling32_mx8_kda5_gemm",
    "ling32_mx8_kda5_gemm_w1",
    "ling32_mx8_gu_swiglu",
    "ling32_mx8_gu_swiglu_w1",
    "ling32_mx8_gu_swiglu_sk",
    "ling32_mx8_w8a8_gemm",
    "ling32_mx8_w8a8_kda5_gemm",
    "ling32_mx8_w8a8_gu_swiglu",
    "ling32_bf16_gemm",
    "ling32_bf16_gemm_w1",
    "ling32_bf16_gemm_sk",
    "ling32_nv4_moe_gu_dec",
    "ling32_nv4_moe_gu_dec_w1",
    "ling32_nv4_moe_dn_dec",
    "ling32_nv4_moe_dn_dec_w1",
    "ling32_nv4_moe_gu_pf",
    "ling32_nv4_moe_dn_pf",
    "ling32_nv4_w4a4_moe_gu_pf",
    "ling32_nv4_w4a4_moe_dn_pf",
    "ling32_nv4_lm_head_m1",
    // 15_weights_fp8_b128
    "ling32_fp8_b128_gemm",
    "ling32_fp8_b128_gu_swiglu",
    "ling32_fp8_b128_moe_gu_dec",
    "ling32_fp8_b128_moe_dn_dec",
    "ling32_fp8_b128_moe_gu_pf",
    "ling32_fp8_b128_moe_dn_pf",
    // 20_kda
    "ling32_kda_conv1d",
    "ling32_kda_conv1d_x3",
    "ling32_kda_conv1d_x3_batched",
    "ling32_kda_gate",
    "ling32_kda_recurrent",
    "ling32_kda_recurrent_batched",
    "ling32_kda_o_norm_sigmoid",
    "ling32_kda_chunk_prep",
    "ling32_kda_chunk_mat",
    "ling32_kda_chunk_scan",
    // 30_mla
    "ling32_mla_prep_kv",
    "ling32_mla_prep_kv_fp8",
    "ling32_mla_prep_kv_bf12",
    "ling32_mla_prep_kv_batched",
    "ling32_mla_prep_kv_only",
    "ling32_mla_prep_kv_v2",
    "ling32_mla_prep_kv_batched_v2",
    "ling32_mla_absorb_q",
    "ling32_mla_absorb_q_bf16_hm",
    "ling32_mla_helix_pack_oml",
    "ling32_mla_helix_merge_uv_gate",
    "ling32_mla_attn_splitk",
    "ling32_mla_attn_splitk_fp8",
    "ling32_mla_attn_splitk_bf12",
    "ling32_mla_attn_splitk_batched",
    "ling32_mla_prefill_tc",
    "ling32_mla_prefill_tc_fp8",
    "ling32_mla_prefill_tc_bf12",
    "ling32_mla_prefill_tc64",
    "ling32_mla_prefill_tc64_fp8",
    "ling32_mla_prefill_tc64_bf12",
    "ling32_mla_prefill_tc64_v2_bf16",
    "ling32_mla_prefill_tc64_v2_fp8",
    "ling32_mla_prefill_tc64_v2_bf12",
    "ling32_mla_prefill_tc64_v2_nvfp4",
    "ling32_mla_attn_tc_splitk",
    "ling32_mla_attn_tc_splitk_fp8",
    "ling32_mla_attn_tc_splitk_bf12",
    "ling32_mla_tc16_v2_bf16",
    "ling32_mla_tc16_v2_fp8",
    "ling32_mla_tc16_v2_bf12",
    "ling32_mla_tc16_v2_nvfp4",
    "ling32_mla_tc32_v2_bf16",
    "ling32_mla_tc32_v2_fp8",
    "ling32_mla_tc32_v2_bf12",
    "ling32_mla_tc32_v2_nvfp4",
    "ling32_mla_tc48_v2_bf16",
    "ling32_mla_tc48_v2_fp8",
    "ling32_mla_tc48_v2_bf12",
    "ling32_mla_tc48_v2_nvfp4",
    "ling32_mla_attn_suffix_batched",
    "ling32_mla_merge_uv_gate",
    // 40_moe_norm_head
    "ling32_rmsnorm",
    "ling32_residual_add_f32",
    "ling32_res_add_rmsnorm",
    "ling32_residual_add_bf16",
    "ling32_embed_gather",
    "ling32_mtp_concat_norm",
    "ling32_router_logits",
    "ling32_router_logits_tc_pf",
    "ling32_router_topk_group",
    "ling32_moe_build_union",
    "ling32_moe_pf_count_plan",
    "ling32_moe_pf_scatter",
    "ling32_moe_combine_dec",
    "ling32_moe_combine_pf",
    "ling32_vp_argmax",
    "ling32_vp_sample_rows",
    "ling32_vp_topk64",
    "ling32_vp_topk64_packed",
    "ling32_vp_merge_topk64",
    "ling32_apply_penalties_sparse",
    "ling32_apply_schema_mask",
    "ling32_mtp_step_setup",
    "ling32_mtp_vp_local_pick",
    "ling32_mtp_vp_merge_pick",
    "ling32_vp_sample_rows_packed",
    "ling32_vp_sample_reduce_ranks",
    "ling32_kda_rollback_all",
    "ling32_lazy_lm_cert",
    "ling32_lazy_lm_refine_b32",
    // 50_vision
    "ling32_vis_bias_gelu",
    "ling32_vis_bias_bf16",
    "ling32_vis_splice",
];

/// Zero-allocation stack kernel argument builder (up to 24 scalar/pointer args <= 8 B each).
pub struct KArgs {
    vals: [u64; 24],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 24], len: 0 }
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
    fn ptrs(&mut self) -> ([*mut c_void; 24], usize) {
        let mut out = [std::ptr::null_mut(); 24];
        for i in 0..self.len {
            out[i] = &mut self.vals[i] as *mut u64 as *mut c_void;
        }
        (out, self.len)
    }
}

pub fn dp<T>(s: &cudarc::driver::CudaSlice<T>) -> u64 {
    *s.device_ptr()
}

pub struct Ling32Kernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: std::cell::Cell<sys::CUstream>,
    pub pdl: std::cell::Cell<bool>,
}
unsafe impl Send for Ling32Kernels {}
unsafe impl Sync for Ling32Kernels {}

impl Ling32Kernels {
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
        let ptx = CString::new(crate::ptx_embed::GPU_LING32).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_ling32: {e}"))?;
        let mut funcs = HashMap::new();
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_ling32::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        // Opt in to dynamic shared memory (< 99 KiB) for 64-query prefill and cp.async v2 TC Split-K MLA kernels.
        for &(name, smem) in &[
            ("ling32_mla_prefill_tc64", 100_608i32),
            ("ling32_mla_prefill_tc64_fp8", 100_608i32),
            ("ling32_mla_prefill_tc64_bf12", 100_608i32),
            ("ling32_mla_prefill_tc64_v2_bf16", 98_560i32),
            ("ling32_mla_prefill_tc64_v2_fp8", 98_560i32),
            ("ling32_mla_prefill_tc64_v2_bf12", 98_560i32),
            ("ling32_mla_prefill_tc64_v2_nvfp4", 98_560i32),
            ("ling32_mla_tc16_v2_bf16", 58_496i32),
            ("ling32_mla_tc16_v2_fp8", 49_024i32),
            ("ling32_mla_tc16_v2_bf12", 53_632i32),
            ("ling32_mla_tc16_v2_nvfp4", 45_952i32),
            ("ling32_mla_tc32_v2_bf16", 79_488i32),
            ("ling32_mla_tc32_v2_fp8", 70_016i32),
            ("ling32_mla_tc32_v2_bf12", 74_624i32),
            ("ling32_mla_tc32_v2_nvfp4", 66_944i32),
            ("ling32_mla_tc48_v2_bf16", 100_480i32),
            ("ling32_mla_tc48_v2_fp8", 91_008i32),
            ("ling32_mla_tc48_v2_bf12", 95_616i32),
            ("ling32_mla_tc48_v2_nvfp4", 87_936i32),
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
        // Dedicated blocking non-default CUDA stream so `cuStreamBeginCapture_v2` works directly on `self.stream`.
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_ling32 cuStreamCreate: {sr:?}");
        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: std::cell::Cell::new(st),
            pdl: std::cell::Cell::new(true),
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("ling32_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_ling32 build id {got:016x} != binary {want:016x} (stale PTX)");
        Ok(me)
    }

    #[inline]
    pub fn bind_ctx(&self) -> Result<()> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ctx bind: {e}"))
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &mut KArgs,
    ) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_ling32::{name} not loaded"))?;
        self.bind_ctx()?;
        let (mut p, n) = args.ptrs();
        if self.pdl.get() {
            let mut attr = sys::CUlaunchAttribute {
                id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                pad: [0; 4],
                value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
            };
            let mut cfg = sys::CUlaunchConfig {
                gridDimX: grid.0,
                gridDimY: grid.1,
                gridDimZ: grid.2,
                blockDimX: block.0,
                blockDimY: block.1,
                blockDimZ: block.2,
                sharedMemBytes: smem,
                hStream: self.stream.get(),
                attrs: &mut attr,
                numAttrs: 1,
            };
            let r = unsafe { sys::cuLaunchKernelEx(&mut cfg, f, p.as_mut_ptr(), std::ptr::null_mut()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "launch (PDL) {name} grid={grid:?} block={block:?}: {r:?}");
            return Ok(());
        }
        unsafe { result::launch_kernel(f, grid, block, smem, self.stream.get(), &mut p[..n]) }
            .map_err(|e| anyhow!("launch {name} grid={grid:?} block={block:?}: {e}"))
    }

    #[track_caller]
    pub fn sync(&self) -> Result<()> {
        self.dev.bind_to_thread().map_err(|e| anyhow!("bind: {e}"))?;
        crate::host_wait::stream_wait(self.stream.get()).map_err(|e| anyhow!("sync: {e}"))
    }

    /// Stream-ordered async host-to-device copy (avoids default-stream sync stalls on per-step metadata).
    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.htod_async_raw(src.as_ptr() as *const c_void, dst, std::mem::size_of_val(src))
    }

    /// Stream-ordered async host-to-device copy from a raw (ideally page-locked) host pointer.
    pub fn htod_async_raw(&self, src: *const c_void, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    /// Record a CUDA event on this model's compute stream.
    pub fn record_event(&self, ev: sys::CUevent) -> Result<()> {
        self.bind_ctx()?;
        let r = unsafe { sys::cuEventRecord(ev, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventRecord: {r:?}");
        Ok(())
    }

    /// Stream-ordered async device-to-host copy into a raw (ideally page-locked) host pointer.
    pub fn dtoh_async_raw(&self, src: u64, dst: *mut c_void, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoHAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoHAsync({bytes} B): {r:?}");
        Ok(())
    }

    /// Synchronous device-to-host copy into caller-provided slice (zero heap allocation).
    pub fn dtoh_into<T>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
        let bytes = std::mem::size_of_val(dst);
        let r = unsafe { sys::cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, bytes) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH({bytes} B): {r:?}");
        Ok(())
    }

    /// Stream-ordered device-to-device copy (AGENTS §2.3: never `memcpy_dtod_sync`).
    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    /// Stream-ordered memset zero (AGENTS §2.2).
    pub fn memset_zero_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async({bytes} B): {r:?}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_moe_pf_planner_matches_cpu_bucketing() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ling32Kernels::global(&dev)?;
        let (m, top_k, e_cnt) = (1024usize, 8usize, 512usize);
        let n_pairs = m * top_k;
        // Mix skewed hot experts (0..8) and spread experts (0..512)
        let mut host_idx = vec![0i32; n_pairs];
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        for t in 0..m {
            for j in 0..top_k {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let e = if (s >> 60) < 4 {
                    ((s >> 32) as usize) % 8
                } else {
                    ((s >> 32) as usize) % e_cnt
                };
                host_idx[t * top_k + j] = e as i32;
            }
        }
        // Reference CPU bucketer
        let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); e_cnt];
        for t in 0..m {
            for j in 0..top_k {
                buckets[host_idx[t * top_k + j] as usize].push((t, j));
            }
        }
        let (mut ref_e, mut ref_off, mut ref_cnt) = (Vec::new(), Vec::new(), Vec::new());
        let mut ref_p = 0usize;
        for (e, pairs) in buckets.iter().enumerate() {
            let mut i = 0usize;
            while i < pairs.len() {
                let cnt = (pairs.len() - i).min(16);
                ref_e.push(e as i32);
                ref_off.push(ref_p as i32);
                ref_cnt.push(cnt as i32);
                ref_p += cnt;
                i += cnt;
            }
        }
        assert_eq!(ref_p, n_pairs);
        let max_tiles = (n_pairs.min(e_cnt) + n_pairs / 16).min(n_pairs);
        assert!(ref_e.len() <= max_tiles);

        let d_idx = dev.htod_sync_copy(&host_idx)?;
        let d_poff = dev.alloc_zeros::<i32>(e_cnt)?;
        let d_ecur = dev.alloc_zeros::<i32>(e_cnt)?;
        let d_te = dev.alloc_zeros::<i32>(n_pairs)?;
        let d_toff = dev.alloc_zeros::<i32>(n_pairs)?;
        let d_tcnt = dev.alloc_zeros::<i32>(n_pairs)?;
        let d_tot = dev.alloc_zeros::<i32>(1)?;
        let d_stok = dev.alloc_zeros::<i32>(n_pairs)?;
        let d_tpair = dev.alloc_zeros::<i32>(n_pairs)?;

        let mut ap = KArgs::new();
        ap.v(dp(&d_idx)).v(dp(&d_poff)).v(dp(&d_ecur))
            .v(dp(&d_te)).v(dp(&d_toff)).v(dp(&d_tcnt)).v(dp(&d_tot))
            .v(n_pairs as i32).v(e_cnt as i32);
        k.launch("ling32_moe_pf_count_plan", (1, 1, 1), (256, 1, 1), 0, &mut ap)?;

        let mut asc = KArgs::new();
        asc.v(dp(&d_idx)).v(dp(&d_poff)).v(dp(&d_ecur))
            .v(dp(&d_stok)).v(dp(&d_tpair))
            .v(n_pairs as i32).v(top_k as i32).v(e_cnt as i32);
        k.launch("ling32_moe_pf_scatter", (n_pairs.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &mut asc)?;
        k.sync()?;

        let tot = dev.dtoh_sync_copy(&d_tot)?[0] as usize;
        assert_eq!(tot, ref_e.len());
        assert_eq!(&dev.dtoh_sync_copy(&d_te)?[..tot], &ref_e[..]);
        assert_eq!(&dev.dtoh_sync_copy(&d_toff)?[..tot], &ref_off[..]);
        assert_eq!(&dev.dtoh_sync_copy(&d_tcnt)?[..tot], &ref_cnt[..]);

        let stok = dev.dtoh_sync_copy(&d_stok)?;
        let tpair = dev.dtoh_sync_copy(&d_tpair)?;
        let poff = dev.dtoh_sync_copy(&d_poff)?;
        let mut seen = vec![false; n_pairs];
        for i in 0..n_pairs {
            let p = tpair[i] as usize;
            assert!(p < n_pairs && !seen[p], "duplicate/oob scatter slot {p}");
            seen[p] = true;
            assert_eq!(stok[p], (i / top_k) as i32);
            let e = host_idx[i] as usize;
            let lo = poff[e] as usize;
            let hi = lo + buckets[e].len();
            assert!(p >= lo && p < hi, "pair {i} for expert {e} landed at {p} outside [{lo}, {hi})");
        }
        Ok(())
    }
}
