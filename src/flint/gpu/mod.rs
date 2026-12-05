//! `flint::gpu` — `gpu_flint` PTX loader (`sm_121a`), `KERNEL_BUILD_ID` handshake, PDL launch
//! wrapper, `host_wait::stream_wait` sync, and typed dispatch helpers for both `ModelOptNvfp4`
//! (`RecursiveSI/flint-v1.1-nvfp4`) and lossless `Bf12` / `Bf16B32` (`RecursiveSI/flint-v1.1`).

pub mod stage;
pub mod weights;

use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{result, sys, CudaDevice, DevicePtr};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, OnceLock};
use weights::{LinearWeight, RoutedExpertsWeight, SwigluPairWeight};

static GLOBAL: OnceLock<FlintKernels> = OnceLock::new();

pub const FNS: &[&str] = &[
    "flint_kernel_build_id",
    // 00_common
    "flint_bf16_to_f16",
    "flint_f32_to_bf16",
    "flint_f32_to_f16",
    "flint_embed_gather",
    "flint_residual_add_f32",
    "flint_rmsnorm",
    "flint_res_add_rmsnorm",
    // 10_nvfp4_gemm
    "flint_nv4_gemm",
    "flint_nv4_gemm_w1",
    "flint_nv4_gemm_ks4",
    "flint_nv4_gemm_ks8",
    "flint_nv4_gemm_pf",
    "flint_nv4_gu_swiglu",
    "flint_nv4_gu_swiglu_w1",
    "flint_nv4_gu_swiglu_ks4",
    "flint_nv4_gu_swiglu_ks8",
    "flint_nv4_gu_swiglu_pf",
    "flint_nv4_moe_gu",
    "flint_nv4_moe_gu_w1",
    "flint_nv4_moe_gu_ks4",
    "flint_nv4_moe_dn",
    "flint_nv4_moe_dn_w1",
    "flint_nv4_moe_dn_ks4",
    // 20_bf12_gemm
    "flint_bf12_gemm_ks1",
    "flint_bf12_gemm_ks4",
    "flint_bf12_gemm_ks8",
    "flint_bf12_gemm_pf",
    "flint_bf12_gu_swiglu",
    "flint_bf12_gu_swiglu_ks4",
    "flint_bf12_gu_swiglu_ks8",
    "flint_bf12_gu_swiglu_pf",
    "flint_bf12_moe_gu",
    "flint_bf12_moe_gu_ks4",
    "flint_bf12_moe_dn",
    "flint_bf12_moe_dn_ks4",
    "flint_bf16_b32_gemm",
    "flint_bf16_b32_gemm_ks4",
    "flint_bf16_b32_gu_swiglu",
    "flint_bf16_b32_moe_gu",
    "flint_bf16_b32_moe_dn",
    // 30_attn_kv
    "flint_qknorm_rope_kv_write",
    "flint_attn_dec_splitkv",
    "flint_attn_dec_combine",
    "flint_attn_prefill_exact",
    "flint_attn_prefill_tc",
    // 40_router_moe_sample
    "flint_router_logits",
    "flint_router_logits_tc_pf",
    "flint_router_topk256",
    "flint_moe_build_tiles",
    "flint_moe_combine",
    "flint_apply_penalties_sparse",
    "flint_apply_schema_mask",
    "flint_extract_row_top64",
    // 45_moe_tfq5
    "flint_tfq5_gu_part",
    "flint_tfq5_gu_epilogue",
    "flint_tfq5_down",
    // 50_dflash2
    "flint_df2_store_tap",
    "flint_df2_conv2",
    "flint_df2_ctx_kv_write",
    "flint_df2_qk_rope",
    "flint_df2_attn_ring",
    "flint_df2_sel_walk",
];

/// Zero-allocation stack kernel argument builder (up to 28 scalar/pointer args <= 8 B each).
pub struct KArgs {
    vals: [u64; 28],
    len: usize,
}

impl Default for KArgs {
    #[inline]
    fn default() -> Self {
        Self { vals: [0u64; 28], len: 0 }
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
    fn ptrs(&mut self) -> ([*mut c_void; 28], usize) {
        let mut out = [std::ptr::null_mut(); 28];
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

pub struct FlintKernels {
    pub dev: Arc<CudaDevice>,
    funcs: HashMap<&'static str, sys::CUfunction>,
    ctx: sys::CUcontext,
    pub stream: std::cell::Cell<sys::CUstream>,
    pub pdl: std::cell::Cell<bool>,
}
unsafe impl Send for FlintKernels {}
unsafe impl Sync for FlintKernels {}

impl FlintKernels {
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
        let ptx = CString::new(crate::ptx_embed::GPU_FLINT).unwrap();
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_flint: {e}"))?;
        let mut funcs = HashMap::new();
        for &n in FNS {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_flint::{n} missing: {e}"))?;
            funcs.insert(n, f);
        }
        let mut st: sys::CUstream = std::ptr::null_mut();
        let sr = unsafe { sys::cuStreamCreate(&mut st, 0) };
        ensure!(sr == sys::CUresult::CUDA_SUCCESS && !st.is_null(), "gpu_flint cuStreamCreate: {sr:?}");
        let me = Self {
            dev: dev.clone(),
            funcs,
            ctx,
            stream: std::cell::Cell::new(st),
            pdl: std::cell::Cell::new(true),
        };
        let out = dev.htod_sync_copy(&[0u64])?;
        me.launch("flint_kernel_build_id", (1, 1, 1), (1, 1, 1), 0, KArgs::new().v(dp(&out)))?;
        me.sync()?;
        let got = dev.dtoh_sync_copy(&out)?[0];
        let want = u64::from_str_radix(env!("KERNEL_BUILD_ID"), 16).unwrap_or(0);
        ensure!(got == want, "gpu_flint build id {got:016x} != binary {want:016x} (stale PTX)");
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
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_flint::{name} not loaded"))?;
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

    pub fn htod_async<T>(&self, src: &[T], dst: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.htod_async_raw(src.as_ptr() as *const c_void, dst, std::mem::size_of_val(src))
    }

    pub fn htod_async_raw(&self, src: *const c_void, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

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

    pub fn dtod_async(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoDAsync({bytes} B): {r:?}");
        Ok(())
    }

    pub fn memset_zero_async(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_ctx()?;
        let r = unsafe { sys::cuMemsetD8Async(dst, 0, bytes, self.stream.get()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async({bytes} B): {r:?}");
        Ok(())
    }

    /// Unified dense linear GEMM dispatch across `Nv4`, `Bf12`, and `Bf16B32`:
    ///   - All weight formats take native `x_bf16` (`[M, K]`, immune to FP16 65504 overflow!).
    ///   - `out_mode`: `0` -> writes `out_bf16`, `1` -> writes `out_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm(
        &self,
        lin: &LinearWeight,
        x_bf16: u64,
        _x_f16: u64,
        out_bf16: u64,
        out_f32: u64,
        m: usize,
        out_mode: i32,
    ) -> Result<()> {
        if m == 0 || lin.n() == 0 {
            return Ok(());
        }
        let max_v = crate::flint::model::MAX_COPYPF;
        match lin {
            LinearWeight::Nv4 { w, s, gs_tiles, gs_scalar, n, k } => {
                let gsp = gs_tiles.as_ref().map_or(0u64, dp);
                if m > max_v {
                    crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, m, crate::dispatch_assert::ARM_PREFILL, max_v, "flint_nv4_gemm_pf");
                    let gx = m.div_ceil(64) as u32;
                    let gy = n.div_ceil(64) as u32;
                    self.launch(
                        "flint_nv4_gemm_pf",
                        (gx, gy, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(gsp).v(*gs_scalar)
                            .v(x_bf16).v(out_bf16).v(out_f32).v(0u64)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                } else {
                    crate::dispatch_assert::record(crate::dispatch_assert::FMT_NVFP4, m, crate::dispatch_assert::ARM_MMA, max_v, "flint_nv4_gemm");
                    let ntiles = n.div_ceil(16);
                    let kb = (*k) / 128;
                    let aligned_128 = ((*k) & 127) == 0;
                    let (fn_name, gx, blk) = if aligned_128 && ntiles <= 192 && kb >= 8 && kb % 8 == 0 {
                        ("flint_nv4_gemm_ks8", ntiles as u32, 256u32)
                    } else if aligned_128 && ntiles <= 640 && kb >= 4 && kb % 4 == 0 {
                        ("flint_nv4_gemm_ks4", ntiles.div_ceil(2) as u32, 256u32)
                    } else {
                        ("flint_nv4_gemm", ntiles.div_ceil(4) as u32, 128u32)
                    };
                    self.launch(
                        fn_name,
                        (gx, m.div_ceil(16) as u32, 1),
                        (blk, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w)).v(dp(s)).v(gsp).v(*gs_scalar)
                            .v(x_bf16).v(out_bf16).v(out_f32).v(0u64)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                }
            }
            LinearWeight::Bf12 { w12, esc_off, esc_kv, eb, n, k } => {
                let ntiles = n.div_ceil(16);
                if m > max_v {
                    self.launch(
                        "flint_bf12_gemm_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                } else {
                    let g = k / 32;
                    let (fn_name, gx) = if ntiles <= 192 && g >= 8 && g % 8 == 0 {
                        ("flint_bf12_gemm_ks8", ntiles as u32)
                    } else if ntiles <= 640 && g >= 4 && g % 4 == 0 {
                        ("flint_bf12_gemm_ks4", ntiles.div_ceil(2) as u32)
                    } else {
                        ("flint_bf12_gemm_ks1", ntiles.div_ceil(8) as u32)
                    };
                    self.launch(
                        fn_name,
                        (gx, m.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(out_bf16).v(out_f32)
                            .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                    )
                }
            }
            LinearWeight::Bf16B32 { w16, n, k } => {
                let ntiles = n.div_ceil(16);
                let g = k / 32;
                let (fn_name, gx) = if m <= max_v && ntiles <= 640 && g >= 4 && g % 4 == 0 {
                    ("flint_bf16_b32_gemm_ks4", ntiles.div_ceil(2) as u32)
                } else {
                    ("flint_bf16_b32_gemm", ntiles.div_ceil(8) as u32)
                };
                self.launch(
                    fn_name,
                    (gx, m.div_ceil(16) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w16)).v(x_bf16).v(out_bf16).v(out_f32)
                        .v(m as i32).v(*k as i32).v(*n as i32).v(out_mode),
                )
            }
        }
    }

    /// Unified paired `Gate|Up + SwiGLU` dispatch across `Nv4`, `Bf12`, and `Bf16B32` (all read `x_bf16` and write `din_bf16`).
    pub fn swiglu_pair(
        &self,
        gu: &SwigluPairWeight,
        x_bf16: u64,
        _x_f16: u64,
        din_bf16: u64,
        _din_f16: u64,
        m: usize,
    ) -> Result<()> {
        if m == 0 || gu.ni() == 0 {
            return Ok(());
        }
        let max_cp = crate::flint::model::MAX_COPYPF;
        match gu {
            SwigluPairWeight::Nv4 { w13, s13, gs_gate, gs_up, ni, k } => {
                if m > max_cp && (*k % 128 == 0) {
                    self.launch(
                        "flint_nv4_gu_swiglu_pf",
                        (m.div_ceil(64) as u32, ni.div_ceil(32) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(*gs_gate).v(*gs_up)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )
                } else {
                    let ntiles = ni.div_ceil(8);
                    let kb = (*k) / 128;
                    let aligned_128 = ((*k) & 127) == 0;
                    let (fn_name, gx, blk) = if aligned_128 && ntiles <= 192 && kb >= 8 && kb % 8 == 0 {
                        ("flint_nv4_gu_swiglu_ks8", ntiles as u32, 256u32)
                    } else if aligned_128 && ntiles <= 768 && kb >= 4 && kb % 4 == 0 {
                        ("flint_nv4_gu_swiglu_ks4", ntiles.div_ceil(2) as u32, 256u32)
                    } else {
                        ("flint_nv4_gu_swiglu", ntiles.div_ceil(4) as u32, 128u32)
                    };
                    self.launch(
                        fn_name,
                        (gx, m.div_ceil(16) as u32, 1),
                        (blk, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(*gs_gate).v(*gs_up)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )
                }
            }
            SwigluPairWeight::Bf12 { w12, esc_off, esc_kv, eb, ni, k } => {
                let ntiles = ni.div_ceil(8);
                if m > max_cp {
                    self.launch(
                        "flint_bf12_gu_swiglu_pf",
                        (m.div_ceil(64) as u32, ntiles.div_ceil(4) as u32, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )
                } else {
                    let g = (*k) / 32;
                    let (fn_name, gx) = if ntiles <= 192 && g >= 8 && g % 8 == 0 {
                        ("flint_bf12_gu_swiglu_ks8", ntiles as u32)
                    } else if ntiles <= 768 && g >= 4 && g % 4 == 0 {
                        ("flint_bf12_gu_swiglu_ks4", ntiles.div_ceil(2) as u32)
                    } else {
                        ("flint_bf12_gu_swiglu", ntiles.div_ceil(8) as u32)
                    };
                    self.launch(
                        fn_name,
                        (gx, m.div_ceil(16) as u32, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w12)).v(dp(esc_off)).v(dp(esc_kv)).v(*eb)
                            .v(x_bf16).v(din_bf16)
                            .v(m as i32).v(*k as i32).v(*ni as i32),
                    )
                }
            }
            SwigluPairWeight::Bf16B32 { w16, ni, k } => {
                let ntiles = ni.div_ceil(8);
                self.launch(
                    "flint_bf16_b32_gu_swiglu",
                    (ntiles.div_ceil(8) as u32, m.div_ceil(16) as u32, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w16)).v(x_bf16).v(din_bf16)
                        .v(m as i32).v(*k as i32).v(*ni as i32),
                )
            }
        }
    }

    /// Unified routed MoE experts dispatch (`flint_*_moe_gu` + `flint_*_moe_dn`) over GPU-built tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe(
        &self,
        routed: &RoutedExpertsWeight,
        x_bf16: u64,
        _x_f16: u64,
        din_bf16: u64,
        _din_f16: u64,
        yf_f32: u64,
        sorted_tok: u64,
        tile_e: u64,
        tile_off: u64,
        tile_cnt: u64,
        total_tiles: u64,
        tfq5_gu_part: u64,
        tfq5_act_rot: u64,
        tfq5_act_sc: u64,
        max_tiles: u32,
        m: usize,
    ) -> Result<()> {
        if m == 0 || max_tiles == 0 || routed.e_local() == 0 {
            return Ok(());
        }
        let max_cp = crate::flint::model::MAX_COPYPF;
        match routed {
            RoutedExpertsWeight::Nv4 { w13, s13, gs13, w2, s2, gs2, ni, k, .. } => {
                let n_gu = 2 * (*ni);
                let n_dn = *k;
                if m <= max_cp && (*k % 512 == 0) && (*ni % 512 == 0) {
                    self.launch(
                        "flint_nv4_moe_gu_ks4",
                        (n_gu.div_ceil(32) as u32, max_tiles, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(dp(gs13))
                            .v(x_bf16).v(din_bf16)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*k as i32).v(n_gu as i32),
                    )?;
                    self.launch(
                        "flint_nv4_moe_dn_ks4",
                        (n_dn.div_ceil(32) as u32, max_tiles, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2)).v(dp(s2)).v(dp(gs2))
                            .v(din_bf16).v(yf_f32)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*ni as i32).v(n_dn as i32),
                    )
                } else {
                    self.launch(
                        "flint_nv4_moe_gu",
                        (n_gu.div_ceil(64) as u32, max_tiles, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(s13)).v(dp(gs13))
                            .v(x_bf16).v(din_bf16)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*k as i32).v(n_gu as i32),
                    )?;
                    self.launch(
                        "flint_nv4_moe_dn",
                        (n_dn.div_ceil(64) as u32, max_tiles, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2)).v(dp(s2)).v(dp(gs2))
                            .v(din_bf16).v(yf_f32)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*ni as i32).v(n_dn as i32),
                    )
                }
            }
            RoutedExpertsWeight::Bf12 {
                w13, esc_off13, esc_kv13, ebs13,
                w2, esc_off2, esc_kv2, ebs2,
                ni, k, ..
            } => {
                let n_gu = 2 * (*ni);
                let n_dn = *k;
                if m <= max_cp && (*k % 128 == 0) && (*ni % 128 == 0) {
                    self.launch(
                        "flint_bf12_moe_gu_ks4",
                        (n_gu.div_ceil(32) as u32, max_tiles, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(esc_off13)).v(dp(esc_kv13)).v(dp(ebs13))
                            .v(x_bf16).v(din_bf16)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*k as i32).v(n_gu as i32),
                    )?;
                    self.launch(
                        "flint_bf12_moe_dn_ks4",
                        (n_dn.div_ceil(32) as u32, max_tiles, 1),
                        (256, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2)).v(dp(esc_off2)).v(dp(esc_kv2)).v(dp(ebs2))
                            .v(din_bf16).v(yf_f32)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*ni as i32).v(n_dn as i32),
                    )
                } else {
                    self.launch(
                        "flint_bf12_moe_gu",
                        (n_gu.div_ceil(64) as u32, max_tiles, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w13)).v(dp(esc_off13)).v(dp(esc_kv13)).v(dp(ebs13))
                            .v(x_bf16).v(din_bf16)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*k as i32).v(n_gu as i32),
                    )?;
                    self.launch(
                        "flint_bf12_moe_dn",
                        (n_dn.div_ceil(64) as u32, max_tiles, 1),
                        (128, 1, 1),
                        0,
                        KArgs::new()
                            .v(dp(w2)).v(dp(esc_off2)).v(dp(esc_kv2)).v(dp(ebs2))
                            .v(din_bf16).v(yf_f32)
                            .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                            .v(*ni as i32).v(n_dn as i32),
                    )
                }
            }
            RoutedExpertsWeight::Bf16B32 { w13, w2, ni, k, .. } => {
                let n_gu = 2 * (*ni);
                let n_dn = *k;
                self.launch(
                    "flint_bf16_b32_moe_gu",
                    (n_gu.div_ceil(64) as u32, max_tiles, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w13)).v(x_bf16).v(din_bf16)
                        .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                        .v(*k as i32).v(n_gu as i32),
                )?;
                self.launch(
                    "flint_bf16_b32_moe_dn",
                    (n_dn.div_ceil(64) as u32, max_tiles, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(w2)).v(din_bf16).v(yf_f32)
                        .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                        .v(*ni as i32).v(n_dn as i32),
                )
            }
            RoutedExpertsWeight::Tfq5 {
                lut_fp16,
                gt_w, up_w, dn_w,
                gt_sc, up_sc, dn_sc,
                gt_su, gt_sv, up_su, up_sv, dn_su, dn_sv,
                gt_w_stride, up_w_stride, dn_w_stride,
                gt_rx2, up_rx2, dn_rx2,
                ni, k, ..
            } => {
                let sk_n = 4i32;
                let nbr_gu = (*ni / 128) as u32;
                let nbr_dn = (*k / 128) as u32;
                self.launch(
                    "flint_tfq5_gu_part",
                    (max_tiles, 2 * nbr_gu, sk_n as u32),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(gt_w)).v(dp(gt_sc)).v(dp(gt_su))
                        .v(dp(up_w)).v(dp(up_sc)).v(dp(up_su))
                        .v(dp(lut_fp16.as_ref()))
                        .v(x_bf16)
                        .v(sorted_tok).v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                        .v(tfq5_gu_part)
                        .v(*gt_w_stride).v(*up_w_stride)
                        .v(*k as i32).v(*ni as i32).v(*gt_rx2).v(*up_rx2).v(sk_n),
                )?;
                self.launch(
                    "flint_tfq5_gu_epilogue",
                    (max_tiles, nbr_gu, 1),
                    (128, 1, 1),
                    0,
                    KArgs::new()
                        .v(tfq5_gu_part)
                        .v(dp(gt_sv)).v(dp(up_sv)).v(dp(dn_su))
                        .v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                        .v(tfq5_act_rot).v(tfq5_act_sc)
                        .v(*ni as i32).v(sk_n),
                )?;
                self.launch(
                    "flint_tfq5_down",
                    (max_tiles, nbr_dn, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(dn_w)).v(dp(dn_sc)).v(dp(dn_sv))
                        .v(dp(lut_fp16.as_ref()))
                        .v(tfq5_act_rot).v(tfq5_act_sc)
                        .v(tile_e).v(tile_off).v(tile_cnt).v(total_tiles)
                        .v(yf_f32)
                        .v(*dn_w_stride)
                        .v(*k as i32).v(*ni as i32).v(*dn_rx2),
                )
            }
        }
    }
}
