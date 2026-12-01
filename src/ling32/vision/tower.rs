//! `Ling32VisionTower` — loads the 333 `model.visual.*` (`qwen3_moe_vit`, `disable_merger_proj=true`)
//! tensors + 4 `linear_proj.{0,2}.{weight,bias}` tensors and runs them on CPU (reference oracle) or
//! GPU (FP32 cuBLAS + `gpu_vision.ptx` on an isolated blocking stream with stream-ordered scratch
//! pool — zero legacy-stream calls on the request path, zero CUDA-Graph capture race!).

use super::preproc::PreprocessedImage;
use crate::gpu::fork_blocking_stream;
use crate::ling32::config::Ling32VisionConfig;
use crate::ling32::pack::Ling32Pack;
use crate::vision_encoder::pos_embed_bilinear;
use anyhow::{anyhow, ensure, Result};
use cudarc::cublas::{sys::cublasOperation_t as OP, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{result, sys, CudaDevice, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceSlice};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct VitBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// Host-loaded Ling-3.2 vision tower + external 2-layer `linear_proj` (CPU reference oracle).
pub struct Ling32VisionTower {
    pub cfg: Ling32VisionConfig,
    pub llm_hidden: usize,
    pub patch_w: Vec<f32>,       // [1152, 1536]
    pub patch_b: Vec<f32>,       // [1152]
    pub pos_embed: Vec<f32>,     // [2304, 1152]
    pub blocks: Vec<VitBlock>,   // 27 blocks
    pub merger_norm_w: Vec<f32>, // [1152]
    pub merger_norm_b: Vec<f32>, // [1152]
    pub lp0_w: Vec<f32>,         // [2560, 4608]
    pub lp0_b: Vec<f32>,         // [2560]
    pub lp2_w: Vec<f32>,         // [2560, 2560]
    pub lp2_b: Vec<f32>,         // [2560]
}

fn layernorm(x: &[f32], w: &[f32], b: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (ri, row) in x.chunks_exact(d).enumerate() {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = (var + 1e-6).sqrt().recip();
        for i in 0..d {
            out[ri * d + i] = (row[i] - mean) * inv * w[i] + b[i];
        }
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    const K: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_exact(x: f32) -> f32 {
    // Abramowitz-Stegun erf approximation (matches CUDA erff to <1e-6)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = (x / std::f32::consts::SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let erf = sign
        * (1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
                * t
                * (-z * z).exp());
    0.5 * x * (1.0 + erf)
}

fn linear_cpu(x: &[f32], w: &[f32], b: &[f32], n: usize, inn: usize, outn: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * outn];
    for t in 0..n {
        let xr = &x[t * inn..(t + 1) * inn];
        for o in 0..outn {
            let wr = &w[o * inn..(o + 1) * inn];
            let mut acc = b[o];
            for k in 0..inn {
                acc = xr[k].mul_add(wr[k], acc);
            }
            y[t * outn + o] = acc;
        }
    }
    y
}

fn vision_rope_cos_sin(gh: usize, gw: usize, hd: usize, merge: usize) -> (Vec<f32>, Vec<f32>) {
    let n = gh * gw;
    let qtr = hd / 4; // 18 for hd=72
    let inv_freq: Vec<f64> = (0..qtr).map(|i| 10000.0f64.powf(-(2.0 * i as f64) / (hd as f64 / 2.0))).collect();
    let mut cos = vec![0.0f32; n * hd];
    let mut sin = vec![0.0f32; n * hd];
    let bh = gh / merge;
    let bw = gw / merge;
    let mut idx = 0usize;
    for by in 0..bh {
        for bx in 0..bw {
            for my in 0..merge {
                for mx in 0..merge {
                    let y = (by * merge + my) as f64;
                    let x = (bx * merge + mx) as f64;
                    for i in 0..qtr {
                        let ay = y * inv_freq[i];
                        let ax = x * inv_freq[i];
                        let (cy, sy) = (ay.cos() as f32, ay.sin() as f32);
                        let (cx, sx) = (ax.cos() as f32, ax.sin() as f32);
                        // [y_freqs, x_freqs, y_freqs, x_freqs]
                        cos[idx * hd + i] = cy;
                        cos[idx * hd + qtr + i] = cx;
                        cos[idx * hd + 2 * qtr + i] = cy;
                        cos[idx * hd + 3 * qtr + i] = cx;
                        sin[idx * hd + i] = sy;
                        sin[idx * hd + qtr + i] = sx;
                        sin[idx * hd + 2 * qtr + i] = sy;
                        sin[idx * hd + 3 * qtr + i] = sx;
                    }
                    idx += 1;
                }
            }
        }
    }
    (cos, sin)
}

impl Ling32VisionTower {
    pub fn load(pack: &Ling32Pack) -> Result<Self> {
        let vc = pack.cfg.vision.clone().ok_or_else(|| anyhow!("config has no vision_config"))?;
        let patch_w = pack.read_f32("model.visual.patch_embed.proj.weight")?;
        let patch_b = pack.read_f32("model.visual.patch_embed.proj.bias")?;
        let pos_embed = pack.read_f32("model.visual.pos_embed.weight")?;
        let mut blocks = Vec::with_capacity(vc.depth);
        for i in 0..vc.depth {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(VitBlock {
                norm1_w: pack.read_f32(&format!("{p}.norm1.weight"))?,
                norm1_b: pack.read_f32(&format!("{p}.norm1.bias"))?,
                norm2_w: pack.read_f32(&format!("{p}.norm2.weight"))?,
                norm2_b: pack.read_f32(&format!("{p}.norm2.bias"))?,
                qkv_w: pack.read_f32(&format!("{p}.attn.qkv.weight"))?,
                qkv_b: pack.read_f32(&format!("{p}.attn.qkv.bias"))?,
                proj_w: pack.read_f32(&format!("{p}.attn.proj.weight"))?,
                proj_b: pack.read_f32(&format!("{p}.attn.proj.bias"))?,
                fc1_w: pack.read_f32(&format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: pack.read_f32(&format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: pack.read_f32(&format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: pack.read_f32(&format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }
        let merger_norm_w = pack.read_f32("model.visual.merger.norm.weight")?;
        let merger_norm_b = pack.read_f32("model.visual.merger.norm.bias")?;
        let lp0_w = pack.read_f32("linear_proj.0.weight")?;
        let lp0_b = pack.read_f32("linear_proj.0.bias")?;
        let lp2_w = pack.read_f32("linear_proj.2.weight")?;
        let lp2_b = pack.read_f32("linear_proj.2.bias")?;
        Ok(Self {
            cfg: vc,
            llm_hidden: pack.cfg.hidden_size,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            lp0_w,
            lp0_b,
            lp2_w,
            lp2_b,
        })
    }

    /// CPU reference forward: `[gh*gw, 1536]` -> `[num_tokens, llm_hidden]` FP32.
    pub fn forward_cpu_f32(&self, img: &PreprocessedImage) -> Result<Vec<f32>> {
        let [_, gh, gw] = img.grid_thw;
        let n = gh * gw;
        let d = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = d / heads;
        let inter = self.cfg.intermediate_size;
        let wpv = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        ensure!(img.pixel_values.len() == n * wpv, "pixel_values len mismatch");

        let mut h = linear_cpu(&img.pixel_values, &self.patch_w, &self.patch_b, n, wpv, d);
        let side = (self.cfg.num_position_embeddings as f64).sqrt() as usize;
        let pe = pos_embed_bilinear(&self.pos_embed, gh, gw, side, d, self.cfg.spatial_merge_size);
        for i in 0..h.len() {
            h[i] += pe[i];
        }

        let (cos, sin) = vision_rope_cos_sin(gh, gw, hd, self.cfg.spatial_merge_size);
        let scale = (hd as f32).sqrt().recip();

        for blk in &self.blocks {
            let xn = layernorm(&h, &blk.norm1_w, &blk.norm1_b, d);
            let qkv = linear_cpu(&xn, &blk.qkv_w, &blk.qkv_b, n, d, 3 * d);
            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * d];
            let mut v = vec![0.0f32; n * d];
            for t in 0..n {
                for hi in 0..heads {
                    let base = t * 3 * d;
                    let dst = t * d + hi * hd;
                    let c = &cos[t * hd..(t + 1) * hd];
                    let s = &sin[t * hd..(t + 1) * hd];
                    let half = hd / 2;
                    for i in 0..half {
                        let q0 = qkv[base + hi * hd + i];
                        let q1 = qkv[base + hi * hd + i + half];
                        q[dst + i] = q0 * c[i] - q1 * s[i];
                        q[dst + i + half] = q1 * c[i + half] + q0 * s[i + half];
                        let k0 = qkv[base + d + hi * hd + i];
                        let k1 = qkv[base + d + hi * hd + i + half];
                        k[dst + i] = k0 * c[i] - k1 * s[i];
                        k[dst + i + half] = k1 * c[i + half] + k0 * s[i + half];
                    }
                    v[dst..dst + hd].copy_from_slice(&qkv[base + 2 * d + hi * hd..base + 2 * d + (hi + 1) * hd]);
                }
            }
            let mut attn_out = vec![0.0f32; n * d];
            for hi in 0..heads {
                for tq in 0..n {
                    let mut scores = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    let qr = &q[tq * d + hi * hd..tq * d + (hi + 1) * hd];
                    for tk in 0..n {
                        let kr = &k[tk * d + hi * hd..tk * d + (hi + 1) * hd];
                        let dot: f32 = (0..hd).map(|j| qr[j] * kr[j]).sum::<f32>() * scale;
                        scores[tk] = dot;
                        if dot > mx {
                            mx = dot;
                        }
                    }
                    let mut se = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        se += *s;
                    }
                    let out_r = &mut attn_out[tq * d + hi * hd..tq * d + (hi + 1) * hd];
                    for tk in 0..n {
                        let p = scores[tk] / se;
                        let vr = &v[tk * d + hi * hd..tk * d + (hi + 1) * hd];
                        for j in 0..hd {
                            out_r[j] += p * vr[j];
                        }
                    }
                }
            }
            let proj = linear_cpu(&attn_out, &blk.proj_w, &blk.proj_b, n, d, d);
            for i in 0..h.len() {
                h[i] += proj[i];
            }

            let xn2 = layernorm(&h, &blk.norm2_w, &blk.norm2_b, d);
            let mut fc1 = linear_cpu(&xn2, &blk.fc1_w, &blk.fc1_b, n, d, inter);
            for x in &mut fc1 {
                *x = gelu_tanh(*x);
            }
            let fc2 = linear_cpu(&fc1, &blk.fc2_w, &blk.fc2_b, n, inter, d);
            for i in 0..h.len() {
                h[i] += fc2[i];
            }
        }

        // Merger norm (pre-shuffle LN over d=1152, then view(-1, 4608), disable_merger_proj=true)
        let merged = layernorm(&h, &self.merger_norm_w, &self.merger_norm_b, d);
        let nt = img.num_tokens;
        let mdim = self.cfg.merged_dim(); // 4608
        ensure!(merged.len() == nt * mdim, "merged dim mismatch");

        // External 2-layer `linear_proj`: Linear(4608->2560) + GELU + Linear(2560->2560)
        let mut p0 = linear_cpu(&merged, &self.lp0_w, &self.lp0_b, nt, mdim, self.llm_hidden);
        for x in &mut p0 {
            *x = gelu_exact(*x);
        }
        Ok(linear_cpu(&p0, &self.lp2_w, &self.lp2_b, nt, self.llm_hidden, self.llm_hidden))
    }

    /// CPU reference forward: `[gh*gw, 1536]` -> `[num_tokens, llm_hidden]` BF16 bits (`Vec<u16>`).
    pub fn forward_cpu(&self, img: &PreprocessedImage) -> Result<Vec<u16>> {
        Ok(self.forward_cpu_f32(img)?.into_iter().map(|v| half::bf16::from_f32(v).to_bits()).collect())
    }
}

// =============================================================================
// Stream-isolated GPU vision scratch pool (matches `vision_gpu.rs` F1 invariant:
// zero legacy-stream calls on `encode()`, so concurrent CUDA-Graph captures on
// the LLM worker thread can never be invalidated or raced!).
// =============================================================================

struct VisBuf {
    ptr: sys::CUdeviceptr,
    len: usize,
    stream: sys::CUstream,
}

impl VisBuf {
    fn alloc(stream: sys::CUstream, len: usize) -> Result<Self> {
        let bytes = len * std::mem::size_of::<f32>();
        let ptr = unsafe { result::malloc_async(stream, bytes) }
            .map_err(|e| anyhow!("ling32 vision alloc ({len} f32): {e:?}"))?;
        let buf = Self { ptr, len, stream };
        unsafe { result::memset_d8_async(buf.ptr, 0, bytes, stream) }
            .map_err(|e| anyhow!("ling32 vision memset: {e:?}"))?;
        Ok(buf)
    }

    fn view(&self, range: std::ops::Range<usize>) -> VisView {
        debug_assert!(range.start <= range.end && range.end <= self.len);
        VisView {
            ptr: self.ptr + (range.start * std::mem::size_of::<f32>()) as u64,
            len: range.end - range.start,
        }
    }
}

impl Drop for VisBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = result::free_async(self.ptr, self.stream);
        }
    }
}

impl DeviceSlice<f32> for VisBuf {
    fn len(&self) -> usize {
        self.len
    }
}
impl DevicePtr<f32> for VisBuf {
    fn device_ptr(&self) -> &sys::CUdeviceptr {
        &self.ptr
    }
}
impl DevicePtrMut<f32> for VisBuf {
    fn device_ptr_mut(&mut self) -> &mut sys::CUdeviceptr {
        &mut self.ptr
    }
}

#[derive(Clone, Copy)]
struct VisView {
    ptr: sys::CUdeviceptr,
    len: usize,
}
impl DeviceSlice<f32> for VisView {
    fn len(&self) -> usize {
        self.len
    }
}
impl DevicePtr<f32> for VisView {
    fn device_ptr(&self) -> &sys::CUdeviceptr {
        &self.ptr
    }
}

/// Cap per-buffer caching at 64 MiB (16M f32) so huge high-res attention score buffers
/// (`[N, N]` for 2048×2048 images) are stream-freed after the image finishes instead of pinned.
const POOL_MAX_CACHE_ELEMS: usize = 16 * 1024 * 1024;

struct VisPool {
    stream: sys::CUstream,
    free: Vec<VisBuf>,
}

impl VisPool {
    fn new(stream: sys::CUstream) -> Self {
        Self { stream, free: Vec::new() }
    }

    fn bucket(n: usize) -> usize {
        n.max(256).next_power_of_two()
    }

    fn get(&mut self, n: usize) -> Result<VisBuf> {
        let b = Self::bucket(n);
        if let Some(pos) = self.free.iter().position(|x| x.len == b) {
            return Ok(self.free.swap_remove(pos));
        }
        match VisBuf::alloc(self.stream, b) {
            Ok(buf) => Ok(buf),
            Err(_) => {
                self.free.clear();
                let _ = unsafe { result::stream::synchronize(self.stream) };
                VisBuf::alloc(self.stream, b)
            }
        }
    }

    fn put(&mut self, buf: VisBuf) {
        if buf.len <= POOL_MAX_CACHE_ELEMS {
            self.free.push(buf);
        }
        // Oversized buffers drop here -> `cuMemFreeAsync` on `self.stream`.
    }
}

struct GpuVitBlock {
    norm1_w: CudaSlice<f32>,
    norm1_b: CudaSlice<f32>,
    norm2_w: CudaSlice<f32>,
    norm2_b: CudaSlice<f32>,
    qkv_w: CudaSlice<f32>,
    qkv_b: CudaSlice<f32>,
    proj_w: CudaSlice<f32>,
    proj_b: CudaSlice<f32>,
    fc1_w: CudaSlice<f32>,
    fc1_b: CudaSlice<f32>,
    fc2_w: CudaSlice<f32>,
    fc2_b: CudaSlice<f32>,
}

const LAYERNORM_EPS: f32 = 1e-6;

/// Full GPU-accelerated Ling-3.2 vision tower (27-block `qwen3_moe_vit` + merger LayerNorm +
/// 2-layer `linear_proj` `4608 -> 2560 -> 2560` exact GELU) running FP32 cuBLAS + `gpu_vision.ptx`
/// on its own dedicated blocking CUDA stream with zero legacy-stream calls on `encode()`.
pub struct GpuLing32VisionTower {
    dev: Arc<CudaDevice>,
    ctx: sys::CUcontext,
    blas: CudaBlas,
    /// Declared before `stream` so scratch frees on `stream` before `stream` drops.
    pool: VisPool,
    stream: CudaStream,
    _module: sys::CUmodule,
    funcs: HashMap<&'static str, sys::CUfunction>,
    cfg: Ling32VisionConfig,
    llm_hidden: usize,
    pos_embed: Vec<f32>, // [2304, 1152] kept on host for bilinear interpolation
    patch_w: CudaSlice<f32>,
    patch_b: CudaSlice<f32>,
    blocks: Vec<GpuVitBlock>,
    merger_norm_w: CudaSlice<f32>,
    merger_norm_b: CudaSlice<f32>,
    lp0_w: CudaSlice<f32>,
    lp0_b: CudaSlice<f32>,
    lp2_w: CudaSlice<f32>,
    lp2_b: CudaSlice<f32>,
}

// Guarded by a Mutex inside `GpuForward`, so CUDA handles & scratch pool are never touched concurrently.
unsafe impl Send for GpuLing32VisionTower {}

#[inline]
fn dp_f32<P: DevicePtr<f32>>(s: &P) -> u64 {
    *s.device_ptr()
}

#[inline]
fn grid256(n: usize) -> (u32, u32, u32) {
    (n.div_ceil(256).max(1) as u32, 1, 1)
}

impl GpuLing32VisionTower {
    pub fn load(dev: &Arc<CudaDevice>, pack: &Ling32Pack) -> Result<Self> {
        let host = Ling32VisionTower::load(pack)?;
        Self::from_host(dev, host)
    }

    /// Build GPU tower from a loaded host `Ling32VisionTower` (also used by unit tests).
    pub fn from_host(dev: &Arc<CudaDevice>, host: Ling32VisionTower) -> Result<Self> {
        let ctx = *dev.cu_primary_ctx();
        unsafe { result::ctx::set_current(ctx) }.map_err(|e| anyhow!("ling32 vision ctx bind: {e:?}"))?;

        let stream = fork_blocking_stream(dev);
        let blas = CudaBlas::new(dev.clone())?;
        unsafe {
            blas.set_stream(Some(&stream))?;
        }
        let pool = VisPool::new(stream.stream);

        let ptx = CString::new(crate::ptx_embed::GPU_VISION).map_err(|e| anyhow!("gpu_vision ptx cstr: {e}"))?;
        let module = unsafe { result::module::load_data(ptx.as_ptr() as *const _) }
            .map_err(|e| anyhow!("cuModuleLoadData gpu_vision: {e:?}"))?;
        let fnames = [
            "vision_layernorm",
            "vision_add_inplace",
            "vision_bias_add",
            "vision_gelu_tanh",
            "vision_gelu",
            "vision_rope_split_transpose",
            "vision_softmax_rows",
            "vision_o_write",
        ];
        let mut funcs = HashMap::with_capacity(fnames.len());
        for &n in &fnames {
            let f = unsafe { result::module::get_function(module, CString::new(n).unwrap()) }
                .map_err(|e| anyhow!("gpu_vision::{n} missing: {e:?}"))?;
            funcs.insert(n, f);
        }

        // Upload weights ONCE at boot (before the LLM worker thread is spawned).
        // Host block weights are dropped at the end of this function, saving ~1.7 GB host RAM.
        let up = |v: &[f32]| -> Result<CudaSlice<f32>> {
            dev.htod_sync_copy(v).map_err(|e| anyhow!("ling32 vision weight upload: {e:?}"))
        };
        let mut blocks = Vec::with_capacity(host.blocks.len());
        for b in &host.blocks {
            blocks.push(GpuVitBlock {
                norm1_w: up(&b.norm1_w)?,
                norm1_b: up(&b.norm1_b)?,
                norm2_w: up(&b.norm2_w)?,
                norm2_b: up(&b.norm2_b)?,
                qkv_w: up(&b.qkv_w)?,
                qkv_b: up(&b.qkv_b)?,
                proj_w: up(&b.proj_w)?,
                proj_b: up(&b.proj_b)?,
                fc1_w: up(&b.fc1_w)?,
                fc1_b: up(&b.fc1_b)?,
                fc2_w: up(&b.fc2_w)?,
                fc2_b: up(&b.fc2_b)?,
            });
        }

        Ok(Self {
            dev: dev.clone(),
            ctx,
            blas,
            pool,
            stream,
            _module: module,
            funcs,
            cfg: host.cfg,
            llm_hidden: host.llm_hidden,
            pos_embed: host.pos_embed,
            patch_w: up(&host.patch_w)?,
            patch_b: up(&host.patch_b)?,
            blocks,
            merger_norm_w: up(&host.merger_norm_w)?,
            merger_norm_b: up(&host.merger_norm_b)?,
            lp0_w: up(&host.lp0_w)?,
            lp0_b: up(&host.lp0_b)?,
            lp2_w: up(&host.lp2_w)?,
            lp2_b: up(&host.lp2_b)?,
        })
    }

    fn launch(&self, name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32, params: &mut [*mut c_void]) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("gpu_vision::{name} missing"))?;
        unsafe { result::launch_kernel(f, grid, block, smem, self.stream.stream, params) }
            .map_err(|e| anyhow!("gpu_vision::{name} launch: {e:?}"))
    }

    fn gemm<X: DevicePtr<f32>>(&self, w: &CudaSlice<f32>, x: &X, out: &mut VisBuf, inn: usize, outn: usize, n: usize) -> Result<()> {
        let cfg = GemmConfig::<f32> {
            transa: OP::CUBLAS_OP_T,
            transb: OP::CUBLAS_OP_N,
            m: outn as i32,
            n: n as i32,
            k: inn as i32,
            alpha: 1.0,
            lda: inn as i32,
            ldb: inn as i32,
            beta: 0.0,
            ldc: outn as i32,
        };
        unsafe { self.blas.gemm(cfg, w, x, out).map_err(|e| anyhow!("ling32 vision sgemm ({outn}x{n}x{inn}): {e:?}")) }
    }

    fn layernorm(&self, out: &mut VisBuf, x: &VisBuf, w: &CudaSlice<f32>, b: &CudaSlice<f32>, n: usize, dim: usize) -> Result<()> {
        let mut p_out = dp_f32(out);
        let mut p_x = dp_f32(x);
        let mut p_w = dp_f32(w);
        let mut p_b = dp_f32(b);
        let mut n_i = n as i32;
        let mut d_i = dim as i32;
        let mut eps = LAYERNORM_EPS;
        let mut args: [*mut c_void; 7] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        self.launch("vision_layernorm", (n as u32, 1, 1), (256, 1, 1), (2 * 256 * 4) as u32, &mut args)
    }

    fn bias_add(&self, out: &mut VisBuf, bias: &CudaSlice<f32>, rows: usize, outn: usize) -> Result<()> {
        let mut p_out = dp_f32(out);
        let mut p_b = dp_f32(bias);
        let mut r_i = rows as i32;
        let mut o_i = outn as i32;
        let mut args: [*mut c_void; 4] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut o_i as *mut _ as *mut c_void,
        ];
        self.launch("vision_bias_add", grid256(rows * outn), (256, 1, 1), 0, &mut args)
    }

    fn add_inplace(&self, out: &mut VisBuf, src: &VisBuf, n: usize) -> Result<()> {
        let mut p_out = dp_f32(out);
        let mut p_src = dp_f32(src);
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 3] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut p_src as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        self.launch("vision_add_inplace", grid256(n), (256, 1, 1), 0, &mut args)
    }

    fn gelu_tanh(&self, out: &mut VisBuf, n: usize) -> Result<()> {
        let mut p_out = dp_f32(out);
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 2] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        self.launch("vision_gelu_tanh", grid256(n), (256, 1, 1), 0, &mut args)
    }

    fn gelu_exact_gpu(&self, out: &mut VisBuf, n: usize) -> Result<()> {
        let mut p_out = dp_f32(out);
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 2] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        self.launch("vision_gelu", grid256(n), (256, 1, 1), 0, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        qkv: &VisBuf,
        cos: &VisBuf,
        sin: &VisBuf,
        out: &mut VisBuf,
        n: usize,
        qo: &VisBuf,
        ko: &VisBuf,
        vo: &VisBuf,
        scores: &mut VisBuf,
        head_o: &mut VisBuf,
    ) -> Result<()> {
        let heads = self.cfg.num_heads;
        let hidden = self.cfg.hidden_size;
        let hd = hidden / heads;
        let scale = (hd as f32).sqrt().recip();
        let nhd = n * hd;
        let nhead = heads * nhd;

        {
            let mut p_qkv = dp_f32(qkv);
            let mut p_cos = dp_f32(cos);
            let mut p_sin = dp_f32(sin);
            let mut p_qo = dp_f32(qo);
            let mut p_ko = dp_f32(ko);
            let mut p_vo = dp_f32(vo);
            let mut n_i = n as i32;
            let mut h_i = heads as i32;
            let mut d_i = hidden as i32;
            let mut hd_i = hd as i32;
            let mut args: [*mut c_void; 10] = [
                &mut p_qkv as *mut _ as *mut c_void,
                &mut p_cos as *mut _ as *mut c_void,
                &mut p_sin as *mut _ as *mut c_void,
                &mut p_qo as *mut _ as *mut c_void,
                &mut p_ko as *mut _ as *mut c_void,
                &mut p_vo as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut h_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            self.launch("vision_rope_split_transpose", grid256(nhead), (256, 1, 1), 0, &mut args)?;
        }

        for h in 0..heads {
            let st = h * nhd;
            let qv = qo.view(st..st + nhd);
            let kv = ko.view(st..st + nhd);
            let vv = vo.view(st..st + nhd);
            // S = scale * (Q @ K^T) -> col-major [N, N] at scores[tq + tk * N]
            let cfg_qk = GemmConfig::<f32> {
                transa: OP::CUBLAS_OP_T,
                transb: OP::CUBLAS_OP_N,
                m: n as i32,
                n: n as i32,
                k: hd as i32,
                alpha: scale,
                lda: hd as i32,
                ldb: hd as i32,
                beta: 0.0,
                ldc: n as i32,
            };
            unsafe {
                self.blas
                    .gemm(cfg_qk, &qv, &kv, scores)
                    .map_err(|e| anyhow!("ling32 vision QK gemm: {e:?}"))?;
            }
            {
                let mut p_s = dp_f32(scores);
                let mut n_i = n as i32;
                let mut args: [*mut c_void; 2] = [
                    &mut p_s as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ];
                self.launch("vision_softmax_rows", grid256(n), (256, 1, 1), 0, &mut args)?;
            }
            // O = P @ V -> col-major [N, hd] at head_o[tq + d * N]
            let cfg_pv = GemmConfig::<f32> {
                transa: OP::CUBLAS_OP_N,
                transb: OP::CUBLAS_OP_T,
                m: n as i32,
                n: hd as i32,
                k: n as i32,
                alpha: 1.0,
                lda: n as i32,
                ldb: hd as i32,
                beta: 0.0,
                ldc: n as i32,
            };
            unsafe {
                self.blas
                    .gemm(cfg_pv, scores, &vv, head_o)
                    .map_err(|e| anyhow!("ling32 vision PV gemm: {e:?}"))?;
            }
            {
                let mut p_o = dp_f32(head_o);
                let mut p_out = dp_f32(out);
                let mut n_i = n as i32;
                let mut d_i = hidden as i32;
                let mut hd_i = hd as i32;
                let mut hi = h as i32;
                let mut args: [*mut c_void; 6] = [
                    &mut p_o as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut hi as *mut _ as *mut c_void,
                ];
                self.launch("vision_o_write", grid256(nhd), (256, 1, 1), 0, &mut args)?;
            }
        }
        Ok(())
    }

    fn upload(&mut self, host: &[f32]) -> Result<VisBuf> {
        let buf = self.pool.get(host.len())?;
        unsafe { result::memcpy_htod_async(buf.ptr, host, self.stream.stream) }
            .map_err(|e| anyhow!("ling32 vision htod_async: {e:?}"))?;
        Ok(buf)
    }

    fn to_host(&self, buf: &VisBuf, n: usize) -> Result<Vec<f32>> {
        ensure!(n <= buf.len, "ling32 vision to_host overflow ({n} > {})", buf.len);
        let mut v = vec![0.0f32; n];
        unsafe { result::memcpy_dtoh_async(&mut v, buf.ptr, self.stream.stream) }
            .map_err(|e| anyhow!("ling32 vision dtoh_async: {e:?}"))?;
        self.sync()?;
        Ok(v)
    }

    fn sync(&self) -> Result<()> {
        unsafe { result::stream::synchronize(self.stream.stream) }.map_err(|e| anyhow!("ling32 vision sync: {e:?}"))
    }

    /// Encode one preprocessed image on GPU to FP32 embeddings `[num_tokens, llm_hidden]`.
    pub fn encode_f32(&mut self, img: &PreprocessedImage) -> Result<Vec<f32>> {
        unsafe { result::ctx::set_current(self.ctx) }.map_err(|e| anyhow!("ling32 vision ctx bind: {e:?}"))?;
        let [_, gh, gw] = img.grid_thw;
        let n = gh * gw;
        let hidden = self.cfg.hidden_size;
        let heads = self.cfg.num_heads;
        let hd = hidden / heads;
        let inter = self.cfg.intermediate_size;
        let merge = self.cfg.spatial_merge_size;
        let wpv = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        ensure!(img.pixel_values.len() == n * wpv, "pixel_values len mismatch ({} vs {})", img.pixel_values.len(), n * wpv);

        let side = (self.cfg.num_position_embeddings as f64).sqrt() as usize;
        let pe = pos_embed_bilinear(&self.pos_embed, gh, gw, side, hidden, merge);
        let (cos, sin) = vision_rope_cos_sin(gh, gw, hd, merge);

        let r = self.forward_dev(&img.pixel_values, &pe, &cos, &sin, n, img.num_tokens, hidden, heads, hd, inter, wpv);
        // Drain stream before host slices (`pixel_values`, `pe`, `cos`, `sin`) can drop, even on Err.
        let drained = self.sync();
        let out = r?;
        drained?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &mut self,
        pixel_values: &[f32],
        pe: &[f32],
        cos: &[f32],
        sin: &[f32],
        n: usize,
        nt: usize,
        hidden: usize,
        heads: usize,
        hd: usize,
        inter: usize,
        wpv: usize,
    ) -> Result<Vec<f32>> {
        let pv = self.upload(pixel_values)?;
        let pe_g = self.upload(pe)?;
        let cos_g = self.upload(cos)?;
        let sin_g = self.upload(sin)?;

        // 1. patch_embed + pos_embed
        let mut h = self.pool.get(n * hidden)?;
        self.gemm(&self.patch_w, &pv, &mut h, wpv, hidden, n)?;
        self.bias_add(&mut h, &self.patch_b, n, hidden)?;
        self.add_inplace(&mut h, &pe_g, n * hidden)?;

        // 2. 27 ViT blocks
        let aq = self.pool.get(heads * n * hd)?;
        let ak = self.pool.get(heads * n * hd)?;
        let av = self.pool.get(heads * n * hd)?;
        let mut scores = self.pool.get(n * n)?;
        let mut head_o = self.pool.get(n * hd)?;
        let mut norm_buf = self.pool.get(n * hidden)?;
        let mut qkv = self.pool.get(n * 3 * hidden)?;
        let mut attn = self.pool.get(n * hidden)?;
        let mut proj = self.pool.get(n * hidden)?;
        let mut fc1 = self.pool.get(n * inter)?;

        for bi in 0..self.blocks.len() {
            let blk = &self.blocks[bi];
            self.layernorm(&mut norm_buf, &h, &blk.norm1_w, &blk.norm1_b, n, hidden)?;
            self.gemm(&blk.qkv_w, &norm_buf, &mut qkv, hidden, 3 * hidden, n)?;
            self.bias_add(&mut qkv, &blk.qkv_b, n, 3 * hidden)?;
            self.attention(&qkv, &cos_g, &sin_g, &mut attn, n, &aq, &ak, &av, &mut scores, &mut head_o)?;
            self.gemm(&blk.proj_w, &attn, &mut proj, hidden, hidden, n)?;
            self.bias_add(&mut proj, &blk.proj_b, n, hidden)?;
            self.add_inplace(&mut h, &proj, n * hidden)?;

            self.layernorm(&mut norm_buf, &h, &blk.norm2_w, &blk.norm2_b, n, hidden)?;
            self.gemm(&blk.fc1_w, &norm_buf, &mut fc1, hidden, inter, n)?;
            self.bias_add(&mut fc1, &blk.fc1_b, n, inter)?;
            self.gelu_tanh(&mut fc1, n * inter)?;
            self.gemm(&blk.fc2_w, &fc1, &mut proj, inter, hidden, n)?;
            self.bias_add(&mut proj, &blk.fc2_b, n, hidden)?;
            self.add_inplace(&mut h, &proj, n * hidden)?;
        }

        self.pool.put(aq);
        self.pool.put(ak);
        self.pool.put(av);
        self.pool.put(scores);
        self.pool.put(head_o);
        self.pool.put(qkv);
        self.pool.put(attn);
        self.pool.put(proj);
        self.pool.put(fc1);
        self.pool.put(pv);
        self.pool.put(pe_g);
        self.pool.put(cos_g);
        self.pool.put(sin_g);

        // 3. Merger norm (pre-shuffle LN over hidden=1152 -> viewed as [nt, 4608], disable_merger_proj=true)
        self.layernorm(&mut norm_buf, &h, &self.merger_norm_w, &self.merger_norm_b, n, hidden)?;
        self.pool.put(h);

        // 4. External 2-layer `linear_proj`: Linear(4608->2560) + GELU(erf) + Linear(2560->2560)
        let mdim = self.cfg.merged_dim();
        let d = self.llm_hidden;
        ensure!(n * hidden == nt * mdim, "merged dim mismatch ({} vs {})", n * hidden, nt * mdim);
        let mut p0 = self.pool.get(nt * d)?;
        self.gemm(&self.lp0_w, &norm_buf, &mut p0, mdim, d, nt)?;
        self.pool.put(norm_buf);
        self.bias_add(&mut p0, &self.lp0_b, nt, d)?;
        self.gelu_exact_gpu(&mut p0, nt * d)?;

        let mut p2 = self.pool.get(nt * d)?;
        self.gemm(&self.lp2_w, &p0, &mut p2, d, d, nt)?;
        self.pool.put(p0);
        self.bias_add(&mut p2, &self.lp2_b, nt, d)?;

        let out = self.to_host(&p2, nt * d)?;
        self.pool.put(p2);
        Ok(out)
    }

    /// Encode one preprocessed image on GPU to BF16 embeddings `[num_tokens, llm_hidden]` (host `Vec<u16>`
    /// ready to splice on head and broadcast to TP nodes).
    pub fn encode(&mut self, img: &PreprocessedImage) -> Result<Vec<u16>> {
        let out_f32 = self.encode_f32(img)?;
        Ok(out_f32.into_iter().map(|v| half::bf16::from_f32(v).to_bits()).collect())
    }
}

impl Drop for GpuLing32VisionTower {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        let _ = self.sync();
        self.pool.free.clear();
        let _ = self.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_vision_tower_matches_cpu_oracle() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let cfg = Ling32VisionConfig {
            depth: 2,
            hidden_size: 144, // 2 heads * hd=72
            intermediate_size: 256,
            num_heads: 2,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 576,
            num_position_embeddings: 16, // 4x4 grid
            disable_merger_proj: true,
        };
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let wpv = 3 * 2 * 16 * 16;
        let mdim = cfg.merged_dim();
        let llm_d = 192usize;

        let mut s = 0x1234_5678_9abc_def0u64;
        let mut nxt = |scale: f32| -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((s >> 40) as f32) / 16777216.0) - 0.5) * 2.0 * scale
        };
        let mut mk = |n: usize, sc: f32| -> Vec<f32> { (0..n).map(|_| nxt(sc)).collect() };

        let mut blocks = Vec::new();
        for _ in 0..cfg.depth {
            blocks.push(VitBlock {
                norm1_w: mk(d, 0.5).into_iter().map(|v| 1.0 + v).collect(),
                norm1_b: mk(d, 0.1),
                norm2_w: mk(d, 0.5).into_iter().map(|v| 1.0 + v).collect(),
                norm2_b: mk(d, 0.1),
                qkv_w: mk(3 * d * d, 0.08),
                qkv_b: mk(3 * d, 0.05),
                proj_w: mk(d * d, 0.08),
                proj_b: mk(d, 0.05),
                fc1_w: mk(inter * d, 0.08),
                fc1_b: mk(inter, 0.05),
                fc2_w: mk(d * inter, 0.08),
                fc2_b: mk(d, 0.05),
            });
        }
        let host = Ling32VisionTower {
            cfg: cfg.clone(),
            llm_hidden: llm_d,
            patch_w: mk(d * wpv, 0.03),
            patch_b: mk(d, 0.05),
            pos_embed: mk(16 * d, 0.1),
            blocks,
            merger_norm_w: mk(d, 0.5).into_iter().map(|v| 1.0 + v).collect(),
            merger_norm_b: mk(d, 0.1),
            lp0_w: mk(llm_d * mdim, 0.05),
            lp0_b: mk(llm_d, 0.05),
            lp2_w: mk(llm_d * llm_d, 0.05),
            lp2_b: mk(llm_d, 0.05),
        };
        let img = PreprocessedImage {
            grid_thw: [1, 4, 6],
            pixel_values: mk(24 * wpv, 1.0),
            num_tokens: 6,
        };
        let cpu_out = host.forward_cpu_f32(&img)?;
        let mut gpu = GpuLing32VisionTower::from_host(&dev, host)?;
        let gpu_out = gpu.encode_f32(&img)?;
        assert_eq!(cpu_out.len(), gpu_out.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in gpu_out.iter().zip(&cpu_out) {
            let diff = (a - b) as f64;
            num += diff * diff;
            den += (b as f64) * (b as f64);
        }
        let rel_l2 = (num / den.max(1e-12)).sqrt();
        assert!(rel_l2 < 1e-4, "GPU vs CPU vision tower rel_l2={rel_l2}");
        Ok(())
    }

    #[test]
    #[ignore]
    fn real_pack_gpu_tower_matches_pytorch_ref_and_benchmarks() -> Result<()> {
        let pack_dir = std::path::Path::new("/path/to/models/Ling-3.2-Air-NVFP4");
        let dev = CudaDevice::new(0)?;
        let pack = Ling32Pack::open(pack_dir)?;
        let t_load = std::time::Instant::now();
        let mut gpu = GpuLing32VisionTower::load(&dev, &pack)?;
        eprintln!("Loaded GpuLing32VisionTower in {:.2}s", t_load.elapsed().as_secs_f64());

        // 1. Exact parity against PyTorch reference (/tmp/ling32_vis_ref_64x96.png -> /tmp/ling32_vis_ref_out.npy)
        let img64 = image::open("/tmp/ling32_vis_ref_64x96.png")?;
        let pre64 = crate::ling32::vision::preproc::preprocess_image(&img64, 4096)?;
        let out64 = gpu.encode_f32(&pre64)?;
        let raw_npy = std::fs::read("/tmp/ling32_vis_ref_out.npy")?;
        // Skip numpy v1.0 header: 10 bytes + header_len
        let hlen = u16::from_le_bytes([raw_npy[8], raw_npy[9]]) as usize;
        let ref_bytes = &raw_npy[10 + hlen..];
        let ref_f32: Vec<f32> = ref_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(out64.len(), ref_f32.len());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&a, &b) in out64.iter().zip(&ref_f32) {
            let d = (a - b) as f64;
            num += d * d;
            den += (b as f64) * (b as f64);
        }
        let rel_l2 = (num / den.max(1e-12)).sqrt();
        eprintln!("Real pack 64x96 GPU vs PyTorch rel_l2 = {rel_l2:.3e}");
        assert!(rel_l2 < 1e-4, "Real pack GPU vs PyTorch rel_l2={rel_l2}");

        // 2. Speed benchmark on 512x512 (1024 patches) and 1024x1024 (4096 patches)
        for &(w, h) in &[(512u32, 512u32), (1024, 1024)] {
            let synth = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([(x & 255) as u8, (y & 255) as u8, ((x ^ y) & 255) as u8])
            }));
            let pre = crate::ling32::vision::preproc::preprocess_image(&synth, 4096)?;
            let t0 = std::time::Instant::now();
            let emb = gpu.encode(&pre)?;
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("GPU encode {w}x{h} ({} patches -> {} tokens): {:.3}s (emb len={})",
                pre.grid_thw[1] * pre.grid_thw[2], pre.num_tokens, dt, emb.len());
            assert_eq!(emb.len(), pre.num_tokens * 2560);
        }
        Ok(())
    }
}
