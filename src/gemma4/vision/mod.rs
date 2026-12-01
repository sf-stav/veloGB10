//! `gemma4::vision` — Gemma 4 550M Vision Transformer (`patch_size = 16`, `pooling_kernel_size = 3`,
//! factorized 2D learned position embeddings `[2, 10240, 1152]`, 2D axial RoPE `theta = 100`,
//! `27L`, `H = 1152`, `16H`, `HD = 72`, `V6` EXL3 / BF16) preprocessing, image decoding,
//! GPU forward pass, and bidirectional prompt splicing.
//!
//! # Resolution & Pooling Geometry (`google/gemma-4-31B-it`)
//! - Patch size `P = 16`, spatial pooling `K = 3` (3×3 = 9 patches → 1 soft visual token).
//! - Resized image dimensions `(H, W)` are exact multiples of `P * K = 48`.
//! - Standard visual token budgets (`vision_soft_tokens_per_image`): `70, 140, 280 (default), 560, 1120`.
//! - Raw patch grid `(gh, gw) = (H / 16, W / 16)` with `(gh / 3) * (gw / 3) <= budget` soft tokens.
//! - Each image placeholder `<|image|>` in the rendered prompt expands to:
//!   `<|image>` (`255999`) + `N × <|image|>` (`258880`) + `<image|>` (`258882`),
//!   with all `N` visual tokens sharing a unique non-zero `span_id` so text attention treats them
//!   bidirectionally (`use_bidirectional_attention = "vision"`).
//! - In `igor255/gemma-4-31b-it-exl3-sc` (`V6`), EXL3 pads `intermediate_size = 4304 -> 4352 = 34×128`,
//!   so EVERY vision linear (`patch_embedder`, 27×7 encoder linears, `embed_vision`) is 100% 128-aligned
//!   and executes at full Blackwell Tensor Core speed via `d41x_dw` / `d41x_dd`!

use super::config::{Gemma4Config, RopeParams, VisionConfig};
use super::gpu::{build_inv_freq, dp, G4Kernels, KArgs};
use super::model::G4Linear;
use super::pack::Gemma4Pack;
use crate::dsv41::weights::{Accum, Act, ActDtype, DevPtr, Launch, Scratch, Shard};
use anyhow::{bail, ensure, Context, Result};
use base64::Engine as _;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use image::{imageops::FilterType, ImageReader, Limits};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

/// Standard Gemma 4 visual token budgets.
pub const DEFAULT_VISUAL_BUDGET: usize = 280;
pub const MAX_VISUAL_BUDGET: usize = 1120;
pub const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;

/// Computed resized geometry for one image under a visual token budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    pub height: usize,
    pub width: usize,
    /// Raw patch grid `(height / 16, width / 16)`.
    pub patch_h: usize,
    pub patch_w: usize,
    /// Pooled soft-token grid `(patch_h / 3, patch_w / 3)`.
    pub pool_h: usize,
    pub pool_w: usize,
}

impl ImageGrid {
    #[inline]
    pub const fn num_patches(self) -> usize { self.patch_h * self.patch_w }
    #[inline]
    pub const fn num_soft_tokens(self) -> usize { self.pool_h * self.pool_w }
}

/// Decoded and patchified image ready for GPU ViT encoding.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    pub grid: ImageGrid,
    /// `[num_patches][3 * patch_size * patch_size]` f32 in `[-1, 1]`.
    pub patches: Vec<f32>,
    /// Per-patch `(y, x)` coordinates.
    pub coords: Vec<(u32, u32)>,
}

/// Choose aspect-ratio-preserving `(height, width)` multiples of `patch * pool` (`48px`) such
/// that `num_soft_tokens <= max_soft_tokens` and `num_patches <= position_embedding_size`.
pub fn compute_image_grid(src_h: usize, src_w: usize, vc: &VisionConfig, max_soft_tokens: usize) -> Result<ImageGrid> {
    ensure!(src_h > 0 && src_w > 0, "gemma4 vision: empty image {src_h}x{src_w}");
    let mult = vc.grid_multiple(); // 48
    let budget = max_soft_tokens.max(1).min(vc.position_embedding_size / (vc.pooling_kernel_size * vc.pooling_kernel_size));

    let aspect = src_w as f64 / src_h as f64;
    let ideal_h = ((budget as f64) / aspect).sqrt();
    let ideal_w = ideal_h * aspect;

    let mut best: Option<(f64, usize, usize)> = None;
    let ph_lo = (ideal_h.floor() as usize).max(1);
    let ph_hi = (ideal_h.ceil() as usize).max(1);
    for ph in ph_lo.saturating_sub(1).max(1)..=ph_hi + 1 {
        let max_pw = (budget / ph).max(1);
        let cand_pw = (ideal_w.round() as usize).clamp(1, max_pw);
        for pw in cand_pw.saturating_sub(1).max(1)..=max_pw.min(cand_pw + 1) {
            if ph * pw > budget { continue; }
            let area_ratio = (ph * pw) as f64 / budget as f64;
            let got_aspect = pw as f64 / ph as f64;
            let aspect_err = (got_aspect / aspect).ln().abs();
            let score = area_ratio - 0.5 * aspect_err;
            if best.map_or(true, |b| score > b.0) {
                best = Some((score, ph, pw));
            }
        }
    }
    let (_, pool_h, pool_w) = best.unwrap_or((0.0, 1, 1));
    let patch_h = pool_h * vc.pooling_kernel_size;
    let patch_w = pool_w * vc.pooling_kernel_size;
    Ok(ImageGrid {
        height: pool_h * mult,
        width: pool_w * mult,
        patch_h,
        patch_w,
        pool_h,
        pool_w,
    })
}

/// Decode an OpenAI `data:image/...;base64,...` payload, enforce safety limits, resize to the
/// Gemma 4 `48px` grid for `max_soft_tokens`, and extract normalized patches + `(y, x)` coordinates.
pub fn decode_and_prepare_image(url: &str, vc: &VisionConfig, max_soft_tokens: usize) -> Result<PreparedImage> {
    let raw_bytes = decode_data_url(url)?;
    ensure!(raw_bytes.len() <= MAX_IMAGE_BYTES, "gemma4 vision: image payload {} B exceeds {} B limit", raw_bytes.len(), MAX_IMAGE_BYTES);
    let mut reader = ImageReader::new(Cursor::new(&raw_bytes))
        .with_guessed_format()
        .context("gemma4 vision: guess image format")?;
    let mut lim = Limits::default();
    lim.max_image_width = Some(MAX_IMAGE_DIM);
    lim.max_image_height = Some(MAX_IMAGE_DIM);
    lim.max_alloc = Some(MAX_IMAGE_PIXELS * 4);
    reader.limits(lim);
    let img = reader.decode().context("gemma4 vision: decode image")?;
    let (src_w, src_h) = (img.width() as usize, img.height() as usize);
    ensure!((src_w as u64) * (src_h as u64) <= MAX_IMAGE_PIXELS, "gemma4 vision: image exceeds 64 MP cap");
    let grid = compute_image_grid(src_h, src_w, vc, max_soft_tokens)?;
    let resized = img.resize_exact(grid.width as u32, grid.height as u32, FilterType::CatmullRom).to_rgb8();
    let (patches, coords) = patchify_rgb_u8(resized.as_raw(), grid, vc.patch_size)?;
    Ok(PreparedImage { grid, patches, coords })
}

fn decode_data_url(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(',')
            .context("gemma4 vision: malformed data: URL (missing comma)")?;
        ensure!(meta.ends_with(";base64"), "gemma4 vision: only base64 data: URLs are supported");
        let clean: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .context("gemma4 vision: invalid base64 image data")
    } else {
        bail!("gemma4 vision: only inline base64 data: URLs are accepted (remote/local URLs rejected for security)")
    }
}

/// Extract normalized `[num_patches][3 * patch_size * patch_size]` f32 patches in `[-1, 1]`
/// (standard SigLIP/Gemma `(px / 255.0 - 0.5) * 2.0`) and `(row, col)` 2D patch coordinates.
pub fn patchify_rgb_u8(rgb: &[u8], grid: ImageGrid, patch_size: usize) -> Result<(Vec<f32>, Vec<(u32, u32)>)> {
    let expected = grid.height * grid.width * 3;
    ensure!(rgb.len() == expected, "gemma4 vision: rgb len {} != {}", rgb.len(), expected);
    let pdim = 3 * patch_size * patch_size;
    let mut patches = Vec::with_capacity(grid.num_patches() * pdim);
    let mut coords = Vec::with_capacity(grid.num_patches());
    for py in 0..grid.patch_h {
        for px in 0..grid.patch_w {
            coords.push((py as u32, px as u32));
            for dy in 0..patch_size {
                let y = py * patch_size + dy;
                for dx in 0..patch_size {
                    let x = px * patch_size + dx;
                    let off = (y * grid.width + x) * 3;
                    for c in 0..3 {
                        patches.push((rgb[off + c] as f32 / 255.0) * 2.0 - 1.0);
                    }
                }
            }
        }
    }
    Ok((patches, coords))
}

/// Splice image soft-token placeholders into tokenized prompt IDs and produce parallel `span_ids`
/// (0 = causal text token, `1..=n_images` = bidirectional vision span id per image).
///
/// Replaces each occurrence of `image_token_id` with `[boi, image_token_id × n_soft, eoi]`
/// and returns `(expanded_ids, span_ids, splice_starts)`.
pub fn splice_image_tokens(
    prompt_ids: &[u32],
    image_soft_counts: &[usize],
    boi_id: u32,
    image_id: u32,
    eoi_id: u32,
) -> Result<(Vec<u32>, Vec<u32>, Vec<(usize, usize)>)> {
    let mut out_ids = Vec::with_capacity(prompt_ids.len() + image_soft_counts.iter().sum::<usize>());
    let mut out_spans = Vec::with_capacity(out_ids.capacity());
    let mut splices = Vec::with_capacity(image_soft_counts.len());
    let mut img_idx = 0usize;

    for &tok in prompt_ids {
        if tok == image_id {
            ensure!(img_idx < image_soft_counts.len(),
                    "gemma4 vision: prompt has more <|image|> placeholders than supplied images ({})", image_soft_counts.len());
            let n_soft = image_soft_counts[img_idx];
            let span_id = (img_idx + 1) as u32;
            out_ids.push(boi_id);
            out_spans.push(0);
            let start_row = out_ids.len();
            for _ in 0..n_soft {
                out_ids.push(image_id);
                out_spans.push(span_id);
            }
            splices.push((start_row, n_soft));
            out_ids.push(eoi_id);
            out_spans.push(0);
            img_idx += 1;
        } else {
            out_ids.push(tok);
            out_spans.push(0);
        }
    }
    ensure!(img_idx == image_soft_counts.len(),
            "gemma4 vision: {} images supplied but prompt had only {img_idx} <|image|> placeholders", image_soft_counts.len());
    Ok((out_ids, out_spans, splices))
}

// ============================================================================
// GPU 550M Vision Tower (Head-only; runs V6 EXL3 via `d41x_dw` / `d41x_dd`)
// ============================================================================

pub struct VisionLayer {
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub pre_ffn_norm: CudaSlice<u16>,
    pub post_ffn_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub wq: G4Linear,
    pub wk: G4Linear,
    pub wv: G4Linear,
    pub wo: G4Linear,
    pub w_gate: G4Linear,
    pub w_up: G4Linear,
    pub w_down: G4Linear,
    /// Actual stored MLP width (4352 in EXL3 V6 packs, 4304 in BF16).
    pub mlp_inner: usize,
}

/// Complete GPU-resident Gemma 4 550M Vision Tower + `embed_vision` projection (loaded on rank 0).
pub struct VisionTower {
    pub dev: Arc<CudaDevice>,
    pub k: &'static G4Kernels,
    pub vc: VisionConfig,
    pub text_hidden: usize,
    pub patch_proj: G4Linear,
    pub pos_table: CudaSlice<u16>, // [2, position_embedding_size, hidden_size] bf16
    pub std_bias: Option<CudaSlice<u16>>,
    pub std_scale: Option<CudaSlice<u16>>,
    pub embed_proj: G4Linear,
    pub inv_freq_2d: CudaSlice<f32>, // [18] for 36-dim axial half (HD=72)
    pub layers: Vec<VisionLayer>,
}

fn load_bf16(dev: &Arc<CudaDevice>, pack: &Gemma4Pack, name: &str) -> Result<CudaSlice<u16>> {
    let t = pack.tensor(name)?;
    Ok(dev.htod_sync_copy(&pack.read_u16(t)?)?)
}

impl VisionTower {
    /// Load the 550M Vision Tower from a Gemma 4 pack if vision weights are present.
    pub fn load(dir: &Path, dev: &Arc<CudaDevice>, cfg: &Gemma4Config) -> Result<Option<Self>> {
        let Some(vc) = &cfg.vision else { return Ok(None) };
        let pack = Gemma4Pack::open(dir)?;
        if !pack.has("model.vision_tower.patch_embedder.position_embedding_table") {
            return Ok(None);
        }
        let k = G4Kernels::global(dev)?;
        k.bind_ctx()?;
        let prog = crate::boot_report::Progress::new(
            "loading Vision Tower",
            (vc.num_hidden_layers + 2) as u64,
            crate::boot_report::Unit::Items("blocks"),
        );
        let patch_proj = G4Linear::load(
            dev,
            &pack,
            &pack.linear("model.vision_tower.patch_embedder.input_proj")?,
            Shard::Whole,
        )?;
        let pos_table = load_bf16(dev, &pack, "model.vision_tower.patch_embedder.position_embedding_table")?;
        let std_bias = if vc.standardize && pack.has("model.vision_tower.std_bias") {
            Some(load_bf16(dev, &pack, "model.vision_tower.std_bias")?)
        } else {
            None
        };
        let std_scale = if vc.standardize && pack.has("model.vision_tower.std_scale") {
            Some(load_bf16(dev, &pack, "model.vision_tower.std_scale")?)
        } else {
            None
        };
        prog.add(1);
        let embed_proj = G4Linear::load(
            dev,
            &pack,
            &pack.linear("model.embed_vision.embedding_projection")?,
            Shard::Whole,
        )?;
        prog.add(1);

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for l in 0..vc.num_hidden_layers {
            let lp = format!("model.vision_tower.encoder.layers.{l}");
            // Gemma 4 Vision wraps linears under `.linear.*` (EXL3 V6) or plain `.weight`
            let load_lin = |sub: &str| -> Result<G4Linear> {
                let with_lin = format!("{lp}.{sub}.linear");
                let r = if pack.has(&format!("{with_lin}.trellis")) || pack.has(&format!("{with_lin}.weight")) {
                    pack.linear(&with_lin)?
                } else {
                    pack.linear(&format!("{lp}.{sub}"))?
                };
                G4Linear::load(dev, &pack, &r, Shard::Whole)
            };
            let w_gate = load_lin("mlp.gate_proj")?;
            let mlp_inner = w_gate.local_out;
            layers.push(VisionLayer {
                input_norm: load_bf16(dev, &pack, &format!("{lp}.input_layernorm.weight"))?,
                post_attn_norm: load_bf16(dev, &pack, &format!("{lp}.post_attention_layernorm.weight"))?,
                pre_ffn_norm: load_bf16(dev, &pack, &format!("{lp}.pre_feedforward_layernorm.weight"))?,
                post_ffn_norm: load_bf16(dev, &pack, &format!("{lp}.post_feedforward_layernorm.weight"))?,
                q_norm: load_bf16(dev, &pack, &format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16(dev, &pack, &format!("{lp}.self_attn.k_norm.weight"))?,
                wq: load_lin("self_attn.q_proj")?,
                wk: load_lin("self_attn.k_proj")?,
                wv: load_lin("self_attn.v_proj")?,
                wo: load_lin("self_attn.o_proj")?,
                w_gate,
                w_up: load_lin("mlp.up_proj")?,
                w_down: load_lin("mlp.down_proj")?,
                mlp_inner,
            });
            prog.add(1);
        }
        prog.finish();
        pack.evict_page_cache();

        // 2D axial RoPE uses HD/2 = 36 dims per axis -> 18 frequencies with rope_theta = 100.0
        let inv_freq_2d = dev.htod_sync_copy(&build_inv_freq(
            vc.head_dim / 2,
            RopeParams { theta: vc.rope_theta, partial_rotary_factor: 1.0, proportional: false },
        ))?;

        Ok(Some(Self {
            dev: dev.clone(),
            k,
            vc: vc.clone(),
            text_hidden: cfg.text.hidden_size,
            patch_proj,
            pos_table,
            std_bias,
            std_scale,
            embed_proj,
            inv_freq_2d,
            layers,
        }))
    }

    /// Encode one `PreparedImage` on GPU -> `[num_soft_tokens * text_hidden]` f32 soft visual embeddings.
    pub fn encode(&self, img: &PreparedImage) -> Result<Vec<f32>> {
        self.k.bind_ctx()?;
        let n_p = img.grid.num_patches();
        let n_s = img.grid.num_soft_tokens();
        let h = self.vc.hidden_size;
        let eps = self.vc.rms_norm_eps;
        let pdim = 3 * self.vc.patch_size * self.vc.patch_size;
        let max_inner = self.layers.iter().map(|l| l.mlp_inner).max().unwrap_or(4352);

        let d_patches = self.dev.htod_sync_copy(&img.patches)?;
        let cy: Vec<u32> = img.coords.iter().map(|c| c.0).collect();
        let cx: Vec<u32> = img.coords.iter().map(|c| c.1).collect();
        let d_cy = self.dev.htod_sync_copy(&cy)?;
        let d_cx = self.dev.htod_sync_copy(&cx)?;

        let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
            let mut b = self.dev.alloc_zeros::<f32>(n)?;
            self.dev.memset_zeros(&mut b)?;
            Ok(b)
        };
        let alloc_u16 = |n: usize| -> Result<CudaSlice<u16>> {
            let mut b = self.dev.alloc_zeros::<u16>(n)?;
            self.dev.memset_zeros(&mut b)?;
            Ok(b)
        };

        let hidden = alloc_f32(n_p * h)?;
        let normed = alloc_u16(n_p * h)?;
        let q_buf = alloc_f32(n_p * h)?;
        let k_buf = alloc_f32(n_p * h)?;
        let v_buf = alloc_f32(n_p * h)?;
        let attn_out = alloc_f32(n_p * h)?;
        let sub_out = alloc_f32(n_p * h)?;
        let gate_buf = alloc_f32(n_p * max_inner)?;
        let up_buf = alloc_f32(n_p * max_inner)?;
        let act_bf16 = alloc_u16(n_p * max_inner)?;
        let pooled = alloc_f32(n_s * h)?;
        let pooled_bf16 = alloc_u16(n_s * h)?;
        let text_out = alloc_f32(n_s * self.text_hidden)?;
        let mut exl3_scratch = self.dev.alloc_zeros::<u8>(64 << 20)?;
        self.dev.memset_zeros(&mut exl3_scratch)?;

        let scratch = Scratch { ptr: DevPtr(dp(&exl3_scratch)), bytes: exl3_scratch.len() };
        let run_lin = |lin: &G4Linear, x: &Act, y: &Act| -> Result<()> {
            lin.run(self.k, x, y, scratch)
        };

        // 1. Patch embed + factorized 2D learned position embeddings
        let pin = Act { ptr: DevPtr(dp(&d_patches)), dtype: ActDtype::F32, rows: n_p, cols: pdim, ld: pdim };
        let hout = Act { ptr: DevPtr(dp(&hidden)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };
        run_lin(&self.patch_proj, &pin, &hout)?;
        self.k.launch(
            "g4_vit_add_pos",
            (h.div_ceil(256) as u32, n_p as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&hidden)).v(dp(&self.pos_table)).v(dp(&d_cx)).v(dp(&d_cy))
                .v(n_p as i32).v(self.vc.position_embedding_size as i32).v(h as i32),
        )?;

        // 2. 27 Vision Transformer layers
        let nh = self.vc.num_attention_heads;
        let x_act = Act { ptr: DevPtr(dp(&normed)), dtype: ActDtype::Bf16, rows: n_p, cols: h, ld: h };
        let q_act = Act { ptr: DevPtr(dp(&q_buf)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };
        let k_act = Act { ptr: DevPtr(dp(&k_buf)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };
        let v_act = Act { ptr: DevPtr(dp(&v_buf)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };
        let ao_act = Act { ptr: DevPtr(dp(&attn_out)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };
        let sub_act = Act { ptr: DevPtr(dp(&sub_out)), dtype: ActDtype::F32, rows: n_p, cols: h, ld: h };

        for layer in &self.layers {
            self.k.launch(
                "g4_rmsnorm",
                (n_p as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&hidden)).v(dp(&layer.input_norm)).v(dp(&normed)).v(0u64)
                    .v(n_p as i32).v(h as i32).v(eps),
            )?;
            run_lin(&layer.wq, &x_act, &q_act)?;
            run_lin(&layer.wk, &x_act, &k_act)?;
            run_lin(&layer.wv, &x_act, &v_act)?;
            self.k.launch(
                "g4_vit_qkv_rope2d",
                ((3 * nh) as u32, n_p as u32, 1), (32, 1, 1), 0,
                KArgs::new()
                    .v(dp(&q_buf)).v(dp(&k_buf)).v(dp(&v_buf))
                    .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&self.inv_freq_2d))
                    .v(dp(&d_cy)).v(dp(&d_cx))
                    .v(n_p as i32).v(nh as i32).v(eps),
            )?;
            self.k.launch(
                "g4_vit_attn_hd72",
                (nh as u32, n_p as u32, 1), (32, 1, 1), 0,
                KArgs::new().v(dp(&q_buf)).v(dp(&k_buf)).v(dp(&v_buf)).v(dp(&attn_out)).v(n_p as i32).v(nh as i32),
            )?;
            run_lin(&layer.wo, &ao_act, &sub_act)?;
            self.k.launch(
                "g4_post_norm_add_scalar",
                (n_p as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&hidden)).v(dp(&sub_out)).v(dp(&layer.post_attn_norm))
                    .v(n_p as i32).v(h as i32).v(eps).v(1.0f32),
            )?;

            // Vision MLP (GeGLU, 4352-aligned in EXL3 V6)
            self.k.launch(
                "g4_rmsnorm",
                (n_p as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&hidden)).v(dp(&layer.pre_ffn_norm)).v(dp(&normed)).v(0u64)
                    .v(n_p as i32).v(h as i32).v(eps),
            )?;
            let inner = layer.mlp_inner;
            let g_act = Act { ptr: DevPtr(dp(&gate_buf)), dtype: ActDtype::F32, rows: n_p, cols: inner, ld: inner };
            let u_act = Act { ptr: DevPtr(dp(&up_buf)), dtype: ActDtype::F32, rows: n_p, cols: inner, ld: inner };
            run_lin(&layer.w_gate, &x_act, &g_act)?;
            run_lin(&layer.w_up, &x_act, &u_act)?;
            self.k.launch(
                "g4_geglu_rot",
                (inner.div_ceil(128) as u32, n_p as u32, 1), (32, 1, 1), 0,
                KArgs::new()
                    .v(dp(&gate_buf)).v(dp(&up_buf)).v(0u64).v(0u64).v(dp(&act_bf16))
                    .v(n_p as i32).v(inner as i32).v(inner as i32),
            )?;
            let dn_in = Act { ptr: DevPtr(dp(&act_bf16)), dtype: ActDtype::Bf16, rows: n_p, cols: inner, ld: inner };
            run_lin(&layer.w_down, &dn_in, &sub_act)?;
            self.k.launch(
                "g4_post_norm_add_scalar",
                (n_p as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&hidden)).v(dp(&sub_out)).v(dp(&layer.post_ffn_norm))
                    .v(n_p as i32).v(h as i32).v(eps).v(1.0f32),
            )?;
        }

        // 3. 3x3 spatial average pooling * sqrt(hidden_size) + optional standardization
        //    -> Gemma4MultimodalEmbedder unscaled RMSNorm (`embedding_pre_projection_norm`)
        //    -> `embed_vision.embedding_projection` -> [n_s, text_hidden] f32
        self.k.launch(
            "g4_vit_pool3x3",
            (h.div_ceil(256) as u32, n_s as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&hidden))
                .v(self.std_bias.as_ref().map(dp).unwrap_or(0))
                .v(self.std_scale.as_ref().map(dp).unwrap_or(0))
                .v(dp(&pooled))
                .v(img.grid.pool_h as i32).v(img.grid.pool_w as i32).v(h as i32),
        )?;
        self.k.launch(
            "g4_rmsnorm",
            (n_s as u32, 1, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&pooled)).v(0u64).v(dp(&pooled_bf16)).v(0u64)
                .v(n_s as i32).v(h as i32).v(eps),
        )?;
        let em_in = Act { ptr: DevPtr(dp(&pooled_bf16)), dtype: ActDtype::Bf16, rows: n_s, cols: h, ld: h };
        let em_out = Act { ptr: DevPtr(dp(&text_out)), dtype: ActDtype::F32, rows: n_s, cols: self.text_hidden, ld: self.text_hidden };
        run_lin(&self.embed_proj, &em_in, &em_out)?;
        self.k.sync()?;
        Ok(self.dev.dtoh_sync_copy(&text_out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vc() -> VisionConfig {
        VisionConfig {
            hidden_size: 1152, intermediate_size: 4304, num_hidden_layers: 27,
            num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
            patch_size: 16, pooling_kernel_size: 3, position_embedding_size: 10240,
            default_output_length: 280, rms_norm_eps: 1e-6, rope_theta: 100.0,
            standardize: true, use_clipped_linears: false,
        }
    }

    #[test]
    fn dynamic_grid_respects_48px_alignment_and_budget() {
        let vc = sample_vc();
        for &(h, w, budget) in &[(1080, 1920, 280), (1000, 1000, 280), (2000, 500, 560), (480, 640, 140)] {
            let g = compute_image_grid(h, w, &vc, budget).unwrap();
            assert_eq!(g.height % 48, 0);
            assert_eq!(g.width % 48, 0);
            assert!(g.num_soft_tokens() <= budget);
            assert!(g.num_soft_tokens() > 0);
            assert_eq!(g.num_patches(), g.num_soft_tokens() * 9);
        }
    }

    #[test]
    fn decode_base64_png_and_reject_remote_urls() {
        let vc = sample_vc();
        // Synthesize a 64x96 RGB PNG in memory
        let mut img = image::RgbImage::new(96, 64);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 2) as u8, (y * 3) as u8, 128]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png));
        let prep = decode_and_prepare_image(&url, &vc, 70).unwrap();
        assert_eq!(prep.grid.height % 48, 0);
        assert_eq!(prep.grid.width % 48, 0);
        assert!(prep.grid.num_soft_tokens() <= 70);
        assert_eq!(prep.patches.len(), prep.grid.num_patches() * 768);
        assert!(prep.patches.iter().all(|&v| (-1.01..=1.01).contains(&v)));
        assert_eq!(prep.coords.len(), prep.grid.num_patches());

        // Reject http/file URLs for security
        assert!(decode_and_prepare_image("https://example.com/a.png", &vc, 70).is_err());
        assert!(decode_and_prepare_image("/etc/passwd", &vc, 70).is_err());
    }

    #[test]
    fn splice_image_tokens_marks_bidirectional_spans() {
        let (ids, spans, spl) = splice_image_tokens(&[2, 258880, 42, 258880, 99], &[4, 2], 255999, 258880, 258882).unwrap();
        assert_eq!(ids, vec![2, 255999, 258880, 258880, 258880, 258880, 258882, 42, 255999, 258880, 258880, 258882, 99]);
        assert_eq!(spans, vec![0, 0, 1, 1, 1, 1, 0, 0, 0, 2, 2, 0, 0]);
        assert_eq!(spl, vec![(2, 4), (9, 2)]);
    }
}
