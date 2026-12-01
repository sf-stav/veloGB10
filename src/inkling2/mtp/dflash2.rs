//! Native CUDA DFlash2 block-diffusion drafter (`--draft-dir`) for Inkling-2 (`kernels/gpu_inkling2/a5_dflash2.cuh`).
//!
//! Features:
//!   * 2-tap dynamic causal grouped convolutions (pre-attention & pre-MLP on block rows);
//!   * Non-causal block attention over a fixed 2,048-position KV ring (~40 MiB/stream BF16, ~20 MiB FP8);
//!   * FP8 draft LM head (`HeadDev::w_fp8` / `s_fp8`, zero extra VRAM) -> deterministic per-position top-16
//!     -> low-rank bilinear GPU candidate selector producing drafted tokens + calibrated acceptance chances
//!     feeding `Policy` single-stream depth planning.

use super::super::gpu::head;
use super::super::gpu::k1::ProjW8;
use super::super::gpu::{dp, Ink2Kernels, KArgs};
use super::super::model::{GpuModel, CHUNK};
use super::gpu::Draft;
use crate::dflash2::geom::{geom_from_config_json, Geom};
use crate::fp4l::pack::StDir;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::path::Path;
use std::sync::Arc;

/// Fixed context KV ring size (2,048 positions -> ~40 MiB/stream BF16 or ~20 MiB/stream FP8).
pub const DF2_RING: usize = 2048;
const SMAX: usize = 32;

struct Df2Layer {
    qkv: ProjW8,
    k_ctx: ProjW8,
    v_ctx: ProjW8,
    o: ProjW8,
    gu: ProjW8,
    down: ProjW8,
    attn_kp: ProjW8,
    attn_base: CudaSlice<f32>, // [2][2][D]
    mlp_kp: ProjW8,
    mlp_base: CudaSlice<f32>,  // [2][2][D]
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
}

pub struct Df2Dev {
    pub geom: Geom,
    pub block: usize,
    fc: ProjW8,
    hidden_norm: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    layers: Vec<Df2Layer>,
    /// Candidate selector: `hidden_projection` [rank][D] (ProjW8), `pred_cb` / `succ_cb` [vocab][rank] bf16.
    hp: ProjW8,
    pred_cb: CudaSlice<u16>,
    succ_cb: CudaSlice<u16>,
    mask_id: u32,
    pub kv_fp8: bool,
    pub n: usize,
    pub voff: usize,
    target_eps: f32,
}

pub struct Df2Lane {
    kv_fp8: bool,
    kc: Vec<CudaSlice<u16>>,
    vc: Vec<CudaSlice<u16>>,
    ks: Option<Vec<CudaSlice<f32>>>,
    vs: Option<Vec<CudaSlice<f32>>>,
}

pub struct Df2Snap {
    kv: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
    ks_vs: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>>,
}

pub struct Df2Work {
    ctx_f: CudaSlice<f32>,
    ctx_b: CudaSlice<u16>,
    yk: CudaSlice<f32>,
    yv: CudaSlice<f32>,
    h: CudaSlice<f32>,
    xb: CudaSlice<u16>,
    xc: CudaSlice<u16>,
    dk: CudaSlice<f32>,
    y: CudaSlice<f32>,
    qf: CudaSlice<f32>,
    bk: CudaSlice<u16>,
    bv: CudaSlice<u16>,
    pm: CudaSlice<f32>,
    pl: CudaSlice<f32>,
    pacc: CudaSlice<f32>,
    att: CudaSlice<u16>,
    ao: CudaSlice<f32>,
    act: CudaSlice<u16>,
    fin: CudaSlice<f32>,
    finb: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    top_val: CudaSlice<f32>,
    top_id: CudaSlice<i32>,
    hp_out: CudaSlice<f32>,
    tok: CudaSlice<i32>,
    out_tok: CudaSlice<i32>,
    out_conf: CudaSlice<f32>,
}

fn d2d(dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, std::ptr::null_mut()) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "df2 prefix copy: {r:?}");
    Ok(())
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

impl Df2Dev {
    pub fn load(g: &GpuModel, draft_dir: &Path) -> Result<Df2Dev> {
        let t0 = std::time::Instant::now();
        let cfg_text = std::fs::read_to_string(draft_dir.join("config.json"))
            .with_context(|| format!("dflash2 config.json in {}", draft_dir.display()))?;
        let geom = geom_from_config_json(&cfg_text)?;
        ensure!(geom.hidden == g.cfg.hidden && geom.head_dim == 128 && geom.conv_kernel == 2,
                "inkling2 DFlash2 drafter: incompatible geometry (draft hidden={} hd={} conv_k={} vs target hidden={})",
                geom.hidden, geom.head_dim, geom.conv_kernel, g.cfg.hidden);
        ensure!(geom.num_heads % geom.num_kv_heads == 0 && geom.block_size >= 2 && geom.block_size <= 16,
                "inkling2 DFlash2 drafter: invalid heads {}/{} or block_size {}", geom.num_heads, geom.num_kv_heads, geom.block_size);
        let st = StDir::open(draft_dir).with_context(|| format!("dflash2 safetensors in {}", draft_dir.display()))?;
        let k = g.k;
        let dev = &g.dev;
        let d = geom.hidden;
        let f = |n: &str| -> Result<Vec<f32>> { st.plain_f32(n) };
        let up = |v: &[f32]| -> Result<CudaSlice<f32>> { Ok(dev.htod_sync_copy(v)?) };
        let up_bf16 = |n: &str| -> Result<CudaSlice<u16>> {
            let raw = st.raw(n)?;
            let u: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Ok(dev.htod_sync_copy(&u)?)
        };
        let fc = ProjW8::new(k, &[&f("fc.weight")?], geom.tap_concat_dim())?;
        let hidden_norm = up(&f("hidden_norm.weight")?)?;
        let norm = up(&f("norm.weight")?)?;
        let mut layers = Vec::with_capacity(geom.n_layers);
        for l in 0..geom.n_layers {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            let k_w = f(&format!("{a}k_proj.weight"))?;
            let v_w = f(&format!("{a}v_proj.weight"))?;
            let q_w = f(&format!("{a}q_proj.weight"))?;
            let o_w = f(&format!("{a}o_proj.weight"))?;
            let gp = f(&format!("{p}mlp.gate_proj.weight"))?;
            let upw = f(&format!("{p}mlp.up_proj.weight"))?;
            let dn = f(&format!("{p}mlp.down_proj.weight"))?;
            layers.push(Df2Layer {
                qkv: ProjW8::new(k, &[&q_w, &k_w, &v_w], d)?,
                k_ctx: ProjW8::new(k, &[&k_w], d)?,
                v_ctx: ProjW8::new(k, &[&v_w], d)?,
                o: ProjW8::new(k, &[&o_w], geom.num_heads * 128)?,
                gu: ProjW8::new(k, &[&gp, &upw], d)?,
                down: ProjW8::new(k, &[&dn], geom.inter)?,
                attn_kp: ProjW8::new(k, &[&f(&format!("{p}attn_conv.kernel_projection.weight"))?], d)?,
                attn_base: up(&f(&format!("{p}attn_conv.base_kernel"))?)?,
                mlp_kp: ProjW8::new(k, &[&f(&format!("{p}mlp_conv.kernel_projection.weight"))?], d)?,
                mlp_base: up(&f(&format!("{p}mlp_conv.base_kernel"))?)?,
                in_norm: up(&f(&format!("{p}input_layernorm.weight"))?)?,
                post_norm: up(&f(&format!("{p}post_attention_layernorm.weight"))?)?,
                q_norm: up(&f(&format!("{a}q_norm.weight"))?)?,
                k_norm: up(&f(&format!("{a}k_norm.weight"))?)?,
            });
        }
        let hp = ProjW8::new(k, &[&f("candidate_selector.hidden_projection.weight")?], d)?;
        let pred_cb = up_bf16("candidate_selector.predecessor_codebook")?;
        let succ_cb = up_bf16("candidate_selector.successor_codebook")?;
        let (_, _, hd) = g.shared_for_mtp();
        let df2 = Df2Dev {
            block: geom.block_size,
            mask_id: geom.mask_token_id,
            kv_fp8: g.kv_fp8,
            n: hd.n,
            voff: g.rank.v0,
            target_eps: g.cfg.eps,
            fc, hidden_norm, norm, layers, hp, pred_cb, succ_cb, geom,
        };
        crate::dsv41::tp::mem::trim(dev);
        crate::boot_report::notice(&format!(
            "inkling2 DFlash2 drafter loaded ({} layers, {} taps, block={}, 2048-pos ring kv={}, FP8 weights) in {:.1}s",
            df2.geom.n_layers, df2.geom.n_taps(), df2.block, if df2.kv_fp8 { "fp8" } else { "bf16" }, t0.elapsed().as_secs_f64()
        ));
        Ok(df2)
    }

    pub fn tap_visits(&self) -> Vec<usize> { self.geom.tap_layers.clone() }
    pub fn tap_row_bytes(&self) -> usize { self.geom.tap_concat_dim() * 2 }

    pub fn new_lane(&self, dev: &Arc<CudaDevice>) -> Result<Df2Lane> {
        let nl = self.layers.len();
        let kvw = self.geom.num_kv_heads * 128;
        let u16_len = if self.kv_fp8 { DF2_RING * kvw / 2 } else { DF2_RING * kvw };
        let mut kc = Vec::with_capacity(nl);
        let mut vc = Vec::with_capacity(nl);
        let mut ks = if self.kv_fp8 { Some(Vec::with_capacity(nl)) } else { None };
        let mut vs = if self.kv_fp8 { Some(Vec::with_capacity(nl)) } else { None };
        for _ in 0..nl {
            kc.push(dev.alloc_zeros::<u16>(u16_len)?);
            vc.push(dev.alloc_zeros::<u16>(u16_len)?);
            if let (Some(a), Some(b)) = (ks.as_mut(), vs.as_mut()) {
                a.push(dev.alloc_zeros::<f32>(DF2_RING * self.geom.num_kv_heads)?);
                b.push(dev.alloc_zeros::<f32>(DF2_RING * self.geom.num_kv_heads)?);
            }
        }
        Ok(Df2Lane { kv_fp8: self.kv_fp8, kc, vc, ks, vs })
    }

    pub fn new_snap(&self, dev: &Arc<CudaDevice>, lane: &Df2Lane) -> Result<Df2Snap> {
        let mut kv = Vec::with_capacity(self.layers.len());
        let mut ks_vs = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            kv.push((dev.alloc_zeros::<u16>(lane.kc[l].len())?, dev.alloc_zeros::<u16>(lane.vc[l].len())?));
            ks_vs.push(if lane.kv_fp8 {
                let n = lane.ks.as_ref().unwrap()[l].len();
                Some((dev.alloc_zeros::<f32>(n)?, dev.alloc_zeros::<f32>(n)?))
            } else { None });
        }
        Ok(Df2Snap { kv, ks_vs })
    }

    pub fn snap_copy(&self, lane: &Df2Lane, s: &Df2Snap, to_snap: bool) -> Result<()> {
        let one = |a: u64, b: u64, bytes: usize| if to_snap { d2d(b, a, bytes) } else { d2d(a, b, bytes) };
        for l in 0..self.layers.len() {
            one(dp(&lane.kc[l]), dp(&s.kv[l].0), lane.kc[l].len() * 2)?;
            one(dp(&lane.vc[l]), dp(&s.kv[l].1), lane.vc[l].len() * 2)?;
            if let (Some((sk, sv)), Some(ks), Some(vs)) = (&s.ks_vs[l], &lane.ks, &lane.vs) {
                one(dp(&ks[l]), dp(sk), ks[l].len() * 4)?;
                one(dp(&vs[l]), dp(sv), vs[l].len() * 4)?;
            }
        }
        Ok(())
    }

    pub fn new_work(&self, dev: &Arc<CudaDevice>) -> Result<Df2Work> {
        let (d, nh, nkv, inter, b) = (self.geom.hidden, self.geom.num_heads, self.geom.num_kv_heads, self.geom.inter, self.block);
        let kvw = nkv * 128;
        let ldd = self.layers[0].attn_kp.n_pad.max(self.layers[0].mlp_kp.n_pad);
        let y_max = self.layers[0].qkv.n_pad.max(self.layers[0].gu.n_pad);
        Ok(Df2Work {
            ctx_f: dev.alloc_zeros(CHUNK * d)?,
            ctx_b: dev.alloc_zeros(CHUNK * d)?,
            yk: dev.alloc_zeros(CHUNK * kvw.div_ceil(16) * 16)?,
            yv: dev.alloc_zeros(CHUNK * kvw.div_ceil(16) * 16)?,
            h: dev.alloc_zeros(b * d)?,
            xb: dev.alloc_zeros(b * d)?,
            xc: dev.alloc_zeros(b * d)?,
            dk: dev.alloc_zeros(b * ldd)?,
            y: dev.alloc_zeros(b * y_max)?,
            qf: dev.alloc_zeros(b * nh * 128)?,
            bk: dev.alloc_zeros(b * kvw)?,
            bv: dev.alloc_zeros(b * kvw)?,
            pm: dev.alloc_zeros(SMAX * b * nh)?,
            pl: dev.alloc_zeros(SMAX * b * nh)?,
            pacc: dev.alloc_zeros(SMAX * b * nh * 128)?,
            att: dev.alloc_zeros(b * nh * 128)?,
            ao: dev.alloc_zeros(b * d)?,
            act: dev.alloc_zeros(b * inter)?,
            fin: dev.alloc_zeros(b * d)?,
            finb: dev.alloc_zeros(b * d)?,
            logits: dev.alloc_zeros(b * self.n)?,
            top_val: dev.alloc_zeros(b * 16)?,
            top_id: dev.alloc_zeros(b * 16)?,
            hp_out: dev.alloc_zeros(b * self.hp.n_pad)?,
            tok: dev.alloc_zeros(b)?,
            out_tok: dev.alloc_zeros(b)?,
            out_conf: dev.alloc_zeros(b)?,
        })
    }

    /// Commit `rows` target tap rows into the fixed 2,048-position KV ring starting at absolute position `p0`.
    pub fn commit_ctx(&self, k: &Ink2Kernels, w: &mut Df2Work, lane: &Df2Lane, taps: u64, rows: usize, p0: usize) -> Result<()> {
        ensure!(rows >= 1 && rows <= CHUNK, "df2 commit of {rows} rows");
        let d = self.geom.hidden;
        let nkv = self.geom.num_kv_heads;
        let eps = self.geom.rms_eps;
        let theta = self.geom.rope_theta;
        k.proj8(&self.fc, taps, taps, taps, 1 << 30, 1 << 30, dp(&w.ctx_f), d, rows, 0)?;
        k.rmsnorm(dp(&w.ctx_f), dp(&self.hidden_norm), dp(&w.ctx_b), 0, d, rows, eps)?;
        for (l, ly) in self.layers.iter().enumerate() {
            k.proj8(&ly.k_ctx, dp(&w.ctx_b), dp(&w.ctx_b), dp(&w.ctx_b), 1 << 30, 1 << 30, dp(&w.yk), ly.k_ctx.n_pad, rows, 0)?;
            k.proj8(&ly.v_ctx, dp(&w.ctx_b), dp(&w.ctx_b), dp(&w.ctx_b), 1 << 30, 1 << 30, dp(&w.yv), ly.v_ctx.n_pad, rows, 0)?;
            let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(b)) => (dp(&a[l]), dp(&b[l])), _ => (0, 0) };
            k.launch("ink_df2_ctx_kv", (rows as u32, nkv as u32, 1), (32, 1, 1), 0,
                     KArgs::new().v(dp(&w.yk)).v(ly.k_ctx.n_pad as i32).v(dp(&w.yv)).v(ly.v_ctx.n_pad as i32)
                         .v(dp(&ly.k_norm)).v(dp(&lane.kc[l])).v(dp(&lane.vc[l])).v(ks_p).v(vs_p)
                         .v(nkv as i32).v((DF2_RING - 1) as u32).v(p0 as i32).v(eps).v(theta))?;
        }
        Ok(())
    }

    /// Run one DFlash2 block-diffusion draft round -> drafted tokens + calibrated per-draft acceptance chances.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(&self, g: &GpuModel, w: &mut Df2Work, lane: &Df2Lane, anchor: u32, p: usize, t: f32, seed: u64, cap: usize) -> Result<Draft> {
        let k = g.k;
        let dev = &g.dev;
        let (d, nh, nkv, inter, b) = (self.geom.hidden, self.geom.num_heads, self.geom.num_kv_heads, self.geom.inter, self.block);
        let l_steps = cap.min(b - 1);
        let eps = self.geom.rms_eps;
        let theta = self.geom.rope_theta;
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let mut tk = vec![self.mask_id as i32; b];
        tk[0] = anchor as i32;
        k.sync()?;
        dev.htod_sync_copy_into(&tk, &mut w.tok)?;
        let (emb, embn, hd) = g.shared_for_mtp();
        k.launch("ink_embed_norm", (b as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.tok)).v(emb).v(embn).v(dp(&w.h)).v(d as i32).v(self.target_eps))?;
        let gqa = nh / nkv;
        let nh_groups = (nkv * gqa.div_ceil(4)) as u32;
        for (li, ly) in self.layers.iter().enumerate() {
            let delta = if li == 0 { 0u64 } else { dp(&w.ao) };
            k.launch(add_norm_fn, (b as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            // 2-tap dynamic causal conv (prepare)
            k.proj8(&ly.attn_kp, dp(&w.xb), dp(&w.xb), dp(&w.xb), 1 << 30, 1 << 30, dp(&w.dk), ly.attn_kp.n_pad, b, 0)?;
            k.launch("ink_df2_conv2_dyn", (d.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&ly.attn_base)).v(dp(&w.dk)).v(ly.attn_kp.n_pad as i32)
                         .v(dp(&w.xc)).v(b as i32).v(d as i32).v(self.geom.conv_group as i32).v(0i32))?;
            k.proj8(&ly.qkv, dp(&w.xc), dp(&w.xc), dp(&w.xc), 1 << 30, 1 << 30, dp(&w.y), ly.qkv.n_pad, b, 0)?;
            k.launch("ink_df2_qk_rope", (b as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.qkv.n_pad as i32).v(nh as i32).v(nkv as i32)
                         .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&w.qf)).v(dp(&w.bk)).v(dp(&w.bv))
                         .v(p as i32).v(eps).v(theta))?;
            let lo = p.saturating_sub(self.geom.sliding_window.min(DF2_RING));
            let ntot = p - lo + b;
            let per = (ntot.div_ceil(SMAX).max(128)).div_ceil(32) * 32;
            let s = ntot.div_ceil(per);
            let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(c)) => (dp(&a[li]), dp(&c[li])), _ => (0, 0) };
            k.launch("ink_df2_attn_ring", (nh_groups, s as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.qf)).v(dp(&lane.kc[li])).v(dp(&lane.vc[li])).v(ks_p).v(vs_p)
                         .v((DF2_RING - 1) as u32).v(dp(&w.bk)).v(dp(&w.bv)).v(nh as i32).v(nkv as i32)
                         .v(b as i32).v(lo as i32).v(p as i32).v(per as i32)
                         .v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)))?;
            k.launch("ink_df2_attn_comb", (nh as u32, b as u32, 1), (128, 1, 1), 0,
                     KArgs::new().v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(nh as i32).v(b as i32).v(s as i32).v(dp(&w.att)))?;
            k.proj8(&ly.o, dp(&w.att), dp(&w.att), dp(&w.att), 1 << 30, 1 << 30, dp(&w.ao), d, b, 0)?;
            k.launch(add_norm_fn, (b as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&ly.post_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            // 2-tap dynamic causal conv (MLP prepare)
            k.proj8(&ly.mlp_kp, dp(&w.xb), dp(&w.xb), dp(&w.xb), 1 << 30, 1 << 30, dp(&w.dk), ly.mlp_kp.n_pad, b, 0)?;
            k.launch("ink_df2_conv2_dyn", (d.div_ceil(256) as u32, b as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.xb)).v(dp(&ly.mlp_base)).v(dp(&w.dk)).v(ly.mlp_kp.n_pad as i32)
                         .v(dp(&w.xc)).v(b as i32).v(d as i32).v(self.geom.conv_group as i32).v(0i32))?;
            k.proj8(&ly.gu, dp(&w.xc), dp(&w.xc), dp(&w.xc), 1 << 30, 1 << 30, dp(&w.y), ly.gu.n_pad, b, 0)?;
            k.launch("ink6_silu_mul", ((inter / 256) as u32, b as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.gu.n_pad as i32).v(inter as i32).v(dp(&w.act)))?;
            k.proj8(&ly.down, dp(&w.act), dp(&w.act), dp(&w.act), 1 << 30, 1 << 30, dp(&w.ao), d, b, 0)?;
        }
        k.launch(add_norm_fn, (b as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&self.norm)).v(dp(&w.finb)).v(dp(&w.fin)).v(d as i32).v(eps))?;
        // FP8 draft LM head on mask rows 1..=l_steps -> deterministic top-16 -> GPU candidate selector
        head::forward_fp8_draft(dev, hd, dp(&w.fin) + (d * 4) as u64, dp(&w.logits), self.n, l_steps)?;
        k.launch("ink_df2_top16", (l_steps as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.logits)).v(self.n as i32).v(self.n as i32).v(self.voff as i32)
                     .v(dp(&w.top_val)).v(dp(&w.top_id)))?;
        k.proj8(&self.hp, dp(&w.finb) + (d * 2) as u64, dp(&w.finb) + (d * 2) as u64, dp(&w.finb) + (d * 2) as u64,
                1 << 30, 1 << 30, dp(&w.hp_out), self.hp.n_pad, l_steps, 0)?;
        let inv_t = if t > 0.0 { 1.0 / t } else { 0.0 };
        k.launch("ink_df2_sel_walk", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.top_id)).v(dp(&w.top_val)).v(dp(&w.hp_out)).v(dp(&self.pred_cb)).v(dp(&self.succ_cb))
                     .v(anchor as i32).v(l_steps as i32).v(self.geom.selector_rank as i32).v(inv_t).v(mix64(seed ^ (p as u64)))
                     .v(dp(&w.out_tok)).v(dp(&w.out_conf)))?;
        let mut out_tok = vec![0i32; b];
        let mut out_conf = vec![0f32; b];
        k.sync()?;
        dev.dtoh_sync_copy_into(&w.out_tok, &mut out_tok)?;
        dev.dtoh_sync_copy_into(&w.out_conf, &mut out_conf)?;
        Ok(Draft {
            toks: out_tok[1..=l_steps].iter().map(|&x| x as u32).collect(),
            conf: out_conf[..l_steps].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2::gpu::k1::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_e4m3, b32_pack_u8, ProjW, ProjW8};
    use crate::inkling2::gpu::{head, layout, Ink2Kernels};

    #[test]
    fn phase2_cuda_kernels_parity_and_exactness() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Ink2Kernels::global(&dev)?;

        // 1. E4M3 host round-trip sanity
        for &v in &[0.0f32, 0.5, -1.25, 13.0, -448.0, 0.00390625] {
            let q = f32_to_e4m3(v);
            let d = e4m3_to_f32(q);
            assert!((d - v).abs() <= v.abs() * 0.125 + 1e-4, "e4m3({v}) -> {d}");
        }

        // 2. ProjW8 (FP8 B32 GEMM) vs BF16 ProjW parity (M=1, M=4, M=32, M=80)
        let (n, kk) = (128usize, 256usize);
        let w_f32: Vec<f32> = (0..n * kk).map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02).collect();
        let pw16 = ProjW::new(k, &[&w_f32], kk)?;
        let pw8 = ProjW8::new(k, &[&w_f32], kk)?;
        for &m in &[1usize, 4, 80] {
            let x_f32: Vec<f32> = (0..m * kk).map(|i| (((i * 19 + 5) % 61) as f32 - 30.0) * 0.03).collect();
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let dx = dev.htod_sync_copy(&x_bf16)?;
            let y16 = dev.alloc_zeros::<f32>(m * n)?;
            let y8 = dev.alloc_zeros::<f32>(m * n)?;
            k.proj(&pw16, dp(&dx), dp(&dx), dp(&dx), 1 << 30, 1 << 30, dp(&y16), n, m, 0)?;
            k.proj8(&pw8, dp(&dx), dp(&dx), dp(&dx), 1 << 30, 1 << 30, dp(&y8), n, m, 0)?;
            k.sync()?;
            let h16 = dev.dtoh_sync_copy(&y16)?;
            let h8 = dev.dtoh_sync_copy(&y8)?;
            let max_diff = h16.iter().zip(&h8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_mag = h16.iter().map(|a| a.abs()).fold(1e-6f32, f32::max);
            assert!(max_diff / max_mag < 0.06, "ProjW8 vs ProjW M={m}: rel_err={}", max_diff / max_mag);
        }

        // 3. Certified Lazy LM Head vs full BF16 ink2_lm_head: 100% BIT-EXACT greedy argmax!
        let (vn, hk, hm) = (2048usize, 256usize, 4usize);
        let u_bits: Vec<u16> = (0..vn * hk).map(|i| f32_to_bf16((((i * 53 + 7) % 113) as f32 - 56.0) * 0.025)).collect();
        let n_pad = vn.div_ceil(16) * 16;
        let mut qrows = vec![0u8; n_pad * hk];
        let mut s_fp8 = vec![0.0f32; n_pad];
        let mut err_l2 = vec![0.0f32; n_pad];
        for r in 0..vn {
            let row = &u_bits[r * hk..(r + 1) * hk];
            let mut amax = 0.0f32;
            let mut w_ss = 0.0f64;
            for &u in row { let v = bf16_to_f32(u); amax = amax.max(v.abs()); w_ss += (v as f64) * (v as f64); }
            let sc = (amax / 448.0).max(1e-12);
            let mut dss = 0.0f64;
            for j in 0..hk {
                let v = bf16_to_f32(row[j]);
                let q = f32_to_e4m3(v / sc);
                qrows[r * hk + j] = q;
                let d = (v as f64) - (e4m3_to_f32(q) * sc) as f64;
                dss += d * d;
            }
            s_fp8[r] = sc;
            err_l2[r] = (dss.sqrt() * 1.0001 + w_ss.sqrt() * 6.0e-4) as f32;
        }
        let hdev = head::HeadDev {
            w: head::HeadWeight::Bf16(dev.htod_sync_copy(&layout::bf16_frag(&u_bits, vn, hk))?),
            w_fp8: dev.htod_sync_copy(&b32_pack_u8(&qrows, n_pad, hk))?,
            s_fp8: dev.htod_sync_copy(&s_fp8)?,
            err_l2: dev.htod_sync_copy(&err_l2)?,
            n: vn, k: hk, row_base: 0, cap: 30.0,
        };
        let hs = head::HeadScratch::new(&dev, &hdev)?;
        let xh: Vec<f32> = (0..hm * hk).map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.05).collect();
        let dxh = dev.htod_sync_copy(&xh)?;
        let l_ref = dev.alloc_zeros::<f32>(hm * vn)?;
        let l_cert = dev.alloc_zeros::<f32>(hm * vn)?;
        head::forward(&dev, &hdev, &hs, dp(&dxh), dp(&l_ref), vn, hm, false)?;
        head::forward_certified_greedy(&dev, &hdev, &hs, dp(&dxh), dp(&l_cert), vn, hm)?;
        k.sync()?;
        let hr = dev.dtoh_sync_copy(&l_ref)?;
        let hc = dev.dtoh_sync_copy(&l_cert)?;
        for t in 0..hm {
            let (mut br, mut bv_r) = (0usize, f32::NEG_INFINITY);
            let (mut bc, mut bv_c) = (0usize, f32::NEG_INFINITY);
            for i in 0..vn {
                if hr[t * vn + i] > bv_r { bv_r = hr[t * vn + i]; br = i; }
                if hc[t * vn + i] > bv_c { bv_c = hc[t * vn + i]; bc = i; }
            }
            assert_eq!(br, bc, "Certified Lazy LM Head row {t}: argmax mismatch {bc} != {br}");
            assert_eq!(bv_r.to_bits(), bv_c.to_bits(), "Certified Lazy LM Head row {t}: winning logit not bit-exact!");
        }

        // 4. Native DFlash2 kernels: 2-tap dynamic causal conv + top-16 + GPU candidate selector
        let (db, dd, dg) = (8usize, 256usize, 64usize);
        let ng = dd / dg;
        let x_df: Vec<u16> = (0..db * dd).map(|i| f32_to_bf16((((i * 13 + 3) % 41) as f32 - 20.0) * 0.05)).collect();
        let bw: Vec<f32> = (0..2 * 2 * dd).map(|i| (((i * 7 + 1) % 23) as f32 - 11.0) * 0.04).collect();
        let dk_v: Vec<f32> = (0..db * 4 * ng).map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.03).collect();
        let (dx_df, dbw, ddk, dout) = (dev.htod_sync_copy(&x_df)?, dev.htod_sync_copy(&bw)?, dev.htod_sync_copy(&dk_v)?, dev.alloc_zeros::<u16>(db * dd)?);
        k.launch("ink_df2_conv2_dyn", (dd.div_ceil(256) as u32, db as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&dx_df)).v(dp(&dbw)).v(dp(&ddk)).v((4 * ng) as i32).v(dp(&dout)).v(db as i32).v(dd as i32).v(dg as i32).v(0i32))?;
        k.sync()?;
        let hout = dev.dtoh_sync_copy(&dout)?;
        for r in 0..db {
            for c in 0..dd {
                let g = c / dg;
                let w0 = bw[c] + dk_v[r * 4 * ng + g * 2];
                let w1 = bw[dd + c] + dk_v[r * 4 * ng + g * 2 + 1];
                let x1 = bf16_to_f32(x_df[r * dd + c]);
                let x0 = if r > 0 { bf16_to_f32(x_df[(r - 1) * dd + c]) } else { 0.0 };
                let exp_f = x0.mul_add(w0, x1 * w1);
                let got_f = bf16_to_f32(hout[r * dd + c]);
                assert!((got_f - exp_f).abs() <= 1e-2, "df2_conv2_dyn mismatch at ({r},{c}): got {got_f} exp {exp_f}");
            }
        }
        // top-16 + selector walk
        let l_steps = 4usize;
        let rank = 64usize;
        let svoc = 512usize;
        let sl: Vec<f32> = (0..l_steps * svoc).map(|i| (((i * 41 + 9) % 251) as f32 - 125.0) * 0.05).collect();
        let dsl = dev.htod_sync_copy(&sl)?;
        let dtv = dev.alloc_zeros::<f32>(l_steps * 16)?;
        let dti = dev.alloc_zeros::<i32>(l_steps * 16)?;
        k.launch("ink_df2_top16", (l_steps as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&dsl)).v(svoc as i32).v(svoc as i32).v(0i32).v(dp(&dtv)).v(dp(&dti)))?;
        let hp_v: Vec<f32> = (0..l_steps * rank).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();
        let cb: Vec<u16> = (0..svoc * rank).map(|i| f32_to_bf16(((i % 13) as f32 - 6.0) * 0.02)).collect();
        let (dhp, dcb, dot, doc) = (dev.htod_sync_copy(&hp_v)?, dev.htod_sync_copy(&cb)?, dev.alloc_zeros::<i32>(l_steps + 1)?, dev.alloc_zeros::<f32>(l_steps)?);
        k.launch("ink_df2_sel_walk", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&dti)).v(dp(&dtv)).v(dp(&dhp)).v(dp(&dcb)).v(dp(&dcb))
                     .v(7i32).v(l_steps as i32).v(rank as i32).v(0.0f32).v(42u64).v(dp(&dot)).v(dp(&doc)))?;
        k.sync()?;
        let ot = dev.dtoh_sync_copy(&dot)?;
        let oc = dev.dtoh_sync_copy(&doc)?;
        assert_eq!(ot[0], 7);
        for j in 0..l_steps {
            assert!((0..svoc as i32).contains(&ot[j + 1]));
            assert!(oc[j] > 0.0 && oc[j] <= 1.0, "conf[{j}]={} out of (0,1]", oc[j]);
        }

        // 5. Fused single-launch router vs split router_logits + router_topk: 100% BIT-EXACT!
        let (re, rk, rm) = (128usize, 2304usize, 4usize);
        let rx: Vec<f32> = (0..rm * rk).map(|i| (((i * 23 + 3) % 73) as f32 - 36.0) * 0.03).collect();
        let rw: Vec<u16> = (0..re * rk).map(|i| f32_to_bf16((((i * 31 + 5) % 83) as f32 - 41.0) * 0.02)).collect();
        let rb: Vec<f32> = (0..re).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect();
        let (drx, drw, drb) = (dev.htod_sync_copy(&rx)?, dev.htod_sync_copy(&rw)?, dev.htod_sync_copy(&rb)?);
        let (d_lg1, d_xh1, d_id1, d_wt1, d_ri1, d_im1, d_es1) = (
            dev.alloc_zeros::<f32>(rm * re)?, dev.alloc_zeros::<u16>(rm * rk)?,
            dev.alloc_zeros::<i32>(rm * 8)?, dev.alloc_zeros::<f32>(rm * 8)?,
            dev.alloc_zeros::<i32>(rm * 8)?, dev.alloc_zeros::<i32>(re)?, dev.alloc_zeros::<i32>(1)?,
        );
        let (d_lg2, d_xh2, d_id2, d_wt2, d_ri2, d_im2, d_es2, d_done) = (
            dev.alloc_zeros::<f32>(rm * re)?, dev.alloc_zeros::<u16>(rm * rk)?,
            dev.alloc_zeros::<i32>(rm * 8)?, dev.alloc_zeros::<f32>(rm * 8)?,
            dev.alloc_zeros::<i32>(rm * 8)?, dev.alloc_zeros::<i32>(re)?, dev.alloc_zeros::<i32>(1)?,
            dev.alloc_zeros::<i32>(1)?,
        );
        for tskip in [0.0f32, 0.13f32] {
            k.launch("ink2_router_logits", ((re / 8) as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&drx)).v(dp(&drw)).v(dp(&d_lg1)).v(dp(&d_xh1)).v(rm as i32).v(re as i32).v(rm as i32))?;
            k.launch("ink2_router_topk", (1, 1, 1), (512, 1, 1), 0,
                     KArgs::new().v(dp(&d_lg1)).v(dp(&drb)).v(dp(&d_id1)).v(dp(&d_wt1)).v(dp(&d_ri1)).v(dp(&d_im1)).v(dp(&d_es1)).v(rm as i32).v(8.0f32).v(1i32).v(tskip))?;
            let (r_blk, r_gx) = if rm <= 8 { (64u32, (re / 2) as u32) } else { (128u32, (re / 4) as u32) };
            k.launch("ink2_router_fused", (r_gx, 1, 1), (r_blk, 1, 1), 0,
                     KArgs::new().v(dp(&drx)).v(dp(&drw)).v(dp(&drb)).v(dp(&d_lg2)).v(dp(&d_xh2))
                         .v(dp(&d_id2)).v(dp(&d_wt2)).v(dp(&d_ri2)).v(dp(&d_im2)).v(dp(&d_es2)).v(dp(&d_done)).v(rm as i32).v(8.0f32).v(tskip))?;
            k.sync()?;
            let id1 = dev.dtoh_sync_copy(&d_id1)?;
            let wt1 = dev.dtoh_sync_copy(&d_wt1)?;
            assert_eq!(id1, dev.dtoh_sync_copy(&d_id2)?, "fused router ids mismatch (tskip={tskip})");
            assert_eq!(wt1, dev.dtoh_sync_copy(&d_wt2)?, "fused router wts mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&d_ri1)?, dev.dtoh_sync_copy(&d_ri2)?, "fused router rowidx mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&d_es1)?, dev.dtoh_sync_copy(&d_es2)?, "fused router esel mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&d_done)?[0], 0, "fused router done_cnt did not self-reset");
            for t in 0..rm {
                let row_id = &id1[t * 8..(t + 1) * 8];
                let row_wt = &wt1[t * 8..(t + 1) * 8];
                let kept: Vec<i32> = row_id.iter().copied().filter(|&x| x >= 0).collect();
                assert!(kept.len() >= 5 && kept.len() <= 8, "tail_skip kept count out of [5,8]: {}", kept.len());
                assert!(kept.windows(2).all(|w| w[0] < w[1]), "kept experts not ascending: {kept:?}");
                assert!(row_id[kept.len()..].iter().all(|&x| x == -1), "trailing sentinels must be -1: {row_id:?}");
                let wsum: f32 = row_wt.iter().sum();
                assert!((wsum - 8.0f32).abs() < 1e-4, "renormalized weights sum {wsum} != 8.0 (tskip={tskip})");
            }
        }

        // 5b. Inkling-2-Small fused router (E=384, K=4608, EP slice [96..192)) vs split: 100% BIT-EXACT!
        let (se, sk, sm, e0, eloc) = (384usize, 4608usize, 5usize, 96usize, 96usize);
        let sx: Vec<f32> = (0..sm * sk).map(|i| (((i * 19 + 7) % 67) as f32 - 33.0) * 0.025).collect();
        let sw: Vec<u16> = (0..se * sk).map(|i| f32_to_bf16((((i * 29 + 11) % 79) as f32 - 39.0) * 0.018)).collect();
        let sb: Vec<f32> = (0..se).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let (dsx, dsw, dsb) = (dev.htod_sync_copy(&sx)?, dev.htod_sync_copy(&sw)?, dev.htod_sync_copy(&sb)?);
        let (s_lg1, s_xh1, s_id1, s_wt1, s_ri1, s_im1, s_es1) = (
            dev.alloc_zeros::<f32>(sm * se)?, dev.alloc_zeros::<u16>(sm * sk)?,
            dev.alloc_zeros::<i32>(sm * 8)?, dev.alloc_zeros::<f32>(sm * 8)?,
            dev.alloc_zeros::<i32>(sm * 8)?, dev.alloc_zeros::<i32>(se)?, dev.alloc_zeros::<i32>(1)?,
        );
        let (s_lg2, s_xh2, s_id2, s_wt2, s_ri2, s_im2, s_es2, s_done) = (
            dev.alloc_zeros::<f32>(sm * se)?, dev.alloc_zeros::<u16>(sm * sk)?,
            dev.alloc_zeros::<i32>(sm * 8)?, dev.alloc_zeros::<f32>(sm * 8)?,
            dev.alloc_zeros::<i32>(sm * 8)?, dev.alloc_zeros::<i32>(se)?, dev.alloc_zeros::<i32>(1)?,
            dev.alloc_zeros::<i32>(1)?,
        );
        for tskip in [0.0f32, 0.13f32] {
            k.launch("ink2_router_logits_k4608", ((se / 8) as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&dsx)).v(dp(&dsw)).v(dp(&s_lg1)).v(dp(&s_xh1)).v(sm as i32).v(se as i32).v(sm as i32))?;
            k.launch("ink2_router_topk_e384", (1, 1, 1), (512, 1, 1), 0,
                     KArgs::new().v(dp(&s_lg1)).v(dp(&dsb)).v(dp(&s_id1)).v(dp(&s_wt1)).v(dp(&s_ri1)).v(dp(&s_im1)).v(dp(&s_es1))
                         .v(sm as i32).v(8.0f32).v(1i32).v(e0 as i32).v(eloc as i32).v(1.0f32).v(tskip))?;
            k.launch("ink2_router_fused_e384", ((se / 8) as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&dsx)).v(dp(&dsw)).v(dp(&dsb)).v(dp(&s_lg2)).v(dp(&s_xh2))
                         .v(dp(&s_id2)).v(dp(&s_wt2)).v(dp(&s_ri2)).v(dp(&s_im2)).v(dp(&s_es2)).v(dp(&s_done))
                         .v(sm as i32).v(8.0f32).v(e0 as i32).v(eloc as i32).v(1.0f32).v(tskip))?;
            k.sync()?;
            assert_eq!(dev.dtoh_sync_copy(&s_id1)?, dev.dtoh_sync_copy(&s_id2)?, "fused router e384 ids mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&s_wt1)?, dev.dtoh_sync_copy(&s_wt2)?, "fused router e384 wts mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&s_ri1)?, dev.dtoh_sync_copy(&s_ri2)?, "fused router e384 rowidx mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&s_es1)?, dev.dtoh_sync_copy(&s_es2)?, "fused router e384 esel mismatch (tskip={tskip})");
            assert_eq!(dev.dtoh_sync_copy(&s_done)?[0], 0, "fused router e384 done_cnt did not self-reset");
        }
        Ok(())
    }
}
