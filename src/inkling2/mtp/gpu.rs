//! S6: the bundled drafter on the GPU (kernels/gpu_inkling2/a0_mtp.cuh) and the exact accept of one speculative round.
//!
//! Supports both Inkling-2-Mini (3 layers, 4 taps, 24Q/8KV, D=2304, inter=9216 — original `ink6_*` kernels
//! untouched) and Inkling-2-Small (5 layers, 8 taps, 48Q/8KV, D=4608, inter=18432 — `ink6_*_g` / `_n` / `_gqa6` / `_48`).

use super::super::config::MtpConfig;
use super::super::gpu::head;
use super::super::gpu::k1::{bf16_bits, ProjW, ProjW8};
use super::super::gpu::{dp, Ink2Kernels, KArgs};
use super::super::model::{GpuModel, CHUNK};
use super::super::pack::Inkling2Pack;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceRepr, DeviceSlice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Wave 3A: `--mtp-graph on|off` (default `on`: CUDA-graph `MtpDev::draft_multi` per `(nl, long_ctx)`).
static MTP_GRAPH: AtomicBool = AtomicBool::new(true);
pub fn mtp_graph_on() -> bool { MTP_GRAPH.load(Ordering::Relaxed) }
pub fn set_mtp_graph_from_args(args: &[String]) -> Result<bool> {
    let raw = crate::opt_or_arg(args, "--mtp-graph").map(|s| s.trim().to_ascii_lowercase());
    let on = match raw.as_deref() {
        None | Some("on" | "1" | "true") => true,
        Some("off" | "0" | "false") => false,
        Some(other) => bail!("--mtp-graph {other}: expected on (default) or off"),
    };
    MTP_GRAPH.store(on, Ordering::Relaxed);
    Ok(on)
}

/// Block rows (anchor + mask rows) and the most drafts one round can verify.
pub const B: usize = 8;
pub const GMAX: usize = B - 1;
const LSE_G: usize = 128;
const FOLD_G: usize = 384;
const SMP_G: usize = 128;
const SMAX: usize = 64;
pub(in crate::inkling2) const LOCAL_CAP: usize = 2048;
/// Cap the drafter's full-attention KV ring at 32K tokens (wrapped with `cap_mask`):
/// target verification still uses the full exact 1M-token KV cache (100% lossless), while capping
/// the unsharded drafter ring saves ~16.6 GB/box at 4x1M and keeps draft latency bounded at long ctx.
pub(in crate::inkling2) const MTP_FULL_CAP: usize = 32_768;

/// Store f32 rows `x` [m][d] as bf16 tap `slot` of `taps` [m][ntaps][d].
pub fn tap_store(k: &Ink2Kernels, x: u64, taps: u64, d: usize, ntaps: usize, slot: usize, m: usize) -> Result<()> {
    if ntaps == 4 {
        k.launch("ink6_tap_store", (m as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(x).v(taps).v(d as i32).v(slot as i32))
    } else {
        k.launch("ink6_tap_store_n", (m as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(x).v(taps).v(d as i32).v(ntaps as i32).v(slot as i32))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixArgs { w: [u64; 4], al: [i32; 4] }
unsafe impl DeviceRepr for MixArgs {}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtxArgs { y: [u64; 3], kn: [u64; 3], kc: [u64; 3], vc: [u64; 3], cap_mask: [u32; 3], ks: [u64; 3], vs: [u64; 3] }
unsafe impl DeviceRepr for CtxArgs {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixArgs8 { w: [u64; 8], al: [i32; 8] }
unsafe impl DeviceRepr for MixArgs8 {}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtxArgs8 { y: [u64; 8], kn: [u64; 8], kc: [u64; 8], vc: [u64; 8], cap_mask: [u32; 8], ks: [u64; 8], vs: [u64; 8] }
unsafe impl DeviceRepr for CtxArgs8 {}

struct Layer {
    local: bool,
    qkv: ProjW8,
    kvctx: ProjW8,
    o: ProjW8,
    gu: ProjW8,
    down: ProjW8,
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    k_norm_ctx: CudaSlice<f32>,
    dflare: CudaSlice<f32>,
}

pub struct MtpDev {
    pub cfg: MtpConfig,
    layers: Vec<Layer>,
    /// softmax(fuse_weight) rounded to bf16 [layers + 1][ntaps] (last row = the Markov head)
    alpha: CudaSlice<f32>,
    pub alpha_host: Vec<f32>,
    norm: CudaSlice<f32>,
    mask: CudaSlice<f32>,
    mk_dflare: CudaSlice<f32>,
    w1: CudaSlice<u16>,
    rnn: ProjW8,
    rnn_b: CudaSlice<f32>,
    /// Per-row FP8 E4M3 folded Markov head `[n][256]` + `[n]` FP32 scale (2x faster & smaller than BF16)
    fold_w8: CudaSlice<u8>,
    fold_s: CudaSlice<f32>,
    fold_b: CudaSlice<f32>,
    pub hidden: usize,
    pub heads: usize,
    pub nkv: usize,
    pub gqa: usize,
    pub inter: usize,
    pub ntaps: usize,
    /// true when TP world >= 2 (backbone attention + MLP + KV cache are sharded 1/W across ranks)
    pub tp_sharded: bool,
    /// vocabulary slice this rank proposes from (= this rank's LM head rows `[voff .. voff + n)`)
    pub n: usize,
    /// global vocabulary row offset of this rank (`0` at TP1, `g.rank.v0` at TP2/3/4/6/8)
    pub voff: usize,
    cap: f32,
    target_eps: f32,
    pub kv_fp8: bool,
    /// diagnostic (probe only): added to the block rows' RoPE positions
    pub pos_shift: i64,
}

pub struct MtpLane {
    kv_fp8: bool,
    kc: Vec<CudaSlice<u16>>,
    vc: Vec<CudaSlice<u16>>,
    ks: Option<Vec<CudaSlice<f32>>>,
    vs: Option<Vec<CudaSlice<f32>>>,
    cap: Vec<usize>,
    frnn: CudaSlice<u16>,
}

/// Prefix-cache snapshot of one drafter lane at a prompt end: the local layers' rings (whole) and f_rnn.
pub struct MtpSnap {
    kv: Vec<Option<(CudaSlice<u16>, CudaSlice<u16>)>>,
    ks_vs: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>>,
    frnn: CudaSlice<u16>,
}

fn d2d(dst: u64, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, std::ptr::null_mut()) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "drafter prefix copy: {r:?}");
    Ok(())
}

pub struct MtpWork {
    mixb: CudaSlice<u16>,
    ycx: CudaSlice<f32>,
    h: CudaSlice<f32>,
    xb: CudaSlice<u16>,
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
    pub base: CudaSlice<f32>,
    pub step: CudaSlice<f32>,
    state: CudaSlice<u16>,
    latent: CudaSlice<u16>,
    rin: CudaSlice<u16>,
    ry: CudaSlice<f32>,
    pub tok: CudaSlice<i32>,
    seeds: CudaSlice<u64>,
    invt: CudaSlice<f32>,
    fpm: CudaSlice<f32>,
    fps: CudaSlice<f32>,
    gpm: CudaSlice<f32>,
    gpi: CudaSlice<i32>,
    pub conf: CudaSlice<f32>,
    pub lse_q: CudaSlice<f32>,
    lse_p: CudaSlice<f32>,
    lpm: CudaSlice<f32>,
    lps: CudaSlice<f32>,
    tgt: CudaSlice<i32>,
    res: CudaSlice<i32>,
    hpm: CudaSlice<f32>,
    hpi: CudaSlice<i32>,
}

/// What one draft produced (host copy).
#[derive(Clone, Debug)]
pub struct Draft {
    /// d_1..d_7
    pub toks: Vec<u32>,
    /// conf[j] = the top probability of the drafter's step-j distribution (the one d_{j+1} is drawn from), which
    /// depends on d_1..d_j only
    pub conf: Vec<f32>,
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

impl MtpDev {
    /// Load `mtp.safetensors` (and fold the Markov head through the target's LM head on the GPU).
    pub fn load(g: &GpuModel, pack: &Inkling2Pack) -> Result<MtpDev> {
        let t0 = std::time::Instant::now();
        let cfg = g.cfg.mtp.clone().context("config.json has no mtp_config")?;
        let st = pack.mtp.as_ref().context("the pack has no mtp.safetensors")?;
        let (d, nh, inter, ntaps) = (cfg.hidden, cfg.heads, cfg.inter, cfg.target_layer_ids.len());
        ensure!(
            d == g.cfg.hidden && (d == 2304 || d == 4608)
                && (1..=8).contains(&cfg.layers)
                && (nh == 24 || nh == 48) && cfg.kv_heads == 8 && cfg.head_dim == 128
                && inter % 256 == 0
                && cfg.block_size == B && cfg.markov_rank == 256 && cfg.markov_head_type == "rnn_hidden"
                && (1..=8).contains(&ntaps),
            "inkling2 drafter: unsupported mtp_config {cfg:?}"
        );
        ensure!(*cfg.target_layer_ids.last().unwrap() == g.cfg.visits(),
                "drafter taps {:?}: the last must be the final-norm sentinel {}", cfg.target_layer_ids, g.cfg.visits());
        let k = g.k;
        let dev = &g.dev;
        let rk = &g.rank;
        let tp_sharded = rk.world >= 2;
        let (nq_loc, nkv_loc, gqa) = if tp_sharded {
            ensure!(nh == g.cfg.heads && cfg.kv_heads == g.cfg.kv_heads,
                    "inkling2 TP MTP: drafter heads ({nh}/{}) != target ({}/{})", cfg.kv_heads, g.cfg.heads, g.cfg.kv_heads);
            (rk.nq, rk.nkv, rk.gqa)
        } else {
            (nh, cfg.kv_heads, nh / cfg.kv_heads)
        };
        let (q0, q1, kv0, kv1) = (rk.h0 * 128, (rk.h0 + nq_loc) * 128, rk.g0 * 128, (rk.g0 + nkv_loc) * 128);
        ensure!(inter % rk.world == 0, "inkling2 TP MTP: inter {inter} not divisible by world {}", rk.world);
        let inter_loc = inter / rk.world;
        let (ic0, ic1) = (rk.rank * inter_loc, (rk.rank + 1) * inter_loc);
        ensure!(inter_loc % 32 == 0, "inkling2 TP MTP: inter_loc {inter_loc} not multiple of 32");
        let sl_rows = |v: Vec<f32>, cols: usize, a: usize, b: usize| -> Vec<f32> {
            if !tp_sharded { v } else { super::super::tp::shard::rows(&v, cols, a, b) }
        };
        let sl_cols = |v: Vec<f32>, cols: usize, a: usize, b: usize| -> Vec<f32> {
            if !tp_sharded { v } else { super::super::tp::shard::cols(&v, cols, a, b) }
        };
        let f = |n: &str| -> Result<Vec<f32>> { st.plain_f32(n) };
        let up = |v: &[f32]| -> Result<CudaSlice<f32>> { Ok(dev.htod_sync_copy(v)?) };
        // Parallel CPU prep across all 5 MTP layers + RNN projection (cuts MtpDev::load 5.0s -> ~1.4s on all 8 boxes!)
        type CpuLayer = (
            bool,
            super::super::gpu::k1::PackedProjW8,
            super::super::gpu::k1::PackedProjW8,
            super::super::gpu::k1::PackedProjW8,
            super::super::gpu::k1::PackedProjW8,
            super::super::gpu::k1::PackedProjW8,
            Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>,
        );
        let (cpu_layers, cpu_rnn, w1_vec, how_vec, hb_vec) = std::thread::scope(|sco| -> Result<(Vec<CpuLayer>, super::super::gpu::k1::PackedProjW8, Vec<u16>, Vec<f32>, Vec<f32>)> {
            let mut l_handles = Vec::with_capacity(cfg.layers);
            for l in 0..cfg.layers {
                let local = cfg.local_layer_ids.contains(&l);
                l_handles.push(sco.spawn(move || -> Result<CpuLayer> {
                    let p = format!("layers.{l}.");
                    let a = format!("{p}self_attn.");
                    let qp = sl_rows(st.plain_f32(&format!("{a}q_proj.weight"))?, d, q0, q1);
                    let kp = sl_rows(st.plain_f32(&format!("{a}k_proj.weight"))?, d, kv0, kv1);
                    let vp = sl_rows(st.plain_f32(&format!("{a}v_proj.weight"))?, d, kv0, kv1);
                    let kpc = sl_rows(st.plain_f32(&format!("{a}k_proj_ctx.weight"))?, d, kv0, kv1);
                    let vpc = sl_rows(st.plain_f32(&format!("{a}v_proj_ctx.weight"))?, d, kv0, kv1);
                    let op = sl_cols(st.plain_f32(&format!("{a}o_proj.weight"))?, nh * 128, q0, q1);
                    let gp = sl_rows(st.plain_f32(&format!("{p}mlp.gate_proj.weight"))?, d, ic0, ic1);
                    let upw = sl_rows(st.plain_f32(&format!("{p}mlp.up_proj.weight"))?, d, ic0, ic1);
                    let dp_w = sl_cols(st.plain_f32(&format!("{p}mlp.down_proj.weight"))?, inter, ic0, ic1);
                    let qkv = ProjW8::pack_cpu(&[&qp, &kp, &vp], d, 3)?;
                    let kvctx = ProjW8::pack_cpu(&[&kpc, &vpc], d, 3)?;
                    let o = ProjW8::pack_cpu(&[&op], nq_loc * 128, 3)?;
                    let gu = ProjW8::pack_cpu(&[&gp, &upw], d, 3)?;
                    let down = ProjW8::pack_cpu(&[&dp_w], inter_loc, 3)?;
                    Ok((
                        local, qkv, kvctx, o, gu, down,
                        st.plain_f32(&format!("{p}input_layernorm.weight"))?,
                        st.plain_f32(&format!("{p}post_attention_layernorm.weight"))?,
                        st.plain_f32(&format!("{a}q_norm.weight"))?,
                        st.plain_f32(&format!("{a}k_norm.weight"))?,
                        st.plain_f32(&format!("{a}k_norm_ctx.weight"))?,
                        st.plain_f32(&format!("{p}dflare_norm.weight"))?,
                    ))
                }));
            }
            let rnn_h = sco.spawn(move || -> Result<(super::super::gpu::k1::PackedProjW8, Vec<u16>, Vec<f32>, Vec<f32>)> {
                let w1raw = st.raw("markov_head.markov_w1.weight")?;
                let w1: Vec<u16> = w1raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let rnn = ProjW8::pack_cpu(&[&st.plain_f32("markov_head.rnn_proj.weight")?], 2 * 256 + 2 * d, 3)?;
                let how = st.plain_f32("markov_head.hidden_out.weight")?;
                let hb = st.plain_f32("markov_head.hidden_out.bias")?;
                Ok((rnn, w1, how, hb))
            });
            let mut out = Vec::with_capacity(cfg.layers);
            for h in l_handles {
                out.push(h.join().map_err(|_| anyhow::anyhow!("mtp layer loader panicked"))??);
            }
            let (rnn, w1, how, hb) = rnn_h.join().map_err(|_| anyhow::anyhow!("mtp rnn loader panicked"))??;
            Ok((out, rnn, w1, how, hb))
        })?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for (local, qkv, kvctx, o, gu, down, in_n, post_n, q_n, k_n, kc_n, dfl) in cpu_layers {
            layers.push(Layer {
                local,
                qkv: ProjW8::upload(dev, qkv)?,
                kvctx: ProjW8::upload(dev, kvctx)?,
                o: ProjW8::upload(dev, o)?,
                gu: ProjW8::upload(dev, gu)?,
                down: ProjW8::upload(dev, down)?,
                in_norm: up(&in_n)?,
                post_norm: up(&post_n)?,
                q_norm: up(&q_n)?,
                k_norm: up(&k_n)?,
                k_norm_ctx: up(&kc_n)?,
                dflare: up(&dfl)?,
            });
        }
        let alpha_host = fuse_alpha(&f("fuse_weight")?, cfg.layers + 1, ntaps);
        // Markov head
        let w1 = w1_vec;
        let rnn = ProjW8::upload(dev, cpu_rnn)?;
        // fold: unembed[voff..voff+n] . [hidden_out.weight | bias] -> FP8 per-row E4M3 folded Markov head
        let (_, _, head) = g.shared_for_mtp();
        let n = head.n;
        let voff = g.rank.v0;
        let how = how_vec; // [d][256]
        let mut wt = vec![0f32; 256 * d];
        for di in 0..d { for r in 0..256 { wt[r * d + di] = how[di * 256 + r]; } }
        let hb = hb_vec;
        let fp = ProjW::new(k, &[&wt, &hb], d)?;
        let ub = pack.st.raw_range(
            &format!("{}unembed.weight", super::super::pack::P),
            (voff * d * 2) as u64,
            ((voff + n) * d * 2) as u64,
        )?;
        let ux: CudaSlice<u16> = dev.htod_sync_copy(&ub.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>())?;
        drop(ub);
        let ldy = fp.n_pad;
        let yf = dev.alloc_zeros::<f32>(n * ldy)?;
        let mut fold_w8 = dev.alloc_zeros::<u8>(n * 256)?;
        let mut fold_s = dev.alloc_zeros::<f32>(n)?;
        let mut fold_b = dev.alloc_zeros::<f32>(n)?;
        dev.memset_zeros(&mut fold_w8)?;
        dev.memset_zeros(&mut fold_s)?;
        dev.memset_zeros(&mut fold_b)?;
        let mut off = 0;
        while off < n {
            let m = (n - off).min(65536);
            k.proj(&fp, dp(&ux) + (off * d * 2) as u64, 0, 0, 1 << 30, 1 << 30, dp(&yf) + (off * ldy * 4) as u64, ldy, m, 0)?;
            off += m;
        }
        k.launch("ink6_fold_pack_fp8", (n as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&yf)).v(ldy as i32).v(dp(&fold_w8)).v(dp(&fold_s)).v(dp(&fold_b)).v(n as i32))?;
        k.sync()?;
        drop(yf);
        drop(ux);
        let nlay = layers.len();
        let m = MtpDev {
            layers, alpha: up(&alpha_host)?, alpha_host, norm: up(&f("norm.weight")?)?, mask: up(&f("mask_embed")?)?,
            mk_dflare: up(&f("markov_head.dflare_norm.weight")?)?, w1: dev.htod_sync_copy(&w1)?, rnn,
            rnn_b: up(&f("markov_head.rnn_proj.bias")?)?, fold_w8, fold_s, fold_b,
            hidden: d, heads: nq_loc, nkv: nkv_loc, gqa, inter: inter_loc, ntaps, tp_sharded,
            n, voff, cap: g.cfg.logit_softcap, target_eps: g.cfg.eps, kv_fp8: g.kv_fp8, pos_shift: 0, cfg,
        };
        st.evict_page_cache();
        pack.st.evict_page_cache();
        crate::dsv41::tp::mem::trim(dev);
        eprintln!("INK2_MTP loaded FP8 drafter ({nlay} layers, {ntaps} taps, {}Q/{}KV inter={}, kv={}, folded FP8 rnn_hidden head [{voff}..{}]x256{}) in {:.1}s",
                  nq_loc, nkv_loc, inter_loc,
                  if m.kv_fp8 { "fp8" } else { "bf16" }, voff + n,
                  if tp_sharded { format!(", TP-sharded 1/{}", rk.world) } else { String::new() },
                  t0.elapsed().as_secs_f64());
        Ok(m)
    }

    fn is_mini_geom(&self) -> bool {
        !self.tp_sharded && self.layers.len() == 3 && self.ntaps == 4 && self.hidden == 2304 && self.heads == 24
    }

    /// Bytes per row in `Work::taps` (`ntaps * hidden * 2`).
    pub fn tap_row_bytes(&self) -> usize { self.ntaps * self.hidden * 2 }

    /// Target tap visits for the model's `Work::tap_visits`.
    pub fn tap_visits(&self) -> Vec<usize> { self.cfg.target_layer_ids.clone() }

    pub fn new_lane(&self, dev: &Arc<CudaDevice>, max_ctx: usize) -> Result<MtpLane> {
        let full = max_ctx.max(16).next_power_of_two().min(MTP_FULL_CAP);
        let fp8 = self.kv_fp8;
        let kvw = self.nkv * 128;
        let (mut kc, mut vc, mut cap) = (Vec::new(), Vec::new(), Vec::new());
        let mut ks = if fp8 { Some(Vec::with_capacity(self.layers.len())) } else { None };
        let mut vs = if fp8 { Some(Vec::with_capacity(self.layers.len())) } else { None };
        for l in &self.layers {
            let c = if l.local { LOCAL_CAP.min(full.max(LOCAL_CAP)) } else { full.max(LOCAL_CAP) };
            let u16_len = if fp8 { (c * kvw) / 2 } else { c * kvw };
            let mut a = dev.alloc_zeros::<u16>(u16_len)?;
            let mut b = dev.alloc_zeros::<u16>(u16_len)?;
            dev.memset_zeros(&mut a)?;
            dev.memset_zeros(&mut b)?;
            kc.push(a); vc.push(b); cap.push(c);
            if let (Some(ksv), Some(vsv)) = (ks.as_mut(), vs.as_mut()) {
                let mut ka = dev.alloc_zeros::<f32>(c * self.nkv)?;
                let mut va = dev.alloc_zeros::<f32>(c * self.nkv)?;
                dev.memset_zeros(&mut ka)?;
                dev.memset_zeros(&mut va)?;
                ksv.push(ka); vsv.push(va);
            }
        }
        let mut frnn = dev.alloc_zeros::<u16>(self.hidden)?;
        dev.memset_zeros(&mut frnn)?;
        Ok(MtpLane { kv_fp8: fp8, kc, vc, ks, vs, cap, frnn })
    }

    pub fn new_snap(&self, dev: &Arc<CudaDevice>, lane: &MtpLane) -> Result<MtpSnap> {
        let mut kv = Vec::new();
        let mut ks_vs = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            let save_ring = ly.local || lane.cap[l] <= MTP_FULL_CAP;
            kv.push(if save_ring { Some((dev.alloc_zeros::<u16>(lane.kc[l].len())?, dev.alloc_zeros::<u16>(lane.vc[l].len())?)) } else { None });
            ks_vs.push(if save_ring && lane.kv_fp8 {
                let n = lane.ks.as_ref().unwrap()[l].len();
                Some((dev.alloc_zeros::<f32>(n)?, dev.alloc_zeros::<f32>(n)?))
            } else { None });
        }
        Ok(MtpSnap { kv, ks_vs, frnn: dev.alloc_zeros::<u16>(self.hidden)? })
    }
    /// Copy the lane's prompt-end state into `s` (`to_snap`) or back (stream-ordered, NULL stream).
    pub fn snap_copy(&self, lane: &MtpLane, s: &MtpSnap, to_snap: bool) -> Result<()> {
        let one = |a: u64, b: u64, bytes: usize| if to_snap { d2d(b, a, bytes) } else { d2d(a, b, bytes) };
        for (l, x) in s.kv.iter().enumerate() {
            if let Some((k, v)) = x {
                one(dp(&lane.kc[l]), dp(k), lane.kc[l].len() * 2)?;
                one(dp(&lane.vc[l]), dp(v), lane.vc[l].len() * 2)?;
            }
            if let (Some((sk, sv)), Some(ks), Some(vs)) = (&s.ks_vs[l], &lane.ks, &lane.vs) {
                one(dp(&ks[l]), dp(sk), ks[l].len() * 4)?;
                one(dp(&vs[l]), dp(sv), vs[l].len() * 4)?;
            }
        }
        one(dp(&lane.frnn), dp(&s.frnn), self.hidden * 2)
    }

    pub fn new_work(&self, dev: &Arc<CudaDevice>) -> Result<MtpWork> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { let mut x = dev.alloc_zeros::<f32>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let h = |n: usize| -> Result<CudaSlice<u16>> { let mut x = dev.alloc_zeros::<u16>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let i = |n: usize| -> Result<CudaSlice<i32>> { Ok(dev.htod_sync_copy(&vec![0i32; n])?) };
        let (d, nh, nkv, inter, nl, n) = (self.hidden, self.heads, self.nkv, self.inter, self.layers.len(), self.n);
        let kvw = nkv * 128;
        let y_cols = (2 * inter).max((nh + 2 * nkv) * 128);
        let hg = n.div_ceil(128);
        Ok(MtpWork {
            mixb: h(nl * CHUNK * d)?, ycx: f(nl * CHUNK * 2 * kvw)?, h: f(B * d)?, xb: h(B * d)?, y: f(B * y_cols)?,
            qf: f(B * nh * 128)?, bk: h(B * kvw)?, bv: h(B * kvw)?, pm: f(SMAX * B * nh)?, pl: f(SMAX * B * nh)?,
            pacc: f(SMAX * B * nh * 128)?, att: h(B * nh * 128)?, ao: f(B * d)?, act: h(B * inter)?, fin: f(B * d)?, finb: h(B * d)?,
            base: f(GMAX * n)?, step: f(GMAX * n)?, state: h(256)?, latent: h(256)?, rin: h(2 * 256 + 2 * d)?, ry: f(16 * self.rnn.n_pad)?,
            tok: i(B)?, seeds: dev.htod_sync_copy(&vec![0u64; 16])?, invt: f(16)?, fpm: f(FOLD_G)?, fps: f(FOLD_G)?,
            gpm: f(16 * SMP_G)?, gpi: i(16 * SMP_G)?, conf: f(B)?, lse_q: f(B)?, lse_p: f(16)?, lpm: f(16 * LSE_G)?, lps: f(16 * LSE_G)?,
            tgt: i(16)?, res: i(4)?, hpm: f(16 * hg)?, hpi: i(16 * hg)?,
        })
    }

    /// Commit `rows` positions p0..p0+rows of `lane` into the drafter: context K / V of every layer from the target's
    /// taps (bf16 [rows][ntaps][D] at `taps`), and f_rnn from the last row.
    pub fn commit_ctx(&self, k: &Ink2Kernels, w: &mut MtpWork, lane: &MtpLane, taps: u64, rows: usize, p0: usize) -> Result<()> {
        ensure!(rows >= 1 && rows <= CHUNK, "drafter commit of {rows} rows");
        let eps = self.cfg.eps;
        let (d, nl, ntaps, nkv) = (self.hidden, self.layers.len(), self.ntaps, self.nkv);
        let ldy_ctx = 2 * nkv * 128;
        let ldo = (CHUNK * d) as i64;
        let last_tap = taps + ((rows - 1) * self.tap_row_bytes()) as u64;
        if self.is_mini_geom() {
            let mut ma = MixArgs::default();
            for l in 0..3 { ma.w[l] = dp(&self.layers[l].dflare); ma.al[l] = l as i32; }
            k.launch("ink6_mix_norm", (rows as u32, 3, 1), (256, 1, 1), 0,
                     KArgs::new().v(taps).v(dp(&self.alpha)).v(ma).v(dp(&w.mixb)).v(0u64).v(ldo).v(d as i32).v(eps))?;
            let mut ca = CtxArgs::default();
            for l in 0..3 {
                let ly = &self.layers[l];
                let y = dp(&w.ycx) + (l * CHUNK * ldy_ctx * 4) as u64;
                let x = dp(&w.mixb) + (l * CHUNK * d * 2) as u64;
                k.proj8(&ly.kvctx, x, x, x, 1 << 30, 1 << 30, y, ldy_ctx, rows, 0)?;
                ca.y[l] = y; ca.kn[l] = dp(&ly.k_norm_ctx); ca.kc[l] = dp(&lane.kc[l]); ca.vc[l] = dp(&lane.vc[l]);
                ca.cap_mask[l] = (lane.cap[l] - 1) as u32;
                if let (Some(ks), Some(vs)) = (&lane.ks, &lane.vs) {
                    ca.ks[l] = dp(&ks[l]); ca.vs[l] = dp(&vs[l]);
                }
            }
            k.launch("ink6_ctx_kv", (rows as u32, 3, 1), (256, 1, 1), 0,
                     KArgs::new().v(ca).v(ldy_ctx as i32).v(p0 as i32).v(eps).v(self.cfg.rope_theta as f32))?;
            let mut mf = MixArgs::default();
            mf.w[0] = dp(&self.mk_dflare); mf.al[0] = 3;
            return k.launch("ink6_mix_norm", (1, 1, 1), (256, 1, 1), 0,
                            KArgs::new().v(last_tap).v(dp(&self.alpha)).v(mf).v(dp(&lane.frnn)).v(0u64).v(0i64).v(d as i32).v(eps));
        }
        let mut ma = MixArgs8::default();
        for l in 0..nl { ma.w[l] = dp(&self.layers[l].dflare); ma.al[l] = l as i32; }
        k.launch("ink6_mix_norm_g", (rows as u32, nl as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(taps).v(dp(&self.alpha)).v(ma).v(dp(&w.mixb)).v(0u64).v(ldo).v(d as i32).v(ntaps as i32).v(eps))?;
        let mut ca = CtxArgs8::default();
        for l in 0..nl {
            let ly = &self.layers[l];
            let y = dp(&w.ycx) + (l * CHUNK * ldy_ctx * 4) as u64;
            let x = dp(&w.mixb) + (l * CHUNK * d * 2) as u64;
            k.proj8(&ly.kvctx, x, x, x, 1 << 30, 1 << 30, y, ldy_ctx, rows, 0)?;
            ca.y[l] = y; ca.kn[l] = dp(&ly.k_norm_ctx); ca.kc[l] = dp(&lane.kc[l]); ca.vc[l] = dp(&lane.vc[l]);
            ca.cap_mask[l] = (lane.cap[l] - 1) as u32;
            if let (Some(ks), Some(vs)) = (&lane.ks, &lane.vs) {
                ca.ks[l] = dp(&ks[l]); ca.vs[l] = dp(&vs[l]);
            }
        }
        if self.tp_sharded {
            k.launch("ink6_ctx_kv_tp", (rows as u32, nl as u32, 1), ((nkv * 32) as u32, 1, 1), 0,
                     KArgs::new().v(ca).v(ldy_ctx as i32).v(nkv as i32).v(p0 as i32).v(eps).v(self.cfg.rope_theta as f32))?;
        } else {
            k.launch("ink6_ctx_kv_g", (rows as u32, nl as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(ca).v(ldy_ctx as i32).v(p0 as i32).v(eps).v(self.cfg.rope_theta as f32))?;
        }
        let mut mf = MixArgs8::default();
        mf.w[0] = dp(&self.mk_dflare); mf.al[0] = nl as i32;
        k.launch("ink6_mix_norm_g", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(last_tap).v(dp(&self.alpha)).v(mf).v(dp(&lane.frnn)).v(0u64).v(0i64).v(d as i32).v(ntaps as i32).v(eps))
    }

    /// Recompute the lane's f_rnn from one tap row (bf16 [ntaps][D] at `tap_row`).
    pub fn set_frnn(&self, k: &Ink2Kernels, lane: &MtpLane, tap_row: u64) -> Result<()> {
        if self.is_mini_geom() {
            let mut mf = MixArgs::default();
            mf.w[0] = dp(&self.mk_dflare); mf.al[0] = 3;
            return k.launch("ink6_mix_norm", (1, 1, 1), (256, 1, 1), 0,
                            KArgs::new().v(tap_row).v(dp(&self.alpha)).v(mf).v(dp(&lane.frnn)).v(0u64).v(0i64).v(self.hidden as i32).v(self.cfg.eps));
        }
        let mut mf = MixArgs8::default();
        mf.w[0] = dp(&self.mk_dflare); mf.al[0] = self.layers.len() as i32;
        k.launch("ink6_mix_norm_g", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(tap_row).v(dp(&self.alpha)).v(mf).v(dp(&lane.frnn)).v(0u64).v(0i64).v(self.hidden as i32).v(self.ntaps as i32).v(self.cfg.eps))
    }

    /// Run the drafter for `lane` (committed length `p`, anchor token at position p): fills `w.tok[1..8]`, the step
    /// logits `w.step` and `w.conf`; `t` = the request temperature (<= 0: greedy drafts); returns the host copy.
    pub fn draft(&self, g: &GpuModel, w: &mut MtpWork, lane: &MtpLane, anchor: u32, p: usize, t: f32, seed: u64) -> Result<Draft> {
        self.draft_until(g, w, lane, anchor, p, t, seed, GMAX, &mut |_, _| true)
    }

    /// `draft` with an early stop: after Markov step j the host reads conf[j] and calls `more(j, &conf[..=j])`; false
    /// stops (steps j + 1.. are not run). `more` must decide only from what it is given (the exactness contract of
    /// `policy.rs`: conf[j] depends on d_1..d_j, never on d_{j+1}). The returned draft has the steps that ran.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_until(&self, g: &GpuModel, w: &mut MtpWork, lane: &MtpLane, anchor: u32, p: usize, t: f32, seed: u64, max_steps: usize,
                       more: &mut dyn FnMut(usize, &[f32]) -> bool) -> Result<Draft> {
        let max_steps = max_steps.clamp(1, GMAX);
        let k = g.k;
        let dev = &g.dev;
        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter, n) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter, self.n);
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let qk_rope_fn = if nh == 24 { "ink6_qk_rope" } else { "ink6_qk_rope_gqa6" };
        let (dattn_fn, dattn_gx, comb_fn) = if nh == 24 { ("ink6_dattn", 8u32, "ink6_dattn_comb") } else { ("ink6_dattn_gqa6", 16u32, "ink6_dattn_comb_48") };
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let it = if t > 0.0 { 1.0 / t } else { 0.0 };
        let mut tk = [0i32; B];
        tk[0] = anchor as i32;
        k.htod_async(dp(&w.tok), &tk)?;
        let seeds: Vec<u64> = (0..16).map(|j| mix64(seed ^ mix64((p + j) as u64 ^ 0xd5a7_0000))).collect();
        k.htod_async(dp(&w.seeds), &seeds)?;
        k.htod_async(dp(&w.invt), &[it; 16])?;
        let (emb, embn, head) = g.shared_for_mtp();
        k.launch("ink_embed_norm", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&w.tok)).v(emb).v(embn).v(dp(&w.h)).v(d as i32).v(self.target_eps))?;
        k.launch("ink6_block_init", ((B - 1) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&self.mask)).v(dp(&w.h)).v(d as i32))?;
        for (l, ly) in self.layers.iter().enumerate() {
            let delta = if l == 0 { 0u64 } else { dp(&w.ao) };
            k.launch(add_norm_fn, (B as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.qkv, dp(&w.xb), dp(&w.xb), dp(&w.xb), 1 << 30, 1 << 30, dp(&w.y), ly.qkv.n_pad, B, 0)?;
            let lo = if ly.local {
                p.saturating_sub(self.cfg.sliding_window)
            } else {
                p.saturating_sub(lane.cap[l].saturating_sub(B))
            };
            let ntot = p - lo + B;
            let per = (ntot.div_ceil(SMAX).max(256)).div_ceil(32) * 32;
            let s = ntot.div_ceil(per);
            let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(b)) => (dp(&a[l]), dp(&b[l])), _ => (0, 0) };
            if self.tp_sharded {
                k.launch("ink6_qk_rope_tp", (B as u32, 1, 1), ((nkv * 32) as u32, 1, 1), 0,
                         KArgs::new().v(dp(&w.y)).v(ly.qkv.n_pad as i32).v(nh as i32).v(nkv as i32).v(gqa as i32)
                             .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&w.qf)).v(dp(&w.bk)).v(dp(&w.bv))
                             .v((p as i64 + self.pos_shift) as i32).v(eps).v(theta))?;
                let gx = (nkv * (gqa / 3)) as u32;
                k.launch("ink6_dattn_tp", (gx, s as u32, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.qf)).v(dp(&lane.kc[l])).v(dp(&lane.vc[l])).v((lane.cap[l] - 1) as u32).v(dp(&w.bk)).v(dp(&w.bv))
                             .v(nh as i32).v(nkv as i32).v(gqa as i32)
                             .v(lo as i32).v(p as i32).v(per as i32).v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(ks_p).v(vs_p))?;
                k.launch("ink6_dattn_comb_tp", (nh as u32, B as u32, 1), (128, 1, 1), 0,
                         KArgs::new().v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(nh as i32).v(s as i32).v(dp(&w.att)))?;
            } else {
                k.launch(qk_rope_fn, (B as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.y)).v(ly.qkv.n_pad as i32).v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(dp(&w.qf)).v(dp(&w.bk)).v(dp(&w.bv))
                             .v((p as i64 + self.pos_shift) as i32).v(eps).v(theta))?;
                k.launch(dattn_fn, (dattn_gx, s as u32, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&w.qf)).v(dp(&lane.kc[l])).v(dp(&lane.vc[l])).v((lane.cap[l] - 1) as u32).v(dp(&w.bk)).v(dp(&w.bv))
                             .v(lo as i32).v(p as i32).v(per as i32).v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(ks_p).v(vs_p))?;
                k.launch(comb_fn, (nh as u32, B as u32, 1), (128, 1, 1), 0,
                         KArgs::new().v(dp(&w.pm)).v(dp(&w.pl)).v(dp(&w.pacc)).v(s as i32).v(dp(&w.att)))?;
            }
            k.proj8(&ly.o, dp(&w.att), dp(&w.att), dp(&w.att), 1 << 30, 1 << 30, dp(&w.ao), d, B, 0)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), B * d)?; }
            k.launch(add_norm_fn, (B as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&ly.post_norm)).v(dp(&w.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.gu, dp(&w.xb), dp(&w.xb), dp(&w.xb), 1 << 30, 1 << 30, dp(&w.y), ly.gu.n_pad, B, 0)?;
            k.launch("ink6_silu_mul", ((inter.div_ceil(256)) as u32, B as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.y)).v(ly.gu.n_pad as i32).v(inter as i32).v(dp(&w.act)))?;
            k.proj8(&ly.down, dp(&w.act), dp(&w.act), dp(&w.act), 1 << 30, 1 << 30, dp(&w.ao), d, B, 0)?;
            if self.tp_sharded { g.reduce_act(dp(&w.ao), B * d)?; }
        }
        k.launch(add_norm_fn, (B as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.h)).v(dp(&w.ao)).v(dp(&self.norm)).v(dp(&w.finb)).v(dp(&w.fin)).v(d as i32).v(eps))?;
        // FP8 base logits of rows 1..7 (2x faster, reuses HeadDev::w_fp8; verify remains 100% exact BF16)
        head::forward_fp8_draft(dev, head, dp(&w.fin) + (d * 4) as u64, dp(&w.base), n, GMAX)?;
        dev.memset_zeros(&mut w.state)?;
        let itc = if t > 0.0 { it } else { 1.0 };
        let mut steps = 0;
        let mut conf_h: Vec<f32> = Vec::with_capacity(GMAX);
        for j in 0..max_steps {
            k.launch("ink6_rnn_in", (rnn_in_grid, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.state)).v(dp(&w.tok)).v(j as i32).v(dp(&self.w1)).v(dp(&w.finb) + ((j + 1) * d * 2) as u64)
                         .v(dp(&lane.frnn)).v(dp(&w.rin)).v(256i32).v(d as i32))?;
            k.proj8(&self.rnn, dp(&w.rin), dp(&w.rin), dp(&w.rin), 1 << 30, 1 << 30, dp(&w.ry), self.rnn.n_pad, 1, 0)?;
            k.launch("ink6_rnn_gates", (1, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.ry)).v(dp(&self.rnn_b)).v(dp(&w.state)).v(dp(&w.latent)).v(256i32))?;
            let base = dp(&w.base) + (j * n * 4) as u64;
            let step = dp(&w.step) + (j * n * 4) as u64;
            k.launch("ink6_fold_fp8", (FOLD_G as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&self.fold_w8)).v(dp(&self.fold_s)).v(dp(&self.fold_b)).v(base).v(dp(&w.latent)).v(step).v(n as i32).v(self.cap).v(itc)
                         .v(dp(&w.fpm)).v(dp(&w.fps)))?;
            k.launch("ink6_lse_fin", (1, 1, 1), (32, 1, 1), 0,
                     KArgs::new().v(dp(&w.fpm)).v(dp(&w.fps)).v(FOLD_G as i32).v(dp(&w.lse_q) + (j * 4) as u64).v(dp(&w.conf) + (j * 4) as u64))?;
            k.launch("ink3_gumbel_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(step).v(n as i32).v(n as i32).v(dp(&w.seeds) + (j * 8) as u64).v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
            k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.tok) + ((j + 1) * 4) as u64))?;
            steps = j + 1;
            if j + 1 < max_steps {
                let mut cj = [0f32; 1];
                k.sync()?;
                dev.dtoh_sync_copy_into(&w.conf.slice(j..j + 1), &mut cj)?;
                conf_h.push(cj[0]);
                if !more(j, &conf_h) { break; }
            }
        }
        let mut tok = [0i32; B];
        k.sync()?;
        dev.dtoh_sync_copy_into(&w.tok, &mut tok)?;
        let mut conf = [0f32; B];
        dev.dtoh_sync_copy_into(&w.conf, &mut conf)?;
        Ok(Draft { toks: tok[1..=steps].iter().map(|&x| x as u32).collect(), conf: conf[..steps].to_vec() })
    }

    /// Exact accept of `c` drafts (`w.tok[1..=c]`, drawn by the last `draft` at temperature `t`) against the target
    /// logits rows `tl` [c + 1][n] (softcapped, the verify rows of [anchor, d_1..d_c]). Returns (accepted a, the
    /// emitted token after them): greedy = the target argmax of row a; sampled = a draw from (p_a - q_a)+ (a < c) or
    /// from p_c (a == c).
    pub fn accept(&self, g: &GpuModel, w: &mut MtpWork, tl: u64, c: usize, t: f32, seed: u64) -> Result<(usize, u32)> {
        let k = g.k;
        let n = self.n;
        let it = if t > 0.0 { 1.0 / t } else { 0.0 };
        k.htod_async(dp(&w.invt), &[it; 16])?;
        let sa = mix64(seed ^ 0xacce_97ed);
        let sf = mix64(seed ^ 0xf1a1_70c3);
        if t <= 0.0 {
            k.launch("ink3_gumbel_part", (SMP_G as u32, (c + 1) as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(tl).v(n as i32).v(n as i32).v(dp(&w.seeds)).v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
            k.launch("ink3_gumbel_pick", ((c + 1) as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.tgt)))?;
            k.launch("ink6_accept", (1, 1, 1), (32, 1, 1), 0,
                     KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(n as i32).v(dp(&w.step)).v(n as i32).v(dp(&w.lse_p))
                         .v(dp(&w.lse_q)).v(0f32).v(sa).v(dp(&w.res)))?;
            let mut r = [0i32; 4];
            k.sync()?;
            g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
            let a = r[0] as usize;
            let mut tg = [0i32; 16];
            g.dev.dtoh_sync_copy_into(&w.tgt, &mut tg)?;
            return Ok((a, tg[a] as u32));
        }
        k.launch("ink6_lse", (LSE_G as u32, (c + 1) as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(tl).v(n as i32).v(n as i32).v(dp(&w.invt)).v(dp(&w.lpm)).v(dp(&w.lps)))?;
        k.launch("ink6_lse_fin", ((c + 1) as u32, 1, 1), (32, 1, 1), 0,
                 KArgs::new().v(dp(&w.lpm)).v(dp(&w.lps)).v(LSE_G as i32).v(dp(&w.lse_p)).v(0u64))?;
        k.launch("ink6_accept", (1, 1, 1), (32, 1, 1), 0,
                 KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(n as i32).v(dp(&w.step)).v(n as i32).v(dp(&w.lse_p))
                     .v(dp(&w.lse_q)).v(it).v(sa).v(dp(&w.res)))?;
        k.launch("ink6_final_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(tl).v(n as i32).v(dp(&w.step)).v(n as i32).v(n as i32).v(dp(&w.lse_p)).v(dp(&w.lse_q)).v(it).v(dp(&w.res))
                     .v(c as i32).v(sf).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
        k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.res) + 4))?;
        let mut r = [0i32; 4];
        k.sync()?;
        g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
        Ok((r[0] as usize, r[1] as u32))
    }

    /// Drop 1 (#1): vocab-parallel exact accept on `tl` (`[c + 1][self.n]` — this rank's slice of `ws.logits`).
    pub fn accept_tp(&self, g: &GpuModel, w: &mut MtpWork, tl: u64, c: usize, t: f32, seed: u64) -> Result<(usize, u32)> {
        let Some(tp) = &g.tp else { return self.accept(g, w, tl, c, t, seed); };
        use super::super::tp::kern as tpk;
        let k = g.k;
        let vn = self.n;
        let voff = self.voff;
        let (rank, world) = (g.rank.rank, g.rank.world);
        let it = if t > 0.0 { 1.0 / t } else { 0.0 };
        k.htod_async(dp(&w.invt), &[it; 16])?;
        let sa = mix64(seed ^ 0xacce_97ed);
        let sf = mix64(seed ^ 0xf1a1_70c3);
        if t <= 0.0 {
            tpk::gumbel_rec(k, tl, vn, vn, voff, dp(&w.seeds), dp(&w.invt), dp(&w.gpm), dp(&w.gpi),
                            SMP_G, c + 1, dp(&tp.rec), rank, world)?;
            tp.x.all_reduce(&g.dev, dp(&tp.rec), (c + 1) * world * 2)?;
            tpk::rank_pick(k, dp(&tp.rec), world, c + 1, dp(&w.tgt))?;
            k.launch("ink6_accept", (1, 1, 1), (32, 1, 1), 0,
                     KArgs::new().v(dp(&w.tok)).v(c as i32).v(dp(&w.tgt)).v(tl).v(vn as i32).v(dp(&w.step)).v(vn as i32).v(dp(&w.lse_p))
                         .v(dp(&w.lse_q)).v(0f32).v(sa).v(dp(&w.res)))?;
            let mut r = [0i32; 4];
            k.sync()?;
            g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
            tp.x.check("after vocab-parallel greedy accept")?;
            let a = r[0] as usize;
            let mut tg = [0i32; 16];
            g.dev.dtoh_sync_copy_into(&w.tgt, &mut tg)?;
            return Ok((a, tg[a] as u32));
        }
        k.launch("ink6_lse", (LSE_G as u32, (c + 1) as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(tl).v(vn as i32).v(vn as i32).v(dp(&w.invt)).v(dp(&w.lpm)).v(dp(&w.lps)))?;
        tpk::accept_pack(k, dp(&w.lpm), dp(&w.lps), LSE_G, dp(&w.tok), c,
                         tl, vn, dp(&w.step), vn, voff, vn, dp(&tp.rec), rank, world)?;
        tp.x.all_reduce(&g.dev, dp(&tp.rec), (c + 1) * world * 4)?;
        tpk::accept_decide(k, dp(&tp.rec), world, c, dp(&w.lse_q), dp(&w.lse_p), it, sa, dp(&w.res))?;
        tpk::final_part(k, tl, vn, dp(&w.step), vn, vn, voff, dp(&w.lse_p), dp(&w.lse_q),
                        it, dp(&w.res), c, sf, SMP_G, dp(&w.gpm), dp(&w.gpi))?;
        k.launch("ink_tp_gumbel_rec", (1, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
        tp.x.all_reduce(&g.dev, dp(&tp.rec), world * 2)?;
        tpk::rank_pick(k, dp(&tp.rec), world, 1, dp(&w.res) + 4)?;
        let mut r = [0i32; 4];
        k.sync()?;
        g.dev.dtoh_sync_copy_into(&w.res, &mut r)?;
        tp.x.check("after vocab-parallel sampled accept")?;
        Ok((r[0] as usize, r[1] as u32))
    }

    /// Host copies of the drafter's last block (for the oracle probe): final hidden rows [8][D] and step logits [7][n].
    pub fn dump(&self, g: &GpuModel, w: &MtpWork) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        g.k.sync()?;
        let fin = g.dev.dtoh_sync_copy(&w.fin)?;
        let base = g.dev.dtoh_sync_copy(&w.base)?;
        let step = g.dev.dtoh_sync_copy(&w.step)?;
        Ok((fin, base, step))
    }
}

/// softmax(fuse_weight) per row in fp32, rounded to bf16 (the reference: `softmax(w.float()).to(bf16)`).
pub fn fuse_alpha(fw: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut a = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &fw[r * cols..(r + 1) * cols];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|&x| (x - mx).exp()).collect();
        let s: f32 = e.iter().sum();
        for t in 0..cols {
            a[r * cols + t] = super::super::gpu::k1::bf16_to_f32(super::super::gpu::k1::f32_to_bf16(e[t] / s));
        }
    }
    let _ = bf16_bits;
    a
}

/// Fixed per-lane device pointers for CUDA-graphed `draft_multi` and `commit_ctx_batch` (matches `a0_mtp.cuh`).
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpLaneEntry {
    kc: [u64; 8],
    vc: [u64; 8],
    ks: [u64; 8],
    vs: [u64; 8],
    cap_mask: [u32; 8],
    frnn: u64,
    step: u64,
    tok: u64,
    lse_q: u64,
}
impl Default for MtpLaneEntry {
    fn default() -> Self {
        MtpLaneEntry { kc: [0; 8], vc: [0; 8], ks: [0; 8], vs: [0; 8], cap_mask: [0; 8], frnn: 0, step: 0, tok: 0, lse_q: 0 }
    }
}

/// Per-round metadata uploaded once before `cuGraphLaunch` (`2,880 B`, matches `a0_mtp.cuh`).
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpDraftMeta {
    lane: [i32; 16],
    anchor: [i32; 16],
    p: [i32; 16],
    lo: [[i32; 16]; 8],
    per: [[i32; 16]; 8],
    nsplits: [[i32; 16]; 8],
    invt: [f32; 16],
    it_conf: [f32; 16],
    seeds: [[u64; 8]; 16],
}
impl Default for MtpDraftMeta {
    fn default() -> Self {
        MtpDraftMeta {
            lane: [0; 16], anchor: [0; 16], p: [0; 16],
            lo: [[0; 16]; 8], per: [[0; 16]; 8], nsplits: [[0; 16]; 8],
            invt: [0.0; 16], it_conf: [1.0; 16], seeds: [[0; 8]; 16],
        }
    }
}

/// Batched commit metadata (`704 B`, matches `a0_mtp.cuh`).
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpCommitMeta {
    tap_row: [i32; 48],
    lane: [i32; 48],
    pos: [i32; 48],
    frnn_tap: [i32; 16],
    frnn_lane: [i32; 16],
}
impl Default for MtpCommitMeta {
    fn default() -> Self {
        MtpCommitMeta { tap_row: [0; 48], lane: [0; 48], pos: [0; 48], frnn_tap: [0; 16], frnn_lane: [0; 16] }
    }
}

struct MtpGraphs {
    stream: sys::CUstream,
    done_ev: sys::CUevent,
    exec: Vec<Option<(sys::CUgraph, sys::CUgraphExec)>>,
}
unsafe impl Send for MtpGraphs {}
impl Drop for MtpGraphs {
    fn drop(&mut self) {
        unsafe {
            for (g, x) in self.exec.drain(..).flatten() {
                sys::cuGraphExecDestroy(x);
                sys::cuGraphDestroy(g);
            }
            if !self.done_ev.is_null() { sys::cuEventDestroy_v2(self.done_ev); }
            if !self.stream.is_null() { sys::cuStreamDestroy_v2(self.stream); }
        }
    }
}

/// Scratch of a multi-lane draft (up to 16 lanes x 8 block rows run the backbone, base head, and 7 Markov steps together).
pub struct MtpBatch {
    h: CudaSlice<f32>,
    xb: CudaSlice<u16>,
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
    base: CudaSlice<f32>,
    state: CudaSlice<u16>,
    latent: CudaSlice<u16>,
    rin: CudaSlice<u16>,
    ry: CudaSlice<f32>,
    // Wave 3A: contiguous batch Markov & CUDA-graph metadata buffers
    b_tok: CudaSlice<i32>,
    b_conf: CudaSlice<f32>,
    b_lse_q: CudaSlice<f32>,
    b_fpm: CudaSlice<f32>,
    b_fps: CudaSlice<f32>,
    b_gpm: CudaSlice<f32>,
    b_gpi: CudaSlice<i32>,
    lane_tab: Option<CudaSlice<u8>>,
    meta: CudaSlice<u8>,
    commit_meta: CudaSlice<u8>,
    commit_mixb: CudaSlice<u16>,
    commit_ycx: CudaSlice<f32>,
    graphs: MtpGraphs,
}

/// Most lanes one multi-lane draft carries (16 lanes = single drafter backbone pass at c16!).
pub const LMAX: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FoldArgs { base: [u64; 4], out: [u64; 4], it: [f32; 4], pmax: [u64; 4], psum: [u64; 4] }
unsafe impl DeviceRepr for FoldArgs {}

/// One lane of a multi-lane draft.
#[derive(Clone, Copy, Debug)]
pub struct DraftReq { pub lane: usize, pub anchor: u32, pub p: usize, pub t: f32, pub seed: u64, pub cap: usize }

impl MtpDev {
    pub fn new_batch(&self, dev: &Arc<CudaDevice>) -> Result<MtpBatch> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { let mut x = dev.alloc_zeros::<f32>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let h = |n: usize| -> Result<CudaSlice<u16>> { let mut x = dev.alloc_zeros::<u16>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let i = |n: usize| -> Result<CudaSlice<i32>> { Ok(dev.htod_sync_copy(&vec![0i32; n])?) };
        let u = |n: usize| -> Result<CudaSlice<u8>> { let mut x = dev.alloc_zeros::<u8>(n)?; dev.memset_zeros(&mut x)?; Ok(x) };
        let (d, nh, nkv, inter, nlay) = (self.hidden, self.heads, self.nkv, self.inter, self.layers.len());
        let kvw = nkv * 128;
        let y_cols = (2 * inter).max((nh + 2 * nkv) * 128);
        let r = LMAX * B;
        let pm_lanes = if self.tp_sharded { LMAX } else { 1 };
        Ok(MtpBatch {
            h: f(r * d)?, xb: h(r * d)?, y: f(r * y_cols)?, qf: f(r * nh * 128)?, bk: h(r * kvw)?, bv: h(r * kvw)?,
            pm: f(pm_lanes * SMAX * B * nh)?, pl: f(pm_lanes * SMAX * B * nh)?, pacc: f(pm_lanes * SMAX * B * nh * 128)?,
            att: h(r * nh * 128)?, ao: f(r * d)?,
            act: h(r * inter)?, fin: f(r * d)?, finb: h(r * d)?, base: f(r * self.n)?, state: h(LMAX * 256)?, latent: h(LMAX * 256)?,
            rin: h(LMAX * (2 * 256 + 2 * d))?, ry: f(16 * self.rnn.n_pad)?,
            b_tok: i(LMAX * B)?, b_conf: f(LMAX * B)?, b_lse_q: f(LMAX * B)?,
            b_fpm: f(LMAX * FOLD_G)?, b_fps: f(LMAX * FOLD_G)?, b_gpm: f(LMAX * FOLD_G)?, b_gpi: i(LMAX * FOLD_G)?,
            lane_tab: None,
            meta: u(std::mem::size_of::<MtpDraftMeta>())?,
            commit_meta: u(std::mem::size_of::<MtpCommitMeta>())?,
            commit_mixb: h(nlay * 48 * d)?,
            commit_ycx: f(nlay * 48 * 2 * kvw)?,
            graphs: MtpGraphs { stream: std::ptr::null_mut(), done_ev: std::ptr::null_mut(), exec: Vec::new() },
        })
    }

    /// Upload the fixed per-lane device pointer table once after lanes and work buffers are allocated.
    pub fn bind_batch_lanes(&self, dev: &Arc<CudaDevice>, b: &mut MtpBatch, ws: &[MtpWork], lanes: &[MtpLane]) -> Result<()> {
        ensure!(ws.len() == lanes.len() && !lanes.is_empty(), "bind_batch_lanes: mismatch {} vs {}", ws.len(), lanes.len());
        let nlay = self.layers.len();
        let mut entries = vec![MtpLaneEntry::default(); lanes.len()];
        for (li, (w, ln)) in ws.iter().zip(lanes.iter()).enumerate() {
            let e = &mut entries[li];
            for l in 0..nlay {
                e.kc[l] = dp(&ln.kc[l]);
                e.vc[l] = dp(&ln.vc[l]);
                e.cap_mask[l] = (ln.cap[l] - 1) as u32;
                if let (Some(ks), Some(vs)) = (&ln.ks, &ln.vs) {
                    e.ks[l] = dp(&ks[l]);
                    e.vs[l] = dp(&vs[l]);
                }
            }
            e.frnn = dp(&ln.frnn);
            e.step = dp(&w.step);
            e.tok = dp(&w.tok);
            e.lse_q = dp(&w.lse_q);
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(entries.as_ptr() as *const u8, entries.len() * std::mem::size_of::<MtpLaneEntry>())
        };
        b.lane_tab = Some(dev.htod_sync_copy(bytes)?);
        let old = std::mem::replace(&mut b.graphs, MtpGraphs { stream: std::ptr::null_mut(), done_ev: std::ptr::null_mut(), exec: Vec::new() });
        drop(old);
        Ok(())
    }

    /// Wave 3A: batched MTP context commit for `items = [(lane, tap_off, rows, p0)]` (`tot_rows <= 48`).
    /// Reads `kvctx` weights ONCE across all lanes (16x less weight traffic at c16!). Falls back to
    /// per-lane `commit_ctx` when `items.len() <= 1`, `!self.tp_sharded`, or `tot_rows > 48`.
    pub fn commit_ctx_batch(&self, k: &Ink2Kernels, b: &mut MtpBatch, ws: &mut [MtpWork], lanes: &[MtpLane],
                            taps: u64, items: &[(usize, usize, usize, usize)]) -> Result<()> {
        if items.is_empty() { return Ok(()); }
        let tot_rows: usize = items.iter().map(|x| x.2).sum();
        let Some(ref ltab) = b.lane_tab else {
            for &(li, toff, rows, p0) in items {
                self.commit_ctx(k, &mut ws[li], &lanes[li], taps + (toff * self.tap_row_bytes()) as u64, rows, p0)?;
            }
            return Ok(());
        };
        if !self.tp_sharded || items.len() <= 1 || tot_rows == 0 || tot_rows > 48 || items.len() > 16 {
            for &(li, toff, rows, p0) in items {
                self.commit_ctx(k, &mut ws[li], &lanes[li], taps + (toff * self.tap_row_bytes()) as u64, rows, p0)?;
            }
            return Ok(());
        }
        let mut cm = MtpCommitMeta::default();
        let mut r = 0usize;
        for (idx, &(li, toff, rows, p0)) in items.iter().enumerate() {
            for j in 0..rows {
                cm.tap_row[r] = (toff + j) as i32;
                cm.lane[r] = li as i32;
                cm.pos[r] = (p0 + j) as i32;
                r += 1;
            }
            cm.frnn_tap[idx] = (toff + rows - 1) as i32;
            cm.frnn_lane[idx] = li as i32;
        }
        let cm_bytes = unsafe {
            std::slice::from_raw_parts(&cm as *const MtpCommitMeta as *const u8, std::mem::size_of::<MtpCommitMeta>())
        };
        k.htod_async(dp(&b.commit_meta), cm_bytes)?;
        let eps = self.cfg.eps;
        let (d, nl, ntaps, nkv) = (self.hidden, self.layers.len(), self.ntaps, self.nkv);
        let ldy_ctx = 2 * nkv * 128;
        let ldo_mix = (48 * d) as i64;
        let y_layer_stride = (48 * ldy_ctx) as i64;
        let mut ma = MixArgs8::default();
        let mut kn_a = MixArgs8::default();
        for l in 0..nl {
            ma.w[l] = dp(&self.layers[l].dflare);
            ma.al[l] = l as i32;
            kn_a.w[l] = dp(&self.layers[l].k_norm_ctx);
        }
        k.launch("ink6_mix_norm_g_batch", (tot_rows as u32, nl as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.commit_meta)).v(taps).v(dp(&self.alpha)).v(ma)
                     .v(dp(&b.commit_mixb)).v(ldo_mix).v(d as i32).v(ntaps as i32).v(eps))?;
        for l in 0..nl {
            let ly = &self.layers[l];
            let x = dp(&b.commit_mixb) + (l * 48 * d * 2) as u64;
            let y = dp(&b.commit_ycx) + (l * 48 * ldy_ctx * 4) as u64;
            k.proj8(&ly.kvctx, x, x, x, 1 << 30, 1 << 30, y, ldy_ctx, tot_rows, 0)?;
        }
        k.launch("ink6_ctx_kv_tp_batch", (tot_rows as u32, nl as u32, 1), ((nkv * 32) as u32, 1, 1), 0,
                 KArgs::new().v(dp(&b.commit_meta)).v(dp(ltab)).v(dp(&b.commit_ycx)).v(y_layer_stride)
                     .v(ldy_ctx as i32).v(kn_a).v(nkv as i32).v(eps).v(self.cfg.rope_theta as f32))?;
        k.launch("ink6_frnn_batch", (items.len() as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.commit_meta)).v(dp(ltab)).v(taps).v(dp(&self.alpha))
                     .v(dp(&self.mk_dflare)).v(nl as i32).v(d as i32).v(ntaps as i32).v(eps))
    }

    /// Draft for up to 16 lanes at once (TP1 or TP2/3/4/6/8 head).
    pub fn draft_multi(&self, g: &GpuModel, b: &mut MtpBatch, ws: &mut [MtpWork], lanes: &[MtpLane], reqs: &[DraftReq],
                       more: &mut dyn FnMut(usize, usize, &[f32]) -> bool) -> Result<Vec<Draft>> {
        self.draft_multi_inner(g, b, ws, lanes, reqs, Some(more), None)
    }

    /// Node-side lockstep twin of `draft_multi` for TP2/3/4/6/8.
    pub fn draft_multi_node(&self, g: &GpuModel, b: &mut MtpBatch, ws: &mut [MtpWork], lanes: &[MtpLane], reqs: &[DraftReq],
                            ctl_stream: &mut std::net::TcpStream) -> Result<()> {
        let _ = self.draft_multi_inner(g, b, ws, lanes, reqs, None, Some(ctl_stream))?;
        Ok(())
    }

    /// Wave 3A: graph-capturable body for `draft_multi` (TP-sharded `nl` lanes, all `GMAX = 7` Markov steps).
    /// Zero host copies, zero per-lane loops, 100% bit-exact to eager `draft_multi_inner`!
    fn draft_multi_graph_body(&self, g: &GpuModel, b: &MtpBatch, nl: usize, long_ctx: bool) -> Result<()> {
        let k = g.k;
        let dev = &g.dev;
        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter, n) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter, self.n);
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let rows = nl * B;
        let (emb, embn, head) = g.shared_for_mtp();
        let meta_p = dp(&b.meta);
        let ltab_p = dp(b.lane_tab.as_ref().unwrap());
        let dattn_gx = (nkv * (gqa / 3)) as u32;

        // 1. Embed anchors + copy mask_embed for all nl lanes in ONE launch
        k.launch("ink6_batch_embed_init", (B as u32, nl as u32, 1), (256, 1, 1), 0,
                 KArgs::new().v(meta_p).v(ltab_p).v(emb).v(embn).v(dp(&self.mask))
                     .v(dp(&b.h)).v(dp(&b.b_tok)).v(d as i32).v(self.target_eps))?;

        // 2. 5-layer MTP transformer backbone (batched across all nl lanes)
        for (li, ly) in self.layers.iter().enumerate() {
            let delta = if li == 0 { 0u64 } else { dp(&b.ao) };
            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.qkv, dp(&b.xb), dp(&b.xb), dp(&b.xb), 1 << 30, 1 << 30, dp(&b.y), ly.qkv.n_pad, rows, 0)?;
            k.launch("ink6_qk_rope_tp_batch", (B as u32, nl as u32, 1), ((nkv * 32) as u32, 1, 1), 0,
                     KArgs::new().v(meta_p).v(dp(&b.y)).v(ly.qkv.n_pad as i32)
                         .v(nh as i32).v(nkv as i32).v(gqa as i32)
                         .v(dp(&ly.q_norm)).v(dp(&ly.k_norm))
                         .v(dp(&b.qf)).v(dp(&b.bk)).v(dp(&b.bv))
                         .v(self.pos_shift as i32).v(eps).v(theta))?;
            let fixed_s = if ly.local || !long_ctx { 8u32 } else { SMAX as u32 };
            k.launch("ink6_dattn_tp_batch", (dattn_gx, fixed_s, nl as u32), (256, 1, 1), 0,
                     KArgs::new().v(meta_p).v(ltab_p).v(li as i32)
                         .v(dp(&b.qf)).v(dp(&b.bk)).v(dp(&b.bv))
                         .v(nh as i32).v(nkv as i32).v(gqa as i32).v(SMAX as i32)
                         .v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)))?;
            k.launch("ink6_dattn_comb_tp_batch", (nh as u32, B as u32, nl as u32), (128, 1, 1), 0,
                     KArgs::new().v(meta_p).v(li as i32)
                         .v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc))
                         .v(nh as i32).v(SMAX as i32).v(dp(&b.att)))?;
            k.proj8(&ly.o, dp(&b.att), dp(&b.att), dp(&b.att), 1 << 30, 1 << 30, dp(&b.ao), d, rows, 0)?;
            g.reduce_act(dp(&b.ao), rows * d)?;
            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&ly.post_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.gu, dp(&b.xb), dp(&b.xb), dp(&b.xb), 1 << 30, 1 << 30, dp(&b.y), ly.gu.n_pad, rows, 0)?;
            k.launch("ink6_silu_mul", ((inter.div_ceil(256)) as u32, rows as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.y)).v(ly.gu.n_pad as i32).v(inter as i32).v(dp(&b.act)))?;
            k.proj8(&ly.down, dp(&b.act), dp(&b.act), dp(&b.act), 1 << 30, 1 << 30, dp(&b.ao), d, rows, 0)?;
            g.reduce_act(dp(&b.ao), rows * d)?;
        }

        // 3. Final norm + FP8 base draft head + zero RNN state
        k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&self.norm)).v(dp(&b.finb)).v(dp(&b.fin)).v(d as i32).v(eps))?;
        for r0 in (0..rows).step_by(32) {
            let mm = (rows - r0).min(32);
            head::forward_fp8_draft(dev, head, dp(&b.fin) + (r0 * d * 4) as u64, dp(&b.base) + (r0 * n * 4) as u64, n, mm)?;
        }
        let zr = unsafe { sys::cuMemsetD16Async(dp(&b.state), 0, LMAX * 256, k.stream.get()) };
        ensure!(zr == sys::CUresult::CUDA_SUCCESS, "mtp state zero: {zr:?}");

        // 4. All GMAX = 7 Markov steps inside the same CUDA graph!
        let tp = g.tp.as_ref().unwrap();
        let (rank, world) = (g.rank.rank, g.rank.world);
        for j in 0..GMAX {
            k.launch("ink6_rnn_in_batch", (rnn_in_grid, nl as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(meta_p).v(ltab_p).v(dp(&b.state)).v(dp(&b.b_tok)).v(j as i32)
                         .v(dp(&self.w1)).v(dp(&b.finb)).v(dp(&b.rin)).v(256i32).v(d as i32))?;
            k.proj8(&self.rnn, dp(&b.rin), dp(&b.rin), dp(&b.rin), 1 << 30, 1 << 30, dp(&b.ry), self.rnn.n_pad, nl, 0)?;
            k.launch("ink6_rnn_gates_batch", (nl as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.ry)).v(self.rnn.n_pad as i32).v(dp(&self.rnn_b))
                         .v(dp(&b.state)).v(dp(&b.latent)).v(256i32))?;
            for base_l in (0..nl).step_by(4) {
                let clen = (nl - base_l).min(4);
                k.launch("ink6_fold4_fp8_batch", (FOLD_G as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(meta_p).v(ltab_p)
                             .v(dp(&self.fold_w8)).v(dp(&self.fold_s)).v(dp(&self.fold_b))
                             .v(dp(&b.latent)).v(dp(&b.base))
                             .v(dp(&b.b_fpm)).v(dp(&b.b_fps))
                             .v(dp(&b.b_gpm)).v(dp(&b.b_gpi))
                             .v(base_l as i32).v(clen as i32).v(j as i32).v(n as i32).v(self.voff as i32)
                             .v(FOLD_G as i32).v(self.cap))?;
            }
            k.launch("ink_tp_mtp_step_pack_batch", (nl as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.b_fpm)).v(dp(&b.b_fps)).v(dp(&b.b_gpm)).v(dp(&b.b_gpi))
                         .v(FOLD_G as i32).v(FOLD_G as i32).v(dp(&tp.rec)).v(rank as i32).v(world as i32))?;
            tp.x.all_reduce(dev, dp(&tp.rec), nl * world * 4)?;
            k.launch("ink_tp_mtp_step_fin_batch", (nl as u32, 1, 1), (32, 1, 1), 0,
                     KArgs::new().v(meta_p).v(ltab_p).v(dp(&tp.rec)).v(world as i32).v(j as i32)
                         .v(dp(&b.b_lse_q)).v(dp(&b.b_conf)).v(dp(&b.b_tok)))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_multi_inner(&self, g: &GpuModel, b: &mut MtpBatch, ws: &mut [MtpWork], lanes: &[MtpLane], reqs: &[DraftReq],
                         _more: Option<&mut dyn FnMut(usize, usize, &[f32]) -> bool>,
                         node_stream: Option<&mut std::net::TcpStream>) -> Result<Vec<Draft>> {
        let nl = reqs.len();
        ensure!((1..=LMAX).contains(&nl), "multi-lane draft of {nl} lanes");
        let k = g.k;
        let dev = &g.dev;
        let d = self.hidden;

        // Wave 3A fast path: full CUDA-graphed `draft_multi` for TP-sharded drafter!
        let can_graph = mtp_graph_on()
            && self.tp_sharded
            && b.lane_tab.is_some()
            && g.tp.as_ref().is_some_and(|tp| tp.x.can_graph_rows(nl * B, d));
        if can_graph {
            let mut meta = MtpDraftMeta::default();
            let mut long_ctx = false;
            for (l, r) in reqs.iter().enumerate() {
                meta.lane[l] = r.lane as i32;
                meta.anchor[l] = r.anchor as i32;
                meta.p[l] = r.p as i32;
                meta.invt[l] = if r.t > 0.0 { 1.0 / r.t } else { 0.0 };
                meta.it_conf[l] = if r.t > 0.0 { 1.0 / r.t } else { 1.0 };
                for j in 0..B {
                    meta.seeds[l][j] = mix64(r.seed ^ mix64((r.p + j) as u64 ^ 0xd5a7_0000));
                }
                let lane = &lanes[r.lane];
                for (li, ly) in self.layers.iter().enumerate() {
                    let lo = if ly.local {
                        r.p.saturating_sub(self.cfg.sliding_window)
                    } else {
                        r.p.saturating_sub(lane.cap[li].saturating_sub(B))
                    };
                    let ntot = r.p - lo + B;
                    let per = (ntot.div_ceil(SMAX).max(256)).div_ceil(32) * 32;
                    let s = ntot.div_ceil(per);
                    meta.lo[li][l] = lo as i32;
                    meta.per[li][l] = per as i32;
                    meta.nsplits[li][l] = s as i32;
                    if !ly.local && s > 8 { long_ctx = true; }
                }
            }
            unsafe {
                if b.graphs.stream.is_null() {
                    dev.bind_to_thread()?;
                    let mut st: sys::CUstream = std::ptr::null_mut();
                    ensure!(sys::cuStreamCreate(&mut st, 0) == sys::CUresult::CUDA_SUCCESS, "mtp cuStreamCreate");
                    let _ = crate::l2_pin::set_stream_mem_sync_domain(st, false);
                    let mut ev: sys::CUevent = std::ptr::null_mut();
                    ensure!(sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) == sys::CUresult::CUDA_SUCCESS, "mtp cuEventCreate");
                    b.graphs.stream = st;
                    b.graphs.done_ev = ev;
                }
                let st = b.graphs.stream;
                let r_cp = sys::cuMemcpyHtoDAsync_v2(
                    dp(&b.meta),
                    &meta as *const MtpDraftMeta as *const std::ffi::c_void,
                    std::mem::size_of::<MtpDraftMeta>(),
                    st,
                );
                ensure!(r_cp == sys::CUresult::CUDA_SUCCESS, "mtp meta htod: {r_cp:?}");
                let gi = nl + if long_ctx { LMAX + 1 } else { 0 };
                if b.graphs.exec.len() <= gi { b.graphs.exec.resize_with(gi + 1, || None); }
                if b.graphs.exec[gi].is_none() {
                    let old = k.stream.replace(st);
                    let res = (|| -> Result<(sys::CUgraph, sys::CUgraphExec)> {
                        ensure!(sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == sys::CUresult::CUDA_SUCCESS, "mtp begin capture");
                        let r = self.draft_multi_graph_body(g, b, nl, long_ctx);
                        let mut gr: sys::CUgraph = std::ptr::null_mut();
                        let e = sys::cuStreamEndCapture(st, &mut gr);
                        r?;
                        ensure!(e == sys::CUresult::CUDA_SUCCESS, "mtp end capture: {e:?}");
                        let mut ex: sys::CUgraphExec = std::ptr::null_mut();
                        let e = sys::cuGraphInstantiateWithFlags(&mut ex, gr, 0);
                        ensure!(e == sys::CUresult::CUDA_SUCCESS, "mtp graph instantiate: {e:?}");
                        Ok((gr, ex))
                    })();
                    k.stream.set(old);
                    b.graphs.exec[gi] = Some(res?);
                }
                let (_, ex) = b.graphs.exec[gi].unwrap();
                let e = sys::cuGraphLaunch(ex, st);
                ensure!(e == sys::CUresult::CUDA_SUCCESS, "mtp graph launch: {e:?}");
                // GPU-side fence into NULL stream so subsequent verify_lanes / accept_tp on any blocking stream waits cleanly!
                ensure!(sys::cuEventRecord(b.graphs.done_ev, st) == sys::CUresult::CUDA_SUCCESS, "mtp event record");
                ensure!(sys::cuStreamWaitEvent(std::ptr::null_mut(), b.graphs.done_ev, 0) == sys::CUresult::CUDA_SUCCESS, "mtp stream wait event");
            }
            if let Some(tp) = &g.tp { tp.x.check("after graphed draft_multi")?; }
            if node_stream.is_some() { return Ok(Vec::new()); }
            dev.bind_to_thread()?;
            crate::host_wait::stream_wait(b.graphs.stream).map_err(|e| anyhow::anyhow!("mtp graph sync: {e}"))?;
            let mut toks_all = vec![0i32; nl * B];
            let mut conf_all = vec![0f32; nl * B];
            unsafe {
                let r1 = sys::cuMemcpyDtoH_v2(toks_all.as_mut_ptr() as *mut std::ffi::c_void, dp(&b.b_tok), nl * B * 4);
                ensure!(r1 == sys::CUresult::CUDA_SUCCESS, "mtp dtoh tok: {r1:?}");
                let r2 = sys::cuMemcpyDtoH_v2(conf_all.as_mut_ptr() as *mut std::ffi::c_void, dp(&b.b_conf), nl * B * 4);
                ensure!(r2 == sys::CUresult::CUDA_SUCCESS, "mtp dtoh conf: {r2:?}");
            }
            let mut out = Vec::with_capacity(nl);
            for (l, r) in reqs.iter().enumerate() {
                let steps = r.cap.min(GMAX);
                let tb = l * B;
                out.push(Draft {
                    toks: toks_all[tb + 1..tb + 1 + steps].iter().map(|&x| x as u32).collect(),
                    conf: conf_all[tb..tb + steps].to_vec(),
                });
            }
            return Ok(out);
        }

        let eps = self.cfg.eps;
        let theta = self.cfg.rope_theta as f32;
        let (d, nh, nkv, gqa, inter, n) = (self.hidden, self.heads, self.nkv, self.gqa, self.inter, self.n);
        let kvw = nkv * 128;
        let add_norm_fn = if d == 2304 { "ink6_add_norm" } else { "ink6_add_norm_g" };
        let qk_rope_fn = if nh == 24 { "ink6_qk_rope" } else { "ink6_qk_rope_gqa6" };
        let (dattn_fn, dattn_gx, comb_fn) = if nh == 24 { ("ink6_dattn", 8u32, "ink6_dattn_comb") } else { ("ink6_dattn_gqa6", 16u32, "ink6_dattn_comb_48") };
        let rnn_in_grid = (2 * 256 + 2 * d).div_ceil(256) as u32;
        let rows = nl * B;
        let (emb, embn, head) = g.shared_for_mtp();
        for (l, r) in reqs.iter().enumerate() {
            let w = &mut ws[r.lane];
            let it = if r.t > 0.0 { 1.0 / r.t } else { 0.0 };
            let mut tk = [0i32; B];
            tk[0] = r.anchor as i32;
            k.htod_async(dp(&w.tok), &tk)?;
            let seeds: Vec<u64> = (0..16).map(|j| mix64(r.seed ^ mix64((r.p + j) as u64 ^ 0xd5a7_0000))).collect();
            k.htod_async(dp(&w.seeds), &seeds)?;
            k.htod_async(dp(&w.invt), &[it; 16])?;
            let hl = dp(&b.h) + (l * B * d * 4) as u64;
            k.launch("ink_embed_norm", (1, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&w.tok)).v(emb).v(embn).v(hl).v(d as i32).v(self.target_eps))?;
            k.launch("ink6_block_init", ((B - 1) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&self.mask)).v(hl).v(d as i32))?;
        }
        for (li, ly) in self.layers.iter().enumerate() {
            let delta = if li == 0 { 0u64 } else { dp(&b.ao) };
            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(delta).v(dp(&ly.in_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.qkv, dp(&b.xb), dp(&b.xb), dp(&b.xb), 1 << 30, 1 << 30, dp(&b.y), ly.qkv.n_pad, rows, 0)?;
            for (l, r) in reqs.iter().enumerate() {
                let lane = &lanes[r.lane];
                let (qf, bk, bv) = (dp(&b.qf) + (l * B * nh * 128 * 4) as u64, dp(&b.bk) + (l * B * kvw * 2) as u64, dp(&b.bv) + (l * B * kvw * 2) as u64);
                let lo = if ly.local {
                    r.p.saturating_sub(self.cfg.sliding_window)
                } else {
                    r.p.saturating_sub(lane.cap[li].saturating_sub(B))
                };
                let ntot = r.p - lo + B;
                let per = (ntot.div_ceil(SMAX).max(256)).div_ceil(32) * 32;
                let s = ntot.div_ceil(per);
                let (ks_p, vs_p) = match (&lane.ks, &lane.vs) { (Some(a), Some(b_)) => (dp(&a[li]), dp(&b_[li])), _ => (0, 0) };
                if self.tp_sharded {
                    k.launch("ink6_qk_rope_tp", (B as u32, 1, 1), ((nkv * 32) as u32, 1, 1), 0,
                             KArgs::new().v(dp(&b.y) + (l * B * ly.qkv.n_pad * 4) as u64).v(ly.qkv.n_pad as i32)
                                 .v(nh as i32).v(nkv as i32).v(gqa as i32)
                                 .v(dp(&ly.q_norm)).v(dp(&ly.k_norm)).v(qf).v(bk).v(bv)
                                 .v((r.p as i64 + self.pos_shift) as i32).v(eps).v(theta))?;
                    let gx = (nkv * (gqa / 3)) as u32;
                    k.launch("ink6_dattn_tp", (gx, s as u32, 1), (256, 1, 1), 0,
                             KArgs::new().v(qf).v(dp(&lane.kc[li])).v(dp(&lane.vc[li])).v((lane.cap[li] - 1) as u32).v(bk).v(bv)
                                 .v(nh as i32).v(nkv as i32).v(gqa as i32)
                                 .v(lo as i32).v(r.p as i32).v(per as i32).v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)).v(ks_p).v(vs_p))?;
                    k.launch("ink6_dattn_comb_tp", (nh as u32, B as u32, 1), (128, 1, 1), 0,
                             KArgs::new().v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)).v(nh as i32).v(s as i32)
                                 .v(dp(&b.att) + (l * B * nh * 128 * 2) as u64))?;
                } else {
                    k.launch(qk_rope_fn, (B as u32, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&b.y) + (l * B * ly.qkv.n_pad * 4) as u64).v(ly.qkv.n_pad as i32).v(dp(&ly.q_norm)).v(dp(&ly.k_norm))
                                 .v(qf).v(bk).v(bv).v((r.p as i64 + self.pos_shift) as i32).v(eps).v(theta))?;
                    k.launch(dattn_fn, (dattn_gx, s as u32, 1), (256, 1, 1), 0,
                             KArgs::new().v(qf).v(dp(&lane.kc[li])).v(dp(&lane.vc[li])).v((lane.cap[li] - 1) as u32).v(bk).v(bv)
                                 .v(lo as i32).v(r.p as i32).v(per as i32).v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)).v(ks_p).v(vs_p))?;
                    k.launch(comb_fn, (nh as u32, B as u32, 1), (128, 1, 1), 0,
                             KArgs::new().v(dp(&b.pm)).v(dp(&b.pl)).v(dp(&b.pacc)).v(s as i32).v(dp(&b.att) + (l * B * nh * 128 * 2) as u64))?;
                }
            }
            k.proj8(&ly.o, dp(&b.att), dp(&b.att), dp(&b.att), 1 << 30, 1 << 30, dp(&b.ao), d, rows, 0)?;
            if self.tp_sharded { g.reduce_act(dp(&b.ao), rows * d)?; }
            k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&ly.post_norm)).v(dp(&b.xb)).v(0u64).v(d as i32).v(eps))?;
            k.proj8(&ly.gu, dp(&b.xb), dp(&b.xb), dp(&b.xb), 1 << 30, 1 << 30, dp(&b.y), ly.gu.n_pad, rows, 0)?;
            k.launch("ink6_silu_mul", ((inter.div_ceil(256)) as u32, rows as u32, 1), (256, 1, 1), 0,
                     KArgs::new().v(dp(&b.y)).v(ly.gu.n_pad as i32).v(inter as i32).v(dp(&b.act)))?;
            k.proj8(&ly.down, dp(&b.act), dp(&b.act), dp(&b.act), 1 << 30, 1 << 30, dp(&b.ao), d, rows, 0)?;
            if self.tp_sharded { g.reduce_act(dp(&b.ao), rows * d)?; }
        }
        k.launch(add_norm_fn, (rows as u32, 1, 1), (256, 1, 1), 0,
                 KArgs::new().v(dp(&b.h)).v(dp(&b.ao)).v(dp(&self.norm)).v(dp(&b.finb)).v(dp(&b.fin)).v(d as i32).v(eps))?;
        // FP8 base logits of every block row on THIS rank's 1/W LM head slice (chunked by <= 32 rows for LMAX=16)
        for r0 in (0..rows).step_by(32) {
            let mm = (rows - r0).min(32);
            head::forward_fp8_draft(dev, head, dp(&b.fin) + (r0 * d * 4) as u64, dp(&b.base) + (r0 * n * 4) as u64, n, mm)?;
        }
        let zr = unsafe { cudarc::driver::sys::cuMemsetD16Async(dp(&b.state), 0, LMAX * 256, k.stream.get()) };
        ensure!(zr == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "mtp state zero: {zr:?}");
        // Run all cap Markov steps in ONE unbroken GPU stream burst (zero mid-loop k.sync() / TCP-RTT stalls!).
        // Policy::choose(&d.conf, cap) still decides the exact stopping count c <= cap from conf[0..=j] only.
        let mut steps = vec![0usize; nl];
        let rw = 2 * 256 + 2 * d;
        for j in 0..GMAX {
            let act: Vec<usize> = (0..nl).filter(|&l| j < reqs[l].cap.min(GMAX)).collect();
            if act.is_empty() { break; }
            for (a, &l) in act.iter().enumerate() {
                let r = &reqs[l];
                k.launch("ink6_rnn_in", (rnn_in_grid, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&b.state) + (l * 512) as u64).v(dp(&ws[r.lane].tok)).v(j as i32).v(dp(&self.w1))
                             .v(dp(&b.finb) + ((l * B + j + 1) * d * 2) as u64).v(dp(&lanes[r.lane].frnn)).v(dp(&b.rin) + (a * rw * 2) as u64)
                             .v(256i32).v(d as i32))?;
            }
            // ONE RNN GEMM across all active lanes (reads self.rnn weights once even at c16!)
            k.proj8(&self.rnn, dp(&b.rin), dp(&b.rin), dp(&b.rin), 1 << 30, 1 << 30, dp(&b.ry), self.rnn.n_pad, act.len(), 0)?;
            // Fold + pack in 4-lane chunks (`FoldArgs` / `MtpStepPackArgs` hold 4 lanes); TP does ONE single all_reduce!
            let mut tp_fin_chunks: Vec<(usize, usize, super::super::tp::kern::MtpStepFinArgs)> = Vec::new();
            for (ci, chunk) in act.chunks(4).enumerate() {
                let base_a = ci * 4;
                let mut fa = FoldArgs::default();
                for (sub_a, &l) in chunk.iter().enumerate() {
                    let r = &reqs[l];
                    k.launch("ink6_rnn_gates", (1, 1, 1), (256, 1, 1), 0,
                             KArgs::new().v(dp(&b.ry) + ((base_a + sub_a) * self.rnn.n_pad * 4) as u64).v(dp(&self.rnn_b))
                                 .v(dp(&b.state) + (l * 512) as u64)
                                 .v(dp(&b.latent) + (sub_a * 512) as u64).v(256i32))?;
                    let w = &ws[r.lane];
                    fa.base[sub_a] = dp(&b.base) + ((l * B + j + 1) * n * 4) as u64;
                    fa.out[sub_a] = dp(&w.step) + (j * n * 4) as u64;
                    fa.it[sub_a] = if r.t > 0.0 { 1.0 / r.t } else { 1.0 };
                    fa.pmax[sub_a] = dp(&w.fpm);
                    fa.psum[sub_a] = dp(&w.fps);
                }
                k.launch("ink6_fold4_fp8", (FOLD_G as u32, 1, 1), (256, 1, 1), 0,
                         KArgs::new().v(dp(&self.fold_w8)).v(dp(&self.fold_s)).v(dp(&self.fold_b)).v(dp(&b.latent)).v(fa)
                             .v(chunk.len() as i32).v(n as i32).v(self.cap))?;
                if let Some(tp) = &g.tp {
                    use super::super::tp::kern as tpk;
                    let mut pa = tpk::MtpStepPackArgs::default();
                    let mut oa = tpk::MtpStepFinArgs::default();
                    for (sub_a, &l) in chunk.iter().enumerate() {
                        let w = &ws[reqs[l].lane];
                        let step = dp(&w.step) + (j * n * 4) as u64;
                        k.launch("ink_tp_gumbel_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                                 KArgs::new().v(step).v(n as i32).v(n as i32).v(self.voff as i32)
                                     .v(dp(&w.seeds) + (j * 8) as u64).v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                        pa.fpm[sub_a] = dp(&w.fpm); pa.fps[sub_a] = dp(&w.fps);
                        pa.gpm[sub_a] = dp(&w.gpm); pa.gpi[sub_a] = dp(&w.gpi);
                        oa.lse_q[sub_a] = dp(&w.lse_q) + (j * 4) as u64;
                        oa.conf[sub_a] = dp(&w.conf) + (j * 4) as u64;
                        oa.tok[sub_a] = dp(&w.tok) + ((j + 1) * 4) as u64;
                    }
                    let (rank, world) = (g.rank.rank, g.rank.world);
                    let rec_off = dp(&tp.rec) + (base_a * world * 4 * 4) as u64;
                    tpk::mtp_step_pack(k, pa, chunk.len(), FOLD_G, SMP_G, rec_off, rank, world)?;
                    tp_fin_chunks.push((base_a, chunk.len(), oa));
                } else {
                    for &l in chunk {
                        let w = &ws[reqs[l].lane];
                        let step = dp(&w.step) + (j * n * 4) as u64;
                        k.launch("ink6_lse_fin", (1, 1, 1), (32, 1, 1), 0,
                                 KArgs::new().v(dp(&w.fpm)).v(dp(&w.fps)).v(FOLD_G as i32).v(dp(&w.lse_q) + (j * 4) as u64).v(dp(&w.conf) + (j * 4) as u64))?;
                        k.launch("ink3_gumbel_part", (SMP_G as u32, 1, 1), (256, 1, 1), 0,
                                 KArgs::new().v(step).v(n as i32).v(n as i32).v(dp(&w.seeds) + (j * 8) as u64).v(dp(&w.invt)).v(dp(&w.gpm)).v(dp(&w.gpi)))?;
                        k.launch("ink3_gumbel_pick", (1, 1, 1), (256, 1, 1), 0,
                                 KArgs::new().v(dp(&w.gpm)).v(dp(&w.gpi)).v(SMP_G as i32).v(dp(&w.tok) + ((j + 1) * 4) as u64))?;
                    }
                }
            }
            if let Some(tp) = &g.tp {
                use super::super::tp::kern as tpk;
                let world = g.rank.world;
                tp.x.all_reduce(dev, dp(&tp.rec), act.len() * world * 4)?;
                for (base_a, clen, oa) in tp_fin_chunks {
                    let rec_off = dp(&tp.rec) + (base_a * world * 4 * 4) as u64;
                    tpk::mtp_step_fin(k, rec_off, world, oa, clen)?;
                }
            }
            for &l in &act { steps[l] = j + 1; }
        }
        if let Some(tp) = &g.tp { tp.x.check("after vocab-parallel draft_multi")?; }
        if node_stream.is_some() { return Ok(Vec::new()); }
        k.sync()?;
        let mut out = Vec::with_capacity(nl);
        for (l, r) in reqs.iter().enumerate() {
            let w = &ws[r.lane];
            let mut tok = [0i32; B];
            dev.dtoh_sync_copy_into(&w.tok, &mut tok)?;
            let mut conf = [0f32; B];
            dev.dtoh_sync_copy_into(&w.conf, &mut conf)?;
            out.push(Draft { toks: tok[1..=steps[l]].iter().map(|&x| x as u32).collect(), conf: conf[..steps[l]].to_vec() });
        }
        Ok(out)
    }
}
