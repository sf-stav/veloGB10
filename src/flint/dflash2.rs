//! `flint::dflash2` — SM121a Native `DFlash2DraftModel` (`incoai/Flint-DFlash2`) block-diffusion
//! speculative drafter for `RecursiveSI/flint-v1.1-nvfp4` and lossless `RecursiveSI/flint-v1.1`.
//!
//! Architecture & exact invariants (`src/dflash2/oracle.rs` DECISIONS A–Q):
//!   - 5-layer non-causal (`is_causal = false`) sliding-window (`sliding_window = 2048`) transformer
//!     (`hidden = 2048`, `inter = 6144`, `32Q / 8KV`, `head_dim = 128`, `rope_theta = 10000`, `rms_eps = 1e-6`).
//!   - 5 trunk taps from Flint layers `[5, 15, 26, 36, 46]` (`hidden_states[l + 1]`, `[M, 10240]`) projected
//!     via `hidden_norm(fc(taps))` into per-layer context KV rings (`DF2_RING_CAP = 4096`).
//!   - 2-tap dynamic causal grouped convolution (`conv_group = 16`, `128` groups) applied on BOTH sides
//!     (`prepare` before sublayer, `finish` after `o_proj` / `down_proj` before residual add).
//!   - Borrows raw `embed_tokens` and `lm_head` directly from the target `GpuModel` (zero duplicate vocab tables!).
//!   - Bilinear candidate selector (`selector_rank = 256`, `selector_top_k = 16`):
//!     `a[r] = pred_cb[prev, r] * hp[p, r]`; `score[k] = unary[p, k] + sum_r a[r] * succ_cb[cand[p, k], r]`.
//!   - **100% single-CUDA-Graph draft round on `TP = 1` across BOTH `temperature == 0` AND `temperature > 0`**,
//!     emitting both drafted tokens `d_0..d_{L-1}` and exact normalized 16-entry proposal probabilities `q_r(v)`
//!     for lossless Real-Q Leviathan rejection sampling (`u_acc * q(d_r) < p(d_r)` + exact `(p - q)_+` residual)!

use crate::dflash2::geom::{geom_from_config_json, Geom};
use crate::dflash2::oracle::{
    ConvWeights as OracleConvWeights, Dflash2Config as OracleCfg, Dflash2Oracle,
    Dflash2Weights as OracleWeights, LayerWeights as OracleLayerWeights,
};
use crate::flint::gpu::weights::{
    upload_bf_linear, upload_bf_swiglu, LinearWeight, StockWeightMode, SwigluPairWeight,
};
use crate::flint::gpu::{dp, FlintKernels, KArgs};
use crate::flint::model::{GpuModel, Work, MAX_CHUNK};
use crate::fp4l::pack::{Dt, StDir, TRef};
use crate::io::ShardReader;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Power-of-two context KV ring capacity (`4096 = 2 * sliding_window(2048)`), giving a full 2048-token
/// rollback margin for `PrefixCache` partial hits while costing only `80 MiB` per lane across 5 layers.
pub const DF2_RING_CAP: usize = 4096;
pub const DF2_MAX_SPLITS: usize = 4;
const DF2_GRAPH_CAP: usize = 32;

pub struct Df2LayerWeights {
    pub in_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub qkv: LinearWeight,
    pub kv_ctx: LinearWeight,
    pub o_proj: LinearWeight,
    pub gu: SwigluPairWeight,
    pub down: LinearWeight,
    pub attn_kp: LinearWeight,
    pub attn_base: CudaSlice<f32>,
    pub mlp_kp: LinearWeight,
    pub mlp_base: CudaSlice<f32>,
}

impl Df2LayerWeights {
    pub fn device_bytes(&self) -> u64 {
        (self.in_norm.len() * 2
            + self.post_norm.len() * 2
            + self.q_norm.len() * 2
            + self.k_norm.len() * 2
            + self.attn_base.len() * 4
            + self.mlp_base.len() * 4) as u64
            + self.qkv.device_bytes()
            + self.kv_ctx.device_bytes()
            + self.o_proj.device_bytes()
            + self.gu.device_bytes()
            + self.down.device_bytes()
            + self.attn_kp.device_bytes()
            + self.mlp_kp.device_bytes()
    }
}

struct Df2GraphExec {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    last_used: u64,
}
unsafe impl Send for Df2GraphExec {}
unsafe impl Sync for Df2GraphExec {}

impl Drop for Df2GraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Df2GraphKey {
    lane_kc0: u64,
    n_splits: i32,
}

struct Df2GraphCache {
    map: HashMap<Df2GraphKey, Df2GraphExec>,
    tick: u64,
}

impl Df2GraphCache {
    fn new() -> Self {
        Self { map: HashMap::new(), tick: 0 }
    }
    fn get(&mut self, key: &Df2GraphKey) -> Option<sys::CUgraphExec> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(key).map(|g| {
            g.last_used = t;
            g.exec
        })
    }
    fn insert(&mut self, key: Df2GraphKey, mut g: Df2GraphExec) {
        if self.map.len() >= DF2_GRAPH_CAP && !self.map.contains_key(&key) {
            if let Some(victim) = self.map.iter().min_by_key(|(_, v)| v.last_used).map(|(k, _)| *k) {
                self.map.remove(&victim);
            }
        }
        self.tick += 1;
        g.last_used = self.tick;
        self.map.insert(key, g);
    }
}

pub struct FlintDFlash2 {
    pub dev: Arc<CudaDevice>,
    pub geom: Geom,
    pub block: usize,
    pub weight_mode: StockWeightMode,
    pub fc: LinearWeight,
    pub hidden_norm: CudaSlice<u16>,
    pub norm: CudaSlice<u16>,
    pub hp: LinearWeight,
    pub pred_cb: CudaSlice<u16>,
    pub succ_cb: CudaSlice<u16>,
    pub layers: Vec<Df2LayerWeights>,
    pub inv_freq: CudaSlice<f32>,
    pub device_bytes: u64,
    graphs: Mutex<Df2GraphCache>,
}

pub struct Df2Lane {
    pub pos: usize,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
}

pub struct Df2Snap {
    pub pos: usize,
    pub ring_cap: usize,
    pub sliding_window: usize,
    pub nkv: usize,
    pub kc: Vec<CudaSlice<u16>>,
    pub vc: Vec<CudaSlice<u16>>,
}

impl Df2Snap {
    pub fn bytes(&self) -> u64 {
        let per_layer: u64 = self.kc.iter().map(|s| (s.len() * 2) as u64).sum::<u64>()
            + self.vc.iter().map(|s| (s.len() * 2) as u64).sum::<u64>();
        per_layer
    }
}

pub struct Df2Work {
    pub ctx_fc: CudaSlice<u16>,
    pub ctx_th: CudaSlice<u16>,
    pub ctx_kv: CudaSlice<u16>,
    pub d_blk_ids: CudaSlice<u32>,
    pub d_meta: CudaSlice<u32>,
    pub h: CudaSlice<u16>,
    pub x_bf16: CudaSlice<u16>,
    pub conv_bf16: CudaSlice<u16>,
    pub sub_bf16: CudaSlice<u16>,
    pub delta_f32: CudaSlice<f32>,
    pub dyn_attn: CudaSlice<f32>,
    pub dyn_mlp: CudaSlice<f32>,
    pub qkv_bf16: CudaSlice<u16>,
    pub q_bf16: CudaSlice<u16>,
    pub bk_bf16: CudaSlice<u16>,
    pub bv_bf16: CudaSlice<u16>,
    pub attn_bf16: CudaSlice<u16>,
    pub part_o: CudaSlice<f32>,
    pub part_lse: CudaSlice<f32>,
    pub din_bf16: CudaSlice<u16>,
    pub logits: CudaSlice<f32>,
    pub hp_out: CudaSlice<f32>,
    pub top_vals: CudaSlice<f32>,
    pub top_ids: CudaSlice<i32>,
    pub out_toks: CudaSlice<u32>,
    pub out_cands: CudaSlice<u32>,
    pub out_q: CudaSlice<f32>,
}

pub struct Df2Draft {
    pub toks: Vec<u32>,
    pub q_cands: Vec<Vec<(u32, f32)>>,
    pub captured_graph: bool,
}

struct DraftSt {
    st: StDir,
}

impl DraftSt {
    fn open(dir: &Path) -> Result<Self> {
        let st = StDir::open(dir).with_context(|| format!("open dflash2 safetensors in {}", dir.display()))?;
        let _: &ShardReader = &st.reader;
        Ok(Self { st })
    }

    fn resolve<'a>(&'a self, name: &str) -> Result<(&'a str, &'a TRef)> {
        for cand in [
            name.to_string(),
            format!("candidate_selector.{name}"),
            format!("model.{name}"),
            format!("model.candidate_selector.{name}"),
        ] {
            if let Some((k, r)) = self.st.t.get_key_value(&cand) {
                return Ok((k.as_str(), r));
            }
        }
        bail!("dflash2 tensor `{name}` missing")
    }

    fn read_bf16(&self, name: &str, exp_shape: &[usize]) -> Result<Vec<u16>> {
        let (k, r) = self.resolve(name)?;
        ensure!(r.shape.as_slice() == exp_shape, "dflash2 `{name}` shape {:?} != expected {exp_shape:?}", r.shape);
        match r.dtype {
            Dt::Bf16 => self.st.read_u16(k),
            Dt::F32 => Ok(self
                .st
                .plain_f32(k)?
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_bits())
                .collect()),
            other => bail!("dflash2 `{name}` unsupported dtype {other:?}"),
        }
    }

    fn read_f32(&self, name: &str, exp_shape: &[usize]) -> Result<Vec<f32>> {
        let (k, r) = self.resolve(name)?;
        ensure!(r.shape.as_slice() == exp_shape, "dflash2 `{name}` shape {:?} != expected {exp_shape:?}", r.shape);
        self.st.plain_f32(k)
    }
}

#[inline]
fn df2_splits(pos: usize) -> i32 {
    if pos < 512 { 1 } else { DF2_MAX_SPLITS as i32 }
}

impl FlintDFlash2 {
    pub fn is_dflash2_dir(dir: &Path) -> bool {
        let Ok(txt) = std::fs::read_to_string(dir.join("config.json")) else { return false };
        geom_from_config_json(&txt).is_ok()
    }

    pub fn load(draft_dir: &Path, g: &GpuModel, weight_mode: StockWeightMode) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let cfg_txt = std::fs::read_to_string(draft_dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", draft_dir.display()))?;
        let geom = geom_from_config_json(&cfg_txt)?;
        ensure!(
            geom.trunk_compatible(g.cfg.hidden_size, g.cfg.vocab_size, g.cfg.num_hidden_layers),
            "Flint-DFlash2 incompatible with trunk: draft(hidden={}, vocab={}, target_layers={}, taps={:?}) vs trunk(hidden={}, vocab={}, layers={})",
            geom.hidden,
            geom.vocab,
            geom.num_target_layers,
            geom.tap_layers,
            g.cfg.hidden_size,
            g.cfg.vocab_size,
            g.cfg.num_hidden_layers,
        );
        ensure!(geom.head_dim == 128, "Flint-DFlash2 requires head_dim == 128 (got {})", geom.head_dim);
        ensure!(geom.conv_kernel == 2, "Flint-DFlash2 requires conv_kernel == 2 (got {})", geom.conv_kernel);
        ensure!(geom.selector_top_k == 16, "Flint-DFlash2 requires selector_top_k == 16 (got {})", geom.selector_top_k);
        ensure!(
            DF2_RING_CAP.is_power_of_two() && DF2_RING_CAP >= geom.sliding_window,
            "DF2_RING_CAP ({DF2_RING_CAP}) must be power-of-two >= sliding_window ({})",
            geom.sliding_window
        );

        let block = geom.block_size.clamp(2, crate::flint::model::MAX_VERIFY);
        let d = geom.hidden;
        let nh = geom.num_heads;
        let nkv = geom.num_kv_heads;
        let hd = geom.head_dim;
        let inter = geom.inter;
        let ng = geom.conv_groups();
        let tap_dim = geom.tap_concat_dim();
        let rank = geom.selector_rank;
        let vocab = geom.vocab;
        let dev = &g.dev;

        let st = DraftSt::open(draft_dir)?;
        let fc_bits = st.read_bf16("fc.weight", &[d, tap_dim])?;
        let fc = upload_bf_linear(dev, &fc_bits, d, tap_dim, weight_mode)?;
        let hidden_norm = dev.htod_sync_copy(&st.read_bf16("hidden_norm.weight", &[d])?)?;
        let norm = dev.htod_sync_copy(&st.read_bf16("norm.weight", &[d])?)?;
        let hp_bits = st.read_bf16("candidate_selector.hidden_projection.weight", &[rank, d])?;
        let hp = upload_bf_linear(dev, &hp_bits, rank, d, weight_mode)?;
        let pred_cb = dev.htod_sync_copy(&st.read_bf16("candidate_selector.predecessor_codebook", &[vocab, rank])?)?;
        let succ_cb = dev.htod_sync_copy(&st.read_bf16("candidate_selector.successor_codebook", &[vocab, rank])?)?;

        let mut layers = Vec::with_capacity(geom.n_layers);
        for li in 0..geom.n_layers {
            let p = format!("layers.{li}");
            let in_norm = dev.htod_sync_copy(&st.read_bf16(&format!("{p}.input_layernorm.weight"), &[d])?)?;
            let post_norm = dev.htod_sync_copy(&st.read_bf16(&format!("{p}.post_attention_layernorm.weight"), &[d])?)?;
            let q_norm = dev.htod_sync_copy(&st.read_bf16(&format!("{p}.self_attn.q_norm.weight"), &[hd])?)?;
            let k_norm = dev.htod_sync_copy(&st.read_bf16(&format!("{p}.self_attn.k_norm.weight"), &[hd])?)?;

            let q_bits = st.read_bf16(&format!("{p}.self_attn.q_proj.weight"), &[nh * hd, d])?;
            let k_bits = st.read_bf16(&format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, d])?;
            let v_bits = st.read_bf16(&format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, d])?;

            let mut kv_bits = Vec::with_capacity(2 * nkv * hd * d);
            kv_bits.extend_from_slice(&k_bits);
            kv_bits.extend_from_slice(&v_bits);
            let kv_ctx = upload_bf_linear(dev, &kv_bits, 2 * nkv * hd, d, weight_mode)?;

            let mut qkv_bits = Vec::with_capacity((nh + 2 * nkv) * hd * d);
            qkv_bits.extend_from_slice(&q_bits);
            qkv_bits.extend_from_slice(&kv_bits);
            let qkv = upload_bf_linear(dev, &qkv_bits, (nh + 2 * nkv) * hd, d, weight_mode)?;

            let o_bits = st.read_bf16(&format!("{p}.self_attn.o_proj.weight"), &[d, nh * hd])?;
            let o_proj = upload_bf_linear(dev, &o_bits, d, nh * hd, weight_mode)?;

            let gate_bits = st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &[inter, d])?;
            let up_bits = st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &[inter, d])?;
            let gu = upload_bf_swiglu(dev, &gate_bits, &up_bits, inter, d, weight_mode)?;

            let down_bits = st.read_bf16(&format!("{p}.mlp.down_proj.weight"), &[d, inter])?;
            let down = upload_bf_linear(dev, &down_bits, d, inter, weight_mode)?;

            let akp_bits = st.read_bf16(&format!("{p}.attention_conv.kernel_projection.weight"), &[4 * ng, d])?;
            let attn_kp = upload_bf_linear(dev, &akp_bits, 4 * ng, d, weight_mode)?;
            let attn_base = dev.htod_sync_copy(&st.read_f32(&format!("{p}.attention_conv.base_kernel"), &[2, 2, d])?)?;

            let mkp_bits = st.read_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"), &[4 * ng, d])?;
            let mlp_kp = upload_bf_linear(dev, &mkp_bits, 4 * ng, d, weight_mode)?;
            let mlp_base = dev.htod_sync_copy(&st.read_f32(&format!("{p}.mlp_conv.base_kernel"), &[2, 2, d])?)?;

            layers.push(Df2LayerWeights {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv,
                kv_ctx,
                o_proj,
                gu,
                down,
                attn_kp,
                attn_base,
                mlp_kp,
                mlp_base,
            });
        }

        let inv_f: Vec<f32> = (0..(hd / 2))
            .map(|i| 1.0f32 / geom.rope_theta.powf((2 * i) as f32 / (hd as f32)))
            .collect();
        let inv_freq = dev.htod_sync_copy(&inv_f)?;

        let mut device_bytes = fc.device_bytes()
            + hp.device_bytes()
            + ((hidden_norm.len() + norm.len() + pred_cb.len() + succ_cb.len()) * 2) as u64
            + (inv_freq.len() * 4) as u64;
        for lw in &layers {
            device_bytes += lw.device_bytes();
        }
        dev.synchronize()?;
        crate::boot_report::notice(&format!(
            "flint-dflash2: loaded {} ({}L, block={}, taps={:?}, weights={}, {:.1} MiB GPU in {:.2}s)",
            draft_dir.display(),
            geom.n_layers,
            block,
            geom.tap_layers,
            weight_mode.label(),
            device_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        ));

        Ok(Self {
            dev: dev.clone(),
            geom,
            block,
            weight_mode,
            fc,
            hidden_norm,
            norm,
            hp,
            pred_cb,
            succ_cb,
            layers,
            inv_freq,
            device_bytes,
            graphs: Mutex::new(Df2GraphCache::new()),
        })
    }

    /// Load the real checkpoint into the golden CPU `Dflash2Oracle` (`src/dflash2/oracle.rs`) for `--probe-flint-dflash2`.
    pub fn load_oracle(draft_dir: &Path) -> Result<(Geom, Dflash2Oracle)> {
        let cfg_txt = std::fs::read_to_string(draft_dir.join("config.json"))?;
        let geom = geom_from_config_json(&cfg_txt)?;
        let d = geom.hidden;
        let nh = geom.num_heads;
        let nkv = geom.num_kv_heads;
        let hd = geom.head_dim;
        let inter = geom.inter;
        let ng = geom.conv_groups();
        let tap_dim = geom.tap_concat_dim();
        let rank = geom.selector_rank;
        let vocab = geom.vocab;

        let st = DraftSt::open(draft_dir)?;
        let mut layers = Vec::with_capacity(geom.n_layers);
        for li in 0..geom.n_layers {
            let p = format!("layers.{li}");
            layers.push(OracleLayerWeights {
                q_proj: st.read_f32(&format!("{p}.self_attn.q_proj.weight"), &[nh * hd, d])?,
                k_proj: st.read_f32(&format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, d])?,
                v_proj: st.read_f32(&format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, d])?,
                o_proj: st.read_f32(&format!("{p}.self_attn.o_proj.weight"), &[d, nh * hd])?,
                q_norm: st.read_f32(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
                k_norm: st.read_f32(&format!("{p}.self_attn.k_norm.weight"), &[hd])?,
                input_ln: st.read_f32(&format!("{p}.input_layernorm.weight"), &[d])?,
                post_ln: st.read_f32(&format!("{p}.post_attention_layernorm.weight"), &[d])?,
                gate_proj: st.read_f32(&format!("{p}.mlp.gate_proj.weight"), &[inter, d])?,
                up_proj: st.read_f32(&format!("{p}.mlp.up_proj.weight"), &[inter, d])?,
                down_proj: st.read_f32(&format!("{p}.mlp.down_proj.weight"), &[d, inter])?,
                attention_conv: OracleConvWeights {
                    base_kernel: st.read_f32(&format!("{p}.attention_conv.base_kernel"), &[2, 2, d])?,
                    kernel_projection: st.read_f32(&format!("{p}.attention_conv.kernel_projection.weight"), &[4 * ng, d])?,
                },
                mlp_conv: OracleConvWeights {
                    base_kernel: st.read_f32(&format!("{p}.mlp_conv.base_kernel"), &[2, 2, d])?,
                    kernel_projection: st.read_f32(&format!("{p}.mlp_conv.kernel_projection.weight"), &[4 * ng, d])?,
                },
            });
        }
        let weights = OracleWeights {
            layers,
            fc: st.read_f32("fc.weight", &[d, tap_dim])?,
            hidden_norm: st.read_f32("hidden_norm.weight", &[d])?,
            norm: st.read_f32("norm.weight", &[d])?,
            hidden_projection: st.read_f32("candidate_selector.hidden_projection.weight", &[rank, d])?,
            predecessor_codebook: st.read_f32("candidate_selector.predecessor_codebook", &[vocab, rank])?,
            successor_codebook: st.read_f32("candidate_selector.successor_codebook", &[vocab, rank])?,
            dwarp: None,
        };
        let ocfg = OracleCfg {
            hidden: d,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            inter,
            vocab,
            n_layers: geom.n_layers,
            block: geom.block_size,
            mask_token_id: geom.mask_token_id,
            rope_theta: geom.rope_theta,
            rms_eps: geom.rms_eps,
            sliding_window: geom.sliding_window,
            is_causal: geom.is_causal,
            conv_kernel: geom.conv_kernel,
            conv_group: geom.conv_group,
            selector_rank: rank,
            selector_top_k: geom.selector_top_k,
            n_taps: geom.n_taps(),
        };
        let oracle = Dflash2Oracle::from_weights(ocfg, weights)?;
        Ok((geom, oracle))
    }

    pub fn new_work(&self, g: &GpuModel) -> Result<Df2Work> {
        let d = self.geom.hidden;
        let nh = self.geom.num_heads;
        let nkv = self.geom.num_kv_heads;
        let hd = self.geom.head_dim;
        let inter = self.geom.inter;
        let ng = self.geom.conv_groups();
        let b = self.block;
        let max_l = b - 1;
        let vn = g.rank.vn.max(128);
        let rank = self.geom.selector_rank;

        let dfw = Df2Work {
            ctx_fc: self.dev.alloc_zeros::<u16>(MAX_CHUNK * d)?,
            ctx_th: self.dev.alloc_zeros::<u16>(MAX_CHUNK * d)?,
            ctx_kv: self.dev.alloc_zeros::<u16>(MAX_CHUNK * 2 * nkv * hd)?,
            d_blk_ids: self.dev.alloc_zeros::<u32>(b)?,
            d_meta: self.dev.alloc_zeros::<u32>(8)?,
            h: self.dev.alloc_zeros::<u16>(b * d)?,
            x_bf16: self.dev.alloc_zeros::<u16>(b * d)?,
            conv_bf16: self.dev.alloc_zeros::<u16>(b * d)?,
            sub_bf16: self.dev.alloc_zeros::<u16>(b * d)?,
            delta_f32: self.dev.alloc_zeros::<f32>(b * d)?,
            dyn_attn: self.dev.alloc_zeros::<f32>(b * 4 * ng)?,
            dyn_mlp: self.dev.alloc_zeros::<f32>(b * 4 * ng)?,
            qkv_bf16: self.dev.alloc_zeros::<u16>(b * (nh + 2 * nkv) * hd)?,
            q_bf16: self.dev.alloc_zeros::<u16>(b * nh * hd)?,
            bk_bf16: self.dev.alloc_zeros::<u16>(b * nkv * hd)?,
            bv_bf16: self.dev.alloc_zeros::<u16>(b * nkv * hd)?,
            attn_bf16: self.dev.alloc_zeros::<u16>(b * nh * hd)?,
            part_o: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * b * nh * hd)?,
            part_lse: self.dev.alloc_zeros::<f32>(DF2_MAX_SPLITS * b * nh * 2)?,
            din_bf16: self.dev.alloc_zeros::<u16>(b * inter)?,
            logits: self.dev.alloc_zeros::<f32>(max_l * vn)?,
            hp_out: self.dev.alloc_zeros::<f32>(max_l * rank)?,
            top_vals: self.dev.alloc_zeros::<f32>(max_l * 64)?,
            top_ids: self.dev.alloc_zeros::<i32>(max_l * 64)?,
            out_toks: self.dev.alloc_zeros::<u32>(max_l)?,
            out_cands: self.dev.alloc_zeros::<u32>(max_l * 16)?,
            out_q: self.dev.alloc_zeros::<f32>(max_l * 16)?,
        };
        self.dev.synchronize()?;
        Ok(dfw)
    }

    pub fn new_lane(&self) -> Result<Df2Lane> {
        let elems = DF2_RING_CAP * self.geom.num_kv_heads * self.geom.head_dim;
        let mut kc = Vec::with_capacity(self.geom.n_layers);
        let mut vc = Vec::with_capacity(self.geom.n_layers);
        for _ in 0..self.geom.n_layers {
            kc.push(self.dev.alloc_zeros::<u16>(elems)?);
            vc.push(self.dev.alloc_zeros::<u16>(elems)?);
        }
        Ok(Df2Lane { pos: 0, kc, vc })
    }

    pub fn new_lanes(&self, n_lanes: usize) -> Result<Vec<Df2Lane>> {
        let mut out = Vec::with_capacity(n_lanes.max(1));
        for _ in 0..n_lanes.max(1) {
            out.push(self.new_lane()?);
        }
        self.dev.synchronize()?;
        Ok(out)
    }

    pub fn new_snap(&self) -> Result<Df2Snap> {
        let elems = DF2_RING_CAP * self.geom.num_kv_heads * self.geom.head_dim;
        let mut kc = Vec::with_capacity(self.geom.n_layers);
        let mut vc = Vec::with_capacity(self.geom.n_layers);
        for _ in 0..self.geom.n_layers {
            kc.push(self.dev.alloc_zeros::<u16>(elems)?);
            vc.push(self.dev.alloc_zeros::<u16>(elems)?);
        }
        self.dev.synchronize()?;
        Ok(Df2Snap {
            pos: 0,
            ring_cap: DF2_RING_CAP,
            sliding_window: self.geom.sliding_window,
            nkv: self.geom.num_kv_heads,
            kc,
            vc,
        })
    }

    pub fn snap_save(&self, lane: &Df2Lane, snap: &mut Df2Snap) -> Result<()> {
        let k = FlintKernels::global(&self.dev)?;
        let slots = lane.pos.min(DF2_RING_CAP);
        let bytes = slots * self.geom.num_kv_heads * self.geom.head_dim * 2;
        if bytes > 0 {
            for li in 0..self.geom.n_layers {
                k.dtod_async(dp(&snap.kc[li]), dp(&lane.kc[li]), bytes)?;
                k.dtod_async(dp(&snap.vc[li]), dp(&lane.vc[li]), bytes)?;
            }
        }
        snap.pos = lane.pos;
        Ok(())
    }

    pub fn snap_restore(&self, lane: &mut Df2Lane, snap: &Df2Snap, pos: usize) -> Result<()> {
        let k = FlintKernels::global(&self.dev)?;
        let slots = snap.pos.min(DF2_RING_CAP);
        let bytes = slots * self.geom.num_kv_heads * self.geom.head_dim * 2;
        if bytes > 0 {
            for li in 0..self.geom.n_layers {
                k.dtod_async(dp(&lane.kc[li]), dp(&snap.kc[li]), bytes)?;
                k.dtod_async(dp(&lane.vc[li]), dp(&snap.vc[li]), bytes)?;
            }
        }
        lane.pos = pos;
        Ok(())
    }

    pub fn commit_ctx_from_ptr(
        &self,
        dfw: &mut Df2Work,
        lane: &mut Df2Lane,
        taps_ptr: u64,
        rows: usize,
        p0: usize,
    ) -> Result<()> {
        if rows == 0 {
            lane.pos = p0;
            return Ok(());
        }
        ensure!(rows <= MAX_CHUNK, "df2 commit_ctx rows={rows} > {MAX_CHUNK}");
        let k = FlintKernels::global(&self.dev)?;
        let d = self.geom.hidden;
        let nkv = self.geom.num_kv_heads;
        let eps = self.geom.rms_eps;

        k.linear_gemm(&self.fc, taps_ptr, 0, dp(&dfw.ctx_fc), 0, rows, 0)?;
        k.launch(
            "flint_rmsnorm",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.ctx_fc))
                .v(dp(&self.hidden_norm))
                .v(dp(&dfw.ctx_th))
                .v(0u64)
                .v(rows as i32)
                .v(d as i32)
                .v(eps),
        )?;

        for (li, lw) in self.layers.iter().enumerate() {
            k.linear_gemm(&lw.kv_ctx, dp(&dfw.ctx_th), 0, dp(&dfw.ctx_kv), 0, rows, 0)?;
            k.launch(
                "flint_df2_ctx_kv_write",
                ((2 * nkv) as u32, rows as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.ctx_kv))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&lane.kc[li]))
                    .v(dp(&lane.vc[li]))
                    .v(rows as i32)
                    .v(nkv as i32)
                    .v(DF2_RING_CAP as i32)
                    .v(p0 as i32)
                    .v(eps),
            )?;
        }
        lane.pos = p0 + rows;
        Ok(())
    }

    pub fn commit_ctx(
        &self,
        ws: &Work,
        dfw: &mut Df2Work,
        lane: &mut Df2Lane,
        rows: usize,
        p0: usize,
    ) -> Result<()> {
        self.commit_ctx_from_ptr(dfw, lane, dp(&ws.df2_taps), rows, p0)
    }

    pub fn launch_backbone_ops(
        &self,
        k: &FlintKernels,
        g: &GpuModel,
        dfw: &Df2Work,
        lane: &Df2Lane,
        n_splits: i32,
    ) -> Result<()> {
        let b = self.block;
        let max_l = b - 1;
        let d = self.geom.hidden;
        let nh = self.geom.num_heads;
        let nkv = self.geom.num_kv_heads;
        let hd = self.geom.head_dim;
        let gs = self.geom.conv_group as i32;
        let eps = self.geom.rms_eps;
        let sw = self.geom.sliding_window as i32;
        let is_causal = i32::from(self.geom.is_causal);
        let scale = 1.0f32 / (hd as f32).sqrt();

        k.launch(
            "flint_embed_gather",
            ((d as u32).div_ceil(256), b as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&g.w.embed))
                .v(dp(&dfw.d_blk_ids))
                .v(dp(&dfw.h))
                .v(b as i32)
                .v(d as i32),
        )?;

        let nl = self.layers.len();
        for (li, lw) in self.layers.iter().enumerate() {
            if li == 0 {
                k.launch(
                    "flint_rmsnorm",
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.h))
                        .v(dp(&lw.in_norm))
                        .v(dp(&dfw.x_bf16))
                        .v(0u64)
                        .v(b as i32)
                        .v(d as i32)
                        .v(eps),
                )?;
            }

            k.linear_gemm(&lw.attn_kp, dp(&dfw.x_bf16), 0, 0, dp(&dfw.dyn_attn), b, 1)?;
            k.launch(
                "flint_df2_conv2",
                ((d as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.x_bf16))
                    .v(dp(&lw.attn_base))
                    .v(dp(&dfw.dyn_attn))
                    .v(dp(&dfw.conv_bf16))
                    .v(0u64)
                    .v(b as i32)
                    .v(d as i32)
                    .v(gs)
                    .v(0i32),
            )?;

            k.linear_gemm(&lw.qkv, dp(&dfw.conv_bf16), 0, dp(&dfw.qkv_bf16), 0, b, 0)?;
            k.launch(
                "flint_df2_qk_rope",
                ((nh + 2 * nkv) as u32, b as u32, 1),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.qkv_bf16))
                    .v(dp(&lw.q_norm))
                    .v(dp(&lw.k_norm))
                    .v(dp(&self.inv_freq))
                    .v(dp(&dfw.d_meta))
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(b as i32)
                    .v(nh as i32)
                    .v(nkv as i32)
                    .v(eps),
            )?;

            k.launch(
                "flint_df2_attn_ring",
                (nh as u32, b as u32, n_splits as u32),
                (32, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.q_bf16))
                    .v(dp(&lane.kc[li]))
                    .v(dp(&lane.vc[li]))
                    .v(dp(&dfw.bk_bf16))
                    .v(dp(&dfw.bv_bf16))
                    .v(dp(&dfw.d_meta))
                    .v(dp(&dfw.part_o))
                    .v(dp(&dfw.part_lse))
                    .v(dp(&dfw.attn_bf16))
                    .v(b as i32)
                    .v(nh as i32)
                    .v(nkv as i32)
                    .v(DF2_RING_CAP as i32)
                    .v(sw)
                    .v(is_causal)
                    .v(n_splits)
                    .v(scale),
            )?;
            if n_splits > 1 {
                k.launch(
                    "flint_attn_dec_combine",
                    (nh as u32, b as u32, 1),
                    (32, 1, 1),
                    0,
                    KArgs::new()
                        .v(dp(&dfw.part_o))
                        .v(dp(&dfw.part_lse))
                        .v(dp(&dfw.attn_bf16))
                        .v(0u64)
                        .v(b as i32)
                        .v(nh as i32)
                        .v(n_splits),
                )?;
            }

            k.linear_gemm(&lw.o_proj, dp(&dfw.attn_bf16), 0, dp(&dfw.sub_bf16), 0, b, 0)?;
            k.launch(
                "flint_df2_conv2",
                ((d as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.sub_bf16))
                    .v(dp(&lw.attn_base))
                    .v(dp(&dfw.dyn_attn))
                    .v(0u64)
                    .v(dp(&dfw.delta_f32))
                    .v(b as i32)
                    .v(d as i32)
                    .v(gs)
                    .v(1i32),
            )?;
            k.launch(
                "flint_res_add_rmsnorm",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.h))
                    .v(dp(&dfw.delta_f32))
                    .v(dp(&lw.post_norm))
                    .v(dp(&dfw.x_bf16))
                    .v(0u64)
                    .v(b as i32)
                    .v(d as i32)
                    .v(eps),
            )?;

            k.linear_gemm(&lw.mlp_kp, dp(&dfw.x_bf16), 0, 0, dp(&dfw.dyn_mlp), b, 1)?;
            k.launch(
                "flint_df2_conv2",
                ((d as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.x_bf16))
                    .v(dp(&lw.mlp_base))
                    .v(dp(&dfw.dyn_mlp))
                    .v(dp(&dfw.conv_bf16))
                    .v(0u64)
                    .v(b as i32)
                    .v(d as i32)
                    .v(gs)
                    .v(0i32),
            )?;
            k.swiglu_pair(&lw.gu, dp(&dfw.conv_bf16), 0, dp(&dfw.din_bf16), 0, b)?;
            k.linear_gemm(&lw.down, dp(&dfw.din_bf16), 0, dp(&dfw.sub_bf16), 0, b, 0)?;
            k.launch(
                "flint_df2_conv2",
                ((d as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.sub_bf16))
                    .v(dp(&lw.mlp_base))
                    .v(dp(&dfw.dyn_mlp))
                    .v(0u64)
                    .v(dp(&dfw.delta_f32))
                    .v(b as i32)
                    .v(d as i32)
                    .v(gs)
                    .v(1i32),
            )?;
            let next_norm = if li + 1 < nl { dp(&self.layers[li + 1].in_norm) } else { dp(&self.norm) };
            k.launch(
                "flint_res_add_rmsnorm",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.h))
                    .v(dp(&dfw.delta_f32))
                    .v(next_norm)
                    .v(dp(&dfw.x_bf16))
                    .v(0u64)
                    .v(b as i32)
                    .v(d as i32)
                    .v(eps),
            )?;
        }

        let x_mask_ptr = dp(&dfw.x_bf16) + (d * 2) as u64;
        k.linear_gemm(&self.hp, x_mask_ptr, 0, 0, dp(&dfw.hp_out), max_l, 1)?;
        Ok(())
    }

    fn launch_solo_round_ops(
        &self,
        k: &FlintKernels,
        g: &GpuModel,
        dfw: &Df2Work,
        lane: &Df2Lane,
        n_splits: i32,
    ) -> Result<()> {
        let b = self.block;
        let max_l = b - 1;
        let d = self.geom.hidden;
        let vocab = self.geom.vocab;
        let rank = self.geom.selector_rank;
        let top_k = self.geom.selector_top_k;

        self.launch_backbone_ops(k, g, dfw, lane, n_splits)?;

        let x_mask_ptr = dp(&dfw.x_bf16) + (d * 2) as u64;
        k.linear_gemm(&g.w.lm_head, x_mask_ptr, 0, 0, dp(&dfw.logits), max_l, 1)?;

        k.launch(
            "flint_extract_row_top64",
            (max_l as u32, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.logits))
                .v(0u64)
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.top_ids))
                .v(0u64)
                .v(max_l as i32)
                .v(0i32)
                .v(vocab as i32)
                .v(top_k as i32),
        )?;
        k.launch(
            "flint_df2_sel_walk",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&dfw.top_ids))
                .v(dp(&dfw.top_vals))
                .v(dp(&dfw.hp_out))
                .v(dp(&self.pred_cb))
                .v(dp(&self.succ_cb))
                .v(dp(&dfw.d_blk_ids))
                .v(dp(&dfw.d_meta))
                .v(dp(&dfw.out_toks))
                .v(dp(&dfw.out_cands))
                .v(dp(&dfw.out_q))
                .v(max_l as i32)
                .v(rank as i32)
                .v(64i32)
                .v(vocab as i32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        g: &GpuModel,
        ws: &Work,
        dfw: &mut Df2Work,
        lane: &Df2Lane,
        anchor: u32,
        p0: usize,
        cap: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<Df2Draft> {
        let max_l = self.block - 1;
        let l_steps = cap.clamp(1, max_l);
        let k = FlintKernels::global(&self.dev)?;

        let mut blk_ids = vec![self.geom.mask_token_id; self.block];
        blk_ids[0] = anchor;
        let meta: [u32; 6] = [
            p0 as u32,
            l_steps as u32,
            temperature.to_bits(),
            seed as u32,
            (seed >> 32) as u32,
            top_p.to_bits(),
        ];
        k.htod_async(&blk_ids, dp(&dfw.d_blk_ids))?;
        k.htod_async(&meta, dp(&dfw.d_meta))?;

        let ns = df2_splits(p0);
        let mut captured_graph = false;

        if g.tp.is_none() {
            let gkey = Df2GraphKey { lane_kc0: dp(&lane.kc[0]), n_splits: ns };
            let cached = if g.graphs_enabled { self.graphs.lock().unwrap().get(&gkey) } else { None };
            if let Some(exec) = cached {
                k.bind_ctx()?;
                let r = unsafe { sys::cuGraphLaunch(exec, k.stream.get()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "df2 cuGraphLaunch: {r:?}");
            } else if g.graphs_enabled {
                k.sync()?;
                k.bind_ctx()?;
                let st = k.stream.get();
                let r_beg = unsafe {
                    sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                };
                if r_beg == sys::CUresult::CUDA_SUCCESS {
                    let res = self.launch_solo_round_ops(k, g, dfw, lane, ns);
                    let mut graph: sys::CUgraph = std::ptr::null_mut();
                    let r_end = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                    if res.is_ok() && r_end == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                        let r_inst = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                        if r_inst == sys::CUresult::CUDA_SUCCESS && !exec.is_null() {
                            let r_l = unsafe { sys::cuGraphLaunch(exec, st) };
                            ensure!(r_l == sys::CUresult::CUDA_SUCCESS, "df2 cuGraphLaunch first: {r_l:?}");
                            self.graphs.lock().unwrap().insert(gkey, Df2GraphExec { graph, exec, last_used: 0 });
                            captured_graph = true;
                        } else {
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                            self.launch_solo_round_ops(k, g, dfw, lane, ns)?;
                        }
                    } else {
                        if !graph.is_null() {
                            unsafe { let _ = sys::cuGraphDestroy(graph); }
                        }
                        self.launch_solo_round_ops(k, g, dfw, lane, ns)?;
                    }
                } else {
                    self.launch_solo_round_ops(k, g, dfw, lane, ns)?;
                }
            } else {
                self.launch_solo_round_ops(k, g, dfw, lane, ns)?;
            }
        } else {
            self.launch_backbone_ops(k, g, dfw, lane, ns)?;
            let x_mask_ptr = dp(&dfw.x_bf16) + (self.geom.hidden * 2) as u64;
            k.linear_gemm(&g.w.lm_head, x_mask_ptr, 0, 0, dp(&ws.logits), max_l, 1)?;
            let cands = g.extract_top16_for_df2(ws, max_l)?;
            let mut h_ids = vec![0i32; max_l * 16];
            let mut h_vals = vec![-3.4028235e38f32; max_l * 16];
            for (r, row) in cands.iter().enumerate() {
                for (j, &(val, id)) in row.iter().take(16).enumerate() {
                    h_ids[r * 16 + j] = id as i32;
                    h_vals[r * 16 + j] = val;
                }
            }
            k.htod_async(&h_ids, dp(&dfw.top_ids))?;
            k.htod_async(&h_vals, dp(&dfw.top_vals))?;
            k.launch(
                "flint_df2_sel_walk",
                (1, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dfw.top_ids))
                    .v(dp(&dfw.top_vals))
                    .v(dp(&dfw.hp_out))
                    .v(dp(&self.pred_cb))
                    .v(dp(&self.succ_cb))
                    .v(dp(&dfw.d_blk_ids))
                    .v(dp(&dfw.d_meta))
                    .v(dp(&dfw.out_toks))
                    .v(dp(&dfw.out_cands))
                    .v(dp(&dfw.out_q))
                    .v(max_l as i32)
                    .v(self.geom.selector_rank as i32)
                    .v(16i32)
                    .v(self.geom.vocab as i32),
            )?;
        }

        k.sync()?;
        let mut h_toks = vec![0u32; max_l];
        let mut h_cands = vec![0u32; max_l * 16];
        let mut h_q = vec![0.0f32; max_l * 16];
        k.dtoh_into(dp(&dfw.out_toks), &mut h_toks)?;
        k.dtoh_into(dp(&dfw.out_cands), &mut h_cands)?;
        k.dtoh_into(dp(&dfw.out_q), &mut h_q)?;

        h_toks.truncate(l_steps);
        let mut q_cands = Vec::with_capacity(l_steps);
        for p in 0..l_steps {
            let mut row = Vec::with_capacity(16);
            for j in 0..16 {
                row.push((h_cands[p * 16 + j], h_q[p * 16 + j]));
            }
            q_cands.push(row);
        }
        Ok(Df2Draft { toks: h_toks, q_cands, captured_graph })
    }

    pub fn read_final_h_f32(&self, dfw: &Df2Work) -> Result<Vec<f32>> {
        let k = FlintKernels::global(&self.dev)?;
        k.sync()?;
        let n = self.block * self.geom.hidden;
        let mut raw = vec![0u16; n];
        k.dtoh_into(dp(&dfw.x_bf16), &mut raw)?;
        Ok(raw.into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect())
    }

    pub fn read_mask_logits_f32(&self, dfw: &Df2Work) -> Result<Vec<f32>> {
        let k = FlintKernels::global(&self.dev)?;
        k.sync()?;
        let n = (self.block - 1) * self.geom.vocab;
        let mut out = vec![0.0f32; n];
        k.dtoh_into(dp(&dfw.logits), &mut out)?;
        Ok(out)
    }
}
