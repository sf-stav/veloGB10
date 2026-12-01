//! `gemma4::spec` — Config-driven DFlash / DFlash2 block-diffusion speculative drafter for Gemma 4.
//!
//! Supports BOTH verified community drafters in one unified architecture across TP1 / TP2 / TP3 / TP4 / TP6 / TP8:
//! 1. **`z-lab/gemma-4-31B-it-DFlash`** (`DFlashDraftModel`, ~3.07 GB BF16):
//!    - `block_size = 16` (15 parallel draft tokens/pass), `mask_token_id = 4`
//!    - 6 tapped target layers `[1, 12, 23, 35, 46, 57]` -> `fc.weight [5376, 32256]`
//!    - 5 layers (4 sliding `W=2048` + 1 full), `H=5376`, `64Q / 8KV`, `HD=128`, `I=10752` (`silu`)
//! 2. **`RedHatAI/gemma-4-31B-it-speculator.dflash2`** (`DFlash2DraftModel`, ~5.49 GB BF16):
//!    - `block_size = 8` (7 parallel draft tokens/pass — 4 users × 8 = 32 rows stays inside
//!      `d41x_dd_a32` & `< 768 KiB` CUDA-Graph Velo-Fabric tier!)
//!    - 5 tapped target layers `[1, 17, 29, 47, 59]` -> `fc.weight [5376, 26880]`
//!    - 5 sliding non-causal layers (`W=2048`), `H=5376`, `32Q / 16KV`, `HD=256`, `I=21504` (`silu`)
//!      + dynamic grouped depthwise conv (`attention_conv`, `mlp_conv`, `k=2, group=16`)
//!      + optional low-rank candidate selector (`rank=256, top_k=16`).
//!
//! Both reuse the target model's `embed_tokens` and **vocab-parallel `lm_head`** (amortizing the
//! 1 GB `lm_head` read across all 7–15 drafted tokens in ONE pass and requiring only 10 TP
//! all-reduces + a `<= 1 KiB` acceptance exchange across TP2/3/4/6/8!).

use crate::dsv41::weights::{Act, ActDtype, DevPtr, Scratch};
use crate::gemma4::config::RopeParams;
use crate::gemma4::gpu::{build_inv_freq, dp, G4Kernels, KArgs};
use crate::gemma4::model::{G4Linear, G4Model, G4Work};
use crate::gemma4::pack::bytes_to_u16;
use crate::gemma4::tp::shard::{aligned64_range, partition_heads, HeadSlice, SUPPORTED_WORLDS};
use crate::gemma4::tp::SampleParams;
use anyhow::{anyhow, bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaDevice, CudaSlice, DeviceSlice};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Drafter architecture flavor auto-detected from `draft_dir/config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    /// `z-lab/gemma-4-31B-it-DFlash` (`DFlashDraftModel`)
    DFlash,
    /// `RedHatAI/gemma-4-31B-it-speculator.dflash2` (`DFlash2DraftModel`)
    DFlash2,
}

/// Parsed DFlash / DFlash2 drafter configuration.
#[derive(Clone, Debug)]
pub struct DFlashConfig {
    pub kind: DraftKind,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub final_logit_softcapping: Option<f32>,
    pub non_causal_sliding: bool,
    // DFlash2 extras (0 on plain DFlash)
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl DFlashConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let v: Value = serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?;
        Self::from_json(&v)
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let arch = v
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        let kind = if arch == "DFlash2DraftModel"
            || v.get("speculators_model_type").and_then(Value::as_str) == Some("dflash2")
        {
            DraftKind::DFlash2
        } else if arch == "DFlashDraftModel" || v.get("dflash_config").is_some() {
            DraftKind::DFlash
        } else {
            bail!("gemma4 spec: unrecognized drafter config (architectures={arch:?})");
        };

        let tc = v
            .get("transformer_layer_config")
            .filter(|x| x.is_object())
            .unwrap_or(v);
        let u = |obj: &Value, k: &str, d: usize| obj.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);

        let block_size = u(v, "block_size", if kind == DraftKind::DFlash { 16 } else { 8 });
        ensure!((2..=32).contains(&block_size), "gemma4 spec: invalid block_size {block_size}");

        let mask_token_id = v
            .pointer("/dflash_config/mask_token_id")
            .or_else(|| v.get("mask_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(4) as u32;

        let taps_val = v
            .pointer("/dflash_config/target_layer_ids")
            .or_else(|| v.get("aux_hidden_state_layer_ids"))
            .and_then(Value::as_array)
            .context("gemma4 spec: missing target_layer_ids / aux_hidden_state_layer_ids")?;
        let target_layer_ids: Vec<usize> = taps_val
            .iter()
            .map(|x| x.as_u64().context("tap layer id").map(|n| n as usize))
            .collect::<Result<_>>()?;
        ensure!(!target_layer_ids.is_empty(), "gemma4 spec: empty target_layer_ids");

        let hidden_size = u(tc, "hidden_size", 5376);
        let intermediate_size = u(tc, "intermediate_size", 10752);
        let num_hidden_layers = u(tc, "num_hidden_layers", 5);
        let num_attention_heads = u(tc, "num_attention_heads", 64);
        let num_key_value_heads = u(tc, "num_key_value_heads", 8);
        let head_dim = u(tc, "head_dim", 128);
        let sliding_window = u(tc, "sliding_window", 2048);
        let rms_norm_eps = tc.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
        let rope_theta = tc
            .pointer("/rope_parameters/rope_theta")
            .or_else(|| tc.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(1_000_000.0);
        let final_logit_softcapping = v
            .get("final_logit_softcapping")
            .or_else(|| tc.get("final_logit_softcapping"))
            .and_then(Value::as_f64)
            .map(|x| x as f32)
            .or(Some(30.0));
        let non_causal_sliding = v
            .get("sliding_window_non_causal")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            kind,
            block_size,
            mask_token_id,
            target_layer_ids,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            sliding_window,
            rms_norm_eps,
            rope_theta,
            final_logit_softcapping,
            non_causal_sliding,
            conv_kernel_size: u(v, "conv_kernel_size", 0),
            conv_group_size: u(v, "conv_group_size", 0),
            selector_rank: u(v, "selector_rank", 0),
            selector_top_k: u(v, "selector_top_k", 0),
        })
    }

    /// Number of drafted tokens proposed per parallel forward pass (`block_size - 1`).
    #[inline]
    pub const fn num_draft_tokens(&self) -> usize {
        self.block_size - 1
    }

    pub fn describe(&self) -> String {
        format!(
            "{:?} block={} ({} drafts/pass), {}L H={} {}Q/{}KV HD={} I={}, {} taps {:?}",
            self.kind, self.block_size, self.num_draft_tokens(),
            self.num_hidden_layers, self.hidden_size,
            self.num_attention_heads, self.num_key_value_heads, self.head_dim,
            self.intermediate_size, self.target_layer_ids.len(), self.target_layer_ids
        )
    }
}

/// Balanced 32-aligned range partition of `total` across `world` ranks (guarantees every rank's
/// `fc_weight` column band hits the 64-byte coalesced `uint4` path in `g4_bf16_gemm_dec_g{1,2,4}`!).
pub fn aligned32_range(total: usize, rank: usize, world: usize) -> Result<(usize, usize)> {
    ensure!(world >= 1 && rank < world && total % 32 == 0, "aligned32_range: total={total} rank={rank} world={world}");
    let units = total / 32;
    let base = units / world;
    let rem = units % world;
    let start_u = rank * base + rank.min(rem);
    let len_u = base + usize::from(rank < rem);
    Ok((start_u * 32, (start_u + len_u) * 32))
}

/// Per-rank TP sharding geometry for a DFlash / DFlash2 drafter across `{1,2,3,4,6,8}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRank {
    pub rank: usize,
    pub world: usize,
    pub heads: HeadSlice,
    pub c0: usize,
    pub c1: usize,
    /// Row-parallel input-dimension shard `[fc_k0..fc_k1)` of `fc.weight [H, n_taps * H]` (8x less VRAM/BW at TP8!).
    pub fc_k0: usize,
    pub fc_k1: usize,
}

impl DraftRank {
    pub fn new(rank: usize, world: usize, cfg: &DFlashConfig) -> Result<Self> {
        ensure!(SUPPORTED_WORLDS.contains(&world) && rank < world);
        let heads = partition_heads(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            rank,
            world,
        )?;
        let (c0, c1) = aligned64_range(cfg.intermediate_size, rank, world)?;
        let k_in = cfg.target_layer_ids.len() * cfg.hidden_size;
        let (fc_k0, fc_k1) = if k_in % 64 == 0 && (k_in / 64) >= world {
            aligned64_range(k_in, rank, world)?
        } else {
            aligned32_range(k_in, rank, world)?
        };
        Ok(Self { rank, world, heads, c0, c1, fc_k0, fc_k1 })
    }
    #[inline]
    pub const fn inner(&self) -> usize { self.c1 - self.c0 }
    #[inline]
    pub const fn fc_k_loc(&self) -> usize { self.fc_k1 - self.fc_k0 }
}

/// Lossless greedy & distribution-exact speculative block acceptance (CPU reference / verification).
///
/// Given drafted tokens `draft[0..k]` and target argmax tokens `target_argmax[0..=k]` (at the
/// anchor + each drafted position), returns `(n_accepted, bonus_token)` where `0 <= n_accepted <= k`
/// and `bonus_token = target_argmax[n_accepted]`.
pub fn accept_greedy(draft: &[u32], target_argmax: &[u32]) -> (usize, u32) {
    debug_assert_eq!(target_argmax.len(), draft.len() + 1);
    let mut acc = 0usize;
    while acc < draft.len() && target_argmax[acc] == draft[acc] {
        acc += 1;
    }
    (acc, target_argmax[acc])
}

/// Speculation runtime options passed from CLI (`--mtp`, `--draft-dir`, `--df2-block`).
#[derive(Clone, Debug)]
pub struct SpecOpts {
    pub draft_dir: PathBuf,
    pub cfg: DFlashConfig,
    /// Effective block size (capped by user flag or concurrent lane budget so `lanes * block <= 32`
    /// stays inside `d41x_dd_a32` + `< 768 KiB` Velo-Fabric CUDA Graph!).
    pub active_block: usize,
}

impl SpecOpts {
    pub fn resolve(draft_dir: &Path, block_override: Option<usize>) -> Result<Self> {
        let cfg = DFlashConfig::load(draft_dir)?;
        let active_block = block_override.unwrap_or(cfg.block_size).clamp(2, cfg.block_size);
        Ok(Self {
            draft_dir: draft_dir.to_path_buf(),
            cfg,
            active_block,
        })
    }
}

// ============================================================================
// GPU DFlash / DFlash2 Drafter (TP1 + Velo-Fabric TP2/3/4/6/8)
// ============================================================================

struct StReader {
    file: File,
    entries: HashMap<String, (Vec<usize>, u64, u64)>,
}

impl StReader {
    fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("model.safetensors");
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hlen = u64::from_le_bytes(len_buf);
        let mut hdr = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr)?;
        let v: Value = serde_json::from_slice(&hdr)?;
        let obj = v.as_object().context("safetensors header object")?;
        let base = 8 + hlen;
        let mut entries = HashMap::new();
        for (k, tv) in obj {
            if k == "__metadata__" { continue; }
            let shape: Vec<usize> = tv.get("shape").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let offs = tv.get("data_offsets").and_then(Value::as_array).context("data_offsets")?;
            let a = offs[0].as_u64().context("off0")?;
            let b = offs[1].as_u64().context("off1")?;
            entries.insert(k.clone(), (shape, base + a, b - a));
        }
        Ok(Self { file: f, entries })
    }

    fn has(&self, name: &str) -> bool { self.entries.contains_key(name) }

    fn tensor_bytes(&self, name: &str) -> u64 {
        self.entries.get(name).map_or(0, |(_, _, l)| *l)
    }

    fn read_u16_full(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let (shape, off, len) = self.entries.get(name).with_context(|| format!("dflash missing tensor {name}"))?;
        let mut raw = vec![0u8; *len as usize];
        self.file.read_exact_at(&mut raw, *off)?;
        Ok((shape.clone(), bytes_to_u16(&raw)))
    }

    /// Read rows `[r0..r1)` of a 2D BF16 matrix `[N, K]`.
    fn read_bf16_rows(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<u16>> {
        let (shape, off, _) = self.entries.get(name).with_context(|| format!("dflash missing {name}"))?;
        ensure!(shape.len() == 2 && r1 <= shape[0], "{name}: shape {shape:?} slice rows {r0}..{r1}");
        let k = shape[1];
        let mut raw = vec![0u8; (r1 - r0) * k * 2];
        self.file.read_exact_at(&mut raw, off + (r0 * k * 2) as u64)?;
        Ok(bytes_to_u16(&raw))
    }

    /// Read columns `[c0..c1)` of every row of a 2D BF16 matrix `[N, K]` -> `[N, c1 - c0]`.
    fn read_bf16_cols(&self, name: &str, c0: usize, c1: usize) -> Result<Vec<u16>> {
        let (shape, full) = self.read_u16_full(name)?;
        ensure!(shape.len() == 2 && c1 <= shape[1], "{name}: shape {shape:?} slice cols {c0}..{c1}");
        let (n, k) = (shape[0], shape[1]);
        let loc = c1 - c0;
        let mut out = Vec::with_capacity(n * loc);
        for r in 0..n {
            out.extend_from_slice(&full[r * k + c0..r * k + c1]);
        }
        Ok(out)
    }
}

/// Resolve `--gemma4-draft-dtype auto|nvfp4|bf16` (default `auto` => `true` for 4/6-MSE NVFP4 OMMA).
pub fn resolve_draft_nvfp4() -> bool {
    match crate::opts::get(crate::opt!("gemma4-draft-dtype")).as_deref() {
        Some("bf16") => false,
        _ => true,
    }
}

/// One DFlash / DFlash2 linear projection weight: either original BF16 or load-time 4/6-MSE NVFP4 OMMA.
pub enum DraftLin {
    Bf16(CudaSlice<u16>),
    Nvfp4(G4Linear),
}

impl DraftLin {
    fn load(dev: &Arc<CudaDevice>, w_bf16: Vec<u16>, n_out: usize, k_in: usize, use_nvfp4: bool) -> Result<Self> {
        if use_nvfp4 && n_out % 16 == 0 && k_in % 64 == 0 {
            Ok(Self::Nvfp4(G4Linear::from_bf16_nvfp4_46mse(dev, &w_bf16, n_out, k_in)?))
        } else {
            Ok(Self::Bf16(dev.htod_sync_copy(&w_bf16)?))
        }
    }

    #[inline]
    fn as_nvfp4(&self) -> Option<&G4Linear> {
        match self {
            Self::Nvfp4(l) => Some(l),
            Self::Bf16(_) => None,
        }
    }

    #[inline]
    fn bf16_ptr(&self) -> Result<u64> {
        match self {
            Self::Bf16(s) => Ok(dp(s)),
            Self::Nvfp4(_) => bail!("DraftLin::bf16_ptr called on NVFP4 linear"),
        }
    }
}

/// Optional DFlash2 dynamic grouped depthwise conv weights (`attention_conv` or `mlp_conv`).
pub struct DFlash2Conv {
    pub base_kernel: CudaSlice<u16>,       // [2, 2, H] bf16
    pub kernel_projection: CudaSlice<u16>, // [4 * (H / group_size), H] bf16
    pub proj_out: usize,
}

/// One rank-sharded layer of DFlash / DFlash2.
pub struct DFlashLayer {
    pub input_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
    pub wq: DraftLin,     // [local_q_dim, H]
    pub wk: DraftLin,     // [local_kv_dim, H]
    pub wv: DraftLin,     // [local_kv_dim, H]
    pub wo: DraftLin,     // [H, local_q_dim]
    pub w_gate: DraftLin, // [local_inner, H]
    pub w_up: DraftLin,   // [local_inner, H]
    pub w_down: DraftLin, // [H, local_inner]
    pub attn_conv: Option<DFlash2Conv>,
    pub mlp_conv: Option<DFlash2Conv>,
}

/// Contiguous multi-lane draft KV ring pool (`[num_layers][max_lanes][ctx_cap][local_kv_dim]`)
/// enabling BOTH 100% CUDA-Graphed `draft_lanes` AND concurrent multi-lane batched DFlash!
pub struct DFlashKvPool {
    pub max_lanes: usize,
    pub ctx_cap: usize,
    pub kv_dim: usize,
    pub ctx_len: Vec<usize>,
    pub ctx_k: Vec<CudaSlice<u16>>,
    pub ctx_v: Vec<CudaSlice<u16>>,
}

/// GPU-resident prefix snapshot of one DFlash / DFlash2 lane's context KV ring (async D2D copy, ~0.1 ms).
pub struct DFlashSnapshot {
    pub ctx_len: usize,
    pub kv_dim: usize,
    pub used_elems: usize,
    pub n_layers: usize,
    /// Packed `[n_layers][2][used_elems]` bf16 on GPU (1 allocation instead of 2*L!).
    pub kv_buf: CudaSlice<u16>,
}

impl DFlashKvPool {
    pub fn save_snapshot(&self, dev: &Arc<CudaDevice>, lane: usize) -> Result<DFlashSnapshot> {
        ensure!(lane < self.max_lanes);
        let used = self.ctx_len[lane].min(self.ctx_cap) * self.kv_dim;
        let nl = self.ctx_k.len();
        let total = (nl * 2 * used).max(1);
        let kv_buf = dev.alloc_zeros::<u16>(total)?;
        if used > 0 {
            let st = G4Kernels::global(dev)?.stream.get();
            let dst_base = dp(&kv_buf);
            let lane_off_b = (lane * self.ctx_cap * self.kv_dim * 2) as u64;
            let bytes = used * 2;
            for i in 0..nl {
                let off_k = ((i * 2) * used * 2) as u64;
                let off_v = ((i * 2 + 1) * used * 2) as u64;
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dst_base + off_k, dp(&self.ctx_k[i]) + lane_off_b, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "dflash snap save K: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dst_base + off_v, dp(&self.ctx_v[i]) + lane_off_b, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "dflash snap save V: {rv:?}");
            }
        }
        Ok(DFlashSnapshot { ctx_len: self.ctx_len[lane], kv_dim: self.kv_dim, used_elems: used, n_layers: nl, kv_buf })
    }

    pub fn restore_snapshot(&mut self, dev: &Arc<CudaDevice>, lane: usize, snap: &DFlashSnapshot) -> Result<()> {
        ensure!(lane < self.max_lanes);
        let used = snap.used_elems;
        if used > 0 {
            let st = G4Kernels::global(dev)?.stream.get();
            let src_base = dp(&snap.kv_buf);
            let lane_off_b = (lane * self.ctx_cap * self.kv_dim * 2) as u64;
            let bytes = used * 2;
            for i in 0..self.ctx_k.len() {
                let off_k = ((i * 2) * used * 2) as u64;
                let off_v = ((i * 2 + 1) * used * 2) as u64;
                let rk = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.ctx_k[i]) + lane_off_b, src_base + off_k, bytes, st) };
                ensure!(rk == sys::CUresult::CUDA_SUCCESS, "dflash snap restore K: {rk:?}");
                let rv = unsafe { sys::cuMemcpyDtoDAsync_v2(dp(&self.ctx_v[i]) + lane_off_b, src_base + off_v, bytes, st) };
                ensure!(rv == sys::CUresult::CUDA_SUCCESS, "dflash snap restore V: {rv:?}");
            }
        }
        self.ctx_len[lane] = snap.ctx_len;
        Ok(())
    }
}

/// CUDA Graph cache for pure-PTX batched DFlash / DFlash2 draft passes (keyed by `(n_lanes, block_size)`).
#[derive(Default)]
pub struct DFlashGraphs {
    map: HashMap<(usize, usize), sys::CUgraphExec>,
    seen: HashSet<(usize, usize)>,
    pub captures: u64,
    pub replays: u64,
    pub failed: Option<String>,
}
unsafe impl Send for DFlashGraphs {}

impl Drop for DFlashGraphs {
    fn drop(&mut self) {
        for (_, exec) in self.map.drain() {
            unsafe { sys::cuGraphExecDestroy(exec); }
        }
    }
}

/// Reusable GPU scratch workspace for DFlash / DFlash2 draft & tap-ingest passes (max `total_rows <= 32`).
pub struct DFlashWork {
    pub max_ctx_rows: usize,
    /// Target hidden state taps `[max_ctx_rows][n_taps * H]` bf16.
    pub taps_bf16: CudaSlice<u16>,
    /// Compacted & column-sliced tap rows `[taps_packed_rows][fc_k_loc]` bf16 for sharded `fc_weight`.
    pub taps_packed: CudaSlice<u16>,
    /// Projected context features `[max_ctx_rows][H]` f32.
    pub ctx_h: CudaSlice<f32>,
    /// Draft block activations `[32][H]` f32.
    pub blk_h: CudaSlice<f32>,
    /// Extracted non-anchor draft hidden states `[32][H]` f32 for batched `norm_and_lm_head`.
    pub draft_out_h: CudaSlice<f32>,
    pub normed: CudaSlice<u16>,
    pub q_buf: CudaSlice<f32>,
    pub k_buf: CudaSlice<f32>,
    pub v_buf: CudaSlice<f32>,
    pub attn_out: CudaSlice<f32>,
    pub sub_out: CudaSlice<f32>,
    pub gate_buf: CudaSlice<f32>,
    pub up_buf: CudaSlice<f32>,
    /// BF16 staging buffer for SwiGLU output (`w_down`).
    pub act_bf16: CudaSlice<u16>,
    pub conv_dyn: CudaSlice<f32>,
    pub conv_tmp: CudaSlice<f32>,
    pub tok_ids: CudaSlice<u32>,
    pub row_pos: CudaSlice<i32>,
    pub row_lane: CudaSlice<i32>,
    pub src_row_idx: CudaSlice<i32>,
    pub lane_ctx_lo: CudaSlice<i32>,
    pub lane_ctx_len: CudaSlice<i32>,
    /// Scratch buffer for NVFP4 OMMA `(Bp, SFB)` online activation quant+pack (graph-capturable).
    pub nv4_scratch: CudaSlice<u8>,
    pub graphs: DFlashGraphs,
}

/// GPU-resident DFlash / DFlash2 speculative drafter (reuses target `embed_tokens`, `G4Kernels`,
/// and vocab-parallel `lm_head` — or a draft-only 4/6-MSE NVFP4 copy of it while target verify
/// stays exact BF16; 100% pure-PTX CUDA-Graph capturable for `1..=8` concurrent lanes!).
pub struct DFlashDrafter {
    pub dev: Arc<CudaDevice>,
    pub k: &'static G4Kernels,
    pub cfg: DFlashConfig,
    pub rank: DraftRank,
    /// Row-parallel sharded `fc.weight [H, fc_k_loc]` (`1/W` VRAM & HBM read!).
    pub fc_weight: DraftLin,
    pub hidden_norm: CudaSlice<u16>, // [H] bf16
    pub final_norm: CudaSlice<u16>,  // [H] bf16
    pub inv_freq: CudaSlice<f32>,    // [HD / 2] f32
    pub layers: Vec<DFlashLayer>,
    /// Optional draft-only 4/6-MSE NVFP4 vocab-parallel `lm_head` (3.55x smaller; target verify keeps exact BF16!).
    pub draft_lm_head: Option<G4Linear>,
    pub is_nvfp4: bool,
}

impl DFlashDrafter {
    pub fn load(draft_dir: &Path, dev: &Arc<CudaDevice>, rank: usize, world: usize) -> Result<Self> {
        Self::load_with_target(draft_dir, dev, rank, world, None)
    }

    pub fn load_with_target(
        draft_dir: &Path,
        dev: &Arc<CudaDevice>,
        rank: usize,
        world: usize,
        target: Option<&G4Model>,
    ) -> Result<Self> {
        let cfg = DFlashConfig::load(draft_dir)?;
        let dr = DraftRank::new(rank, world, &cfg)?;
        let use_nvfp4 = resolve_draft_nvfp4();
        let k = G4Kernels::global(dev)?;
        k.bind_ctx()?;
        let st = StReader::open(draft_dir)?;
        let hs = dr.heads;
        let mut total_read = st.tensor_bytes("fc.weight")
            + st.tensor_bytes("hidden_norm.weight")
            + if st.has("norm.weight") { st.tensor_bytes("norm.weight") } else { st.tensor_bytes("hidden_norm.weight") };
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            total_read += (hs.q_dim() * cfg.hidden_size * 2) as u64;
            total_read += (hs.kv_dim() * cfg.hidden_size * 2) as u64 * 2;
            total_read += st.tensor_bytes(&format!("{lp}.self_attn.o_proj.weight"));
            total_read += (dr.inner() * cfg.hidden_size * 2) as u64 * 2;
            total_read += st.tensor_bytes(&format!("{lp}.mlp.down_proj.weight"));
            total_read += st.tensor_bytes(&format!("{lp}.input_layernorm.weight"))
                + st.tensor_bytes(&format!("{lp}.post_attention_layernorm.weight"))
                + st.tensor_bytes(&format!("{lp}.self_attn.q_norm.weight"))
                + st.tensor_bytes(&format!("{lp}.self_attn.k_norm.weight"));
        }
        let prog = crate::boot_report::Progress::new(
            format!("loading {:?} drafter ({}, rank {}/{})", cfg.kind, if use_nvfp4 { "nvfp4-46mse" } else { "bf16" }, rank, world),
            total_read.max(1),
            crate::boot_report::Unit::Bytes,
        );

        let load_vec = |name: &str| -> Result<CudaSlice<u16>> {
            let (_, v) = st.read_u16_full(name)?;
            prog.add((v.len() * 2) as u64);
            Ok(dev.htod_sync_copy(&v)?)
        };
        let fc_v = if dr.world == 1 {
            let (_, v) = st.read_u16_full("fc.weight")?;
            v
        } else {
            st.read_bf16_cols("fc.weight", dr.fc_k0, dr.fc_k1)?
        };
        prog.add(st.tensor_bytes("fc.weight"));
        let fc_weight = DraftLin::load(dev, fc_v, cfg.hidden_size, dr.fc_k_loc(), use_nvfp4)?;
        let hidden_norm = load_vec("hidden_norm.weight")?;
        let final_norm = if st.has("norm.weight") {
            load_vec("norm.weight")?
        } else {
            load_vec("hidden_norm.weight")?
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let h = cfg.hidden_size;
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let load_conv = |sub: &str| -> Result<Option<DFlash2Conv>> {
                let bk_name = format!("{lp}.{sub}.base_kernel");
                if !st.has(&bk_name) { return Ok(None); }
                let (_, bk) = st.read_u16_full(&bk_name)?;
                let (kp_shape, kp) = st.read_u16_full(&format!("{lp}.{sub}.kernel_projection.weight"))?;
                Ok(Some(DFlash2Conv {
                    base_kernel: dev.htod_sync_copy(&bk)?,
                    kernel_projection: dev.htod_sync_copy(&kp)?,
                    proj_out: kp_shape[0],
                }))
            };
            let wq_v = st.read_bf16_rows(&format!("{lp}.self_attn.q_proj.weight"), hs.q_col_start(), hs.q_col_start() + hs.q_dim())?;
            prog.add((wq_v.len() * 2) as u64);
            let wk_v = st.read_bf16_rows(&format!("{lp}.self_attn.k_proj.weight"), hs.kv_col_start(), hs.kv_col_start() + hs.kv_dim())?;
            prog.add((wk_v.len() * 2) as u64);
            let wv_v = st.read_bf16_rows(&format!("{lp}.self_attn.v_proj.weight"), hs.kv_col_start(), hs.kv_col_start() + hs.kv_dim())?;
            prog.add((wv_v.len() * 2) as u64);
            let wo_name = format!("{lp}.self_attn.o_proj.weight");
            let wo_v = st.read_bf16_cols(&wo_name, hs.q_col_start(), hs.q_col_start() + hs.q_dim())?;
            prog.add(st.tensor_bytes(&wo_name));
            let wg_v = st.read_bf16_rows(&format!("{lp}.mlp.gate_proj.weight"), dr.c0, dr.c1)?;
            prog.add((wg_v.len() * 2) as u64);
            let wu_v = st.read_bf16_rows(&format!("{lp}.mlp.up_proj.weight"), dr.c0, dr.c1)?;
            prog.add((wu_v.len() * 2) as u64);
            let wd_name = format!("{lp}.mlp.down_proj.weight");
            let wd_v = st.read_bf16_cols(&wd_name, dr.c0, dr.c1)?;
            prog.add(st.tensor_bytes(&wd_name));
            layers.push(DFlashLayer {
                input_norm: load_vec(&format!("{lp}.input_layernorm.weight"))?,
                post_attn_norm: load_vec(&format!("{lp}.post_attention_layernorm.weight"))?,
                q_norm: load_vec(&format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: load_vec(&format!("{lp}.self_attn.k_norm.weight"))?,
                wq: DraftLin::load(dev, wq_v, hs.q_dim(), h, use_nvfp4)?,
                wk: DraftLin::load(dev, wk_v, hs.kv_dim(), h, use_nvfp4)?,
                wv: DraftLin::load(dev, wv_v, hs.kv_dim(), h, use_nvfp4)?,
                wo: DraftLin::load(dev, wo_v, h, hs.q_dim(), use_nvfp4)?,
                w_gate: DraftLin::load(dev, wg_v, dr.inner(), h, use_nvfp4)?,
                w_up: DraftLin::load(dev, wu_v, dr.inner(), h, use_nvfp4)?,
                w_down: DraftLin::load(dev, wd_v, h, dr.inner(), use_nvfp4)?,
                attn_conv: load_conv("attention_conv")?,
                mlp_conv: load_conv("mlp_conv")?,
            });
        }
        prog.finish();

        // Build draft-only 4/6-MSE NVFP4 copy of target's vocab-parallel PlainBf16 lm_head
        // (target verification keeps exact BF16 lm_head => 100% lossless!).
        let draft_lm_head = if use_nvfp4 {
            if let Some(t) = target {
                if t.rank.vn % 16 == 0 && h % 64 == 0 {
                    if let Some(w_bf16) = t.lm_head.bf16_weights_host(dev)? {
                        let t0 = std::time::Instant::now();
                        let lin = G4Linear::from_bf16_nvfp4_46mse(dev, &w_bf16, t.rank.vn, h)?;
                        if rank == 0 {
                            crate::drprintln!(
                                "[gemma4-spec] draft-only lm_head quantized to 4/6-MSE NVFP4 ({}x{}, {:.1} MiB, {:.2}s; target verify stays BF16)",
                                t.rank.vn, h, lin.bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64()
                            );
                        }
                        Some(lin)
                    } else { None }
                } else { None }
            } else { None }
        } else { None };

        let inv_freq = dev.htod_sync_copy(&build_inv_freq(
            cfg.head_dim,
            RopeParams { theta: cfg.rope_theta, partial_rotary_factor: 1.0, proportional: false },
        ))?;

        let is_nvfp4 = use_nvfp4 && (fc_weight.as_nvfp4().is_some() || draft_lm_head.is_some()
            || layers.first().is_some_and(|l| l.wq.as_nvfp4().is_some()));
        if rank == 0 {
            crate::drprintln!(
                "[gemma4-spec] drafter ready: {} dtype={} draft_lm_head={}",
                cfg.describe(),
                if is_nvfp4 { "nvfp4-46mse" } else { "bf16" },
                if draft_lm_head.is_some() { "nvfp4-46mse" } else { "target" },
            );
        }

        Ok(Self { dev: dev.clone(), k, cfg, rank: dr, fc_weight, hidden_norm, final_norm, inv_freq, layers, draft_lm_head, is_nvfp4 })
    }

    pub fn new_kv_pool(&self, max_lanes: usize) -> Result<DFlashKvPool> {
        let cap = self.cfg.sliding_window.max(2048);
        let kv_dim = self.rank.heads.kv_dim();
        let mut ctx_k = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut ctx_v = Vec::with_capacity(self.cfg.num_hidden_layers);
        for _ in 0..self.cfg.num_hidden_layers {
            let mut bk = self.dev.alloc_zeros::<u16>(max_lanes * cap * kv_dim)?;
            let mut bv = self.dev.alloc_zeros::<u16>(max_lanes * cap * kv_dim)?;
            self.dev.memset_zeros(&mut bk)?;
            self.dev.memset_zeros(&mut bv)?;
            ctx_k.push(bk);
            ctx_v.push(bv);
        }
        Ok(DFlashKvPool { max_lanes, ctx_cap: cap, kv_dim, ctx_len: vec![0; max_lanes], ctx_k, ctx_v })
    }

    pub fn new_work(&self, max_ctx_rows: usize) -> Result<DFlashWork> {
        let h = self.cfg.hidden_size;
        let nt = self.cfg.target_layer_ids.len();
        let max_b = 32usize;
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
        let conv_out = if self.cfg.conv_group_size > 0 { 4 * (h / self.cfg.conv_group_size) } else { 4 };
        // On TP1, prefill passes `taps_bf16` straight to `fc_weight`, so `taps_packed` only needs 32 rows.
        // On TP >= 2, `taps_packed` holds the `1/W` column slice (`16 MiB` at TP8 for 2048 rows).
        let packed_rows = if self.rank.world == 1 { max_b } else { max_ctx_rows.max(max_b) };
        let meta_rows = max_ctx_rows.max(max_b);
        let nv4_bytes = if self.is_nvfp4 {
            let max_k = self.rank.fc_k_loc().max(self.rank.inner()).max(self.rank.heads.q_dim()).max(h);
            let ng = meta_rows.div_ceil(8);
            let nks = max_k.div_ceil(64);
            let bp = ng * nks * 256;
            bp.next_multiple_of(256) + ng * nks * 32
        } else {
            1
        };
        let mut nv4_scratch = self.dev.alloc_zeros::<u8>(nv4_bytes.max(1))?;
        self.dev.memset_zeros(&mut nv4_scratch)?;
        Ok(DFlashWork {
            max_ctx_rows,
            taps_bf16: alloc_u16(max_ctx_rows * nt * h)?,
            taps_packed: alloc_u16(packed_rows * self.rank.fc_k_loc())?,
            ctx_h: alloc_f32(max_ctx_rows * h)?,
            blk_h: alloc_f32(max_b * h)?,
            draft_out_h: alloc_f32(max_b * h)?,
            normed: alloc_u16(meta_rows * h)?,
            q_buf: alloc_f32(max_b * self.rank.heads.q_dim())?,
            k_buf: alloc_f32(meta_rows * self.rank.heads.kv_dim())?,
            v_buf: alloc_f32(meta_rows * self.rank.heads.kv_dim())?,
            attn_out: alloc_f32(max_b * self.rank.heads.q_dim())?,
            sub_out: alloc_f32(max_b * h)?,
            gate_buf: alloc_f32(max_b * self.rank.inner())?,
            up_buf: alloc_f32(max_b * self.rank.inner())?,
            act_bf16: alloc_u16(max_b * self.rank.inner().max(self.rank.heads.q_dim()).max(h))?,
            conv_dyn: alloc_f32(max_b * conv_out)?,
            conv_tmp: alloc_f32(max_b * h)?,
            tok_ids: self.dev.alloc_zeros::<u32>(max_b)?,
            row_pos: self.dev.alloc_zeros::<i32>(meta_rows)?,
            row_lane: self.dev.alloc_zeros::<i32>(meta_rows)?,
            src_row_idx: self.dev.alloc_zeros::<i32>(meta_rows)?,
            lane_ctx_lo: self.dev.alloc_zeros::<i32>(16)?,
            lane_ctx_len: self.dev.alloc_zeros::<i32>(16)?,
            nv4_scratch,
            graphs: DFlashGraphs::default(),
        })
    }

    /// Project newly captured target hidden taps across 1 or more lane spans
    /// `(lane, src_row0, n_rows, pos0)` into the contiguous multi-lane KV pool.
    /// Uses row-parallel sharded `fc_weight` (`1/W` HBM read on TP >= 2!) and coalesced pure-PTX
    /// `g4_bf16_gemm_dec_g{1,2,4}` for `total_rows <= 32` (cuBLAS TC for prefill `> 32`).
    pub fn ingest_taps_batch(
        &self,
        target: &G4Model,
        tws: &mut G4Work,
        dws: &mut DFlashWork,
        dkv: &mut DFlashKvPool,
        spans: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        let total_rows: usize = spans.iter().map(|s| s.2).sum();
        if total_rows == 0 { return Ok(()); }
        self.k.bind_ctx()?;
        ensure!(total_rows <= dws.max_ctx_rows);
        let h = self.cfg.hidden_size;
        let k_in = self.cfg.target_layer_ids.len() * h;
        let fc_k0 = self.rank.fc_k0;
        let fc_k_loc = self.rank.fc_k_loc();
        let hs = self.rank.heads;
        let eps = self.cfg.rms_norm_eps;
        let qk_kern = if self.cfg.head_dim == 128 { "g4_dflash_qk_rope_batch_hd128" } else { "g4_dflash_qk_rope_batch_hd256" };

        let mut h_src = Vec::with_capacity(total_rows);
        let mut h_pos = Vec::with_capacity(total_rows);
        let mut h_lane = Vec::with_capacity(total_rows);
        for &(lane, src_r0, n_rows, pos0) in spans {
            ensure!(lane < dkv.max_lanes);
            for i in 0..n_rows {
                h_src.push((src_r0 + i) as i32);
                h_pos.push((pos0 + i) as i32);
                h_lane.push(lane as i32);
            }
        }
        let slot = tws.pacer.next_slot();
        tws.pacer.upload_row_pos(self.k, slot, &h_pos, dp(&dws.row_pos))?;
        tws.pacer.upload_row_lane(self.k, slot, &h_lane, dp(&dws.row_lane))?;

        // Direct pointer on TP1 contiguous single-span (0 extra copy); otherwise gather+slice `[fc_k0..fc_k1)`.
        let direct_taps = self.rank.world == 1 && spans.len() == 1 && spans[0].1 == 0;
        let taps_in_ptr = if direct_taps {
            dp(&dws.taps_bf16)
        } else {
            tws.pacer.upload_src_row_idx(self.k, slot, &h_src, dp(&dws.src_row_idx))?;
            self.k.launch(
                "g4_dflash_gather_taps",
                (fc_k_loc.div_ceil(256) as u32, total_rows as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&dws.taps_bf16))
                    .v(dp(&dws.src_row_idx))
                    .v(dp(&dws.taps_packed))
                    .v(total_rows as i32)
                    .v(k_in as i32)
                    .v(fc_k0 as i32)
                    .v(fc_k_loc as i32),
            )?;
            dp(&dws.taps_packed)
        };

        // Row-parallel `fc(taps)` -> all-reduce -> hidden_norm
        let nv4_sc = Scratch { ptr: DevPtr(dp(&dws.nv4_scratch)), bytes: dws.nv4_scratch.len() };
        match &self.fc_weight {
            DraftLin::Nvfp4(lin) => {
                let x = Act { ptr: DevPtr(taps_in_ptr), dtype: ActDtype::Bf16, rows: total_rows, cols: fc_k_loc, ld: fc_k_loc };
                let y = Act { ptr: DevPtr(dp(&dws.ctx_h)), dtype: ActDtype::F32, rows: total_rows, cols: h, ld: h };
                G4Linear::run_nvfp4_group(self.k, &[lin], &x, &[&y], nv4_sc)?;
            }
            DraftLin::Bf16(w) => {
                self.k.bf16_gemm_auto(taps_in_ptr, dp(w), dp(&dws.ctx_h), total_rows, h, fc_k_loc, false)?;
            }
        }
        if let Some(tp) = &target.tp {
            tp.x.all_reduce(&self.dev, self.k.stream.get(), dp(&dws.ctx_h), total_rows * h)?;
        }
        self.k.launch(
            "g4_rmsnorm",
            (total_rows as u32, 1, 1), (256, 1, 1), 0,
            KArgs::new().v(dp(&dws.ctx_h)).v(dp(&self.hidden_norm)).v(dp(&dws.normed)).v(0u64)
                .v(total_rows as i32).v(h as i32).v(eps),
        )?;

        // Project context K/V into each draft layer's contiguous multi-lane KV ring
        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(wk), Some(wv)) = (layer.wk.as_nvfp4(), layer.wv.as_nvfp4()) {
                let x = Act { ptr: DevPtr(dp(&dws.normed)), dtype: ActDtype::Bf16, rows: total_rows, cols: h, ld: h };
                let yk = Act { ptr: DevPtr(dp(&dws.k_buf)), dtype: ActDtype::F32, rows: total_rows, cols: hs.kv_dim(), ld: hs.kv_dim() };
                let yv = Act { ptr: DevPtr(dp(&dws.v_buf)), dtype: ActDtype::F32, rows: total_rows, cols: hs.kv_dim(), ld: hs.kv_dim() };
                G4Linear::run_nvfp4_group(self.k, &[wk, wv], &x, &[&yk, &yv], nv4_sc)?;
            } else {
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.wk.bf16_ptr()?, dp(&dws.k_buf), total_rows, hs.kv_dim(), h, false)?;
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.wv.bf16_ptr()?, dp(&dws.v_buf), total_rows, hs.kv_dim(), h, false)?;
            }
            self.k.launch(
                qk_kern,
                (hs.nkv as u32, total_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new()
                    .v(0u64).v(dp(&dws.k_buf)).v(dp(&dws.v_buf))
                    .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&self.inv_freq))
                    .v(dp(&dws.row_pos)).v(dp(&dws.row_lane))
                    .v(dp(&dkv.ctx_k[li])).v(dp(&dkv.ctx_v[li]))
                    .v(total_rows as i32).v(0i32).v(hs.nkv as i32)
                    .v(dkv.ctx_cap as i32).v(1i32).v(eps),
            )?;
        }
        for &(lane, _, n_rows, pos0) in spans {
            dkv.ctx_len[lane] = pos0 + n_rows;
        }
        Ok(())
    }

    /// Convenience single-lane tap ingest wrapper.
    pub fn ingest_taps(
        &self,
        target: &G4Model,
        tws: &mut G4Work,
        dws: &mut DFlashWork,
        dkv: &mut DFlashKvPool,
        lane: usize,
        n_rows: usize,
        pos0: usize,
    ) -> Result<()> {
        self.ingest_taps_batch(target, tws, dws, dkv, &[(lane, 0, n_rows, pos0)])
    }

    /// Pure-PTX graph-capturable draft forward body for `n_lanes` lanes × `b` tokens (`n_lanes * b <= 32`)
    /// ending with `target.norm_and_lm_head` on all `n_lanes * (b - 1)` draft rows!
    fn launch_draft_body(
        &self,
        target: &G4Model,
        tws: &G4Work,
        dws: &DFlashWork,
        dkv: &DFlashKvPool,
        n_lanes: usize,
        b: usize,
    ) -> Result<()> {
        let total_rows = n_lanes * b;
        let h = self.cfg.hidden_size;
        let hs = self.rank.heads;
        let inner = self.rank.inner();
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let qk_kern = if self.cfg.head_dim == 128 { "g4_dflash_qk_rope_batch_hd128" } else { "g4_dflash_qk_rope_batch_hd256" };
        let attn_kern = if self.cfg.head_dim == 128 { "g4_dflash_attn_batch_hd128" } else { "g4_dflash_attn_batch_hd256" };

        self.k.launch(
            "g4_embed_scale",
            (h.div_ceil(256) as u32, total_rows as u32, 1), (256, 1, 1), 0,
            KArgs::new()
                .v(dp(&target.embed_tokens)).v(dp(&dws.tok_ids)).v(dp(&dws.blk_h))
                .v(total_rows as i32).v(h as i32).v(target.cfg.text.embed_scale()),
        )?;

        let nv4_sc = Scratch { ptr: DevPtr(dp(&dws.nv4_scratch)), bytes: dws.nv4_scratch.len() };

        for (li, layer) in self.layers.iter().enumerate() {
            self.k.launch(
                "g4_rmsnorm",
                (total_rows as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&dws.blk_h)).v(dp(&layer.input_norm)).v(dp(&dws.normed)).v(0u64)
                    .v(total_rows as i32).v(h as i32).v(eps),
            )?;
            if let (Some(wq), Some(wk), Some(wv)) = (layer.wq.as_nvfp4(), layer.wk.as_nvfp4(), layer.wv.as_nvfp4()) {
                let x = Act { ptr: DevPtr(dp(&dws.normed)), dtype: ActDtype::Bf16, rows: total_rows, cols: h, ld: h };
                let yq = Act { ptr: DevPtr(dp(&dws.q_buf)), dtype: ActDtype::F32, rows: total_rows, cols: hs.q_dim(), ld: hs.q_dim() };
                let yk = Act { ptr: DevPtr(dp(&dws.k_buf)), dtype: ActDtype::F32, rows: total_rows, cols: hs.kv_dim(), ld: hs.kv_dim() };
                let yv = Act { ptr: DevPtr(dp(&dws.v_buf)), dtype: ActDtype::F32, rows: total_rows, cols: hs.kv_dim(), ld: hs.kv_dim() };
                G4Linear::run_nvfp4_group(self.k, &[wq, wk, wv], &x, &[&yq, &yk, &yv], nv4_sc)?;
            } else {
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.wq.bf16_ptr()?, dp(&dws.q_buf), total_rows, hs.q_dim(), h, false)?;
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.wk.bf16_ptr()?, dp(&dws.k_buf), total_rows, hs.kv_dim(), h, false)?;
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.wv.bf16_ptr()?, dp(&dws.v_buf), total_rows, hs.kv_dim(), h, false)?;
            }
            self.k.launch(
                qk_kern,
                ((hs.nq + hs.nkv) as u32, total_rows as u32, 1), (32, 1, 1), 0,
                KArgs::new()
                    .v(dp(&dws.q_buf)).v(dp(&dws.k_buf)).v(dp(&dws.v_buf))
                    .v(dp(&layer.q_norm)).v(dp(&layer.k_norm)).v(dp(&self.inv_freq))
                    .v(dp(&dws.row_pos)).v(dp(&dws.row_lane))
                    .v(0u64).v(0u64)
                    .v(total_rows as i32).v(hs.nq as i32).v(hs.nkv as i32)
                    .v(0i32).v(0i32).v(eps),
            )?;
            let use_tc128 = self.cfg.head_dim == 128
                && hs.nkv > 0
                && hs.nq % hs.nkv == 0
                && (64 % (hs.nq / hs.nkv) == 0);
            let tc_max_sp = if use_tc128 {
                let sp_o = tws.part_o.len() / (total_rows * hs.q_dim()).max(1);
                let sp_l = tws.part_lse.len() / (total_rows * hs.nq * 2).max(1);
                sp_o.min(sp_l).min(24)
            } else {
                0
            };
            if tc_max_sp >= 1 {
                let g = hs.nq / hs.nkv;
                let tile_rows = (1..=(64 / g).min(b)).rev().find(|&tr| b % tr == 0).unwrap_or(1);
                let n_x = total_rows.div_ceil(tile_rows);
                let n_splits = 48usize.div_ceil(n_x * hs.nkv).clamp(1, tc_max_sp);
                self.k.launch(
                    "g4_dflash_attn_tc_hd128",
                    (n_x as u32, hs.nkv as u32, n_splits as u32), (128, 1, 1), 16_384,
                    KArgs::new()
                        .v(dp(&dws.q_buf)).v(dp(&dkv.ctx_k[li])).v(dp(&dkv.ctx_v[li]))
                        .v(dp(&dws.k_buf)).v(dp(&dws.v_buf))
                        .v(dp(&dws.row_lane)).v(dp(&dws.lane_ctx_lo)).v(dp(&dws.lane_ctx_len))
                        .v(dp(&tws.part_o)).v(dp(&tws.part_lse))
                        .v(total_rows as i32).v(b as i32).v(tile_rows as i32)
                        .v(hs.nq as i32).v(hs.nkv as i32).v(dkv.ctx_cap as i32)
                        .v(n_splits as i32).v(scale),
                )?;
                self.k.launch(
                    "g4_attn_combine_hd128",
                    (hs.nq as u32, total_rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&tws.part_o)).v(dp(&tws.part_lse)).v(dp(&dws.attn_out))
                        .v(total_rows as i32).v(hs.nq as i32).v(n_splits as i32),
                )?;
            } else {
                self.k.launch(
                    attn_kern,
                    (hs.nq as u32, total_rows as u32, 1), (32, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&dws.q_buf)).v(dp(&dkv.ctx_k[li])).v(dp(&dkv.ctx_v[li]))
                        .v(dp(&dws.k_buf)).v(dp(&dws.v_buf))
                        .v(dp(&dws.row_lane)).v(dp(&dws.lane_ctx_lo)).v(dp(&dws.lane_ctx_len))
                        .v(dp(&dws.attn_out))
                        .v(total_rows as i32).v(b as i32)
                        .v(hs.nq as i32).v(hs.nkv as i32).v(dkv.ctx_cap as i32).v(scale),
                )?;
            }
            // Direct F32 -> NVFP4 OMMA or F32 -> BF16 GEMM (zero intermediate DRAM cast!)
            match &layer.wo {
                DraftLin::Nvfp4(wo) => {
                    let x = Act { ptr: DevPtr(dp(&dws.attn_out)), dtype: ActDtype::F32, rows: total_rows, cols: hs.q_dim(), ld: hs.q_dim() };
                    let y = Act { ptr: DevPtr(dp(&dws.sub_out)), dtype: ActDtype::F32, rows: total_rows, cols: h, ld: h };
                    G4Linear::run_nvfp4_group(self.k, &[wo], &x, &[&y], nv4_sc)?;
                }
                DraftLin::Bf16(wo) => {
                    self.k.bf16_gemm_auto(dp(&dws.attn_out), dp(wo), dp(&dws.sub_out), total_rows, h, hs.q_dim(), true)?;
                }
            }
            if let Some(tp) = &target.tp {
                tp.x.all_reduce(&self.dev, self.k.stream.get(), dp(&dws.sub_out), total_rows * h)?;
            }
            if let Some(conv) = &layer.attn_conv {
                self.k.bf16_gemm_auto(dp(&dws.sub_out), dp(&conv.kernel_projection), dp(&dws.conv_dyn), total_rows, conv.proj_out, h, true)?;
                self.k.launch(
                    "g4_dflash2_conv_batch",
                    (h.div_ceil(256) as u32, total_rows as u32, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&dws.sub_out)).v(dp(&conv.base_kernel)).v(dp(&dws.conv_dyn)).v(dp(&dws.conv_tmp))
                        .v(total_rows as i32).v(b as i32).v(h as i32).v(self.cfg.conv_group_size.max(1) as i32),
                )?;
                self.k.launch(
                    "g4_dflash_res_add",
                    ((total_rows * h).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&dws.blk_h)).v(dp(&dws.conv_tmp)).v((total_rows * h) as i32),
                )?;
            } else {
                self.k.launch(
                    "g4_dflash_res_add",
                    ((total_rows * h).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&dws.blk_h)).v(dp(&dws.sub_out)).v((total_rows * h) as i32),
                )?;
            }

            // MLP (SwiGLU -> w_down; NVFP4 fuses gate+up into ONE launch and SiLU+quant into down!)
            self.k.launch(
                "g4_rmsnorm",
                (total_rows as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&dws.blk_h)).v(dp(&layer.post_attn_norm)).v(dp(&dws.normed)).v(0u64)
                    .v(total_rows as i32).v(h as i32).v(eps),
            )?;
            if let (Some(wg), Some(wu)) = (layer.w_gate.as_nvfp4(), layer.w_up.as_nvfp4()) {
                let x = Act { ptr: DevPtr(dp(&dws.normed)), dtype: ActDtype::Bf16, rows: total_rows, cols: h, ld: h };
                let yg = Act { ptr: DevPtr(dp(&dws.gate_buf)), dtype: ActDtype::F32, rows: total_rows, cols: inner, ld: inner };
                let yu = Act { ptr: DevPtr(dp(&dws.up_buf)), dtype: ActDtype::F32, rows: total_rows, cols: inner, ld: inner };
                G4Linear::run_nvfp4_group(self.k, &[wg, wu], &x, &[&yg, &yu], nv4_sc)?;
            } else {
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.w_gate.bf16_ptr()?, dp(&dws.gate_buf), total_rows, inner, h, false)?;
                self.k.bf16_gemm_auto(dp(&dws.normed), layer.w_up.bf16_ptr()?, dp(&dws.up_buf), total_rows, inner, h, false)?;
            }
            match &layer.w_down {
                DraftLin::Nvfp4(wd) => {
                    let y = Act { ptr: DevPtr(dp(&dws.sub_out)), dtype: ActDtype::F32, rows: total_rows, cols: h, ld: h };
                    wd.run_nvfp4_silu_down(self.k, dp(&dws.gate_buf), dp(&dws.up_buf), total_rows, &y, nv4_sc)?;
                }
                DraftLin::Bf16(wd) => {
                    self.k.launch(
                        "g4_dflash_silu_mul",
                        ((total_rows * inner).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                        KArgs::new().v(dp(&dws.gate_buf)).v(dp(&dws.up_buf)).v(dp(&dws.act_bf16)).v(total_rows as i32).v(inner as i32),
                    )?;
                    self.k.bf16_gemm_auto(dp(&dws.act_bf16), dp(wd), dp(&dws.sub_out), total_rows, h, inner, false)?;
                }
            }
            if let Some(tp) = &target.tp {
                tp.x.all_reduce(&self.dev, self.k.stream.get(), dp(&dws.sub_out), total_rows * h)?;
            }
            if let Some(conv) = &layer.mlp_conv {
                self.k.bf16_gemm_auto(dp(&dws.sub_out), dp(&conv.kernel_projection), dp(&dws.conv_dyn), total_rows, conv.proj_out, h, true)?;
                self.k.launch(
                    "g4_dflash2_conv_batch",
                    (h.div_ceil(256) as u32, total_rows as u32, 1), (256, 1, 1), 0,
                    KArgs::new()
                        .v(dp(&dws.sub_out)).v(dp(&conv.base_kernel)).v(dp(&dws.conv_dyn)).v(dp(&dws.conv_tmp))
                        .v(total_rows as i32).v(b as i32).v(h as i32).v(self.cfg.conv_group_size.max(1) as i32),
                )?;
                self.k.launch(
                    "g4_dflash_res_add",
                    ((total_rows * h).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&dws.blk_h)).v(dp(&dws.conv_tmp)).v((total_rows * h) as i32),
                )?;
            } else {
                self.k.launch(
                    "g4_dflash_res_add",
                    ((total_rows * h).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                    KArgs::new().v(dp(&dws.blk_h)).v(dp(&dws.sub_out)).v((total_rows * h) as i32),
                )?;
            }
        }

        // Extract non-anchor draft rows (`n_lanes * (b - 1)`) and project through target vocab-parallel lm_head!
        let n_draft_tot = n_lanes * (b - 1);
        let head_in_ptr = if n_lanes == 1 {
            dp(&dws.blk_h) + (h * 4) as u64
        } else {
            self.k.launch(
                "g4_dflash_extract_draft_hidden",
                (h.div_ceil(256) as u32, n_draft_tot as u32, 1), (256, 1, 1), 0,
                KArgs::new().v(dp(&dws.blk_h)).v(dp(&dws.draft_out_h)).v(n_lanes as i32).v(b as i32).v(h as i32),
            )?;
            dp(&dws.draft_out_h)
        };
        if let Some(ref dhead) = self.draft_lm_head {
            self.k.launch(
                "g4_rmsnorm",
                (n_draft_tot as u32, 1, 1), (256, 1, 1), 0,
                KArgs::new().v(head_in_ptr).v(dp(&self.final_norm)).v(dp(&tws.normed)).v(0u64)
                    .v(n_draft_tot as i32).v(h as i32).v(eps),
            )?;
            let hn = Act { ptr: DevPtr(dp(&tws.normed)), dtype: ActDtype::Bf16, rows: n_draft_tot, cols: h, ld: h };
            let lg = Act { ptr: DevPtr(dp(&tws.logits)), dtype: ActDtype::F32, rows: n_draft_tot, cols: target.rank.vn, ld: target.rank.vn };
            G4Linear::run_nvfp4_group(self.k, &[dhead], &hn, &[&lg], nv4_sc)
        } else {
            target.norm_and_lm_head(tws, head_in_ptr, dp(&self.final_norm), n_draft_tot, eps)
        }
    }

    /// Run one CUDA-Graphed batched block-diffusion draft pass across `1..=8` concurrent lanes
    /// (`specs` = `(lane, anchor_tok, pos0, samp0)`), each proposing `block_size - 1` tokens
    /// (`specs.len() * block_size <= 32`) using coupled Gumbel-Max for 100% lossless speculation!
    pub fn draft_lanes(
        &self,
        target: &G4Model,
        tws: &mut G4Work,
        dws: &mut DFlashWork,
        dkv: &DFlashKvPool,
        specs: &[(usize, u32, usize, SampleParams)],
        block_size: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.k.bind_ctx()?;
        let n_lanes = specs.len();
        let b = block_size.clamp(2, self.cfg.block_size);
        let total_rows = n_lanes * b;
        ensure!(n_lanes >= 1 && total_rows <= 32, "gemma4 draft_lanes: {n_lanes} x {b} = {total_rows} > 32");

        let mut h_ids = Vec::with_capacity(total_rows);
        let mut h_pos = Vec::with_capacity(total_rows);
        let mut h_lane = Vec::with_capacity(total_rows);
        let mut h_lo = vec![0i32; dkv.max_lanes];
        let mut h_len = vec![0i32; dkv.max_lanes];
        for l in 0..dkv.max_lanes {
            h_len[l] = dkv.ctx_len[l] as i32;
            h_lo[l] = dkv.ctx_len[l].saturating_sub(self.cfg.sliding_window) as i32;
        }
        let mut all_params = Vec::with_capacity(n_lanes * (b - 1));
        for &(lane, anchor, pos0, samp) in specs {
            ensure!(lane < dkv.max_lanes);
            h_ids.push(anchor);
            h_pos.push(pos0 as i32);
            h_lane.push(lane as i32);
            for j in 1..b {
                h_ids.push(self.cfg.mask_token_id);
                h_pos.push((pos0 + j) as i32);
                h_lane.push(lane as i32);
                all_params.push(SampleParams {
                    temperature: samp.temperature,
                    top_p: samp.top_p,
                    top_k: samp.top_k,
                    seed: samp.seed.wrapping_add((j - 1) as u64),
                });
            }
        }

        let slot = tws.pacer.next_slot();
        tws.pacer.upload_tok_ids(self.k, slot, &h_ids, dp(&dws.tok_ids))?;
        tws.pacer.upload_row_pos(self.k, slot, &h_pos, dp(&dws.row_pos))?;
        tws.pacer.upload_row_lane(self.k, slot, &h_lane, dp(&dws.row_lane))?;
        tws.pacer.upload_dflash_ctx(self.k, &h_lo, &h_len, dp(&dws.lane_ctx_lo), dp(&dws.lane_ctx_len))?;

        let key = (n_lanes, b);
        let st = self.k.stream.get();
        let mut launched_graph = false;
        if dws.graphs.failed.is_none() {
            if let Some(&exec) = dws.graphs.map.get(&key) {
                let r = unsafe { sys::cuGraphLaunch(exec, st) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "gemma4 dflash cuGraphLaunch: {r:?}");
                dws.graphs.replays += 1;
                launched_graph = true;
            } else if !dws.graphs.seen.insert(key) {
                self.k.sync()?;
                let mut graph: sys::CUgraph = std::ptr::null_mut();
                let r0 = unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) };
                let res = if r0 != sys::CUresult::CUDA_SUCCESS {
                    Err(anyhow!("dflash cuStreamBeginCapture: {r0:?}"))
                } else {
                    self.launch_draft_body(target, tws, dws, dkv, n_lanes, b)
                };
                let r1 = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
                if let Err(e) = res.and_then(|_| if r1 == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(anyhow!("dflash cuStreamEndCapture: {r1:?}")) }) {
                    if !graph.is_null() { unsafe { sys::cuGraphDestroy(graph); } }
                    dws.graphs.failed = Some(format!("{e:#}"));
                } else {
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                    unsafe { sys::cuGraphDestroy(graph); }
                    if ri == sys::CUresult::CUDA_SUCCESS {
                        dws.graphs.map.insert(key, exec);
                        dws.graphs.captures += 1;
                        let rl = unsafe { sys::cuGraphLaunch(exec, st) };
                        ensure!(rl == sys::CUresult::CUDA_SUCCESS, "gemma4 dflash cuGraphLaunch: {rl:?}");
                        dws.graphs.replays += 1;
                        launched_graph = true;
                    } else {
                        dws.graphs.failed = Some(format!("dflash cuGraphInstantiate: {ri:?}"));
                    }
                }
            }
        }
        if !launched_graph {
            self.launch_draft_body(target, tws, dws, dkv, n_lanes, b)?;
        }

        let flat = target.sample(tws, &all_params)?;
        let per = b - 1;
        Ok(flat.chunks(per).map(|c| c.to_vec()).collect())
    }

    /// Convenience single-lane draft pass wrapper.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        target: &G4Model,
        tws: &mut G4Work,
        dws: &mut DFlashWork,
        dkv: &DFlashKvPool,
        lane: usize,
        anchor_tok: u32,
        pos0: usize,
        block_size: usize,
        samp: SampleParams,
    ) -> Result<Vec<u32>> {
        let mut v = self.draft_lanes(target, tws, dws, dkv, &[(lane, anchor_tok, pos0, samp)], block_size)?;
        Ok(v.pop().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zlab_cfg() -> DFlashConfig {
        let zlab = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": 16,
            "dflash_config": { "mask_token_id": 4, "target_layer_ids": [1, 12, 23, 35, 46, 57] },
            "hidden_size": 5376, "intermediate_size": 10752, "num_hidden_layers": 5,
            "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
            "sliding_window": 2048, "rope_theta": 1000000
        });
        DFlashConfig::from_json(&zlab).unwrap()
    }

    fn rh_cfg() -> DFlashConfig {
        let rh = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "aux_hidden_state_layer_ids": [1, 17, 29, 47, 59],
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 4, "selector_rank": 256, "selector_top_k": 16,
            "sliding_window_non_causal": true, "speculators_model_type": "dflash2",
            "transformer_layer_config": {
                "hidden_size": 5376, "intermediate_size": 21504, "num_hidden_layers": 5,
                "num_attention_heads": 32, "num_key_value_heads": 16, "head_dim": 256,
                "sliding_window": 2048, "rope_parameters": { "rope_theta": 10000.0 }
            }
        });
        DFlashConfig::from_json(&rh).unwrap()
    }

    #[test]
    fn parses_both_zlab_dflash_and_redhatai_dflash2_configs() {
        let c1 = zlab_cfg();
        assert_eq!(c1.kind, DraftKind::DFlash);
        assert_eq!(c1.block_size, 16);
        assert_eq!(c1.num_draft_tokens(), 15);
        assert_eq!(c1.target_layer_ids, vec![1, 12, 23, 35, 46, 57]);
        assert_eq!(c1.head_dim, 128);

        let c2 = rh_cfg();
        assert_eq!(c2.kind, DraftKind::DFlash2);
        assert_eq!(c2.block_size, 8);
        assert_eq!(c2.num_draft_tokens(), 7);
        assert_eq!(c2.target_layer_ids, vec![1, 17, 29, 47, 59]);
        assert_eq!(c2.head_dim, 256);
        assert_eq!(c2.selector_rank, 256);
    }

    #[test]
    fn dflash_and_dflash2_shard_cleanly_across_all_6_velo_fabric_worlds() {
        let zlab_26b = DFlashConfig::from_json(&serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": 16,
            "dflash_config": { "mask_token_id": 4, "target_layer_ids": [1, 6, 11, 17, 22, 27] },
            "hidden_size": 2816, "intermediate_size": 5632, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "sliding_window": 2048, "rope_theta": 1000000
        })).unwrap();
        for cfg in [zlab_cfg(), rh_cfg(), zlab_26b] {
            for &w in &SUPPORTED_WORLDS {
                let mut sum_q = 0usize;
                let mut sum_inner = 0usize;
                let mut sum_fc_k = 0usize;
                let mut prev_fc_end = 0usize;
                for r in 0..w {
                    let dr = DraftRank::new(r, w, &cfg).unwrap();
                    assert_eq!(dr.heads.q_dim() % 128, 0);
                    assert_eq!(dr.heads.kv_dim() % 128, 0);
                    assert_eq!(dr.inner() % 64, 0);
                    assert_eq!(dr.c0 % 64, 0);
                    assert_eq!(dr.fc_k0, prev_fc_end);
                    assert_eq!(dr.fc_k0 % 64, 0);
                    assert_eq!(dr.fc_k_loc() % 64, 0);
                    assert!(dr.fc_k_loc() > 0);
                    assert!(!dr.heads.kv_replicated, "{:?} w={w} should have zero KV replication", cfg.kind);
                    sum_q += dr.heads.nq;
                    sum_inner += dr.inner();
                    sum_fc_k += dr.fc_k_loc();
                    prev_fc_end = dr.fc_k1;
                }
                assert_eq!(sum_q, cfg.num_attention_heads);
                assert_eq!(sum_inner, cfg.intermediate_size);
                assert_eq!(sum_fc_k, cfg.target_layer_ids.len() * cfg.hidden_size);
            }
        }
    }

    #[test]
    fn greedy_accept_exact_counts_prefix_and_bonus() {
        assert_eq!(accept_greedy(&[10, 20, 30], &[10, 20, 99, 40]), (2, 99));
        assert_eq!(accept_greedy(&[10, 20, 30], &[10, 20, 30, 40]), (3, 40));
        assert_eq!(accept_greedy(&[10, 20, 30], &[77, 20, 30, 40]), (0, 77));
    }
}
