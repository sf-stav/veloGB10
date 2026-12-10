//! `dflash2` — the incoai/Qwen3.8-27B-DFlash2 block speculator substrate (post-pivot B8 target).
//!
//! This module family is the CPU-first, reference-exact implementation of the DFlash2 anatomy.
//! It is NOT `src/dspark/` (the parked RadixArk anatomy — S2) and NOT `src/dflash.rs` (the
//! Hy3-DFlash-B8 GPU drafter); both are precedent for PORT DISCIPLINE only (risk R9: three
//! distinct "dspark/dflash" names already; this one is `dflash2` everywhere).
//!
//! Contents (S2F session, per `PLAN/B8_S2F_WORKDOC.md`):
//!   * [`oracle`]  — the reference-exact CPU f32 oracle for one full DFlash2 speculation round,
//!     exposed PIECEWISE so S3F–S5F kernels can diff against each piece.
//!   * [`synth`]   — deterministic synthetic-weight generator + the target-borrowed
//!     embed/head/tap tables (fixed seeds; the golden harness ports the same algorithm).
//!   * [`load`]    — the REAL artifact loader + inventory/shape/dtype/sha256 assertions
//!     (`--probe-dflash2`).
//!
//! The anatomy constants below are the single source of truth for the exact 81-tensor inventory
//! and its param reconciliation (parsed from the REAL safetensors header = exactly
//! 1,924,404,480 params). Binding semantics: `ref/dflash/dflash/model.py` (the vendor
//! reference; where docs disagree, the code wins — see the oracle's DECISIONS ledger).

use std::sync::atomic::{AtomicUsize, Ordering};

pub mod oracle;
pub mod synth;
pub mod load;
pub mod mirror;
pub mod gpu;
pub mod capture;
pub mod round;
pub mod stepdump;

// DFLASH2-GEN: the artifact geometry module (installed from the draft config.json at load;
// the consts below remain the 27B default and the source of Geom::default()).
pub mod geom;
pub use geom::{
    geom, install_geom, install_geom_from_dir, pin_geom, geom_from_config_json, Geom,
    hidden, num_heads, num_kv_heads, head_dim, inter, vocab, n_layers, mask_token_id,
    rope_theta, rms_eps, max_positions, sliding_window, is_causal, conv_kernel, conv_group,
    conv_groups, selector_rank, selector_top_k, n_taps, tap_layers, tap_concat_dim,
    n_tensors, n_params, num_target_layers, max_ctx_safe, inventory_geom, reconcile_params_geom,
    is_dwarp_v1, is_dwarp_v3, trunk_hidden, is_narrow_spec, delta_rank, max_block_size, is_dwarp_v1_dir, is_dwarp_v2_dir,
};

// ---------------------------------------------------------------------------
// Anatomy constants (config.json + parsed safetensors header + model.py — verified 2026-08-19).
//
// DFLASH2-GEN: these are the 27B artifact DEFAULTS (Geom::default); the LIVE values are
// the geom() accessors above, installed from the draft dir's config.json by the loader.
// ---------------------------------------------------------------------------

/// Hidden size of the draft backbone and the tap projection output.
pub const HIDDEN: usize = 5120;
/// Query heads (GQA).
pub const NUM_HEADS: usize = 32;
/// KV heads (GQA) — 8 KV heads shared by the 32 Q heads (4:1).
pub const NUM_KV_HEADS: usize = 8;
/// Per-head dimension (full rotary — no partial_rotary_factor; rope_type "default").
pub const HEAD_DIM: usize = 128;
/// SwiGLU intermediate size (target-sized).
pub const INTER: usize = 17_408;
/// Number of draft-backbone layers (all `sliding_attention`).
pub const N_LAYERS: usize = 5;
/// Draft block length: anchor + 7× MASK = 8 positions, 7 draft tokens in one forward.
/// This is the DEFAULT; the live value is [`block()`] (see `--df2-block 8|16`).
pub const BLOCK: usize = 8;
/// Bit layout of the packed `window_B` launch word shared with `gpu_kernels.cu`'s
/// `DF2_WB_SHIFT`/`DF2_WB_MASK`/`DF2_WB_CAUSAL`: `(causal << 30) | (window << SHIFT) | block`.
/// The low field MUST be wide enough for the block (16 needs 5 bits) or a block-16 launch
/// decodes B=0 and the band attention breaks. Bit 30 marks causal in-block masking
/// (`is_causal = true`, e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`). Keep in lockstep with the
/// `#define`s at the top of kernels/gpu_kernels.cu.
pub const DF2_WB_SHIFT: usize = 5;
pub const DF2_WB_CAUSAL: usize = 1 << 30;

/// The largest draft block this build supports. 16 is the verify ceiling (`gpu::MAX_VERIFY`):
/// a block-16 round emits anchor + 15 MASK and verifies 16 columns, which is exactly MAX_VERIFY.
/// Wider is refused at the CLI rather than silently falling to the prefill dequant path.
pub const MAX_BLOCK: usize = 16;

/// The process-wide DFlash2 draft block. Written ONCE from the resolved `--df2-block` before any
/// [`round::Df2Round`] is constructed, then read by every sizing and launch site in this module.
///
/// Why a process global rather than a field threaded through the round: the block appears in ~120
/// places across `round.rs`/`gpu.rs` (allocation sizes, launch dims, loop bounds, packed launch
/// words). A single accessor means there is no site that can disagree with the others, and with
/// the value left at 8 every allocation and launch is bit-for-bit today's — so block-8 serving
/// identity is structural, not something that has to be re-verified site by site.
static DF2_BLOCK: AtomicUsize = AtomicUsize::new(BLOCK);

/// The live draft block (8 by default, 16 under `--df2-block 16`). Always in `2..=MAX_BLOCK`.
#[inline]
pub fn block() -> usize {
    DF2_BLOCK.load(Ordering::Relaxed)
}

/// The live chain length = `block() - 1` (7 by default, 15 at block 16): the number of MASK rows
/// in the round, of draft tokens it emits, and of levels the selector walk runs.
#[inline]
pub fn levels() -> usize {
    block() - 1
}

/// The process-wide mask-row override switch (`--df2-mask-override on|off`, default ON).
/// ON: when the trunk's quantized mask-embedding row measures DAMAGED at round load
/// (rel-L2 > 0.25 vs the artifact's BF16 copy), the artifact row is staged and embedded
/// for every MASK position (`round::Df2Round::mask_row_check` / `embed_gather`).
/// OFF: the quantized row serves even when damaged — the measured A/B arm; one clear
/// log line, no refusal.
static MASK_OVERRIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The live mask-row override switch (true = engage the override when a row is DAMAGED).
#[inline]
pub fn mask_override() -> bool {
    MASK_OVERRIDE.load(Ordering::Relaxed)
}

/// Install the mask-row override switch. Written once, before any DFlash2 round is
/// constructed, from the resolved CLI flag (single-box/head) or the shipped TpConfig (node).
pub fn set_mask_override(on: bool) {
    MASK_OVERRIDE.store(on, Ordering::Relaxed);
}

/// Install the draft block. Idempotent for the same value; refuses anything outside 8 or 16.
/// Must be called before any DFlash2 round/buffer is constructed.
pub fn set_block(b: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        b == BLOCK || b == MAX_BLOCK,
        "--df2-block must be 8 or 16 (got {b}); 16 is the verify ceiling (MAX_VERIFY), and the \
         draft artifacts are block-agnostic so no re-bake is needed"
    );
    let prev = DF2_BLOCK.swap(b, Ordering::Relaxed);
    anyhow::ensure!(
        prev == BLOCK || prev == b,
        "df2 block already set to {prev}, cannot change to {b} after construction"
    );
    Ok(())
}

/// The MASK token id filling the 7 undrafted block positions (config `dflash_config`).
pub const MASK_TOKEN_ID: u32 = 248_070;
/// Vocabulary size (embed/lm_head are borrowed from the target at runtime; not in the checkpoint).
pub const VOCAB: usize = 248_320;
/// The TARGET trunk layers whose `hidden_states[l + 1]` outputs form the conditioning feature
/// (model.py:42 `extract_context_feature` with offset 1; config `target_layer_ids`).
pub const TAP_LAYERS: [usize; 5] = [5, 19, 33, 47, 61];
/// Concatenated tap dimension = 5 layers × hidden.
pub const TAP_CONCAT_DIM: usize = 5 * HIDDEN; // 25600
/// RoPE base (config `rope_parameters.rope_theta`), rope_type "default" → NO scaling factors.
pub const ROPE_THETA: f32 = 1e7;
/// Maximum RoPE positions (config `max_position_embeddings`).
pub const MAX_POSITIONS: usize = 262_144;
/// RMSNorm epsilon (config `rms_norm_eps`).
pub const RMS_EPS: f32 = 1e-6;
/// Sliding-window size on the context KV (config `sliding_window`; all 5 layers).
pub const SLIDING_WINDOW: usize = 2048;

/// S10R — window-bounded attention smem: the band kernels' scores region needs at most
/// `min(window + BLOCK, ntot)` slots (visit range [lo, ntot) spans <= window+B-1 entries;
/// PLAN/B8_S10R_DISSECTION.md §4). Constant at any ctx for window=SLIDING_WINDOW:
/// (128 + 2056 + 32) x 4 = 8,864 B — never approaches the 48 KiB dynamic default cap
/// (the old `(HEAD_DIM + ntot + 32) * 4` capped ctx at 12120).
pub fn band_smem(window: usize, _ntot: usize) -> usize {
    // FLASHNEXT-DF2-B (ISSUES work[112], 2026-10-23): ALWAYS the window bound, never
    // min(window+B, ntot). The kernel sizes its scores region from the ntot it READS
    // (`ntot_dev` on a replay), so a launch recorded at a small ntot inside a CUDA graph
    // (the EXL3 step graph records the greedy DF2 draft at the current context) under-sized
    // the dynamic smem for every later replay with a longer context: compute-sanitizer
    // "Invalid __shared__ write ... gqa_attn_band_ring_b" (PLAN/FLASHNEXT_DF2_MEMCHECK.txt).
    // (HEAD_DIM + window + B + 32) * 4 = 8,864 B at window 2048 / block 8 is the fixed,
    // ctx-independent bound the S10R comment always claimed; eager launches now carry the
    // same 8,864 B (bytes written by the kernel are unchanged — only the allocation grew).
    (HEAD_DIM + window + block() + 32) * 4
}
/// S10R (2026-08-21) — the SAFE absolute-context bound for the round is now the MODEL's
/// `max_position_embeddings` (262,144): the S10R window-bounding fix (`scores[j - lo]`,
/// `band_smem()` above — `PLAN/B8_S10R_DISSECTION.md` §4 + the Phase C gates) made the
/// band kernels' smem ctx-INDEPENDENT (8,864 B constant), so the old 12,120 ceiling is gone.
/// HISTORY (S10' §3, the pre-fix measurement, kept as provenance): the kernels used to size
/// their scores smem by ABSOLUTE ctx (`(HEAD_DIM + ntot + 32) * 4`, no opt-in => the 48 KiB
/// default cap) — bisect `/tmp/s10/ctx_bisect/results.txt`: seq 12120 PASSED (49,152 B),
/// seq 12121 FAILED (49,156 B, CUDA_ERROR_INVALID_VALUE at round.rs:1094); a 256K capture
/// would have needed ~1.049 MB/block — physically impossible (other implementations' dissected cubins
/// prove nobody stages O(ctx) scores: `PLAN/B8_S10R_DISSECTION.md` §2.2).
/// Above THIS bound the round's RoPE tables would exceed the model's trained positions —
/// the auto-fallback to MTP (main.rs `load_df2_round_dir`) remains the standing directive.
pub const MAX_CTX_SAFE: usize = MAX_POSITIONS;
/// Top-level `is_causal: false` — the explicit override (vLLM `test_dflash_causality.py`
/// resolution): every backbone layer is block-mask governed (non-causal); the window still applies.
pub const IS_CAUSAL: bool = false;
/// Dynamic-conv kernel size (config `conv_kernel_size`) — causal 2-tap.
pub const CONV_KERNEL: usize = 2;
/// Dynamic-conv channel group size (config `conv_group_size`) → 5120/16 = 320 groups.
pub const CONV_GROUP: usize = 16;
/// Dynamic-conv groups (= HIDDEN / CONV_GROUP).
pub const CONV_GROUPS: usize = HIDDEN / CONV_GROUP; // 320
/// Candidate-selector codebook/hidden-projection rank (config `selector_rank`).
pub const SELECTOR_RANK: usize = 256;
/// Candidate-selector top-k per position (config `selector_top_k`).
pub const SELECTOR_TOP_K: usize = 16;
/// Exact tensor count of the checkpoint: 5 layers × 15 + 6 global = 81.
///
/// RECONCILIATION (resolves the workdoc §2 "5×16 − log" overcount note): the workdoc's per-layer
/// list SAID 16 but LISTED 15 unique names (it double-counted its own list). The parsed real
/// header has exactly 15 per layer (q/o/k/v proj, q/k norm, input/post LN, gate/up/down,
/// attention_conv.{base_kernel, kernel_projection.weight}, mlp_conv.{base_kernel,
/// kernel_projection.weight}) × 5 = 75, plus 6 globals (fc.weight, hidden_norm.weight,
/// norm.weight, candidate_selector.{hidden_projection.weight, predecessor_codebook,
/// successor_codebook}) = 81. No names are shared and no proj is absent.
pub const N_TENSORS: usize = 81;
/// Exact parameter count of the checkpoint (parsed header sum; loader + generator both assert).
pub const N_PARAMS: u64 = 1_924_404_480;

/// The published sha256 of the REAL `model.safetensors` (HF LFS oid; staged copy verified).
/// Owner-validated 2026-10-18: the RTN-calibrated draft
/// (`maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal`) is the production artifact; repinned to it.
/// Previous (pre-RTNcal staged copy): 67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c
/// (boot with `--sha256 <hex>` to use that or any other owner-verified variant).
pub const REAL_SHA256: &str = "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c";
/// Owner-validated 2026-10-18: the RTN-calibrated export (maurienne-ai/…-RTNcal) is a
/// second accepted artifact (the ModelOpt loader branch reads it); listed, not primary.
pub const RTNCAL_SHA256: &str = "2228b9b22e93a88d84556419c879448ab6c490ae65c4c0b166f4962190ddbf26";
/// Every owner-validated draft artifact hash; the loader accepts any of these (or an
/// explicit --sha256 override) — repinning must never orphan a validated artifact.
/// ORNITH15 (2026-10-23): the incoai/Ornith-1.5-122B-DFlash2 draft (hidden 3072, 6 layers,
/// 8 taps, block 16; owner-booted 2026-10-21/22 per PLAN/ORNITH15_DFLASH2_FINDINGS_2026-10-22.md).
/// `incoai/Qwen3.8-Flash-Next-DFlash2` — the Flash-Next drafter (603,065,600 params BF16,
/// 81 tensors, taps [5,15,25,35,45], hidden 2560, rope 1e4, mask 248077). Header-verified
/// 2026-10-23 at FLASHNEXT-DF2 Phase 0.
pub const FLASHNEXT_SHA256: &str =
    "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f";

pub const ORNITH_SHA256: &str =
    "448fed97ee07d1bd2ab2550231ceeb6272f7c846903bac46060757757227b05f";
/// `RadixArk/Qwen4-35B-A3B-Dflash2` — the Qwen4-35B-A3B causal block-8 drafter
/// (395,158,784 params BF16, 81 tensors, taps [19,23,27,31,35], hidden 2048, heads 16/2,
/// inter 6144, rope 1e7, mask 248077, is_causal=true). Header-verified 2026-12-04.
pub const QWEN4_35B_SHA256: &str =
    "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d";
/// `Qwen4-35B-A3B-DotH-DWarp-v1` — the Qwen4-35B-A3B causal block-16 DWarp-v1 drafter
/// (400,706,865 params BF16, 97 tensors, taps [19,23,27,31,35], hidden 2048, heads 16/2,
/// inter 6144, rope 1e7, mask 248077, is_causal=true, top-64 shortlist, sampler conditioning,
/// Carry-Over Draft Edit, late-depth pair-gate, calibrated conf_head). Header-verified 2026-12-04.
pub const QWEN4_35B_DWARP_V1_SHA256: &str =
    "c593f27da6d88b184003b49014606107d931485b778571d8722eb9e142da6a76";
/// `doth4580/Qwen4-35B-A3B-DotH-DWarp-v2` — the Qwen4-35B-A3B causal block-16 DWarp-v2 drafter
/// (400,706,865 params BF16, exact 97-tensor `qwen4-dwarp-v1` contract; 200M 6-regime corpus,
/// real-rejection Carry-Over Edit, Branch-B Pivot-Tree supervision, ECE=0.021 conf_head).
/// Header-verified 2026-12-05.
pub const QWEN4_35B_DWARP_V2_SHA256: &str =
    "10fcdc13743424d216e887d6ed11a2cea6712ccddac36023b98ff452d3e8459d";
pub const KNOWN_SHA256: [&str; 7] = [
    REAL_SHA256,
    RTNCAL_SHA256,
    ORNITH_SHA256,
    FLASHNEXT_SHA256,
    QWEN4_35B_SHA256,
    QWEN4_35B_DWARP_V1_SHA256,
    QWEN4_35B_DWARP_V2_SHA256,
];

/// DWarp-v1 Carry-Over Draft Edit mode:
/// - `Off` (0, default): skips carry gather + 2048x2048 `edit_proj` GEMM (~0.5 ms/r saved).
/// - `Auto` (1): shortlist-gated carry-over (only carries `drafts[nacc+1..]` when `bonus` was in
///   the drafter's Top-4 shortlist at the rejected slot, filtering stale off-branch tails).
/// - `On` (2): unconditional carry-over of `drafts[nacc+1..]` on every partial rejection.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DwarpEditMode {
    Off = 0,
    Auto = 1,
    On = 2,
}

static DWARP_EDIT_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Global switch for DWarp-v1 per-step `conf_head` Adaptive Verify Depth (`--df2-adapt on|off`).
static DWARP_ADAPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Global switch for DWarp-v1 Adaptive 2-Branch Pivot-Tree (`--df2-tree-adapt on|off`, Tree-6 / Tree-8).
static DWARP_TREE_ADAPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Global switch for DWarp Pass-2 tiny `B=4` Pivot-Tree Branch B (`[anchor, B1, MASK, MASK]` + `commit_embed`).
static DWARP_TREE_PASS2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Global switch for Dual-Block Dynamic `B=8`/`B=16` draft graphs when `--df2-block 16` (default ON for DWarp).
static DWARP_DUAL_BLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

#[inline]
pub fn dwarp_edit_mode() -> DwarpEditMode {
    match DWARP_EDIT_MODE.load(Ordering::Relaxed) {
        1 => DwarpEditMode::Auto,
        2 => DwarpEditMode::On,
        _ => DwarpEditMode::Off,
    }
}

#[inline]
pub fn dwarp_edit_enabled() -> bool {
    dwarp_edit_mode() != DwarpEditMode::Off
}

pub fn set_dwarp_edit_mode(m: DwarpEditMode) {
    DWARP_EDIT_MODE.store(m as u8, Ordering::Relaxed);
}

pub fn set_dwarp_edit(on: bool) {
    set_dwarp_edit_mode(if on { DwarpEditMode::On } else { DwarpEditMode::Off });
}

#[inline]
pub fn dwarp_adapt_enabled() -> bool {
    DWARP_ADAPT.load(Ordering::Relaxed)
}

pub fn set_dwarp_adapt(on: bool) {
    DWARP_ADAPT.store(on, Ordering::Relaxed);
}

#[inline]
pub fn dwarp_tree_adapt_enabled() -> bool {
    DWARP_TREE_ADAPT.load(Ordering::Relaxed)
}

pub fn set_dwarp_tree_adapt(on: bool) {
    DWARP_TREE_ADAPT.store(on, Ordering::Relaxed);
}

#[inline]
pub fn dwarp_tree_pass2_enabled() -> bool {
    DWARP_TREE_PASS2.load(Ordering::Relaxed)
}

pub fn set_dwarp_tree_pass2(on: bool) {
    DWARP_TREE_PASS2.store(on, Ordering::Relaxed);
}

#[inline]
pub fn dwarp_dual_block_enabled() -> bool {
    DWARP_DUAL_BLOCK.load(Ordering::Relaxed)
}

pub fn set_dwarp_dual_block(on: bool) {
    DWARP_DUAL_BLOCK.store(on, Ordering::Relaxed);
}

/// Milestone 5 (Item #8): `--df2-cpa auto|on|off` — exact 64x64 all-pairs Viterbi (T==0) +
/// Backward Log-Sum-Exp CRF (T>0, 100% lossless Leviathan) selector walk.
/// `auto` enables CPA automatically on `qwen4-dwarp-v3` artifacts; `on` enables it on any
/// Top-64 DWarp artifact (including `DWarp-v2`).
pub fn dwarp_cpa_enabled() -> bool {
    match crate::opts::var(crate::opt!("df2-cpa")).ok().as_deref() {
        Some(v) if v.eq_ignore_ascii_case("on") || v == "1" || v.eq_ignore_ascii_case("true") => true,
        Some(v) if v.eq_ignore_ascii_case("off") || v == "0" || v.eq_ignore_ascii_case("false") => false,
        _ => is_dwarp_v3(),
    }
}

/// Milestone 5 (Item #8): `--df2-dfly2 auto|on|off` — QSA selected-KV sharing hook for `DWarp-v3`.
pub fn dwarp_dfly2_enabled() -> bool {
    match crate::opts::var(crate::opt!("df2-dfly2")).ok().as_deref() {
        Some(v) if v.eq_ignore_ascii_case("on") || v == "1" || v.eq_ignore_ascii_case("true") => true,
        Some(v) if v.eq_ignore_ascii_case("off") || v == "0" || v.eq_ignore_ascii_case("false") => false,
        _ => is_dwarp_v3(),
    }
}

/// The REAL artifact directory is USER-SUPPLIED (`--draft-dir`, mandatory on every DFlash2
/// path; owner rule 2026-08-23: no default, no fallback constant, a bad path stops the app).
/// A TP node never resolves a draft path at all — the head ships the artifact through the
/// cluster sync's content-addressed cache (cluster.rs `Msg::DraftManifest`) and rewrites the
/// shipped config's draft dir to the cache path, so nodes need NO local copy.

/// Default synthetic-artifact output directory (gitignored `tool_probe/` per the S2F prompt).
pub const DEFAULT_SYNTH_DIR: &str = "tool_probe/dflash2-synth";

/// The fixed generator seed for the synthetic artifact (deterministic by construction).
pub const SYNTH_SEED: u64 = 0xDF2A_2026_5DF2_0001;

/// The seed for the oracle's deterministic synthetic embed/head tables (the target-side tensors
/// the checkpoint deliberately omits — bound to the target at S4F). The golden harness
/// (`tool_probe/dflash2_golden.py`) ports this exact algorithm so oracle and reference see
/// bit-identical inputs.
pub const SYNTH_EMBED_HEAD_SEED: u64 = 0xDF2B_2026_E11B_0002;

/// The seed for the deterministic synthetic TAP hiddens (the trunk-captured conditioning feature;
/// stands in until S4F wires the real capture). Also ported by the golden harness.
pub const SYNTH_TAP_SEED: u64 = 0xDF2C_2026_7A95_0003;

/// The 81-tensor inventory in a FIXED, deterministic order (globals first, then layers 0..4),
/// listing the EXACT names parsed from the real safetensors header (8,928 header bytes).
///
/// Every tensor is BF16. Linears are `[out, in]`; norms `[n]`;
/// `{attention,mlp}_conv.base_kernel` is `[2 sides, kernel=2, hidden]`;
/// `{attention,mlp}_conv.kernel_projection.weight` is `[2*sides… = 2*kernel*groups, hidden]` =
/// `[1280, 5120]`; the selector codebooks are `nn.Embedding` tables `[vocab, rank]` stored WITHOUT
/// the `.weight` suffix (the reference's `from_pretrained` key_mapping adds it — model.py:633).
/// The inventory for the 27B default when nothing is installed; the GEOMETRY-DRIVEN
/// inventory (same builder, live dims) is `geom::inventory_geom(&geom())`.
pub fn inventory() -> Vec<(String, Vec<usize>)> {
    geom::inventory_geom(&geom())
}

/// Reconcile the inventory to the exact parameter count for the LIVE geometry.
pub fn reconcile_params() -> u64 {
    geom::reconcile_params_geom(&geom())
}
