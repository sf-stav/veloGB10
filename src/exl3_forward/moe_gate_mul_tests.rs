//! Host-side pin for `xq_moe_gate_mul`'s row contract (kernels/exl3_bench/03_gdn_router_dhead.cuh).
//!
//! The kernel has ONE width argument (`row640`) and uses it for three different things: the
//! live-element bound (`esel * w`), the row stride (`em = i / w`) and the gate/up half-stride
//! (`em*2*w + {0, w}`). The decode launcher once passed `m * mi` — the flat element count of the
//! step — where the kernel wants the per-ROW width `mi`. At `m == 1` the two spellings are the
//! same number, which is why batch-1 testing could not see it; at `m > 1` every row read its
//! `up` operand out of the next token's `gate` half and the m tokens of a slot shared one output
//! row. Prefill always passed `mi` and was correct, which is the other half of the tell.
//!
//! These tests emulate the index math on the host (the `prep128_emul` / `flash256_stage_tests`
//! style: the emulation is the kernel's arithmetic, nothing else) for the Qwen4-35B-A3B geometry
//! — mi = 512, emax = 8 — at m = 1 and m = 2.

use super::*;

const MI: usize = 512; // moe_intermediate_size (Qwen4-35B-A3B; 640 on Flash-Next)
const EMAX: usize = 8; // experts live per step (top-8)

/// The gate (0.25) half of every row carries the constant, the up half carries the fingerprint
/// `row as f32`, so an output element says which up element it consumed: out / silu(0.25).
fn silu32(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

/// y_gu as the grouped a1b3 kernel leaves it: `esel` rows of [gate(w) | up(w)].
fn y_gu_fingerprint(rows: usize, w: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * 2 * w];
    for r in 0..rows {
        for j in 0..w { y[r * 2 * w + j] = 0.25; }              // gate half
        for j in 0..w { y[r * 2 * w + w + j] = (r * w + j) as f32; } // up half (unique per element)
    }
    y
}

/// xq_moe_gate_mul's body, index math verbatim: for output element i, em = i / w, d = i - em*w,
/// `din[i] = silu(y[em*2w + d]) * y[em*2w + w + d]`, over the `esel * w` elements the grid covers.
fn gate_mul_emul(y_gu: &[f32], esel: usize, w: usize) -> Vec<f32> {
    let mut din = vec![0f32; esel * w];
    for i in 0..esel * w {
        let em = i / w;
        let d = i - em * w;
        din[i] = silu32(y_gu[em * 2 * w + d]) * y_gu[em * 2 * w + w + d];
    }
    din
}

/// The `up` element output i reads, as the kernel computes it.
fn up_index(i: usize, w: usize) -> usize {
    let em = i / w;
    em * 2 * w + w + (i - em * w)
}

#[test]
fn every_live_row_reads_its_own_gate_and_up_at_m1() {
    let m = 1usize;
    let (esel, w) = (EMAX * m, MI);
    let y = y_gu_fingerprint(esel, w);
    let din = gate_mul_emul(&y, esel, w);
    assert_eq!(din.len(), esel * MI, "din is one row of mi per (slot, token)");
    let s = silu32(0.25);
    for em in 0..esel {
        for d in 0..MI {
            assert_eq!(up_index(em * w + d, w), em * 2 * MI + MI + d, "row {em} up slot {d}");
            assert!((din[em * w + d] / s - (em * MI + d) as f32).abs() < 1e-3,
                    "row {em} col {d} must consume its own up element");
        }
    }
}

#[test]
fn every_live_row_reads_its_own_gate_and_up_at_m2() {
    let m = 2usize;
    let (esel, w) = (EMAX * m, MI);
    let y = y_gu_fingerprint(esel, w);
    let din = gate_mul_emul(&y, esel, w);
    assert_eq!(din.len(), esel * MI, "din is one row of mi per (slot, token)");
    let s = silu32(0.25);
    // Rows 0..8 are token 0's experts, 8..16 token 1's: each must map to its own output row
    // (din[em*mi .. em*mi+mi]) and its own [gate | up] pair (y rows em*2mi, em*2mi+1).
    for em in 0..esel {
        for d in 0..MI {
            assert_eq!(up_index(em * w + d, w), em * 2 * MI + MI + d, "row {em} up slot {d}");
            assert!((din[em * w + d] / s - (em * MI + d) as f32).abs() < 1e-3,
                    "row {em} col {d} must consume its own up element (up base {})", em * 2 * MI + MI);
        }
    }
    // token 1's first row is not token 0's: the two halves are disjoint in y and in din
    assert_ne!(up_index(8 * MI, w), up_index(0, w));
    // tolerance, not exact: din holds f16-quantised products, so the division back out lands a few
    // ulp short of the integer seed (4094.9998 for 4095). The claim is the ROW, not the precision.
    assert!((din[8 * MI - 1] / s - (8 * MI - 1) as f32).abs() < 1e-2, "token 0s last row ends where its up ends");
}

/// The regression itself: the width the decode launcher used to pass (`m * mi`) is not the row
/// width, and at m = 2 it makes every token read history that belongs to another token.
#[test]
fn the_flat_m_times_mi_width_breaks_the_m2_mapping() {
    let m = 2usize;
    let flat = m * MI;
    // (a) the first element of row 0: correct up = MI; flat-width up = 2*MI, i.e. token 1's gate.
    assert_eq!(up_index(0, MI), MI, "per-row width: row 0 reads row 0's up");
    assert_eq!(up_index(0, flat), flat, "flat width: row 0 reads the SECOND token's gate half");
    // (b) the whole first row of token 0 reads out of its own up window [MI, 2*MI).
    let own = MI..2 * MI;
    assert!((0..MI).all(|d| own.contains(&up_index(d, MI))), "per-row width stays in the row's up window");
    assert!((0..MI).all(|d| !own.contains(&up_index(d, flat))), "flat width leaves the row's up window entirely");
    // (c) and the grid covers m times the din buffer, so the tail write is out of bounds.
    let din_elems = EMAX * m * MI;
    assert_eq!(EMAX * m * flat, m * din_elems, "flat width writes {} rows into a {}-element din", m, din_elems);
}

/// The launcher side of the contract: the decode sites pass `mi`, never `m * mi`, and the grid
/// still covers `emax * m * mi` elements (which is what makes the per-row width safe).
#[test]
fn the_decode_launches_pass_the_row_width_not_the_element_count() {
    let src = src_text!("exl3_forward");
    let code: String = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    assert_eq!(code.matches("\"xq_moe_gate_mul\"").count(), 4, "two decode sites + two prefill sites");
    assert_eq!(code.matches("(&mut sc.din, &sc.ygu, mi as usize as i64, &sc.esel)").count(), 2,
               "both decode gate*up sites pass the per-row width mi");
    assert!(!code.contains("(m * mi as usize) as i64"), "the flat m*mi width must not come back");
    assert_eq!(code.matches("(emax * m as i32 * mi as i32) as u32").count(), 2,
               "both decode grids still cover m*mi elements per expert");
}
