//! SCHEMA-SPEC host-only unit tests for `schema_verify_masks` row/state alignment,
//! `vmask_key` bit-47 isolation, and opt-in / fast-profile safety guards.

use super::*;
use crate::json_schema::{compile_response_format, SchemaMask};

fn build_mask(schema_json: &str, vocab: Vec<(u32, Vec<u8>)>) -> SchemaMask {
    let v: serde_json::Value = serde_json::from_str(schema_json).expect("valid test schema");
    let rf = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"name": "t", "strict": true, "schema": v}
    });
    let mut sm = compile_response_format(&rf)
        .expect("schema compiles")
        .expect("schema enforced");
    sm.set_vocab(vocab);
    sm
}

fn obj_vocab() -> Vec<(u32, Vec<u8>)> {
    // 0='{', 1='"a"', 2=':', 3='1', 4='}', 5='X' (bad), 6='thought', 7='</think>'
    vec![
        (0, b"{".to_vec()),
        (1, b"\"a\"".to_vec()),
        (2, b":".to_vec()),
        (3, b"1".to_vec()),
        (4, b"}".to_vec()),
        (5, b"X".to_vec()),
        (6, b"thought".to_vec()),
        (7, b"</think>".to_vec()),
    ]
}

const OBJ_SCHEMA: &str =
    r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#;

#[test]
fn ordinary_advancement_matches_sequential_feeding() {
    let sm = build_mask(OBJ_SCHEMA, obj_vocab());
    let st0 = sm.start_state();

    // Degenerate widths m = 0 and m = 1.
    assert!(schema_verify_masks(&sm, st0, true, &[], 0).is_empty());
    let m1 = schema_verify_masks(&sm, st0, true, &[], 1);
    assert_eq!(m1.len(), 1);
    assert_eq!(m1[0].as_deref(), Some(sm.allowed(st0).as_ref()));

    // Four valid drafts: '{', '"a"', ':', '1' across m = 5 verify rows.
    let drafts = [0i32, 1, 2, 3];
    let rows = schema_verify_masks(&sm, st0, true, &drafts, 5);
    assert_eq!(rows.len(), 5);

    let mut st = st0;
    assert_eq!(rows[0].as_deref(), Some(sm.allowed(st).as_ref()));
    for (i, &d) in drafts.iter().enumerate() {
        st = sm.step(st, d as u32).expect("valid draft advances");
        assert!(!sm.is_complete(st));
        assert_eq!(
            rows[i + 1].as_deref(),
            Some(sm.allowed(st).as_ref()),
            "row {} must match sequential state after draft {i}",
            i + 1
        );
    }
}

#[test]
fn rejected_draft_stops_remaining_rows() {
    let sm = build_mask(OBJ_SCHEMA, obj_vocab());
    let st0 = sm.start_state();
    // Draft 0 ('{') is valid; draft 1 ('}' = 4) is refused because required key "a" is missing;
    // draft 2 ('"a"' = 1) must NOT be masked since row 1 cannot accept draft 1.
    let drafts = [0i32, 4, 1, 2];
    let rows = schema_verify_masks(&sm, st0, true, &drafts, 5);
    let st1 = sm.step(st0, 0).unwrap();
    assert!(sm.step(st1, 4).is_none());

    assert_eq!(rows[0].as_deref(), Some(sm.allowed(st0).as_ref()));
    assert_eq!(rows[1].as_deref(), Some(sm.allowed(st1).as_ref()));
    assert!(rows[2].is_none(), "row after rejected draft must stay unmasked");
    assert!(rows[3].is_none(), "later rows after rejected draft must stay unmasked");
    assert!(rows[4].is_none());
}

#[test]
fn completion_mid_round_stops_remaining_rows() {
    let sm = build_mask(OBJ_SCHEMA, obj_vocab());
    let st0 = sm.start_state();
    // Drafts 0..=4 form complete JSON '{"a":1}'; draft 4 ('}') completes the document, so row 5+
    // are past completion and stay unmasked.
    let drafts = [0i32, 1, 2, 3, 4, 5, 0];
    let rows = schema_verify_masks(&sm, st0, true, &drafts, 7);

    let mut st = st0;
    assert_eq!(rows[0].as_deref(), Some(sm.allowed(st).as_ref()));
    for (i, &d) in drafts[..4].iter().enumerate() {
        st = sm.step(st, d as u32).unwrap();
        assert!(!sm.is_complete(st));
        assert_eq!(rows[i + 1].as_deref(), Some(sm.allowed(st).as_ref()));
    }
    let st_done = sm.step(st, 4).unwrap();
    assert!(sm.is_complete(st_done));
    assert!(rows[5].is_none(), "row immediately after completing draft must be unmasked");
    assert!(rows[6].is_none(), "subsequent rows after completion must be unmasked");
}

#[test]
fn dead_end_continuation_leaves_row_unmasked_and_stops() {
    // Schema requires "AB", but vocab only has '"', 'A', 'X' (no 'B' token).
    // After '"' -> 'A', step() returns a non-complete state whose allowed bitset is all zeros.
    let vocab = vec![(0, b"\"".to_vec()), (1, b"A".to_vec()), (2, b"X".to_vec())];
    let sm = build_mask(r#"{"type":"string","enum":["AB"]}"#, vocab);
    let st0 = sm.start_state();
    let st1 = sm.step(st0, 0).expect("'\"' valid");
    let st2 = sm.step(st1, 1).expect("'A' valid at byte level");
    assert!(!sm.is_complete(st2));
    assert!(sm.allowed(st2).iter().all(|&w| w == 0), "no token can continue 'A'");

    let rows = schema_verify_masks(&sm, st0, true, &[0, 1, 2], 4);
    assert_eq!(rows[0].as_deref(), Some(sm.allowed(st0).as_ref()));
    assert_eq!(rows[1].as_deref(), Some(sm.allowed(st1).as_ref()));
    assert!(rows[2].is_none(), "dead-end all-zero allowed set must not mask row 2");
    assert!(rows[3].is_none(), "rows past dead-end must stay unmasked");
}

#[test]
fn think_close_draft_arms_next_row() {
    let mut sm = build_mask(OBJ_SCHEMA, obj_vocab());
    const THINK_TOK: i32 = 6;
    const THINK_CLOSE: i32 = 7;
    sm.set_defer_until(Some(THINK_CLOSE as u32));
    let st0 = sm.start_state();

    // Never seeing </think>: every row stays unmasked.
    let unarmed_all = schema_verify_masks(&sm, st0, false, &[THINK_TOK, THINK_TOK, 0], 4);
    assert!(unarmed_all.iter().all(|r| r.is_none()));

    // Draft 0 = thought (still unarmed), draft 1 = </think> (arms row 2 at st0),
    // draft 2 = '{' (advances to st1 for row 3), draft 3 = '"a"' (advances to st2 for row 4).
    let drafts = [THINK_TOK, THINK_CLOSE, 0, 1];
    let rows = schema_verify_masks(&sm, st0, false, &drafts, 5);

    let st1 = sm.step(st0, 0).unwrap();
    let st2 = sm.step(st1, 1).unwrap();
    assert!(rows[0].is_none(), "row 0 inside think block is unmasked");
    assert!(rows[1].is_none(), "row 1 after normal think token is unmasked");
    assert_eq!(rows[2].as_deref(), Some(sm.allowed(st0).as_ref()), "row 2 after </think> is armed at start_state");
    assert_eq!(rows[3].as_deref(), Some(sm.allowed(st1).as_ref()), "row 3 advances after '{{'");
    assert_eq!(rows[4].as_deref(), Some(sm.allowed(st2).as_ref()), "row 4 advances after '\"a\"'");
}

#[test]
fn vmask_key_bit47_is_disjoint_and_opt_in_guards_hold() {
    let bit47 = 1usize << 47;
    let base = vkey_of(2, 8, true, 511) | rq_verify_bits(true) | (0x7Fusize << 48) | (3usize << 45);
    assert_eq!(base & bit47, 0, "bit 47 must not collide with any verify/rq/vp/scratch key bit");
    assert_eq!(crate::opt!("json-schema-mtp").def().def, "off",
               "--json-schema-mtp must default to off (opt-in)");
    let verify_src = include_str!("verify.rs");
    assert!(verify_src.contains("sp_cfg.accept_soft > 0.0 && !sc.vmask_live"),
            "sampled fast-profile relaxation must stay bypassed on masked schema verify rows");
    assert!(verify_src.contains("sp_cfg.accept_top_k > 1 && sp_cfg.accept_margin > 0.0 && !sc.vmask_live"),
            "greedy fast-profile relaxation must stay bypassed on masked schema verify rows");
    assert!(verify_src.contains("sp_cfg_v.moe_budget_active() && !sc.vmask_live"),
            "fast-profile moe_emax_cap grid truncation must stay bypassed on masked schema verify graphs");
}
