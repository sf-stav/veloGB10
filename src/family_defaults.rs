//! V0710 (owner rulings 2026-11-13): family- and TP-scoped RESOLVED defaults for the EXL3 server.
//!
//! Features that pay and never change output became default-on, each keeping its `off` switch;
//! anything that can change output stays opt-in. The default-on set was measured on ONE family
//! (Flash-Next, `model_type` qwen4_exp, which includes the FP4-Local pack on the EXL3 trunk), so
//! it resolves ON only there:
//!
//! - `--copy-span` auto -> on, with `--copy-span-max-w` 15 (the wide copy verify);
//! - `--exl3-dense-resident` auto -> on.
//!
//! `--exl3-mid-gemm` was on the owner's default-on list but is NOT output-identical to v0.7.9: it serves a
//! 17..64-row prefill chunk through the decode-class trellis body instead of the reconstruct + vendor GEMM, so a short
//! prompt (one 17..64-row chunk) reads differently (V0710 gate 2026-11-14, Flash-Next 3.05bpw TP=1, greedy: 6 of 7
//! short prompts changed text with it on, 0 of 7 with only it off). Under the same ruling ("anything that can change
//! output stays opt-in, always") it stays opt-in (registry default off) and is not resolved here.
//!
//! Every other family and loader (Qwen3.5/3.6 EXL3 packs, MoE, the NVFP4/bf16 trunk server and its
//! copy arm, DeepSeek V4, Naive) keeps them OFF unless asked: nothing is written to the option store
//! for them, so such a boot is the v0.7.9 boot.
//!
//! `--spec-arm-meter` auto -> v2 at TP=1 and TP=2, v1 at TP=4 (and any larger world), on every
//! EXL3 boot (the only server that reads it).
//!
//! An explicit value on the command line (or shipped by a TP head) always wins. Resolution is a pure
//! function of (family, TP world, the set values), so every TP rank resolves alike whether the head
//! shipped its resolved values or not; it runs once per boot at the start of the EXL3 `build_serve`,
//! before any of these options is read, and prints ONE line. `/metrics` carries
//! `velogb10_resolved_default{option,value,source}` and `owner_check.py` prints it.

use std::sync::Mutex;

/// The Flash-Next copy verify width the default resolves to (16 rows, the batch-invariant ceiling).
pub const FN_COPY_MAX_W: &str = "15";

/// One option's resolution on this boot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// the flag name without dashes
    pub flag: &'static str,
    /// the value in force (the option store's spelling: "1" / "0" for on / off)
    pub value: String,
    /// "auto" = resolved here; "set" = given explicitly (command line or the TP head's snapshot)
    pub auto: bool,
}

/// The options this module resolves, in the boot line's order.
pub const FLAGS: [&str; 4] = ["copy-span", "copy-span-max-w", "exl3-dense-resident", "spec-arm-meter"];

/// `model_type` (root or `text_config`) of an EXL3 pack's config.json is qwen4_exp / qwen4_exp_text
/// (Flash-Next) or qwen4_moe / qwen4_moe_text (the Qwen4 production MoE): one modeling family,
/// so one set of measured defaults.
pub fn is_qwen4_dir(model_dir: &str) -> bool {
    let p = std::path::Path::new(model_dir).join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return false };
    let fam = |t: &serde_json::Value| matches!(t.as_str(),
        Some("qwen4_exp") | Some("qwen4_exp_text") | Some("qwen4_moe") | Some("qwen4_moe_text"));
    fam(&v["model_type"]) || fam(&v["text_config"]["model_type"])
}

/// Pure decision. `set(flag)` = the value already in the store (explicit). Returns every option's
/// resolution; `auto` rows with `Some` value are the ones to write. A non-Flash-Next family gets no
/// write for the three family-scoped options (their value reads as the registry's off).
pub fn decide(flash_next: bool, world: usize, set: &dyn Fn(&str) -> Option<String>) -> Vec<(Resolved, bool)> {
    let mut v = Vec::new();
    for flag in FLAGS {
        if let Some(x) = set(flag) {
            v.push((Resolved { flag, value: x, auto: false }, false));
            continue;
        }
        let (value, write) = match flag {
            "copy-span" | "exl3-dense-resident" => {
                if flash_next { ("1".to_string(), true) } else { ("0".to_string(), false) }
            }
            "copy-span-max-w" => {
                if flash_next { (FN_COPY_MAX_W.to_string(), true) } else { ("10".to_string(), false) }
            }
            "spec-arm-meter" => (if world <= 2 { "v2" } else { "v1" }.to_string(), true),
            _ => unreachable!(),
        };
        v.push((Resolved { flag, value, auto: true }, write));
    }
    v
}

fn word(flag: &str, value: &str) -> String {
    match flag {
        "copy-span" | "exl3-dense-resident" => if crate::opts::is_on_value(value) { "on" } else { "off" }.to_string(),
        _ => value.to_string(),
    }
}

/// The one boot line.
pub fn boot_line(flash_next: bool, world: usize, rows: &[Resolved]) -> String {
    let fam = if flash_next { "Qwen4 family (qwen4_exp = Flash-Next, qwen4_moe = Qwen4-35B-A3B) EXL3" } else { "not the Flash-Next family" };
    let items: Vec<String> = rows.iter().map(|r| format!("--{} {} ({})", r.flag, word(r.flag, &r.value),
                                                          if r.auto { "auto" } else { "set" })).collect();
    let why = if flash_next {
        "auto turns copy-span (max-w 15) and dense-resident on for this family only (output-identical, measured there); --exl3-mid-gemm stays opt-in (it changes short-prompt output)"
    } else {
        "auto keeps copy-span and dense-resident off outside the Flash-Next family (never measured here)"
    };
    format!("[exl3-serve] resolved defaults (TP={world}, {fam}): {}; {why}; --spec-arm-meter auto = v2 at TP=1/2, v1 at TP=4; \
an explicit on/off always wins", items.join(", "))
}

/// `model_type` (root or `text_config`) is the Qwen4 PRODUCTION MoE (`qwen4_moe` /
/// `qwen4_moe_text`), not the Flash-Next experimental family (`qwen4_exp*`). Same modeling
/// code and same pack layout; a different served pack with its own measured defaults.
pub fn is_qwen4_moe_dir(model_dir: &str) -> bool {
    let p = std::path::Path::new(model_dir).join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return false };
    let moe = |t: &serde_json::Value| matches!(t.as_str(), Some("qwen4_moe") | Some("qwen4_moe_text"));
    moe(&v["model_type"]) || moe(&v["text_config"]["model_type"])
}

/// This boot runs a PLE n-gram layer: the pack declares one (`ple_layer_ids`, at either site)
/// and `--exl3-no-ple` was not asked. Both are known before the load, which is when the
/// family-scoped defaults resolve.
fn ple_live(model_dir: &str) -> bool {
    if crate::opts::var(crate::opt!("exl3-no-ple")).is_ok() { return false; }
    let p = std::path::Path::new(model_dir).join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return false };
    let tc = if v["text_config"].is_object() { &v["text_config"] } else { &v };
    tc["ple_layer_ids"].as_array().map_or(false, |a| !a.is_empty())
}

/// Q4A3B-MTP: does `--mtp` resolve OFF on this boot? `auto` (and "not passed") does for a
/// Qwen4-35B-A3B pack that runs its PLE; anything else — another family, the PLE off, or an
/// explicit `on`/`off` — is left exactly as it was.
///
/// Why: speculative rounds are only lossless if a rejected draft leaves no trace, and the PLE is
/// the one stateful path the verify rollback does not cover. Its 2-token n-gram history and
/// 9-deep conv ring are advanced from the COMMITTED rows (xq_ple_ring_commit / _seg / the PLE
/// block of xq_gdn_commit_all_w4), and a draft rejection moves the token cursor back without
/// rewinding those rings, so the next round reads history a plain decode would never have.
/// Measured on Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8: 55.4 tok/s plain vs 58.6 tok/s MTP, with the
/// output diverging from plain decode at character 7 and duplicated-token artefacts. 3 tok/s is
/// not worth serving different text, so `auto` means off while that gap exists; `--mtp on` still
/// wins for an A/B, and the day the rings learn to rewind this function goes away.
pub fn mtp_auto_off(mtp: Option<&str>, qwen4_moe: bool, ple_live: bool) -> bool {
    qwen4_moe && ple_live && matches!(mtp, None | Some("auto"))
}

/// Q4-TOOLS: does `--tool-unwrapped` resolve ON for this boot? Only for a qwen4_moe pack, and only
/// when the operator did not say otherwise (the flag has no `auto` value: not passed at all is the
/// auto case, so an explicit `off` always wins).
///
/// Why: the pack's chat_template.jinja asks the model to wrap calls in `<tool_call>` and gives a
/// worked example, but the model frequently emits the body alone (`<function=bash>…`). velo keys
/// every block on `<tool_call>`, so the call was invisible: raw XML in `content`, `tool_calls`
/// null, and in streaming the markup also went out as reasoning while the parsed call ran. vLLM
/// never sees this because it constrains generation with the `qwen_3_coder` structural tag; velo
/// parses after the fact, so the tolerance is the equivalent.
pub fn tools_unwrapped_auto_on(unwrapped: Option<&str>, qwen4_moe: bool) -> bool {
    qwen4_moe && unwrapped.is_none()
}

/// Q4-REASONING: does `--unclosed-think` resolve to `content` for this boot? Only for a qwen4_moe
/// pack, and only when the operator did not say otherwise.
///
/// Why: measured on Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8 (thinking on, 8 varied prompts) every turn
/// ended on a natural stop token WITHOUT emitting `</think>`, and every one of them carried a
/// complete answer. The registry default (`reasoning`, owner ruling 2026-10-09) files that text as
/// reasoning_content and leaves content empty — the client sees an empty message. `content` is the
/// v0.7.3 behaviour and is what this pack needs; an explicit `--unclosed-think reasoning` still wins.
pub fn unclosed_think_auto_content(unclosed: Option<&str>, qwen4_moe: bool) -> bool {
    qwen4_moe && unclosed.is_none()
}

/// The one boot line for the resolution above.
pub fn mtp_auto_off_line() -> String {
    "[exl3-serve] resolved defaults: --mtp auto -> off for this pack (Qwen4-35B-A3B with the PLE live): \
draft rejection does not rewind the PLE n-gram history / conv ring, so speculation silently changes output \
(measured 55.4 tok/s plain vs 58.6 tok/s MTP, divergence at character 7); --mtp on overrides, --mtp off stays off"
        .to_string()
}

static RESOLVED: Mutex<Vec<Resolved>> = Mutex::new(Vec::new());

/// Boot: resolve, write the auto values to the option store, print the line, keep the rows for /metrics.
pub fn resolve_exl3(model_dir: &str, world: usize) {
    let fnx = is_qwen4_dir(model_dir);
    let get = |f: &str| crate::opts::lookup(f).and_then(crate::opts::get);
    let d = decide(fnx, world, &get);
    for (r, write) in &d {
        if *write {
            if let Some(id) = crate::opts::lookup(r.flag) { crate::opts::set(id, &r.value); }
        }
    }
    let mut rows: Vec<Resolved> = d.into_iter().map(|(r, _)| r).collect();
    // Q4A3B-MTP: speculation's `auto` is family-scoped too — see mtp_auto_off for why. Resolved
    // here with the rest so every reader (banner, scheduler, TP agree) sees the same value, and
    // an explicit --mtp on/off was read straight from the store and is never touched.
    if mtp_auto_off(get("mtp").as_deref(), is_qwen4_moe_dir(model_dir), ple_live(model_dir)) {
        crate::opts::set(crate::opt!("mtp"), "off");
        crate::rprintln!("{}", mtp_auto_off_line());
        rows.push(Resolved { flag: "mtp", value: "off".to_string(), auto: true });
    }
    // Q4-TOOLS: same shape — a family-scoped default written into the store, so `Rules::served()`
    // (a plain opts read) sees it and every reader agrees.
    if tools_unwrapped_auto_on(get("tool-unwrapped").as_deref(), is_qwen4_moe_dir(model_dir)) {
        crate::opts::set(crate::opt!("tool-unwrapped"), "on");
        rows.push(Resolved { flag: "tool-unwrapped", value: "on".to_string(), auto: true });
    }
    // Q4-REASONING: same shape. This pack ends its turns inside the think block, so the registry
    // default would serve an empty content on essentially every turn.
    if unclosed_think_auto_content(get("unclosed-think").as_deref(), is_qwen4_moe_dir(model_dir)) {
        crate::opts::set(crate::opt!("unclosed-think"), "content");
        rows.push(Resolved { flag: "unclosed-think", value: "content".to_string(), auto: true });
    }
    crate::rprintln!("{}", boot_line(fnx, world, &rows));
    *RESOLVED.lock().unwrap_or_else(|e| e.into_inner()) = rows;
}

/// `velogb10_resolved_default{option,value,source} 1` per resolved option (nothing before an EXL3 boot).
pub fn metrics_append(o: &mut String) {
    let g = RESOLVED.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_empty() { return; }
    o.push_str("# HELP velogb10_resolved_default The value each family/TP-scoped default resolved to on this boot (source auto = resolved by the server, set = given explicitly). kind=mode\n");
    o.push_str("# TYPE velogb10_resolved_default gauge\n");
    for r in g.iter() {
        o.push_str(&format!("velogb10_resolved_default{{option=\"{}\",value=\"{}\",source=\"{}\"}} 1\n",
                            r.flag, word(r.flag, &r.value), if r.auto { "auto" } else { "set" }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<String> { None }
    fn val<'a>(d: &'a [(Resolved, bool)], f: &str) -> &'a (Resolved, bool) { d.iter().find(|(r, _)| r.flag == f).unwrap() }

    #[test]
    fn flash_next_resolves_the_two_on_and_max_w_15() {
        for world in [1, 2, 4] {
            let d = decide(true, world, &none);
            assert!(d.iter().all(|(r, _)| r.flag != "exl3-mid-gemm"), "mid-gemm is opt-in, never resolved");
            for f in ["copy-span", "exl3-dense-resident"] {
                assert_eq!(val(&d, f), &(Resolved { flag: FLAGS.iter().find(|x| **x == f).unwrap(), value: "1".into(), auto: true }, true), "{f} at TP={world}");
            }
            assert_eq!(val(&d, "copy-span-max-w").0.value, "15");
            assert!(val(&d, "copy-span-max-w").1);
        }
    }

    #[test]
    fn other_families_write_nothing_family_scoped() {
        for world in [1, 2, 4] {
            let d = decide(false, world, &none);
            for f in ["copy-span", "copy-span-max-w", "exl3-dense-resident"] {
                let (r, w) = val(&d, f);
                assert!(!w, "{f}: no store write outside Flash-Next");
                assert!(r.auto);
            }
            assert_eq!(val(&d, "copy-span").0.value, "0");
        }
    }

    #[test]
    fn meter_resolves_by_tp_world() {
        for fnx in [true, false] {
            assert_eq!(val(&decide(fnx, 1, &none), "spec-arm-meter").0.value, "v2");
            assert_eq!(val(&decide(fnx, 2, &none), "spec-arm-meter").0.value, "v2");
            assert_eq!(val(&decide(fnx, 4, &none), "spec-arm-meter").0.value, "v1");
            assert_eq!(val(&decide(fnx, 8, &none), "spec-arm-meter").0.value, "v1");
        }
    }

    #[test]
    fn explicit_values_always_win() {
        let set = |f: &str| match f {
            "copy-span" => Some("0".to_string()),
            "exl3-dense-resident" => Some("0".to_string()),
            "copy-span-max-w" => Some("10".to_string()),
            "spec-arm-meter" => Some("v1".to_string()),
            _ => None,
        };
        let d = decide(true, 1, &set);
        assert_eq!(val(&d, "copy-span"), &(Resolved { flag: "copy-span", value: "0".into(), auto: false }, false));
        assert_eq!(val(&d, "exl3-dense-resident"), &(Resolved { flag: "exl3-dense-resident", value: "0".into(), auto: false }, false));
        assert_eq!(val(&d, "copy-span-max-w").0.value, "10");
        assert_eq!(val(&d, "spec-arm-meter"), &(Resolved { flag: "spec-arm-meter", value: "v1".into(), auto: false }, false));
        assert_eq!(val(&d, "copy-span-max-w").1, false, "explicit max-w kept");
        // an explicit on outside the family is kept too
        let on = |f: &str| (f == "copy-span").then(|| "1".to_string());
        assert_eq!(val(&decide(false, 2, &on), "copy-span").0, Resolved { flag: "copy-span", value: "1".into(), auto: false });
        let v2 = |f: &str| (f == "spec-arm-meter").then(|| "v2".to_string());
        assert_eq!(val(&decide(false, 4, &v2), "spec-arm-meter").0.value, "v2");
    }

    #[test]
    fn family_detection_reads_model_type() {
        let d = std::env::temp_dir().join(format!("v0710_fam_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let w = |s: &str| std::fs::write(d.join("config.json"), s).unwrap();
        w(r#"{"model_type":"qwen4_exp"}"#);
        assert!(is_qwen4_dir(d.to_str().unwrap()));
        w(r#"{"model_type":"x","text_config":{"model_type":"qwen4_exp_text"}}"#);
        assert!(is_qwen4_dir(d.to_str().unwrap()));
        w(r#"{"model_type":"qwen4_moe"}"#);
        assert!(is_qwen4_dir(d.to_str().unwrap()), "Qwen4-35B-A3B root spelling");
        w(r#"{"model_type":"x","text_config":{"model_type":"qwen4_moe_text"}}"#);
        assert!(is_qwen4_dir(d.to_str().unwrap()), "Qwen4-35B-A3B text_config spelling");
        w(r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text"}}"#);
        assert!(!is_qwen4_dir(d.to_str().unwrap()));
        std::fs::remove_dir_all(&d).unwrap();
        assert!(!is_qwen4_dir(d.to_str().unwrap()), "no config = not Flash-Next");
    }

    /// Q4A3B-MTP: `auto` (and unset) resolve off for a qwen4_moe pack whose PLE runs; every other
    /// combination keeps the store's value. `on` must win (the A/B), and Flash-Next must never be
    /// touched by this rule.
    #[test]
    fn mtp_auto_resolves_off_only_for_a_ple_live_qwen4_moe_pack() {
        for auto in [None, Some("auto")] {
            assert!(mtp_auto_off(auto, true, true), "--mtp {auto:?} on qwen4_moe + PLE");
        }
        // an explicit choice always wins
        for v in ["on", "1", "true", "off", "0", "false"] {
            assert!(!mtp_auto_off(Some(v), true, true), "--mtp {v} must be kept");
        }
        // the other two conditions are load-bearing
        assert!(!mtp_auto_off(Some("auto"), false, true), "Flash-Next keeps speculation on");
        assert!(!mtp_auto_off(Some("auto"), true, false), "PLE off (--exl3-no-ple / no PLE layer)");
        assert!(!mtp_auto_off(None, false, false));
        // the line names the pack and the override
        let l = mtp_auto_off_line();
        for s in ["--mtp auto -> off", "Qwen4-35B-A3B", "PLE", "--mtp on overrides"] { assert!(l.contains(s), "missing {s}: {l}"); }
        // and the resolved-defaults line carries it as a resolved row, so /metrics and the boot
        // line agree with the store the scheduler reads.
        let mut rows: Vec<Resolved> = decide(true, 1, &none).into_iter().map(|(r, _)| r).collect();
        rows.push(Resolved { flag: "mtp", value: "off".to_string(), auto: true });
        assert!(boot_line(true, 1, &rows).contains("--mtp off (auto)"));
    }

    /// The two directory predicates the resolution reads, on the real config layouts: the
    /// Qwen4-35B-A3B `model_type` is the PRODUCTION MoE (not qwen4_exp), and Flash-Next is not it.
    #[test]
    fn qwen4_moe_dir_is_the_production_pack_only() {
        let d = std::env::temp_dir().join(format!("v0710_q4moe_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let w = |s: &str| std::fs::write(d.join("config.json"), s).unwrap();
        w(r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","ple_layer_ids":[2]}}"#);
        assert!(is_qwen4_moe_dir(d.to_str().unwrap()) && is_qwen4_dir(d.to_str().unwrap()));
        w(r#"{"text_config":{"model_type":"qwen4_moe_text","ple_layer_ids":[2]}}"#);
        assert!(is_qwen4_moe_dir(d.to_str().unwrap()), "text_config-only spelling");
        w(r#"{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","ple_layer_ids":[2]}}"#);
        assert!(!is_qwen4_moe_dir(d.to_str().unwrap()), "Flash-Next is the same family but a different pack");
        assert!(is_qwen4_dir(d.to_str().unwrap()));
        w(r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text"}}"#);
        assert!(!is_qwen4_moe_dir(d.to_str().unwrap()));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Q4-REASONING: the pack ends its turns inside the think block, so `reasoning` (the registry
    /// default) would serve an empty content for essentially every turn; `content` is resolved for
    /// it, and an explicit value always wins.
    #[test]
    fn unclosed_think_resolves_to_content_for_the_qwen4_moe_pack() {
        assert!(unclosed_think_auto_content(None, true), "qwen4_moe, not passed");
        assert!(!unclosed_think_auto_content(None, false), "Flash-Next keeps the registry default");
        assert!(!unclosed_think_auto_content(Some("reasoning"), true), "explicit reasoning wins");
        assert!(!unclosed_think_auto_content(Some("content"), true), "explicit content is a no-op");
    }

    #[test]
    fn boot_line_names_every_option_and_source() {
        let rows: Vec<Resolved> = decide(true, 4, &|f: &str| (f == "exl3-dense-resident").then(|| "0".to_string()))
            .into_iter().map(|(r, _)| r).collect();
        let l = boot_line(true, 4, &rows);
        for s in ["--copy-span on (auto)", "--copy-span-max-w 15 (auto)", "--exl3-dense-resident off (set)",
                  "--spec-arm-meter v1 (auto)", "TP=4", "Flash-Next", "--exl3-mid-gemm stays opt-in"] {
            assert!(l.contains(s), "missing {s}: {l}");
        }
    }

    #[test]
    fn registry_rows_say_auto() {
        for f in ["copy-span", "exl3-dense-resident", "spec-arm-meter"] {
            assert_eq!(crate::opts::lookup(f).unwrap().def().def, "auto", "{f}");
        }
        assert!(crate::opts::lookup("copy-span-max-w").unwrap().def().help.contains("15 on the Flash-Next"));
        // the opt-in set stays off
        for f in ["exl3-mid-gemm", "copy-span-prefill", "copy-span-lanes", "exl3-sel-tc", "exl3-dense-pf-tc-qsa", "lane-wide-exact", "copy-span-record",
                  "prefill-pack", "turn-resume"] {
            let d = crate::opts::lookup(f).unwrap_or_else(|| panic!("{f}")).def().def;
            assert_eq!(d, "off", "{f} stays opt-in");
        }
        assert_eq!(crate::opts::lookup("lane-wide-verify").unwrap().def().def, "off");
    }
}
