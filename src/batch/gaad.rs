//! GaaD (Grammar-as-a-Drafter): 100% mathematically lossless constrained-decoding acceleration
//! at ANY `temperature >= 0` (`T == 0` greedy AND `T > 0` exact Leviathan rejection sampling).
//!
//! Two complementary lossless paths:
//!   1. **Constrained JSON Schema (`--gaad auto|on|off`, default ON):**
//!      - Whenever the active [`SchemaMask`] state has `|V_valid| == 1`, the masked target
//!        probability is identically `p_masked(tok) = 1.0` regardless of `temperature`, `top_p`,
//!        `top_k`, `min_p`, or finite penalties. `gaad_schema_step` walks all consecutive forced
//!        tokens (`forced_chain`, up to `MAX_VERIFY - 1`) with **zero drafter overhead** and
//!        verifies `[committed_tok, forced_0..k]` in ONE trunk verify forward (100% guaranteed
//!        acceptance + 1 masked bonus token = `k + 1` tokens/step).
//!      - When the current schema state is multi-choice (`|V_valid| > 1`) and DWarp (`df2`) is
//!        primed & live, `gaad_schema_step` drafts with DWarp's CUDA-graphed round, **splices**
//!        any forced tokens encountered mid-chain, **truncates** before any schema-illegal draft,
//!        appends any trailing `forced_chain` tokens, and verifies under `self.gpu.set_verify_mask`
//!        (exact masked argmax at `T == 0`; exact masked point-mass Leviathan rejection sampling
//!        `spec_verify_b` with `q = 1.0` at `T > 0`: `P(emit = x) == p_masked(x)` identically!).
//!      - Keeps DWarp's ring & MTP state synchronized so free-text values and forced JSON keys
//!        seamlessly interleave at full speculative speed instead of degrading to unspeculated
//!        Phase-B decode.
//!   2. **Unconstrained Tool-Call Structural Boilerplate (`--gaad-tools auto|on|off`, default ON):**
//!      - Zero-tokenizer SPMD-identical structural suffix drafter over the prompt's own tool-call
//!        markup (`<tool_call>`, `<function=`, `<parameter=`, `</parameter>`, `</function>`, etc.)
//!        verified losslessly via exact unmasked `copy_lane_step` (`verify_forward` /
//!        `verify_forward_sample` with `q = 1.0`). Never restricts logits; 100% lossless at any
//!        `T >= 0`.

use super::*;

/// `--gaad auto|on|off` (default: ON).
#[inline]
pub(super) fn gaad_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::opts::var(crate::opt!("gaad"))
            .map(|v| !v.eq_ignore_ascii_case("off"))
            .unwrap_or(true)
    })
}

/// `--gaad-tools auto|on|off` (default `auto` = OFF; opt-in via `--gaad-tools on`).
/// Live GB10 A/B showed boilerplate copy proposals (`~3.75 tok/step`) hijack `DWarp-v2` rounds
/// (`~6.38 tok/step`), regressing `T=1.0` tool calls by `-6.3%`, so `auto` keeps it off.
#[inline]
pub(super) fn gaad_tools_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::opts::var(crate::opt!("gaad-tools"))
            .map(|v| v.eq_ignore_ascii_case("on") || v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Pure-integer, zero-tokenizer SPMD-identical structural boilerplate matcher for tool-call
/// prompts (used by `--gaad-tools`). Searches the prompt prefix (`prompt_len`, capped to the
/// first 4096 tokens) for an exact suffix match of length `2..=6` ending at `tail_tok`, returning
/// up to `max_w` continuation tokens only when the match is unambiguous and at least `min_prop`
/// tokens long. Deterministic and identical across all TP ranks.
pub(crate) fn propose_tool_boilerplate(
    ctx: &[u32],
    last_tok: u32,
    prompt_len: usize,
    min_prop: usize,
    max_w: usize,
) -> Option<Vec<u32>> {
    if max_w < min_prop || prompt_len < 16 || ctx.len() < 4 {
        return None;
    }
    let scan_end = prompt_len.min(ctx.len()).min(4096);
    if scan_end < 8 {
        return None;
    }
    // Build the recent 6-token tail ending with `last_tok`.
    let tail_avail = (ctx.len()).min(5);
    let mut tail = [0u32; 6];
    let tlen = tail_avail + 1;
    for k in 0..tail_avail {
        tail[k] = ctx[ctx.len() - tail_avail + k];
    }
    tail[tail_avail] = last_tok;

    // Try longest structural suffix first (L = 6 down to 3). Require at least 3-token structural
    // match so generic 1-2 token prose bigrams never false-trigger.
    let max_l = tlen.min(6);
    for l in (3..=max_l).rev() {
        let pat = &tail[tlen - l..tlen];
        let mut best_pos: Option<usize> = None;
        let mut unique = true;
        let mut pos = 0usize;
        while pos + l + min_prop <= scan_end {
            if &ctx[pos..pos + l] == pat {
                if let Some(prev) = best_pos {
                    // Check if the continuations agree for at least `min_prop` tokens.
                    let c1 = &ctx[prev + l..prev + l + min_prop];
                    let c2 = &ctx[pos + l..pos + l + min_prop];
                    if c1 != c2 {
                        unique = false;
                        break;
                    }
                } else {
                    best_pos = Some(pos);
                }
            }
            pos += 1;
        }
        if unique {
            if let Some(p) = best_pos {
                let avail = (scan_end - (p + l)).min(max_w).min(6);
                if avail >= min_prop {
                    return Some(ctx[p + l..p + l + avail].to_vec());
                }
            }
        }
    }
    None
}

impl BatchScheduler {
    /// GaaD step for a single active lane (`b == 1`) with an armed `SchemaMask`.
    /// Returns `Some(finished)` if GaaD served this step, or `None` to fall back to the standard
    /// masked decode/MTP path (e.g. budget <= 1 or neither forced nor valid DWarp drafts).
    pub(super) fn gaad_schema_step(&mut self, i: usize) -> Option<bool> {
        if !gaad_enabled() {
            return None;
        }
        let (sm, start_state, phys, committed_tok, main_pos, generated, max_new, ignore_eos,
             min_new, greedy, temperature, top_k, top_p, min_p, rep_pen, presence_pen, freq_pen,
             has_penalty, step_key, df2_ok, mtp_primed, carry_tail) = {
            let l = self.lanes[i].as_ref()?;
            let sm = l.schema.clone()?;
            (
                sm, l.schema_state, l.phys, l.last_tok, l.pos, l.generated, l.max_new,
                l.ignore_eos, l.min_new, l.greedy, l.temperature, l.top_k, l.top_p, l.min_p,
                l.rep_penalty, l.presence_penalty, l.frequency_penalty, l.has_penalty(), l.seed,
                l.df2_primed && !l.df2_stale, l.mtp_primed, l.df2_carry_tail.clone(),
            )
        };
        if sm.is_complete(start_state) {
            return None;
        }
        let budget = max_new.saturating_sub(generated);
        let kv_room = self.kv_stride.saturating_sub(main_pos + 1);
        let df2_room = if df2_ok {
            self.df2.as_ref().map_or(usize::MAX, |d| d.max_c().saturating_sub(main_pos + 1))
        } else {
            usize::MAX
        };
        let max_k = (crate::gpu::MAX_VERIFY - 1)
            .min(budget.saturating_sub(1))
            .min(kv_room)
            .min(df2_room);
        if max_k == 0 {
            return None;
        }

        // 1. Zero-cost GaaD forced-token chain (`|V_valid| == 1`).
        let mut drafts: Vec<u32> = sm.forced_chain(start_state, max_k);
        let mut forced_cnt = drafts.len();

        // 2. If not currently in a forced state and DWarp is live, draft with DWarp, apply
        //    schema-masked top-64 rescue if raw[0] is illegal, splice any forced tokens
        //    encountered mid-chain, and trim to DWarp's adaptive verify width.
        let mut used_df2 = false;
        let df2_ring_ready = df2_ok && self.df2.is_some() && self.ensure_df2_ring_for_lane(i);
        if drafts.is_empty() && df2_ring_ready {
            let eff_b = crate::dflash2::block().min(8);
            let (raw_drafts, conf_probs, l0_scores) = {
                let df2 = self.df2.as_mut().unwrap();
                let cond_t = if greedy { 0.0 } else { temperature };
                let cond_p = if greedy { 1.0 } else { top_p };
                df2.set_dwarp_cond(cond_t, cond_p, &carry_tail);
                let raw = if df2.round_graph.is_some() {
                    df2.draft_round_graph_ex(committed_tok, eff_b).ok()
                } else {
                    let _ = df2.refresh_block_pos();
                    df2.draft_round_dev(committed_tok).ok()
                };
                let cp = raw.as_ref().and_then(|r| {
                    if crate::dflash2::dwarp_adapt_enabled() {
                        df2.dwarp_conf_probs_n(r.len())
                    } else {
                        None
                    }
                });
                let l0 = if raw.as_ref().is_some_and(|r| !r.is_empty() && sm.step(start_state, r[0]).is_none()) {
                    df2.level0_scores().ok()
                } else {
                    None
                };
                (raw, cp, l0)
            };
            if let Some(raw) = raw_drafts {
                used_df2 = true;
                // Cap DWarp speculative depth using the same SPMD-identical MoE/KV cost model as
                // unconstrained DWarp so low-confidence steps don't over-verify.
                let df2_cap = match &conf_probs {
                    Some(cp) => {
                        let cal = self.dwarp_cal_scale();
                        let prof = self.gpu.dwarp_cost_profile();
                        match crate::batch::df2::dwarp_pick_action_prof_ex(
                            cp, raw.len() + 1, prof, main_pos, false, 0.0, 0.0, cal, false,
                        ) {
                            crate::batch::df2::DwarpAction::Chain(m) => m.saturating_sub(1).min(max_k),
                            crate::batch::df2::DwarpAction::Tree2 { n, .. } => n.saturating_sub(1).min(max_k),
                        }
                    }
                    None => raw.len().min(max_k),
                };
                let mut st = start_state;
                if !raw.is_empty() && sm.step(start_state, raw[0]).is_some() {
                    let mut idx = 0usize;
                    while idx < raw.len() && drafts.len() < df2_cap && !sm.is_complete(st) {
                        let d_tok = raw[idx];
                        if let Some(ftok) = sm.forced_token(st) {
                            if let Some(ns) = sm.step(st, ftok) {
                                drafts.push(ftok);
                                forced_cnt += 1;
                                st = ns;
                                if d_tok == ftok {
                                    idx += 1;
                                }
                                continue;
                            }
                            break;
                        }
                        if let Some(ns) = sm.step(st, d_tok) {
                            drafts.push(d_tok);
                            st = ns;
                            idx += 1;
                        } else {
                            break;
                        }
                    }
                } else if let Some((ids, scores)) = l0_scores {
                    // Schema-masked top-64 rescue at position 0 + 15us conditioned continuation walk!
                    let mut best_alt: Option<(u32, u32, f32)> = None;
                    for (&tid, &sc) in ids.iter().zip(scores.iter()) {
                        if !sc.is_finite() {
                            continue;
                        }
                        if best_alt.is_some_and(|(_, _, bs)| sc <= bs) {
                            continue;
                        }
                        if let Some(ns) = sm.step(start_state, tid) {
                            best_alt = Some((tid, ns, sc));
                        }
                    }
                    if let Some((alt, ns, _)) = best_alt {
                        drafts.push(alt);
                        st = ns;
                        let rem = df2_cap.saturating_sub(1).min(eff_b.saturating_sub(2));
                        if rem > 0 && !sm.is_complete(st) {
                            if let Ok(cont) = self.df2.as_mut().unwrap().walk_branch_b_greedy(alt, rem) {
                                let mut idx = 0usize;
                                while idx < cont.len() && drafts.len() < df2_cap && !sm.is_complete(st) {
                                    let d_tok = cont[idx];
                                    if let Some(ftok) = sm.forced_token(st) {
                                        if let Some(ns2) = sm.step(st, ftok) {
                                            drafts.push(ftok);
                                            forced_cnt += 1;
                                            st = ns2;
                                            if d_tok == ftok {
                                                idx += 1;
                                            }
                                            continue;
                                        }
                                        break;
                                    }
                                    if let Some(ns2) = sm.step(st, d_tok) {
                                        drafts.push(d_tok);
                                        st = ns2;
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                // Append any trailing forced tokens uncovered right after the last valid DWarp token.
                if drafts.len() < max_k && !sm.is_complete(st) {
                    let tail_f = sm.forced_chain(st, max_k - drafts.len());
                    forced_cnt += tail_f.len();
                    drafts.extend_from_slice(&tail_f);
                }
            }
        }

        // If no drafts are available and DWarp isn't active, let standard MTP / Phase-B handle it.
        // If DWarp IS live (e.g. step 0 after an unconstrained prefill token where top-64 has no
        // valid JSON opener), still run an `n = 1` masked verify here so `df2`'s ring captures this
        // step's tap and stays 100% hot instead of getting marked `df2_stale` in Phase B / MTP!
        if drafts.is_empty() && !df2_ring_ready {
            return None;
        }

        crate::tel::note_step();
        let snapshot = self.mtp_snapshot_slot;
        let kv_stride = self.kv_stride;
        let h = self.gpu.mtp_hidden_width();
        let n = drafts.len() + 1;

        // Build exact per-column schema masks along the validated trajectory s_0 .. s_k.
        let mut masks: Vec<Option<std::sync::Arc<Vec<u32>>>> = Vec::with_capacity(n);
        let mut st = start_state;
        for j in 0..n {
            masks.push(Some(sm.allowed(st)));
            if j < drafts.len() {
                st = sm.step(st, drafts[j]).expect("gaad_schema_step: validated draft broke FSM");
            }
        }

        if mtp_primed {
            if let Some(h_save) = self.mtp_h_save.as_ref() {
                self.gpu.copy_hidden_col(*h_save.device_ptr(), &self.mtp_h_prev[phys], 0);
            }
        }

        let mut verify_input = Vec::with_capacity(n);
        verify_input.push(committed_tok);
        verify_input.extend_from_slice(&drafts);
        let penalty = self.make_penalty_drafts(i, &drafts, rep_pen, presence_pen, freq_pen, has_penalty);

        self.gpu.set_verify_mask(&masks);
        let (nacc, emitted, vout) = if greedy {
            let (preds, vout) = self.gpu.verify_forward(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty,
            );
            let mut nacc = 0usize;
            while nacc < drafts.len() && preds[nacc] == drafts[nacc] {
                nacc += 1;
            }
            let mut em = Vec::with_capacity(nacc + 1);
            em.extend_from_slice(&drafts[..nacc]);
            em.push(preds[nacc]);
            (nacc, em, vout)
        } else {
            let seeds: Vec<u32> = (0..n).map(|j| rng_u32(step_key, RNG_DOM_VERIFY, j)).collect();
            let qprobs = vec![1.0f32; n - 1];
            let (vs, vout) = self.gpu.verify_forward_sample(
                &mut self.pool, &verify_input, &mut self.state, phys, kv_stride, main_pos,
                Some(snapshot), penalty, &drafts, &qprobs, temperature, top_k, top_p, min_p, &seeds, None,
            );
            let mut nacc = 0usize;
            let mut em = Vec::with_capacity(n);
            if let Some((na, bn)) = vs.block_result {
                em.extend_from_slice(&drafts[..na]);
                em.push(bn);
                nacc = na;
            } else {
                let mut rejected = false;
                for j in 0..drafts.len() {
                    if rng_uniform(step_key, RNG_DOM_ACCEPT, j) < vs.p_of_draft[j] {
                        em.push(drafts[j]);
                        nacc += 1;
                    } else {
                        em.push(vs.resid_tok[j]);
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    em.push(vs.bonus_tok);
                }
            }
            (nacc, em, vout)
        };
        self.gpu.clear_verify_mask();

        // Rollback GDN + PLE to the last accepted column.
        if nacc + 1 != n {
            self.gpu.copy_gdn_slot(&self.state, snapshot + nacc, phys);
        }
        self.record_decode_ring_ckpts(phys, main_pos, nacc, snapshot);

        // Keep DWarp ring synchronized so DWarp stays hot across forced and free-text segments!
        if df2_ring_ready {
            let m = nacc + 1;
            let blk = crate::dflash2::block();
            let wide = self.df2_sink_tree.clone();
            if let Some(df2) = self.df2.as_mut() {
                if n <= blk {
                    let _ = df2.sync_staging_from_sink();
                    let _ = df2.inject_dev(m, None);
                } else if let Some(wide) = wide {
                    let mut s0 = 0usize;
                    while s0 < m {
                        let take = (m - s0).min(blk);
                        let cols: Vec<usize> = (s0..s0 + take).collect();
                        let _ = df2.sync_staging_from_wide(&wide, &cols);
                        let _ = df2.inject_dev(take, None);
                        s0 += take;
                    }
                }
                df2.note_ring(phys);
            }
        }

        // Keep MTP head synchronized if primed.
        if mtp_primed && self.mtp.head_present() {
            let (mtp_kc_ptr, mtp_vc_ptr) = (*self.mtp_kc[phys].device_ptr(), *self.mtp_vc[phys].device_ptr());
            self.gpu.copy_hidden_col(*self.mtp_h_prev[phys].device_ptr(), &vout, nacc);
            let n_rp = nacc + 1;
            let rp_hidden = self.pool.get_bf16(h * n_rp);
            let rp_ptr = *rp_hidden.device_ptr();
            if let Some(h_save) = self.mtp_h_save.as_ref() {
                self.gpu.copy_hidden_col(rp_ptr, h_save, 0);
            }
            if nacc > 0 {
                self.gpu.copy_hidden_cols(rp_ptr + (h * 2) as u64, &vout, 0, nacc);
            }
            let mut rp_toks = Vec::with_capacity(n_rp);
            rp_toks.push(committed_tok);
            rp_toks.extend_from_slice(&drafts[..nacc]);
            self.gpu.mtp_reprime(&mut self.pool, &rp_hidden, &rp_toks, main_pos - 1, mtp_kc_ptr, mtp_vc_ptr, kv_stride);
            self.pool.release_bf16(rp_hidden, h * n_rp);
        }
        self.pool.release_bf16(vout, h * n);

        // Emit committed tokens up to budget / EOS / schema completion.
        let eos = self.eos.clone();
        let mut to_emit: Vec<u32> = Vec::with_capacity(emitted.len());
        let mut hit_eos = false;
        let mut schema_done = false;
        let mut st_cur = start_state;
        for &t in &emitted {
            if generated + to_emit.len() >= max_new {
                break;
            }
            to_emit.push(t);
            if let Some(ns) = sm.step(st_cur, t) {
                st_cur = ns;
                if sm.is_complete(st_cur) {
                    schema_done = true;
                    break;
                }
            } else {
                schema_done = true;
                break;
            }
            if eos.contains(&t) && !ignore_eos && generated + to_emit.len() >= min_new {
                hit_eos = true;
                break;
            }
        }
        let emit_count = to_emit.len();
        let finished = hit_eos || schema_done || generated + emit_count >= max_new;

        {
            let cache = &mut self.slot_cache[phys];
            cache.push(committed_tok);
            cache.extend_from_slice(&emitted[..nacc]);
        }
        {
            let lane = self.lanes[i].as_mut().unwrap();
            for &t in &to_emit {
                let _ = lane.tx.send(TokEvent::Tok(t));
                lane.hist_push(t);
                lane.hist_trim();
            }
            lane.schema_state = st_cur;
            lane.generated += emit_count;
            if !greedy {
                lane.seed = splitmix64(step_key);
            }
            lane.last_tok = *to_emit.last().unwrap_or(&committed_tok);
            lane.pos = if !finished { main_pos + nacc + 1 } else { main_pos + emit_count };
            if mtp_primed {
                lane.mtp_pos = lane.pos - 1;
            }
            lane.df2_carry_tail.clear();
            lane.df2_burst_b16 = false;
        }
        self.gaad_stat_steps += 1;
        self.gaad_stat_forced += forced_cnt.min(nacc) as u64;
        if self.gaad_stat_steps == 1 || self.gaad_stat_steps % 50 == 0 {
            crate::reprintln!(
                "[gaad] step={} n={} nacc={} emitted={} forced={} df2_spliced={}",
                self.gaad_stat_steps, n, nacc, emit_count, forced_cnt, used_df2
            );
        }
        self.resident_dirty = true;
        Some(finished)
    }

    /// GaaD-tools: zero-tokenizer structural boilerplate proposal for unmasked tool-call outputs.
    pub(super) fn gaad_tool_propose(&self, i: usize, mode: CopyMode) -> Option<crate::copy_span::Proposal> {
        if !gaad_tools_enabled() {
            return None;
        }
        let l = self.lanes[i].as_ref()?;
        if l.schema.is_some() {
            return None;
        }
        let budget = l.max_new.saturating_sub(l.generated);
        let df2_room = if mode == CopyMode::Df2 {
            self.df2.as_ref().map_or(usize::MAX, |d| d.max_c().saturating_sub(d.nprev()))
        } else {
            usize::MAX
        };
        let max_w = (crate::gpu::MAX_VERIFY - 1)
            .min(budget.saturating_sub(1))
            .min(self.kv_stride.saturating_sub(l.pos + 1))
            .min(df2_room.saturating_sub(1));
        // When DWarp is active, only trigger on >=4-token unambiguous structural continuations so
        // we beat DWarp's round without ever hijacking short general text.
        let min_prop = if mode == CopyMode::Df2 { 4 } else { 2 };
        let prompt_len = l.pos.saturating_sub(l.generated);
        let toks = propose_tool_boilerplate(&self.slot_cache[l.phys], l.last_tok, prompt_len, min_prop, max_w)?;
        let ctx_len = self.slot_cache[l.phys].len() + 1;
        Some(crate::copy_span::Proposal {
            tokens: toks,
            src: 0,
            source: crate::copy_span::Source::Search { match_len: min_prop },
            max_w,
            ctx_len,
            ramp: usize::MAX,
            ext: false,
        })
    }
}

#[cfg(test)]
mod gaad_tests {
    use super::*;
    use crate::json_schema::{compile_response_format, VocabTable};
    use serde_json::json;

    #[test]
    fn schema_mask_forced_token_and_chain_exact() {
        // Synthetic single-byte + multi-byte vocab covering JSON structural tokens.
        let mut pieces: Vec<(u32, Vec<u8>)> = Vec::new();
        for b in 0x20u8..=0x7Eu8 {
            pieces.push((b as u32, vec![b]));
        }
        let vt = VocabTable::build(pieces);
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "tool_args",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "unit": { "type": "string", "enum": ["celsius"] }
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": false
                }
            }
        });
        let mut sm = compile_response_format(&rf).unwrap().unwrap();
        sm.set_vocab_table(&vt);

        // Start state allows '{' (and optional whitespace). Feed '{' and '"' -> "city" is forced!
        let mut st = sm.start_state();
        st = sm.step(st, b'{' as u32).unwrap();
        st = sm.step(st, b'"' as u32).unwrap();
        // Now inside key name with only "city" and "unit" available -> 'c' or 'u' (2 choices, not forced).
        assert_eq!(sm.forced_token(st), None);
        // Feed 'c' -> "ity" + '"' are ALL uniquely forced (`|V_valid| == 1`)!
        st = sm.step(st, b'c' as u32).unwrap();
        let chain = sm.forced_chain(st, 8);
        let chain_str: String = chain.iter().map(|&id| id as u8 as char).collect();
        assert_eq!(chain_str, "ity\"", "expected exact forced chain for key 'city', got {chain_str:?}");
        // Verify each token in the chain had popcount == 1 in its allowed bitset.
        let mut s2 = st;
        for &tok in &chain {
            let bits = sm.allowed(s2);
            let ones: u32 = bits.iter().map(|w| w.count_ones()).sum();
            assert_eq!(ones, 1, "forced token must have |V_valid| == 1");
            s2 = sm.step(s2, tok).unwrap();
        }
    }

    #[test]
    fn propose_tool_boilerplate_matches_prompt_markup_unambiguously() {
        // Simulated prompt containing Qwen4 XML tool-call schema tokens [100..115]
        let mut ctx = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        // Tool template in prompt: <tool_call>(200) \n(201) <function=(202) get_weather(203) >(204) \n(201) <parameter=(205) city(206) >(207)
        ctx.extend_from_slice(&[200, 201, 202, 203, 204, 201, 205, 206, 207, 50, 51, 52]);
        let prompt_len = ctx.len();
        // Model emits something else, then opens <tool_call>\n<function=
        ctx.extend_from_slice(&[70, 71, 200, 201]);
        let prop = propose_tool_boilerplate(&ctx, 202, prompt_len, 4, 8).unwrap();
        assert_eq!(prop, vec![203, 204, 201, 205, 206, 207]);
        // Non-matching tail returns None
        assert_eq!(propose_tool_boilerplate(&ctx, 999, prompt_len, 4, 8), None);
    }
}
