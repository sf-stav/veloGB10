//! `--probe-inkling2-dwarp`: Gate 1/2/3 verification harness for DWarp-v1 (`--spec-source dwarp --draft-dir <dir>`).
//!
//! Usage:
//!   ./gb10_inference --probe-inkling2-dwarp \
//!       --model-dir /path/to/Inkling-2-Mini \
//!       --draft-dir /path/to/Inkling-2-Mini/dwarp_v1 \
//!       [--golden /tmp/dwarp_pert/golden.safetensors] \
//!       [--inkling2-dwarp-dtype auto|bf16|fp8|nvfp4] \
//!       [--inkling2-dwarp-shortlist 64|128|0] \
//!       [--inkling2-dwarp-max-drafts 15] \
//!       [--inkling2-dwarp-edit on|off] \
//!       [--inkling2-mtp-tokens 256]

use super::super::gpu::dp;
use super::super::gpu::k1::f32_to_bf16;
use super::super::model::{GpuModel, Seg};
use super::super::pack::{open_single, Inkling2Pack};
use super::dwarp::{DwarpDev, DwarpOpts};
use super::policy::{HwCost, Policy};
use anyhow::{ensure, Context, Result};
use cudarc::driver::CudaDevice;
use std::path::Path;

fn cmp_vec(name: &str, a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    assert_eq!(a.len(), b.len(), "cmp_vec {name} len {} vs {}", a.len(), b.len());
    let (mut mx, mut e2, mut a2, mut b2, mut dot) = (0.0f32, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d > mx { mx = d; }
        e2 += (x as f64 - y as f64).powi(2);
        a2 += (x as f64).powi(2);
        b2 += (y as f64).powi(2);
        dot += (x as f64) * (y as f64);
    }
    let rel = (e2 / b2.max(1e-30)).sqrt() as f32;
    let cos = (dot / (a2.sqrt() * b2.sqrt()).max(1e-30)) as f32;
    println!("  [Gate1] {name:14}: max_abs={mx:.3e} rel_l2={rel:.4e} cos={cos:.6}");
    (mx, rel, cos)
}

pub fn probe(model_dir: &Path, opts: &DwarpOpts, golden: Option<&Path>, n_toks: usize) -> Result<()> {
    let dev = CudaDevice::new(0).context("CUDA device 0")?;
    let g = GpuModel::load(model_dir, &dev)?;
    let pack = Inkling2Pack::open(model_dir)?;
    let dw = DwarpDev::load(&g, &pack, opts)?;
    let mut dw_w = dw.new_work(&g.dev)?;
    let mut dw_lane = dw.new_lane(&g.dev, 4096)?;

    // -------------------------------------------------------------------------
    // Gate 1: Golden PyTorch GPU/CPU parity check (when --golden is provided)
    // -------------------------------------------------------------------------
    if let Some(gpath) = golden {
        println!("=== DWARP Gate 1: Golden Parity ({}, dtype={:?}) ===", gpath.display(), dw.eff_dtype);
        let st = open_single(gpath)?;
        let i32v = |b: &[u8]| -> Vec<i32> { b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let mi = i32v(&st.raw("meta_i32")?);
        let (ap, l_seq, bsz) = (mi[0] as usize, mi[1] as usize, mi[2] as usize);
        let mf = st.plain_f32("meta_f32")?;
        let (temp, top_p) = (mf[0], mf[1]);
        let taps_f = st.plain_f32("taps")?;
        let taps_b: Vec<u16> = taps_f.iter().map(|&x| f32_to_bf16(x)).collect();
        let anchor_emb = st.plain_f32("anchor_emb")?;
        let carry_emb = st.plain_f32("carry_emb")?;
        let is_carry: Vec<bool> = i32v(&st.raw("is_carry")?).into_iter().map(|x| x != 0).collect();
        let depths = i32v(&st.raw("depths")?);
        let parent_idx = i32v(&st.raw("parent_idx")?);
        let prev_toks: Vec<u32> = i32v(&st.raw("prev_toks")?).into_iter().map(|x| x as u32).collect();

        let dump = dw.probe_forward_block(
            &g, &mut dw_w, &dw_lane, &taps_b, l_seq, ap,
            &anchor_emb, &carry_emb, &is_carry, &depths, &parent_idx,
            temp, top_p, &prev_toks,
        )?;
        let _ = bsz;
        let (_, _, c_s16) = cmp_vec("s16", &dump.s16, &st.plain_f32("s16")?);
        let (_, _, c_sd) = cmp_vec("sD", &dump.sd, &st.plain_f32("sD")?);
        let (_, _, c_d13) = cmp_vec("delta_13", &dump.delta_13, &st.plain_f32("delta_13")?);
        let (_, _, c_fr) = cmp_vec("f_rnn", &dump.f_rnn, &st.plain_f32("f_rnn")?);
        let (_, _, c_fin) = cmp_vec("fin", &dump.fin, &st.plain_f32("fin")?);
        let (_, _, c_piv) = cmp_vec("pivot_logits", &dump.pivot_logits, &st.plain_f32("pivot_logits")?);
        let (_, _, c_z) = cmp_vec("markov_z", &dump.markov_z, &st.plain_f32("markov_z")?);
        let (_, _, c_st) = cmp_vec("markov_state", &dump.markov_state, &st.plain_f32("markov_state")?);
        let min_cos = match dw.eff_dtype {
            super::dwarp::DwarpDtype::Bf16 => 0.99,
            super::dwarp::DwarpDtype::Fp8 => 0.97,
            super::dwarp::DwarpDtype::Nvfp4 | super::dwarp::DwarpDtype::Auto => 0.92,
        };
        ensure!(
            c_s16 > 0.999 && c_sd > 0.999 && c_d13 > 0.999 && c_fr > 0.99 && c_fin > min_cos && c_piv > min_cos && c_z > min_cos && c_st > min_cos,
            "Gate 1 parity below threshold {min_cos}: fin={c_fin:.5} piv={c_piv:.5} z={c_z:.5} st={c_st:.5}"
        );
        println!("  [Gate1] PASSED (dtype={:?}, fin_cos={c_fin:.6}, z_cos={c_z:.6})", dw.eff_dtype);
    }

    // -------------------------------------------------------------------------
    // Gate 2 + Gate 3: Real Inkling-2-Mini Greedy Bit-Identity, Acceptance & Speed
    // -------------------------------------------------------------------------
    let tok_path = model_dir.join("tokenizer.json");
    let tok = crate::tokenizer::QwenTokenizer::from_file(&tok_path.to_string_lossy())
        .context("tokenizer.json")?;
    let prompt_text = "Write a clean, well-documented Rust implementation of a lock-free ring buffer (SPSC queue) with acquire/release memory ordering, full unit tests, and explain the memory barriers:\n\n```rust\n";
    let prompt_ids: Vec<u32> = tok.encode(prompt_text, true)?;
    println!(
        "\n=== DWARP Gate 2+3: Greedy Bit-Identity & Real Acceptance (prompt={} toks, gen={} toks, dtype={:?}, shortlist={}, max_drafts={}, edit={}) ===",
        prompt_ids.len(), n_toks, dw.eff_dtype, opts.shortlist, opts.max_drafts, opts.edit
    );

    let mut ws = g.new_work()?;
    let mut taps_buf = g.dev.alloc_zeros::<u16>(super::super::model::CHUNK * dw.ntaps * dw.hidden)?;
    g.dev.memset_zeros(&mut taps_buf)?;
    ws.taps = Some(taps_buf);
    ws.tap_visits = dw.tap_visits();

    // 1. Plain greedy reference
    let mut plain_lanes = vec![g.new_lane(4096)?];
    g.bind_lanes(&mut ws, &plain_lanes)?;
    let last_i = prompt_ids.len() - 1;
    let seg = [Seg { lane: 0, p0: 0, m: prompt_ids.len() }];
    let refs: Vec<&_> = plain_lanes.iter().collect();
    g.forward(&mut ws, &refs, &seg, &prompt_ids, &[last_i])?;
    plain_lanes[0].pos = prompt_ids.len();
    let first_tok = g.sample(&mut ws, &[0.0], &[0])?[0];

    let mut plain_toks = Vec::with_capacity(n_toks);
    plain_toks.push(first_tok);
    let mut cur = first_tok;
    let t_plain = std::time::Instant::now();
    for _ in 1..n_toks {
        ws.greedy_head = true;
        g.verify_lanes(&mut ws, &mut plain_lanes, &[(0, &[cur])], true)?;
        ws.greedy_head = false;
        plain_lanes[0].pos += 1;
        cur = g.sample(&mut ws, &[0.0], &[0])?[0];
        plain_toks.push(cur);
    }
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
    let plain_tps = (n_toks - 1) as f64 / (plain_ms / 1e3);
    println!("  [Plain] {} toks in {:.1} ms ({:.1} tok/s)", n_toks, plain_ms, plain_tps);

    // 2. DWarp-v1 greedy speculative decode
    let mut spec_lanes = vec![g.new_lane(4096)?];
    g.bind_lanes(&mut ws, &spec_lanes)?;
    dw_lane = dw.new_lane(&g.dev, 4096)?;
    let refs2: Vec<&_> = spec_lanes.iter().collect();
    g.forward(&mut ws, &refs2, &seg, &prompt_ids, &[last_i])?;
    let taps_ptr = dp(ws.taps.as_ref().unwrap());
    dw.commit_ctx(g.k, &mut dw_w, &dw_lane, taps_ptr, prompt_ids.len(), 0)?;
    spec_lanes[0].pos = prompt_ids.len();
    let first_spec = g.sample(&mut ws, &[0.0], &[0])?[0];
    ensure!(first_spec == first_tok, "first token mismatch: spec={first_spec} plain={first_tok}");

    let mut spec_toks = Vec::with_capacity(n_toks);
    spec_toks.push(first_spec);
    let mut next_tok = first_spec;
    let mut pol = Policy::new(22.0, 1.0, 3.9, opts.max_drafts);
    let mut hw = HwCost::new(22.0, 1.0, 3.9);
    hw.min_slope = 0.25;
    let mut rounds = 0usize;
    let mut tot_drafted = 0usize;
    let mut tot_acc = 0usize;
    let mut hist = [0usize; 16];
    let mut draft_ms_sum = 0.0f64;
    let mut verify_ms_sum = 0.0f64;
    let mut carry_rounds = 0usize;
    let mut piv_sum = vec![0.0f64; opts.max_drafts];
    let mut piv_cnt = vec![0usize; opts.max_drafts];

    let t_spec = std::time::Instant::now();
    while spec_toks.len() < n_toks {
        let left = n_toks - spec_toks.len();
        let cap = opts.max_drafts.min(dw.block - 1).min(left.saturating_sub(1));
        if cap == 0 {
            ws.greedy_head = true;
            g.verify_lanes(&mut ws, &mut spec_lanes, &[(0, &[next_tok])], true)?;
            ws.greedy_head = false;
            let nt = g.sample(&mut ws, &[0.0], &[0])?[0];
            spec_lanes[0].pos += 1;
            spec_toks.push(nt);
            break;
        }
        let p0 = spec_lanes[0].pos;
        let carry = if opts.edit { dw_lane.carry_toks.clone() } else { Vec::new() };
        if !carry.is_empty() { carry_rounds += 1; }
        let k_run = dw_lane.k_for_round(0.0, cap);
        let td0 = std::time::Instant::now();
        let dr = dw.draft(&g, &mut dw_w, &dw_lane, next_tok, p0, 0.0, 1.0, 0x1234 + rounds as u64, k_run, &carry)?;
        let d_ms = td0.elapsed().as_secs_f64() * 1e3;
        draft_ms_sum += d_ms;
        for (j, &pp) in dr.pivot_p.iter().enumerate() {
            if j < piv_sum.len() { piv_sum[j] += pp as f64; piv_cnt[j] += 1; }
        }
        hw.apply_to(&mut pol);
        let scores = super::dwarp::dwarp_policy_scores(0.0, &dr.conf, &dr.pivot_p);
        let c = pol.choose(&scores, k_run.min(scores.len())).max(1);
        let mut vtoks = Vec::with_capacity(c + 1);
        vtoks.push(next_tok);
        vtoks.extend_from_slice(&dr.toks[..c]);

        let tv0 = std::time::Instant::now();
        ws.greedy_head = true;
        g.verify_lanes(&mut ws, &mut spec_lanes, &[(0, &vtoks)], true)?;
        ws.greedy_head = false;
        let gt = g.sample(&mut ws, &vec![0.0; c + 1], &vec![0u64; c + 1])?;
        let mut acc = 0usize;
        let mut nt = gt[0];
        for j in 0..c {
            if gt[j] == dr.toks[j] { acc += 1; } else { nt = gt[j]; break; }
        }
        if acc == c { nt = gt[c]; }
        dw.commit_ctx(g.k, &mut dw_w, &dw_lane, dp(ws.taps.as_ref().unwrap()), acc + 1, p0)?;
        let v_ms = tv0.elapsed().as_secs_f64() * 1e3;
        verify_ms_sum += v_ms;

        if opts.edit && acc + 1 < c && dw.is_carry_plausible(&g, &dw_w, acc, 0.0, nt)? {
            dw_lane.carry_toks = dr.toks[acc + 1..c].to_vec();
        } else {
            dw_lane.carry_toks.clear();
        }
        dw_lane.update_dyn_k(0.0, k_run, c, acc, cap);
        spec_lanes[0].pos += acc + 1;
        hw.learn_verify(c + 1, v_ms);
        hw.learn_draft(d_ms);
        pol.learn(&scores, c, acc, v_ms, d_ms);

        rounds += 1;
        tot_drafted += c;
        tot_acc += acc;
        hist[acc.min(15)] += 1;
        for &t in &dr.toks[..acc] {
            if spec_toks.len() < n_toks { spec_toks.push(t); }
        }
        if spec_toks.len() < n_toks { spec_toks.push(nt); }
        next_tok = nt;
    }
    let spec_ms = t_spec.elapsed().as_secs_f64() * 1e3;
    let spec_tps = (n_toks - 1) as f64 / (spec_ms / 1e3);

    // Assert 100% greedy bit-identity!
    let mut first_diff = None;
    for (idx, (&a, &b)) in spec_toks.iter().zip(plain_toks.iter()).enumerate() {
        if a != b { first_diff = Some((idx, a, b)); break; }
    }
    ensure!(first_diff.is_none(), "GREEDY BIT-IDENTITY FAILED at {:?}!", first_diff);

    let mean_g = (tot_acc + rounds) as f64 / rounds.max(1) as f64;
    let mean_acc = tot_acc as f64 / rounds.max(1) as f64;
    let mean_drafted = tot_drafted as f64 / rounds.max(1) as f64;
    let mean_d_ms = draft_ms_sum / rounds.max(1) as f64;
    let mean_v_ms = verify_ms_sum / rounds.max(1) as f64;
    println!("  [Gate2] GREEDY BIT-IDENTITY: PASS ({}/{} tokens 100% exact vs plain!)", n_toks, n_toks);
    println!(
        "  [Gate3] DWarp-v1: {:.1} tok/s ({:.2}x vs plain) | rounds={rounds} | mean_drafted={mean_drafted:.2} | mean_acc={mean_acc:.2} (g={mean_g:.2} tok/step) | carry_rounds={carry_rounds}",
        spec_tps, spec_tps / plain_tps
    );
    println!("  [Gate3] Latency: mean_draft={mean_d_ms:.2} ms | mean_verify={mean_v_ms:.2} ms | total/round={:.2} ms", mean_d_ms + mean_v_ms);
    let hist_s: Vec<String> = hist.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(k, c)| format!("{k}:{c}")).collect();
    println!("  [Gate3] Accept hist: {}", hist_s.join(" "));
    let piv_s: Vec<String> = piv_sum.iter().zip(&piv_cnt).enumerate().take(8)
        .map(|(j, (&s, &n))| format!("s{}={:.2}", j + 1, s / n.max(1) as f64)).collect();
    println!("  [Gate3] Pivot P(acc) slots 1..8: {}", piv_s.join(" "));

    // 3. Quick sampled (T=0.85) accept_tp smoke check
    let p0 = spec_lanes[0].pos;
    let dr_s = dw.draft(&g, &mut dw_w, &dw_lane, next_tok, p0, 0.85, 0.95, 0x9999, 8, &[])?;
    let mut vtoks_s = vec![next_tok];
    vtoks_s.extend_from_slice(&dr_s.toks[..8]);
    g.verify_lanes(&mut ws, &mut spec_lanes, &[(0, &vtoks_s)], true)?;
    let (acc_s, nt_s) = dw.accept_tp(&g, &mut dw_w, dp(&ws.logits), 8, 0.85, 0x7777)?;
    ensure!((nt_s as usize) < g.cfg.vocab, "sampled token out of range: {nt_s}");
    println!("  [Gate2] Sampled T=0.85 shortlist accept_tp smoke: PASS (accepted={acc_s}/8, next_tok={nt_s})");

    Ok(())
}
