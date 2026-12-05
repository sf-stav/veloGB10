//! Single-entry CLI probe hook for `flint` (`--probe-flint-pack`, `--probe-flint-binv`,
//! `--probe-flint-xchain`, `--probe-flint-shard-plan`, `--probe-flint-tp-loopback`).
//! Uses `crate::rprintln!` exclusively so `logq` quiet-boot invariants stay untouched.

use super::config::PackFormat;
use super::gpu::weights::StockWeightMode;
use super::model::GpuModel;
use super::pack::FlintPack;
use super::tp::shard::Rank;
use super::tp::xport::Xport;
use super::tp::TpRank;
use anyhow::{ensure, Context, Result};
use std::path::Path;

fn rel_l2(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        num += (d as f64) * (d as f64);
        den += (y as f64) * (y as f64);
    }
    ((num / den.max(1e-30)).sqrt(), max_abs)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

pub fn try_dispatch(args: &[String]) -> Option<Result<()>> {
    if args.iter().any(|a| a == "--probe-flint-pack") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-pack requires --model-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let n_layers: usize = crate::arg_value(args, "--layers")
                .and_then(|s| s.parse().ok())
                .unwrap_or(6);
            let summary = super::cpu::probe_pack_summary(dir)?;
            crate::rprintln!("{summary}");

            let pack = FlintPack::open(dir)?;
            // Exact Flint-tokenized `<|user|>What is the capital of France?<|assistant|>`
            let prompt: Vec<u32> = vec![150_003, 2387, 332, 269, 6963, 297, 9865, 30, 150_004];
            let (cpu_h, _) = super::cpu::forward_cpu_slice(&pack, &prompt, n_layers)?;

            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let g = GpuModel::load_slice(dir, &dev, None, StockWeightMode::Bf12, Some(n_layers), false)?;
            let mut ws = g.new_work(2048)?;
            let mut lane = g.new_lane(2048)?;
            // Test chunked / prefill path on `prompt[..prompt.len()-1]` + decode M=1 on last token!
            let split = prompt.len() - 1;
            g.forward_tokens(&mut ws, &mut lane, &prompt[..split], false, false)?;
            let pf_h = g.read_hidden_f32(&ws, split)?;
            g.forward_tokens(&mut ws, &mut lane, &prompt[split..], false, false)?;
            let dec_h = g.read_hidden_f32(&ws, 1)?;

            let (pf_rel, pf_max) = rel_l2(&pf_h[split - 1], &cpu_h[split - 1]);
            let (dec_rel, dec_max) = rel_l2(&dec_h[0], &cpu_h[split]);
            crate::rprintln!(
                "flint GPU-vs-CPU ({n_layers}L, {}): prefill_last rel_l2={pf_rel:.6e} max_abs={pf_max:.5} | decode rel_l2={dec_rel:.6e} max_abs={dec_max:.5}",
                pack.cfg.pack_format.label()
            );
            ensure!(pf_rel < 1.5e-2 && dec_rel < 1.5e-2, "GPU-vs-CPU rel_l2 exceeded tolerance ({pf_rel}, {dec_rel})");

            if pack.cfg.pack_format == PackFormat::StockBf16 {
                let g16 = GpuModel::load_slice(dir, &dev, None, StockWeightMode::Bf16, Some(n_layers), false)?;
                let mut ws16 = g16.new_work(2048)?;
                let mut l16 = g16.new_lane(2048)?;
                g16.forward_tokens(&mut ws16, &mut l16, &prompt[..split], false, false)?;
                g16.forward_tokens(&mut ws16, &mut l16, &prompt[split..], false, false)?;
                let dec16 = g16.read_hidden_f32(&ws16, 1)?;
                let (bf12_rel, bf12_max) = rel_l2(&dec_h[0], &dec16[0]);
                crate::rprintln!(
                    "flint BF12-vs-BF16 lossless check ({n_layers}L): rel_l2={bf12_rel:.6e} max_abs={bf12_max:.6e} (0-ULP target == 0.0)"
                );
                ensure!(bf12_max == 0.0, "BF12 lossless weight check failed: max_abs={bf12_max}");
            }
            crate::rprintln!("PASS: --probe-flint-pack");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-flint-binv") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-binv requires --model-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let n_layers: Option<usize> = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok());
            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let g = GpuModel::load_slice(dir, &dev, None, StockWeightMode::Bf12, n_layers, false)?;
            let mut ws = g.new_work(2048)?;
            let mut lane = g.new_lane(2048)?;

            // Exact Flint-tokenized `<|user|>What is the capital of France?<|assistant|>`
            let prefix: Vec<u32> = vec![150_003, 2387, 332, 269, 6963, 297, 9865, 30, 150_004];
            g.forward_tokens(&mut ws, &mut lane, &prefix, false, false)?;
            let base_pos = lane.pos;

            let cand_ids: [u32; 16] = [150_006, 791, 6722, 315, 220, 17, 10, 17, 374, 220, 19, 13, 150_007, 19, 13, 150_001];
            lane.pos = base_pos;
            g.forward_tokens(&mut ws, &mut lane, &cand_ids[..1], true, true)?;
            let ref_logits = g.read_last_logits_host(&ws)?;
            let ref_h = g.read_hidden_f32(&ws, 1)?[0].clone();

            for &m in &[2usize, 4, 8, 16] {
                lane.pos = base_pos;
                g.forward_tokens(&mut ws, &mut lane, &cand_ids[..m], true, true)?;
                let h_m = g.read_hidden_f32(&ws, m)?;
                let (_, h_max) = rel_l2(&h_m[0], &ref_h);
                let k = super::gpu::FlintKernels::global(&dev)?;
                k.sync()?;
                let mut row0_logits = vec![0.0f32; g.rank.vn];
                k.dtoh_into(super::gpu::dp(&ws.logits), &mut row0_logits)?;
                let (_, l_max) = rel_l2(&row0_logits, &ref_logits);
                crate::rprintln!("flint binv M=1 vs M={m:2}: hidden_max_diff={h_max:.6e} logits_max_diff={l_max:.6e}");
                ensure!(h_max == 0.0 && l_max == 0.0, "batch invariance broken at M={m}: h={h_max} l={l_max}");
            }
            crate::rprintln!("PASS: --probe-flint-binv (0.0 bit-identical across M=1,2,4,8,16)");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-flint-xchain") {
        return Some((|| {
            let nv4_s = crate::arg_value(args, "--nvfp4-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-xchain requires --nvfp4-dir <DIR> --stock-dir <DIR>"))?;
            let stk_s = crate::arg_value(args, "--stock-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-xchain requires --nvfp4-dir <DIR> --stock-dir <DIR>"))?;
            let n_layers: Option<usize> = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok());
            let prompt: Vec<u32> = vec![150_003, 2387, 332, 269, 6963, 297, 9865, 30, 150_004];

            let (nv4_logits, nv4_top1) = {
                let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
                let g = GpuModel::load_slice(Path::new(nv4_s), &dev, None, StockWeightMode::Bf12, n_layers, false)?;
                let mut ws = g.new_work(2048)?;
                let mut lane = g.new_lane(2048)?;
                g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
                let lg = g.read_last_logits_host(&ws)?;
                let t1 = crate::sampler::argmax(&lg);
                (lg, t1)
            };
            {
                let trim_dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
                crate::uma_mem::trim(&trim_dev);
            }
            let (stk_logits, stk_top1) = {
                let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
                let g = GpuModel::load_slice(Path::new(stk_s), &dev, None, StockWeightMode::Bf12, n_layers, false)?;
                let mut ws = g.new_work(2048)?;
                let mut lane = g.new_lane(2048)?;
                g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
                let lg = g.read_last_logits_host(&ws)?;
                let t1 = crate::sampler::argmax(&lg);
                (lg, t1)
            };
            let cos = cosine_sim(&nv4_logits, &stk_logits);
            crate::rprintln!(
                "flint xchain (NVFP4 vs Lossless-BF12): logit_cosine={cos:.6} nvfp4_top1={nv4_top1} stock_top1={stk_top1}"
            );
            ensure!(cos > 0.96, "xchain cosine {cos} below 0.96 threshold");
            crate::rprintln!("PASS: --probe-flint-xchain");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-flint-shard-plan") {
        return Some((|| {
            let dir = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-shard-plan requires --model-dir <DIR>"))?;
            let worlds: Vec<usize> = match crate::arg_value(args, "--tp") {
                Some(s) => vec![s.parse()?],
                None => vec![2, 3, 4, 6, 8],
            };
            for world in worlds {
                for r in 0..world {
                    let plan = super::tp::ship::plan_rank(Path::new(dir), world, r, super::tp::ship::DEFAULT_DEAL)?;
                    let gb = plan.total_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0);
                    crate::rprintln!(
                        "flint shard-plan world={world} rank={r}: {} files, {} presliced tensors, {:.2} GiB",
                        plan.files.len(),
                        plan.presliced.len(),
                        gb
                    );
                }
            }
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-flint-tp-loopback") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-tp-loopback requires --model-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let world: usize = crate::arg_value(args, "--tp").and_then(|s| s.parse().ok()).unwrap_or(4);
            let n_layers: usize = crate::arg_value(args, "--layers").and_then(|s| s.parse().ok()).unwrap_or(6);
            let prompt: Vec<u32> = vec![150_000, 150_003, 9707, 11, 1246, 525, 498, 30, 150_004];

            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let cfg = super::config::FlintConfig::load(dir)?;
            let ref_h = {
                let g1 = GpuModel::load_slice(dir, &dev, None, StockWeightMode::Bf12, Some(n_layers), false)?;
                let mut ws1 = g1.new_work(512)?;
                let mut l1 = g1.new_lane(512)?;
                g1.forward_tokens(&mut ws1, &mut l1, &prompt, false, false)?;
                g1.read_hidden_f32(&ws1, prompt.len())?
            };

            let xs = Xport::loopback_group(world);
            let tp_h = std::thread::scope(|sco| -> Result<Vec<Vec<f32>>> {
                let mut handles = Vec::new();
                for (r, x) in xs.into_iter().enumerate() {
                    let d = dev.clone();
                    let rk = Rank::new(r, world, &cfg)?;
                    let p_ref = &prompt;
                    handles.push(sco.spawn(move || -> Result<Vec<Vec<f32>>> {
                        d.bind_to_thread().map_err(|e| anyhow::anyhow!("bind: {e}"))?;
                        let mut gr = GpuModel::load_slice(dir, &d, Some(rk), StockWeightMode::Bf12, Some(n_layers), false)?;
                        gr.tp = Some(TpRank::new(&d, x, None)?);
                        let mut wsr = gr.new_work(512)?;
                        let mut lr = gr.new_lane(512)?;
                        gr.forward_tokens(&mut wsr, &mut lr, p_ref, false, false)?;
                        gr.read_hidden_f32(&wsr, p_ref.len())
                    }));
                }
                let mut out0 = None;
                for (r, h) in handles.into_iter().enumerate() {
                    let res = h.join().map_err(|_| anyhow::anyhow!("tp loopback rank {r} panicked"))??;
                    if r == 0 {
                        out0 = Some(res);
                    }
                }
                Ok(out0.unwrap())
            })?;

            let (rel, max_d) = rel_l2(tp_h.last().unwrap(), ref_h.last().unwrap());
            crate::rprintln!("flint TP=1 vs TP={world} loopback ({n_layers}L): rel_l2={rel:.6e} max_abs={max_d:.6e}");
            ensure!(rel < 1e-2 && max_d < 2e-3, "TP={world} loopback diff rel_l2={rel} max_abs={max_d}");
            crate::rprintln!("PASS: --probe-flint-tp-loopback (TP={world})");
            Ok(())
        })());
    }

    if args.iter().any(|a| a == "--probe-flint-dflash2") {
        return Some((|| {
            let dir_s = crate::arg_value(args, "--model-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-dflash2 requires --model-dir <DIR> --draft-dir <DIR>"))?;
            let draft_s = crate::arg_value(args, "--draft-dir")
                .ok_or_else(|| anyhow::anyhow!("--probe-flint-dflash2 requires --model-dir <DIR> --draft-dir <DIR>"))?;
            let dir = Path::new(dir_s);
            let draft_dir = Path::new(draft_s);
            let df2_mode = StockWeightMode::parse(crate::arg_value(args, "--flint-df2-weights"))?;

            let (geom, oracle) = super::dflash2::FlintDFlash2::load_oracle(draft_dir)?;
            let pack = FlintPack::open(dir)?;
            let embed_all = pack.read_f32("model.embed_tokens.weight")?;

            let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
            let mut g = GpuModel::load_slice(dir, &dev, None, StockWeightMode::Bf12, None, false)?;
            let df2 = super::dflash2::FlintDFlash2::load(draft_dir, &g, df2_mode)?;
            g.tap_layers = df2.geom.tap_layers.clone();
            let mut ws = g.new_work(4096)?;
            let mut lane = g.new_lane(4096)?;
            let mut dfw = df2.new_work(&g)?;
            let mut df2_lane = df2.new_lane()?;

            // Tokenized `<|user|>What is the capital of France?<|assistant|>`
            let prompt: Vec<u32> = vec![150_003, 2387, 332, 269, 6963, 297, 9865, 30, 150_004];
            let plen = prompt.len();
            g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
            let taps_f32 = g.read_taps_f32(&ws, plen)?;
            let tok0 = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, plen)?;
            df2.commit_ctx(&ws, &mut dfw, &mut df2_lane, plen, 0)?;

            // 1. GPU DFlash2 round 0 (captures CUDA Graph!) vs replay (replays CUDA Graph!) vs CPU Dflash2Oracle
            let dr_cap = df2.draft(&g, &ws, &mut dfw, &df2_lane, tok0, plen, df2.block - 1, 0.0, 1.0, 42)?;
            let h_gpu = df2.read_final_h_f32(&dfw)?;
            let mask_logits_gpu = df2.read_mask_logits_f32(&dfw)?;
            let dr_rep = df2.draft(&g, &ws, &mut dfw, &df2_lane, tok0, plen, df2.block - 1, 0.0, 1.0, 42)?;
            ensure!(
                dr_cap.toks == dr_rep.toks && dr_cap.q_cands == dr_rep.q_cands,
                "DFlash2 CUDA Graph capture vs replay mismatch: {:?} vs {:?}",
                dr_cap.toks,
                dr_rep.toks
            );

            let d = geom.hidden;
            let th_cpu = oracle.tap_project(&taps_f32, plen);
            let ctx_kv = oracle.draft_kv_write(&th_cpu, plen, 0);
            let mut blk_emb = Vec::with_capacity(geom.block_size * d);
            for r in 0..geom.block_size {
                let tid = if r == 0 { tok0 as usize } else { geom.mask_token_id as usize };
                blk_emb.extend_from_slice(&embed_all[tid * d..(tid + 1) * d]);
            }
            let (_, h_cpu) = oracle.backbone_forward(&blk_emb, &ctx_kv, plen);
            let sel_cpu = oracle.select_path(&h_cpu[d..], &mask_logits_gpu, tok0);
            let (h_rel, h_max) = rel_l2(&h_gpu, &h_cpu);
            let h_cos = cosine_sim(&h_gpu, &h_cpu);
            let path_matches = dr_cap.toks.iter().zip(sel_cpu.tokens_v()).filter(|(a, b)| a == b).count();
            crate::rprintln!(
                "flint-dflash2 GPU-vs-Oracle ({}L, {}): h_final rel_l2={h_rel:.6e} cosine={h_cos:.6} max_abs={h_max:.5} | selector match={path_matches}/{} gpu={:?} oracle={:?}",
                geom.n_layers,
                df2_mode.label(),
                df2.block - 1,
                dr_cap.toks,
                sel_cpu.tokens_v()
            );
            ensure!(
                h_cos > 0.998 && h_rel < 2.0e-2 && path_matches >= (df2.block - 1).saturating_sub(1),
                "flint-dflash2 GPU-vs-Oracle exceeded BF16 tolerance: rel_l2={h_rel}, cos={h_cos}, match={path_matches}"
            );

            // 2. Multi-round T=0 speculative decode vs plain M=1 greedy decode (100% lossless bit-identity!)
            let mut spec_out = vec![tok0];
            let mut cur = tok0;
            let mut t0_drafted = 0usize;
            let mut t0_accepted = 0usize;
            let rounds_t0 = 16usize;
            for _ in 0..rounds_t0 {
                let p0 = lane.pos;
                let dr = df2.draft(&g, &ws, &mut dfw, &df2_lane, cur, p0, df2.block - 1, 0.0, 1.0, 42)?;
                let mut v_ids = Vec::with_capacity(1 + dr.toks.len());
                v_ids.push(cur);
                v_ids.extend_from_slice(&dr.toks);
                let vo = g.verify_and_commit(
                    &mut ws, &mut lane, p0, &v_ids, Some(&dr.q_cands),
                    0.0, 1.0, 0.0, 1, 42, p0 + 1, 1024, None, None,
                )?;
                let kept = lane.pos - p0;
                df2.commit_ctx(&ws, &mut dfw, &mut df2_lane, kept, p0)?;
                t0_drafted += vo.drafted;
                t0_accepted += vo.accepted;
                spec_out.extend_from_slice(&vo.emitted);
                cur = vo.bonus;
                if vo.hit_stop {
                    break;
                }
            }

            let mut ref_lane = g.new_lane(4096)?;
            g.forward_tokens(&mut ws, &mut ref_lane, &prompt, true, false)?;
            let mut ref_cur = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, plen)?;
            let mut ref_out = vec![ref_cur];
            while ref_out.len() < spec_out.len() {
                let p = ref_lane.pos;
                g.forward_tokens(&mut ws, &mut ref_lane, &[ref_cur], true, false)?;
                ref_cur = g.sample_last_row(&ws, 0.0, 1.0, 0.0, 1, 42, p + 1)?;
                ref_out.push(ref_cur);
            }
            ensure!(
                spec_out == ref_out,
                "flint-dflash2 T=0 lossless check failed: spec={spec_out:?} vs plain={ref_out:?}"
            );
            let t0_yield = (t0_accepted + rounds_t0) as f64 / (rounds_t0 as f64);
            crate::rprintln!(
                "flint-dflash2 T=0 lossless verify ({} toks): 100% bit-identical to M=1 | accepted={t0_accepted}/{t0_drafted} ({:.1}%), yield={t0_yield:.2} tok/step",
                spec_out.len(),
                100.0 * (t0_accepted as f64) / (t0_drafted.max(1) as f64),
            );

            // 3. Multi-round T=1.0, top_p=0.95, top_k=20 Real-Q Leviathan sampled speculative decode
            lane.pos = 0;
            df2_lane.pos = 0;
            g.forward_tokens(&mut ws, &mut lane, &prompt, true, false)?;
            let mut s_cur = g.sample_last_row(&ws, 1.0, 0.95, 0.0, 20, 2026, plen)?;
            df2.commit_ctx(&ws, &mut dfw, &mut df2_lane, plen, 0)?;
            let mut t1_rounds = 0usize;
            let mut t1_drafted = 0usize;
            let mut t1_accepted = 0usize;
            for _ in 0..24 {
                let p0 = lane.pos;
                let dr = df2.draft(&g, &ws, &mut dfw, &df2_lane, s_cur, p0, df2.block - 1, 1.0, 0.95, 2026)?;
                let mut v_ids = Vec::with_capacity(1 + dr.toks.len());
                v_ids.push(s_cur);
                v_ids.extend_from_slice(&dr.toks);
                let vo = g.verify_and_commit(
                    &mut ws, &mut lane, p0, &v_ids, Some(&dr.q_cands),
                    1.0, 0.95, 0.0, 20, 2026, p0 + 1, 1024, None, None,
                )?;
                let kept = lane.pos - p0;
                df2.commit_ctx(&ws, &mut dfw, &mut df2_lane, kept, p0)?;
                t1_rounds += 1;
                t1_drafted += vo.drafted;
                t1_accepted += vo.accepted;
                s_cur = vo.bonus;
                if vo.hit_stop {
                    break;
                }
            }
            let t1_yield = (t1_accepted + t1_rounds) as f64 / (t1_rounds.max(1) as f64);
            crate::rprintln!(
                "flint-dflash2 T=1.0 Real-Q Leviathan ({t1_rounds} rounds, top_p=0.95, top_k=20): accepted={t1_accepted}/{t1_drafted} ({:.1}%), yield={t1_yield:.2} tok/step",
                100.0 * (t1_accepted as f64) / (t1_drafted.max(1) as f64),
            );
            ensure!(t1_yield >= 2.0, "flint-dflash2 T=1.0 yield unexpectedly low: {t1_yield:.2}");
            crate::rprintln!("PASS: --probe-flint-dflash2");
            Ok(())
        })());
    }

    None
}
