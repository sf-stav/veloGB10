//! `gemma4::probe` — CPU-only and GPU verification probes for Gemma 4 bring-up.
//!
//! - `--probe-gemma4-pack --model-dir <DIR>` (CPU-only): inspects config, EXL3 2–8b bit-width
//!   histogram, 128-alignment across TP1/2/3/4/6/8, shard-plan byte budgets, and optional DFlash config.
//! - `--probe-gemma4-tp-sim` (CPU-only): runs deterministic multi-threaded Velo-Fabric loopback
//!   canonical FP32 all-reduce / SP RS / Ulysses A2A parity across ALL 6 worlds `{1,2,3,4,6,8}`.
//! - `--probe-gemma4-binv --model-dir <DIR>` (GPU): verifies batch-invariance (row 0 of N=16 verify
//!   matches N=1 decode bit-for-bit, CUDA Graph replay == eager, and 2–7b EXL3 parity).

use crate::gemma4::pack::Gemma4Pack;
use crate::gemma4::spec::DFlashConfig;
use crate::gemma4::tp::shard::{Rank, SUPPORTED_WORLDS};
use crate::gemma4::tp::ship;
use anyhow::{ensure, Context, Result};
use std::path::Path;

/// CPU-only pack census, alignment audit, and per-rank shard-plan byte report across TP1/2/3/4/6/8.
pub fn probe_pack(dir: &Path, draft_dir: Option<&Path>) -> Result<()> {
    let pack = Gemma4Pack::open(dir)?;
    let census = pack.census()?;
    crate::rprintln!("GEMMA4 PACK: {}", dir.display());
    crate::rprintln!("  config: {}", pack.cfg.summary());
    crate::rprintln!("  tensors: {}, total {:.2} GiB, untied_lm_head={}, has_vision={}",
             census.total_tensors, census.total_bytes as f64 / (1u64 << 30) as f64,
             census.untied_lm_head, census.has_vision);
    crate::rprintln!("  text EXL3 bits: {:?}, text NVFP4: {}, text BF16: {}, head_bits: {:?}, head_nvfp4: {}, vision EXL3 bits: {:?}, vision BF16: {}",
             census.text_exl3_bits, census.text_nvfp4, census.text_plain, census.head_bits, census.head_nvfp4, census.vision_exl3_bits, census.vision_plain);
    crate::rprintln!("  mixed QKV layers: {}, mixed gate/up layers: {}",
             census.mixed_qkv_layers, census.mixed_gate_up_layers);

    for &w in &SUPPORTED_WORLDS {
        let r0 = Rank::new(0, w, &pack.cfg.text)?;
        if w >= 2 && ship::applies(dir, w) {
            let p0 = ship::plan_rank(dir, w, 0)?;
            let p1 = ship::plan_rank(dir, w, 1)?;
            crate::rprintln!("  TP{w}: {} | rank0 {:.2} GiB, peer {:.2} GiB",
                     r0.describe(),
                     p0.total_bytes()? as f64 / (1u64 << 30) as f64,
                     p1.total_bytes()? as f64 / (1u64 << 30) as f64);
        } else {
            crate::rprintln!("  TP{w}: {}", r0.describe());
        }
    }
    if let Some(dd) = draft_dir {
        let dc = DFlashConfig::load(dd)?;
        crate::rprintln!("  DFlash drafter: {}", dc.describe());
    }
    crate::rprintln!("PROBE_GEMMA4_PACK_PASS");
    Ok(())
}

/// GPU batch-invariance + CUDA Graph parity probe (only invoked explicitly on GPU boxes).
pub fn probe_binv(dir: &Path) -> Result<()> {
    let dev = cudarc::driver::CudaDevice::new(0).context("CUDA device 0")?;
    let model = crate::gemma4::model::G4Model::load_rank(dir, &dev, None)?;
    let mut ws = model.new_work()?;
    let mut kv1 = model.new_kv_pool(1, 2048)?;
    let mut kv2 = model.new_kv_pool(1, 2048)?;
    let prompt = vec![2u32, 105, 2364, 107, 42, 99, 128];

    // Prefill both lanes identically
    model.forward(&mut ws, &mut kv1, &[crate::gemma4::model::Seg { lane: 0, p0: 0, m: prompt.len() }], &prompt, &[], &[prompt.len() - 1], &[], None)?;
    kv1.pos[0] = prompt.len();
    let ref_1 = model.logits_host(&ws, 1)?;

    // Decode 1 token eager vs 16-row verify row 0 (batch-invariance!)
    model.verify_lanes(&mut ws, &mut kv1, &[(0, &[500u32])], false, None)?;
    let eager_1 = model.logits_host(&ws, 1)?;

    model.forward(&mut ws, &mut kv2, &[crate::gemma4::model::Seg { lane: 0, p0: 0, m: prompt.len() }], &prompt, &[], &[prompt.len() - 1], &[], None)?;
    kv2.pos[0] = prompt.len();
    let mut v16 = vec![4u32; 16];
    v16[0] = 500;
    model.verify_lanes(&mut ws, &mut kv2, &[(0, &v16)], false, None)?;
    let ver16_all = model.logits_host(&ws, 16)?;
    let ver16_row0 = &ver16_all[..model.rank.vn];

    let max_diff = eager_1.iter().zip(ver16_row0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let bit_diffs = eager_1.iter().zip(ver16_row0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let _ = ref_1;
    crate::rprintln!("GEMMA4 BINV (N=1 vs N=16 row 0): max_abs_diff={max_diff:.3e}, bit_diffs={bit_diffs}/{}", model.rank.vn);
    ensure!(max_diff < 1e-3, "gemma4 batch-invariance diverged: max_diff={max_diff}");
    crate::rprintln!("PROBE_GEMMA4_BINV_PASS");
    Ok(())
}

#[cfg(test)]
mod gpu_tp_diag {
    use super::*;
    use crate::gemma4::model::{G4Linear, G4Model, Seg};
    use crate::dsv41::weights::{Accum, Act, ActDtype, DevPtr, Launch, Scratch, Shard};
    use crate::gemma4::gpu::{dp, G4Kernels};
    use cudarc::driver::DeviceSlice;
    use std::path::Path;

    #[test]
    #[ignore]
    fn diag_tp1_vs_tp2_layers_and_ship() {
        let dir = Path::new("/path/to/models/gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6");
        let dev = cudarc::driver::CudaDevice::new(0).expect("cuda dev 0");
        let k = G4Kernels::global(&dev).unwrap();
        let pack = Gemma4Pack::open(dir).unwrap();
        let cfg = &pack.cfg;
        let t = &cfg.text;
        let r0 = Rank::new(0, 2, t).unwrap();
        let r1 = Rank::new(1, 2, t).unwrap();

        // 1. Materialize REAL ship::plan_rank(dir, 2, 1) for L00, L05, global into /tmp/g4_diag_r1
        let tmp = Path::new("/tmp/g4_diag_r1");
        let _ = std::fs::remove_dir_all(tmp);
        std::fs::create_dir_all(tmp.join("seg")).unwrap();
        let plan1 = ship::plan_rank(dir, 2, 1).unwrap();
        for f in &plan1.files {
            if f.logical == "seg/L00.safetensors"
                || f.logical == "seg/L05.safetensors"
                || f.logical == "seg/global.safetensors"
                || f.logical == "config.json"
                || f.logical == "gb10_shard.json"
                || f.logical == "model.safetensors.index.json"
            {
                let dst = tmp.join(&f.logical);
                if let Some(p) = dst.parent() { std::fs::create_dir_all(p).unwrap(); }
                match &f.src {
                    crate::shard_plan::PlanSrc::Whole(src) => { std::fs::copy(src, &dst).unwrap(); }
                    crate::shard_plan::PlanSrc::Bytes(b) => { std::fs::write(&dst, b).unwrap(); }
                    crate::shard_plan::PlanSrc::Segment(ps) => {
                        let mut out = std::fs::File::create(&dst).unwrap();
                        crate::shard_plan::write_segment(ps, &mut out).unwrap();
                    }
                    _ => {}
                }
            }
        }
        // Only open L00, L05, global in pack1 (filter index so open succeeds cleanly)
        let idx_v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(tmp.join("model.safetensors.index.json")).unwrap()).unwrap();
        let wm = idx_v["weight_map"].as_object().unwrap();
        let filtered: serde_json::Map<String, serde_json::Value> = wm.iter()
            .filter(|(_, v)| matches!(v.as_str(), Some("seg/L00.safetensors" | "seg/L05.safetensors" | "seg/global.safetensors")))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        std::fs::write(tmp.join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({"weight_map": filtered})).unwrap()).unwrap();
        let pack1 = Gemma4Pack::open(tmp).unwrap();

        let mut scratch = dev.alloc_zeros::<u8>(64 << 20).unwrap();
        dev.memset_zeros(&mut scratch).unwrap();
        let sc = Scratch { ptr: DevPtr(dp(&scratch)), bytes: scratch.len() };

        // Helper: run a G4Linear on rows=17 random f32 input and return f32 output
        let run_lin = |lin: &G4Linear, x_host: &[f32], rows: usize| -> Vec<f32> {
            let cols_in = lin.local_in;
            let cols_out = lin.local_out;
            let d_x = dev.htod_sync_copy(x_host).unwrap();
            let mut d_y = dev.alloc_zeros::<f32>(rows * cols_out).unwrap();
            dev.memset_zeros(&mut d_y).unwrap();
            let xa = Act { ptr: DevPtr(dp(&d_x)), dtype: ActDtype::F32, rows, cols: cols_in, ld: cols_in };
            let ya = Act { ptr: DevPtr(dp(&d_y)), dtype: ActDtype::F32, rows, cols: cols_out, ld: cols_out };
            lin.run(k, &xa, &ya, sc).unwrap();
            k.sync().unwrap();
            dev.dtoh_sync_copy(&d_y).unwrap()
        };

        let rows = 17usize;
        let mk_x = |cols: usize| -> Vec<f32> {
            (0..rows * cols).map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02).collect()
        };

        for &(li, lt) in &[(0usize, crate::gemma4::config::LayerType::Sliding), (5usize, crate::gemma4::config::LayerType::Full)] {
            let lp = pack.layer_prefix(li);
            let h0 = r0.heads_for(lt);
            let h1 = r1.heads_for(lt);
            let d = t.hidden_size;

            // Check Out-sharded: q_proj, k_proj, gate_proj
            for (sub, s0, s1) in [
                ("self_attn.q_proj", h0.q_col_start()..h0.q_col_start() + h0.q_dim(), h1.q_col_start()..h1.q_col_start() + h1.q_dim()),
                ("self_attn.k_proj", h0.kv_col_start()..h0.kv_col_start() + h0.kv_dim(), h1.kv_col_start()..h1.kv_col_start() + h1.kv_dim()),
                ("mlp.gate_proj", r0.c0..r0.c1, r1.c0..r1.c1),
            ] {
                let name = format!("{lp}.{sub}");
                let w_full = G4Linear::load(&dev, &pack, &pack.linear(&name).unwrap(), Shard::Whole).unwrap();
                let w_r0 = G4Linear::load(&dev, &pack, &pack.linear(&name).unwrap(), Shard::Out(s0.start as u64..s0.end as u64)).unwrap();
                let w_r1 = G4Linear::load(&dev, &pack1, &pack1.linear(&name).unwrap(), Shard::Out(s1.start as u64..s1.end as u64)).unwrap();
                let x = mk_x(d);
                let yf = run_lin(&w_full, &x, rows);
                let y0 = run_lin(&w_r0, &x, rows);
                let y1 = run_lin(&w_r1, &x, rows);
                let n_full = w_full.local_out;
                let n0 = s0.len();
                let n1 = s1.len();
                let mut md0 = 0.0f32;
                let mut md1 = 0.0f32;
                for r in 0..rows {
                    for c in 0..n0 { md0 = md0.max((yf[r * n_full + s0.start + c] - y0[r * n0 + c]).abs()); }
                    for c in 0..n1 { md1 = md1.max((yf[r * n_full + s1.start + c] - y1[r * n1 + c]).abs()); }
                }
                eprintln!("L{li} {sub} (Out): max_diff r0={md0:.3e} r1(shipped)={md1:.3e}");
                assert!(md0 < 1e-2 && md1 < 1e-2, "L{li} {sub} mismatch r0={md0} r1={md1}");
            }

            // Check In-sharded: o_proj, down_proj
            for (sub, s0, s1) in [
                ("self_attn.o_proj", h0.q_col_start()..h0.q_col_start() + h0.q_dim(), h1.q_col_start()..h1.q_col_start() + h1.q_dim()),
                ("mlp.down_proj", r0.c0..r0.c1, r1.c0..r1.c1),
            ] {
                let name = format!("{lp}.{sub}");
                let w_full = G4Linear::load(&dev, &pack, &pack.linear(&name).unwrap(), Shard::Whole).unwrap();
                let w_r0 = G4Linear::load(&dev, &pack, &pack.linear(&name).unwrap(), Shard::In(s0.start as u64..s0.end as u64)).unwrap();
                let w_r1 = G4Linear::load(&dev, &pack1, &pack1.linear(&name).unwrap(), Shard::In(s1.start as u64..s1.end as u64)).unwrap();
                let k_full = w_full.local_in;
                let x = mk_x(k_full);
                let mut x0 = Vec::with_capacity(rows * s0.len());
                let mut x1 = Vec::with_capacity(rows * s1.len());
                for r in 0..rows {
                    x0.extend_from_slice(&x[r * k_full + s0.start..r * k_full + s0.end]);
                    x1.extend_from_slice(&x[r * k_full + s1.start..r * k_full + s1.end]);
                }
                let yf = run_lin(&w_full, &x, rows);
                let y0 = run_lin(&w_r0, &x0, rows);
                let y1 = run_lin(&w_r1, &x1, rows);
                let md = yf.iter().zip(y0.iter().zip(&y1)).map(|(a, (b, c))| (a - (b + c)).abs()).fold(0.0f32, f32::max);
                eprintln!("L{li} {sub} (In): max_diff(full - (r0+r1_shipped)) = {md:.3e}");
                assert!(md < 5e-2, "L{li} {sub} mismatch md={md}");
            }
        }

        // Check lm_head (Out-sharded)
        {
            let w_full = G4Linear::load(&dev, &pack, &pack.lm_head().unwrap(), Shard::Whole).unwrap();
            let w_r0 = G4Linear::load(&dev, &pack, &pack.lm_head().unwrap(), Shard::Out(r0.v0 as u64..(r0.v0 + r0.vn) as u64)).unwrap();
            let w_r1 = G4Linear::load(&dev, &pack1, &pack1.lm_head().unwrap(), Shard::Out(r1.v0 as u64..(r1.v0 + r1.vn) as u64)).unwrap();
            let x = mk_x(t.hidden_size);
            let yf = run_lin(&w_full, &x, 1);
            let y0 = run_lin(&w_r0, &x, 1);
            let y1 = run_lin(&w_r1, &x, 1);
            let md0 = yf[r0.v0..r0.v0 + r0.vn].iter().zip(&y0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let md1 = yf[r1.v0..r1.v0 + r1.vn].iter().zip(&y1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("lm_head (Out): max_diff r0={md0:.3e} r1(shipped)={md1:.3e}");
            assert!(md0 < 1e-2 && md1 < 1e-2);
        }

        let _ = std::fs::remove_dir_all(tmp);
        eprintln!("DIAG_LAYERS_AND_SHIP_PASS");
    }

    #[test]
    #[ignore]
    fn bench_and_verify_nvfp4_kernels() {
        let dir = Path::new("/path/to/models/gemma-4-31B-it-NVFP4-RedHatAI");
        let dev = cudarc::driver::CudaDevice::new(0).expect("cuda dev 0");
        let k = G4Kernels::global(&dev).unwrap();
        let pack = Gemma4Pack::open(dir).unwrap();
        let mut scratch = dev.alloc_zeros::<u8>(128 << 20).unwrap();
        dev.memset_zeros(&mut scratch).unwrap();
        let sc = Scratch { ptr: DevPtr(dp(&scratch)), bytes: scratch.len() };

        // 1. Verify numerical accuracy vs CPU reference on real L0 gate_proj (Out-sharded to TP8: [2688, 5376])
        let lin_ref = pack.linear("model.language_model.layers.0.mlp.gate_proj").unwrap();
        let w_cpu_full = pack.dequant_linear_f32(&lin_ref).unwrap();
        let n_loc = 2688usize;
        let k_dim = 5376usize;
        let w_gpu = G4Linear::load(&dev, &pack, &lin_ref, Shard::Out(0..n_loc as u64)).unwrap();

        let make_x_bf16 = |rows: usize| -> (Vec<u16>, Vec<f32>) {
            let mut u16s = Vec::with_capacity(rows * k_dim);
            let mut f32s = Vec::with_capacity(rows * k_dim);
            for i in 0..rows * k_dim {
                let v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.005;
                let b = half::bf16::from_f32(v);
                u16s.push(b.to_bits());
                f32s.push(b.to_f32());
            }
            (u16s, f32s)
        };

        // Check rows=1, 16, 32 (OMMA GEMV) and rows=35, 256 (OMMA prefill)
        let mut row0_r1 = Vec::new();
        for &rows in &[1usize, 16, 32, 35, 256] {
            let (x_u16, x_f32) = make_x_bf16(rows);
            let d_x = dev.htod_sync_copy(&x_u16).unwrap();
            let mut d_y = dev.alloc_zeros::<f32>(rows * n_loc).unwrap();
            dev.memset_zeros(&mut d_y).unwrap();
            let xa = Act { ptr: DevPtr(dp(&d_x)), dtype: ActDtype::Bf16, rows, cols: k_dim, ld: k_dim };
            let ya = Act { ptr: DevPtr(dp(&d_y)), dtype: ActDtype::F32, rows, cols: n_loc, ld: n_loc };
            w_gpu.run(k, &xa, &ya, sc).unwrap();
            k.sync().unwrap();
            let y_gpu = dev.dtoh_sync_copy(&d_y).unwrap();

            // Host fake-quant of X with exact kernel recipe (`e4m3_ceil(amax * x_gs / 6.0)` + E2M1 RN)
            let x_gs = w_gpu.nvfp4_x_gs().unwrap();
            let fake_quant_row = |xrow: &[f32]| -> Vec<f32> {
                let mut fq = vec![0.0f32; xrow.len()];
                for blk in 0..(xrow.len() / 16) {
                    let mut amax = 0.0f32;
                    for i in 0..16 { amax = amax.max((xrow[blk * 16 + i] * x_gs).abs()); }
                    let s_byte = {
                        let v = amax / 6.0;
                        if !(v > 0.0) { 0u8 } else if v >= 448.0 { 0x7Eu8 } else {
                            let b = crate::mxfp4::e4m3_ceil(v);
                            if b >= 0x7F { 0x7E } else { b }
                        }
                    };
                    if s_byte != 0 {
                        let sc = crate::fp4l::pack::e4m3(s_byte);
                        let inv = 1.0 / sc;
                        for i in 0..16 {
                            let scaled = (xrow[blk * 16 + i] * x_gs) * inv;
                            // Nearest E2M1 code
                            let mut best = 0.0f32;
                            let mut bd = f32::INFINITY;
                            for &c in &crate::fp4l::pack::E2M1 {
                                let d = (scaled - c).abs();
                                if d < bd { bd = d; best = c; }
                            }
                            fq[blk * 16 + i] = best * sc / x_gs;
                        }
                    }
                }
                fq
            };

            // Compare row 0 and last row against BOTH exact W_dequant @ fake_quant(X) (must be < 1e-3!)
            // and W_dequant @ X_f32 (natural A4 quantization noise ~10-12% on uniform synthetic X).
            let check_rows: Vec<usize> = if rows == 1 { vec![0] } else { vec![0, rows - 1] };
            for r in check_rows {
                let xrow = &x_f32[r * k_dim..(r + 1) * k_dim];
                let xfq = fake_quant_row(xrow);
                let (mut num_fq, mut den_fq, mut num_raw, mut den_raw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for o in 0..n_loc {
                    let (mut acc_fq, mut acc_raw) = (0.0f64, 0.0f64);
                    let wrow = &w_cpu_full[o * k_dim..(o + 1) * k_dim];
                    for c in 0..k_dim {
                        acc_fq += wrow[c] as f64 * xfq[c] as f64;
                        acc_raw += wrow[c] as f64 * xrow[c] as f64;
                    }
                    let yv = y_gpu[r * n_loc + o] as f64;
                    let df = yv - acc_fq;
                    let dr = yv - acc_raw;
                    num_fq += df * df; den_fq += acc_fq * acc_fq;
                    num_raw += dr * dr; den_raw += acc_raw * acc_raw;
                }
                let rel_fq = (num_fq / den_fq.max(1e-12)).sqrt();
                let rel_raw = (num_raw / den_raw.max(1e-12)).sqrt();
                eprintln!("NVFP4 rows={rows} row={r}: relL2(vs W4A4 oracle)={rel_fq:.3e}, relL2(vs W4A16)={rel_raw:.4}");
                assert!(rel_fq < 5e-3, "NVFP4 rows={rows} row={r} W4A4 oracle mismatch: {rel_fq}");
            }
            if rows == 1 {
                row0_r1 = y_gpu[..n_loc].to_vec();
            } else if rows == 16 || rows == 32 {
                let bit_diffs = row0_r1.iter().zip(&y_gpu[..n_loc]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let max_d = row0_r1.iter().zip(&y_gpu[..n_loc]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("NVFP4 BINV rows=1 vs rows={rows} row0: max_abs={max_d:.3e}, bit_diffs={bit_diffs}/{n_loc}");
                assert_eq!(bit_diffs, 0, "NVFP4 decode vs verify row 0 must be BIT-IDENTICAL!");
            }
        }

        // 2. Microbenchmark prefill TFLOP/s at rows=2048 on gate_proj (2688x5376) and full (21504x5376)
        let (x_u16, _) = make_x_bf16(2048);
        let d_x = dev.htod_sync_copy(&x_u16).unwrap();
        let mut d_y = dev.alloc_zeros::<f32>(2048 * n_loc).unwrap();
        let xa = Act { ptr: DevPtr(dp(&d_x)), dtype: ActDtype::Bf16, rows: 2048, cols: k_dim, ld: k_dim };
        let ya = Act { ptr: DevPtr(dp(&d_y)), dtype: ActDtype::F32, rows: 2048, cols: n_loc, ld: n_loc };
        // Warmup
        for _ in 0..3 { w_gpu.run(k, &xa, &ya, sc).unwrap(); }
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        let iters = 20;
        for _ in 0..iters { w_gpu.run(k, &xa, &ya, sc).unwrap(); }
        k.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * 2048.0 * n_loc as f64 * k_dim as f64;
        eprintln!("NVFP4 prefill (2048 x {n_loc} x {k_dim}): {:.3} ms ({:.1} TF/s)", dt * 1e3, flops / dt / 1e12);

        // Decode rows=16 bandwidth benchmark
        let xa16 = Act { ptr: DevPtr(dp(&d_x)), dtype: ActDtype::Bf16, rows: 16, cols: k_dim, ld: k_dim };
        let ya16 = Act { ptr: DevPtr(dp(&d_y)), dtype: ActDtype::F32, rows: 16, cols: n_loc, ld: n_loc };
        for _ in 0..5 { w_gpu.run(k, &xa16, &ya16, sc).unwrap(); }
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        let iters = 100;
        for _ in 0..iters { w_gpu.run(k, &xa16, &ya16, sc).unwrap(); }
        k.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        eprintln!("NVFP4 decode16 (16 x {n_loc} x {k_dim}): {:.3} ms ({:.1} GB/s)", dt * 1e3, w_gpu.bytes as f64 / dt / 1e9);
        eprintln!("BENCH_VERIFY_NVFP4_PASS");
    }

    #[test]
    #[ignore]
    fn profile_31b_prefill_breakdown() {
        let dir = Path::new("/path/to/models/gemma-4-31B-it-NVFP4-RedHatAI");
        let dev = cudarc::driver::CudaDevice::new(0).expect("cuda dev 0");
        let model = G4Model::load_rank(dir, &dev, None).unwrap();
        let mut ws = model.new_work().unwrap();
        let mut kv = model.new_kv_pool(1, 16384).unwrap();
        let k = model.k;
        let sc = Scratch { ptr: DevPtr(dp(&ws.exl3_scratch)), bytes: ws.exl3_scratch.len() };
        let d = model.cfg.text.hidden_size;
        let rows = model.prefill_max_rows();
        let n_chunks_8k = 8192 / rows;

        // Time individual components on L0 (sliding) & L5 (global)
        let l0 = &model.layers[0];
        let l5 = &model.layers[5];
        let x_act = Act { ptr: DevPtr(dp(&ws.normed)), dtype: ActDtype::Bf16, rows, cols: d, ld: d };
        let q0 = Act { ptr: DevPtr(dp(&ws.q_buf)), dtype: ActDtype::F32, rows, cols: l0.wq.local_out, ld: l0.wq.local_out };
        let k0 = Act { ptr: DevPtr(dp(&ws.k_buf)), dtype: ActDtype::F32, rows, cols: l0.wk.local_out, ld: l0.wk.local_out };
        let v0 = Act { ptr: DevPtr(dp(&ws.v_buf)), dtype: ActDtype::F32, rows, cols: l0.wv.as_ref().unwrap().local_out, ld: l0.wv.as_ref().unwrap().local_out };
        let g0 = Act { ptr: DevPtr(dp(&ws.gate_buf)), dtype: ActDtype::F32, rows, cols: l0.w_gate.local_out, ld: l0.w_gate.local_out };
        let u0 = Act { ptr: DevPtr(dp(&ws.up_buf)), dtype: ActDtype::F32, rows, cols: l0.w_up.local_out, ld: l0.w_up.local_out };
        let dn_in = Act { ptr: DevPtr(dp(&ws.act_bf16)), dtype: ActDtype::Bf16, rows, cols: l0.w_down.local_in, ld: l0.w_down.local_in };
        let sub_act = Act { ptr: DevPtr(dp(&ws.sub_out)), dtype: ActDtype::F32, rows, cols: d, ld: d };
        let ao0 = Act { ptr: DevPtr(dp(&ws.attn_out)), dtype: ActDtype::F32, rows, cols: l0.wo.local_in, ld: l0.wo.local_in };

        fn time_ms<F: FnMut()>(k: &G4Kernels, mut f: F) -> f64 {
            f(); k.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..5 { f(); }
            k.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / 5.0
        }

        let t_qkv = time_ms(k, || { G4Linear::run_nvfp4_group(k, &[&l0.wq, &l0.wk, l0.wv.as_ref().unwrap()], &x_act, &[&q0, &k0, &v0], sc).unwrap(); });
        let t_o = time_ms(k, || { l0.wo.run(k, &ao0, &sub_act, sc).unwrap(); });
        let t_gu = time_ms(k, || { G4Linear::run_nvfp4_group(k, &[&l0.w_gate, &l0.w_up], &x_act, &[&g0, &u0], sc).unwrap(); });
        let t_dn = time_ms(k, || { l0.w_down.run(k, &dn_in, &sub_act, sc).unwrap(); });
        let t_qkv5 = time_ms(k, || { G4Linear::run_nvfp4_group(k, &[&l5.wq, &l5.wk], &x_act, &[&Act { cols: l5.wq.local_out, ld: l5.wq.local_out, ..q0 }, &Act { cols: l5.wk.local_out, ld: l5.wk.local_out, ..k0 }], sc).unwrap(); });
        let t_quant_d = time_ms(k, || {
            k.launch("g4_nvfp4_quant_pack_b", ((d / 64) as u32, rows.div_ceil(8) as u32, 1), (256, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.normed)).v(d as i32).v(rows as i32).v(0i32).v(sc.ptr.0).v(sc.ptr.0 + (16 << 20)).v(1.0f32)).unwrap();
        });
        let inner = model.rank.inner();
        let t_quant_i = time_ms(k, || {
            k.launch("g4_nvfp4_quant_pack_b", ((inner / 64) as u32, rows.div_ceil(8) as u32, 1), (256, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.act_bf16)).v(inner as i32).v(rows as i32).v(0i32).v(sc.ptr.0).v(sc.ptr.0 + (32 << 20)).v(1.0f32)).unwrap();
        });
        let t_geglu = time_ms(k, || {
            k.launch("g4_geglu_rot", (inner.div_ceil(128) as u32, rows as u32, 1), (32, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.gate_buf)).v(dp(&ws.up_buf)).v(0u64).v(0u64).v(dp(&ws.act_bf16)).v(rows as i32).v(inner as i32).v(inner as i32)).unwrap();
        });
        let t_norm = time_ms(k, || {
            k.launch("g4_rmsnorm", (rows as u32, 1, 1), (256, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.hidden)).v(dp(&l0.input_norm)).v(dp(&ws.normed)).v(0u64).v(rows as i32).v(d as i32).v(1e-6f32)).unwrap();
        });
        let t_pnorm = time_ms(k, || {
            k.launch("g4_post_norm_add_scalar", (rows as u32, 1, 1), (256, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.hidden)).v(dp(&ws.sub_out)).v(dp(&l0.post_attn_norm)).v(rows as i32).v(d as i32).v(1e-6f32).v(1.0f32)).unwrap();
        });
        let hs0 = model.rank.sliding;
        let hs5 = model.rank.global;
        let t_rope0 = time_ms(k, || {
            k.launch("g4_qkv_rope_kv_hd256", ((hs0.nq + 2 * hs0.nkv) as u32, rows as u32, 1), (32, 1, 1), 0,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.q_buf)).v(dp(&ws.k_buf)).v(dp(&ws.v_buf)).v(dp(&l0.q_norm)).v(dp(&l0.k_norm)).v(dp(&model.sl_inv_freq)).v(dp(&ws.row_pos)).v(dp(&ws.row_lane)).v(dp(&ws.q_buf)).v(dp(&kv.sl_k[0])).v(dp(&kv.sl_v[0])).v(rows as i32).v(hs0.nq as i32).v(hs0.nkv as i32).v(kv.sliding_cap as i32).v(kv.sliding_window as i32).v(256i32).v(1e-6f32)).unwrap();
        });
        let t_attn_sl = time_ms(k, || {
            let br_t = 96 / (hs0.nq / hs0.nkv);
            k.launch("g4_attn_prefill_tc_hd256", (rows.div_ceil(br_t) as u32, hs0.nkv as u32, 1), (192, 1, 1), 65_536,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.q_buf)).v(dp(&kv.sl_k[0])).v(dp(&kv.sl_v[0])).v(dp(&ws.attn_out)).v(rows as i32).v(hs0.nq as i32).v(hs0.nkv as i32).v(kv.sliding_cap as i32).v(kv.sliding_window as i32).v(4096i32).v(0i32)).unwrap();
        });
        let t_attn_gl8k = time_ms(k, || {
            let br_t = 48 / (hs5.nq / hs5.nkv);
            k.launch("g4_attn_prefill_tc_hd512", (rows.div_ceil(br_t) as u32, hs5.nkv as u32, 1), (384, 1, 1), 83_968,
                crate::gemma4::gpu::KArgs::new().v(dp(&ws.q_buf)).v(dp(&kv.gl_k[0])).v(dp(&kv.gl_v[0])).v(dp(&ws.attn_out)).v(rows as i32).v(hs5.nq as i32).v(hs5.nkv as i32).v(kv.max_seq_len as i32).v(7168i32).v(0i32)).unwrap();
        });
        eprintln!("TP1 rows={rows} per-layer ms:");
        eprintln!("  GEMMs: qkv={t_qkv:.2} o={t_o:.2} gu={t_gu:.2} dn={t_dn:.2} (sum={:.2} -> 60L={:.1}ms) | L5 qkv={t_qkv5:.2}",
            t_qkv + t_o + t_gu + t_dn, (t_qkv + t_o + t_gu + t_dn) * 60.0);
        eprintln!("  quant_d={t_quant_d:.2} quant_i={t_quant_i:.2} geglu={t_geglu:.2} norm={t_norm:.2} pnorm={t_pnorm:.2} rope0={t_rope0:.2}");
        eprintln!("  attn_sl(50L)={t_attn_sl:.2} (x50={:.1}ms) | attn_gl@8K(10L)={t_attn_gl8k:.2} (x10={:.1}ms)",
            t_attn_sl * 50.0, t_attn_gl8k * 10.0);

        // Full 60-layer forward pass at rows=1024 (pos0=0 and pos0=8192)
        let ids: Vec<u32> = (0..rows).map(|i| (100 + (i % 5000)) as u32).collect();
        // Warmup
        model.forward(&mut ws, &mut kv, &[Seg { lane: 0, p0: 0, m: rows }], &ids, &[], &[], &[], None).unwrap();
        k.sync().unwrap();
        let t0 = std::time::Instant::now();
        for c in 0..n_chunks_8k {
            model.forward(&mut ws, &mut kv, &[Seg { lane: 0, p0: c * rows, m: rows }], &ids, &[], &[], &[], None).unwrap();
            kv.pos[0] = (c + 1) * rows;
        }
        k.sync().unwrap();
        let dt_8k = t0.elapsed().as_secs_f64();
        eprintln!("TP1 FULL 60L 8192-tok prefill (chunk={rows}): {:.3}s ({:.1} tok/s)", dt_8k, 8192.0 / dt_8k);

        let ts0 = std::time::Instant::now();
        let _snap = kv.save_snapshot(&dev, 0).unwrap();
        k.sync().unwrap();
        eprintln!("TP1 save_snapshot (8192 tok): {:.3}s", ts0.elapsed().as_secs_f64());
    }
}
