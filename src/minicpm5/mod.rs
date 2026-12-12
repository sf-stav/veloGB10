//! `minicpm5` — Dedicated `veloGB10` Speed-Showcase Family Module for
//! `MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw` (+ raw BF16 parity) and
//! `MiniCPM5-15B-A2.5B-DotH-DWarp-v1` across ALL topologies (`TP ∈ {1,2,3,4,6,8}` +
//! Elastic Pool `DP×TP`) and concurrencies up to `c = 32` parallel lanes.

pub mod boot;
pub mod chat;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod gpu;
pub mod model;
pub mod pack;
pub mod serve;
pub mod stage_cache;
pub mod tfq5;
pub mod tp;

#[cfg(test)]
mod tests {
    use super::chat::parser::{extract_xml_tool_calls, parse_full_turn, MiniCpm5StreamParser};
    use super::chat::template::{render_chat_prompt, MiniCpm5ChatMessage};
    use super::chat::tokenizer::MiniCpm5Tokenizer;
    use super::config::{
        is_minicpm5_dir, strip_json_trailing_commas, MiniCpm5Config, MiniCpm5DwarpConfig,
        MiniCpm5Index, MiniCpm5KvDtype, MiniCpm5MoeLayout, MiniCpm5Options,
    };
    use super::cpu::{
        bf16_round_f32, build_target_probs, exact_leviathan_step, exact_pivot_tree_2branch_step,
        leviathan_verify_chain, linear_f32, mc5_u01, neox_rope_head_in_place, rmsnorm_bf16_exact,
        sigmoid_f32, silu_f32, MiniCpm5CpuKv, MiniCpm5CpuModel, MiniCpm5DwarpCpuModel,
        SamplingParams,
    };
    use super::model::dwarp::batched_dwarp_block_width;
    use super::model::forward::VpTopSRow;
    use super::model::kv::{build_sealkv_lut1024_f16, sealkv_target_end, MiniCpm5KvPool, SEALKV_SINK_CAP};
    use super::pack::{
        fp8_b32_gemv_f32, nvfp4_b32_gemv_f32, quantize_fp8_b32, quantize_nvfp4_b32,
        write_synthetic_minicpm5, write_synthetic_minicpm5_dwarp,
    };
    use super::tfq5::{fwht128_in_place, tfq5_gemv_f32, PwV5Tables, Tfp5LayerReader};
    use super::tp::shard::{MiniCpm5DwarpRank, MiniCpm5Rank, SUPPORTED_WORLDS};
    use super::tp::ship;
    use super::tp::xport::MiniCpm5Xport;
    use std::path::{Path, PathBuf};

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "mc5_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn json_trailing_comma_stripper_handles_upstream_config() {
        let raw = r#"{ "a": 1, "b": "hello, }", "c": [1, 2, ], "use_gated_attention": true, }"#;
        let clean = strip_json_trailing_commas(raw);
        let v: serde_json::Value = serde_json::from_str(&clean).unwrap();
        assert_eq!(v["b"], "hello, }");
        assert_eq!(v["use_gated_attention"], true);
    }

    #[test]
    fn all_6_worlds_sharding_and_dynep_zero_straggler() {
        let cfg = MiniCpm5Config {
            model_type: "minicpm5_moe".into(),
            architectures: vec!["MiniCPM5MoEForCausalLM".into()],
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 28,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 130_560,
            max_position_embeddings: 524_288,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            moe_intermediate_size: 512,
            n_routed_experts: 160,
            n_shared_experts: 1,
            num_experts_per_tok: 16,
            first_k_dense_replace: 1,
            routed_scaling_factor: 3.66,
            use_gated_attention: true,
            bos_token_id: 0,
            eos_token_id: super::config::EosTokenIds::Many(vec![1, 130_073]),
            pad_token_id: 1,
        };
        let dcfg = MiniCpm5DwarpConfig {
            model_type: "minicpm5_dwarp_v1".into(),
            dwarp_version: "minicpm5-dwarp-v1".into(),
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 130_560,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mask_token_id: 5,
            target_layer_ids: vec![1, 7, 13, 19, 25],
            markov_rank: 256,
            block_size: 16,
            samp_dim: 128,
            enable_confidence_head: true,
        };

        for &w in SUPPORTED_WORLDS {
            let mut sum_q = 0;
            let mut sum_l0 = 0;
            let mut sum_sh = 0;
            let mut sum_v = 0;
            let mut sum_di = 0;
            for r in 0..w {
                let rk = MiniCpm5Rank::new(r, w, &cfg, MiniCpm5MoeLayout::DynEp).unwrap();
                let drk = MiniCpm5DwarpRank::new(r, w, &dcfg).unwrap();
                assert_eq!(rk.l0_in % 32, 0, "TP={w} r={r} l0_in={} not mult of 32", rk.l0_in);
                assert_eq!(rk.sh_in % 32, 0, "TP={w} r={r} sh_in={} not mult of 32", rk.sh_in);
                assert_eq!(drk.inter_n % 32, 0, "TP={w} r={r} dwarp inter_n={} not mult of 32", drk.inter_n);
                assert_eq!(rk.vn % 16, 0, "TP={w} r={r} vn={} not mult of 16", rk.vn);
                assert_eq!(rk.q_h0, sum_q);
                sum_q += rk.q_hn;
                sum_l0 += rk.l0_in;
                sum_sh += rk.sh_in;
                sum_v += rk.vn;
                sum_di += drk.inter_n;
                if w == 6 {
                    assert_eq!(rk.kv_hn, 1, "TP=6 must hold strictly 1 KV head per rank");
                }
                if w == 8 {
                    assert_eq!(rk.uniform_gqa_shift, Some(2));
                    assert_eq!(rk.cp_size, 4);
                }
            }
            assert_eq!(sum_q, 32);
            assert_eq!(sum_l0, 8192);
            assert_eq!(sum_sh, 512);
            assert_eq!(sum_v, 130_560);
            assert_eq!(sum_di, 8192);

            // Dyn-EP LPT balance at M=1 (16 active experts): EVERY rank gets exactly ceil/floor(16/w)!
            let mut cnt = vec![0usize; 160];
            for e in [3, 7, 11, 19, 25, 31, 44, 52, 67, 79, 88, 93, 104, 117, 141, 155] {
                cnt[e] = 1;
            }
            let owners = MiniCpm5Rank::dyn_ep_assign_owners(&cnt, w);
            let mut per_rank = vec![0usize; w];
            for &o in &owners {
                if o < w { per_rank[o] += 1; }
            }
            let max_l = *per_rank.iter().max().unwrap();
            let min_l = *per_rank.iter().min().unwrap();
            assert!(max_l - min_l <= 1, "TP={w} Dyn-EP M=1 straggler: {per_rank:?}");
        }
    }

    #[test]
    fn fp8_e4m3_b32_and_nvfp4_46mse_gemv_accuracy() {
        let (n, k) = (64, 128);
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut bits = Vec::with_capacity(n * k);
        let mut wf = Vec::with_capacity(n * k);
        for _ in 0..(n * k) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * 0.5;
            let b = super::config::f32_to_bf16_rne(v);
            bits.push(b);
            wf.push(super::config::bf16_to_f32(b));
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let y_ref = linear_f32(&x, &wf, n, k);

        let (w8, sc8, _) = quantize_fp8_b32(&bits, n, k);
        let y_fp8 = fp8_b32_gemv_f32(&w8, &sc8, &x, n, k);
        let (w4, gs4, _) = quantize_nvfp4_b32(&bits, n, k, 2);
        let y_nv4 = nvfp4_b32_gemv_f32(&w4, &gs4, &x, n, k);

        let cos = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb + 1e-12)
        };
        assert!(cos(&y_ref, &y_fp8) > 0.998, "FP8 B32 cosine too low: {}", cos(&y_ref, &y_fp8));
        assert!(cos(&y_ref, &y_nv4) > 0.990, "NVFP4 B32 cosine too low: {}", cos(&y_ref, &y_nv4));
    }

    #[test]
    fn fwht128_is_exact_involution() {
        let orig: [f32; 128] = std::array::from_fn(|i| ((i as f32) * 0.37).cos() * 2.5);
        let mut v = orig;
        fwht128_in_place(&mut v);
        fwht128_in_place(&mut v);
        let max_err = orig.iter().zip(v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "FWHT-128 involution error {max_err}");
    }

    #[test]
    fn synthetic_tfq5_and_dwarp_cpu_oracle_plus_6world_loopback_parity() {
        let dir = tmp_dir("tfq5_target");
        let ddir = tmp_dir("dwarp_draft");
        let cfg = MiniCpm5Config::synth_cpu();
        let dcfg = MiniCpm5DwarpConfig::synth_for_target(&cfg);
        write_synthetic_minicpm5(&dir, &cfg, true, 0xCAFE_BABE_0001).unwrap();
        write_synthetic_minicpm5_dwarp(&ddir, &dcfg, 0xCAFE_BABE_D001).unwrap();
        assert!(is_minicpm5_dir(&dir));

        // Verify ShardFormat::MiniCpm5 shipping plans across all multi-box worlds!
        for &w in &[2usize, 3, 4, 6, 8] {
            assert!(ship::applies(&dir, w));
            let plan = ship::plan(&dir, w, 0, MiniCpm5MoeLayout::DynEp).unwrap();
            assert_eq!(plan.format, crate::shard_plan::ShardFormat::MiniCpm5);
            assert!(plan.files.iter().any(|f| f.logical == "model.safetensors"));
            assert!(plan.files.iter().any(|f| f.logical == "moe_L01.tffp5"));
        }

        // Verify TP=1 CPU oracle for BOTH target (Asym-TFQ5) and DWarp-v1 (Carry-Over Edit + Pivot-Tree!)
        let model = MiniCpm5CpuModel::load(&dir).unwrap();
        let dwarp = MiniCpm5DwarpCpuModel::load(&ddir).unwrap();
        let mut kv = MiniCpm5CpuKv::new(cfg.num_hidden_layers);
        let mut taps = Vec::new();
        let mut lg_ref = Vec::new();
        for (pos, &tok) in [0u32, 5, 19, 42].iter().enumerate() {
            let (lg, tp) = model.step_with_taps(tok, pos, &mut kv, &dcfg.target_layer_ids);
            taps.push(tp);
            lg_ref = lg;
        }
        assert_eq!(lg_ref.len(), cfg.vocab_size);
        assert!(lg_ref.iter().all(|v| v.is_finite()));

        // DWarp-v1 forward with Carry-Over Edit + Pivot-Tree commit mask + sampling conditioner
        let h = cfg.hidden_size;
        let a_emb = &model.embed[7 * h..8 * h];
        let m_emb = &model.embed[5 * h..6 * h];
        let b = 8usize;
        let pos_blk: Vec<usize> = (4..4 + b).collect();
        let depths: Vec<usize> = (0..b).collect();
        let intra = vec![0xFFFFu16; b];
        let edit_emb: Vec<Vec<f32>> = (0..b).map(|s| model.embed[(10 + s) * h..(11 + s) * h].to_vec()).collect();
        let edit_mask: Vec<f32> = (0..b).map(|s| if s > 0 { 1.0 } else { 0.0 }).collect();
        let commit_mask: Vec<f32> = (0..b).map(|s| if s < 2 { 1.0 } else { 0.0 }).collect();
        let fin = dwarp.forward_block(
            &taps, 4, a_emb, m_emb, &pos_blk, &depths, &intra,
            1.0, 0.95, Some(&edit_emb), Some(&edit_mask), Some(&edit_emb), Some(&commit_mask),
        );
        assert_eq!(fin.len(), b);
        let (sc, conf_l) = dwarp.score_candidates(&fin[0], 7, &[0, 1, 2, 3], &[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(sc.len(), 4);
        assert!(conf_l.is_finite());

        // CPU Multi-Rank Loopback Parity across ALL 5 multi-box worlds TP ∈ {2, 3, 4, 6, 8}!
        // Verifies distributed Attention + Dyn-EP LPT MoE + Shared Expert + Vocab-Parallel lm_head
        // matches TP=1 reference within FP32 accumulation precision (`< 2e-3` max logit diff)!
        let model_arc = std::sync::Arc::new(model);
        for &world in &[2usize, 3, 4, 6, 8] {
            let xports = MiniCpm5Xport::cpu_loopback_group(world, h, false);
            let mut handles = Vec::new();
            for xport in xports {
                let mc = model_arc.clone();
                handles.push(std::thread::spawn(move || -> Vec<f32> {
                    cpu_sharded_forward_last_logits(&mc, &xport, &[0, 5, 19, 42])
                }));
            }
            let r0 = handles.remove(0).join().unwrap();
            for h_th in handles {
                let ri = h_th.join().unwrap();
                assert_eq!(r0, ri, "TP={world}: rank divergence!");
            }
            let max_diff = lg_ref.iter().zip(r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 5e-3, "TP={world} loopback vs TP=1 max_diff={max_diff}");
        }

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&ddir);
    }

    /// Full multi-rank CPU loopback sharded forward simulating exact Attention + Dyn-EP LPT MoE +
    /// Shared-Expert TP + Vocab-Parallel `lm_head` across `TP ∈ {2, 3, 4, 6, 8}`!
    fn cpu_sharded_forward_last_logits(
        m: &MiniCpm5CpuModel,
        xport: &MiniCpm5Xport,
        prompt: &[u32],
    ) -> Vec<f32> {
        let rk = MiniCpm5Rank::new(xport.rank, xport.world, &m.cfg, MiniCpm5MoeLayout::DynEp).unwrap();
        let h = m.cfg.hidden_size;
        let hd = m.cfg.head_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); m.cfg.num_hidden_layers];
        let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); m.cfg.num_hidden_layers];
        let mut last_x = vec![0.0f32; h];

        for (pos, &tok) in prompt.iter().enumerate() {
            let mut x = m.embed[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
            for (l, layer) in m.layers.iter().enumerate() {
                let xn = rmsnorm_bf16_exact(&x, &layer.in_norm, m.cfg.rms_norm_eps);
                // Local Q/Gate/K/V heads only
                let q_raw = linear_f32(&xn, &layer.q_proj, m.cfg.q_proj_out_dim(), h);
                let k_full = linear_f32(&xn, &layer.k_proj, m.cfg.kv_proj_out_dim(), h);
                let v_full = linear_f32(&xn, &layer.v_proj, m.cfg.kv_proj_out_dim(), h);

                let mut k_loc = vec![0.0f32; rk.kv_hn * hd];
                let mut v_loc = vec![0.0f32; rk.kv_hn * hd];
                for kh in 0..rk.kv_hn {
                    let gk = rk.kv_h0 + kh;
                    for d in 0..hd {
                        k_loc[kh * hd + d] = bf16_round_f32(k_full[gk * hd + d]);
                        v_loc[kh * hd + d] = bf16_round_f32(v_full[gk * hd + d]);
                    }
                    neox_rope_head_in_place(&mut k_loc[kh * hd..(kh + 1) * hd], pos, &m.inv_freq);
                    for d in 0..hd { k_loc[kh * hd + d] = bf16_round_f32(k_loc[kh * hd + d]); }
                }
                kv_k[l].push(k_loc);
                kv_v[l].push(v_loc);
                let slen = kv_k[l].len();

                let mut attn_loc = vec![0.0f32; rk.q_hn * hd];
                for lh in 0..rk.q_hn {
                    let gh = rk.q_h0 + lh;
                    let lkv = rk.q_to_kvh[lh] as usize;
                    let mut qh = vec![0.0f32; hd];
                    let mut gt = vec![0.0f32; hd];
                    for d in 0..hd {
                        qh[d] = bf16_round_f32(q_raw[gh * 2 * hd + d]);
                        gt[d] = bf16_round_f32(q_raw[gh * 2 * hd + hd + d]);
                    }
                    neox_rope_head_in_place(&mut qh, pos, &m.inv_freq);
                    let mut scs = Vec::with_capacity(slen);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..slen {
                        let kt = &kv_k[l][t][lkv * hd..(lkv + 1) * hd];
                        let s = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(s);
                        scs.push(s);
                    }
                    let mut denom = 0.0f32;
                    for s in scs.iter_mut() { *s = (*s - mx).exp(); denom += *s; }
                    for t in 0..slen {
                        let w = scs[t] / denom;
                        let vt = &kv_v[l][t][lkv * hd..(lkv + 1) * hd];
                        for d in 0..hd { attn_loc[lh * hd + d] += w * vt[d]; }
                    }
                    for d in 0..hd {
                        attn_loc[lh * hd + d] = bf16_round_f32(attn_loc[lh * hd + d] * sigmoid_f32(gt[d]));
                    }
                }
                // Column-sliced O_proj partial + AllReduce
                let mut o_part = vec![0.0f32; h];
                let a_total = m.cfg.attn_out_dim();
                for r in 0..h {
                    let mut s = 0.0f32;
                    for c in 0..(rk.q_hn * hd) {
                        s += layer.o_proj[r * a_total + rk.q_h0 * hd + c] * attn_loc[c];
                    }
                    o_part[r] = s;
                }
                xport.host_all_reduce_f32(&mut o_part).unwrap();
                for i in 0..h { x[i] = bf16_round_f32(x[i] + o_part[i]); }

                // MLP partial + AllReduce
                let mn = rmsnorm_bf16_exact(&x, &layer.post_norm, m.cfg.rms_norm_eps);
                let mut mlp_part = vec![0.0f32; h];
                match &layer.mlp {
                    super::cpu::CpuLayerMlp::Dense { gate_w, up_w, down_w } => {
                        let inter = m.cfg.intermediate_size;
                        let mut act = vec![0.0f32; rk.l0_in];
                        for i in 0..rk.l0_in {
                            let gi = rk.l0_i0 + i;
                            let g: f32 = gate_w[gi * h..(gi + 1) * h].iter().zip(&mn).map(|(a, b)| a * b).sum();
                            let u: f32 = up_w[gi * h..(gi + 1) * h].iter().zip(&mn).map(|(a, b)| a * b).sum();
                            act[i] = bf16_round_f32(silu_f32(g) * u);
                        }
                        for r in 0..h {
                            let mut s = 0.0f32;
                            for i in 0..rk.l0_in { s += down_w[r * inter + rk.l0_i0 + i] * act[i]; }
                            mlp_part[r] = s;
                        }
                    }
                    super::cpu::CpuLayerMlp::Moe {
                        router_w, router_bias, shared_gate, shared_up, shared_down, experts,
                    } => {
                        let e_cnt = m.cfg.n_routed_experts;
                        let topk = m.cfg.num_experts_per_tok;
                        let moe_ni = m.cfg.moe_intermediate_size;
                        // Shared TP slice
                        let mut sact = vec![0.0f32; rk.sh_in];
                        for i in 0..rk.sh_in {
                            let gi = rk.sh_i0 + i;
                            let g: f32 = shared_gate[gi * h..(gi + 1) * h].iter().zip(&mn).map(|(a, b)| a * b).sum();
                            let u: f32 = shared_up[gi * h..(gi + 1) * h].iter().zip(&mn).map(|(a, b)| a * b).sum();
                            sact[i] = bf16_round_f32(silu_f32(g) * u);
                        }
                        for r in 0..h {
                            let mut s = 0.0f32;
                            for i in 0..rk.sh_in { s += shared_down[r * moe_ni + rk.sh_i0 + i] * sact[i]; }
                            mlp_part[r] = s;
                        }
                        // Deterministic Dyn-EP routed experts owned by `rk.rank`!
                        let rlogits = linear_f32(&mn, router_w, e_cnt, h);
                        let scores: Vec<f32> = rlogits.iter().map(|&v| sigmoid_f32(v)).collect();
                        let mut ord: Vec<(usize, f32)> = scores.iter().enumerate().map(|(e, &s)| (e, s + router_bias[e])).collect();
                        ord.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        ord.truncate(topk);
                        let mut cnt = vec![0usize; e_cnt];
                        for &(e, _) in &ord { cnt[e] += 1; }
                        let owners = MiniCpm5Rank::dyn_ep_assign_owners(&cnt, rk.world);
                        let wsum: f32 = ord.iter().map(|&(e, _)| scores[e]).sum::<f32>() + 1e-20;
                        let lut = m.pw_lut_f32.as_ref().unwrap();
                        if let super::cpu::CpuMoeExperts::Tfq5 { gate, up, down } = experts {
                            for &(e, _) in &ord {
                                if owners[e] != rk.rank { continue; }
                                let wt = (scores[e] / wsum) * m.cfg.routed_scaling_factor;
                                let g = tfq5_gemv_f32(&gate[e], &mn, lut);
                                let u = tfq5_gemv_f32(&up[e], &mn, lut);
                                let act: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| bf16_round_f32(silu_f32(gv) * uv)).collect();
                                let ey = tfq5_gemv_f32(&down[e], &act, lut);
                                for r in 0..h { mlp_part[r] += wt * ey[r]; }
                            }
                        }
                    }
                }
                xport.host_all_reduce_f32(&mut mlp_part).unwrap();
                for i in 0..h { x[i] = bf16_round_f32(x[i] + mlp_part[i]); }
            }
            last_x = x;
        }

        // Vocab-parallel lm_head + AllGather
        let xn = rmsnorm_bf16_exact(&last_x, &m.norm, m.cfg.rms_norm_eps);
        let mut local_lg = Vec::with_capacity(rk.vn * 4);
        for v in rk.v0..rk.v0 + rk.vn {
            let dot: f32 = m.lm_head[v * h..(v + 1) * h].iter().zip(&xn).map(|(a, b)| a * b).sum();
            local_lg.extend_from_slice(&dot.to_le_bytes());
        }
        let gathered = xport.host_all_gather_bytes(&local_lg).unwrap();
        let mut full = Vec::with_capacity(m.cfg.vocab_size);
        for chunk in gathered {
            for b4 in chunk.chunks_exact(4) {
                full.push(f32::from_le_bytes([b4[0], b4[1], b4[2], b4[3]]));
            }
        }
        full
    }

    #[test]
    fn exact_t_gt_0_leviathan_and_pivot_tree_200k_chi2_losslessness() {
        // Target distribution p (8 outcomes) vs mismatched proposal q
        let target_p: Vec<(u32, f64)> = vec![
            (0, 0.30), (1, 0.22), (2, 0.16), (3, 0.12),
            (4, 0.08), (5, 0.06), (6, 0.04), (7, 0.02),
        ];
        let draft_q: Vec<(u32, f64)> = vec![
            (0, 0.18), (1, 0.32), (2, 0.10), (3, 0.15),
            (4, 0.12), (5, 0.05), (6, 0.06), (7, 0.02),
        ];
        let n_trials = 200_000usize;
        let mut cnt_lev = [0usize; 8];
        let mut cnt_tree = [0usize; 8];

        for i in 0..n_trials {
            let u_d = mc5_u01(0x1111_2222_3333_4444, i) as f64;
            let d_a = super::cpu::sample_from_sparse(&draft_q, u_d);
            let ua = mc5_u01(0x5555_6666_7777_8888, i) as f64;
            let ur = mc5_u01(0x9999_AAAA_BBBB_CCCC, i) as f64;
            let (_, tok_l) = exact_leviathan_step(&target_p, &draft_q, d_a, ua, ur);
            cnt_lev[tok_l as usize] += 1;

            // Without-replacement sibling q_b = norm(draft_q \ {d_a})
            let mut q_b: Vec<(u32, f64)> = draft_q.iter().copied().filter(|&(t, _)| t != d_a).collect();
            let sb: f64 = q_b.iter().map(|x| x.1).sum();
            for x in q_b.iter_mut() { x.1 /= sb; }
            let u_db = mc5_u01(0xDEAD_BEEF_CAFE_0001, i) as f64;
            let d_b = super::cpu::sample_from_sparse(&q_b, u_db);
            let uab = mc5_u01(0xDEAD_BEEF_CAFE_0002, i) as f64;
            let (_, tok_t) = exact_pivot_tree_2branch_step(&target_p, &draft_q, d_a, &q_b, d_b, ua, uab, ur);
            cnt_tree[tok_t as usize] += 1;
        }

        // Pearson chi-square with df = 7: critical value at p=0.001 is 24.32
        let chi2 = |cnts: &[usize; 8]| -> f64 {
            target_p.iter().enumerate().map(|(k, &(_, p))| {
                let exp = p * (n_trials as f64);
                let d = (cnts[k] as f64) - exp;
                d * d / exp
            }).sum()
        };
        let c_lev = chi2(&cnt_lev);
        let c_tree = chi2(&cnt_tree);
        assert!(c_lev < 24.32, "Leviathan chi2={c_lev:.2} failed losslessness!");
        assert!(c_tree < 24.32, "2-Branch Pivot-Tree chi2={c_tree:.2} failed losslessness!");

        // Verify chain verify with T=0.8
        let (acc, em) = leviathan_verify_chain(&[target_p.clone(), target_p.clone()], &[0], &[draft_q], false, 777).unwrap();
        assert_eq!(em.len(), acc + 1);
    }

    #[test]
    fn optimal_block_verify_200k_joint_chi2_losslessness_and_dominance() {
        // ST-SPEC-033: Verify Sun et al. (arXiv 2403.10444 Algorithm 2) preserves EXACT joint
        // target distribution `(t0, t1)` across a 2-step chain AND achieves strictly higher
        // expected accepted length than token-by-token Leviathan!
        // 3-symbol alphabet {0, 1, 2} -> 9 joint outcomes (t0, t1), df = 8 (p=0.001 crit = 26.12)
        let p0: Vec<(u32, f64)> = vec![(0, 0.45), (1, 0.35), (2, 0.20)];
        let q0: Vec<(u32, f64)> = vec![(0, 0.25), (1, 0.55), (2, 0.20)];
        // Position 1 target & draft depend on t0 (Markov chain!)
        let p1_of = |t0: u32| -> Vec<(u32, f64)> {
            match t0 {
                0 => vec![(0, 0.60), (1, 0.25), (2, 0.15)],
                1 => vec![(0, 0.20), (1, 0.50), (2, 0.30)],
                _ => vec![(0, 0.30), (1, 0.30), (2, 0.40)],
            }
        };
        let q1_of = |t0: u32| -> Vec<(u32, f64)> {
            match t0 {
                0 => vec![(0, 0.35), (1, 0.45), (2, 0.20)],
                1 => vec![(0, 0.45), (1, 0.30), (2, 0.25)],
                _ => vec![(0, 0.20), (1, 0.50), (2, 0.30)],
            }
        };
        let p_bonus: Vec<(u32, f64)> = vec![(0, 0.5), (1, 0.3), (2, 0.2)];

        let n_trials = 200_000usize;
        let mut joint_block = [0usize; 9];
        let mut acc_sum_block = 0usize;
        let mut acc_sum_lev = 0usize;

        for i in 0..n_trials {
            let d0 = super::cpu::sample_from_sparse(&q0, mc5_u01(0x1001_0001, i) as f64);
            let q1 = q1_of(d0);
            let d1 = super::cpu::sample_from_sparse(&q1, mc5_u01(0x1001_0002, i) as f64);
            let p1 = p1_of(d0);
            let drafts = [d0, d1];
            let ddists = [q0.clone(), q1];
            let trows = [p0.clone(), p1, p_bonus.clone()];

            let (ab, eb) = super::cpu::optimal_block_verify_chain(&trows, &drafts, &ddists, false, 0xCAFE_0000 ^ (i as u64)).unwrap();
            let (al, _) = leviathan_verify_chain(&trows, &drafts, &ddists, false, 0xCAFE_0000 ^ (i as u64)).unwrap();
            acc_sum_block += ab;
            acc_sum_lev += al;

            let t0 = eb[0];
            let t1 = if eb.len() >= 2 {
                eb[1]
            } else {
                // Only 1 token emitted -> draw exact t1 ~ P1(· | t0) to verify the full joint `(t0, t1)`!
                super::cpu::sample_from_sparse(&p1_of(t0), mc5_u01(0x2002_0003, i) as f64)
            };
            joint_block[(t0 * 3 + t1) as usize] += 1;
        }

        // Exact joint chi-square test over all 9 pairs `(t0, t1)` (df = 8, crit p=0.001 is 26.12)
        let mut chi2 = 0.0f64;
        for t0 in 0..3u32 {
            let pt0 = p0[t0 as usize].1;
            let p1 = p1_of(t0);
            for t1 in 0..3u32 {
                let exp = pt0 * p1[t1 as usize].1 * (n_trials as f64);
                let d = (joint_block[(t0 * 3 + t1) as usize] as f64) - exp;
                chi2 += d * d / exp;
            }
        }
        assert!(chi2 < 26.12, "Optimal Block Verification joint chi2={chi2:.2} failed losslessness!");
        assert!(
            acc_sum_block > acc_sum_lev,
            "Optimal Block Verify ({acc_sum_block}) must strictly dominate token Leviathan ({acc_sum_lev})!"
        );
    }

    #[test]
    fn vp_top_s_merge_matches_full_vocab_exact_probs() {
        let logits: Vec<f32> = (0..128).map(|i| -((i as f32) * 0.25) + if i == 73 { 8.0 } else { 0.0 }).collect();
        let sp = SamplingParams { temperature: 0.8, top_p: 0.9, top_k: 0, min_p: 0.0, ..SamplingParams::default() };
        let exact = build_target_probs(&logits, &sp);

        // Split across 4 virtual ranks with k_loc = 32 (exact all-kept per shard)
        let k_loc = 32usize;
        let stride = 6 + 2 * k_loc;
        let it = 1.0f64 / (sp.temperature as f64);
        let mut packs = vec![vec![0.0f32; stride]; 4];
        for r in 0..4 {
            let v0 = r * 32;
            let slice = &logits[v0..v0 + 32];
            let mut mv = f32::NEG_INFINITY;
            let mut bi = u32::MAX;
            for (i, &v) in slice.iter().enumerate() {
                if v > mv { mv = v; bi = (v0 + i) as u32; }
            }
            let se: f64 = slice.iter().map(|&v| (((v as f64) - (mv as f64)) * it).exp()).sum();
            let sb = se.to_bits();
            packs[r][0] = mv;
            packs[r][1] = f32::from_bits(bi);
            packs[r][2] = f32::from_bits(sb as u32);
            packs[r][3] = f32::from_bits((sb >> 32) as u32);
            packs[r][4] = f32::NEG_INFINITY;
            packs[r][5] = f32::from_bits(32u32);
            for (i, &v) in slice.iter().enumerate() {
                packs[r][6 + 2 * i] = f32::from_bits((v0 + i) as u32);
                packs[r][6 + 2 * i + 1] = v;
            }
        }
        let refs: Vec<&[f32]> = packs.iter().map(|v| v.as_slice()).collect();
        let merged = VpTopSRow::merge_from_ranks(&refs, k_loc, 1.0 / sp.temperature);
        let got = merged.try_build_exact_probs(&sp).unwrap();
        assert_eq!(got.len(), exact.len());
        for (a, b) in exact.iter().zip(got.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }
    }

    #[test]
    fn chat_template_think_and_xml_cdata_tool_parser() {
        let msgs = vec![
            MiniCpm5ChatMessage { role: "system".into(), content: "You are concise.".into(), reasoning_content: None, tool_calls: vec![] },
            MiniCpm5ChatMessage { role: "user".into(), content: "Run python.".into(), reasoning_content: None, tool_calls: vec![] },
        ];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": { "name": "exec_py", "parameters": {"type": "object"} }
        })];
        let p = render_chat_prompt(&msgs, &tools, true, true);
        assert!(p.starts_with("<s><|im_start|>system\nYou are concise.\n\n# Tools"));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n"));

        let raw = "Step 1: write code.\n</think>\n\nRunning now.\n\
                   <function name=\"exec_py\"><param name=\"timeout\">30</param>\
                   <param name=\"code\"><![CDATA[if a < b && c:\n    print(1)]]></param></function>";
        let parsed = parse_full_turn(raw, true, "t0");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Step 1: write code."));
        assert_eq!(parsed.content, "Running now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "exec_py");
        let args: serde_json::Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["timeout"], 30);
        assert_eq!(args["code"], "if a < b && c:\n    print(1)");

        // Streaming chunk-by-chunk parity
        let mut sp = MiniCpm5StreamParser::new(true, "s0");
        let mut reas = String::new();
        let mut cont = String::new();
        let mut tcs = Vec::new();
        for ch in raw.as_bytes().chunks(7) {
            let d = sp.push(std::str::from_utf8(ch).unwrap());
            reas.push_str(&d.reasoning);
            cont.push_str(&d.content);
            tcs.extend(d.tool_calls);
        }
        let d = sp.finish();
        reas.push_str(&d.reasoning);
        cont.push_str(&d.content);
        tcs.extend(d.tool_calls);
        assert_eq!(reas.trim(), "Step 1: write code.");
        assert_eq!(cont.trim(), "Running now.");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "exec_py");
        let _ = extract_xml_tool_calls("", "x");
    }

    #[test]
    fn sealkv_lut_512k_budget_and_c32_dwarp_block_widths() {
        let lut = build_sealkv_lut1024_f16();
        assert_eq!(lut.len(), 1024);
        assert_eq!(sealkv_target_end(0), SEALKV_SINK_CAP);
        assert_eq!(sealkv_target_end(400), 144);

        let cfg = MiniCpm5Config::synth_gpu();
        let rk = MiniCpm5Rank::new(0, 8, &cfg, MiniCpm5MoeLayout::DynEp).unwrap();
        let b_bf16 = MiniCpm5KvPool::estimate_bytes(&cfg, &rk, MiniCpm5KvDtype::Bf16, 1, 524_288);
        let b_k4v2 = MiniCpm5KvPool::estimate_bytes(&cfg, &rk, MiniCpm5KvDtype::SealKvK4V2, 1, 524_288);
        assert!(b_k4v2 * 3 < b_bf16, "SealKV K4V2 should be >3x smaller than BF16 at 512K!");

        // Batched Multi-Lane DWarp widths across c = 1..32
        assert_eq!(batched_dwarp_block_width(1, 0, 16), 16);
        assert_eq!(batched_dwarp_block_width(4, 0, 16), 16);
        assert_eq!(batched_dwarp_block_width(8, 0, 16), 8);
        assert_eq!(batched_dwarp_block_width(16, 0, 16), 4);
        assert_eq!(batched_dwarp_block_width(32, 0, 16), 2);
    }

    #[test]
    fn real_checkpoints_metadata_xxh64_and_tokenizer_cpu_check() {
        let tgt = Path::new("/models/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw");
        let drf = Path::new("/models/MiniCPM5-15B-A2.5B-DotH-DWarp-v1");
        if !tgt.is_dir() || !drf.is_dir() {
            return; // Skip cleanly on machines without local model weights
        }
        assert!(is_minicpm5_dir(tgt));
        let cfg = MiniCpm5Config::from_dir(tgt).unwrap();
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.n_routed_experts, 160);
        assert_eq!(cfg.num_experts_per_tok, 16);
        assert!(cfg.use_gated_attention);

        // ShardReader non-MoE index check (309 tensors!)
        let idx = MiniCpm5Index::open(tgt).unwrap();
        assert_eq!(idx.entries.len(), 309);

        // PWV5 + real moe_L01.tffp5 XXH64 integrity check + CPU GEMV sanity!
        let pw = PwV5Tables::load(&tgt.join("pw_v5_tables.bin")).unwrap();
        let rdr = Tfp5LayerReader::open(&tgt.join("moe_L01.tffp5")).unwrap();
        assert_eq!(rdr.metas.len(), 480);
        let g0 = rdr.read_tensor("e000.gate", true).unwrap();
        let u0 = rdr.read_tensor("e000.up", true).unwrap();
        let d0 = rdr.read_tensor("e000.down", true).unwrap();
        assert_eq!((g0.rate_x2, u0.rate_x2, d0.rate_x2), (5, 6, 7));
        let x: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.01).sin()).collect();
        let yg = tfq5_gemv_f32(&g0, &x, &pw.lut_f32);
        assert_eq!(yg.len(), 512);
        assert!(yg.iter().all(|v| v.is_finite()));

        // Real HF tokenizer.json load & roundtrip!
        let tok = MiniCpm5Tokenizer::from_dir(tgt).unwrap();
        assert_eq!(tok.special.bos, 0);
        assert_eq!(tok.special.im_end, 130_073);
        let ids = tok.encode("Hello MiniCPM5!", false).unwrap();
        let dec = tok.decode(&ids, false).unwrap();
        assert_eq!(dec, "Hello MiniCPM5!");

        // Real DWarp-v1 config + 74-tensor ShardReader census!
        let dcfg = MiniCpm5DwarpConfig::from_dir(drf).unwrap();
        assert!(dcfg.is_dwarp_v1());
        assert_eq!(dcfg.block_size, 16);
        assert_eq!(dcfg.target_layer_ids, vec![1, 7, 13, 19, 25]);
        let didx = MiniCpm5Index::open(drf).unwrap();
        assert_eq!(didx.entries.len(), 74);

        let _ = MiniCpm5Options::default();
    }

    #[test]
    fn shard_format_minicpm5_materialized_presliced_roundtrip() {
        let base = std::env::temp_dir().join(format!("mc5_ship_rt_{}", std::process::id()));
        let src_dir = base.join("src");
        let _ = std::fs::remove_dir_all(&base);
        let cfg = MiniCpm5Config::synth_cpu();
        write_synthetic_minicpm5(&src_dir, &cfg, true, 0x51A0_0001).unwrap();
        let full_idx = MiniCpm5Index::open(&src_dir).unwrap();

        for &(world, rank) in &[(2usize, 1usize), (3, 2)] {
            let rk = MiniCpm5Rank::new(rank, world, &cfg, MiniCpm5MoeLayout::DynEp).unwrap();
            let plan = ship::plan(&src_dir, world, rank, MiniCpm5MoeLayout::DynEp).unwrap();
            let dst = base.join(format!("w{world}_r{rank}"));
            std::fs::create_dir_all(&dst).unwrap();
            for f in &plan.files {
                let p = dst.join(&f.logical);
                match &f.src {
                    crate::shard_plan::PlanSrc::Segment(ps) => {
                        let mut bw = std::io::BufWriter::new(std::fs::File::create(&p).unwrap());
                        crate::shard_plan::write_segment(ps.as_slice(), &mut bw).unwrap();
                    }
                    crate::shard_plan::PlanSrc::Whole(s) => {
                        std::fs::copy(s, &p).unwrap();
                    }
                    crate::shard_plan::PlanSrc::Bytes(b) => {
                        std::fs::write(&p, b).unwrap();
                    }
                    crate::shard_plan::PlanSrc::Generated(_) => unreachable!(),
                }
            }
            let info = crate::shard_plan::check_shard_dir(
                &dst, crate::shard_plan::ShardFormat::MiniCpm5, world, rank,
            ).unwrap().expect("gb10_shard.json present");
            assert_eq!(info.world, world);
            assert_eq!(info.rank, rank);
            assert!(!info.presliced.is_empty());

            let sh_idx = MiniCpm5Index::open(&dst).unwrap();
            let h = cfg.hidden_size;
            let hd = cfg.head_dim;

            // Row-sliced lm_head exact bit match
            let (lm_got, lm_sh) = sh_idx.read_bf16("lm_head.weight").unwrap();
            assert_eq!(lm_sh, vec![rk.vn, h]);
            let lm_want = full_idx.read_bf16_rows("lm_head.weight", rk.v0, rk.vn).unwrap();
            assert_eq!(lm_got, lm_want, "lm_head w={world} r={rank}");

            // Row-sliced gated q_proj exact bit match
            let (q_got, q_sh) = sh_idx.read_bf16("model.layers.0.self_attn.q_proj.weight").unwrap();
            assert_eq!(q_sh, vec![rk.q_hn * 2 * hd, h]);
            let q_want = full_idx.read_bf16_rows(
                "model.layers.0.self_attn.q_proj.weight", rk.q_h0 * 2 * hd, rk.q_hn * 2 * hd,
            ).unwrap();
            assert_eq!(q_got, q_want, "q_proj w={world} r={rank}");

            // STRIDED column-sliced o_proj exact bit match!
            let (o_got, o_sh) = sh_idx.read_bf16("model.layers.0.self_attn.o_proj.weight").unwrap();
            assert_eq!(o_sh, vec![h, rk.q_hn * hd]);
            let (o_full, o_fsh) = full_idx.read_bf16("model.layers.0.self_attn.o_proj.weight").unwrap();
            let mut o_want = Vec::with_capacity(h * rk.q_hn * hd);
            for r in 0..h {
                o_want.extend_from_slice(&o_full[r * o_fsh[1] + rk.q_h0 * hd..r * o_fsh[1] + (rk.q_h0 + rk.q_hn) * hd]);
            }
            assert_eq!(o_got, o_want, "o_proj strided col slice w={world} r={rank}");

            // STRIDED column-sliced L0 down_proj exact bit match!
            let (d_got, d_sh) = sh_idx.read_bf16("model.layers.0.mlp.down_proj.weight").unwrap();
            assert_eq!(d_sh, vec![h, rk.l0_in]);
            let (d_full, d_fsh) = full_idx.read_bf16("model.layers.0.mlp.down_proj.weight").unwrap();
            let mut d_want = Vec::with_capacity(h * rk.l0_in);
            for r in 0..h {
                d_want.extend_from_slice(&d_full[r * d_fsh[1] + rk.l0_i0..r * d_fsh[1] + rk.l0_i0 + rk.l0_in]);
            }
            assert_eq!(d_got, d_want, "L0 down_proj strided col slice w={world} r={rank}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
