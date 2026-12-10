//! Unit tests for the shard-factor selection (former inline test module `shard_factor_tests` of `gpu.rs`; file map in `mod.rs`).

    use super::*;

    fn cfg(intermediate_size: usize, num_heads: usize, num_kv_heads: usize,
           lin_k: usize, lin_v: usize, vocab: usize, num_experts: usize, si: usize) -> Config {
        Config {
            family: crate::qwen::Family::Qwen35,
            hc_count: 1, hc_lowrank: 0, gdn_gate_sigmoid: false, ple_layer: None, ple_ngram_size: 0,
            ple_heads_per_ngram: 0, ple_vocab_base: 0, ple_embed_dim: 0, ple_conv_kernel: 0,
            ple_vocab_divisor: 128, ple_seed: 1234, indexer_n_heads: 0, indexer_head_dim: 0,
            indexer_budget: 0, indexer_compress_ratio: 1,
            hidden_size: 5120,
            intermediate_size,
            num_layers: 64,
            num_heads,
            num_kv_heads,
            head_dim: 128,
            lin_num_k_heads: lin_k,
            lin_num_v_heads: lin_v,
            lin_k_dim: 128,
            lin_v_dim: 128,
            conv_kernel: 4,
            vocab_size: vocab,
            rms_eps: 1e-6,
            rope_theta: 1e7,
            // Pre-existing breakage (not Phase-2): 7e188f9 added Config::rope_yarn_factor and
            // did not update this test initializer, so `cargo test --lib` stopped compiling.
            rope_yarn_factor: 1.0,
            yarn_native_window: 262144,
            rotary_dim: 64,
            max_position_embeddings: 262144,
            eos_token_id: 0,
            layer_types: Vec::new(),
            tie_word_embeddings: true,
            is_moe: num_experts > 0,
            num_experts,
            num_experts_per_tok: 8,
            moe_intermediate_size: 1024,
            shared_expert_intermediate_size: si,
            mlp_only_layers: Vec::new(),
            qk_norm: false,
            router_sigmoid: false,
            router_expert_bias: false,
            route_norm: true,
            router_scaling: 1.0,
            lm_head_fp32: false,
        }
    }

    #[test]
    fn factors_replicate_when_not_divisible() {
        // kv_heads=2 with 32Q → shards across 2/3/4/8/16 (KV-head replication + uneven Q-per-KV at world=3);
        // non-divisible nh % nkv (e.g. 5Q/2KV) or world > nh replicates.
        let c = cfg(17408, 32, 2, 16, 48, 248320, 256, 1536);
        for world in [2usize, 3, 4, 8, 16] {
            assert_eq!(attn_shard_factor_for(&c, world, true), world, "attn world {world}");
        }
        let c_small_q = cfg(17408, 2, 2, 16, 48, 248320, 256, 1536);
        assert_eq!(attn_shard_factor_for(&c_small_q, 3, true), 1, "attn 2Q/2KV world 3 replicates");

        // kv_heads=4 with 32Q → shards at world=4, 6 (uneven Q-per-KV), and 8 (KV replication); world > nh replicates.
        let c4 = cfg(17408, 32, 4, 16, 48, 248320, 256, 1536);
        assert_eq!(attn_shard_factor_for(&c4, 4, true), 4, "attn kv=4 world 4");
        assert_eq!(attn_shard_factor_for(&c4, 6, true), 6, "attn kv=4 world 6 (uneven Q-per-KV)");
        assert_eq!(attn_shard_factor_for(&c4, 8, true), 8, "attn kv=4 world 8 (KV replication)");
        assert_eq!(attn_shard_factor_for(&c4, 64, true), 1, "attn 32Q world 64 replicates");

        // GDN heads 16/48 → divide up to 16; non-multiple nv/nk replicates.
        assert_eq!(gdn_shard_factor_for(&c, 16, true), 16, "gdn world 16");
        let c_gdn = cfg(17408, 32, 2, 15, 48, 248320, 256, 1536);
        assert_eq!(gdn_shard_factor_for(&c_gdn, 2, true), 1, "gdn lin_k=15 lin_v=48 (nv%nk!=0) replicates");

        // FFN intermediate must divide 16·world for the col shard (dense only, mixers-independent).
        let c_ffn = cfg(48, 32, 2, 16, 48, 248320, 256, 1536);
        assert_eq!(ffn_shard_factor_for(&c_ffn, 2, false), 1, "ffn 48 world 2 (not 32-divisible)");
        assert_eq!(ffn_shard_factor_for(&c, 8, false), 8, "ffn 17408 world 8");

        // Experts band: 256 divides through 16.
        assert_eq!(experts_shard_factor_for(&c, 16, true), 16, "experts world 16");
        let c_exp = cfg(17408, 32, 2, 16, 48, 248320, 255, 1536);
        assert_eq!(experts_shard_factor_for(&c_exp, 2, true), 1, "experts 255 world 2");

        // Shared expert uses si, not intermediate_size.
        assert_eq!(shared_expert_shard_factor_for(&c, 16, true), 16, "shared si=1536 world 16");
        let c_si = cfg(17408, 32, 2, 16, 48, 248320, 256, 100);
        assert_eq!(shared_expert_shard_factor_for(&c_si, 2, true), 1, "shared si=100 world 2");

        // Vocab: 248320 divides 16·world through 16.
        assert_eq!(vocab_shard_factor_for(&c, 16, true), 16, "vocab world 16");
        let c_voc = cfg(17408, 32, 2, 16, 48, 248321, 256, 1536);
        assert_eq!(vocab_shard_factor_for(&c_voc, 2, true), 1, "vocab 248321 world 2");

        // mixers=false gates attn/gdn/experts/shared/vocab to 1, but NOT dense FFN.
        assert_eq!(attn_shard_factor_for(&c4, 4, false), 1, "attn mixers off");
        assert_eq!(gdn_shard_factor_for(&c, 16, false), 1, "gdn mixers off");
        assert_eq!(experts_shard_factor_for(&c, 16, false), 1, "experts mixers off");
        assert_eq!(vocab_shard_factor_for(&c, 16, false), 1, "vocab mixers off");
        assert_eq!(ffn_shard_factor_for(&c, 8, false), 8, "ffn independent of mixers");
    }

    #[test]
    fn topology_spans_partition_27b_across_tp2_3_4_6_8() {
        let mut c = cfg(17408, 24, 4, 16, 48, 248320, 0, 0);
        c.head_dim = 256;
        for w in [2usize, 3, 4, 6, 8] {
            assert_eq!(ffn_shard_factor_for(&c, w, true), w);
            let mut off = 0;
            for r in 0..w {
                let (o, cnt) = ffn_span_for(&c, r, w);
                assert_eq!(o, off);
                assert_eq!(cnt % 128, 0);
                off += cnt;
            }
            assert_eq!(off, c.intermediate_size);
            assert_eq!(gdn_shard_factor_for(&c, w, true), w);
            let (mut ko, mut vo) = (0, 0);
            for r in 0..w {
                let (k0, kc) = gdn_k_span_for(&c, r, w, true);
                let (v0, vc) = gdn_v_span_for(&c, r, w, true);
                assert_eq!((k0, v0), (ko, vo));
                assert_eq!(vc, kc * 3);
                ko += kc;
                vo += vc;
            }
            assert_eq!((ko, vo), (16, 48));
            assert_eq!(vocab_shard_factor_for(&c, w, true), w);
            let mut voff = 0;
            for r in 0..w {
                let (o, cnt) = vocab_span_for(&c, r, w, true);
                assert_eq!(o, voff);
                assert_eq!(cnt % 16, 0);
                voff += cnt;
            }
            assert_eq!(voff, c.vocab_size);
        }
        for w in [2usize, 3, 4, 8] {
            assert_eq!(attn_shard_factor_for(&c, w, true), w);
            let mut qoff = 0;
            for r in 0..w {
                let ((q0, qc), (kv0, kvc)) = attn_span_for(&c, r, w, true);
                assert_eq!(q0, qoff);
                assert!(kvc >= 1 && kv0 + kvc <= 4);
                qoff += qc;
            }
            assert_eq!(qoff, 24);
        }
        assert_eq!(attn_span_for(&c, 7, 8, true), ((21, 3), (3, 1)));
        assert_eq!(attn_span_for(&c, 0, 3, true), ((0, 12), (0, 2)));
        assert_eq!(attn_span_for(&c, 2, 3, true), ((18, 6), (3, 1)));
    }

    #[test]
    fn qwen4_35b_2d_and_uneven_spans_cover_all_six_worlds() {
        // Qwen4-35B-A3B geometry: 16Q/2KV (hd=256), 16K/32V GDN, 256E (ni=512), si=512, V=248320.
        let mut c = cfg(0, 16, 2, 16, 32, 248320, 256, 512);
        c.head_dim = 256;
        c.moe_intermediate_size = 512;
        for w in [2usize, 3, 4, 6, 8] {
            // Full attention: Q heads partitioned across all w ranks, every rank owns 1 KV head.
            assert_eq!(attn_shard_factor_for(&c, w, true), w, "qwen4 attn world {w}");
            let mut qoff = 0;
            for r in 0..w {
                let ((q0, qc), (kv0, kvc)) = attn_span_for(&c, r, w, true);
                assert_eq!(q0, qoff, "qwen4 attn q0 w={w} r={r}");
                assert!(qc >= 1 && kvc == 1 && kv0 < 2, "qwen4 attn kv w={w} r={r}");
                qoff += qc;
            }
            assert_eq!(qoff, 16, "qwen4 attn total Q w={w}");

            // Shared expert: si=512 partitioned in 32-aligned chunks across all w ranks.
            assert_eq!(shared_expert_shard_factor_for(&c, w, true), w, "qwen4 shared world {w}");
            let mut soff = 0;
            for r in 0..w {
                let (s0, sc) = shared_expert_span_for(&c, r, w, true);
                assert_eq!(s0, soff, "qwen4 shared s0 w={w} r={r}");
                assert_eq!(sc % 32, 0, "qwen4 shared 32-align w={w} r={r}");
                assert!(sc >= 32);
                soff += sc;
            }
            assert_eq!(soff, 512, "qwen4 shared total si w={w}");

            // 2D MoE (Inner-TP × EP): every (expert, ni_tile) pair covered EXACTLY ONCE across ranks!
            let mut covered = vec![vec![0u8; 4]; 256]; // 512 / 128 = 4 tiles of 128
            for r in 0..w {
                let (ep_w, it_w, (e0, e1), (ni0, ni1)) = moe_2d_span_for(256, 512, 128, r, w, true);
                assert_eq!(ep_w * it_w, w, "qwen4 moe 2d product w={w}");
                assert_eq!(ni0 % 128, 0);
                assert_eq!((ni1 - ni0) % 128, 0);
                assert!(ni1 > ni0 && e1 > e0);
                for e in e0..e1 {
                    for t in (ni0 / 128)..(ni1 / 128) {
                        covered[e][t] += 1;
                    }
                }
            }
            for e in 0..256 {
                for t in 0..4 {
                    assert_eq!(covered[e][t], 1, "qwen4 moe 2d cover w={w} e={e} t={t}");
                }
            }
        }
        // Pin exact expected Qwen4-35B 2D decompositions:
        assert_eq!(moe_2d_span_for(256, 512, 128, 0, 2, true), (1, 2, (0, 256), (0, 256)));
        assert_eq!(moe_2d_span_for(256, 512, 128, 1, 3, true), (3, 1, (86, 171), (0, 512)));
        assert_eq!(moe_2d_span_for(256, 512, 128, 3, 4, true), (1, 4, (0, 256), (384, 512)));
        assert_eq!(moe_2d_span_for(256, 512, 128, 5, 6, true), (3, 2, (171, 256), (256, 512)));
        assert_eq!(moe_2d_span_for(256, 512, 128, 7, 8, true), (2, 4, (128, 256), (384, 512)));
    }

    #[test]
    fn veloq1_mixed_split_attn_gdn_shard_ops_match_bf16() {
        // Real VeloQ1 layers mix CHALICE-NVFP4 and Gold-BF16 inside self_attn (e.g. L3: q=NVFP4, k/v/o=BF16;
        // L11: q/v=NVFP4, k/o=BF16) and linear_attn (e.g. L5: qkv/out=BF16, z/a/b=NVFP4).
        // Quantized single-name shard ops MUST agree identically with BF16 shard ops on every rank & world!
        let mut c = cfg(0, 16, 2, 16, 32, 248320, 256, 512);
        c.head_dim = 256;
        c.lin_k_dim = 128;
        c.lin_v_dim = 128;
        c.moe_intermediate_size = 512;
        let names = [
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.5.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.5.linear_attn.in_proj_z.weight",
            "model.language_model.layers.5.linear_attn.in_proj_a.weight",
            "model.language_model.layers.5.linear_attn.in_proj_b.weight",
            "model.language_model.layers.5.linear_attn.out_proj.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ];
        for w in [2usize, 3, 4, 6, 8] {
            for r in 0..w {
                for &nm in &names {
                    let q_op = qwen_load_shard_op_rank(&[nm.to_string()], &c, true, r, w);
                    let b_op = qwen_bf16_shard_op_rank(nm, &c, r, w);
                    assert_eq!(q_op, b_op, "VeloQ1 split shard mismatch for {nm} at r={r}/w={w}");
                    if nm.contains("in_proj_a") || nm.contains("in_proj_b") || nm.starts_with("mtp.") {
                        assert_eq!(q_op, LoadShardOp::None, "{nm} must stay replicated");
                    } else {
                        assert_ne!(q_op, LoadShardOp::None, "{nm} must shard at w={w}");
                    }
                }
            }
        }
    }
