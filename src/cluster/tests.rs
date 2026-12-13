    use super::*;

    /// B32: the cache ops on per-rank shard models in a THROWAWAY cache (--tp-cache): truthful per-model totals
    /// with shared blobs, remove deletes only the model's unshared blobs (a shared blob, another model's orphan
    /// and an in-flight tmp.* partial stay), an empty manifest leaves no placeholder dir, remove-all clears.
    #[test]
    fn b32_cache_ops_on_shard_models() {
        let tmp = std::env::temp_dir().join(format!("b32_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()); // tp-cache is process-global
        crate::opts::set(crate::opt!("tp-cache"), &tmp.to_string_lossy());
        let mk = |name: &str, bytes: &[u8]| -> Artifact {
            let mut h = Sha256::new(); h.update(bytes);
            let hash = hex(&h.finalize());
            let p = blob_path(&hash);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, bytes).unwrap();
            Artifact { logical: name.into(), hash, size: bytes.len() as u64 }
        };
        let shared = mk("ngram_embedding.safetensors", &[7u8; 4096]);
        let a1 = mk("seg/experts-L00.safetensors", &[1u8; 1000]);
        let b1 = mk("seg/experts-L00.safetensors", &[2u8; 2000]);
        let orphan = mk("x", &[9u8; 10]);
        std::fs::write(cache_root().join("blobs").join("tmp.123.abc"), b"partial").unwrap();
        let da = assemble_model_dir("M@exl3-w2-r1-interleave", &[shared.clone(), a1.clone()]).unwrap();
        assemble_model_dir("M@exl3-w4-r1-interleave", &[shared.clone(), b1.clone()]).unwrap();
        assert!(da.join("seg/experts-L00.safetensors").exists());
        // empty manifest (legacy EXL3): no placeholder dir
        let pe = assemble_model_dir("Legacy-exl3", &[]).unwrap();
        assert!(!pe.exists(), "an empty manifest must not leave a placeholder model dir");
        assert_eq!(model_blob_hashes("M@exl3-w2-r1-interleave").len(), 2);
        list_cached_models().unwrap();
        // re-assembling the same id with another manifest drops the stale link
        assemble_model_dir("M@exl3-w2-r1-interleave", &[shared.clone()]).unwrap();
        assert!(!da.join("seg/experts-L00.safetensors").exists(), "stale link survived a re-assembly");
        assemble_model_dir("M@exl3-w2-r1-interleave", &[shared.clone(), a1.clone()]).unwrap();
        remove_cached_model("M@exl3-w2-r1-interleave").unwrap();
        assert!(!blob_path(&a1.hash).exists(), "the removed model's unshared blob must go");
        assert!(blob_path(&shared.hash).exists(), "a blob shared with another model must stay");
        assert!(blob_path(&b1.hash).exists(), "another model's blob must stay");
        assert!(blob_path(&orphan.hash).exists(), "another model's orphan is not this model's to delete");
        assert!(cache_root().join("blobs/tmp.123.abc").exists(), "an in-flight partial must stay");
        remove_all_cached_models().unwrap();
        assert!(!blob_path(&shared.hash).exists() && !cache_root().join("models").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn glob_match_supports_star_and_question() {
        use super::models::glob_match;
        assert!(glob_match("gemma-4-31b-it*", "gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6@gemma4-w2-r1-tp"));
        assert!(glob_match("gemma-4-31b-it*", "gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6@gemma4-w8-r1-tp"));
        assert!(!glob_match("gemma-4-31b-it*", "gemma-4-31B-it-NVFP4-RedHatAI@gemma4-w2-r1-tp"));
        assert!(glob_match("gemma-4-31?-it*", "gemma-4-31B-it-NVFP4-RedHatAI@gemma4-w2-r1-tp"));
        assert!(glob_match("gemma-4-31?-it*", "gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6@gemma4-w2-r1-tp"));
        assert!(glob_match("*@gemma4-w?-r1-tp", "gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6@gemma4-w4-r1-tp"));
        assert!(!glob_match("*@gemma4-w?-r1-tp", "gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6@gemma4-w16-r1-tp"));
        assert!(glob_match("a**b", "ab"));
        assert!(glob_match("a**b", "axxxb"));
        assert!(!glob_match("a?b", "ab"));
    }

    #[test]
    fn cached_models_remove_wildcard_reclaims_group_shared_blobs_and_preserves_others() {
        let tmp = std::env::temp_dir().join(format!("glob_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::opts::set(crate::opt!("tp-cache"), &tmp.to_string_lossy());
        let mk = |name: &str, bytes: &[u8]| -> Artifact {
            let mut h = Sha256::new(); h.update(bytes);
            let hash = hex(&h.finalize());
            let p = blob_path(&hash);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, bytes).unwrap();
            Artifact { logical: name.into(), hash, size: bytes.len() as u64 }
        };
        let global_shared = mk("tokenizer.json", &[10u8; 512]);
        let group_shared  = mk("config.json", &[11u8; 512]);
        let w2_only = mk("shard_w2.st", &[12u8; 1024]);
        let w4_only = mk("shard_w4.st", &[13u8; 1024]);
        let w8_only = mk("shard_w8.st", &[14u8; 1024]);
        let other_only = mk("other.st", &[15u8; 1024]);
        let orphan = mk("orphan.st", &[16u8; 64]);
        std::fs::write(cache_root().join("blobs").join("tmp.999.part"), b"partial").unwrap();

        assemble_model_dir("gemma-4-31b-it-exl3@w2", &[global_shared.clone(), group_shared.clone(), w2_only.clone()]).unwrap();
        assemble_model_dir("gemma-4-31b-it-exl3@w4", &[global_shared.clone(), group_shared.clone(), w4_only.clone()]).unwrap();
        assemble_model_dir("gemma-4-31b-it-exl3@w8", &[global_shared.clone(), group_shared.clone(), w8_only.clone()]).unwrap();
        assemble_model_dir("gemma-4-31B-it-NVFP4@w2", &[global_shared.clone(), other_only.clone()]).unwrap();
        assemble_model_dir("Qwen3.8-Base", &[global_shared.clone()]).unwrap();
        assemble_model_dir("Qwen3.8-Base@w4", &[global_shared.clone()]).unwrap();

        // Wildcard-only patterns are refused safely
        assert!(remove_cached_model("*").is_err());
        assert!(remove_cached_model("***").is_err());
        assert!(remove_cached_model("?").is_err());

        // Case-sensitive miss gives a helpful hint when case-insensitive matches exist
        let err = remove_cached_model("GEMMA-4-31B-IT*").unwrap_err().to_string();
        assert!(err.contains("case-sensitive"), "{err}");

        // Exact match wins over prefix ambiguity (Qwen3.8-Base vs Qwen3.8-Base@w4)
        remove_cached_model("Qwen3.8-Base").unwrap();
        assert!(!cache_root().join("models/Qwen3.8-Base").exists());
        assert!(cache_root().join("models/Qwen3.8-Base@w4").exists());

        // Wildcard removes all 3 gemma-4-31b-it* models, reclaims their unique blobs AND group_shared,
        // while keeping global_shared (still referenced by gemma-4-31B-it-NVFP4@w2), other_only, orphan, tmp.*
        remove_cached_model("gemma-4-31b-it*").unwrap();
        assert!(!cache_root().join("models/gemma-4-31b-it-exl3@w2").exists());
        assert!(!cache_root().join("models/gemma-4-31b-it-exl3@w4").exists());
        assert!(!cache_root().join("models/gemma-4-31b-it-exl3@w8").exists());
        assert!(cache_root().join("models/gemma-4-31B-it-NVFP4@w2").exists());
        assert!(!blob_path(&w2_only.hash).exists());
        assert!(!blob_path(&w4_only.hash).exists());
        assert!(!blob_path(&w8_only.hash).exists());
        assert!(!blob_path(&group_shared.hash).exists(), "blob shared only among removed models must be reclaimed");
        assert!(blob_path(&global_shared.hash).exists(), "blob shared with remaining model must stay");
        assert!(blob_path(&other_only.hash).exists());
        assert!(blob_path(&orphan.hash).exists());
        assert!(cache_root().join("blobs/tmp.999.part").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }


    fn node(hostname: &str, ip: &str, port: u16) -> NodeInfo {
        NodeInfo {
            hostname: hostname.to_string(),
            addr: SocketAddr::new(ip.parse().unwrap(), port),
        }
    }

    // Synthetic RoCE rails: rail 1 = 192.0.2.0/24, rail 2 = 198.51.100.0/24.
    fn rails() -> Vec<Roce> {
        vec![
            Roce {
                ib: "rocep1s0f1".into(),
                netdev: "r1".into(),
                ip: "192.0.2.1".parse().unwrap(),
                bcast: "192.0.2.255".parse().unwrap(),
                mask: 0xffffff00,
                rail: 1,
            },
            Roce {
                ib: "roceP2p1s0f1".into(),
                netdev: "r2".into(),
                ip: "198.51.100.1".parse().unwrap(),
                bcast: "198.51.100.255".parse().unwrap(),
                mask: 0xffffff00,
                rail: 2,
            },
        ]
    }

    #[test]
    fn deterministic_rank_order_prefers_rail_then_ip() {
        let ifaces = rails();
        // rail-1 .13, rail-1 .12, rail-2 .99, non-RoCE .1 -> expected order.
        let mut nodes = vec![
            node("a", "10.0.0.1", 29500),
            node("b", "198.51.100.99", 29500),
            node("c", "192.0.2.13", 29500),
            node("d", "192.0.2.12", 29500),
        ];
        assign_ranks(&mut nodes, &ifaces);
        let order: Vec<String> = nodes.iter().map(|n| n.hostname.clone()).collect();
        assert_eq!(order, vec!["d", "c", "b", "a"], "rail desc, then ip asc");

        // Reassign with the same set in a different input order -> identical result.
        let mut shuffled = vec![
            node("d", "192.0.2.12", 29500),
            node("b", "198.51.100.99", 29500),
            node("a", "10.0.0.1", 29500),
            node("c", "192.0.2.13", 29500),
        ];
        assign_ranks(&mut shuffled, &ifaces);
        let order2: Vec<String> = shuffled.iter().map(|n| n.hostname.clone()).collect();
        assert_eq!(order, order2, "order must be input-order independent");
    }

    #[test]
    fn topology_is_full_and_indexed_by_rank() {
        let ifaces = rails();
        let mut nodes = vec![
            node("b", "198.51.100.99", 29500),
            node("c", "192.0.2.13", 29500),
            node("d", "192.0.2.12", 29500),
        ];
        assign_ranks(&mut nodes, &ifaces);
        let topo = build_topology(&nodes, &ifaces, 4).unwrap();
        assert_eq!(topo.len(), 4);
        assert_eq!(topo[0], "192.0.2.1"); // head = rail 1
        assert_eq!(topo[1], "192.0.2.12"); // rail 1, lowest ip
        assert_eq!(topo[2], "192.0.2.13"); // rail 1, next ip
        assert_eq!(topo[3], "198.51.100.99"); // rail 2 last
    }

    #[test]
    fn manifest_filtering_per_rank_and_world2_identity() {
        // Logical paths exactly as model_files() would emit relative to the model dir.
        let logicals = vec![
            "config.json",
            "inference/config.json",
            "rank1/weights.safetensors",
            "rank1/dspark_stage0.safetensors",
            "rank2/weights.safetensors",
            "rank3/weights.safetensors",
            "rank0/weights.safetensors",
        ];

        // world==2 with rank1/ present: rank1 manifest == the pre-P4 set (rank1/* + 2 root files).
        let got = |rank: usize, sharded: bool| -> Vec<&str> {
            logicals.iter().copied().filter(|rel| include_for_rank(rel, rank, sharded)).collect()
        };
        assert_eq!(got(1, true), vec![
            "config.json",
            "inference/config.json",
            "rank1/weights.safetensors",
            "rank1/dspark_stage0.safetensors",
        ]);

        // world==4 with rank1/..rank3/ present: each node gets only its own shard.
        assert_eq!(got(2, true), vec![
            "config.json",
            "inference/config.json",
            "rank2/weights.safetensors",
        ]);
        assert_eq!(got(3, true), vec![
            "config.json",
            "inference/config.json",
            "rank3/weights.safetensors",
        ]);

        // rank0's own shard must never leak into any node manifest.
        assert!(!got(1, true).contains(&"rank0/weights.safetensors"));
        assert!(!got(2, true).contains(&"rank0/weights.safetensors"));
        assert!(!got(3, true).contains(&"rank0/weights.safetensors"));

        // Replicate-if-not-divisible: a rank with no dir gets the whole model.
        let all: Vec<&str> = logicals.iter().copied().filter(|rel| include_for_rank(rel, 2, false)).collect();
        assert_eq!(all.len(), logicals.len());
    }

    #[test]
    fn bulk_negotiate_loopback_tcp_fallback_and_warm_cache_roundtrip() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = std::env::temp_dir().join(format!("vf_ship_rt_{}", std::process::id()));
        let src_dir = base.join("src");
        let cache_dir = base.join("cache");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        crate::opts::set(crate::opt!("tp-cache"), &cache_dir.to_string_lossy());

        // One small blob (< BULK_MIN_BYTES) and one 5 MiB blob (>= BULK_MIN_BYTES) to exercise
        // BulkOffer/BulkReply loopback TCP fallback and multi-blob framing.
        let cfg_bytes = br#"{"model_type":"test"}"#;
        let big_bytes: Vec<u8> = (0..(5 * 1024 * 1024)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        std::fs::write(src_dir.join("config.json"), cfg_bytes).unwrap();
        std::fs::write(src_dir.join("weights.safetensors"), &big_bytes).unwrap();

        let mk_art = |logical: &str, data: &[u8]| -> Artifact {
            let mut h = Sha256::new();
            h.update(data);
            Artifact { logical: logical.into(), hash: hex(&h.finalize()), size: data.len() as u64 }
        };
        let arts = vec![
            mk_art("config.json", cfg_bytes),
            mk_art("weights.safetensors", &big_bytes),
        ];

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = NodeInfo { hostname: "loopback-node".into(), addr };
        let mut cfg = crate::tp::TpConfig::from_opts();
        cfg.world = 2;
        let topo = vec!["127.0.0.1".to_string(), "127.0.0.1".to_string()];

        // Round 1: cold cache -> BulkOffer(enabled=false on loopback) -> TCP ship -> exact SHA-256 assemble.
        let srv1 = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let res = node_handle(stream).unwrap();
            (listener, res)
        });
        let offer1 = head_sync_one(&peer, "vf-test-model", &arts, None).unwrap();
        assert_eq!(offer1.missing.len(), 2, "cold cache must request both blobs");
        let _head_s1 = head_ship(&peer, 1, offer1, &src_dir, &arts, &topo, &cfg, None, None).unwrap();
        let (listener, (assembled1, draft1, cfg1, _node_s1)) = srv1.join().unwrap();
        assert!(draft1.is_none());
        assert_eq!(cfg1.node_rank, 1);
        assert_eq!(std::fs::read(assembled1.join("config.json")).unwrap(), cfg_bytes);
        assert_eq!(std::fs::read(assembled1.join("weights.safetensors")).unwrap(), big_bytes);

        // Round 2: warm cache -> missing is empty -> zero BulkOffer/BulkReply messages, instant Ready.
        let srv2 = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            node_handle(stream).unwrap()
        });
        let offer2 = head_sync_one(&peer, "vf-test-model", &arts, None).unwrap();
        assert!(offer2.missing.is_empty(), "warm cache must need 0 blobs");
        let _head_s2 = head_ship(&peer, 1, offer2, &src_dir, &arts, &topo, &cfg, None, None).unwrap();
        let (assembled2, _, _, _node_s2) = srv2.join().unwrap();
        assert_eq!(assembled2, assembled1);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pack_shard_hashes_validates_index_and_file_sizes() {
        let base = std::env::temp_dir().join(format!("pack_hashes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let idx = br#"{"weight_map":{}}"#;
        let idx_sha = hex(&Sha256::digest(idx));
        std::fs::write(base.join("model.safetensors.index.json"), idx).unwrap();
        std::fs::write(base.join("w.safetensors"), &[1u8; 64]).unwrap();

        let good = serde_json::json!({
            "format": "velogb10-shard-hashes",
            "version": 1,
            "plan_version": crate::shard_plan::PLAN_VERSION,
            "index_sha256": idx_sha,
            "files": { "w.safetensors": { "size": 64, "sha256": "aa".repeat(32) } },
            "segments": { "inner|w8|r1|seg/L00.safetensors": { "size": 128, "sha256": "bb".repeat(32) } }
        });
        std::fs::write(base.join("shard_hashes.json"), serde_json::to_vec(&good).unwrap()).unwrap();
        let loaded = load_pack_shard_hashes(&base).expect("valid shard_hashes.json must load");
        assert_eq!(loaded.segments["inner|w8|r1|seg/L00.safetensors"].size, 128);

        // Wrong file size must reject cleanly.
        let bad_sz = serde_json::json!({
            "format": "velogb10-shard-hashes",
            "version": 1,
            "plan_version": crate::shard_plan::PLAN_VERSION,
            "index_sha256": idx_sha,
            "files": { "w.safetensors": { "size": 65, "sha256": "aa".repeat(32) } }
        });
        std::fs::write(base.join("shard_hashes.json"), serde_json::to_vec(&bad_sz).unwrap()).unwrap();
        assert!(load_pack_shard_hashes(&base).is_none());

        // Wrong index sha must reject cleanly.
        let bad_idx = serde_json::json!({
            "format": "velogb10-shard-hashes",
            "version": 1,
            "plan_version": crate::shard_plan::PLAN_VERSION,
            "index_sha256": "00".repeat(32),
            "files": {}
        });
        std::fs::write(base.join("shard_hashes.json"), serde_json::to_vec(&bad_idx).unwrap()).unwrap();
        assert!(load_pack_shard_hashes(&base).is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cached_stage_list_remove_and_safety_guards() {
        let tmp = std::env::temp_dir().join(format!("stage_cache_ops_{}", std::process::id()));
        let ext = std::env::temp_dir().join(format!("stage_cache_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&ext);
        std::fs::create_dir_all(&ext).unwrap();
        let ext_file = ext.join("nas_config.json");
        std::fs::write(&ext_file, vec![b'x'; 8192]).unwrap();

        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::opts::set(crate::opt!("tp-cache"), &tmp.to_string_lossy());

        // Seed 1 assembled model + 1 referenced blob + 1 orphan blob + 1 tmp.* blob
        let mk_blob = |name: &str, bytes: &[u8]| -> Artifact {
            let mut h = Sha256::new(); h.update(bytes);
            let hash = hex(&h.finalize());
            let p = blob_path(&hash);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, bytes).unwrap();
            Artifact { logical: name.into(), hash, size: bytes.len() as u64 }
        };
        let kept_blob = mk_blob("weights.st", &[1u8; 4096]);
        let orphan_blob = mk_blob("orphan.st", &[2u8; 2048]);
        assemble_model_dir("Qwen4-Test@w2", &[kept_blob.clone()]).unwrap();
        std::fs::write(cache_root().join("blobs/tmp.42.part"), &[3u8; 1024]).unwrap();
        std::fs::write(cache_root().join("hashcache.json"), b"{}").unwrap();

        // Seed all 6 stage/PLE/loader buckets + 1 unknown extra bucket
        std::fs::create_dir_all(tmp.join("stage_v1")).unwrap();
        std::fs::write(tmp.join("stage_v1/kimi31-w8-r1-aaaa.gbstg"), &[0u8; 4096]).unwrap();
        std::fs::write(tmp.join("stage_v1/gemma4-w2-r0-bbbb.gbstg"), &[0u8; 2048]).unwrap();
        std::fs::write(tmp.join("stage_v1/stale.tmp.999"), &[0u8; 512]).unwrap();

        std::fs::create_dir_all(tmp.join("head-rank0/Inkling-2-w2-r0")).unwrap();
        std::fs::write(tmp.join("head-rank0/Inkling-2-w2-r0/moe_L00.tffp5"), &[0u8; 3072]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&ext_file, tmp.join("head-rank0/Inkling-2-w2-r0/config.json")).unwrap();

        std::fs::create_dir_all(tmp.join("naive-load/Naive-N0.5-w4r0L48")).unwrap();
        std::fs::write(tmp.join("naive-load/Naive-N0.5-w4r0L48/layer-00000.bin"), &[0u8; 1024]).unwrap();

        std::fs::create_dir_all(tmp.join("dsv41-load/DeepSeek-V4.1-w8-r0")).unwrap();
        std::fs::write(tmp.join("dsv41-load/DeepSeek-V4.1-w8-r0/seg.bin"), &[0u8; 1024]).unwrap();

        std::fs::create_dir_all(tmp.join("ple_v1")).unwrap();
        let ple_free = tmp.join("ple_v1/qwen4-bf16-1111.gbple");
        let ple_free_meta = tmp.join("ple_v1/qwen4-bf16-1111.meta.json");
        std::fs::write(&ple_free, &[0u8; 2048]).unwrap();
        std::fs::write(&ple_free_meta, r#"{"source":"/models/Qwen4-35B-A3B/model.safetensors"}"#).unwrap();

        let ple_busy = tmp.join("ple_v1/exl3-trellis-2222.gbple");
        let ple_busy_meta = tmp.join("ple_v1/exl3-trellis-2222.meta.json");
        std::fs::write(&ple_busy, &[0u8; 2048]).unwrap();
        std::fs::write(&ple_busy_meta, r#"{"source":"/models/Qwen3.8/ngram.safetensors"}"#).unwrap();

        std::fs::create_dir_all(tmp.join("ergo_stage_v1")).unwrap();
        std::fs::write(tmp.join("ergo_stage_v1/ergo_abc_r1of8.stg"), &[0u8; 1024]).unwrap();
        std::fs::write(tmp.join("ergo_stage_v1/ergo_def_r1of8.stg"), &[0u8; 1024]).unwrap();

        std::fs::create_dir_all(tmp.join("future_cache_v2")).unwrap();
        std::fs::write(tmp.join("future_cache_v2/slab_001.bin"), &[0u8; 512]).unwrap();

        // Hold a shared flock on ple_busy to simulate a live serving process
        #[cfg(target_os = "linux")]
        let _busy_guard = {
            use std::os::unix::io::AsRawFd;
            let f = std::fs::File::open(&ple_busy).unwrap();
            assert_eq!(unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) }, 0);
            f
        };

        // List works cleanly for both --cached-stage-list and --cached-models-list
        list_cached_stage().unwrap();
        list_cached_models().unwrap();

        // Safety refusals
        assert!(remove_cached_stage(&["*"]).is_err());
        assert!(remove_cached_stage(&["*/*"]).is_err());
        assert!(remove_cached_stage(&["../etc"]).is_err());
        assert!(remove_cached_stage(&["/tmp/foo"]).is_err());
        assert!(remove_cached_stage(&["models"]).is_err());
        assert!(remove_cached_stage(&["blobs"]).is_err());
        assert!(remove_cached_stage(&["kim"]).is_err()); // < 4 chars
        let ci_err = remove_cached_stage(&["KIMI31*"]).unwrap_err().to_string();
        assert!(ci_err.contains("case-sensitive"), "{ci_err}");

        // 1. Glob removal removes kimi31* in stage_v1 without touching gemma4*
        remove_cached_stage(&["kimi31*"]).unwrap();
        assert!(!tmp.join("stage_v1/kimi31-w8-r1-aaaa.gbstg").exists());
        assert!(tmp.join("stage_v1/gemma4-w2-r0-bbbb.gbstg").exists());

        // 2. Removing head-rank0 dir preserves external symlink target on NAS
        remove_cached_stage(&["head-rank0/Inkling-2-w2-r0"]).unwrap();
        assert!(!tmp.join("head-rank0/Inkling-2-w2-r0").exists());
        assert!(ext_file.exists(), "external symlink target must never be deleted");

        // 3. Removing ple_v1 item also cleans up its paired .meta.json
        remove_cached_stage(&["qwen4-bf16-1111"]).unwrap();
        assert!(!ple_free.exists());
        assert!(!ple_free_meta.exists(), "paired .meta.json must be removed alongside .gbple");

        // 4. Whole-bucket removal + orphans + tmp
        remove_cached_stage(&["ergo_stage_v1", "orphans", "tmp"]).unwrap();
        assert!(!tmp.join("ergo_stage_v1/ergo_abc_r1of8.stg").exists());
        assert!(!tmp.join("ergo_stage_v1/ergo_def_r1of8.stg").exists());
        assert!(!blob_path(&orphan_blob.hash).exists(), "orphan blob must be reclaimed");
        assert!(blob_path(&kept_blob.hash).exists(), "model-referenced blob must stay");
        assert!(!tmp.join("blobs/tmp.42.part").exists(), "tmp.* blob partial must be reclaimed");
        assert!(!tmp.join("stage_v1/stale.tmp.999").exists(), ".tmp.* stage partial must be reclaimed");

        // 5. remove_all_cached_stage clears remaining unlocked stage/loader/unknown items + hashcache,
        //    skips live flock-locked ple_busy, and keeps models/ + referenced blobs intact!
        remove_all_cached_stage().unwrap();
        assert!(!tmp.join("stage_v1/gemma4-w2-r0-bbbb.gbstg").exists());
        assert!(!tmp.join("naive-load/Naive-N0.5-w4r0L48").exists());
        assert!(!tmp.join("dsv41-load/DeepSeek-V4.1-w8-r0").exists());
        assert!(!tmp.join("future_cache_v2/slab_001.bin").exists());
        assert!(!tmp.join("hashcache.json").exists());
        #[cfg(target_os = "linux")]
        assert!(ple_busy.exists() && ple_busy_meta.exists(), "active flock-locked .gbple must be skipped");
        assert!(tmp.join("models/Qwen4-Test@w2").exists(), "assembled models must be preserved");
        assert!(blob_path(&kept_blob.hash).exists(), "referenced model blobs must be preserved");

        #[cfg(target_os = "linux")]
        drop(_busy_guard);
        // Once unlocked, remove_all_cached_stage reclaims ple_busy too
        remove_all_cached_stage().unwrap();
        assert!(!ple_busy.exists() && !ple_busy_meta.exists());

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&ext);
    }

    #[test]
    #[ignore]
    fn emit_dsv41_exl3_segment_hashes() {
        let model_dir = Path::new("/path/to/models/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw");
        let c = crate::dsv41::load::ship::census_of(model_dir).unwrap();
        let deal = "inner";
        let mut cache = hash_cache_load();
        let mut out = serde_json::Map::new();
        for world in [2usize, 4, 8] {
            let o = crate::dsv41::load::ship::plan_opts(&c, world, deal).unwrap();
            for rank in 1..world {
                let sel = crate::dsv41::load::plan::select(&c, &o, rank).unwrap();
                let (files, _) = crate::dsv41::load::ship::rank_files(&c, model_dir, &o, &sel).unwrap();
                for f in &files {
                    if let crate::shard_plan::PlanSrc::Segment(_) = &f.src {
                        let sz = crate::shard_plan::RankPlan::file_size(f).unwrap();
                        let k = plan_src_key(&f.src).unwrap().unwrap();
                        let sha = match cache.get(&k) {
                            Some(h) => h.clone(),
                            None => {
                                let h = hash_plan_src(&f.src, None).unwrap();
                                cache.insert(k, h.clone());
                                h
                            }
                        };
                        let sk = format!("{deal}|w{world}|r{rank}|{}", f.logical);
                        out.insert(sk, serde_json::json!({ "size": sz, "sha256": sha }));
                    }
                }
            }
        }
        hash_cache_save(&cache);
        std::fs::write("/tmp/dsv41_segments.json", serde_json::to_vec_pretty(&out).unwrap()).unwrap();
    }
