//! Unit tests (module `df2_carry`) moved out of the old inline block; text unchanged.

    use super::df2_carry_ok;

    const ON: bool = true;
    const DF2: bool = true;
    const SLOT_A: usize = 0;
    const SLOT_B: usize = 1;
    /// The real guard (frontier term active). `len_only` is the diagnostics instrument.
    const FULL: bool = false;

    /// The natural multi-turn flow: turn 1 ran to frontier N = 2240; turn 2's prompt is that
    /// whole sequence plus the client's next message (plen = 2440).
    #[test]
    fn multi_turn_carries() {
        assert!(df2_carry_ok(ON, DF2, 2048, 2440, SLOT_A, Some(SLOT_A), 2240, FULL));
    }

    /// Short prompts whose ring never wrapped (`ring_len <= RING = 2048`) have every row `[0, reuse)`
    /// intact even when `plen < ring_len` (e.g., short retries / re-sends), so carry is 100% exact.
    #[test]
    fn short_unwrapped_prompt_carries() {
        assert!(df2_carry_ok(ON, DF2, 512, 600, SLOT_A, Some(SLOT_A), 900, FULL));
    }

    /// Turn 2's prompt is SHORTER than turn 1's frontier: the rows the draft needs are exactly
    /// the ones the generation has already overwritten. Must refuse. THIS is the case the
    /// frontier term exists for -- and the case `len_only` wrongly allows.
    #[test]
    fn frontier_past_prompt_refused() {
        assert!(!df2_carry_ok(ON, DF2, 2048, 2200, SLOT_A, Some(SLOT_A), 2240, FULL));
    }

    /// Negative-control instrument check (SPEC §7 gate 7): with the frontier term dropped the
    /// SAME state is accepted, which is what lets the gate force a known-bad carry.
    #[test]
    fn len_only_instrument_admits_the_bad_carry() {
        assert!(df2_carry_ok(ON, DF2, 2048, 2200, SLOT_A, Some(SLOT_A), 2240, true));
    }

    /// §5 hazard: slot A once ran the drafter at 3000, then slot B clobbered the ring. The
    /// per-slot length for A still says 3000, so a LENGTH-ONLY check (DSpark's shape) would carry
    /// here and feed the draft slot B's rows. The identity guard refuses.
    #[test]
    fn stale_ring_from_another_slot_refused() {
        assert!(!df2_carry_ok(ON, DF2, 2048, 2600, SLOT_A, Some(SLOT_B), 3000, FULL));
    }

    /// Cold start: `reuse == 0` never carries (the lane primes from 0).
    #[test]
    fn cold_never_carries() {
        assert!(!df2_carry_ok(ON, DF2, 0, 2600, SLOT_A, Some(SLOT_A), 3000, FULL));
    }

    /// Unproven ring identity (reset / failed prime) refuses even when the length looks right.
    #[test]
    fn unproven_identity_refused() {
        assert!(!df2_carry_ok(ON, DF2, 2048, 2600, SLOT_A, None, 3000, FULL));
    }

    /// The ring must have covered the reused prefix.
    #[test]
    fn reuse_past_frontier_refused() {
        assert!(!df2_carry_ok(ON, DF2, 2500, 2600, SLOT_A, Some(SLOT_A), 2400, FULL));
    }

    /// Flag OFF is today's behaviour exactly: never carry, whatever the state says.
    #[test]
    fn flag_off_never_carries() {
        assert!(!df2_carry_ok(false, DF2, 2048, 2440, SLOT_A, Some(SLOT_A), 2240, FULL));
    }

    /// Non-DFlash2 source never carries.
    #[test]
    fn non_df2_source_never_carries() {
        assert!(!df2_carry_ok(ON, false, 2048, 2440, SLOT_A, Some(SLOT_A), 2240, FULL));
    }

    /// Two-tier ring retention: a long prompt (> 8,192 tokens) must keep early multi-scale anchors
    /// (512, 1024, 2048, 4096, 8192) intact while rolling tail slots cover the trailing 4,096 tokens.
    #[test]
    fn two_tier_ring_retains_anchors_and_tail() {
        use super::admission::pick_ring_slot_idx;
        use super::{RING_CKPT_K, RING_CKPT_STRIDE};
        let mut lens = vec![0usize; RING_CKPT_K];
        let mut cursor = 0usize;
        for w in (RING_CKPT_STRIDE..=12800).step_by(RING_CKPT_STRIDE) {
            let j = pick_ring_slot_idx(w, &lens, &mut cursor);
            lens[j] = w;
        }
        // Early multi-scale anchors must survive past 12,800 tokens (system-prompt prefix hits!)
        for anchor in [512, 1024, 2048, 4096, 8192] {
            assert!(lens.contains(&anchor), "missing anchor {anchor} in {lens:?}");
        }
        // Rolling tail must keep exact 512-token granularity at the frontier
        for tail in [9728, 10240, 10752, 11264, 11776, 12288, 12800] {
            assert!(lens.contains(&tail), "missing tail {tail} in {lens:?}");
        }
        // A follow-up sharing 2,411 tokens after a 12,928-token prompt hits 2,048 instead of 0!
        let best_2k = lens.iter().copied().filter(|&r| r > 0 && r <= 2411).max();
        assert_eq!(best_2k, Some(2048));
    }

    /// Multi-slot miss allocation must use empty slots first (in ascending id order) and then
    /// evict LRU (index 0), rather than `free_slots.pop()` which evicted MRU slot 0 on every
    /// unrelated request (e.g. title-gen / summary / 2nd chat) while slots 1..N sat empty.
    #[test]
    fn pick_miss_slot_uses_empty_then_lru_when_prefix_cache_on() {
        use super::admission::pick_miss_slot;
        let mut free: Vec<usize> = (0..4).rev().collect(); // [3, 2, 1, 0]
        let mut cache: Vec<Vec<u32>> = vec![Vec::new(); 4];

        // Cold boot: allocates 0, finishes (push 0), then unrelated miss gets 1 (not 0!).
        let s0 = pick_miss_slot(&mut free, &cache, true).unwrap();
        assert_eq!(s0, 0);
        cache[0] = vec![1, 2, 3];
        free.push(0);

        let s1 = pick_miss_slot(&mut free, &cache, true).unwrap();
        assert_eq!(s1, 1);
        cache[1] = vec![9, 9];
        free.push(1);

        // Hit on slot 0 refreshes slot 0 to MRU (back of free_slots).
        let idx0 = free.iter().position(|&s| s == 0).unwrap();
        free.remove(idx0);
        free.push(0);

        // Fill remaining empty slots 2 and 3.
        let s2 = pick_miss_slot(&mut free, &cache, true).unwrap();
        assert_eq!(s2, 2);
        cache[2] = vec![4, 5];
        free.push(2);

        let s3 = pick_miss_slot(&mut free, &cache, true).unwrap();
        assert_eq!(s3, 3);
        cache[3] = vec![6, 7];
        free.push(3);

        // Now all 4 slots are populated; free_slots = [1, 0, 2, 3]. Miss must evict LRU = 1!
        let evict = pick_miss_slot(&mut free, &cache, true).unwrap();
        assert_eq!(evict, 1);

        // With prefix_cache == false, keep LIFO pop() behavior.
        let mut free_off: Vec<usize> = (0..4).rev().collect();
        assert_eq!(pick_miss_slot(&mut free_off, &cache, false), Some(0));
    }

    /// Phase P3: Zero-split in-chunk 512-grid snapshot planning must capture every multi-scale
    /// anchor (512..131072) plus the rolling 7-slot 512-stride tail inside full 8K windows,
    /// deduplicating rolling slots written multiple times within the same 8K chunk.
    #[test]
    fn plan_in_chunk_snaps_covers_anchors_and_tail_in_8k_chunks() {
        use super::admission::{pick_ring_slot_idx, plan_in_chunk_ring_snaps};
        use super::{RING_CKPT_K, RING_CKPT_STRIDE};

        // 1. Single 2,222-token chunk must capture every 512-grid point (anchors 512, 1024, 2048
        //    plus rolling tail 1536) inside the chunk with zero chunk splitting!
        let lens0 = vec![0usize; RING_CKPT_K];
        let (snaps_2k, lens_2k, _) = plan_in_chunk_ring_snaps(0, 2222, 100, &lens0, 0, RING_CKPT_STRIDE);
        let rels: Vec<usize> = snaps_2k.iter().map(|&(rl, _)| rl).collect();
        assert_eq!(rels, vec![512, 1024, 1536, 2048]);
        assert!(lens_2k.contains(&512) && lens_2k.contains(&1024) && lens_2k.contains(&1536) && lens_2k.contains(&2048));

        // 2. Full 209,336-token document processed in pure 8,192-token chunks.
        let mut lens = vec![0usize; RING_CKPT_K];
        let mut cursor = 0usize;
        let plen = 209_336usize;
        let mut w0 = 0usize;
        while w0 < plen {
            let w1 = (w0 + 8192).min(plen);
            let (snaps, nl, nc) = plan_in_chunk_ring_snaps(w0, w1, 200, &lens, cursor, RING_CKPT_STRIDE);
            // Strictly sorted, strictly interior, 32-aligned, <= RING_CKPT_K slots per 8K chunk
            assert!(snaps.len() <= RING_CKPT_K);
            assert!(snaps.windows(2).all(|w| w[0].0 < w[1].0));
            assert!(snaps.iter().all(|&(rl, _)| rl > 0 && rl < (w1 - w0) && rl % 32 == 0));
            lens = nl;
            cursor = nc;
            if w1 % RING_CKPT_STRIDE == 0 {
                let j = pick_ring_slot_idx(w1, &lens, &mut cursor);
                lens[j] = w1;
            }
            w0 = w1;
        }
        for anchor in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] {
            assert!(lens.contains(&anchor), "missing anchor {anchor} after 209K 8K-chunk sweep: {lens:?}");
        }
        // Rolling tail must include 208,896 (within 512 tokens of 209,336 -> FrontierReplay bridges!)
        assert!(lens.contains(&208_896), "missing 208896 rolling tail in {lens:?}");
        assert!(plen - 208_896 < RING_CKPT_STRIDE);
    }
