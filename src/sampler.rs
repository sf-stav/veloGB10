use rand::Rng;

/// Token sampler supporting greedy and top-p sampling
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temperature: 0.0, // Greedy by default
            top_p: 0.9,
            top_k: 50,
        }
    }
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: usize) -> Self {
        Self {
            temperature,
            top_p: if top_p <= 0.0 { 1.0 } else { top_p },
            top_k: if top_k == 0 { usize::MAX } else { top_k },
        }
    }

    pub fn sample(&self, logits: &[f32]) -> u32 {
        sample(logits, self.temperature, self.top_k, self.top_p)
    }
}

/// The batched GPU samplers of the NVFP4/bf16 family (`sample_b`, `sample_f32_b`, `sample_prob_b`
/// and `spec_verify_b` in kernels/gpu_batch.cu) rank at most this many candidates per row (their
/// `SAMPLE_K_MAX`) and clamp a `top_k` below 1 to 1, i.e. to the argmax.
pub const GPU_SAMPLE_K_MAX: usize = 64;

/// `top_k` as the batched GPU samplers must receive it (TOPKM1, the PR #29 follow-up). A request's
/// 0 — "no top-k truncation", sent as 0 or as a negative value the server maps to 0 — and any value
/// above the kernels' candidate limit both become that limit, the widest law the kernels can draw
/// from. Before, 0 reached the kernels' own `topk < 1 -> 1` clamp and "no truncation" was served
/// as greedy. The CPU sampler (`sample`) takes the request's value unchanged: it handles 0 and
/// k >= vocabulary exactly. Callers count and say once per boot when the cap applies
/// (`velogb10_top_k_capped_total`).
pub fn gpu_top_k(top_k: usize) -> i32 {
    if top_k == 0 || top_k > GPU_SAMPLE_K_MAX { GPU_SAMPLE_K_MAX as i32 } else { top_k as i32 }
}

/// Whether `gpu_top_k` changes the request's value (the cap applies): a sampled request (the
/// caller excludes greedy and top_k 1, which never reach the sampler) asking for 0 or more than
/// the kernels' limit.
pub fn gpu_top_k_capped(top_k: usize) -> bool {
    top_k == 0 || top_k > GPU_SAMPLE_K_MAX
}

/// Greedy argmax.
pub fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

/// Full sampling: temperature → top-k → softmax → min_p → top-p (nucleus) → multinomial.
/// temperature=0 → greedy argmax.
pub fn sample(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> u32 {
    sample_with_min_p(logits, temperature, top_k, top_p, 0.0)
}

/// Full sampling with `min_p` threshold (`p_i >= min_p * p_max`, always keeping top-1):
/// temperature → top-k → softmax → min_p → top-p (nucleus) → multinomial.
pub fn sample_with_min_p(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> u32 {
    let v = logits.len();
    if v == 0 { return 0; }
    if temperature < 1e-6 || top_k == 1 {
        return argmax(logits);
    }

    let inv_temp = 1.0 / temperature;

    // Top-k: find indices of the k largest logits (O(n) via partition). 0 means no truncation.
    let k = if top_k == 0 { v } else { top_k.min(v) };
    let mut indices: Vec<usize> = (0..v).collect();
    if k < v {
        indices.select_nth_unstable_by(k, |&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    }
    // indices[0..k] are the top-k token indices

    // Temperature-scaled unnormalized weights over top-k (max weight == 1.0)
    let max_logit = indices[..k].iter().map(|&i| logits[i] * inv_temp)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = indices[..k].iter().map(|&i| {
        (i, (logits[i] * inv_temp - max_logit).exp())
    }).collect();
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // min_p: drop tokens with p_i < min_p * p_max (since probs[0] == 1.0, weight < min_p); always keep index 0.
    let kept_len = if min_p > 0.0 {
        let floor = probs[0].1 * min_p;
        probs.iter().take_while(|(_, p)| *p >= floor).count().max(1)
    } else {
        probs.len()
    };
    let kept = &mut probs[..kept_len];
    let sum: f32 = kept.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 { return kept[0].0 as u32; }
    for (_, p) in kept.iter_mut() { *p /= sum; }

    // Top-p (nucleus): keep smallest prefix with cumsum >= top_p
    let mut cumsum = 0.0f32;
    let cutoff = kept.iter().position(|(_, p)| {
        cumsum += p;
        cumsum >= top_p
    }).unwrap_or(kept.len() - 1);
    let nucleus = &kept[..=cutoff];

    // Renormalize and sample
    let nuc_sum: f32 = nucleus.iter().map(|(_, p)| *p).sum();
    let mut rng = rand::thread_rng();
    let r = rng.gen_range(0.0..nuc_sum);
    let mut acc = 0.0f32;
    for &(idx, p) in nucleus {
        acc += p;
        if r < acc { return idx as u32; }
    }
    nucleus[nucleus.len() - 1].0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_zero_keeps_full_vocab() {
        let logits = [0.1f32, 2.0, -1.0, 0.5];
        for _ in 0..64 {
            assert!((sample(&logits, 0.7, 0, 1.0) as usize) < logits.len());
        }
    }

    #[test]
    fn top_k_at_or_above_vocab_len() {
        let logits = [0.1f32, 2.0, -1.0, 0.5];
        for k in [4usize, 5, usize::MAX] {
            for _ in 0..16 {
                assert!((sample(&logits, 0.7, k, 0.9) as usize) < logits.len());
            }
        }
    }

    #[test]
    fn top_k_one_is_argmax() {
        let logits = [0.1f32, 2.0, -1.0, 0.5];
        assert_eq!(sample(&logits, 0.7, 1, 0.9), 1);
    }

    #[test]
    fn min_p_filters_sub_threshold_tokens() {
        // Token 0: logit 4.0 (weight 1.0)
        // Token 1: logit 3.0 (weight e^-1 ≈ 0.368)
        // Token 2: logit 0.0 (weight e^-4 ≈ 0.018)
        let logits = [4.0f32, 3.0, 0.0];
        // min_p = 0.2 keeps {0, 1}, NEVER emits 2.
        for _ in 0..256 {
            let tok = sample_with_min_p(&logits, 1.0, 0, 1.0, 0.2);
            assert!(tok == 0 || tok == 1, "min_p=0.2 must exclude token 2 (got {tok})");
        }
        // min_p = 0.5 keeps ONLY token 0 (0.368 < 0.5).
        for _ in 0..64 {
            assert_eq!(sample_with_min_p(&logits, 1.0, 0, 1.0, 0.5), 0);
        }
        // min_p = 1.0 always keeps top-1.
        assert_eq!(sample_with_min_p(&logits, 1.0, 0, 1.0, 1.0), 0);
    }
}

/// True when any OpenAI repetition/frequency/presence penalty is non-default.
#[inline]
pub fn penalties_active(rep: f32, freq: f32, pres: f32) -> bool {
    (rep - 1.0).abs() > 1e-6 || freq.abs() > 1e-6 || pres.abs() > 1e-6
}

/// Sparse per-row `(row, global_tok_id, count)` OpenAI penalty table for GPU penalty kernels.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SparsePenalties {
    pub rows: usize,
    pub entries: Vec<(u16, u32, u32)>,
    pub rep: Vec<f32>,
    pub freq: Vec<f32>,
    pub pres: Vec<f32>,
}

/// Build a sparse `(row, global_tok_id, count)` penalty table across one or more decode/verify segments.
/// Each segment is `(gen_toks_so_far, verify_toks, rep_penalty, freq_penalty, pres_penalty)`.
/// Row `0` of a segment has history `gen_toks_so_far`; row `j > 0` adds `verify_toks[1..=j]` incrementally,
/// keeping multi-row speculative verify 100% token-for-token identical to plain non-speculative decoding.
/// Returns `None` with zero allocation when no segment has active penalties or no generated tokens exist.
pub fn build_sparse_penalties(segs: &[(&[u32], &[u32], f32, f32, f32)]) -> Option<SparsePenalties> {
    if !segs.iter().any(|(_, _, r, f, p)| penalties_active(*r, *f, *p)) {
        return None;
    }
    let rows: usize = segs.iter().map(|(_, vt, _, _, _)| vt.len()).sum();
    if rows == 0 {
        return None;
    }
    let mut entries: Vec<(u16, u32, u32)> = Vec::new();
    let mut rep = Vec::with_capacity(rows);
    let mut freq = Vec::with_capacity(rows);
    let mut pres = Vec::with_capacity(rows);
    let mut row_idx = 0usize;
    for &(gen, vt, r, f, p) in segs {
        let active = penalties_active(r, f, p);
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        if active {
            for &tok in gen {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
        for (j, &tok_in) in vt.iter().enumerate() {
            if active && j > 0 {
                *counts.entry(tok_in).or_insert(0) += 1;
            }
            rep.push(r);
            freq.push(f);
            pres.push(p);
            if active {
                for (&tid, &cnt) in &counts {
                    entries.push((row_idx as u16, tid, cnt));
                }
            }
            row_idx += 1;
        }
    }
    if entries.is_empty() {
        return None;
    }
    Some(SparsePenalties { rows, entries, rep, freq, pres })
}

/// Apply sparse penalties on CPU to a contiguous `[rows, vocab]` slice (reference oracle + CPU fallback).
pub fn apply_sparse_penalties_cpu(logits: &mut [f32], vocab: usize, sp: &SparsePenalties) {
    for &(r, tid, cnt) in &sp.entries {
        let row = r as usize;
        let col = tid as usize;
        if row < sp.rows && col < vocab {
            let idx = row * vocab + col;
            let mut l = logits[idx];
            let rep = sp.rep[row];
            if rep != 1.0 {
                l = if l > 0.0 { l / rep } else { l * rep };
            }
            l -= sp.freq[row] * (cnt as f32) + sp.pres[row];
            logits[idx] = l;
        }
    }
}

/// Parse and validate OpenAI `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty` from JSON.
pub fn parse_min_p_and_penalties(v: &serde_json::Value) -> Result<(f32, f32, f32, f32), String> {
    let read = |k: &str, def: f32| -> Result<f32, String> {
        match v.get(k) {
            None | Some(serde_json::Value::Null) => Ok(def),
            Some(x) => x.as_f64()
                .filter(|n| n.is_finite())
                .map(|n| n as f32)
                .ok_or_else(|| format!("'{k}' must be a finite number")),
        }
    };
    let min_p = read("min_p", 0.0)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err("'min_p' must be in [0, 1]".into());
    }
    let rep = read("repetition_penalty", 1.0)?;
    if !(rep > 0.0) {
        return Err("'repetition_penalty' must be > 0".into());
    }
    let freq = read("frequency_penalty", 0.0)?;
    let pres = read("presence_penalty", 0.0)?;
    Ok((min_p, rep, freq, pres))
}

#[cfg(test)]
mod gpu_top_k_tests {
    use super::*;

    #[test]
    fn zero_and_negative_mapped_zero_become_the_kernel_limit_not_argmax() {
        assert_eq!(gpu_top_k(0), GPU_SAMPLE_K_MAX as i32);
        assert!(gpu_top_k_capped(0));
    }

    #[test]
    fn values_inside_the_limit_pass_unchanged() {
        for k in [1usize, 2, 20, 63, 64] {
            assert_eq!(gpu_top_k(k), k as i32, "top_k {k}");
            assert!(!gpu_top_k_capped(k), "top_k {k}");
        }
    }

    #[test]
    fn values_above_the_limit_are_capped_at_it() {
        for k in [65usize, 248320, 248321, u32::MAX as usize, usize::MAX] {
            assert_eq!(gpu_top_k(k), GPU_SAMPLE_K_MAX as i32, "top_k {k}");
            assert!(gpu_top_k_capped(k), "top_k {k}");
        }
    }

    #[test]
    fn the_kernel_limit_matches_gpu_batch_cu() {
        let cu = src_text!("kernels/gpu_batch");
        let line = cu.lines().find(|l| l.starts_with("#define SAMPLE_K_MAX ")).expect("SAMPLE_K_MAX in gpu_batch.cu");
        assert_eq!(line.trim_end(), format!("#define SAMPLE_K_MAX {GPU_SAMPLE_K_MAX}"));
    }

    #[test]
    fn sparse_penalties_incremental_verify_rows_and_validation() {
        // Default penalties => None (zero alloc)
        assert!(build_sparse_penalties(&[(&[1, 2], &[3, 4], 1.0, 0.0, 0.0)]).is_none());
        // Multi-row verify segment: gen=[10, 10], verify=[anchor=20, d0=10, d1=30]
        // Row 0 sees {10:2}; Row 1 sees {10:3}; Row 2 sees {10:3, 30:1}.
        let sp = build_sparse_penalties(&[(&[10, 10], &[20, 10, 30], 2.0, 0.5, 0.25)]).unwrap();
        assert_eq!(sp.rows, 3);
        let mut logits = vec![4.0f32; 3 * 40];
        logits[10] = -2.0; // negative logit tests repetition_penalty multiply
        apply_sparse_penalties_cpu(&mut logits, 40, &sp);
        // Row 0, tid 10: -2.0 * 2.0 - 0.5*2 - 0.25 = -5.25
        assert!((logits[10] - (-5.25)).abs() < 1e-6, "got {}", logits[10]);
        // Row 1, tid 10: 4.0 / 2.0 - 0.5*3 - 0.25 = 0.25
        assert!((logits[40 + 10] - 0.25).abs() < 1e-6, "got {}", logits[40 + 10]);
        // Row 2, tid 30: 4.0 / 2.0 - 0.5*1 - 0.25 = 1.25
        assert!((logits[80 + 30] - 1.25).abs() < 1e-6, "got {}", logits[80 + 30]);
        // Validation checks
        assert_eq!(parse_min_p_and_penalties(&serde_json::json!({})).unwrap(), (0.0, 1.0, 0.0, 0.0));
        assert_eq!(
            parse_min_p_and_penalties(&serde_json::json!({"min_p": 0.05, "repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": 0.3})).unwrap(),
            (0.05, 1.1, 0.2, 0.3)
        );
        assert!(parse_min_p_and_penalties(&serde_json::json!({"min_p": 1.5})).is_err());
        assert!(parse_min_p_and_penalties(&serde_json::json!({"repetition_penalty": 0.0})).is_err());
    }
}
