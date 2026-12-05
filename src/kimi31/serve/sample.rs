//! `kimi31::serve::sample` — Full OpenAI sampling over vocab-parallel top-K candidates
//! (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn default_rep_penalty() -> f32 {
    1.0
}

/// SPMD-broadcastable sampling config for probabilistic & penalized DSpark drafting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DsparkSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    pub seed: u64,
}

impl DsparkSampleCfg {
    pub fn to_sample_params(&self) -> SampleParams {
        SampleParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: Some(self.seed),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
        }
    }
}

impl SampleParams {
    /// True when exact argmax (`topk_k = 1`) suffices without gathering 64 candidates per rank.
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature <= 0.0
            && (self.repetition_penalty - 1.0).abs() < 1e-6
            && self.frequency_penalty.abs() < 1e-6
            && self.presence_penalty.abs() < 1e-6
    }

    pub fn required_rank_topk(&self) -> usize {
        if self.is_pure_greedy() {
            1
        } else {
            64
        }
    }

    pub fn has_penalties(&self) -> bool {
        crate::sampler::penalties_active(
            self.repetition_penalty,
            self.frequency_penalty,
            self.presence_penalty,
        )
    }

    /// Copy of `self` with penalties neutralised (used on CPU after GPU `k31_apply_penalties_sparse`
    /// has already applied exact full-vocab penalties to the logits).
    pub fn without_penalties(&self) -> Self {
        Self {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: self.seed,
        }
    }
}

/// Deterministic SplitMix64 PRNG for reproducible seeded sampling.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64);
            t ^ 0xBF58_476D_1CE4_E5B9
        });
        Self { state: s }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// Compute the normalized `(token_id, probability)` distribution over global top-K candidates
/// after applying all OpenAI penalties (`repetition`, `frequency`, `presence`) and filters
/// (`top_k`, `temperature`, `min_p`, `top_p`). Sums to `1.0`.
pub fn candidate_distribution(
    candidates: &[(u32, f32)],
    params: &SampleParams,
    token_counts: &HashMap<u32, u32>,
) -> Vec<(u32, f32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    if params.is_pure_greedy() {
        return vec![(candidates[0].0, 1.0)];
    }

    // 1. Apply repetition / frequency / presence penalties
    let mut adj: Vec<(u32, f32)> = candidates
        .iter()
        .map(|&(id, mut logit)| {
            if let Some(&cnt) = token_counts.get(&id) {
                if cnt > 0 {
                    if (params.repetition_penalty - 1.0).abs() >= 1e-6 && params.repetition_penalty > 0.0 {
                        if logit > 0.0 {
                            logit /= params.repetition_penalty;
                        } else {
                            logit *= params.repetition_penalty;
                        }
                    }
                    if params.frequency_penalty.abs() >= 1e-6 {
                        logit -= params.frequency_penalty * (cnt as f32);
                    }
                    if params.presence_penalty.abs() >= 1e-6 {
                        logit -= params.presence_penalty;
                    }
                }
            }
            (id, logit)
        })
        .collect();

    adj.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.temperature <= 0.0 {
        return vec![(adj[0].0, 1.0)];
    }

    // 2. top_k truncation
    if params.top_k > 0 && params.top_k < adj.len() {
        adj.truncate(params.top_k);
    }

    // 3. Temperature-scaled softmax
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let max_l = adj[0].1;
    let mut probs: Vec<(u32, f32)> = adj
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum_p: f32 = probs.iter().map(|x| x.1).sum();
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return vec![(adj[0].0, 1.0)];
    }
    for x in probs.iter_mut() {
        x.1 /= sum_p;
    }

    // 4. min_p filter (relative to top probability)
    if params.min_p > 0.0 && params.min_p < 1.0 {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|x| x.1 >= thresh);
        if probs.is_empty() {
            return vec![(adj[0].0, 1.0)];
        }
    }

    // 5. top_p (nucleus) filter
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    // 6. Renormalize to sum == 1.0
    let norm: f32 = probs.iter().map(|x| x.1).sum();
    if norm <= 0.0 || !norm.is_finite() {
        return vec![(adj[0].0, 1.0)];
    }
    for x in probs.iter_mut() {
        x.1 /= norm;
    }
    probs
}

/// Draw one token ID from a normalized `(token_id, prob)` distribution.
pub fn sample_from_dist(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    if dist.len() == 1 {
        return dist[0].0;
    }
    let norm: f32 = dist.iter().map(|x| x.1).sum();
    let r = rng.next_f32() * norm;
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    dist.last().map_or(0, |x| x.0)
}

/// Sample one token ID from global top-K `(token_id, raw_logit)` candidates applying all
/// OpenAI penalties (`repetition`, `frequency`, `presence`) and filters (`top_k`, `min_p`, `top_p`, `temperature`).
pub fn sample_from_candidates(
    candidates: &[(u32, f32)],
    params: &SampleParams,
    token_counts: &HashMap<u32, u32>,
    rng: &mut Rng,
) -> u32 {
    if candidates.is_empty() {
        return 0;
    }
    if params.is_pure_greedy() {
        return candidates[0].0;
    }
    let dist = candidate_distribution(candidates, params, token_counts);
    sample_from_dist(&dist, rng)
}

#[inline]
fn prob_of(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter().find(|&&(id, _)| id == tok).map_or(0.0, |&(_, p)| p)
}

/// Exact lossless Leviathan et al. speculative rejection sampling step:
/// - `target_dist`: normalized target distribution `p(v)`
/// - `draft_tok`: proposed draft token `d`
/// - `draft_dist`: proposal distribution `q(v)` (`None` means deterministic `one_hot(draft_tok)`, e.g. `suffix_draft`)
///
/// Returns `Ok(draft_tok)` if accepted (`u < min(1, p(d)/q(d))`), or `Err(replacement)` drawn from
/// exact normalized residual `max(0, p(v) - q(v))`. Marginal distribution equals `p(v)` identically!
pub fn verify_rejection_step(
    target_dist: &[(u32, f32)],
    draft_tok: u32,
    draft_dist: Option<&[(u32, f32)]>,
    rng: &mut Rng,
) -> Result<u32, u32> {
    let p_d = prob_of(target_dist, draft_tok);
    let q_d = match draft_dist {
        Some(qd) => prob_of(qd, draft_tok),
        None => 1.0,
    };
    let accept_p = if q_d > 0.0 { (p_d / q_d).min(1.0) } else { 0.0 };
    if accept_p >= 1.0 || (accept_p > 0.0 && rng.next_f32() < accept_p) {
        return Ok(draft_tok);
    }

    // Residual distribution: r(v) = max(0, p(v) - q(v))
    let mut res: Vec<(u32, f32)> = Vec::with_capacity(target_dist.len());
    let mut res_sum = 0.0f32;
    for &(id, p_v) in target_dist {
        let q_v = match draft_dist {
            Some(qd) => prob_of(qd, id),
            None => if id == draft_tok { 1.0 } else { 0.0 },
        };
        let diff = (p_v - q_v).max(0.0);
        if diff > 0.0 {
            res.push((id, diff));
            res_sum += diff;
        }
    }
    if res_sum > 1e-12 {
        for x in res.iter_mut() {
            x.1 /= res_sum;
        }
        Err(sample_from_dist(&res, rng))
    } else {
        // Float rounding corner when p == q everywhere
        Err(sample_from_dist(target_dist, rng))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_penalties_min_p_and_seed_determinism() {
        let cands = vec![(10u32, 5.0f32), (20, 4.8), (30, 1.0), (40, -2.0)];
        let mut counts = HashMap::new();
        let mut rng = Rng::new(Some(42));

        // Pure greedy picks top-1
        assert_eq!(sample_from_candidates(&cands, &SampleParams::default(), &counts, &mut rng), 10);

        // Presence penalty demotes token 10 below token 20
        counts.insert(10u32, 2);
        let p_pen = SampleParams {
            temperature: 0.0,
            presence_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample_from_candidates(&cands, &p_pen, &counts, &mut rng), 20);

        // min_p = 0.5 eliminates low-prob tokens 30, 40
        let p_minp = SampleParams {
            temperature: 1.0,
            min_p: 0.5,
            seed: Some(7),
            ..Default::default()
        };
        let mut r1 = Rng::new(Some(7));
        let mut r2 = Rng::new(Some(7));
        let s1 = sample_from_candidates(&cands, &p_minp, &HashMap::new(), &mut r1);
        let s2 = sample_from_candidates(&cands, &p_minp, &HashMap::new(), &mut r2);
        assert_eq!(s1, s2);
        assert!(s1 == 10 || s1 == 20);
    }

    #[test]
    fn leviathan_rejection_sampling_preserves_exact_target_distribution() {
        // Test BOTH probabilistic q_draft (DSpark) and deterministic one-hot q (suffix_draft)
        let target = vec![(1u32, 0.50f32), (2, 0.30), (3, 0.15), (4, 0.05)];
        let q_draft = vec![(1u32, 0.35f32), (2, 0.45), (3, 0.10), (4, 0.10)];

        for (label, q_opt) in [("probabilistic_dspark", Some(q_draft.as_slice())), ("deterministic_suffix", None)] {
            let mut rng = Rng::new(Some(12345));
            let n = 100_000usize;
            let mut hist = [0usize; 5];
            for _ in 0..n {
                let d = match q_opt {
                    Some(qd) => sample_from_dist(qd, &mut rng),
                    None => 2u32, // always propose token 2
                };
                let emitted = match verify_rejection_step(&target, d, q_opt, &mut rng) {
                    Ok(t) | Err(t) => t,
                };
                hist[emitted as usize] += 1;
            }
            for &(tok, want_p) in &target {
                let got_p = hist[tok as usize] as f32 / n as f32;
                assert!(
                    (got_p - want_p).abs() < 0.008,
                    "{label}: tok {tok} got {got_p:.4} want {want_p:.4}"
                );
            }
        }
    }
}
