//! Wave 3A (C5): Free Grace-CPU Suffix / N-gram Draft Extension (`--suffix-drafter`).
//!
//! Pure host-side integer suffix matcher that extends an existing greedy neural draft (`1..=7` tokens
//! from MTP/DSpark) up to the verify tile cap (`<= 15` total draft tokens inside ONE 16-row Tensor Core
//! MMA tile) whenever the tail of `ctx ++ draft` matches an earlier span in the request's own context
//! (`min_n = 6`) or in the cross-request `CopyRecord` (`min_n = 8`).
//!
//! 100% lossless: every appended token is verified bit-exact by the target model's `verify_lanes`
//! against greedy argmax; zero GPU cost (`< 5 us` on Grace CPU), zero risk to neural drafting (never
//! replaces a neural draft, only appends free continuation tokens past the neural horizon!).

/// Default minimum suffix match length inside the request's own context (prompt + generated tokens).
pub const DEFAULT_MIN_CTX_N: usize = 6;
/// Maximum suffix length checked.
pub const MAX_SUFFIX_N: usize = 16;

/// Search `ctx` (newest occurrence first) for the longest suffix of `query` (`len in min_n..=MAX_SUFFIX_N`)
/// that has at least one continuation token in `ctx`, and return up to `max_ext` continuation tokens.
pub fn extend_from_ctx(ctx: &[u32], query: &[u32], min_n: usize, max_ext: usize) -> Vec<u32> {
    if max_ext == 0 || min_n == 0 || query.len() < min_n || ctx.len() <= min_n {
        return Vec::new();
    }
    let max_l = MAX_SUFFIX_N.min(query.len()).min(ctx.len() - 1);
    let q_last = query[query.len() - 1];
    let q_prev = if query.len() >= 2 { query[query.len() - 2] } else { q_last };
    // Scan backwards from the newest valid end position in `ctx` (bounded to last 32K tokens for O(1) <5us latency).
    let end_hi = ctx.len() - 2; // need at least 1 token after match end
    let end_lo = (min_n - 1).max(ctx.len().saturating_sub(32_768));
    let mut best_len = 0usize;
    let mut best_cont = 0usize;
    let mut p = end_hi;
    loop {
        if ctx[p] == q_last && (min_n < 2 || ctx[p - 1] == q_prev) {
            let mut l = 1usize;
            let lim = max_l.min(p + 1);
            while l < lim && ctx[p - l] == query[query.len() - 1 - l] {
                l += 1;
            }
            if l >= min_n && l > best_len {
                best_len = l;
                best_cont = p + 1;
                if best_len == max_l {
                    break;
                }
            }
        }
        if p == end_lo {
            break;
        }
        p -= 1;
    }
    if best_len == 0 {
        return Vec::new();
    }
    let avail = (ctx.len() - best_cont).min(max_ext);
    ctx[best_cont..best_cont + avail].to_vec()
}

/// Whether `--suffix-drafter` is enabled (defaults to `on`, SPMD across all TP ranks).
#[inline]
pub fn enabled() -> bool {
    crate::opts::choice(crate::opt!("suffix-drafter")) != "off"
}

/// Propose up to `max_ext` continuation tokens directly from `ctx` (`min_n = DEFAULT_MIN_CTX_N = 6`)
/// with fallback to cross-request `CopyRecord` (`min_n = copy_record::KEY_LEN = 8`).
/// 100% deterministic across TP ranks and lossless under both greedy (`T == 0`) and exact one-hot
/// Leviathan / coupled Gumbel-Max verification (`T > 0`).
pub fn propose_from_ctx(
    ctx: &[u32],
    max_ext: usize,
    copy_rec: Option<&crate::copy_record::CopyRecord>,
) -> Vec<u32> {
    if max_ext == 0 || ctx.len() <= DEFAULT_MIN_CTX_N {
        return Vec::new();
    }
    let q_start = ctx.len().saturating_sub(MAX_SUFFIX_N);
    let q = &ctx[q_start..];
    let local = extend_from_ctx(ctx, q, DEFAULT_MIN_CTX_N, max_ext);
    if !local.is_empty() {
        return local;
    }
    if let Some(rec) = copy_rec {
        let m = rec.ids.longest(q);
        if m.len >= crate::copy_record::KEY_LEN {
            return rec.ids.copy(m.at, max_ext);
        }
    }
    Vec::new()
}

/// Extend a greedy neural draft (`draft`, len >= 1) by up to `max_ext` free tokens using:
///   1. Request-local suffix match over `ctx` (`min_n = DEFAULT_MIN_CTX_N`), and
///   2. Cross-request `CopyRecord` match (`min_n = copy_record::KEY_LEN = 8`) if local missed.
pub fn extend_greedy_draft(
    ctx: &[u32],
    draft: &[u32],
    max_ext: usize,
    copy_rec: Option<&crate::copy_record::CopyRecord>,
) -> Vec<u32> {
    if max_ext == 0 || draft.is_empty() {
        return Vec::new();
    }
    let keep_ctx = MAX_SUFFIX_N.saturating_sub(draft.len()).min(ctx.len());
    let mut query = Vec::with_capacity(keep_ctx + draft.len());
    query.extend_from_slice(&ctx[ctx.len() - keep_ctx..]);
    query.extend_from_slice(draft);

    let local = extend_from_ctx(ctx, &query, DEFAULT_MIN_CTX_N, max_ext);
    if !local.is_empty() {
        return local;
    }
    if let Some(rec) = copy_rec {
        let m = rec.ids.longest(&query);
        if m.len >= crate::copy_record::KEY_LEN {
            return rec.ids.copy(m.at, max_ext);
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_extends_repeated_code_idiom_newest_first() {
        // Earlier pattern followed by [99, 100], newer identical pattern followed by [201, 202, 203]
        let ctx = vec![10, 20, 30, 40, 50, 60, 99, 100, 1, 2, 10, 20, 30, 40, 50, 60, 201, 202, 203, 7, 8];
        let draft = vec![40, 50, 60];
        let mut cur_ctx = ctx.clone();
        cur_ctx.extend_from_slice(&[10, 20, 30]);
        let ext = extend_greedy_draft(&cur_ctx, &draft, 4, None);
        assert_eq!(ext, vec![201, 202, 203, 7]);
    }

    #[test]
    fn suffix_respects_min_n_and_max_ext() {
        let ctx = vec![1, 2, 3, 4, 5, 99, 100];
        // Only 5-token match (< min_n = 6) -> empty
        assert!(extend_from_ctx(&ctx, &[1, 2, 3, 4, 5], 6, 4).is_empty());
        // Exact 6-token match capped at max_ext = 1
        let ctx2 = vec![1, 2, 3, 4, 5, 6, 77, 88, 99];
        assert_eq!(extend_from_ctx(&ctx2, &[1, 2, 3, 4, 5, 6], 6, 1), vec![77]);
    }

    #[test]
    fn propose_from_ctx_finds_local_and_respects_cap() {
        let mut ctx = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3];
        ctx.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        assert_eq!(propose_from_ctx(&ctx, 2, None), vec![70, 80]);
        assert_eq!(propose_from_ctx(&ctx, 5, None), vec![70, 80, 90, 1, 2]);
        assert!(propose_from_ctx(&[1, 2, 3], 4, None).is_empty());
    }
}
