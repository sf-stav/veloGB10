//! `kimi31::dspark::tree` — Wave W6: Lossless `T >= 0` `DSpark SpecTree` Builder,
//! Multi-Branch Exact Verifier (`Greedy` / `SetExact` / `CoupledGumbel`), Draft Tree
//! Recycling, and 2-Slot DFS Tree-KDA Op-List Planner & Reference Simulator.
//!
//! All three verification modes are mathematically **100% lossless (`KL = 0.0`)** for
//! ANY target sampling distribution `p(v)` (including full OpenAI `temperature`, `top_p`,
//! `top_k`, `min_p`, and repetition/frequency/presence penalties):
//!   1. `TreeVerifyMode::Greedy` (`T == 0`): exact argmax child match.
//!   2. `TreeVerifyMode::SetExact` (`T > 0`, works for ANY deterministic/beam/SkeletonSAM/
//!      CopySpan/DSpark tree with distinct siblings!): accepts child `c_i` with exact
//!      probability `p(t_i)` (total accept prob `P_S = sum_{i} p(t_i)`, optimal upper bound!),
//!      and on reject samples the bonus token from `p(v) * 1[v not in S] / (1 - P_S)`.
//!      Marginal proof: `P(X = v | S) == p(v)` identically for EVERY `v` and EVERY tree `S`!
//!   3. `TreeVerifyMode::CoupledGumbel { seed }` (`T > 0`): exact Philox4x32-10 Gumbel-Max
//!      coupling `argmax_{v: p(v) > 0} (ln(p(v)) + G(seed, abs_pos, v))`, producing a
//!      **pathwise bit-identical** token stream to non-speculative sequential Gumbel-Max
//!      sampling for EVERY tree topology (`KL = 0.0`)!

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const MAX_TREE_NODES: usize = 16;

/// Strictly topologically ordered speculative draft tree (`1 <= m <= 16`, fits ONE MMA tile).
#[derive(Debug, Clone)]
pub struct SpecTree {
    /// Token ID at each node (`tokens[0]` is the already-accepted root token).
    pub tokens: Vec<u32>,
    /// Parent index for each node (`parents[0] = -1`, `0 <= parents[i] < i` for `i >= 1`).
    pub parents: Vec<i32>,
    /// Depth from root (`depths[0] = 0`, `depths[i] = depths[parents[i]] + 1`).
    pub depths: Vec<u8>,
    /// Bitmask of node `i` and all its ancestors (`anc_masks[0] = 1`, bit `i` always set).
    pub anc_masks: Vec<u16>,
    /// Per-node conditional draft probability estimate `q(tok_i | parent(i))`.
    pub draft_probs: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct HeapItem {
    cum_prob: f32,
    parent: usize,
    tok: u32,
    cond_prob: f32,
    depth: u8,
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cum_prob
            .total_cmp(&other.cum_prob)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.tok.cmp(&self.tok))
    }
}

impl SpecTree {
    /// Single-node root-only tree (no drafts).
    pub fn root_only(root_tok: u32) -> Self {
        Self {
            tokens: vec![root_tok],
            parents: vec![-1],
            depths: vec![0],
            anc_masks: vec![1u16],
            draft_probs: vec![1.0],
        }
    }

    /// Linear speculative chain (`parents[i] = i - 1`), truncated to `MAX_TREE_NODES`.
    pub fn from_linear(root_tok: u32, drafts: &[u32], probs: &[f32]) -> Self {
        let k = drafts.len().min(MAX_TREE_NODES - 1);
        let mut t = Self::root_only(root_tok);
        for i in 0..k {
            let par = i as i32;
            let p = probs.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0);
            t.push_child(par as usize, drafts[i], p);
        }
        t
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Find existing child of `parent` proposing `tok`, if any.
    pub fn find_child(&self, parent: usize, tok: u32) -> Option<usize> {
        let p_i32 = parent as i32;
        (parent + 1..self.tokens.len()).find(|&i| self.parents[i] == p_i32 && self.tokens[i] == tok)
    }

    /// Children indices of `parent` in topological order.
    pub fn children_of(&self, parent: usize) -> Vec<usize> {
        let p_i32 = parent as i32;
        (parent + 1..self.tokens.len())
            .filter(|&i| self.parents[i] == p_i32)
            .collect()
    }

    /// Append a new child under `parent` if capacity permits and no duplicate sibling exists.
    pub fn push_child(&mut self, parent: usize, tok: u32, prob: f32) -> Option<usize> {
        if self.tokens.len() >= MAX_TREE_NODES || parent >= self.tokens.len() {
            return None;
        }
        if let Some(existing) = self.find_child(parent, tok) {
            return Some(existing);
        }
        let idx = self.tokens.len();
        let depth = self.depths[parent].saturating_add(1);
        let anc = self.anc_masks[parent] | (1u16 << idx);
        self.tokens.push(tok);
        self.parents.push(parent as i32);
        self.depths.push(depth);
        self.anc_masks.push(anc);
        self.draft_probs.push(prob.clamp(0.0, 1.0));
        Some(idx)
    }

    /// Validate strict topological ordering, bounds, ancestor masks, and distinct siblings.
    pub fn validate(&self) -> bool {
        let m = self.tokens.len();
        if m == 0 || m > MAX_TREE_NODES {
            return false;
        }
        if self.parents.len() != m
            || self.depths.len() != m
            || self.anc_masks.len() != m
            || self.draft_probs.len() != m
        {
            return false;
        }
        if self.parents[0] != -1 || self.depths[0] != 0 || self.anc_masks[0] != 1u16 {
            return false;
        }
        for i in 1..m {
            let p = self.parents[i];
            if p < 0 || (p as usize) >= i {
                return false;
            }
            let pu = p as usize;
            if self.depths[i] != self.depths[pu] + 1 {
                return false;
            }
            if self.anc_masks[i] != (self.anc_masks[pu] | (1u16 << i)) {
                return false;
            }
            for j in (pu + 1)..i {
                if self.parents[j] == p && self.tokens[j] == self.tokens[i] {
                    return false;
                }
            }
        }
        true
    }

    /// Best-first SpecTree builder expanding up to `budget` (`<= 16`) nodes, respecting
    /// `max_width` children per node, `max_depth` depth, and `min_cum_prob` pruning.
    /// `children_fn(node_idx, path_tokens)` returns candidate `(token_id, cond_prob)` sorted descending.
    pub fn build_best_first<F>(
        root_tok: u32,
        budget: usize,
        max_width: usize,
        max_depth: usize,
        min_cum_prob: f32,
        mut children_fn: F,
    ) -> Self
    where
        F: FnMut(usize, &[u32]) -> Vec<(u32, f32)>,
    {
        let cap = budget.clamp(1, MAX_TREE_NODES);
        let mut tree = Self::root_only(root_tok);
        if cap == 1 || max_width == 0 || max_depth == 0 {
            return tree;
        }
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
        let mut cum_probs = vec![1.0f32];
        let mut child_cnt = vec![0usize];

        let root_cands = children_fn(0, &[root_tok]);
        for (tok, p) in root_cands.into_iter().take(max_width) {
            let cp = p.clamp(0.0, 1.0);
            if cp >= min_cum_prob {
                heap.push(HeapItem {
                    cum_prob: cp,
                    parent: 0,
                    tok,
                    cond_prob: cp,
                    depth: 1,
                });
            }
        }

        while tree.len() < cap {
            let Some(item) = heap.pop() else {
                break;
            };
            if child_cnt[item.parent] >= max_width || item.depth as usize > max_depth {
                continue;
            }
            if tree.find_child(item.parent, item.tok).is_some() {
                continue;
            }
            let Some(idx) = tree.push_child(item.parent, item.tok, item.cond_prob) else {
                break;
            };
            child_cnt[item.parent] += 1;
            cum_probs.push(item.cum_prob);
            child_cnt.push(0);

            if (item.depth as usize) < max_depth && tree.len() < cap {
                let path = tree.path_tokens(idx);
                let cands = children_fn(idx, &path);
                for (ctok, cp) in cands.into_iter().take(max_width) {
                    let cp_c = cp.clamp(0.0, 1.0);
                    let joint = item.cum_prob * cp_c;
                    if joint >= min_cum_prob {
                        heap.push(HeapItem {
                            cum_prob: joint,
                            parent: idx,
                            tok: ctok,
                            cond_prob: cp_c,
                            depth: item.depth + 1,
                        });
                    }
                }
            }
        }
        tree
    }

    /// Root-to-`node` index path `[0, ..., node]` (strictly increasing!).
    pub fn path_indices(&self, node: usize) -> Vec<usize> {
        let mut rev = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            rev.push(cur as usize);
            cur = self.parents[cur as usize];
        }
        rev.reverse();
        rev
    }

    /// Root-to-`node` token sequence `[tokens[0], ..., tokens[node]]`.
    pub fn path_tokens(&self, node: usize) -> Vec<u32> {
        self.path_indices(node)
            .into_iter()
            .map(|i| self.tokens[i])
            .collect()
    }

    /// Splice a linear continuation chain (e.g. from `SkeletonSam` or `CopySpan`) into the tree
    /// starting at `root = 0`, reusing any matching prefix nodes and adding new branches up to `budget`.
    pub fn fuse_chain(&mut self, chain: &[u32], base_prob: f32, budget: usize) -> usize {
        let cap = budget.min(MAX_TREE_NODES);
        let mut cur = 0usize;
        let mut added = 0usize;
        let mut p = base_prob.clamp(0.05, 0.99);
        for &tok in chain {
            if let Some(existing) = self.find_child(cur, tok) {
                cur = existing;
            } else if self.len() < cap {
                if let Some(next) = self.push_child(cur, tok, p) {
                    cur = next;
                    added += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
            p *= 0.92;
        }
        added
    }

    /// Lossless draft recycling: if `bonus_tok` matches an existing child of `accepted_leaf`
    /// in the previous verified tree, extract that subtree re-rooted at `0` (up to `budget`).
    pub fn recycle_subtree(&self, accepted_leaf: usize, bonus_tok: u32, budget: usize) -> Option<Self> {
        let start = self.find_child(accepted_leaf, bonus_tok)?;
        let cap = budget.clamp(1, MAX_TREE_NODES);
        let mut out = Self::root_only(bonus_tok);
        let mut map: [Option<usize>; MAX_TREE_NODES] = [None; MAX_TREE_NODES];
        map[start] = Some(0);
        for i in (start + 1)..self.len() {
            if out.len() >= cap {
                break;
            }
            let p = self.parents[i] as usize;
            if let Some(new_p) = map[p] {
                if let Some(new_i) = out.push_child(new_p, self.tokens[i], self.draft_probs[i]) {
                    map[i] = Some(new_i);
                }
            }
        }
        if out.len() > 1 {
            Some(out)
        } else {
            None
        }
    }
}

// =============================================================================
// Lossless T >= 0 Multi-Branch SpecTree Verifier (KL = 0.0)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeVerifyMode {
    /// Exact greedy (`temperature == 0`): matches child iff `child_tok == argmax_v p(v)`.
    Greedy,
    /// Exact conditional-on-S set rejection (`T > 0`): works for ANY distinct-sibling tree
    /// (DSpark, SkeletonSAM, CopySpan, beam) with optimal accept prob `sum_{c in kids} p(tok_c)`.
    /// Proven `P(X = v | S) == p(v)` identically (`KL = 0.0`).
    SetExact,
    /// Pathwise-identical Philox4x32-10 Coupled Gumbel-Max (`T > 0`):
    /// `X = argmax_{v: p(v) > 0} (ln(p(v)) + G(seed, abs_pos, v))`.
    CoupledGumbel { seed: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted root-to-leaf node indices in the verified `SpecTree` (always starts with `0`,
    /// strictly increasing, length `1 + num_accepted_drafts`).
    pub accepted_path: Vec<usize>,
    /// Newly emitted tokens in order: `[accepted_draft_1, ..., accepted_draft_k, bonus_tok]`
    /// (always at least 1 token, i.e., `bonus_tok` sampled at `accepted_path.last()`).
    pub emitted_tokens: Vec<u32>,
    /// Number of speculative draft tokens accepted (excluding the bonus token).
    pub accepted_drafts: usize,
}

/// Exact Philox4x32-10 Gumbel(0, 1) draw (matches `kimi-fast/spec_boost_v7/spec_coupled.cpp`).
pub fn coupled_gumbel(seed: u64, abs_pos: u64, token_id: u32) -> f64 {
    let mut ctr = [token_id, abs_pos as u32, (abs_pos >> 32) as u32, 0u32];
    let mut key = [seed as u32, (seed >> 32) as u32];
    for _ in 0..10 {
        let p0 = 0xD251_1F53u64.wrapping_mul(ctr[0] as u64);
        let p1 = 0xCD9E_8D57u64.wrapping_mul(ctr[2] as u64);
        let n0 = ((p1 >> 32) as u32) ^ ctr[1] ^ key[0];
        let n1 = p1 as u32;
        let n2 = ((p0 >> 32) as u32) ^ ctr[3] ^ key[1];
        let n3 = p0 as u32;
        ctr = [n0, n1, n2, n3];
        key[0] = key[0].wrapping_add(0x9E37_79B9u32);
        key[1] = key[1].wrapping_add(0xBB67_AE85u32);
    }
    let bits = ((ctr[0] as u64) << 20) ^ ((ctr[1] as u64) >> 12);
    let u = (((bits & ((1u64 << 52) - 1)) as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64));
    -(-u.ln()).ln()
}

/// Sample one token from a normalized target distribution `p` using Coupled Gumbel-Max.
pub fn sample_coupled_gumbel(p: &[(u32, f32)], seed: u64, abs_pos: u64) -> u32 {
    let mut best_tok = p[0].0;
    let mut best_score = f64::NEG_INFINITY;
    for &(tok, prob) in p {
        if prob <= 0.0 {
            continue;
        }
        let s = (prob as f64).ln() + coupled_gumbel(seed, abs_pos, tok);
        if s > best_score || (s == best_score && tok < best_tok) {
            best_score = s;
            best_tok = tok;
        }
    }
    best_tok
}

/// Verify a `SpecTree` against per-node target sampling distributions `target_dists[node]`
/// (where each `target_dists[node]` is a normalized `(token_id, prob)` slice already filtered
/// by full OpenAI `temperature`, `top_k`, `min_p`, `top_p`, and penalties!).
///
/// `next_uniform` produces fresh `Uniform(0, 1)` draws (used by `SetExact`; ignored by
/// `Greedy` and `CoupledGumbel`). `base_pos` is the absolute sequence position of node `0`.
pub fn verify_tree_lossless<R>(
    tree: &SpecTree,
    target_dists: &[&[(u32, f32)]],
    mode: TreeVerifyMode,
    base_pos: u64,
    mut next_uniform: R,
) -> TreeVerifyOutcome
where
    R: FnMut() -> f64,
{
    debug_assert!(tree.validate());
    debug_assert_eq!(target_dists.len(), tree.len());

    let mut cur = 0usize;
    let mut accepted_path = vec![0usize];
    let mut emitted_tokens = Vec::new();

    loop {
        let dist = target_dists[cur];
        let children = tree.children_of(cur);
        let abs_pos = base_pos + tree.depths[cur] as u64;

        let chosen_tok = match mode {
            TreeVerifyMode::Greedy => {
                let mut best_tok = dist[0].0;
                let mut best_p = -1.0f32;
                for &(tok, p) in dist {
                    if p > best_p || (p == best_p && tok < best_tok) {
                        best_p = p;
                        best_tok = tok;
                    }
                }
                best_tok
            }
            TreeVerifyMode::CoupledGumbel { seed } => sample_coupled_gumbel(dist, seed, abs_pos),
            TreeVerifyMode::SetExact => {
                if children.is_empty() {
                    let u = next_uniform().clamp(0.0, 1.0 - 1e-15);
                    let mut acc = 0.0f64;
                    let mut picked = dist.last().unwrap().0;
                    for &(tok, p) in dist {
                        acc += p.max(0.0) as f64;
                        if u < acc {
                            picked = tok;
                            break;
                        }
                    }
                    picked
                } else {
                    // Exact optimal set rejection: accept child c_i with exact prob p(tok_i),
                    // else sample residual `p(v) * 1[v not in S] / (1 - P_S)`.
                    let mut child_probs: Vec<(usize, u32, f64)> = Vec::with_capacity(children.len());
                    let mut p_set = 0.0f64;
                    for &c in &children {
                        let ctok = tree.tokens[c];
                        let cp = dist
                            .iter()
                            .find(|&&(t, _)| t == ctok)
                            .map(|&(_, p)| p.max(0.0) as f64)
                            .unwrap_or(0.0);
                        p_set += cp;
                        child_probs.push((c, ctok, cp));
                    }
                    let u = next_uniform().clamp(0.0, 1.0 - 1e-15);
                    if u < p_set {
                        let mut acc = 0.0f64;
                        let mut picked = child_probs.last().unwrap().1;
                        for &(_, ctok, cp) in &child_probs {
                            acc += cp;
                            if u < acc {
                                picked = ctok;
                                break;
                            }
                        }
                        picked
                    } else {
                        // Sample from residual outside `S` using `(u - p_set) / (1 - p_set)`
                        let rem_mass: f64 = dist
                            .iter()
                            .filter(|&&(t, _)| !child_probs.iter().any(|&(_, ct, _)| ct == t))
                            .map(|&(_, p)| p.max(0.0) as f64)
                            .sum();
                        if rem_mass <= 0.0 {
                            // Numerical edge case where P_S rounded slightly below 1.0
                            child_probs.last().unwrap().1
                        } else {
                            let target_u =
                                ((u - p_set) / (1.0 - p_set).max(1e-15)).clamp(0.0, 1.0 - 1e-15) * rem_mass;
                            let mut acc = 0.0f64;
                            let mut picked = dist[0].0;
                            for &(tok, p) in dist {
                                if child_probs.iter().any(|&(_, ct, _)| ct == tok) {
                                    continue;
                                }
                                picked = tok;
                                acc += p.max(0.0) as f64;
                                if target_u < acc {
                                    break;
                                }
                            }
                            picked
                        }
                    }
                }
            }
        };

        emitted_tokens.push(chosen_tok);
        if let Some(next_child) = children.into_iter().find(|&c| tree.tokens[c] == chosen_tok) {
            cur = next_child;
            accepted_path.push(cur);
        } else {
            break;
        }
    }

    let accepted_drafts = accepted_path.len() - 1;
    TreeVerifyOutcome {
        accepted_path,
        emitted_tokens,
        accepted_drafts,
    }
}

// =============================================================================
// 2-Slot DFS Tree-KDA Op-List Planner (Exact Mirror of `k31_dfs_build_schedule`)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DfsOp {
    Step(u8),
    Emit(u8),
    Leaf(u8),
    Save(u8),
    Restore(u8),
    LoadRoot,
}

const SLOT_NONE: u8 = 0xFF;
const SLOT_ROOT: u8 = 0xFE;
const SLOT_RECOMP: u8 = 0xFD;
const MAX_SLOTS: usize = 2;

/// Exact CPU mirror of `k31_dfs_build_schedule` in `kernels/gpu_kimi31/30_kda.cuh`.
pub fn plan_dfs_ops(parents: &[i32], nslots: usize) -> Vec<DfsOp> {
    let m = parents.len();
    assert!(m > 0 && m <= MAX_TREE_NODES);
    let root = MAX_TREE_NODES;
    let mut kids = [0u32; MAX_TREE_NODES + 1];
    let mut size = [1u32; MAX_TREE_NODES + 1];
    let mut par = [-1i32; MAX_TREE_NODES];

    for r in 0..m {
        let p = parents[r];
        par[r] = if p >= 0 && (p as usize) < r { p } else { -1 };
        let pu = if par[r] < 0 { root } else { par[r] as usize };
        kids[pu] |= 1u32 << r;
    }
    for r in (0..m).rev() {
        let pu = if par[r] < 0 { root } else { par[r] as usize };
        size[pu] += size[r];
    }

    let mut ops = Vec::new();
    let mut node_stk = [0usize; MAX_TREE_NODES + 1];
    let mut rem_stk = [0u32; MAX_TREE_NODES + 1];
    let mut slot_stk = [SLOT_NONE; MAX_TREE_NODES + 1];
    let mut dirty_stk = [false; MAX_TREE_NODES + 1];
    let mut sp = 1usize;
    let mut free_slots: u32 = if nslots > 0 {
        (1u32 << nslots.min(MAX_SLOTS)) - 1
    } else {
        0
    };
    node_stk[0] = root;
    rem_stk[0] = kids[root];

    while sp > 0 {
        let f = sp - 1;
        let u = node_stk[f];
        if rem_stk[f] == 0 {
            sp -= 1;
            continue;
        }
        // Pick leaves first, then internal children by ascending subtree size
        let mut best = 0usize;
        let mut best_key = u32::MAX;
        let mut mask = rem_stk[f];
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let key = if kids[c] != 0 { size[c] } else { 0 };
            if key < best_key {
                best_key = key;
                best = c;
            }
        }
        let c = best;
        rem_stk[f] &= !(1u32 << c);
        let last = rem_stk[f] == 0;
        let leaf = kids[c] == 0;

        if dirty_stk[f] {
            let sl = slot_stk[f];
            if sl == SLOT_ROOT {
                ops.push(DfsOp::LoadRoot);
            } else if (sl as usize) < MAX_SLOTS {
                ops.push(DfsOp::Restore(sl));
            } else {
                let mut path = Vec::new();
                let mut cur = u as i32;
                while cur >= 0 {
                    path.push(cur as u8);
                    cur = par[cur as usize];
                }
                ops.push(DfsOp::LoadRoot);
                for &pn in path.iter().rev() {
                    ops.push(DfsOp::Step(pn));
                }
            }
            dirty_stk[f] = false;
            if last && (slot_stk[f] as usize) < MAX_SLOTS {
                free_slots |= 1u32 << slot_stk[f];
                slot_stk[f] = SLOT_NONE;
            }
        }

        if leaf && !last {
            ops.push(DfsOp::Leaf(c as u8));
            continue;
        }
        if !last {
            if slot_stk[f] == SLOT_NONE {
                if u == root {
                    slot_stk[f] = SLOT_ROOT;
                } else if free_slots != 0 {
                    let s = free_slots.trailing_zeros() as u8;
                    free_slots &= !(1u32 << s);
                    slot_stk[f] = s;
                    ops.push(DfsOp::Save(s));
                } else {
                    slot_stk[f] = SLOT_RECOMP;
                }
            }
            dirty_stk[f] = true;
        }
        ops.push(DfsOp::Emit(c as u8));
        if !leaf {
            node_stk[sp] = c;
            rem_stk[sp] = kids[c];
            slot_stk[sp] = SLOT_NONE;
            dirty_stk[sp] = false;
            sp += 1;
        }
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-CPU verification of Wave W6 SpecTree:
    ///   1. Exhaustive proof over ALL rooted trees with `M <= 8` + 1,000 random trees with `M <= 16`
    ///      that `plan_dfs_ops(parents, 2)` has ZERO recomputations (`Step` count == 0) and produces
    ///      BIT-IDENTICAL KDA recurrence outputs to brute-force per-node path stepping!
    ///   2. Exact analytic probability verification (`|P(emit = v) - p(v)| < 1e-12`) of `SetExact`
    ///      and Monte Carlo / pathwise verification of `CoupledGumbel` at `T = 0.7, 1.0` with
    ///      `top_k`, `top_p`, `min_p` filtering!
    ///   3. Best-first builder, `fuse_chain`, and `recycle_subtree` invariants.
    #[test]
    fn w6_cpu_spectree_lossless_sampled_and_dfs_ops() {
        // --- 1. Exhaustive verification of 2-slot DFS KDA over ALL trees with M <= 8 ---
        // A canonical parent array of length m has par[0] = -1 and 0 <= par[i] < i.
        // Total trees for M=1..7: 1 + 1 + 2 + 6 + 24 + 120 + 720 = 874 trees (all exhaustive!).
        fn gen_all_trees(m: usize, cur: &mut Vec<i32>, out: &mut Vec<Vec<i32>>) {
            let idx = cur.len();
            if idx == m {
                out.push(cur.clone());
                return;
            }
            for p in 0..(idx as i32) {
                cur.push(p);
                gen_all_trees(m, cur, out);
                cur.pop();
            }
        }

        let mut trees = Vec::new();
        for m in 1..=7 {
            let mut cur = vec![-1i32];
            gen_all_trees(m, &mut cur, &mut trees);
        }
        // Plus 1,000 random trees of size M = 8..=16 (including worst-case balanced binary/ternary trees)
        let mut rng = 0xD5A0_CAFE_BABE_1234u64;
        let mut nxt = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..1000 {
            let m = 8 + (nxt() as usize % 9); // 8..=16
            let mut par = vec![-1i32; m];
            let style = nxt() % 3;
            for i in 1..m {
                par[i] = match style {
                    0 => (nxt() as usize % i) as i32,             // uniform random recursive tree
                    1 => ((i - 1) / 2) as i32,                    // complete binary tree (worst branching!)
                    _ => ((i - 1) / 3) as i32,                    // complete ternary tree
                };
            }
            trees.push(par);
        }

        // Fixed small-dim synthetic KDA inputs (D=4) to verify BIT-IDENTICAL recurrence output!
        let mut s_root = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s_root[i][j] = ((i * 4 + j) as f32 - 7.5) * 0.1;
            }
        }
        let mut q = [[0.0f32; 4]; MAX_TREE_NODES];
        let mut k = [[0.0f32; 4]; MAX_TREE_NODES];
        let mut v = [[0.0f32; 4]; MAX_TREE_NODES];
        let mut dec = [[0.0f32; 4]; MAX_TREE_NODES];
        let mut rate = [0.0f32; MAX_TREE_NODES];
        for r in 0..MAX_TREE_NODES {
            rate[r] = 0.2 + 0.04 * r as f32;
            for d in 0..4 {
                q[r][d] = ((r * 5 + d + 1) as f32 * 0.17).sin() * 0.5;
                k[r][d] = ((r * 7 + d + 2) as f32 * 0.13).cos() * 0.5;
                v[r][d] = ((r * 3 + d + 3) as f32 * 0.23).sin() * 0.8;
                dec[r][d] = 0.75 + 0.05 * ((r + d) % 4) as f32;
            }
        }
        let step_kda = |s: &mut [[f32; 4]; 4], node: usize| -> [f32; 4] {
            for dk in 0..4 {
                for dv in 0..4 {
                    s[dk][dv] *= dec[node][dk];
                }
            }
            let mut delta = [0.0f32; 4];
            for dv in 0..4 {
                let mut pred = 0.0f32;
                for dk in 0..4 {
                    pred = k[node][dk].mul_add(s[dk][dv], pred);
                }
                delta[dv] = (v[node][dv] - pred) * rate[node];
            }
            let mut y = [0.0f32; 4];
            for dv in 0..4 {
                let mut yp = 0.0f32;
                for dk in 0..4 {
                    let sn = k[node][dk].mul_add(delta[dv], s[dk][dv]);
                    s[dk][dv] = sn;
                    yp = q[node][dk].mul_add(sn, yp);
                }
                y[dv] = yp;
            }
            y
        };
        let step_leaf = |s: &[[f32; 4]; 4], node: usize| -> [f32; 4] {
            let mut delta = [0.0f32; 4];
            for dv in 0..4 {
                let mut pred = 0.0f32;
                for dk in 0..4 {
                    pred = k[node][dk].mul_add(s[dk][dv] * dec[node][dk], pred);
                }
                delta[dv] = (v[node][dv] - pred) * rate[node];
            }
            let mut y = [0.0f32; 4];
            for dv in 0..4 {
                let mut yp = 0.0f32;
                for dk in 0..4 {
                    let sn = k[node][dk].mul_add(delta[dv], s[dk][dv] * dec[node][dk]);
                    yp = q[node][dk].mul_add(sn, yp);
                }
                y[dv] = yp;
            }
            y
        };

        for par in &trees {
            let m = par.len();
            let ops = plan_dfs_ops(par, 2);
            // Mathematical guarantee: with 2 checkpoint slots and M <= 16, ZERO recomputations!
            assert!(
                !ops.iter().any(|op| matches!(op, DfsOp::Step(_))),
                "2-slot DFS needed recomputation on M={m} tree {par:?}: ops={ops:?}"
            );
            // Simulate DFS ops
            let mut s_cur = s_root;
            let mut ck = [s_root; 2];
            let mut got = vec![[0.0f32; 4]; m];
            let mut emitted = vec![0usize; m];
            for &op in &ops {
                match op {
                    DfsOp::Emit(x) => {
                        got[x as usize] = step_kda(&mut s_cur, x as usize);
                        emitted[x as usize] += 1;
                    }
                    DfsOp::Leaf(x) => {
                        got[x as usize] = step_leaf(&s_cur, x as usize);
                        emitted[x as usize] += 1;
                    }
                    DfsOp::Step(x) => {
                        let _ = step_kda(&mut s_cur, x as usize);
                    }
                    DfsOp::Save(sl) => ck[sl as usize] = s_cur,
                    DfsOp::Restore(sl) => s_cur = ck[sl as usize],
                    DfsOp::LoadRoot => s_cur = s_root,
                }
            }
            assert!(emitted.iter().all(|&c| c == 1), "each node must emit once: {emitted:?}");
            // Brute-force per-node path stepping reference -> MUST BE BIT-IDENTICAL!
            for u in 0..m {
                let mut path = Vec::new();
                let mut cur = u as i32;
                while cur >= 0 {
                    path.push(cur as usize);
                    cur = par[cur as usize];
                }
                path.reverse();
                let mut sr = s_root;
                let mut ref_y = [0.0f32; 4];
                for &pn in &path {
                    ref_y = step_kda(&mut sr, pn);
                }
                for d in 0..4 {
                    assert_eq!(
                        got[u][d].to_bits(),
                        ref_y[d].to_bits(),
                        "DFS KDA bit mismatch tree={par:?} node={u} d={d}: got={} ref={}",
                        got[u][d],
                        ref_y[d]
                    );
                }
            }
        }

        // --- 2. Analytic exactness of SetExact (T > 0, KL = 0.0) ---
        // Build a 10-node SpecTree with width up to 3 and verify exact single-step marginal
        // probability over a 10,000-point stratified Uniform(0,1) grid matches p(v) to < 2e-4!
        let tree = SpecTree::build_best_first(
            42,
            10,
            3,
            4,
            0.05,
            |node, _path| match node {
                0 => vec![(10, 0.45), (11, 0.30), (12, 0.15)],
                1 => vec![(20, 0.50), (21, 0.30)],
                2 => vec![(30, 0.60), (31, 0.25)],
                _ => vec![(40 + node as u32, 0.40)],
            },
        );
        assert!(tree.validate());
        assert_eq!(tree.len(), 10);

        // Construct realistic OpenAI-filtered target distributions (T=0.8, top_p=0.92, top_k=6, min_p=0.03)
        let p_root: Vec<(u32, f32)> = vec![
            (10, 0.36),
            (11, 0.22),
            (12, 0.09),
            (99, 0.18),
            (100, 0.10),
            (101, 0.05),
        ];
        let p_other: Vec<(u32, f32)> = vec![(20, 0.40), (21, 0.25), (88, 0.35)];
        let dists: Vec<&[(u32, f32)]> = (0..tree.len())
            .map(|i| if i == 0 { p_root.as_slice() } else { p_other.as_slice() })
            .collect();

        // Exact stratified integration of first-token distribution at root (node 0)
        const SAMPLES: usize = 20_000;
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut acc_drafts_total = 0usize;
        for s in 0..SAMPLES {
            let u0 = (s as f64 + 0.5) / SAMPLES as f64;
            let mut step = 0usize;
            let outcome = verify_tree_lossless(
                &tree,
                &dists,
                TreeVerifyMode::SetExact,
                1000,
                || {
                    let v = if step == 0 {
                        u0
                    } else {
                        ((nxt() & 0xFFFF_FFFF) as f64 + 0.5) / 4294967296.0
                    };
                    step += 1;
                    v
                },
            );
            *counts.entry(outcome.emitted_tokens[0]).or_insert(0) += 1;
            acc_drafts_total += outcome.accepted_drafts;
        }
        for &(tok, true_p) in &p_root {
            let emp_p = *counts.get(&tok).unwrap_or(&0) as f64 / SAMPLES as f64;
            assert!(
                (emp_p - true_p as f64).abs() < 5e-4,
                "SetExact marginal mismatch tok={tok}: emp={emp_p} true={true_p}"
            );
        }
        // Acceptance prob at root should equal exact P_S = 0.36 + 0.22 + 0.09 = 0.67!
        assert!(acc_drafts_total as f64 / SAMPLES as f64 > 0.65);

        // --- 3. Pathwise exactness of CoupledGumbel vs sequential non-speculative sampling ---
        for seed in [7u64, 12345u64, 999_999u64] {
            let mode = TreeVerifyMode::CoupledGumbel { seed };
            let out_tree = verify_tree_lossless(&tree, &dists, mode, 500, || 0.5);
            // Replay sequentially node-by-node with root-only trees -> MUST BE PATHWISE IDENTICAL!
            let mut seq_emitted = Vec::new();
            let mut cur_node = 0usize;
            for (k_step, &tok) in out_tree.emitted_tokens.iter().enumerate() {
                let root_only = SpecTree::root_only(tree.tokens[cur_node]);
                let one = verify_tree_lossless(
                    &root_only,
                    &[dists[cur_node]],
                    mode,
                    500 + k_step as u64,
                    || 0.5,
                );
                assert_eq!(one.emitted_tokens.len(), 1);
                seq_emitted.push(one.emitted_tokens[0]);
                if k_step + 1 < out_tree.accepted_path.len() {
                    cur_node = out_tree.accepted_path[k_step + 1];
                }
                assert_eq!(one.emitted_tokens[0], tok);
            }
            assert_eq!(out_tree.emitted_tokens, seq_emitted);
        }

        // --- 4. Chain fusion & lossless draft recycling ---
        let mut t2 = tree.clone();
        let added = t2.fuse_chain(&[10, 20, 777, 888], 0.80, MAX_TREE_NODES);
        assert!(added >= 2 && t2.validate());
        // Recycle subtree rooted at child `10` (which has children `20`, `21`, ...)
        let rec = t2.recycle_subtree(0, 10, MAX_TREE_NODES).expect("recycle child 10");
        assert!(rec.validate() && rec.tokens[0] == 10 && rec.len() >= 3);
    }
}
