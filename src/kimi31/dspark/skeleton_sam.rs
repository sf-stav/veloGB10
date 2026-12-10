//! `kimi31::dspark::skeleton_sam` — Wave W6: Identifier-Agnostic Baker-Parameterized
//! `Skeleton SAM` Suffix Index (port of `kimi-fast/spec_boost_v7/skeleton_sam`).
//!
//! Exact-token `CopySpan` / SAM breaks whenever repeated code, JSON, or tool-call patterns
//! rename local identifiers:
//!   `def get_user(self, user_id):   return self.db.get(user_id)`
//!   `def get_order(self, order_id): return self.db.get(order_id)`
//!
//! `SkeletonSam` classifies tokens tokenizer-free as either **structural** (frequent tokens:
//! `count >= max(6, N / 192)`, capturing punctuation, keywords, indentation, JSON keys) or
//! **parameter** (rare/local identifiers & values), encodes windows `{16, 10, 6}` via Baker's
//! parameterized encoding (previous occurrence distance within the window), verifies matches
//! collision-free, and replays the matched continuation with parameters mapped back to the
//! active local renaming! Proposals are ordinary draft tokens verified losslessly (`KL = 0.0`).

pub const SKELETON_MAX_CHAIN: usize = 15;
const WINDOWS: [usize; 3] = [16, 10, 6];
const NONE_POS: u32 = u32::MAX;
const MIN_STRUCT_COUNT: u32 = 6;
const COUNT_DIV: usize = 192;
const MAX_VERBATIM: usize = 2;
const QUERY_SPAN: usize = 64;

#[inline]
fn skel_mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x
}

#[inline]
fn enc_code(is_struct: bool, tok: u32, back_dist: u32) -> u64 {
    if is_struct {
        (tok as u64) << 1
    } else {
        ((back_dist as u64) << 1) | 1
    }
}

#[derive(Debug, Clone, Default)]
pub struct SkeletonHit {
    pub window: usize,
    pub renamed: usize,
    pub prob: f32,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    key: u64,
    end_pos: u32,
    window: u32,
}

pub struct SkeletonSam {
    max_tokens: usize,
    vocab: usize,
    slot_mask: usize,
    next_epoch: usize,
    rebuilds: u64,
    hist: Vec<u32>,
    prev: Vec<u32>,
    last_pos: Vec<u32>,
    count: Vec<u32>,
    is_struct: Vec<u8>,
    override_cls: Vec<u8>,
    slots: Vec<Slot>,
}

impl SkeletonSam {
    pub fn new(max_tokens: usize, vocab: usize) -> Self {
        let max_t = max_tokens.max(64);
        let v = vocab.max(1);
        let cap = (max_t * WINDOWS.len() * 2).next_power_of_two();
        Self {
            max_tokens: max_t,
            vocab: v,
            slot_mask: cap - 1,
            next_epoch: 64,
            rebuilds: 0,
            hist: Vec::with_capacity(max_t),
            prev: Vec::with_capacity(max_t),
            last_pos: vec![NONE_POS; v],
            count: vec![0u32; v],
            is_struct: vec![0u8; v],
            override_cls: vec![0u8; v],
            slots: vec![Slot::default(); cap],
        }
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        self.prev.clear();
        self.last_pos.fill(NONE_POS);
        self.count.fill(0);
        self.is_struct.fill(0);
        self.slots.fill(Slot::default());
        self.next_epoch = 64;
    }

    /// Optional explicit class table (`1 = structural`, `2 = parameter`, `0 = frequency rule`).
    pub fn set_class_override(&mut self, classes: &[u8]) {
        self.override_cls.fill(0);
        let n = classes.len().min(self.vocab);
        self.override_cls[..n].copy_from_slice(&classes[..n]);
        self.rebuild();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.hist.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    #[inline]
    pub fn rebuilds(&self) -> u64 {
        self.rebuilds
    }

    #[inline]
    fn structural(&self, tok: u32) -> bool {
        let ti = tok as usize;
        if ti >= self.vocab {
            return true;
        }
        let ov = self.override_cls[ti];
        if ov != 0 {
            return ov == 1;
        }
        self.is_struct[ti] != 0
    }

    #[inline]
    fn code_at(&self, pos: usize, win_start: usize) -> u64 {
        let tok = self.hist[pos];
        if self.structural(tok) {
            return enc_code(true, tok, 0);
        }
        let pp = self.prev[pos];
        let dist = if pp != NONE_POS && (pp as usize) >= win_start {
            (pos - pp as usize) as u32
        } else {
            0
        };
        enc_code(false, tok, dist)
    }

    fn window_key(&self, end: usize, win: usize) -> u64 {
        let s = end + 1 - win;
        let mut h = 0x8422_2325_CBF2_9CE4u64 ^ (win as u64);
        let mut n_struct = 0usize;
        for i in s..=end {
            let c = self.code_at(i, s);
            if (c & 1) == 0 {
                n_struct += 1;
            }
            h = skel_mix(h ^ c).wrapping_add(0x9E37_79B9_7F4A_7C15);
        }
        if n_struct * 3 < win || n_struct == win {
            return 0;
        }
        h | 1
    }

    fn index_window(&mut self, end: usize, win: usize) {
        if end + 1 < win {
            return;
        }
        let key = self.window_key(end, win);
        if key == 0 {
            return;
        }
        let mut i = (key as usize) & self.slot_mask;
        for _ in 0..=self.slot_mask {
            let sl = &mut self.slots[i];
            if sl.key == 0 || (sl.key == key && sl.window as usize == win) {
                sl.key = key;
                sl.end_pos = end as u32;
                sl.window = win as u32;
                return;
            }
            i = (i + 1) & self.slot_mask;
        }
    }

    fn index_windows_ending_at(&mut self, end: usize) {
        for &win in &WINDOWS {
            self.index_window(end, win);
        }
    }

    fn push_token(&mut self, token: u32) {
        let pos = self.hist.len() as u32;
        self.hist.push(token);
        let ti = token as usize;
        if ti < self.vocab {
            self.prev.push(self.last_pos[ti]);
            self.last_pos[ti] = pos;
            self.count[ti] = self.count[ti].saturating_add(1);
        } else {
            self.prev.push(NONE_POS);
        }
    }

    fn rebuild(&mut self) {
        let n = self.hist.len();
        let thr = MIN_STRUCT_COUNT.max((n / COUNT_DIV) as u32);
        for t in 0..self.vocab {
            self.is_struct[t] = u8::from(self.count[t] >= thr);
        }
        self.slots.fill(Slot::default());
        if n >= 2 {
            for e in 0..(n - 1) {
                self.index_windows_ending_at(e);
            }
        }
        self.rebuilds += 1;
        if n < 4096 {
            let mut e = 64usize;
            while e <= n {
                e <<= 2;
            }
            self.next_epoch = e;
        } else {
            self.next_epoch = n + 2048;
        }
    }

    fn rebase_keep_recent_half(&mut self) {
        let keep = self.hist.len() / 2;
        let tail = self.hist[self.hist.len() - keep..].to_vec();
        self.hist.clear();
        self.prev.clear();
        self.last_pos.fill(NONE_POS);
        self.count.fill(0);
        for t in tail {
            self.push_token(t);
        }
    }

    pub fn append(&mut self, token: u32) {
        if self.hist.len() >= self.max_tokens {
            self.rebase_keep_recent_half();
            self.push_token(token);
            self.rebuild();
            return;
        }
        self.push_token(token);
        let n = self.hist.len();
        if n >= self.next_epoch {
            self.rebuild();
        } else if n >= 2 {
            self.index_windows_ending_at(n - 2);
        }
    }

    pub fn append_batch(&mut self, mut tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() >= self.max_tokens {
            self.hist.clear();
            self.prev.clear();
            self.last_pos.fill(NONE_POS);
            self.count.fill(0);
            tokens = &tokens[tokens.len() - self.max_tokens..];
        }
        if tokens.len() <= 32 {
            for &t in tokens {
                self.append(t);
            }
            return;
        }
        for &t in tokens {
            if self.hist.len() >= self.max_tokens {
                self.rebase_keep_recent_half();
            }
            self.push_token(t);
        }
        self.rebuild();
    }

    fn verify_window(&self, tail: &[u32], end: usize, win: usize) -> bool {
        let hs = end + 1 - win;
        let ts = tail.len() - win;
        for k in 0..win {
            let tt = tail[ts + k];
            let t_struct = self.structural(tt);
            let mut td = 0u32;
            if !t_struct {
                for j in (0..k).rev() {
                    if tail[ts + j] == tt {
                        td = (k - j) as u32;
                        break;
                    }
                }
            }
            if self.code_at(hs + k, hs) != enc_code(t_struct, tt, td) {
                return false;
            }
        }
        true
    }

    fn map_beyond_window(&self, tail: &[u32], end: usize, pp: usize) -> Option<u32> {
        let back = end - pp;
        if back >= tail.len() {
            return None;
        }
        let ti = tail.len() - 1 - back;
        if self.structural(tail[ti]) {
            return None;
        }
        for o in -2isize..=2isize {
            if o == 0 {
                continue;
            }
            let hx = pp as isize + o;
            let tx = ti as isize + o;
            if hx < 0 || tx < 0 || hx > end as isize || tx >= tail.len() as isize {
                continue;
            }
            let ht = self.hist[hx as usize];
            let tt = tail[tx as usize];
            let hs = self.structural(ht);
            let ts = self.structural(tt);
            if hs != ts || (hs && ht != tt) {
                return None;
            }
        }
        Some(tail[ti])
    }

    fn replay(&self, tail: &[u32], end: usize, win: usize) -> Option<SkeletonHit> {
        let n = self.hist.len();
        let hs = end + 1 - win;
        let mut virt = [0u32; 64 + SKELETON_MAX_CHAIN];
        let ts = tail.len() - win;
        virt[..win].copy_from_slice(&tail[ts..]);

        let mut renamed = 0usize;
        for k in 0..win {
            if self.hist[hs + k] != virt[k] {
                renamed += 1;
            }
        }

        let mut verbatim = 0usize;
        let mut out_toks = Vec::with_capacity(SKELETON_MAX_CHAIN);
        for j in 1..=SKELETON_MAX_CHAIN {
            if end + j >= n {
                break;
            }
            let hp = end + j;
            let h = self.hist[hp];
            let mut emit = h;
            if !self.structural(h) {
                let pp = self.prev[hp];
                let mapped = if pp != NONE_POS && (pp as usize) >= hs {
                    Some(virt[(win - 1 + j) - (hp - pp as usize)])
                } else if pp != NONE_POS {
                    self.map_beyond_window(tail, end, pp as usize)
                } else {
                    None
                };
                if let Some(m) = mapped {
                    emit = m;
                } else {
                    verbatim += 1;
                    if verbatim > MAX_VERBATIM {
                        break;
                    }
                }
            }
            virt[win - 1 + j] = emit;
            out_toks.push(emit);
        }
        if out_toks.is_empty() {
            return None;
        }
        let prob = if win >= 16 {
            0.80
        } else if win >= 10 {
            0.70
        } else {
            0.55
        };
        Some(SkeletonHit {
            window: win,
            renamed,
            prob,
            tokens: out_toks,
        })
    }

    /// Query the skeleton index using the committed suffix ending with the current root token.
    pub fn query(&self, mut tail: &[u32]) -> Option<SkeletonHit> {
        if tail.is_empty() || self.hist.len() < 8 {
            return None;
        }
        if tail.len() > QUERY_SPAN {
            tail = &tail[tail.len() - QUERY_SPAN..];
        }
        for &win in &WINDOWS {
            if tail.len() < win {
                continue;
            }
            let ts = tail.len() - win;
            let mut h = 0x8422_2325_CBF2_9CE4u64 ^ (win as u64);
            let mut n_struct = 0usize;
            for k in 0..win {
                let tt = tail[ts + k];
                let st = self.structural(tt);
                let mut td = 0u32;
                if !st {
                    for j in (0..k).rev() {
                        if tail[ts + j] == tt {
                            td = (k - j) as u32;
                            break;
                        }
                    }
                }
                if st {
                    n_struct += 1;
                }
                h = skel_mix(h ^ enc_code(st, tt, td)).wrapping_add(0x9E37_79B9_7F4A_7C15);
            }
            if n_struct * 3 < win || n_struct == win {
                continue;
            }
            let key = h | 1;
            let mut i = (key as usize) & self.slot_mask;
            for _ in 0..=self.slot_mask {
                let sl = self.slots[i];
                if sl.key == 0 {
                    break;
                }
                if sl.key == key && sl.window as usize == win {
                    let end = sl.end_pos as usize;
                    if end + 1 < self.hist.len() && self.verify_window(tail, end, win) {
                        if let Some(hit) = self.replay(tail, end, win) {
                            return Some(hit);
                        }
                    }
                    break;
                }
                i = (i + 1) & self.slot_mask;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-CPU test of Baker-parameterized `SkeletonSam`:
    ///   1. Matches repeated code/JSON pattern with completely renamed identifiers!
    ///   2. Correctly remaps predicted continuation identifiers to the active local variable!
    ///   3. Rejects structurally mismatched skeletons (zero false positives).
    #[test]
    fn w6_cpu_skeleton_sam_renamed_identifiers() {
        // Structural tokens: 1..=10 (def, '(', self, ',', '):', return, self.db, '.', get, ')')
        // Parameter tokens: 100+ (get_user/user_id, get_order/order_id, get_item/item_id, ...)
        let mut sam = SkeletonSam::new(1024, 512);
        let make_fn = |fn_id: u32, var_id: u32| -> Vec<u32> {
            vec![
                1, fn_id, 2, 3, 4, var_id, 5, 6, 7, 8, 9, 2, var_id, 10,
            ]
        };
        // Feed 6 functions with distinct identifiers so tokens 1..=10 become structural (count >= 6)
        // while fn_id (100..105) and var_id (200..205) remain parameters (count <= 2)!
        let mut hist = Vec::new();
        for i in 0..6u32 {
            hist.extend_from_slice(&make_fn(100 + i, 200 + i));
        }
        sam.append_batch(&hist);
        assert!(sam.rebuilds() >= 1);

        // Now query with brand-new renamed identifiers (fn_id = 350, var_id = 450)!
        // Prefix: `def get_widget(self, widget_id): return` (8 tokens -> matches win=6!)
        let tail = vec![1, 350, 2, 3, 4, 450, 5, 6];
        let hit = sam.query(&tail).expect("SkeletonSam should match renamed identifier pattern!");
        assert!(hit.renamed >= 1, "expected renamed parameters, got {}", hit.renamed);
        // Expected continuation: `self.db . get ( widget_id )` -> `[7, 8, 9, 2, 450, 10]`!
        assert_eq!(&hit.tokens[..6], &[7, 8, 9, 2, 450, 10]);

        // Mismatched structural skeleton must NOT match!
        let bad_tail = vec![1, 350, 9, 9, 9, 450, 5, 6];
        assert!(sam.query(&bad_tail).is_none());
    }
}
