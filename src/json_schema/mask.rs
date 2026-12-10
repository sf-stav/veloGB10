//! `SchemaMask` and `VocabTable`: the public constrained-decoding API (states, `allowed`, `step`, completion, defer-until,
//! summary). Another `impl SchemaMask` block with the internals lives in `walk.rs` (map in `mod.rs`).

use super::*;

// ===========================================================================================
// Public API
// ===========================================================================================

/// A compiled schema: byte-level machine + token-level allowed sets, lazily built.
#[derive(Debug)]
pub struct SchemaMask {
    pub(super) schemas: Vec<Schema>,
    pub(super) root: u32,
    /// Index 0 is always the universal permissive schema (`Ty::Any`), used for additional
    /// properties and for `{"type":"array"}` without `items`.
    pub(super) start: u32,
    pub(super) interner: Mutex<Interner>,
    /// `state -> allowed bitset`. Computed on demand; states are interned so identical machine
    /// snapshots share one entry.
    pub(super) cache: Mutex<HashMap<u32, Arc<Vec<u32>>>>,
    /// `mask key -> allowed bitset` (see [`SchemaMask::mask_key`]): states that differ only in a
    /// string's character count, where the count cannot change the allowed set, share one entry.
    /// Without it every token inside a free-text string is a new state and a full trie walk.
    pub(super) mask_cache: Mutex<HashMap<Machine, Arc<Vec<u32>>>>,
    /// GaaD (`|V_valid| == 1`): cached sole forced token per state (`Some(tok)` iff exactly 1
    /// vocabulary token is allowed in `state`, else `None`).
    pub(super) forced_cache: Mutex<HashMap<u32, Option<u32>>>,
    /// Shared, immutable byte trie of the model vocabulary (see [`VocabTable`]): built once per
    /// process and handed to every request's mask, instead of rebuilding a 248K-entry trie per
    /// request.
    pub(super) vocab: Arc<Vocab>,
    pub(super) vocab_size: usize,
    pub(super) words: usize,
    /// When `Some(tok)`, the mask is NOT applied until the lane has emitted `tok` (the model's
    /// think-close token): a request whose prompt opens a reasoning block reasons freely, and
    /// only the answer after the block is constrained. `None` = constrained from the first token.
    pub(super) defer_until: Option<u32>,
    /// Original OpenAI `response_format` JSON payload (enables TP ranks to rebuild the identical
    /// deterministic FSM locally with zero per-step network overhead).
    pub(super) source_rf: Option<Value>,
    /// Cap on consecutive structural whitespace bytes (`--json-schema-max-ws`, `0..=MAX_WS_RUN`).
    pub(super) max_ws: u8,
}

/// A model vocabulary prepared for constrained decoding: token id -> raw output bytes plus the
/// byte trie `allowed()` walks. Immutable after `build`; share it with `Arc` across requests and
/// attach it with [`SchemaMask::set_vocab_table`].
#[derive(Debug, Clone)]
pub struct VocabTable {
    vocab: Arc<Vocab>,
    size: usize,
}

impl VocabTable {
    /// `pieces` = (token id, the exact bytes that token adds to the output text). Special /
    /// control tokens must be left out (or given empty bytes): they are never allowed.
    pub fn build(pieces: Vec<(u32, Vec<u8>)>) -> Self {
        let (v, size) = Vocab::build(pieces);
        VocabTable { vocab: Arc::new(v), size }
    }

    /// Number of token ids covered (max id + 1).
    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl SchemaMask {
    /// The start state id.
    pub fn start_state(&self) -> u32 {
        self.start
    }

    /// Allowed-token bitset for `state`: `vocab_words(vocab_size)` little-endian `u32` words,
    /// bit `t` set = token `t` is allowed. Cached; safe to call from several threads.
    ///
    /// Returns an all-zero bitset if `set_vocab` was never called (`fail closed`: nothing is
    /// emitted rather than unconstrained text).
    pub fn allowed(&self, state: u32) -> Arc<Vec<u32>> {
        if let Some(hit) = lock(&self.cache).get(&state).cloned() {
            return hit;
        }
        let arc = match self.machine(state) {
            Some(m) => self.allowed_for(&m),
            None => Arc::new(vec![0u32; self.words]),
        };
        lock(&self.cache).insert(state, arc.clone());
        arc
    }

    /// GaaD (`|V_valid| == 1`): returns `Some(tok)` iff `tok` is the ONLY valid continuation token
    /// in `state`. Whenever this returns `Some(tok)`, the masked target distribution has exact
    /// probability `1.0` on `tok` at ANY `temperature >= 0`, `top_p`, `top_k`, `min_p`, and finite
    /// penalties — enabling 100% lossless zero-draft speculative commits.
    pub fn forced_token(&self, state: u32) -> Option<u32> {
        if let Some(&hit) = lock(&self.forced_cache).get(&state) {
            return hit;
        }
        let bits = self.allowed(state);
        let mut sole: Option<u32> = None;
        for (wi, &w) in bits.iter().enumerate() {
            if w == 0 {
                continue;
            }
            if w.count_ones() > 1 || sole.is_some() {
                sole = None;
                break;
            }
            let tid = (wi * 32 + w.trailing_zeros() as usize) as u32;
            if (tid as usize) < self.vocab_size {
                sole = Some(tid);
            } else {
                sole = None;
                break;
            }
        }
        lock(&self.forced_cache).insert(state, sole);
        sole
    }

    /// Follow consecutive `|V_valid| == 1` forced states starting at `start_state`, returning up to
    /// `max_len` guaranteed-accepted tokens (stopping before completion or any non-singleton state).
    pub fn forced_chain(&self, start_state: u32, max_len: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut st = start_state;
        while out.len() < max_len {
            if self.is_complete(st) {
                break;
            }
            let Some(tok) = self.forced_token(st) else {
                break;
            };
            let Some(ns) = self.step(st, tok) else {
                break;
            };
            out.push(tok);
            st = ns;
        }
        out
    }

    /// Allowed set of a machine snapshot, shared through `mask_cache` by [`SchemaMask::mask_key`].
    fn allowed_for(&self, m: &Machine) -> Arc<Vec<u32>> {
        let key = self.mask_key(m);
        if let Some(hit) = lock(&self.mask_cache).get(&key).cloned() {
            return hit;
        }
        let a = Arc::new(match self.allowed_len_bounded(m) {
            Some(bits) => bits,
            None => self.compute_allowed_machine(m),
        });
        lock(&self.mask_cache).insert(key, a.clone());
        a
    }

    /// Inside a value string whose minLength / maxLength can refuse the next token, derive the
    /// allowed set from the length-free set of the same position instead of walking the trie.
    ///
    /// The string's character count only gates acceptance: it never changes what the bytes
    /// parse to. It only grows while a token is fed, and a token is refused by it exactly when
    /// the count after its last in-string byte exceeds maxLength, or the string closes below
    /// minLength. From an interior state (no pending escape or UTF-8 sequence) the characters a
    /// token adds depend only on its bytes ([`Vocab::str_run`]), so
    ///
    /// `allowed = base ∩ { t : added(t) <= room  and  (closes(t) ⇒ added(t) >= to_min) }`
    ///
    /// where `base` ignores this string's bounds. `base` is one cached mask per position, so the
    /// last characters before maxLength (and the first before minLength) cost a bitset pass each
    /// instead of a full trie walk. `None` when the shortcut does not apply.
    fn allowed_len_bounded(&self, m: &Machine) -> Option<Vec<u32>> {
        let Some(Frame::Str { si, st }) = m.stack.last() else { return None };
        let s = &self.schemas[*si as usize];
        if !s.enum_str.is_empty() || st.free_len || !st.is_closed_interior() || self.vocab.str_run.is_empty() {
            return None;
        }
        if s.min_len.is_none() && s.max_len.is_none() {
            return None;
        }
        let cp = st.cp as u64;
        let to_min = s.min_len.map_or(0, |lo| lo.saturating_sub(cp));
        let room = s.max_len.map_or(u64::MAX, |hi| hi.saturating_sub(cp));
        let mut free = m.clone();
        if let Some(Frame::Str { st, .. }) = free.stack.last_mut() {
            st.free_len = true;
            st.cp = 0;
        }
        let base = self.allowed_for(&free);
        let run = &self.vocab.str_run;
        let mut bits = vec![0u32; base.len()];
        for (w, &word) in base.iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let b = rest.trailing_zeros();
                rest &= rest - 1;
                let t = (w << 5) | b as usize;
                let r = run.get(t).copied().unwrap_or(STR_RUN_BAD);
                if r == STR_RUN_BAD {
                    continue;
                }
                let added = (r & !STR_RUN_CLOSES) as u64;
                if added <= room && (r & STR_RUN_CLOSES == 0 || added >= to_min) {
                    bits[w] |= 1u32 << b;
                }
            }
        }
        Some(bits)
    }

    /// The machine with every value string's character count replaced by what the next token
    /// can observe of it: the distance to `minLength` and the room left below `maxLength`, each
    /// capped at one more than the longest piece (a token adds at most that many characters).
    /// Two states with the same key allow exactly the same tokens. Strings whose content is
    /// kept (enum values) are left exact.
    fn mask_key(&self, m: &Machine) -> Machine {
        let cap = self.vocab.max_piece as u64 + 1;
        let mut k = m.clone();
        for f in k.stack.iter_mut() {
            if let Frame::Str { si, st } = f {
                let s = &self.schemas[*si as usize];
                if !s.enum_str.is_empty() || st.free_len {
                    continue;
                }
                let cp = st.cp as u64;
                let to_min = s.min_len.map_or(0, |lo| lo.saturating_sub(cp).min(cap));
                let room = s.max_len.map_or(cap, |hi| hi.saturating_sub(cp).min(cap));
                st.cp = ((to_min << 16) | room) as u32;
            }
        }
        k
    }

    /// Advance the machine by ONE EMITTED TOKEN. `None` when the token is unknown, empty, or its
    /// bytes are refused in `state`.
    pub fn step(&self, state: u32, tok: u32) -> Option<u32> {
        let bytes = self.vocab.by_id.get(&tok)?;
        if bytes.is_empty() {
            return None;
        }
        let mut m = (*self.machine(state)?).clone();
        if m.is_dead() {
            return None;
        }
        for &b in bytes {
            if !self.feed(&mut m, b, None) {
                return None;
            }
        }
        Some(self.intern(m))
    }

    /// True when the JSON value is finished and only trailing whitespace (or end) may follow.
    /// A pending number is finalized here, so `42` counts as finished even though the frame is
    /// still open until the next byte.
    pub fn is_complete(&self, state: u32) -> bool {
        let Some(stored) = self.machine(state) else { return false };
        if stored.is_dead() {
            return false;
        }
        let mut m = (*stored).clone();
        if !self.finalize_pending_number(&mut m) {
            return false;
        }
        m.at_doc_end()
    }

    /// True when a state is DEAD (used to reject after a broken draft chain).
    pub fn is_dead(&self, state: u32) -> bool {
        self.machine(state).map(|m| m.is_dead()).unwrap_or(true)
    }

    /// Set the token-id → piece-bytes table (built from the model tokenizer). MUST be called once
    /// before `allowed()`; also fixes `vocab_size`/`words`. Cached bitsets are dropped because they
    /// were computed against the previous vocabulary.
    pub fn set_vocab(&mut self, pieces: Vec<(u32, Vec<u8>)>) {
        self.set_vocab_table(&VocabTable::build(pieces));
    }

    /// `set_vocab` with a prebuilt, shared table (no per-request trie build).
    pub fn set_vocab_table(&mut self, table: &VocabTable) {
        self.vocab = table.vocab.clone();
        self.vocab_size = table.size;
        self.words = vocab_words(table.size);
        lock(&self.cache).clear();
        lock(&self.mask_cache).clear();
        lock(&self.forced_cache).clear();
    }

    /// Defer the constraint until the lane emits `tok` (see the `defer_until` field).
    pub fn set_defer_until(&mut self, tok: Option<u32>) {
        self.defer_until = tok;
    }

    /// The token that arms the constraint, if the constraint is deferred.
    pub fn defer_until(&self) -> Option<u32> {
        self.defer_until
    }

    /// Original OpenAI `response_format` JSON payload, if built via [`compile_response_format`].
    pub fn source_rf(&self) -> Option<&Value> {
        self.source_rf.as_ref()
    }

    /// A bitset with every token disallowed EXCEPT the model's end-of-generation tokens: when the
    /// document is complete, generation must stop rather than run on. End tokens are deliberately
    /// never produced by `allowed()`.
    pub fn end_mask(&self, stop_ids: &[u32]) -> Arc<Vec<u32>> {
        let words = if self.words > 0 {
            self.words
        } else {
            // Vocab not attached yet: size the bitset to the stop ids so the caller still gets a
            // usable mask instead of an empty one.
            vocab_words(stop_ids.iter().map(|&s| s as usize + 1).max().unwrap_or(0))
        };
        let mut bits = vec![0u32; words];
        for &s in stop_ids {
            let t = s as usize;
            if t < words * 32 {
                bits[t >> 5] |= 1u32 << (t & 31);
            }
        }
        Arc::new(bits)
    }

    /// Human-readable summary for logs.
    pub fn summary(&self) -> String {
        let root = &self.schemas[self.root as usize];
        let max_depth = self.schemas.iter().map(|s| s.depth).max().unwrap_or(0);
        let enum_values: usize = self.schemas.iter().map(|s| s.enum_str.len() + s.enum_int.len()).sum();
        let states = lock(&self.interner).states.len();
        let cached = lock(&self.cache).len();
        let vocab = if self.vocab_size == 0 {
            "unset".to_string()
        } else {
            format!("{} tokens/{} words", self.vocab_size, self.words)
        };
        format!(
            "json_schema: root={} properties={} required={} additionalProperties={} items={} enum_values={} schemas={} max_depth={} states={} cached_masks={} vocab={}",
            root.ty.name(),
            root.props.len(),
            root.required.len(),
            root.additional,
            root.items.is_some(),
            enum_values,
            self.schemas.len(),
            max_depth,
            states,
            cached,
            vocab,
        )
    }
}

/// Result of advancing a [`SchemaTracker`] by one emitted token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaStep {
    /// Constraint remains active (or waiting for its `defer_until` token).
    Continue,
    /// The JSON document is complete; the server should end the turn with finish reason `stop`.
    Complete,
    /// Token was refused or left zero valid continuations; abort the turn cleanly.
    Invalid,
}

/// Per-request / per-lane JSON-schema constrained decoding state shared by all 6 model families.
#[derive(Clone, Debug)]
pub struct SchemaTracker {
    mask: Arc<SchemaMask>,
    state: u32,
    armed: bool,
}

impl SchemaTracker {
    /// Create a fresh tracker for `mask` (immediately armed unless `mask.defer_until()` is set).
    pub fn new(mask: Arc<SchemaMask>) -> Self {
        let state = mask.start_state();
        let armed = mask.defer_until().is_none();
        Self { mask, state, armed }
    }

    /// True once the constraint is actively masking tokens (false while still inside a deferred
    /// reasoning block).
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Allowed-token bitset for the current state, or `None` while deferred.
    pub fn allowed_bitset(&self) -> Option<Arc<Vec<u32>>> {
        if !self.armed {
            return None;
        }
        Some(self.mask.allowed(self.state))
    }

    /// O(1) membership check for `tok` in the current allowed-token bitset (always `true` while deferred).
    #[inline]
    pub fn is_token_allowed(&self, tok: u32) -> bool {
        let Some(bits) = self.allowed_bitset() else {
            return true;
        };
        let t = tok as usize;
        bits.get(t >> 5)
            .map_or(false, |&word| ((word >> (t & 31)) & 1) != 0)
    }

    /// GaaD: sole forced token if armed and `|V_valid| == 1` in the current state.
    pub fn forced_token(&self) -> Option<u32> {
        if !self.armed {
            return None;
        }
        self.mask.forced_token(self.state)
    }

    /// GaaD: consecutive `|V_valid| == 1` forced tokens from the current state (empty while deferred).
    pub fn forced_chain(&self, max_len: usize) -> Vec<u32> {
        if !self.armed {
            return Vec::new();
        }
        self.mask.forced_chain(self.state, max_len)
    }

    /// Mask an FP32 logit slice covering global token ids `v0 .. v0 + logits.len()` in-place:
    /// every disallowed token becomes `-inf` (works identically for `T == 0` and `T > 0`).
    /// No-op while deferred.
    pub fn mask_f32_slice(&self, logits: &mut [f32], v0: usize) {
        let Some(bits) = self.allowed_bitset() else { return };
        for (i, lg) in logits.iter_mut().enumerate() {
            let t = v0 + i;
            let w = t >> 5;
            let allowed = bits.get(w).map_or(false, |&word| ((word >> (t & 31)) & 1) != 0);
            if !allowed {
                *lg = f32::NEG_INFINITY;
            }
        }
    }

    /// Advance the FSM by one emitted token.
    pub fn step(&mut self, tok: u32) -> SchemaStep {
        if !self.armed {
            if self.mask.defer_until() == Some(tok) {
                self.armed = true;
            }
            return SchemaStep::Continue;
        }
        match self.mask.step(self.state, tok) {
            None => SchemaStep::Invalid,
            Some(ns) => {
                self.state = ns;
                if self.mask.is_complete(ns) {
                    SchemaStep::Complete
                } else if self.mask.allowed(ns).iter().all(|&w| w == 0) {
                    SchemaStep::Invalid
                } else {
                    SchemaStep::Continue
                }
            }
        }
    }
}

/// Prepared `response_format` outcome for an HTTP request.
#[derive(Clone, Debug, Default)]
pub struct RequestSchema {
    /// Compiled + vocabulary-bound mask when enforcement is active for this request.
    pub mask: Option<Arc<SchemaMask>>,
    /// Human-readable reason when a `response_format` schema was requested but served unconstrained.
    pub unenforced: Option<String>,
}

impl RequestSchema {
    pub fn enforced(&self) -> bool {
        self.mask.is_some()
    }
    pub fn is_unenforced(&self) -> bool {
        self.unenforced.is_some()
    }
}

/// Shared per-tokenizer [`VocabTable`] cache (built once per distinct tokenizer; O(1) lookup).
pub fn vocab_table_for(tok: &crate::tokenizer::QwenTokenizer) -> VocabTable {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<(usize, String), VocabTable>>> = std::sync::OnceLock::new();
    let sample_ids: [u32; 12] = [0, 1, 2, 3, 7, 13, 31, 63, 127, 255, 511, 1024];
    let probe: Vec<u32> = sample_ids.iter().copied().filter(|&id| (id as usize) < tok.vocab_size()).collect();
    let sig = tok.decode(&probe, false).unwrap_or_default();
    let key = (tok.vocab_size(), sig);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = lock(map).get(&key).cloned() {
        return hit;
    }
    let t0 = std::time::Instant::now();
    let table = VocabTable::build(tok.vocab_pieces());
    crate::dreprintln!(
        "[schema] vocabulary table built: {} ids ({:.0} ms, cached per tokenizer)",
        table.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    lock(map).insert(key, table.clone());
    table
}

/// Compile and arm an OpenAI `response_format` payload respecting `--json-schema-enforce`.
///
/// Mirrors the trunk contract across all 6 families:
/// - Absent / `null` / `{"type":"text"}` -> neither enforced nor unenforced.
/// - `--json-schema-enforce on` + supported V1 schema -> `mask = Some(...)` (`x-json-schema-enforced: full`).
/// - `--json-schema-enforce off` or unsupported keyword or undeferrable thinking turn ->
///   served unconstrained with `unenforced = Some(...)` (`x-json-schema-enforced: none`).
pub fn compile_request_schema(
    rf: Option<&Value>,
    tok: &crate::tokenizer::QwenTokenizer,
    thinking_on: bool,
    defer_tok: Option<u32>,
) -> RequestSchema {
    compile_request_schema_with(
        rf,
        tok,
        thinking_on,
        defer_tok,
        crate::opts::on(crate::opt!("json-schema-enforce")),
    )
}

/// Deterministic variant of [`compile_request_schema`] taking an explicit `enforce_enabled` flag
/// (used by unit tests without mutating global CLI options).
pub fn compile_request_schema_with(
    rf: Option<&Value>,
    tok: &crate::tokenizer::QwenTokenizer,
    thinking_on: bool,
    defer_tok: Option<u32>,
    enforce_enabled: bool,
) -> RequestSchema {
    let Some(rf) = rf else { return RequestSchema::default() };
    let out = match compile_response_format(rf) {
        Ok(None) => return RequestSchema::default(),
        Ok(Some(mut m)) if enforce_enabled => {
            if thinking_on {
                match defer_tok {
                    Some(id) => m.set_defer_until(Some(id)),
                    None => {
                        let why = "thinking is enabled and the think-close marker is not a single token".to_string();
                        crate::metrics::schema_request(false);
                        return RequestSchema { mask: None, unenforced: Some(why) };
                    }
                }
            }
            m.set_vocab_table(&vocab_table_for(tok));
            crate::metrics::schema_request(true);
            RequestSchema { mask: Some(Arc::new(m)), unenforced: None }
        }
        Ok(Some(m)) => {
            crate::metrics::schema_request(false);
            RequestSchema {
                mask: None,
                unenforced: Some(format!(
                    "schema compiled ({}) but --json-schema-enforce is off",
                    m.summary()
                )),
            }
        }
        Err(e) => {
            crate::metrics::schema_request(false);
            RequestSchema { mask: None, unenforced: Some(format!("schema not compiled: {e}")) }
        }
    };
    out
}

/// Tokenizer-agnostic variant of [`compile_request_schema`] taking a prebuilt [`VocabTable`]
/// (used by families with native tiktoken/custom tokenizers such as Kimi-K3.1).
pub fn compile_request_schema_for_vocab(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    defer_tok: Option<u32>,
) -> RequestSchema {
    compile_request_schema_for_vocab_with(
        rf,
        vocab,
        thinking_on,
        defer_tok,
        crate::opts::on(crate::opt!("json-schema-enforce")),
    )
}

/// Deterministic variant of [`compile_request_schema_for_vocab`] taking an explicit `enforce_enabled` flag.
pub fn compile_request_schema_for_vocab_with(
    rf: Option<&Value>,
    vocab: &VocabTable,
    thinking_on: bool,
    defer_tok: Option<u32>,
    enforce_enabled: bool,
) -> RequestSchema {
    let Some(rf) = rf else { return RequestSchema::default() };
    match compile_response_format(rf) {
        Ok(None) => RequestSchema::default(),
        Ok(Some(mut m)) if enforce_enabled => {
            if thinking_on {
                if let Some(id) = defer_tok {
                    m.set_defer_until(Some(id));
                }
            }
            m.set_vocab_table(vocab);
            crate::metrics::schema_request(true);
            RequestSchema { mask: Some(Arc::new(m)), unenforced: None }
        }
        Ok(Some(m)) => {
            crate::metrics::schema_request(false);
            RequestSchema {
                mask: None,
                unenforced: Some(format!(
                    "schema compiled ({}) but --json-schema-enforce is off",
                    m.summary()
                )),
            }
        }
        Err(e) => {
            crate::metrics::schema_request(false);
            RequestSchema { mask: None, unenforced: Some(format!("schema not compiled: {e}")) }
        }
    }
}

/// Reconstruct an identical [`SchemaTracker`] on a TP worker rank from `(source_rf, defer_until)`.
pub fn rebuild_tp_tracker(
    spec: Option<&(Value, Option<u32>)>,
    tok: &crate::tokenizer::QwenTokenizer,
) -> Option<SchemaTracker> {
    let (rf, defer_tok) = spec?;
    let mut m = compile_response_format(rf).ok()??;
    m.set_vocab_table(&vocab_table_for(tok));
    m.set_defer_until(*defer_tok);
    Some(SchemaTracker::new(Arc::new(m)))
}

/// Attach `x-json-schema-enforced: full|none` to an HTTP response when `response_format` asked
/// for JSON/schema output. No-op for plain text requests.
pub fn attach_schema_header(resp: &mut axum::response::Response, enforced: bool, unenforced: bool) {
    let val = if enforced {
        "full"
    } else if unenforced {
        "none"
    } else {
        return;
    };
    if let Ok(v) = axum::http::HeaderValue::from_str(val) {
        resp.headers_mut().insert("x-json-schema-enforced", v);
    }
}

/// Pack per-row allowed-token bitsets for a batched GPU mask kernel (`[rows * nw]` words + `[rows]` flags).
/// Returns `None` when every row is unmasked (zero GPU work, zero kernel launch).
pub fn pack_row_bitsets(
    masks: &[Option<Arc<Vec<u32>>>],
    vocab: usize,
) -> Option<(Vec<u32>, Vec<i32>, usize)> {
    if !masks.iter().any(|m| m.is_some()) {
        return None;
    }
    let nw = vocab_words(vocab);
    let rows = masks.len();
    let mut words = vec![0u32; rows * nw];
    let mut flags = vec![0i32; rows];
    for (r, m) in masks.iter().enumerate() {
        if let Some(bits) = m {
            let take = bits.len().min(nw);
            words[r * nw..r * nw + take].copy_from_slice(&bits[..take]);
            flags[r] = 1;
        }
    }
    Some((words, flags, nw))
}

#[cfg(test)]
mod tracker_tests {
    use super::*;

    fn tiny_vocab() -> Vec<(u32, Vec<u8>)> {
        vec![
            (0, b"{".to_vec()),
            (1, b"}".to_vec()),
            (2, b"\"".to_vec()),
            (3, b"a".to_vec()),
            (4, b":".to_vec()),
            (5, b"1".to_vec()),
            (6, b"hello".to_vec()),
            (7, b"</think>".to_vec()),
        ]
    }

    #[test]
    fn tracker_masks_both_greedy_and_sampled_and_defers_past_think() {
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "tiny",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        });
        let mut mask = compile_response_format(&rf).unwrap().unwrap();
        assert_eq!(mask.source_rf(), Some(&rf));
        mask.set_vocab(tiny_vocab());
        mask.set_defer_until(Some(7));

        let mut tr = SchemaTracker::new(Arc::new(mask));
        // While deferred (thinking), nothing is masked and non-JSON tokens pass freely.
        assert!(!tr.is_armed());
        let mut lg = vec![1.0f32; 8];
        tr.mask_f32_slice(&mut lg, 0);
        assert!(lg.iter().all(|x| x.is_finite()));
        assert_eq!(tr.step(6), SchemaStep::Continue); // "hello" during thinking
        assert!(!tr.is_armed());
        assert_eq!(tr.step(7), SchemaStep::Continue); // </think> arms the schema!
        assert!(tr.is_armed());

        // Now armed: only '{' (id 0) can start the JSON object!
        let mut lg_shard0 = vec![0.5f32; 4];
        let mut lg_shard1 = vec![0.5f32; 4];
        tr.mask_f32_slice(&mut lg_shard0, 0);
        tr.mask_f32_slice(&mut lg_shard1, 4);
        assert!(lg_shard0[0].is_finite(), "token 0 ('{{') must be allowed");
        assert!(lg_shard0[1..].iter().all(|x| *x == f32::NEG_INFINITY));
        assert!(lg_shard1.iter().all(|x| *x == f32::NEG_INFINITY));

        // Walk {"a":1} to completion and verify pack_row_bitsets works cleanly.
        let packed = pack_row_bitsets(&[tr.allowed_bitset(), None], 8).unwrap();
        assert_eq!(packed.1, vec![1, 0]);
        assert_eq!(packed.2, 1);
        assert!(pack_row_bitsets(&[None, None], 8).is_none());

        for &tok in &[0u32, 2, 3, 2, 4, 5] {
            assert_eq!(tr.step(tok), SchemaStep::Continue, "tok {tok}");
        }
        assert_eq!(tr.step(1), SchemaStep::Complete);
    }
}
