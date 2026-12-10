//! `kimi31::serve::output` — Streaming-safe `StopMatcher` (zero partial-overlap leaks across SSE
//! token boundaries) and XTML-aware `KimiSchemaGuard` wrapping `crate::json_schema::SchemaTracker`.

use crate::json_schema::{SchemaMask, SchemaStep, SchemaTracker};
use std::sync::Arc;

pub fn partial_overlap(s: &str, marker: &str) -> usize {
    let mut best = 0;
    for (k, _) in marker.char_indices().skip(1) {
        if s.ends_with(&marker[..k]) {
            best = k;
        }
    }
    best
}

/// Streaming-safe stop-sequence matcher: buffers only the minimum suffix that could be a prefix of
/// any configured stop string, guaranteeing stop sequences spanning multiple BPE tokens never leak.
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            held: String::new(),
            stopped: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn push(&mut self, s: &str) -> String {
        if self.stopped || s.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return s.to_string();
        }
        self.held.push_str(s);
        self.settle(false)
    }

    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        self.settle(true)
    }

    fn settle(&mut self, all: bool) -> String {
        if self.stops.is_empty() || self.held.is_empty() {
            return String::new();
        }
        if let Some(i) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let keep = self.held[..i].to_string();
            self.held.clear();
            self.stopped = true;
            return keep;
        }
        let hold = if all {
            0
        } else {
            self.stops.iter().map(|st| partial_overlap(&self.held, st)).max().unwrap_or(0)
        };
        let cut = self.held.len().saturating_sub(hold);
        if cut > 0 {
            self.held.drain(..cut).collect()
        } else {
            String::new()
        }
    }
}

/// XTML-aware JSON-schema FSM guard for Kimi-K3.1:
///   * When `enable_thinking == false`, arms `SchemaTracker` from token 0.
///   * When `enable_thinking == true`, stays deferred through `<|open|>think<|sep|>...<|close|>think<|sep|><|open|>response<|sep|>`
///     and arms `SchemaTracker` on the exact token that opens the response section!
#[derive(Clone, Debug)]
pub struct KimiSchemaGuard {
    tracker: SchemaTracker,
    wait_response_open: bool,
    tail: String,
}

impl KimiSchemaGuard {
    pub fn new(mask: Arc<SchemaMask>, thinking_on: bool) -> Self {
        Self {
            tracker: SchemaTracker::new(mask),
            wait_response_open: thinking_on,
            tail: String::new(),
        }
    }

    pub fn is_armed(&self) -> bool {
        !self.wait_response_open && self.tracker.is_armed()
    }

    pub fn allowed_bitset(&self) -> Option<Arc<Vec<u32>>> {
        if self.wait_response_open {
            return None;
        }
        self.tracker.allowed_bitset()
    }

    #[inline]
    pub fn is_token_allowed(&self, tok: u32) -> bool {
        if self.wait_response_open {
            return true;
        }
        self.tracker.is_token_allowed(tok)
    }

    /// GaaD forced-token query (`|V_valid| == 1`), returning `None` while waiting for XTML response open.
    pub fn forced_token(&self) -> Option<u32> {
        if self.wait_response_open {
            return None;
        }
        self.tracker.forced_token()
    }

    /// Advance the guard by one emitted token `(tok_id, decoded_piece)`.
    pub fn step(&mut self, tok_id: u32, piece: &str) -> SchemaStep {
        if self.wait_response_open {
            self.tail.push_str(piece);
            if self.tail.len() > 256 {
                let keep_from = self.tail.len() - 128;
                let mut b = keep_from;
                while b < self.tail.len() && !self.tail.is_char_boundary(b) {
                    b += 1;
                }
                self.tail.drain(..b);
            }
            if self.tail.contains("<|open|>response<|sep|>") {
                self.wait_response_open = false;
                self.tail.clear();
            }
            return SchemaStep::Continue;
        }
        self.tracker.step(tok_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_matcher_holds_partial_overlap_and_truncates_cleanly() {
        let mut sm = StopMatcher::new(vec!["STOP_HERE".into()]);
        assert_eq!(sm.push("hello "), "hello ");
        assert_eq!(sm.push("STOP"), "");
        assert!(!sm.stopped);
        assert_eq!(sm.push("_HERE trailing"), "");
        assert!(sm.stopped);
        assert_eq!(sm.push("ignored"), "");
        assert_eq!(sm.finish(), "");
    }

    #[test]
    fn stop_matcher_flushes_non_matching_partial_prefix_on_finish() {
        let mut sm = StopMatcher::new(vec!["END!".into()]);
        assert_eq!(sm.push("abcEN"), "abc");
        assert!(!sm.stopped);
        assert_eq!(sm.finish(), "EN");
    }

    #[test]
    fn kimi_schema_guard_defers_until_xtml_response_open() {
        let tok = crate::kimi31::tok::Kimi31Tokenizer::test_byte_level();
        let vt = tok.vocab_table();
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "ans",
                "schema": {
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        });
        let rs = crate::json_schema::compile_request_schema_for_vocab_with(Some(&rf), &vt, false, None, true);
        let mask = rs.mask.expect("schema compiled");
        let mut g = KimiSchemaGuard::new(mask, true);
        assert!(!g.is_armed());
        assert!(g.allowed_bitset().is_none());
        assert_eq!(g.step(0, "thinking..."), SchemaStep::Continue);
        assert!(!g.is_armed());
        assert_eq!(g.step(0, "<|close|>think<|sep|>"), SchemaStep::Continue);
        assert!(!g.is_armed());
        assert_eq!(g.step(0, "<|open|>response<|sep|>"), SchemaStep::Continue);
        assert!(g.is_armed());
        let bits = g.allowed_bitset().expect("armed bitset");
        let brace = b'{' as usize;
        assert_ne!(bits[brace >> 5] & (1u32 << (brace & 31)), 0, "'{{' must be allowed");
        assert!(g.is_token_allowed(b'{' as u32));
        assert!(!g.is_token_allowed(b'x' as u32));
        // Walk `{"ok":` where after `"o` the next char `k` is uniquely forced (`|V_valid| == 1`)!
        assert_eq!(g.step(b'{' as u32, "{"), SchemaStep::Continue);
        assert_eq!(g.step(b'"' as u32, "\""), SchemaStep::Continue);
        assert_eq!(g.forced_token(), Some(b'o' as u32));
        assert_eq!(g.step(b'o' as u32, "o"), SchemaStep::Continue);
        assert_eq!(g.forced_token(), Some(b'k' as u32));
        assert_eq!(g.step(b'k' as u32, "k"), SchemaStep::Continue);
        assert_eq!(g.forced_token(), Some(b'"' as u32));
    }
}
