//! Output assembler converting token IDs -> Ling-3.2 `<think>` / `<tool_call>` / content deltas
//! and OpenAI JSON / SSE responses.

use super::forward::{End, SpecStats};
use crate::ling32::chat::parse::{Event, StreamParser, ToolCatalogue};
use crate::tokenizer::{QwenTokenizer, StreamByteDecoder};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    Call { index: usize, id: String, name: String, arguments: String },
}

/// Longest suffix of `s` (in bytes, UTF-8 char-boundary safe) that is a proper prefix of `marker`.
pub fn partial_overlap(s: &str, marker: &str) -> usize {
    let mut best = 0;
    for (k, _) in marker.char_indices().skip(1) {
        if s.ends_with(&marker[..k]) {
            best = k;
        }
    }
    best
}

/// UTF-8-safe streaming stop-sequence filter shared by Ling-3.2 chat content and `/v1/completions`.
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new(), stopped: false }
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

pub struct Assembler {
    parser: StreamParser,
    dec: StreamByteDecoder,
    eos_ids: Vec<u32>,
    stops: StopMatcher,
    calls: usize,
    pub tokens: usize,
}

impl Assembler {
    pub fn new(
        tok: &QwenTokenizer,
        in_thinking: bool,
        tools_enabled: bool,
        cat: ToolCatalogue,
        max_calls: Option<usize>,
        eos_ids: Vec<u32>,
    ) -> Self {
        Self::with_stops(tok, in_thinking, tools_enabled, cat, max_calls, eos_ids, Vec::new())
    }

    pub fn with_stops(
        tok: &QwenTokenizer,
        in_thinking: bool,
        tools_enabled: bool,
        cat: ToolCatalogue,
        max_calls: Option<usize>,
        eos_ids: Vec<u32>,
        stops: Vec<String>,
    ) -> Self {
        Self {
            parser: StreamParser::new(in_thinking, tools_enabled, cat, max_calls),
            dec: tok.stream_decoder(),
            eos_ids,
            stops: StopMatcher::new(stops),
            calls: 0,
            tokens: 0,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stops.stopped
    }

    fn lift(&mut self, evs: Vec<Event>) -> Vec<Delta> {
        let mut out = Vec::with_capacity(evs.len());
        for e in evs {
            if self.stops.stopped {
                break;
            }
            match e {
                Event::Reasoning(s) => {
                    if !s.is_empty() {
                        out.push(Delta::Reasoning(s));
                    }
                }
                Event::Content(s) => {
                    let emit = self.stops.push(&s);
                    if !emit.is_empty() {
                        out.push(Delta::Content(emit));
                    }
                }
                Event::Call(c) => {
                    let tail = self.stops.finish();
                    if !tail.is_empty() {
                        out.push(Delta::Content(tail));
                    }
                    let index = self.calls;
                    self.calls += 1;
                    out.push(Delta::Call {
                        index,
                        id: format!("call_{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed)),
                        name: c.name,
                        arguments: c.arguments,
                    });
                }
            }
        }
        out
    }

    pub fn push(&mut self, id: u32) -> Vec<Delta> {
        self.tokens += 1;
        if self.stops.stopped || self.eos_ids.contains(&id) {
            return Vec::new();
        }
        let piece = self.dec.push(id);
        if piece.is_empty() {
            return Vec::new();
        }
        let evs = self.parser.push(&piece);
        self.lift(evs)
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let evs = self.parser.finish();
        let mut out = self.lift(evs);
        let tail = self.stops.finish();
        if !tail.is_empty() {
            out.push(Delta::Content(tail));
        }
        out
    }

    pub fn calls(&self) -> usize {
        self.calls
    }
}

pub fn finish_reason(end: End, calls: usize) -> &'static str {
    if calls > 0 {
        "tool_calls"
    } else if end == End::Length {
        "length"
    } else {
        "stop"
    }
}

/// WP08 / vLLM extension field: present ONLY when the loop detector stopped the stream.
pub fn stop_reason(end: End) -> Option<&'static str> {
    match end {
        End::LoopDetected => Some("loop_detected"),
        _ => None,
    }
}

fn call_json(index: Option<usize>, id: &str, name: &str, arguments: &str) -> Value {
    let mut c = json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
    if let Some(i) = index {
        c["index"] = json!(i);
    }
    c
}

fn usage_value(prompt: usize, completion: usize, spec: SpecStats) -> Value {
    let mut u = serde_json::Map::new();
    u.insert("prompt_tokens".into(), json!(prompt));
    u.insert("completion_tokens".into(), json!(completion));
    u.insert("total_tokens".into(), json!(prompt + completion));
    if spec.drafted > 0 {
        let rejected = spec.drafted.saturating_sub(spec.accepted);
        let mut details = serde_json::Map::new();
        details.insert("accepted_prediction_tokens".into(), json!(spec.accepted));
        details.insert("rejected_prediction_tokens".into(), json!(rejected));
        u.insert("accepted_prediction_tokens".into(), json!(spec.accepted));
        u.insert("rejected_prediction_tokens".into(), json!(rejected));
        u.insert("completion_tokens_details".into(), Value::Object(details));
    }
    Value::Object(u)
}

pub fn chat_json(
    id: &str,
    created: i64,
    model: &str,
    deltas: &[Delta],
    end: End,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Value {
    chat_json_with_spec(id, created, model, deltas, end, prompt_tokens, completion_tokens, SpecStats::default())
}

#[allow(clippy::too_many_arguments)]
pub fn chat_json_with_spec(
    id: &str,
    created: i64,
    model: &str,
    deltas: &[Delta],
    end: End,
    prompt_tokens: usize,
    completion_tokens: usize,
    spec: SpecStats,
) -> Value {
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for d in deltas {
        match d {
            Delta::Reasoning(s) => reasoning.push_str(s),
            Delta::Content(s) => content.push_str(s),
            Delta::Call { id, name, arguments, .. } => calls.push(call_json(None, id, name, arguments)),
        }
    }
    let mut msg = json!({
        "role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) }
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning);
    }
    if !calls.is_empty() {
        msg["tool_calls"] = Value::Array(calls);
    }
    let calls_len = msg.get("tool_calls").and_then(|v| v.as_array()).map_or(0, Vec::len);
    let mut choice = json!({
        "index": 0,
        "message": msg,
        "finish_reason": finish_reason(end, calls_len)
    });
    if let Some(sr) = stop_reason(end) {
        choice["stop_reason"] = json!(sr);
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": usage_value(prompt_tokens, completion_tokens, spec)
    })
}

fn sse_chunk(id: &str, created: i64, model: &str, delta: Value, finish: Option<&str>, stop: Option<&str>) -> String {
    let mut choice = json!({"index": 0, "delta": delta, "finish_reason": finish});
    if let Some(sr) = stop {
        choice["stop_reason"] = json!(sr);
    }
    format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [choice]
        })
    )
}

pub fn role_chunk(id: &str, created: i64, model: &str) -> String {
    sse_chunk(id, created, model, json!({"role": "assistant", "content": ""}), None, None)
}
pub fn delta_chunk(id: &str, created: i64, model: &str, d: &Delta) -> String {
    let delta = match d {
        Delta::Reasoning(s) => json!({"reasoning_content": s}),
        Delta::Content(s) => json!({"content": s}),
        Delta::Call { index, id: cid, name, arguments } => {
            json!({"tool_calls": [call_json(Some(*index), cid, name, arguments)]})
        }
    };
    sse_chunk(id, created, model, delta, None, None)
}
pub fn finish_chunk(id: &str, created: i64, model: &str, end: End, calls: usize) -> String {
    sse_chunk(id, created, model, json!({}), Some(finish_reason(end, calls)), stop_reason(end))
}
pub fn usage_chunk(id: &str, created: i64, model: &str, prompt: usize, completion: usize) -> String {
    usage_chunk_with_spec(id, created, model, prompt, completion, SpecStats::default())
}
pub fn usage_chunk_with_spec(id: &str, created: i64, model: &str, prompt: usize, completion: usize, spec: SpecStats) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage_value(prompt, completion, spec)
        })
    )
}
pub const DONE: &str = "data: [DONE]\n\n";

// `/v1/completions` (`text_completion`) builders (parity with Inkling-2 / DSV4.1 / shared server).
pub fn text_delta_chunk(id: &str, created: i64, model: &str, text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": null}]
        })
    )
}

pub fn text_finish_chunk(id: &str, created: i64, model: &str, end: End) -> String {
    let mut choice = json!({"text": "", "index": 0, "logprobs": null, "finish_reason": finish_reason(end, 0)});
    if let Some(sr) = stop_reason(end) {
        choice["stop_reason"] = json!(sr);
    }
    format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [choice]
        })
    )
}

pub fn text_usage_chunk(id: &str, created: i64, model: &str, prompt: usize, completion: usize, spec: SpecStats) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage_value(prompt, completion, spec)
        })
    )
}

pub fn text_completion_json(
    id: &str,
    created: i64,
    model: &str,
    text: &str,
    end: End,
    prompt: usize,
    completion: usize,
    spec: SpecStats,
) -> Value {
    let mut choice = json!({"text": text, "index": 0, "logprobs": null, "finish_reason": finish_reason(end, 0)});
    if let Some(sr) = stop_reason(end) {
        choice["stop_reason"] = json!(sr);
    }
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": usage_value(prompt, completion, spec)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_json_and_sse_emit_reasoning_content_and_tool_calls() {
        let deltas = vec![
            Delta::Reasoning("thinking step".into()),
            Delta::Content("Calling tool".into()),
            Delta::Call {
                index: 0,
                id: "call_0".into(),
                name: "lookup".into(),
                arguments: r#"{"q":"ling"}"#.into(),
            },
        ];
        let j = chat_json("chatcmpl-1", 123, "Ling-3.2-Air", &deltas, End::Stop, 10, 20);
        assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
        assert!(j["choices"][0].get("stop_reason").is_none());
        assert_eq!(j["choices"][0]["message"]["reasoning_content"], "thinking step");
        assert_eq!(j["choices"][0]["message"]["content"], "Calling tool");
        assert_eq!(j["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
        assert_eq!(j["usage"]["total_tokens"], 30);

        let c0 = delta_chunk("chatcmpl-1", 123, "Ling-3.2-Air", &deltas[0]);
        assert!(c0.contains("\"reasoning_content\":\"thinking step\""));
        let c2 = delta_chunk("chatcmpl-1", 123, "Ling-3.2-Air", &deltas[2]);
        assert!(c2.contains("\"tool_calls\"") && c2.contains("\"lookup\""));
    }

    #[test]
    fn loop_detected_emits_stop_with_loop_detected_stop_reason() {
        let deltas = vec![Delta::Content("partial".into())];
        let j = chat_json("chatcmpl-2", 123, "Ling-3.2-Air", &deltas, End::LoopDetected, 10, 300);
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
        assert_eq!(j["choices"][0]["stop_reason"], "loop_detected");

        let fc = finish_chunk("chatcmpl-2", 123, "Ling-3.2-Air", End::LoopDetected, 0);
        assert!(fc.contains("\"finish_reason\":\"stop\""));
        assert!(fc.contains("\"stop_reason\":\"loop_detected\""));

        let fc_ok = finish_chunk("chatcmpl-2", 123, "Ling-3.2-Air", End::Stop, 0);
        assert!(fc_ok.contains("\"finish_reason\":\"stop\""));
        assert!(!fc_ok.contains("stop_reason"));
    }

    #[test]
    fn runaway_newline_stream_cuts_off_at_window_and_drops_held_newlines() {
        // Simulates seq 1175: prose followed by thousands of consecutive `\n` tokens (ID 198).
        let mut parser = StreamParser::new(false, true, ToolCatalogue::default(), None);
        let mut det = crate::loop_detect::LoopDetector::for_stop_on_loop(300, 3);
        let mut content = String::new();
        let mut emitted_toks = 0usize;
        let mut stopped = false;

        // First 3 prose tokens (distinct IDs)
        for (id, txt) in [(10u32, "Checking"), (11, " env"), (12, ".")] {
            emitted_toks += 1;
            for ev in parser.push(txt) {
                if let Event::Content(s) = ev { content.push_str(&s); }
            }
            assert!(!det.feed(id));
        }
        // Then 10,000 consecutive `\n` tokens (ID 198)
        for _ in 0..10_000 {
            emitted_toks += 1;
            for ev in parser.push("\n") {
                if let Event::Content(s) = ev { content.push_str(&s); }
            }
            if det.feed(198) {
                stopped = true;
                break;
            }
        }
        for ev in parser.finish() {
            if let Event::Content(s) = ev { content.push_str(&s); }
        }
        assert!(stopped, "loop detector must cut off runaway newline stream");
        assert_eq!(emitted_toks, 3 + 300);
        assert_eq!(det.fundamental_period(), Some(1));
        assert_eq!(content, "Checking env.");
    }

    #[test]
    fn stop_matcher_handles_split_utf8_and_partial_overlap() {
        let mut sm = StopMatcher::new(vec!["END🎉".into(), "STOP".into()]);
        let mut out = String::new();
        for piece in ["hello ", "EN", "D", "🎉", " trailing"] {
            out.push_str(&sm.push(piece));
            if sm.stopped {
                break;
            }
        }
        out.push_str(&sm.finish());
        assert!(sm.stopped);
        assert_eq!(out, "hello ");

        // Partial prefix that never completes flushes on finish().
        let mut sm2 = StopMatcher::new(vec!["STOP".into()]);
        let mut out2 = String::new();
        out2.push_str(&sm2.push("abc ST"));
        assert_eq!(out2, "abc ");
        assert!(!sm2.stopped);
        out2.push_str(&sm2.finish());
        assert_eq!(out2, "abc ST");
    }

    #[test]
    fn text_completion_json_and_sse_shapes() {
        let j = text_completion_json("cmpl-1", 42, "Ling-3.2-Air", "echo: hi", End::Stop, 5, 2, SpecStats::default());
        assert_eq!(j["object"], "text_completion");
        assert_eq!(j["choices"][0]["text"], "echo: hi");
        assert_eq!(j["choices"][0]["finish_reason"], "stop");
        assert_eq!(j["usage"]["total_tokens"], 7);
        assert!(text_delta_chunk("cmpl-1", 42, "Ling-3.2-Air", "hi").contains("\"object\":\"text_completion\""));
        assert!(text_finish_chunk("cmpl-1", 42, "Ling-3.2-Air", End::Length).contains("\"finish_reason\":\"length\""));
    }
}
