//! The reply's tokens through the parser to OpenAI shapes: `Assembler` (token ids in, deltas out), the non-streamed
//! `chat.completion` JSON and the streamed `chat.completion.chunk` frames. Structural tokens are told by id; ordinary tokens decode
//! through the shared byte-level stream decoder (a multi-byte character split across tokens is held until whole).

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use super::super::chat::catalogue::Catalogue;
use super::super::chat::parse::{Event, Finish, ParseError, ParseOptions, ReplyParser, Stats, Tok};
use super::super::chat::special::{is_reserved, TABLE};
use super::forward::End;
use super::metrics as m;
use crate::tokenizer::{QwenTokenizer, StreamByteDecoder};

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);

/// One thing the client sees, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta { Reasoning(String), Content(String), Call { index: usize, id: String, name: String, arguments: String } }

pub struct Assembler {
    parser: ReplyParser,
    dec: StreamByteDecoder,
    calls: usize,
    stops: Vec<String>,
    held: String,
    stopped: bool,
    pub tokens: usize,
    pub reasoning_tokens: usize,
}

pub fn is_structural(id: u32) -> bool { is_reserved(id) || TABLE.iter().any(|(_, i)| *i == id) }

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

/// UTF-8-safe streaming stop-sequence filter for raw `/v1/completions` text.
pub struct TextStopMatcher {
    stops: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl TextStopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new(), stopped: false }
    }
    pub fn push(&mut self, s: &str) -> String {
        if self.stopped || s.is_empty() { return String::new(); }
        if self.stops.is_empty() { return s.to_string(); }
        self.held.push_str(s);
        self.settle(false)
    }
    pub fn finish(&mut self) -> String {
        if self.stopped { return String::new(); }
        self.settle(true)
    }
    fn settle(&mut self, all: bool) -> String {
        if self.stops.is_empty() || self.held.is_empty() { return String::new(); }
        if let Some(i) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let keep = self.held[..i].to_string();
            self.held.clear();
            self.stopped = true;
            return keep;
        }
        let hold = if all { 0 } else { self.stops.iter().map(|st| partial_overlap(&self.held, st)).max().unwrap_or(0) };
        let cut = self.held.len().saturating_sub(hold);
        if cut > 0 { self.held.drain(..cut).collect() } else { String::new() }
    }
}

impl Assembler {
    pub fn new(tok: &QwenTokenizer, cat: Catalogue, opt: ParseOptions) -> Self {
        Self::with_stops(tok, cat, opt, Vec::new())
    }
    pub fn with_stops(tok: &QwenTokenizer, cat: Catalogue, opt: ParseOptions, stops: Vec<String>) -> Self {
        Self {
            parser: ReplyParser::new(cat, opt),
            dec: tok.stream_decoder(),
            calls: 0,
            stops,
            held: String::new(),
            stopped: false,
            tokens: 0,
            reasoning_tokens: 0,
        }
    }
    fn settle_content(&mut self, all: bool, out: &mut Vec<Delta>) {
        if self.stops.is_empty() || self.held.is_empty() { return; }
        if let Some(i) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let keep = self.held[..i].to_string();
            self.held.clear();
            self.stopped = true;
            if !keep.is_empty() { out.push(Delta::Content(keep)); }
            return;
        }
        let hold = if all { 0 } else { self.stops.iter().map(|st| partial_overlap(&self.held, st)).max().unwrap_or(0) };
        let cut = self.held.len().saturating_sub(hold);
        if cut > 0 {
            let emit: String = self.held.drain(..cut).collect();
            out.push(Delta::Content(emit));
        }
    }
    fn lift(&mut self, evs: Vec<Event>, flush: bool) -> Vec<Delta> {
        let mut out = Vec::with_capacity(evs.len());
        for e in evs {
            if self.stopped { break; }
            match e {
                Event::Reasoning(s) => {
                    if !s.is_empty() { out.push(Delta::Reasoning(s)); }
                }
                Event::Content(s) => {
                    if self.stops.is_empty() {
                        if !s.is_empty() { out.push(Delta::Content(s)); }
                    } else if !s.is_empty() {
                        self.held.push_str(&s);
                        self.settle_content(false, &mut out);
                    }
                }
                Event::Call(c) => {
                    self.settle_content(true, &mut out);
                    if self.stopped { break; }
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
        if flush && !self.stopped {
            self.settle_content(true, &mut out);
        }
        out
    }
    pub fn push(&mut self, id: u32) -> Result<Vec<Delta>, ParseError> {
        if self.stopped { return Ok(Vec::new()); }
        self.tokens += 1;
        let evs = if is_structural(id) { self.parser.feed(Tok::Special(id))? } else {
            let t = self.dec.push(id);
            if t.is_empty() { Vec::new() } else { self.parser.feed(Tok::Text(&t))? }
        };
        if evs.iter().any(|e| matches!(e, Event::Reasoning(_))) {
            self.reasoning_tokens += 1;
        }
        Ok(self.lift(evs, false))
    }
    pub fn finish(&mut self, end: End) -> Vec<Delta> {
        if self.stopped { return Vec::new(); }
        let evs = self.parser.finish(if end == End::Length { Finish::Length } else { Finish::Stop });
        self.lift(evs, true)
    }
    pub fn stopped(&self) -> bool { self.stopped }
    pub fn abort(&mut self) { self.parser.abort(); }
    pub fn stats(&self) -> &Stats { &self.parser.stats }
    pub fn calls(&self) -> usize { self.calls }
    pub fn parser_done(&self) -> bool { self.parser.is_done() }
}

/// Fold the parser's stats into `/metrics` (once per finished request).
pub fn count_stats(s: &Stats) {
    for r in &s.rejected { m::tool_reject(r.label()); }
    m::add(&m::TOOL_OVER_LIMIT, s.dropped_over_limit as u64);
    m::add(&m::TEXT_INVOCATIONS, s.text_invocations as u64);
    m::add(&m::CUT_CALLS, s.cut_calls as u64);
    m::add(&m::HEADERLESS_TEXT, s.headerless_text as u64);
    m::add(&m::TOOL_CALLS, s.calls as u64);
}

pub fn finish_reason(end: End, calls: usize) -> &'static str {
    if calls > 0 { "tool_calls" } else if end == End::Length { "length" } else { "stop" }
}

/// WP08 / vLLM extension field: present ONLY when the loop detector stopped the stream.
pub fn stop_reason(end: End) -> Option<&'static str> {
    match end {
        End::LoopDetected => Some("loop_detected"),
        _ => None,
    }
}

fn usage_json_ex(prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize, cached_tokens: usize) -> Value {
    let mut u = serde_json::Map::new();
    u.insert("prompt_tokens".into(), json!(prompt_tokens));
    u.insert("completion_tokens".into(), json!(completion_tokens));
    u.insert("total_tokens".into(), json!(prompt_tokens + completion_tokens));
    u.insert("prompt_tokens_details".into(), json!({"cached_tokens": cached_tokens}));
    if reasoning_tokens > 0 {
        u.insert("completion_tokens_details".into(), json!({"reasoning_tokens": reasoning_tokens.min(completion_tokens)}));
    }
    Value::Object(u)
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize) -> Value {
    usage_json_ex(prompt_tokens, completion_tokens, reasoning_tokens, 0)
}

fn call_json(index: Option<usize>, id: &str, name: &str, arguments: &str) -> Value {
    let mut c = json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
    if let Some(i) = index { c["index"] = json!(i); }
    c
}

/// The non-streamed reply body (with reasoning_tokens, cached_tokens & WP08 stop_reason).
#[allow(clippy::too_many_arguments)]
pub fn chat_json_full(
    id: &str,
    created: i64,
    model: &str,
    deltas: &[Delta],
    end: End,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    cached_tokens: usize,
) -> Value {
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for d in deltas { match d {
        Delta::Reasoning(s) => reasoning.push_str(s), Delta::Content(s) => content.push_str(s),
        Delta::Call { id, name, arguments, .. } => calls.push(call_json(None, id, name, arguments)),
    } }
    let mut msg = json!({"role": "assistant", "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) }});
    if !reasoning.is_empty() { msg["reasoning_content"] = Value::String(reasoning); }
    let fr = finish_reason(end, calls.len());
    if !calls.is_empty() { msg["tool_calls"] = Value::Array(calls); }
    let mut choice = json!({"index": 0, "message": msg, "finish_reason": fr});
    if let Some(sr) = stop_reason(end) { choice["stop_reason"] = json!(sr); }
    json!({"id": id, "object": "chat.completion", "created": created, "model": model,
           "choices": [choice],
           "usage": usage_json_ex(prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens)})
}

/// The non-streamed reply body (with reasoning_tokens details & WP08 stop_reason).
#[allow(clippy::too_many_arguments)]
pub fn chat_json_ex(
    id: &str,
    created: i64,
    model: &str,
    deltas: &[Delta],
    end: End,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
) -> Value {
    chat_json_full(id, created, model, deltas, end, prompt_tokens, completion_tokens, reasoning_tokens, 0)
}

/// The non-streamed reply body.
pub fn chat_json(id: &str, created: i64, model: &str, deltas: &[Delta], end: End, prompt_tokens: usize, completion_tokens: usize) -> Value {
    chat_json_ex(id, created, model, deltas, end, prompt_tokens, completion_tokens, 0)
}

fn chunk_sr(id: &str, created: i64, model: &str, delta: Value, finish: Option<&str>, sr: Option<&str>) -> String {
    let mut choice = json!({"index": 0, "delta": delta, "finish_reason": finish});
    if let Some(r) = sr { choice["stop_reason"] = json!(r); }
    format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [choice]}))
}
pub fn role_chunk(id: &str, created: i64, model: &str) -> String { chunk_sr(id, created, model, json!({"role": "assistant", "content": ""}), None, None) }
pub fn delta_chunk(id: &str, created: i64, model: &str, d: &Delta) -> String {
    let delta = match d {
        Delta::Reasoning(s) => json!({"reasoning_content": s}),
        Delta::Content(s) => json!({"content": s}),
        Delta::Call { index, id: cid, name, arguments } => json!({"tool_calls": [call_json(Some(*index), cid, name, arguments)]}),
    };
    chunk_sr(id, created, model, delta, None, None)
}
pub fn finish_chunk(id: &str, created: i64, model: &str, end: End, calls: usize) -> String {
    chunk_sr(id, created, model, json!({}), Some(finish_reason(end, calls)), stop_reason(end))
}
pub fn usage_chunk_full(id: &str, created: i64, model: &str, prompt: usize, completion: usize, reasoning_tokens: usize, cached_tokens: usize) -> String {
    format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
        "usage": usage_json_ex(prompt, completion, reasoning_tokens, cached_tokens)}))
}
pub fn usage_chunk_ex(id: &str, created: i64, model: &str, prompt: usize, completion: usize, reasoning_tokens: usize) -> String {
    usage_chunk_full(id, created, model, prompt, completion, reasoning_tokens, 0)
}
pub fn usage_chunk(id: &str, created: i64, model: &str, prompt: usize, completion: usize) -> String {
    usage_chunk_ex(id, created, model, prompt, completion, 0)
}

// `/v1/completions` (`text_completion`) builders
pub fn text_delta_chunk(id: &str, created: i64, model: &str, text: &str) -> String {
    format!("data: {}\n\n", json!({"id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": null}]}))
}
pub fn text_finish_chunk(id: &str, created: i64, model: &str, end: End) -> String {
    let mut choice = json!({"text": "", "index": 0, "logprobs": null, "finish_reason": finish_reason(end, 0)});
    if let Some(sr) = stop_reason(end) { choice["stop_reason"] = json!(sr); }
    format!("data: {}\n\n", json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [choice]}))
}
pub fn text_usage_chunk(id: &str, created: i64, model: &str, prompt: usize, completion: usize) -> String {
    format!("data: {}\n\n", json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [],
        "usage": usage_json(prompt, completion, 0)}))
}
pub fn text_completion_json(id: &str, created: i64, model: &str, text: &str, end: End, prompt: usize, completion: usize) -> Value {
    let mut choice = json!({"text": text, "index": 0, "logprobs": null, "finish_reason": finish_reason(end, 0)});
    if let Some(sr) = stop_reason(end) { choice["stop_reason"] = json!(sr); }
    json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [choice],
        "usage": usage_json(prompt, completion, 0)})
}
pub const DONE: &str = "data: [DONE]\n\n";
