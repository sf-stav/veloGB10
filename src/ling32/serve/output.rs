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

pub struct Assembler {
    parser: StreamParser,
    dec: StreamByteDecoder,
    eos_ids: Vec<u32>,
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
        Self {
            parser: StreamParser::new(in_thinking, tools_enabled, cat, max_calls),
            dec: tok.stream_decoder(),
            eos_ids,
            calls: 0,
            tokens: 0,
        }
    }

    fn lift(&mut self, evs: Vec<Event>) -> Vec<Delta> {
        evs.into_iter()
            .map(|e| match e {
                Event::Reasoning(s) => Delta::Reasoning(s),
                Event::Content(s) => Delta::Content(s),
                Event::Call(c) => {
                    let index = self.calls;
                    self.calls += 1;
                    Delta::Call {
                        index,
                        id: format!("call_{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed)),
                        name: c.name,
                        arguments: c.arguments,
                    }
                }
            })
            .collect()
    }

    pub fn push(&mut self, id: u32) -> Vec<Delta> {
        self.tokens += 1;
        if self.eos_ids.contains(&id) {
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
        self.lift(evs)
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
}
