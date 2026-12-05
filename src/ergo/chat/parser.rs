//! `ergo::chat::parser` — Token-ID streaming parser for Amazon Ergo's CONTROL-token protocol.
//!
//! Operates strictly on token IDs (`<ctrl1>/<ctrl2>` reasoning, `<ctrl3>/<ctrl4>` tool calls,
//! `<eos>` / `<ctrl100>` turn termination) — NEVER parses decoded strings for `<ctrl...>` tags!
//! Integrates `crate::tool_scrub` resilience on parsed tool-call JSON payloads.

use super::tokenizer::ErgoTokenizer;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErgoParsedToolCall {
    pub id: String,
    pub index: usize,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErgoStreamDelta {
    None,
    Reasoning(String),
    Content(String),
    ToolCall(ErgoParsedToolCall),
    Stop { finish_reason: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Reasoning,
    Content,
    ToolCall,
}

/// Incremental token-ID streaming parser for Ergo's `<ctrl1>/<ctrl2>` and `<ctrl3>/<ctrl4>` spans.
pub struct ErgoStreamParser {
    state: ParserState,
    tool_buf_ids: Vec<u32>,
    text_buf_ids: Vec<u32>,
    emitted_len: usize,
    utf8_hold_streak: usize,
    tool_count: usize,
    pub reasoning_tokens: usize,
    pub content_tokens: usize,
}

impl ErgoStreamParser {
    pub fn new(starts_in_reasoning: bool) -> Self {
        Self {
            state: if starts_in_reasoning {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            tool_buf_ids: Vec::new(),
            text_buf_ids: Vec::new(),
            emitted_len: 0,
            utf8_hold_streak: 0,
            tool_count: 0,
            reasoning_tokens: 0,
            content_tokens: 0,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        self.state == ParserState::Reasoning
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_count > 0
    }

    pub fn state_str(&self) -> &'static str {
        match self.state {
            ParserState::Reasoning => "reasoning",
            ParserState::Content => "content",
            ParserState::ToolCall => "tool_call",
        }
    }

    pub fn tool_buf_len(&self) -> usize {
        self.tool_buf_ids.len()
    }

    pub fn utf8_hold_streak(&self) -> usize {
        self.utf8_hold_streak
    }

    fn flush_text_delta(&mut self, tok: &ErgoTokenizer) -> String {
        let full = tok.decode(&self.text_buf_ids, true).unwrap_or_default();
        if full.len() > self.emitted_len {
            // Ensure start index is always a valid UTF-8 char boundary even if BPE/UTF-8 merging shifts bytes.
            let mut start = self.emitted_len;
            while start > 0 && !full.is_char_boundary(start) {
                start -= 1;
            }
            let slice = &full[start..];
            if slice.ends_with('\u{FFFD}') {
                self.utf8_hold_streak += 1;
                return String::new();
            }
            self.utf8_hold_streak = 0;
            let out = slice.to_string();
            self.emitted_len = full.len();
            // Keep decode strictly O(1) across 10K-32K reasoning traces by sliding `text_buf_ids`
            // down to a 16-token context window once cleanly flushed!
            if self.text_buf_ids.len() >= 128 {
                let drop_n = self.text_buf_ids.len() - 16;
                self.text_buf_ids.drain(0..drop_n);
                self.emitted_len = tok.decode(&self.text_buf_ids, true).unwrap_or_default().len();
            }
            out
        } else {
            String::new()
        }
    }

    fn reset_text_buf(&mut self) {
        self.text_buf_ids.clear();
        self.emitted_len = 0;
        self.utf8_hold_streak = 0;
    }

    /// Feed a single generated token ID and receive any resulting SSE delta.
    pub fn push_token(&mut self, id: u32, tok: &ErgoTokenizer) -> ErgoStreamDelta {
        let c = &tok.ctrl;

        if tok.is_stop(id) {
            let reason = if self.tool_count > 0 { "tool_calls" } else { "stop" };
            return ErgoStreamDelta::Stop { finish_reason: reason };
        }

        if id == c.ctrl1_think_open {
            self.reset_text_buf();
            self.state = ParserState::Reasoning;
            return ErgoStreamDelta::None;
        }
        if id == c.ctrl2_think_close {
            self.reset_text_buf();
            self.state = ParserState::Content;
            return ErgoStreamDelta::None;
        }
        if id == c.ctrl3_tool_open {
            self.reset_text_buf();
            self.tool_buf_ids.clear();
            self.state = ParserState::ToolCall;
            return ErgoStreamDelta::None;
        }
        if id == c.ctrl4_tool_close {
            let raw = tok.decode(&self.tool_buf_ids, true).unwrap_or_default();
            self.tool_buf_ids.clear();
            self.state = ParserState::Content;
            let tc = parse_tool_payload(&raw, self.tool_count);
            self.tool_count += 1;
            return ErgoStreamDelta::ToolCall(tc);
        }
        if tok.is_control(id) {
            // Ignore any other unknown CONTROL token IDs cleanly.
            return ErgoStreamDelta::None;
        }

        match self.state {
            ParserState::ToolCall => {
                self.tool_buf_ids.push(id);
                ErgoStreamDelta::None
            }
            ParserState::Reasoning => {
                self.reasoning_tokens += 1;
                self.text_buf_ids.push(id);
                let delta = self.flush_text_delta(tok);
                if delta.is_empty() {
                    ErgoStreamDelta::None
                } else {
                    ErgoStreamDelta::Reasoning(delta)
                }
            }
            ParserState::Content => {
                self.content_tokens += 1;
                self.text_buf_ids.push(id);
                let delta = self.flush_text_delta(tok);
                if delta.is_empty() {
                    ErgoStreamDelta::None
                } else {
                    ErgoStreamDelta::Content(delta)
                }
            }
        }
    }

    /// Force-close any dangling tool call at max_tokens truncation.
    pub fn finish(&mut self, tok: &ErgoTokenizer) -> Option<ErgoParsedToolCall> {
        if self.state == ParserState::ToolCall && !self.tool_buf_ids.is_empty() {
            let raw = tok.decode(&self.tool_buf_ids, true).unwrap_or_default();
            self.tool_buf_ids.clear();
            self.state = ParserState::Content;
            let tc = parse_tool_payload(&raw, self.tool_count);
            self.tool_count += 1;
            return Some(tc);
        }
        None
    }
}

fn parse_tool_payload(raw: &str, index: usize) -> ErgoParsedToolCall {
    let trimmed = raw.trim();
    // Apply lightweight brace-extraction resilience if the model emitted whitespace/fences around JSON.
    let json_slice = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(s), Some(e)) if s <= e => &trimmed[s..=e],
        _ => trimmed,
    };
    let (name, args) = if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_slice) {
        let n = v
            .get("name")
            .and_then(|x| x.as_str())
            .unwrap_or("unknown_tool")
            .to_string();
        let a = match v.get("arguments").or_else(|| v.get("parameters")) {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_string(),
        };
        (n, a)
    } else {
        ("raw_tool_call".to_string(), serde_json::json!({ "raw": trimmed }).to_string())
    };
    ErgoParsedToolCall {
        id: format!("call_ergo_{index}"),
        index,
        name,
        arguments: args,
    }
}
