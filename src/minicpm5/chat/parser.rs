//! `minicpm5::chat::parser` — Streaming & full-turn `<think>...</think>` reasoning splitter
//! and MiniCPM5 XML tool-call parser:
//!   `<function name="fn"><param name="k">v</param><param name="code"><![CDATA[...]]></param></function>`

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiniCpm5ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // canonical JSON object string
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MiniCpm5ParsedTurn {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<MiniCpm5ToolCall>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<MiniCpm5ToolCall>,
}

/// Parse all `<function name="...">...</function>` XML blocks from `body`, returning
/// `(clean_content, tool_calls)`.
pub fn extract_xml_tool_calls(body: &str, id_prefix: &str) -> (String, Vec<MiniCpm5ToolCall>) {
    let mut clean = String::with_capacity(body.len());
    let mut calls = Vec::new();
    let mut rest = body;
    let mut call_idx = 0usize;

    while let Some(open_pos) = rest.find("<function ") {
        clean.push_str(&rest[..open_pos]);
        let after_open = &rest[open_pos..];
        let Some(close_pos) = after_open.find("</function>") else {
            // Unclosed tag: leave as literal content
            clean.push_str(after_open);
            return (clean.trim().to_string(), calls);
        };
        let block = &after_open[..close_pos];
        let after_close = &after_open[close_pos + "</function>".len()..];
        if let Some(gt) = block.find('>') {
            let hdr = &block[..gt];
            let inner = &block[gt + 1..];
            if let Some(fn_name) = extract_attr(hdr, "name") {
                let args = parse_xml_params(inner);
                let args_json = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
                calls.push(MiniCpm5ToolCall {
                    id: format!("{id_prefix}_{call_idx}"),
                    name: fn_name,
                    arguments: args_json,
                });
                call_idx += 1;
                rest = after_close;
                continue;
            }
        }
        // Malformed tag: keep literal
        clean.push_str(&after_open[..close_pos + "</function>".len()]);
        rest = after_close;
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn extract_attr(tag_hdr: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let p = tag_hdr.find(&needle)?;
    let rest = &tag_hdr[p + needle.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn parse_xml_params(inner: &str) -> Map<String, Value> {
    let mut map = Map::new();
    let mut rest = inner;
    while let Some(p_open) = rest.find("<param ") {
        let after = &rest[p_open..];
        let Some(gt) = after.find('>') else { break; };
        let hdr = &after[..gt];
        let after_gt = &after[gt + 1..];
        let Some(p_close) = after_gt.find("</param>") else { break; };
        let raw_val = &after_gt[..p_close];
        if let Some(pname) = extract_attr(hdr, "name") {
            let val_str = strip_cdata(raw_val);
            let parsed = parse_param_value(val_str);
            map.insert(pname, parsed);
        }
        rest = &after_gt[p_close + "</param>".len()..];
    }
    map
}

fn strip_cdata(s: &str) -> &str {
    let t = s.trim();
    if let Some(a) = t.strip_prefix("<![CDATA[") {
        if let Some(b) = a.strip_suffix("]]>") {
            return b;
        }
    }
    s
}

fn parse_param_value(s: &str) -> Value {
    let trimmed = s.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || trimmed == "true"
        || trimmed == "false"
        || trimmed == "null"
    {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        // Avoid stripping leading zeros from string IDs like "00123"
        if trimmed == i.to_string() {
            return Value::Number(i.into());
        }
    }
    if let Ok(f) = trimmed.parse::<f64>() {
        if trimmed.contains('.') && f.is_finite() {
            if let Some(n) = serde_json::Number::from_f64(f) {
                return Value::Number(n);
            }
        }
    }
    Value::String(s.to_string())
}

/// Full-turn parser (`prompt_started_in_think == true` when `enable_thinking` added `<think>\n` to prompt).
pub fn parse_full_turn(raw: &str, prompt_started_in_think: bool, id_prefix: &str) -> MiniCpm5ParsedTurn {
    let (reasoning, body) = if prompt_started_in_think {
        if let Some(p) = raw.find("</think>") {
            let r = raw[..p].trim().to_string();
            let b = raw[p + "</think>".len()..].trim_start_matches('\n');
            (if r.is_empty() { None } else { Some(r) }, b)
        } else {
            let r = raw.trim().to_string();
            return MiniCpm5ParsedTurn {
                reasoning_content: if r.is_empty() { None } else { Some(r) },
                content: String::new(),
                tool_calls: Vec::new(),
            };
        }
    } else if let Some(p) = raw.find("</think>") {
        let pre = &raw[..p];
        let r = pre.rsplit("<think>").next().unwrap_or("").trim().to_string();
        let b = raw[p + "</think>".len()..].trim_start_matches('\n');
        (if r.is_empty() { None } else { Some(r) }, b)
    } else {
        (None, raw)
    };

    let (content, tool_calls) = extract_xml_tool_calls(body, id_prefix);
    MiniCpm5ParsedTurn { reasoning_content: reasoning, content, tool_calls }
}

/// Incremental streaming parser for SSE chunks: emits reasoning/content tokens live with
/// minimal tag-boundary buffering, and extracts complete `<function ...>...</function>` tool calls.
pub struct MiniCpm5StreamParser {
    in_think: bool,
    in_fn: bool,
    buf: String,
    fn_buf: String,
    id_prefix: String,
    call_seq: usize,
}

impl MiniCpm5StreamParser {
    pub fn new(prompt_started_in_think: bool, id_prefix: impl Into<String>) -> Self {
        Self {
            in_think: prompt_started_in_think,
            in_fn: false,
            buf: String::new(),
            fn_buf: String::new(),
            id_prefix: id_prefix.into(),
            call_seq: 0,
        }
    }

    pub fn push(&mut self, piece: &str) -> StreamDelta {
        let mut out = StreamDelta::default();
        self.buf.push_str(piece);

        loop {
            if self.in_think {
                if let Some(pos) = self.buf.find("</think>") {
                    out.reasoning.push_str(&self.buf[..pos]);
                    self.buf.drain(..pos + "</think>".len());
                    // Trim immediate leading newlines right after `</think>`
                    let trim_n = self.buf.bytes().take_while(|&b| b == b'\n').count();
                    if trim_n > 0 {
                        self.buf.drain(..trim_n);
                    }
                    self.in_think = false;
                    continue;
                }
                let keep = partial_suffix_len(&self.buf, "</think>");
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.reasoning.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                break;
            } else if self.in_fn {
                self.fn_buf.push_str(&self.buf);
                self.buf.clear();
                if let Some(end) = self.fn_buf.find("</function>") {
                    let full_end = end + "</function>".len();
                    let block = self.fn_buf[..full_end].to_string();
                    let rem = self.fn_buf[full_end..].to_string();
                    self.fn_buf.clear();
                    self.in_fn = false;
                    let (extra, calls) = extract_xml_tool_calls(&block, &format!("{}_{}", self.id_prefix, self.call_seq));
                    self.call_seq += calls.len();
                    out.content.push_str(&extra);
                    out.tool_calls.extend(calls);
                    self.buf.push_str(&rem);
                    continue;
                }
                break;
            } else {
                if let Some(pos) = self.buf.find("<function ") {
                    if pos > 0 {
                        out.content.push_str(&self.buf[..pos]);
                    }
                    self.fn_buf.push_str(&self.buf[pos..]);
                    self.buf.clear();
                    self.in_fn = true;
                    continue;
                }
                let keep = partial_suffix_len(&self.buf, "<function ");
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.content.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> StreamDelta {
        let mut out = StreamDelta::default();
        if self.in_think {
            out.reasoning.push_str(&self.buf);
            self.buf.clear();
        } else if self.in_fn {
            self.fn_buf.push_str(&self.buf);
            self.buf.clear();
            let (extra, calls) = extract_xml_tool_calls(&self.fn_buf, &format!("{}_{}", self.id_prefix, self.call_seq));
            self.call_seq += calls.len();
            self.fn_buf.clear();
            out.content.push_str(&extra);
            out.tool_calls.extend(calls);
        } else {
            out.content.push_str(&self.buf);
            self.buf.clear();
        }
        out
    }
}

fn partial_suffix_len(s: &str, needle: &str) -> usize {
    let max_k = s.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == needle[..k] {
            return k;
        }
    }
    0
}
