//! Flint 1.1 streaming and non-streaming output parser (`flint_sglang/{reasoning_parser,tool_parser}.py` parity).
//!
//! Key protocol rules (`chat_template.jinja` + `FlintReasoningParser` + `FlintToolParser`):
//!   - Unlike Qwen/Ling templates that pre-open `<think>\n` inside the prompt, Flint ends the prompt
//!     with `<|assistant|>` (`150004`) and dynamically decides whether to start with `<think>...</think>`
//!     (`150006`..`150007`) or go straight into content / tool calls!
//!   - `StreamParser` therefore starts in `Mode::Content` (with `allow_think_entry = true` until non-empty
//!     content or a tool call begins) and enters `Mode::Thinking` dynamically upon `<think>`, handling
//!     arbitrary chunk/token boundaries cleanly.
//!   - Tool calls use XML tags:
//!     `<tool_call>func_name<arg_key>k1</arg_key><arg_value>v1</arg_value></tool_call>`
//!     with whitespace-trimmed function & key names and JSON-schema-aware value coercion (`ToolCatalogue`).

use serde_json::{Map, Value};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const CALL_OPEN: &str = "<tool_call>";
pub const CALL_CLOSE: &str = "</tool_call>";
pub const ARG_KEY_OPEN: &str = "<arg_key>";
pub const ARG_KEY_CLOSE: &str = "</arg_key>";
pub const ARG_VAL_OPEN: &str = "<arg_value>";
pub const ARG_VAL_CLOSE: &str = "</arg_value>";

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    Call(ParsedCall),
}

/// Tool schema catalogue for coercing `<arg_value>` strings to JSON numbers/booleans/objects/arrays.
#[derive(Clone, Debug, Default)]
pub struct ToolCatalogue {
    schemas: std::collections::HashMap<String, std::collections::HashMap<String, Value>>,
    allowed: Option<std::collections::HashSet<String>>,
}

impl ToolCatalogue {
    pub fn from_openai_tools(tools: &[Value]) -> Self {
        let mut schemas = std::collections::HashMap::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(|x| x.as_str()) else { continue };
            let mut pmap = std::collections::HashMap::new();
            if let Some(props) = f.pointer("/parameters/properties").and_then(|x| x.as_object()) {
                for (k, v) in props {
                    pmap.insert(k.clone(), v.clone());
                }
            }
            schemas.insert(name.to_string(), pmap);
        }
        Self { schemas, allowed: None }
    }

    pub fn only(mut self, name: &str) -> Self {
        let mut s = std::collections::HashSet::new();
        s.insert(name.to_string());
        self.allowed = Some(s);
        self
    }

    fn param_schema(&self, fn_name: &str, param: &str) -> Option<&Value> {
        self.schemas.get(fn_name).and_then(|m| m.get(param))
    }

    fn is_allowed(&self, fn_name: &str) -> bool {
        match &self.allowed {
            Some(set) => set.contains(fn_name),
            None => true,
        }
    }
}

fn coerce_arg(raw: &str, schema: Option<&Value>) -> Value {
    let trimmed = raw.trim();
    let ty = schema.and_then(|s| s.get("type")).and_then(|t| t.as_str());
    match ty {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => trimmed
            .parse::<i64>()
            .map(|n| Value::Number(n.into()))
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        Some("number") => trimmed
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        Some("boolean") => match trimmed {
            "true" | "True" => Value::Bool(true),
            "false" | "False" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            if trimmed == "true" {
                return Value::Bool(true);
            }
            if trimmed == "false" {
                return Value::Bool(false);
            }
            if trimmed == "null" {
                return Value::Null;
            }
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                    return v;
                }
            }
            if let Ok(n) = trimmed.parse::<i64>() {
                return Value::Number(n.into());
            }
            if let Ok(f) = trimmed.parse::<f64>() {
                if let Some(n) = serde_json::Number::from_f64(f) {
                    return Value::Number(n);
                }
            }
            Value::String(raw.to_string())
        }
    }
}

/// Parse one `<tool_call>...</tool_call>` body: `NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`
pub fn parse_one_call(body: &str, cat: &ToolCatalogue) -> Option<ParsedCall> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    let (name_part, mut rest) = match body.find(ARG_KEY_OPEN) {
        Some(idx) => (&body[..idx], &body[idx..]),
        None => (body, ""),
    };
    let name = name_part.trim().to_string();
    if name.is_empty() || !cat.is_allowed(&name) {
        return None;
    }
    let mut args = Map::new();
    while let Some(k0) = rest.find(ARG_KEY_OPEN) {
        let after_k0 = &rest[k0 + ARG_KEY_OPEN.len()..];
        let Some(k1) = after_k0.find(ARG_KEY_CLOSE) else { break };
        let key = after_k0[..k1].trim().to_string();
        let after_k1 = &after_k0[k1 + ARG_KEY_CLOSE.len()..];
        let Some(v0) = after_k1.find(ARG_VAL_OPEN) else { break };
        let after_v0 = &after_k1[v0 + ARG_VAL_OPEN.len()..];
        let Some(v1) = after_v0.find(ARG_VAL_CLOSE) else { break };
        let raw_val = &after_v0[..v1];
        let val = coerce_arg(raw_val, cat.param_schema(&name, &key));
        args.insert(key, val);
        rest = &after_v0[v1 + ARG_VAL_CLOSE.len()..];
    }
    Some(ParsedCall {
        name,
        arguments: serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into()),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Thinking,
    Content,
    InCall,
}

/// Streaming parser for Flint 1.1 replies (byte-identical between 1-byte streaming and full-shot parsing).
pub struct StreamParser {
    mode: Mode,
    buf: String,
    cat: ToolCatalogue,
    max_calls: Option<usize>,
    calls_emitted: usize,
    tools_enabled: bool,
    allow_think_open: bool,
    trim_leading_nl: bool,
}

impl StreamParser {
    pub fn new(tools_enabled: bool, cat: ToolCatalogue, max_calls: Option<usize>) -> Self {
        Self {
            mode: Mode::Content,
            buf: String::new(),
            cat,
            max_calls,
            calls_emitted: 0,
            tools_enabled,
            allow_think_open: true,
            trim_leading_nl: false,
        }
    }

    fn partial_suffix(s: &str, tag: &str) -> usize {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for n in (1..=max_len).rev() {
            if s.is_char_boundary(s.len() - n) && s.ends_with(&tag[..n]) {
                return n;
            }
        }
        0
    }

    pub fn push(&mut self, chunk: &str) -> Vec<Event> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            match self.mode {
                Mode::Thinking => {
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        if pos > 0 {
                            out.push(Event::Reasoning(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        self.mode = Mode::Content;
                        self.trim_leading_nl = true;
                    } else {
                        let keep = Self::partial_suffix(&self.buf, THINK_CLOSE);
                        let emit = self.buf.len() - keep;
                        if emit > 0 {
                            out.push(Event::Reasoning(self.buf[..emit].to_string()));
                            self.buf.drain(..emit);
                        }
                        break;
                    }
                }
                Mode::Content => {
                    if self.trim_leading_nl {
                        let nl = self.buf.bytes().take_while(|&b| b == b'\n').count();
                        if nl > 0 {
                            self.buf.drain(..nl);
                        }
                        if self.buf.is_empty() {
                            break;
                        }
                        self.trim_leading_nl = false;
                    }

                    // Dynamic `<think>` entry before answer content / tool calls:
                    if self.allow_think_open {
                        let ws_len = self.buf.bytes().take_while(|b| b.is_ascii_whitespace()).count();
                        let tail = &self.buf[ws_len..];
                        if tail.is_empty() {
                            // Hold leading whitespace until we know whether `<think>` follows
                            break;
                        }
                        if let Some(after) = tail.strip_prefix(THINK_OPEN) {
                            let rest = after.to_string();
                            self.buf = rest;
                            self.allow_think_open = false;
                            self.mode = Mode::Thinking;
                            continue;
                        }
                        if THINK_OPEN.starts_with(tail) {
                            // Partial `<think` prefix at start of turn — hold until disambiguated
                            break;
                        }
                        // Non-`<think>` content started — lock out `<think>` for the rest of the turn
                        self.allow_think_open = false;
                    }

                    if self.tools_enabled {
                        if let Some(pos) = self.buf.find(CALL_OPEN) {
                            let pre = self.buf[..pos].trim_end_matches('\n');
                            if !pre.is_empty() {
                                out.push(Event::Content(pre.to_string()));
                            }
                            self.buf.drain(..pos + CALL_OPEN.len());
                            self.mode = Mode::InCall;
                            self.trim_leading_nl = false;
                            continue;
                        }
                        let keep_tag = Self::partial_suffix(&self.buf, CALL_OPEN);
                        let before_tag = &self.buf[..self.buf.len() - keep_tag];
                        let keep_nl = before_tag.bytes().rev().take_while(|&b| b == b'\n').count();
                        let emit = self.buf.len() - keep_tag - keep_nl;
                        if emit > 0 {
                            out.push(Event::Content(self.buf[..emit].to_string()));
                            self.buf.drain(..emit);
                        }
                        break;
                    } else {
                        if !self.buf.is_empty() {
                            out.push(Event::Content(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }
                }
                Mode::InCall => {
                    if let Some(pos) = self.buf.find(CALL_CLOSE) {
                        let body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + CALL_CLOSE.len());
                        self.mode = Mode::Content;
                        self.trim_leading_nl = true;
                        let allowed_more = self.max_calls.map_or(true, |m| self.calls_emitted < m);
                        if allowed_more {
                            if let Some(call) = parse_one_call(&body, &self.cat) {
                                self.calls_emitted += 1;
                                out.push(Event::Call(call));
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        match self.mode {
            Mode::Thinking => out.push(Event::Reasoning(rem)),
            Mode::Content => {
                let s = if self.trim_leading_nl { rem.trim_start_matches('\n') } else { rem.as_str() };
                if !s.is_empty() {
                    out.push(Event::Content(s.to_string()));
                }
            }
            Mode::InCall => {
                let allowed_more = self.max_calls.map_or(true, |m| self.calls_emitted < m);
                if allowed_more {
                    if let Some(call) = parse_one_call(&rem, &self.cat) {
                        self.calls_emitted += 1;
                        out.push(Event::Call(call));
                    }
                }
            }
        }
        out
    }
}

/// Non-streaming convenience wrapper returning `(reasoning_content, content, tool_calls)`.
pub fn parse_full(
    text: &str,
    tools_enabled: bool,
    cat: ToolCatalogue,
    max_calls: Option<usize>,
) -> (Option<String>, Option<String>, Vec<ParsedCall>) {
    let mut p = StreamParser::new(tools_enabled, cat, max_calls);
    let mut evs = p.push(text);
    evs.extend(p.finish());
    let mut r = String::new();
    let mut c = String::new();
    let mut calls = Vec::new();
    for ev in evs {
        match ev {
            Event::Reasoning(s) => r.push_str(&s),
            Event::Content(s) => c.push_str(&s),
            Event::Call(tc) => calls.push(tc),
        }
    }
    (
        if r.is_empty() { None } else { Some(r) },
        if c.is_empty() { None } else { Some(c) },
        calls,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_dynamic_think_and_direct_content_identically_char_by_char() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                        "metric": { "type": "boolean" }
                    }
                }
            }
        })];
        let cat = ToolCatalogue::from_openai_tools(&tools);

        // Case A: Model starts with `<think>...</think>` then content + tool call
        let raw_a = "<think>Let's check Paris weather for 3 days.</think>\nChecking weather.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>true</arg_value></tool_call>";
        let (ra, ca, tca) = parse_full(raw_a, true, cat.clone(), None);
        assert_eq!(ra.as_deref(), Some("Let's check Paris weather for 3 days."));
        assert_eq!(ca.as_deref(), Some("Checking weather."));
        assert_eq!(tca.len(), 1);
        assert_eq!(tca[0].name, "get_weather");
        let parsed_args: Value = serde_json::from_str(&tca[0].arguments).unwrap();
        assert_eq!(parsed_args, json!({"city": "Paris", "days": 3, "metric": true}));

        // Verify 1-char streaming matches `parse_full` byte-for-byte
        let mut sp = StreamParser::new(true, cat.clone(), None);
        let mut r_s = String::new();
        let mut c_s = String::new();
        let mut tc_s = Vec::new();
        for ch in raw_a.chars() {
            for ev in sp.push(&ch.to_string()) {
                match ev {
                    Event::Reasoning(x) => r_s.push_str(&x),
                    Event::Content(x) => c_s.push_str(&x),
                    Event::Call(x) => tc_s.push(x),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                Event::Reasoning(x) => r_s.push_str(&x),
                Event::Content(x) => c_s.push_str(&x),
                Event::Call(x) => tc_s.push(x),
            }
        }
        assert_eq!(Some(r_s), ra);
        assert_eq!(Some(c_s), ca);
        assert_eq!(tc_s, tca);

        // Case B: Model skips `<think>` and directly emits content
        let raw_b = "42 is the answer.";
        let (rb, cb, tcb) = parse_full(raw_b, false, ToolCatalogue::default(), None);
        assert!(rb.is_none());
        assert_eq!(cb.as_deref(), Some("42 is the answer."));
        assert!(tcb.is_empty());
    }
}
