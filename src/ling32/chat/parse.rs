//! Ling-3.2 streaming and non-streaming output parser.
//!
//! Format emitted by `inclusionAI/Ling-3.2-air` (`chat_template.jinja`):
//!   - Reasoning: when `enable_thinking=true`, the generation prompt ends with `<role>ASSISTANT</role>\n<think>`,
//!     so the model begins immediately inside reasoning until `</think>`, then emits answer text and/or tool calls.
//!     When `enable_thinking=false`, the prompt ends with `<role>ASSISTANT</role>\n<think></think>`, so output starts
//!     directly in content mode.
//!   - Tool calls:
//!     ```xml
//!     <tool_call>func_name
//!     <arg_key>param1</arg_key>
//!     <arg_value>val1</arg_value>
//!     </tool_call>
//!     ```
//!   - Stop tokens: `<|role_end|>` (156895) and `<|endoftext|>` (156892).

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

/// Optional tool schema catalogue for coercing `<arg_value>` strings to JSON numbers/booleans/objects/arrays.
#[derive(Clone, Debug, Default)]
pub struct ToolCatalogue {
    /// tool_name -> param_name -> JSON schema object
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

/// Coerce raw `<arg_value>` text using the tool parameter schema (matching Ling-3.2's `tojson` template rule).
fn coerce_arg(raw: &str, schema: Option<&Value>) -> Value {
    let trimmed = raw.trim();
    let ty = schema.and_then(|s| s.get("type")).and_then(|t| t.as_str());
    match ty {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => trimmed.parse::<i64>().map(|n| Value::Number(n.into())).unwrap_or_else(|_| Value::String(raw.to_string())),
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
        Some("array") | Some("object") => serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(raw.to_string())),
        _ => {
            // Schema absent or union type: try JSON parse for structured/primitive values, fallback to string
            if trimmed == "true" { return Value::Bool(true); }
            if trimmed == "false" { return Value::Bool(false); }
            if trimmed == "null" { return Value::Null; }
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

/// Parse one `<tool_call>...</tool_call>` body: `NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>...`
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

/// Streaming parser for Ling-3.2 replies (handles partial tag prefixes and separator newlines
/// cleanly across arbitrary token boundaries, byte-identical to single-shot parsing).
pub struct StreamParser {
    mode: Mode,
    buf: String,
    cat: ToolCatalogue,
    max_calls: Option<usize>,
    calls_emitted: usize,
    tools_enabled: bool,
    /// Strip leading `\n` tokens arriving immediately after `</think>` (even across token boundaries).
    trim_leading_nl: bool,
}

impl StreamParser {
    /// `in_thinking`: true when the rendered prompt opened `<think>` (i.e. `enable_thinking == true`).
    pub fn new(in_thinking: bool, tools_enabled: bool, cat: ToolCatalogue, max_calls: Option<usize>) -> Self {
        Self {
            mode: if in_thinking { Mode::Thinking } else { Mode::Content },
            buf: String::new(),
            cat,
            max_calls,
            calls_emitted: 0,
            tools_enabled,
            trim_leading_nl: false,
        }
    }

    /// Length of the longest suffix of `s` that is a strict prefix of `tag`.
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
                    // Trim leading newlines right after `</think>` across token boundaries (matches
                    // `content.lstrip('\n')` in `chat_template.jinja`).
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
                    if self.tools_enabled {
                        if let Some(pos) = self.buf.find(CALL_OPEN) {
                            let pre = self.buf[..pos].trim_end_matches('\n');
                            if !pre.is_empty() {
                                out.push(Event::Content(pre.to_string()));
                            }
                            self.buf.drain(..pos + CALL_OPEN.len());
                            self.mode = Mode::InCall;
                            continue;
                        }
                        // Hold back any `<tool_call>` prefix AND any `\n*` immediately preceding it,
                        // because `<tool_call>` is a single special token (156896) and separator `\n`s
                        // arrive in earlier `push()` calls before `<tool_call>`. If normal text follows,
                        // the held `\n`s are flushed verbatim; if `<tool_call>` follows, they are trimmed,
                        // preventing the `+1 \n / turn` feedback ratchet with `chat_template.jinja`.
                        let tag_keep = Self::partial_suffix(&self.buf, CALL_OPEN);
                        let emit = self.buf[..self.buf.len() - tag_keep].trim_end_matches('\n').len();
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
                        let under_cap = self.max_calls.map_or(true, |m| self.calls_emitted < m);
                        if under_cap {
                            if let Some(c) = parse_one_call(&body, &self.cat) {
                                self.calls_emitted += 1;
                                out.push(Event::Call(c));
                            } else {
                                // Unparseable block falls back to visible content (never silently lost).
                                out.push(Event::Content(format!("{CALL_OPEN}{body}{CALL_CLOSE}")));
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
                if !rem.trim().is_empty() {
                    out.push(Event::Content(rem));
                }
            }
            Mode::InCall => {
                // Truncated tool call at max_tokens: emit raw text rather than corrupt JSON.
                out.push(Event::Content(format!("{CALL_OPEN}{rem}")));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_stream(chunks: &[&str], in_thinking: bool, tools_enabled: bool, cat: ToolCatalogue) -> (String, String, Vec<ParsedCall>) {
        let mut p = StreamParser::new(in_thinking, tools_enabled, cat, None);
        let mut evs = Vec::new();
        for ch in chunks {
            evs.extend(p.push(ch));
        }
        evs.extend(p.finish());
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        for e in evs {
            match e {
                Event::Reasoning(s) => r.push_str(&s),
                Event::Content(s) => c.push_str(&s),
                Event::Call(call) => calls.push(call),
            }
        }
        (r, c, calls)
    }

    #[test]
    fn parses_thinking_content_and_ling3_xml_tool_calls_streaming() {
        let tools = vec![serde_json::json!({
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
        let full = "Let me check.\n</think>\nChecking weather now.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n<arg_key>metric</arg_key>\n<arg_value>true</arg_value>\n</tool_call>";

        // Feed 3 bytes at a time to stress tag-boundary splitting!
        let mut p = StreamParser::new(true, true, cat, None);
        let mut evs = Vec::new();
        for ch in full.as_bytes().chunks(3) {
            evs.extend(p.push(std::str::from_utf8(ch).unwrap()));
        }
        evs.extend(p.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for e in evs {
            match e {
                Event::Reasoning(s) => reasoning.push_str(&s),
                Event::Content(s) => content.push_str(&s),
                Event::Call(c) => calls.push(c),
            }
        }
        assert_eq!(reasoning.trim(), "Let me check.");
        assert_eq!(content, "Checking weather now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["city"], "Tokyo");
        assert_eq!(parsed["days"], 3);
        assert_eq!(parsed["metric"], true);
    }

    #[test]
    fn token_boundary_tool_call_and_think_newlines_never_leak() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } }
            }
        })];
        let cat = ToolCatalogue::from_openai_tools(&tools);

        // 1. Realistic token stream where `</think>`, `\n`, `<tool_call>`, `</tool_call>` arrive as separate tokens.
        let toks = [
            "Plan.",
            "</think>",
            "\n",
            "Inspecting env.",
            "\n",
            "\n",
            "<tool_call>",
            "bash\n<arg_key>cmd</arg_key>\n<arg_value>ls</arg_value>\n",
            "</tool_call>",
            "\n",
            "<tool_call>",
            "bash\n<arg_key>cmd</arg_key>\n<arg_value>pwd</arg_value>\n",
            "</tool_call>",
            "\n",
        ];
        let (r, c, calls) = collect_stream(&toks, true, true, cat.clone());
        assert_eq!(r, "Plan.");
        assert_eq!(c, "Inspecting env.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[1].name, "bash");

        // Must match single-shot parsing identically (and 1-byte streaming identically).
        let joined = toks.concat();
        let (r1, c1, calls1) = collect_stream(&[joined.as_str()], true, true, cat.clone());
        assert_eq!((r1, c1, calls1), (r.clone(), c.clone(), calls.clone()));

        // 2. Pure multi-tool-call turn with zero prose must emit ZERO content (not "\n").
        let pure_calls = [
            "Thinking.",
            "</think>",
            "\n",
            "<tool_call>",
            "bash\n<arg_key>cmd</arg_key>\n<arg_value>a</arg_value>\n",
            "</tool_call>",
            "\n",
            "<tool_call>",
            "bash\n<arg_key>cmd</arg_key>\n<arg_value>b</arg_value>\n",
            "</tool_call>",
        ];
        let (rp, cp, callsp) = collect_stream(&pure_calls, true, true, cat.clone());
        assert_eq!(rp, "Thinking.");
        assert_eq!(cp, "");
        assert_eq!(callsp.len(), 2);

        // 3. Normal prose & HTML tags after `\n\n` must preserve all interior newlines verbatim.
        let prose = ["</think>", "\n", "Line 1", "\n", "\n", "<t", "able>", "ok", "\n\n", "Line 2"];
        let (_, c_prose, calls_prose) = collect_stream(&prose, true, true, cat);
        assert_eq!(c_prose, "Line 1\n\n<table>ok\n\nLine 2");
        assert!(calls_prose.is_empty());
    }

    #[test]
    fn thinking_disabled_starts_in_content() {
        let mut p = StreamParser::new(false, false, ToolCatalogue::default(), None);
        let mut evs = p.push("Direct answer 42.");
        evs.extend(p.finish());
        assert_eq!(evs, vec![Event::Content("Direct answer 42.".into())]);
    }
}
