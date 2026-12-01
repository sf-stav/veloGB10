//! Gemma 4 streaming & batch response parser for reasoning (`<|channel>thought\n...<channel|>`)
//! and native tool calls (`<|tool_call>call:NAME{k:<|"|>v<|"|>,...}<tool_call|>`).
//!
//! Unlike JSON-wrapped tool calls, Gemma 4 uses:
//! - unquoted object keys (`key:val`)
//! - `<|"|>` as string delimiters (so literal `"` inside strings requires no escaping)
//! - standard JSON primitives for numbers, booleans (`true`/`false`), `null`, nested `{...}` and `[...]`
//! - multiple consecutive `<|tool_call>...<tool_call|>` blocks before `<turn|>` or `<|tool_response>`.
//!
//! This parser converts every valid call into standard OpenAI `{ name, arguments: "<valid JSON>" }`,
//! and handles arbitrary chunk boundaries during SSE streaming without leaking partial control tags.

use super::special::{
    CHANNEL_CLOSE, ESCAPE_QUOTE, THOUGHT_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TOOL_RESP_OPEN, TURN_CLOSE,
};
use anyhow::{bail, Result};
use serde_json::{Map, Value};

/// One parsed function call ready for OpenAI `tool_calls`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    /// Valid JSON object string (e.g., `{"city":"Paris","units":"c"}`).
    pub arguments_json: String,
}

/// Output event emitted by [`StreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Parse one Gemma 4 tool-call body `call:NAME{...}` (the text between `<|tool_call>` and `<tool_call|>`).
pub fn parse_tool_call_body(body: &str) -> Result<ParsedToolCall> {
    let s = body.trim();
    let rest = s
        .strip_prefix("call:")
        .ok_or_else(|| anyhow::anyhow!("gemma4 tool call missing 'call:' prefix: {s:?}"))?;
    let brace = rest
        .find('{')
        .ok_or_else(|| anyhow::anyhow!("gemma4 tool call missing '{{': {s:?}"))?;
    let name = rest[..brace].trim();
    if name.is_empty() {
        bail!("gemma4 tool call has empty function name");
    }
    let mut p = ValueParser::new(&rest[brace..]);
    let val = p.parse_object()?;
    p.skip_ws();
    if !p.is_eof() {
        bail!("gemma4 tool call trailing chars after object: {:?}", p.rest());
    }
    let arguments_json = serde_json::to_string(&val)?;
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments_json,
    })
}

/// Recursive-descent parser for Gemma 4's compact argument grammar:
/// - Objects: `{ key:val, key2:val2 }` (unquoted OR `<|"|>`-delimited OR `"..."`-quoted keys)
/// - Arrays: `[ val, val ]`
/// - Strings: `<|"|>...<|"|>` (primary) or `"..."` (fallback)
/// - Literals: `true`, `false`, `null`, JSON numbers.
struct ValueParser<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> ValueParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }
    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }
    fn is_eof(&self) -> bool {
        self.pos >= self.s.len()
    }
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }
    fn starts_with(&self, pat: &str) -> bool {
        self.rest().starts_with(pat)
    }

    fn parse_value(&mut self) -> Result<Value> {
        self.skip_ws();
        if self.starts_with(ESCAPE_QUOTE) {
            return Ok(Value::String(self.parse_escape_string()?));
        }
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(Value::String(self.parse_json_string()?)),
            Some(_) => self.parse_primitive(),
            None => bail!("unexpected EOF in Gemma 4 tool argument"),
        }
    }

    fn parse_escape_string(&mut self) -> Result<String> {
        if !self.starts_with(ESCAPE_QUOTE) {
            bail!("expected {ESCAPE_QUOTE}");
        }
        self.pos += ESCAPE_QUOTE.len();
        let rem = self.rest();
        let end = rem
            .find(ESCAPE_QUOTE)
            .ok_or_else(|| anyhow::anyhow!("unterminated {ESCAPE_QUOTE} string"))?;
        let out = rem[..end].to_string();
        self.pos += end + ESCAPE_QUOTE.len();
        Ok(out)
    }

    fn parse_json_string(&mut self) -> Result<String> {
        // Parse standard JSON string literal starting at `"`
        let start = self.pos;
        self.pos += 1;
        let bytes = self.s.as_bytes();
        let mut esc = false;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            self.pos += 1;
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                let raw = &self.s[start..self.pos];
                return Ok(serde_json::from_str::<String>(raw)?);
            }
        }
        bail!("unterminated quoted string")
    }

    fn parse_key(&mut self) -> Result<String> {
        self.skip_ws();
        if self.starts_with(ESCAPE_QUOTE) {
            return self.parse_escape_string();
        }
        if self.peek() == Some(b'"') {
            return self.parse_json_string();
        }
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b':' || b == b'}' || b == b',' || matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                break;
            }
            self.pos += 1;
        }
        let key = &self.s[start..self.pos];
        if key.is_empty() {
            bail!("empty object key at {:?}", self.rest());
        }
        Ok(key.to_string())
    }

    fn parse_object(&mut self) -> Result<Value> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            bail!("expected '{{' at {:?}", self.rest());
        }
        self.pos += 1;
        let mut map = Map::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            let key = self.parse_key()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                bail!("expected ':' after key {key:?} at {:?}", self.rest());
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => { self.pos += 1; }
                Some(b'}') => { self.pos += 1; return Ok(Value::Object(map)); }
                other => bail!("expected ',' or '}}' in object, got {other:?}"),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Value> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            bail!("expected '['");
        }
        self.pos += 1;
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(arr));
            }
            arr.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => { self.pos += 1; }
                Some(b']') => { self.pos += 1; return Ok(Value::Array(arr)); }
                other => bail!("expected ',' or ']' in array, got {other:?}"),
            }
        }
    }

    fn parse_primitive(&mut self) -> Result<Value> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                break;
            }
            self.pos += 1;
        }
        let tok = &self.s[start..self.pos];
        match tok {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            "null" => Ok(Value::Null),
            "" => bail!("empty value at {:?}", self.rest()),
            num => {
                if let Ok(i) = num.parse::<i64>() {
                    Ok(Value::Number(i.into()))
                } else if let Ok(f) = num.parse::<f64>() {
                    serde_json::Number::from_f64(f)
                        .map(Value::Number)
                        .ok_or_else(|| anyhow::anyhow!("non-finite number {num:?}"))
                } else {
                    // Graceful fallback for bare unquoted identifier values
                    Ok(Value::String(num.to_string()))
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Normal,
    InThought,
    InToolCall,
}

/// Incremental streaming parser that safely holds back partial control-token prefixes across
/// arbitrary token/UTF-8 chunk boundaries.
pub struct StreamParser {
    state: State,
    buf: String,
    tool_buf: String,
}

impl StreamParser {
    pub fn new(starts_in_thought: bool) -> Self {
        Self {
            state: if starts_in_thought { State::InThought } else { State::Normal },
            buf: String::new(),
            tool_buf: String::new(),
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParseEvent> {
        self.buf.push_str(chunk);
        self.drain(false)
    }

    /// True while inside `<|channel>thought\n ... <channel|>` (exact streaming reasoning-token tracking).
    #[inline]
    pub fn is_in_thought(&self) -> bool {
        self.state == State::InThought
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        loop {
            match self.state {
                State::InThought => {
                    if let Some(idx) = self.buf.find(CHANNEL_CLOSE) {
                        if idx > 0 {
                            events.push(ParseEvent::Reasoning(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + CHANNEL_CLOSE.len());
                        self.state = State::Normal;
                        continue;
                    }
                    let hold = if eof { 0 } else { partial_suffix_len(&self.buf, &[CHANNEL_CLOSE]) };
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        events.push(ParseEvent::Reasoning(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    break;
                }
                State::InToolCall => {
                    if let Some(idx) = self.buf.find(TOOL_CALL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..idx]);
                        self.buf.drain(..idx + TOOL_CALL_CLOSE.len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        match parse_tool_call_body(&raw) {
                            Ok(tc) => events.push(ParseEvent::ToolCall(tc)),
                            Err(_) => {
                                // Never silently drop output on malformed tool call — emit raw text.
                                events.push(ParseEvent::Content(format!("{TOOL_CALL_OPEN}{raw}{TOOL_CALL_CLOSE}")));
                            }
                        }
                        self.state = State::Normal;
                        continue;
                    }
                    let hold = if eof { 0 } else { partial_suffix_len(&self.buf, &[TOOL_CALL_CLOSE]) };
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        self.tool_buf.push_str(&self.buf[..emit]);
                        self.buf.drain(..emit);
                    }
                    if eof && !self.tool_buf.is_empty() {
                        let raw = std::mem::take(&mut self.tool_buf);
                        events.push(ParseEvent::Content(format!("{TOOL_CALL_OPEN}{raw}")));
                    }
                    break;
                }
                State::Normal => {
                    // Find earliest control marker among THOUGHT_OPEN, TOOL_CALL_OPEN, TURN_CLOSE, TOOL_RESP_OPEN.
                    let cands = [
                        (self.buf.find(THOUGHT_OPEN), 0u8, THOUGHT_OPEN.len()),
                        (self.buf.find(TOOL_CALL_OPEN), 1u8, TOOL_CALL_OPEN.len()),
                        (self.buf.find(TURN_CLOSE), 2u8, TURN_CLOSE.len()),
                        (self.buf.find(TOOL_RESP_OPEN), 2u8, TOOL_RESP_OPEN.len()),
                    ];
                    let best = cands
                        .into_iter()
                        .filter_map(|(pos, kind, len)| pos.map(|p| (p, kind, len)))
                        .min_by_key(|x| x.0);
                    if let Some((idx, kind, len)) = best {
                        if idx > 0 {
                            events.push(ParseEvent::Content(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + len);
                        match kind {
                            0 => self.state = State::InThought,
                            1 => { self.tool_buf.clear(); self.state = State::InToolCall; }
                            2 => {} // Strip trailing <turn|> or <|tool_response>
                            _ => unreachable!(),
                        }
                        continue;
                    }
                    let hold = if eof {
                        0
                    } else {
                        partial_suffix_len(&self.buf, &[THOUGHT_OPEN, TOOL_CALL_OPEN, TURN_CLOSE, TOOL_RESP_OPEN])
                    };
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        events.push(ParseEvent::Content(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    break;
                }
            }
        }
        events
    }
}

/// Longest suffix of `s` that is a strict prefix of any marker in `markers`.
fn partial_suffix_len(s: &str, markers: &[&str]) -> usize {
    let mut best = 0usize;
    for &m in markers {
        let max_k = s.len().min(m.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && m.is_char_boundary(k) && s.ends_with(&m[..k]) {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

/// Convenience one-shot parser for non-streaming responses.
pub fn parse_full(text: &str, starts_in_thought: bool) -> (String, String, Vec<ParsedToolCall>) {
    let mut p = StreamParser::new(starts_in_thought);
    let mut evs = p.push(text);
    evs.extend(p.finish());
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::new();
    for e in evs {
        match e {
            ParseEvent::Reasoning(s) => reasoning.push_str(&s),
            ParseEvent::Content(s) => content.push_str(&s),
            ParseEvent::ToolCall(tc) => tools.push(tc),
        }
    }
    (reasoning, content, tools)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_gemma4_tool_calls_with_escape_quotes() {
        let body = r#"call:search_docs{filters:{lang:<|"|>rust<|"|>,tags:[<|"|>gpu<|"|>,<|"|>rdma<|"|>]},limit:10,query:<|"|>quote "inside" works<|"|>,strict:true}"#;
        let tc = parse_tool_call_body(body).unwrap();
        assert_eq!(tc.name, "search_docs");
        let v: Value = serde_json::from_str(&tc.arguments_json).unwrap();
        assert_eq!(v["query"], r#"quote "inside" works"#);
        assert_eq!(v["limit"], 10);
        assert_eq!(v["strict"], true);
        assert_eq!(v["filters"]["lang"], "rust");
        assert_eq!(v["filters"]["tags"][1], "rdma");
    }

    #[test]
    fn streaming_parser_matches_full_across_byte_by_byte_splits() {
        let sample = "<|channel>thought\nLet me check weather.\n<channel|><|tool_call>call:get_weather{city:<|\"|>Tel Aviv<|\"|>,days:3}<tool_call|><|tool_call>call:ping{}<tool_call|>Done!<turn|>";
        let (r_full, c_full, t_full) = parse_full(sample, false);
        assert_eq!(r_full, "Let me check weather.\n");
        assert_eq!(c_full, "Done!");
        assert_eq!(t_full.len(), 2);
        assert_eq!(t_full[0].name, "get_weather");
        assert_eq!(t_full[1].name, "ping");
        assert_eq!(t_full[1].arguments_json, "{}");

        // Feed 1 char at a time to stress every partial marker boundary!
        let mut sp = StreamParser::new(false);
        let mut r_s = String::new();
        let mut c_s = String::new();
        let mut t_s = Vec::new();
        for ch in sample.chars() {
            let mut b = [0u8; 4];
            for ev in sp.push(ch.encode_utf8(&mut b)) {
                match ev {
                    ParseEvent::Reasoning(x) => r_s.push_str(&x),
                    ParseEvent::Content(x) => c_s.push_str(&x),
                    ParseEvent::ToolCall(tc) => t_s.push(tc),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                ParseEvent::Reasoning(x) => r_s.push_str(&x),
                ParseEvent::Content(x) => c_s.push_str(&x),
                ParseEvent::ToolCall(tc) => t_s.push(tc),
            }
        }
        assert_eq!((r_s, c_s, t_s), (r_full, c_full, t_full));
    }
}
