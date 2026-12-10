//! `kimi31::chat` — Official Kimi-K3.1 XTML chat template renderer & streaming reasoning/tool-call parser.
//!
//! Byte-for-byte parity with Moonshot AI's `encoding_k3.py`:
//!   * Structural tags: `<|open|>tag key="val"<|sep|>...<|close|>tag<|sep|>` + `<|end_of_msg|>`
//!   * Attribute segments emitted separately (`" key"`, `'="'`, `escaped_val`, `'"'`) so BPE never merges across quotes
//!   * Assistant channels:
//!       - `<|open|>think<|sep|>...<|close|>think<|sep|>` (omitted when `enable_thinking == false`)
//!       - `<|open|>response<|sep|>...<|close|>response<|sep|>`
//!       - `<|open|>tools<|sep|><|open|>call tool="name" index="1"<|sep|><|open|>argument key="k" type="string"<|sep|>v<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>`
//!   * Internal system messages: `tool-declare`, `thinking-effort` (`low`/`medium`/`high`/`max`),
//!     `tool-choice` (`required`/`none`), `response-format` (`json_object`/`json_schema`).

use super::tok::EncodeSegment;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
}

#[derive(Clone, Debug, Default)]
pub struct RenderOpts {
    pub enable_thinking: bool,
    pub thinking_effort: Option<String>,
    pub tools: Vec<Value>,
    pub tool_choice: Option<String>,
    pub response_format: Option<Value>,
}

fn escape_attr(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;")
}

fn push_attr(out: &mut Vec<EncodeSegment>, key: &str, val: &str) {
    out.push(EncodeSegment::plain(format!(" {key}")));
    out.push(EncodeSegment::plain("=\""));
    let esc = escape_attr(val);
    if !esc.is_empty() {
        out.push(EncodeSegment::plain(esc));
    }
    out.push(EncodeSegment::plain("\""));
}

fn push_open(out: &mut Vec<EncodeSegment>, tag: &str, attrs: &[(&str, String)]) {
    out.push(EncodeSegment::special("<|open|>"));
    out.push(EncodeSegment::plain(tag));
    for (k, v) in attrs {
        push_attr(out, k, v);
    }
    out.push(EncodeSegment::special("<|sep|>"));
}

fn push_close(out: &mut Vec<EncodeSegment>, tag: &str) {
    out.push(EncodeSegment::special("<|close|>"));
    out.push(EncodeSegment::plain(tag));
    out.push(EncodeSegment::special("<|sep|>"));
}

fn push_end_message(out: &mut Vec<EncodeSegment>) {
    push_close(out, "message");
    out.push(EncodeSegment::special("<|end_of_msg|>"));
}

fn push_internal_system(out: &mut Vec<EncodeSegment>, msg_type: &str, body: &str) {
    push_open(
        out,
        "message",
        &[("role", "system".into()), ("type", msg_type.into())],
    );
    out.push(EncodeSegment::plain(body.trim()));
    push_end_message(out);
}

fn deep_sort_json(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut sorted: BTreeMap<&String, Value> = BTreeMap::new();
            for (k, val) in m {
                sorted.insert(k, deep_sort_json(val));
            }
            let mut out = Map::new();
            for (k, val) in sorted {
                out.insert(k.clone(), val);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(deep_sort_json).collect()),
        other => other.clone(),
    }
}

fn json_compact(v: &Value) -> String {
    serde_json::to_string(&deep_sort_json(v)).unwrap_or_else(|_| "[]".into())
}

fn render_tool_declare(out: &mut Vec<EncodeSegment>, tools: &[Value], dynamic: bool) {
    let schema = json_compact(&Value::Array(tools.to_vec()));
    let body = if dynamic {
        format!(
            "## New Tools Available\n\
             The system dynamically extends the toolset via lazy-loading.\n\
             You have access to all existing and extended tools.\n\
             Here are the specs for the extended tools.\n\n\
             ```json\n{schema}\n```"
        )
    } else {
        format!(
            "# Tools\n\
             Here are the available tools, described in JSONSchema.\n\n\
             ```json\n{schema}\n```"
        )
    };
    push_open(
        out,
        "message",
        &[("role", "system".into()), ("type", "tool-declare".into())],
    );
    out.push(EncodeSegment::plain(body));
    push_end_message(out);
}

fn xtml_arg_type(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

/// Original dimensions & expanded token count for one image in Kimi-K3.1 chat rendering
/// (`<|media_begin|>image {orig_w}x{orig_h}<|media_content|><|media_pad|><|media_end|>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePromptSpec {
    pub orig_w: usize,
    pub orig_h: usize,
    pub num_tokens: usize,
}

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";

/// Extract image URLs/paths from OpenAI-style `messages` in exact message/part traversal order.
/// Supports `{"type":"image_url","image_url":{"url":"..."}}`, `{"type":"image_url","image_url":"..."}`,
/// and `{"type":"image","image":"..."}` / `{"type":"image","url":"..."}`.
pub fn extract_image_urls(messages: &[ChatMessage]) -> Vec<String> {
    let mut urls = Vec::new();
    for msg in messages {
        if let Value::Array(arr) = &msg.content {
            for part in arr {
                let ty = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if ty == "image_url" || ty == "image" {
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                        .or_else(|| part.get("image").and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str))))
                        .or_else(|| part.get("url").and_then(Value::as_str))
                        .unwrap_or("");
                    urls.push(url.to_string());
                }
            }
        }
    }
    urls
}

/// Render an OpenAI chat conversation into exact Kimi-K3.1 XTML `EncodeSegment`s (`encoding_k3.py`).
pub fn render_chat_segments(messages: &[ChatMessage], opts: &RenderOpts) -> Vec<EncodeSegment> {
    render_chat_segments_with_sys_boundary(messages, opts).0
}

/// Same as `render_chat_segments`, also returning `sys_seg_end`: the segment index immediately
/// following the shared system/tool preamble (tool declarations + thinking-effort + leading
/// `system`/`developer` messages) for K6 non-evictable prefix pinning (`2612.00909`).
pub fn render_chat_segments_with_sys_boundary(
    messages: &[ChatMessage],
    opts: &RenderOpts,
) -> (Vec<EncodeSegment>, usize) {
    let (segs, sys_end, _) = render_chat_segments_with_boundaries(messages, opts);
    (segs, sys_end)
}

/// Same as `render_chat_segments`, returning `(segs, sys_seg_end, turn_seg_ends)`:
///   - `sys_seg_end`: end of shared system/tool preamble (K6 non-evictable prefix pinning)
///   - `turn_seg_ends`: segment indices immediately following each completed non-system
///     message (`<|close|>message<|sep|>`) for K16 `FrontierReplay` (`2611.26020`) checkpoints.
pub fn render_chat_segments_with_boundaries(
    messages: &[ChatMessage],
    opts: &RenderOpts,
) -> (Vec<EncodeSegment>, usize, Vec<usize>) {
    render_chat_segments_with_boundaries_and_images(messages, opts, &[])
}

/// Full multimodal Kimi-K3.1 XTML renderer emitting official K3 image framing
/// (`<|media_begin|>image {w}x{h}<|media_content|><|media_pad|><|media_end|>`) for each
/// image in `image_specs` (exact parity with `kimi_k3_vision_processing.py::make_image_prompt`
/// & `encoding_k3.py`). When `image_specs` is empty, falls back to bare `<|media_pad|>`.
pub fn render_chat_segments_with_boundaries_and_images(
    messages: &[ChatMessage],
    opts: &RenderOpts,
    image_specs: &[ImagePromptSpec],
) -> (Vec<EncodeSegment>, usize, Vec<usize>) {
    let mut img_cursor = 0usize;
    let mut out = Vec::new();

    // 1. Optional initial tool declaration system message
    if !opts.tools.is_empty() {
        render_tool_declare(&mut out, &opts.tools, false);
    }

    // 2. Optional thinking-effort internal system message
    if opts.enable_thinking {
        if let Some(ref eff) = opts.thinking_effort {
            if matches!(eff.as_str(), "low" | "medium" | "high" | "max") {
                push_internal_system(
                    &mut out,
                    "thinking-effort",
                    &format!(
                        "`thinking_effort` guides on how much to think in your thinking channel \
                         (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.\n\
                         Now the system is invoked with `thinking_effort={eff}`."
                    ),
                );
            }
        }
    }

    let mut sys_seg_end = out.len();
    let mut in_leading_sys = true;
    let mut turn_seg_ends: Vec<usize> = Vec::new();

    // 3. Conversation turns
    let mut last_tool_calls: Vec<String> = Vec::new();
    let mut tool_index: usize = 0;

    for msg in messages {
        let role = msg.role.as_str();
        let is_sys_msg = matches!(role, "system" | "developer");
        if !is_sys_msg {
            in_leading_sys = false;
        }
        if role == "system" && msg.tools.as_ref().map_or(false, |t| !t.is_empty()) {
            render_tool_declare(&mut out, msg.tools.as_deref().unwrap_or(&[]), true);
            if in_leading_sys {
                sys_seg_end = out.len();
            }
            continue;
        }
        if role == "tool" {
            tool_index += 1;
            let tool_name = msg
                .tool
                .as_deref()
                .or(msg.name.as_deref())
                .or_else(|| last_tool_calls.get(tool_index.saturating_sub(1)).map(String::as_str))
                .unwrap_or("tool");
            push_open(
                &mut out,
                "message",
                &[
                    ("role", "tool".into()),
                    ("tool", tool_name.into()),
                    ("index", tool_index.to_string()),
                ],
            );
            render_content_value(&msg.content, &mut out, image_specs, &mut img_cursor);
            push_end_message(&mut out);
            turn_seg_ends.push(out.len());
            continue;
        }

        let mut attrs: Vec<(&str, String)> = vec![("role", role.into())];
        if let Some(ref n) = msg.name {
            if !n.is_empty() {
                attrs.push(("name", n.clone()));
            }
        }
        push_open(&mut out, "message", &attrs);

        if role == "assistant" {
            last_tool_calls.clear();
            tool_index = 0;
            if opts.enable_thinking {
                push_open(&mut out, "think", &[]);
                if let Some(rc) = msg.reasoning_content.as_deref().or(msg.reasoning.as_deref()) {
                    if !rc.is_empty() {
                        out.push(EncodeSegment::plain(rc));
                    }
                }
                push_close(&mut out, "think");
            }
            push_open(&mut out, "response", &[]);
            render_content_value(&msg.content, &mut out, image_specs, &mut img_cursor);
            push_close(&mut out, "response");

            if let Some(ref tcs) = msg.tool_calls {
                if !tcs.is_empty() {
                    push_open(&mut out, "tools", &[]);
                    for (idx, tc) in tcs.iter().enumerate() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let fname = fn_obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown");
                        last_tool_calls.push(fname.to_string());
                        push_open(
                            &mut out,
                            "call",
                            &[("tool", fname.into()), ("index", (idx + 1).to_string())],
                        );
                        let args_val = fn_obj.get("arguments");
                        let parsed_obj = match args_val {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok(),
                            Some(Value::Object(m)) => Some(Value::Object(m.clone())),
                            _ => None,
                        };
                        if let Some(Value::Object(map)) = parsed_obj {
                            for (k, v) in map {
                                let ty = xtml_arg_type(&v);
                                let text = match v {
                                    Value::String(s) => s,
                                    other => serde_json::to_string(&other).unwrap_or_default(),
                                };
                                push_open(
                                    &mut out,
                                    "argument",
                                    &[("key", k), ("type", ty.into())],
                                );
                                if !text.is_empty() {
                                    out.push(EncodeSegment::plain(text));
                                }
                                push_close(&mut out, "argument");
                            }
                        } else if let Some(Value::String(raw_s)) = args_val {
                            if !raw_s.is_empty() {
                                push_open(&mut out, "json", &[("type", "object".into())]);
                                out.push(EncodeSegment::plain(raw_s));
                                push_close(&mut out, "json");
                            }
                        }
                        push_close(&mut out, "call");
                    }
                    push_close(&mut out, "tools");
                }
            }
        } else {
            render_content_value(&msg.content, &mut out, image_specs, &mut img_cursor);
        }
        push_end_message(&mut out);
        if in_leading_sys {
            sys_seg_end = out.len();
        } else {
            turn_seg_ends.push(out.len());
        }
    }

    // 4. Optional tool_choice & response_format internal system messages
    if let Some(ref tc) = opts.tool_choice {
        match tc.as_str() {
            "required" => push_internal_system(
                &mut out,
                "tool-choice",
                "The system is invoked with `tool_choice=required`.\nYou MUST call tools in the next message.",
            ),
            "none" => push_internal_system(
                &mut out,
                "tool-choice",
                "The system is invoked with `tool_choice=none`.\nYou MUST NOT call any tools in the next message.",
            ),
            _ => {}
        }
    }
    if let Some(ref rf) = opts.response_format {
        let rty = rf.get("type").and_then(Value::as_str).unwrap_or("");
        if rty == "json_object" {
            push_internal_system(
                &mut out,
                "response-format",
                "The system is invoked with `response_format=json_object`.\n\
                 Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.",
            );
        } else if rty == "json_schema" {
            let schema_val = rf
                .pointer("/json_schema/schema")
                .or_else(|| rf.pointer("/json_schema/json_schema"))
                .or_else(|| rf.get("json_schema"))
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let schema = json_compact(&schema_val);
            push_internal_system(
                &mut out,
                "response-format",
                &format!(
                    "The system is invoked with `response_format=json_schema`.\n\
                     Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.\n\
                     The JSON data must match the following schema:\n```json\n{schema}\n```"
                ),
            );
        }
    }

    // 5. Generation prompt for assistant (matches encoding_k3.py:678-680!)
    push_open(&mut out, "message", &[("role", "assistant".into())]);
    push_open(&mut out, if opts.enable_thinking { "think" } else { "response" }, &[]);
    (out, sys_seg_end, turn_seg_ends)
}

fn push_image_framing(out: &mut Vec<EncodeSegment>, image_specs: &[ImagePromptSpec], img_cursor: &mut usize) {
    if let Some(spec) = image_specs.get(*img_cursor) {
        *img_cursor += 1;
        out.push(EncodeSegment::special("<|media_begin|>"));
        out.push(EncodeSegment::plain(format!("image {}x{}", spec.orig_w, spec.orig_h)));
        out.push(EncodeSegment::special("<|media_content|>"));
        out.push(EncodeSegment::special("<|media_pad|>"));
        out.push(EncodeSegment::special("<|media_end|>"));
    } else {
        out.push(EncodeSegment::special("<|media_pad|>"));
    }
}

fn push_text_with_placeholders(
    s: &str,
    out: &mut Vec<EncodeSegment>,
    image_specs: &[ImagePromptSpec],
    img_cursor: &mut usize,
) {
    if s.is_empty() {
        return;
    }
    if image_specs.is_empty() || !s.contains(IMAGE_PLACEHOLDER) {
        out.push(EncodeSegment::plain(s));
        return;
    }
    let parts: Vec<&str> = s.split(IMAGE_PLACEHOLDER).collect();
    for (i, part) in parts.iter().enumerate() {
        if !part.is_empty() {
            out.push(EncodeSegment::plain(*part));
        }
        if i + 1 < parts.len() {
            push_image_framing(out, image_specs, img_cursor);
        }
    }
}

fn render_content_value(
    val: &Value,
    out: &mut Vec<EncodeSegment>,
    image_specs: &[ImagePromptSpec],
    img_cursor: &mut usize,
) {
    match val {
        Value::String(s) => {
            push_text_with_placeholders(s, out, image_specs, img_cursor);
        }
        Value::Array(arr) => {
            for part in arr {
                let ty = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if ty == "image" || ty == "image_url" {
                    push_image_framing(out, image_specs, img_cursor);
                } else if let Some(txt) = part.get("text").and_then(Value::as_str) {
                    push_text_with_placeholders(txt, out, image_specs, img_cursor);
                }
            }
        }
        _ => {}
    }
}

/// Parsed tool call extracted from Kimi-K3.1 XTML output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Parsed assistant completion split into reasoning, visible content, and tool calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Parse an XTML `<|open|>call ...<|sep|>...<|close|>call<|sep|>` body into JSON arguments string.
fn parse_call_body_to_json(body: &str) -> String {
    let trimmed = body.trim();
    // Case A: explicit `<|open|>json ...<|sep|>{...}<|close|>json<|sep|>`
    if let Some(jp) = trimmed.find("<|open|>json") {
        let after = &trimmed[jp + "<|open|>json".len()..];
        if let Some(sep) = after.find("<|sep|>") {
            let inner = &after[sep + "<|sep|>".len()..];
            if let Some(end) = inner.find("<|close|>json<|sep|>") {
                return inner[..end].trim().to_string();
            }
        }
    }
    // Case B: structured `<|open|>argument key="k" type="t"<|sep|>val<|close|>argument<|sep|>`
    if trimmed.contains("<|open|>argument") {
        let mut obj = Map::new();
        let mut cur = trimmed;
        while let Some(ap) = cur.find("<|open|>argument") {
            let after = &cur[ap + "<|open|>argument".len()..];
            let Some(sep) = after.find("<|sep|>") else { break };
            let hdr = &after[..sep];
            let val_start = &after[sep + "<|sep|>".len()..];
            let Some(close) = val_start.find("<|close|>argument<|sep|>") else { break };
            let raw_val = &val_start[..close];
            let key = extract_attr(hdr, "key").unwrap_or_else(|| "arg".into());
            let ty = extract_attr(hdr, "type").unwrap_or_else(|| "string".into());
            let jv = match ty.as_str() {
                "string" => Value::String(raw_val.to_string()),
                "boolean" | "number" | "null" | "object" | "array" => {
                    serde_json::from_str::<Value>(raw_val.trim()).unwrap_or_else(|_| Value::String(raw_val.to_string()))
                }
                _ => Value::String(raw_val.to_string()),
            };
            obj.insert(key, jv);
            cur = &val_start[close + "<|close|>argument<|sep|>".len()..];
        }
        return serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".into());
    }
    // Case C: raw JSON fallback
    if trimmed.is_empty() {
        "{}".into()
    } else {
        trimmed.to_string()
    }
}

/// Parse raw assistant text (decoded with `skip_special = false`) into reasoning, content, and XTML tool calls.
pub fn parse_assistant_output(raw: &str, started_in_think: bool) -> ParsedOutput {
    let mut out = ParsedOutput::default();
    let mut rest = raw;

    // 1. Strip trailing message close / end_of_msg markers
    if let Some(end) = rest.find("<|close|>message<|sep|>") {
        rest = &rest[..end];
    }
    rest = rest.trim_end_matches("<|end_of_msg|>");

    // 2. Extract think channel
    if started_in_think {
        if let Some(end) = rest.find("<|close|>think<|sep|>") {
            out.reasoning.push_str(rest[..end].trim());
            rest = &rest[end + "<|close|>think<|sep|>".len()..];
        } else if let Some(end) = rest.find("<|close|>thought<|sep|>") {
            out.reasoning.push_str(rest[..end].trim());
            rest = &rest[end + "<|close|>thought<|sep|>".len()..];
        } else if let Some(end) = rest.find("</think>") {
            out.reasoning.push_str(rest[..end].trim());
            rest = &rest[end + "</think>".len()..];
        } else {
            out.reasoning.push_str(rest.trim());
            return out;
        }
    } else if let Some(start) = rest.find("<|open|>think<|sep|>") {
        let after = &rest[start + "<|open|>think<|sep|>".len()..];
        if let Some(end) = after.find("<|close|>think<|sep|>") {
            out.reasoning.push_str(after[..end].trim());
            rest = &after[end + "<|close|>think<|sep|>".len()..];
        }
    }

    // 3. Extract response channel (if wrapped in `<|open|>response<|sep|>...<|close|>response<|sep|>`)
    let mut tools_part = "";
    if let Some(rs) = rest.find("<|open|>response<|sep|>") {
        let after = &rest[rs + "<|open|>response<|sep|>".len()..];
        if let Some(re) = after.find("<|close|>response<|sep|>") {
            out.content = after[..re].trim().to_string();
            tools_part = &after[re + "<|close|>response<|sep|>".len()..];
        } else {
            out.content = after.trim().to_string();
        }
    } else if let Some(re) = rest.find("<|close|>response<|sep|>") {
        out.content = rest[..re].trim().to_string();
        tools_part = &rest[re + "<|close|>response<|sep|>".len()..];
    } else if let Some(tp) = rest.find("<|open|>tools<|sep|>") {
        out.content = rest[..tp].trim().to_string();
        tools_part = &rest[tp..];
    } else if let Some(cp) = rest.find("<|open|>call") {
        out.content = rest[..cp].trim().to_string();
        tools_part = &rest[cp..];
    } else {
        out.content = rest.trim().to_string();
    }

    // 4. Extract XTML `<|open|>call tool="..." index="..."<|sep|>...<|close|>call<|sep|>` blocks
    let mut cur = tools_part;
    let mut call_idx = 0usize;
    while let Some(pos) = cur.find("<|open|>call") {
        let after_open = &cur[pos + "<|open|>call".len()..];
        let Some(sep) = after_open.find("<|sep|>") else { break };
        let header = &after_open[..sep];
        let body_start = &after_open[sep + "<|sep|>".len()..];
        let Some(close) = body_start.find("<|close|>call<|sep|>") else { break };
        let body = &body_start[..close];
        let args = parse_call_body_to_json(body);
        let name = extract_attr(header, "tool")
            .or_else(|| extract_attr(header, "name"))
            .unwrap_or_else(|| "unknown".into());
        let id = extract_attr(header, "id").unwrap_or_else(|| {
            let idx = extract_attr(header, "index").unwrap_or_else(|| (call_idx + 1).to_string());
            format!("call_{name}_{idx}")
        });
        out.tool_calls.push(ParsedToolCall { id, name, arguments: args });
        call_idx += 1;
        cur = &body_start[close + "<|close|>call<|sep|>".len()..];
    }

    out
}

/// Incremental SSE delta emitted by [`XtmlStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ParsedToolCall },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamPhase {
    Think,
    Between,
    Response,
    Tools,
    Done,
}

/// Real-time streaming XTML parser converting incremental decoded text pieces into `StreamDelta`s.
pub struct XtmlStreamParser {
    phase: StreamPhase,
    buf: String,
    call_count: usize,
}

impl XtmlStreamParser {
    pub fn new(started_in_think: bool) -> Self {
        Self {
            phase: if started_in_think { StreamPhase::Think } else { StreamPhase::Response },
            buf: String::new(),
            call_count: 0,
        }
    }

    /// Push newly decoded text (with special tokens preserved) and return ready deltas.
    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        if self.phase == StreamPhase::Done || piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    /// Flush any remaining buffered text at end of generation.
    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.drain(true)
    }

    pub fn in_thinking(&self) -> bool {
        self.phase == StreamPhase::Think
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        loop {
            match self.phase {
                StreamPhase::Done => {
                    self.buf.clear();
                    break;
                }
                StreamPhase::Think => {
                    if let Some(pos) = self.buf.find("<|close|>think<|sep|>") {
                        let emit = self.buf[..pos].to_string();
                        if !emit.is_empty() {
                            out.push(StreamDelta::Reasoning(emit));
                        }
                        self.buf.drain(..pos + "<|close|>think<|sep|>".len());
                        self.phase = StreamPhase::Between;
                        continue;
                    }
                    if let Some(pos) = self.buf.find("<|close|>message<|sep|>") {
                        let emit = self.buf[..pos].to_string();
                        if !emit.is_empty() {
                            out.push(StreamDelta::Reasoning(emit));
                        }
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        break;
                    }
                    let safe = if eof { self.buf.len() } else { safe_prefix_len(&self.buf, 24) };
                    if safe > 0 {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        out.push(StreamDelta::Reasoning(emit));
                    }
                    break;
                }
                StreamPhase::Between => {
                    if let Some(pos) = self.buf.find("<|open|>response<|sep|>") {
                        self.buf.drain(..pos + "<|open|>response<|sep|>".len());
                        self.phase = StreamPhase::Response;
                        continue;
                    }
                    if let Some(pos) = self.buf.find("<|open|>tools<|sep|>") {
                        self.buf.drain(..pos + "<|open|>tools<|sep|>".len());
                        self.phase = StreamPhase::Tools;
                        continue;
                    }
                    if self.buf.contains("<|close|>message<|sep|>") || self.buf.contains("<|end_of_msg|>") {
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        break;
                    }
                    if eof {
                        let rem = self.buf.trim().to_string();
                        self.buf.clear();
                        if !rem.is_empty() {
                            out.push(StreamDelta::Content(rem));
                        }
                        self.phase = StreamPhase::Done;
                    }
                    break;
                }
                StreamPhase::Response => {
                    if let Some(pos) = self.buf.find("<|close|>response<|sep|>") {
                        let emit = self.buf[..pos].to_string();
                        if !emit.is_empty() {
                            out.push(StreamDelta::Content(emit));
                        }
                        self.buf.drain(..pos + "<|close|>response<|sep|>".len());
                        self.phase = StreamPhase::Between;
                        continue;
                    }
                    if let Some(pos) = self.buf.find("<|close|>message<|sep|>") {
                        let emit = self.buf[..pos].to_string();
                        if !emit.is_empty() {
                            out.push(StreamDelta::Content(emit));
                        }
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        break;
                    }
                    if let Some(pos) = self.buf.find("<|end_of_msg|>") {
                        let emit = self.buf[..pos].to_string();
                        if !emit.is_empty() {
                            out.push(StreamDelta::Content(emit));
                        }
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        break;
                    }
                    let safe = if eof { self.buf.len() } else { safe_prefix_len(&self.buf, 28) };
                    if safe > 0 {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        out.push(StreamDelta::Content(emit));
                    }
                    break;
                }
                StreamPhase::Tools => {
                    if let Some(pos) = self.buf.find("<|open|>call") {
                        let after_open = &self.buf[pos + "<|open|>call".len()..];
                        if let Some(sep) = after_open.find("<|sep|>") {
                            let header = after_open[..sep].to_string();
                            let body_off = pos + "<|open|>call".len() + sep + "<|sep|>".len();
                            if let Some(close_rel) = self.buf[body_off..].find("<|close|>call<|sep|>") {
                                let body = self.buf[body_off..body_off + close_rel].to_string();
                                let args = parse_call_body_to_json(&body);
                                let name = extract_attr(&header, "tool")
                                    .or_else(|| extract_attr(&header, "name"))
                                    .unwrap_or_else(|| "unknown".into());
                                let index = self.call_count;
                                self.call_count += 1;
                                let id = extract_attr(&header, "id").unwrap_or_else(|| {
                                    let idx = extract_attr(&header, "index").unwrap_or_else(|| (index + 1).to_string());
                                    format!("call_{name}_{idx}")
                                });
                                out.push(StreamDelta::ToolCall {
                                    index,
                                    call: ParsedToolCall { id, name, arguments: args },
                                });
                                self.buf.drain(..body_off + close_rel + "<|close|>call<|sep|>".len());
                                continue;
                            }
                        }
                    }
                    if self.buf.contains("<|close|>tools<|sep|>") {
                        if let Some(p) = self.buf.find("<|close|>tools<|sep|>") {
                            self.buf.drain(..p + "<|close|>tools<|sep|>".len());
                        }
                        self.phase = StreamPhase::Between;
                        continue;
                    }
                    if self.buf.contains("<|close|>message<|sep|>") || self.buf.contains("<|end_of_msg|>") {
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        break;
                    }
                    break;
                }
            }
        }
        out
    }
}

/// Safe byte prefix length that won't slice inside a UTF-8 char or a potential `<|...` tag sequence.
/// Zero holdback when no `<|` tag or trailing `<` is present -> instant token-by-token SSE streaming!
fn safe_prefix_len(s: &str, _reserve: usize) -> usize {
    if let Some(lt) = s.find("<|") {
        // Hold back from the FIRST `<|` onward until the full `<|close|>...<|sep|>` sequence arrives.
        return lt;
    }
    if s.ends_with('<') {
        return s.len() - 1;
    }
    s.len()
}

fn extract_attr(header: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let s = header.find(&needle)? + needle.len();
    let e = header[s..].find('"')?;
    Some(header[s..s + e].replace("&quot;", "\"").replace("&amp;", "&"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_official_xtml_and_parses_think_response_and_tool_call() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Value::String("Check weather in NYC".into()),
            reasoning_content: None,
            reasoning: None,
            tool_call_id: None,
            name: None,
            tool: None,
            tool_calls: None,
            tools: None,
        }];
        let segs = render_chat_segments(
            &msgs,
            &RenderOpts {
                enable_thinking: true,
                thinking_effort: Some("medium".into()),
                tools: vec![serde_json::json!({"type": "function", "function": {"name": "get_weather"}})],
                tool_choice: None,
                response_format: None,
            },
        );
        let joined: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert!(joined.contains("type=\"tool-declare\""));
        assert!(joined.contains("type=\"thinking-effort\""));
        assert!(joined.contains("role=\"user\""));
        assert!(joined.ends_with("<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>"));

        let raw = "Need weather.<|close|>think<|sep|><|open|>response<|sep|>Checking now.<|close|>response<|sep|>\
                   <|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>\
                   <|open|>argument key=\"city\" type=\"string\"<|sep|>NYC<|close|>argument<|sep|>\
                   <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>";
        let parsed = parse_assistant_output(raw, true);
        assert_eq!(parsed.reasoning, "Need weather.");
        assert_eq!(parsed.content, "Checking now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"city\":\"NYC\"}");

        // Verify streaming parser produces identical reasoning, content, and tool call!
        let mut sp = XtmlStreamParser::new(true);
        let mut s_r = String::new();
        let mut s_c = String::new();
        let mut s_tc = Vec::new();
        for ch in raw.chars() {
            let mut b = [0u8; 4];
            for d in sp.push(ch.encode_utf8(&mut b)) {
                match d {
                    StreamDelta::Reasoning(x) => s_r.push_str(&x),
                    StreamDelta::Content(x) => s_c.push_str(&x),
                    StreamDelta::ToolCall { call, .. } => s_tc.push(call),
                }
            }
        }
        for d in sp.finish() {
            match d {
                StreamDelta::Reasoning(x) => s_r.push_str(&x),
                StreamDelta::Content(x) => s_c.push_str(&x),
                StreamDelta::ToolCall { call, .. } => s_tc.push(call),
            }
        }
        assert_eq!(s_r, "Need weather.");
        assert_eq!(s_c, "Checking now.");
        assert_eq!(s_tc.len(), 1);
        assert_eq!(s_tc[0].name, "get_weather");
        assert_eq!(s_tc[0].arguments, "{\"city\":\"NYC\"}");
    }

    #[test]
    fn non_thinking_opens_response_channel() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Value::String("Hi".into()),
            reasoning_content: None,
            reasoning: None,
            tool_call_id: None,
            name: None,
            tool: None,
            tool_calls: None,
            tools: None,
        }];
        let segs = render_chat_segments(&msgs, &RenderOpts { enable_thinking: false, ..Default::default() });
        let joined: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert!(joined.ends_with("<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>"));
    }

    #[test]
    fn multimodal_extract_urls_and_k3_media_framing() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: serde_json::json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Compare with:"},
                {"type": "image", "image": "/tmp/foo.jpg"}
            ]),
            reasoning_content: None,
            reasoning: None,
            tool_call_id: None,
            name: None,
            tool: None,
            tool_calls: None,
            tools: None,
        }];
        let urls = extract_image_urls(&msgs);
        assert_eq!(urls, vec!["data:image/png;base64,AAA", "/tmp/foo.jpg"]);
        let specs = [
            ImagePromptSpec { orig_w: 1024, orig_h: 768, num_tokens: 100 },
            ImagePromptSpec { orig_w: 640, orig_h: 480, num_tokens: 40 },
        ];
        let (segs, _, _) = render_chat_segments_with_boundaries_and_images(
            &msgs,
            &RenderOpts { enable_thinking: false, ..Default::default() },
            &specs,
        );
        let joined: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert!(joined.contains("<|media_begin|>image 1024x768<|media_content|><|media_pad|><|media_end|>"));
        assert!(joined.contains("Compare with:"));
        assert!(joined.contains("<|media_begin|>image 640x480<|media_content|><|media_pad|><|media_end|>"));
    }
}
