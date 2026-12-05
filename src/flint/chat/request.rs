//! OpenAI `/v1/chat/completions` JSON -> rendered Flint 1.1 prompt (`chat_template.jinja`) + token IDs
//! + tool catalogue + thinking control.

use super::parse::ToolCatalogue;
use crate::tokenizer::{ChatMessage, QwenTokenizer, ThinkingMode};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub message: String,
}

impl ApiError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self { status: 400, kind: "invalid_request_error", code: None, message: message.into() }
    }
    pub fn code(mut self, c: &'static str) -> Self {
        self.code = Some(c);
        self
    }
    pub fn json(&self) -> String {
        serde_json::json!({
            "error": { "message": self.message, "type": self.kind, "param": null, "code": self.code }
        })
        .to_string()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Defaults {
    pub max_seq_len: usize,
    pub thinking_mode: Option<ThinkingMode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named,
}

pub struct Rendered {
    pub prompt_text: String,
    pub prompt_ids: Vec<u32>,
    /// Prefix-cache safe boundary (prompt rendered with `add_generation_prompt=false`).
    pub prefix_boundary_len: usize,
    pub enable_thinking: bool,
    pub catalogue: ToolCatalogue,
    pub tools_offered: bool,
    pub tool_choice: ToolChoice,
    pub max_calls: Option<usize>,
}

fn parse_tool_choice(v: Option<&Value>) -> Result<(ToolChoice, Option<String>), ApiError> {
    match v {
        None | Some(Value::Null) => Ok((ToolChoice::Auto, None)),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok((ToolChoice::Auto, None)),
            "none" => Ok((ToolChoice::None, None)),
            "required" => Ok((ToolChoice::Required, None)),
            o => Err(ApiError::bad(format!("'tool_choice' {o:?} must be auto, none, required, or a function"))),
        },
        Some(o) => match o.pointer("/function/name").and_then(|n| n.as_str()) {
            Some(n) => Ok((ToolChoice::Named, Some(n.to_string()))),
            None => Err(ApiError::bad("'tool_choice' object missing function.name")),
        },
    }
}

pub fn render(body: &Value, d: &Defaults, tok: &QwenTokenizer) -> Result<Rendered, ApiError> {
    let msgs_json = body
        .get("messages")
        .and_then(|m| m.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::bad("'messages' must be a non-empty list"))?;
    let mut messages: Vec<ChatMessage> = msgs_json
        .iter()
        .enumerate()
        .map(|(i, m)| {
            serde_json::from_value::<ChatMessage>(m.clone())
                .map_err(|e| ApiError::bad(format!("messages[{i}]: {e}")))
        })
        .collect::<Result<_, _>>()?;

    if let Some(m) = messages.iter().find(|m| !m.unsupported_parts.is_empty()) {
        return Err(ApiError::bad(format!(
            "content part {:?} is not supported by Flint 1.1 (text-only model)",
            m.unsupported_parts[0]
        ))
        .code("unsupported_content"));
    }
    if messages.iter().any(|m| !m.images.is_empty()) {
        return Err(ApiError::bad("Flint 1.1 is a text-only model; image inputs are not supported")
            .code("unsupported_content"));
    }

    // Ensure non-assistant `None` content becomes `""` so `flint_text(m.content)` never renders `"none"`.
    for m in &mut messages {
        if m.role != "assistant" && m.content.is_none() {
            m.content = Some(String::new());
        }
    }

    let tools_in: Vec<Value> = match body.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(ApiError::bad("'tools' must be a list")),
    };
    let (choice, named) = parse_tool_choice(body.get("tool_choice"))?;
    let offered = !tools_in.is_empty() && choice != ToolChoice::None;
    let prompt_tools: Option<&[Value]> = if offered { Some(&tools_in) } else { None };
    let mut catalogue = if offered {
        ToolCatalogue::from_openai_tools(&tools_in)
    } else {
        ToolCatalogue::default()
    };
    if let Some(n) = named.as_deref() {
        catalogue = catalogue.only(n);
    }

    let kw = body.get("chat_template_kwargs").filter(|v| !v.is_null());
    if let Some(k) = kw {
        if !k.is_object() {
            return Err(ApiError::bad("'chat_template_kwargs' must be a JSON object"));
        }
    }
    let effort = body.get("reasoning_effort").and_then(|v| v.as_str());
    let kw_enable = kw
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| body.get("enable_thinking").and_then(|v| v.as_bool()));
    let server_mode = d.thinking_mode.unwrap_or(ThinkingMode::Auto);
    let enable_thinking = crate::tokenizer::resolve_enable_thinking(kw_enable, effort, server_mode)
        .unwrap_or(true);

    let mut prompt_text = tok
        .apply_chat_template(&messages, prompt_tools, effort, kw, server_mode)
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let mut prompt_ids = tok
        .encode(&prompt_text, false)
        .map_err(|e| ApiError::bad(format!("tokenizer: {e:#}")))?;
    if prompt_ids.is_empty() {
        return Err(ApiError::bad("rendered prompt is empty"));
    }
    // Flint's stock `chat_template.jinja` always ends with bare `<|assistant|>` (`150004`).
    // When `enable_thinking == false`, prefill an empty closed `<think></think>` (`[150006, 150007]`)
    // right after `<|assistant|>` so generation begins cleanly in post-thinking answer mode with zero
    // leaked chain-of-thought or stray `</think>` tokens.
    if !enable_thinking && prompt_ids.last() == Some(&super::TOK_ASSISTANT) {
        prompt_text.push_str("<think></think>");
        prompt_ids.push(super::TOK_THINK_OPEN);
        prompt_ids.push(super::TOK_THINK_CLOSE);
    }
    if d.max_seq_len > 0 && prompt_ids.len() + 1 > d.max_seq_len {
        return Err(ApiError::bad(format!(
            "maximum context length is {} tokens, prompt has {}",
            d.max_seq_len,
            prompt_ids.len()
        ))
        .code("context_length_exceeded"));
    }

    let prefix_boundary_len = tok
        .apply_chat_template_no_gen(&messages, prompt_tools, effort, kw, server_mode)
        .ok()
        .and_then(|s| tok.encode(&s, false).ok())
        .map(|v| v.len().min(prompt_ids.len()))
        .unwrap_or_else(|| prompt_ids.len().saturating_sub(1));

    let max_calls = match body.get("parallel_tool_calls") {
        Some(Value::Bool(false)) => Some(1),
        _ => None,
    };

    Ok(Rendered {
        prompt_text,
        prompt_ids,
        prefix_boundary_len,
        enable_thinking,
        catalogue,
        tools_offered: offered,
        tool_choice: choice,
        max_calls,
    })
}
