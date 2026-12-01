//! OpenAI `/v1/chat/completions` JSON -> rendered Ling-3.2 prompt (`chat_template.jinja`) + token IDs
//! + image splice positions + tool catalogue.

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
    pub image_token_id: u32,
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
    /// Index in `prompt_ids` of each `<|image_pad|>` placeholder before vision expansion.
    pub image_splices: Vec<usize>,
    pub n_images: usize,
    pub image_urls: Vec<Option<String>>,
    /// Filled by `vision::serve::prepare` when images are present.
    pub vision: Option<std::sync::Arc<crate::ling32::vision::serve::VisionReq>>,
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
    let messages: Vec<ChatMessage> = msgs_json
        .iter()
        .enumerate()
        .map(|(i, m)| serde_json::from_value::<ChatMessage>(m.clone()).map_err(|e| ApiError::bad(format!("messages[{i}]: {e}"))))
        .collect::<Result<_, _>>()?;
    if let Some(m) = messages.iter().find(|m| !m.unsupported_parts.is_empty()) {
        return Err(ApiError::bad(format!("content part {:?} is not supported (text and images only)", m.unsupported_parts[0]))
            .code("unsupported_content"));
    }
    let n_images: usize = messages.iter().map(|m| m.images.len()).sum();
    let image_urls: Vec<Option<String>> = messages
        .iter()
        .flat_map(|m| m.images.iter().map(|i| i.url.clone()))
        .collect();

    let tools_in: Vec<Value> = match body.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(ApiError::bad("'tools' must be a list")),
    };
    let (choice, named) = parse_tool_choice(body.get("tool_choice"))?;
    let offered = !tools_in.is_empty() && choice != ToolChoice::None;
    let prompt_tools: Option<&[Value]> = if offered { Some(&tools_in) } else { None };
    let mut catalogue = if offered { ToolCatalogue::from_openai_tools(&tools_in) } else { ToolCatalogue::default() };
    if let Some(n) = named.as_deref() {
        catalogue = catalogue.only(n);
    }

    let kw = body.get("chat_template_kwargs").filter(|v| !v.is_null());
    if let Some(k) = kw {
        if !k.is_object() {
            return Err(ApiError::bad("'chat_template_kwargs' must be an object"));
        }
    }
    let mut kwargs = kw.cloned().unwrap_or_else(|| serde_json::json!({}));
    let enable_thinking = kwargs
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| body.get("enable_thinking").and_then(|v| v.as_bool()))
        .unwrap_or(true);
    kwargs["enable_thinking"] = Value::Bool(enable_thinking);
    let prompt_text = tok
        .apply_chat_template(&messages, prompt_tools, None, Some(&kwargs), ThinkingMode::Auto)
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let prompt_ids = tok.encode(&prompt_text, false).map_err(|e| ApiError::bad(format!("tokenizer: {e:#}")))?;
    if prompt_ids.is_empty() {
        return Err(ApiError::bad("rendered prompt is empty"));
    }
    if d.max_seq_len > 0 && prompt_ids.len() + 1 > d.max_seq_len {
        return Err(ApiError::bad(format!(
            "maximum context length is {} tokens, prompt has {}",
            d.max_seq_len,
            prompt_ids.len()
        ))
        .code("context_length_exceeded"));
    }
    let img_id = if d.image_token_id != 0 { d.image_token_id } else { 157_157 };
    let image_splices: Vec<usize> = prompt_ids.iter().enumerate().filter(|(_, &t)| t == img_id).map(|(i, _)| i).collect();
    if n_images > 0 && image_splices.len() != n_images {
        return Err(ApiError::bad(format!(
            "prompt contains {} image placeholders for {} image inputs",
            image_splices.len(),
            n_images
        )));
    }
    let max_calls = match body.get("parallel_tool_calls") {
        Some(Value::Bool(false)) => Some(1),
        _ => None,
    };

    Ok(Rendered {
        prompt_text,
        prompt_ids,
        image_splices,
        n_images,
        image_urls,
        vision: None,
        enable_thinking,
        catalogue,
        tools_offered: offered,
        tool_choice: choice,
        max_calls,
    })
}
