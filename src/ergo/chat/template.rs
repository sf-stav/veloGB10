//! `ergo::chat::template` — Exact Amazon Ergo CONTROL-token chat template renderer.
//!
//! Matches `Amazon-FMR/Ergo/chat_template.jinja`:
//!   - Role labels: `system`/`developer` -> `System`, `user` -> `User`,
//!     `assistant` -> `Assistant`, `tool`/`function` -> `CodeExecutor`.
//!   - Turn framing: `<bos>` + `<Label><ctrl0><sanitized body><ctrl100>\n`.
//!   - Always-on thinking: `Assistant<ctrl0><ctrl1>` (`enable_thinking: false` appends `<ctrl2>`).
//!   - Tool calls: `<ctrl3>{"name":...,"arguments":...}<ctrl4>`.
//!   - Multimodal non-text parts (images/audio/video) are rejected cleanly with an error (HTTP 400).

use super::tokenizer::ErgoTokenizer;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoToolDef {
    #[serde(default = "default_tool_type")]
    pub r#type: String,
    pub function: ErgoToolFunction,
}

fn default_tool_type() -> String {
    "function".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErgoToolCallMsg {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Clone, Debug)]
pub struct ErgoChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ErgoToolCallMsg>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ErgoChatMessage {
    /// Parse an OpenAI-compatible JSON message object, rejecting non-text content parts (HTTP 400).
    pub fn from_openai_json(v: &serde_json::Value) -> Result<Self> {
        let role = v
            .get("role")
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow::anyhow!("chat message missing string 'role'"))?
            .to_string();

        let content = match v.get("content") {
            None | Some(serde_json::Value::Null) => String::new(),
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => {
                let mut acc = String::new();
                for part in parts {
                    let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    if ptype != "text" {
                        bail!(
                            "Amazon-FMR/Ergo is text-only: unsupported content part type '{ptype}'"
                        );
                    }
                    if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                        acc.push_str(t);
                    }
                }
                acc
            }
            Some(other) => bail!("invalid message content type: {other}"),
        };

        let reasoning_content = v
            .get("reasoning_content")
            .or_else(|| v.get("reasoning"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());

        let mut tool_calls = Vec::new();
        if let Some(tcs) = v.get("tool_calls").and_then(|x| x.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|x| x.as_str()).map(|s| s.to_string());
                let func = tc.get("function").unwrap_or(tc);
                let name = func
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let args_val = match func.get("arguments") {
                    Some(serde_json::Value::String(s)) => {
                        serde_json::from_str::<serde_json::Value>(s)
                            .unwrap_or_else(|_| serde_json::Value::String(s.clone()))
                    }
                    Some(other) => other.clone(),
                    None => serde_json::json!({}),
                };
                if !name.is_empty() {
                    tool_calls.push(ErgoToolCallMsg {
                        id,
                        name,
                        arguments: args_val,
                    });
                }
            }
        }

        Ok(Self {
            role,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: v.get("tool_call_id").and_then(|x| x.as_str()).map(|s| s.to_string()),
            name: v.get("name").and_then(|x| x.as_str()).map(|s| s.to_string()),
        })
    }
}

/// Rendered token IDs plus whether the generation prompt left the model inside `<ctrl1>` reasoning.
#[derive(Clone, Debug)]
pub struct ErgoRenderedPrompt {
    pub token_ids: Vec<u32>,
    pub starts_in_reasoning: bool,
}

fn role_label(role: &str) -> Result<&'static str> {
    match role.trim().to_ascii_lowercase().as_str() {
        "system" | "developer" => Ok("System"),
        "user" => Ok("User"),
        "assistant" => Ok("Assistant"),
        "tool" | "function" | "codeexecutor" => Ok("CodeExecutor"),
        other => bail!("unsupported chat message role '{other}'"),
    }
}

const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

fn format_tools_preamble(tools: &[ErgoToolDef]) -> String {
    let mut defs = Vec::with_capacity(tools.len());
    for t in tools {
        let mut schema = serde_json::Map::new();
        match &t.function.parameters {
            Some(serde_json::Value::Object(map)) => {
                if !map.contains_key("type") {
                    schema.insert("type".into(), serde_json::Value::String("object".into()));
                    if !map.contains_key("properties") {
                        schema.insert("properties".into(), serde_json::Value::Object(serde_json::Map::new()));
                    }
                }
                for (k, v) in map {
                    schema.insert(k.clone(), v.clone());
                    if k == "type" && !map.contains_key("properties") {
                        schema.insert("properties".into(), serde_json::Value::Object(serde_json::Map::new()));
                    }
                }
            }
            _ => {
                schema.insert("type".into(), serde_json::Value::String("object".into()));
                schema.insert("properties".into(), serde_json::Value::Object(serde_json::Map::new()));
            }
        }
        defs.push(serde_json::json!({
            "type": "function",
            "function": {
                "name": t.function.name,
                "description": t.function.description.as_deref().unwrap_or(""),
                "parameters": serde_json::Value::Object(schema),
            }
        }));
    }
    let serialized = serde_json::to_string(&defs).unwrap_or_else(|_| "[]".to_string());
    format!("\nThe tool definition is:\n\n```json\n{serialized}\n```")
}

/// Render chat messages + optional tool definitions into exact Ergo token IDs matching
/// `Amazon-FMR/Ergo/chat_template.jinja` character-for-character.
/// Every user/assistant/tool text span goes through `tok.encode_sanitized`, while CONTROL
/// boundaries are inserted directly by token ID — immune to prompt injection!
pub fn render_chat_prompt(
    tok: &ErgoTokenizer,
    messages: &[ErgoChatMessage],
    tools: &[ErgoToolDef],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Result<ErgoRenderedPrompt> {
    let c = &tok.ctrl;
    let mut ids = Vec::with_capacity(256);
    if tok.add_bos_token {
        ids.push(c.bos);
    }

    let has_any_system = messages
        .iter()
        .any(|m| matches!(m.role.trim().to_ascii_lowercase().as_str(), "system" | "developer"));

    let mut started = false;
    let mut pending_tools: Option<&[ErgoToolDef]> = if tools.is_empty() { None } else { Some(tools) };

    let emit_turn = |ids: &mut Vec<u32>,
                     started: &mut bool,
                     pending_tools: &mut Option<&[ErgoToolDef]>,
                     msg: &ErgoChatMessage|
     -> Result<()> {
        let label = role_label(&msg.role)?;
        if *started {
            ids.extend(tok.encode_sanitized("\n")?);
        }
        *started = true;
        ids.extend(tok.encode_sanitized(label)?);
        ids.push(c.ctrl0_turn_open);

        if label == "Assistant" {
            // Every assistant turn has a reasoning block (empty <ctrl1><ctrl2> when no reasoning).
            ids.push(c.ctrl1_think_open);
            if let Some(ref r) = msg.reasoning_content {
                if !r.is_empty() {
                    ids.extend(tok.encode_sanitized(r)?);
                }
            }
            ids.push(c.ctrl2_think_close);
            if !msg.content.is_empty() {
                ids.extend(tok.encode_sanitized(&msg.content)?);
            }
            for tc in &msg.tool_calls {
                ids.push(c.ctrl3_tool_open);
                let payload = serde_json::json!({
                    "name": tc.name,
                    "arguments": tc.arguments,
                });
                ids.extend(tok.encode_sanitized(&payload.to_string())?);
                ids.push(c.ctrl4_tool_close);
            }
        } else {
            if !msg.content.is_empty() {
                ids.extend(tok.encode_sanitized(&msg.content)?);
            }
            if label == "System" {
                if let Some(ts) = pending_tools.take() {
                    ids.extend(tok.encode_sanitized(&format_tools_preamble(ts))?);
                }
            }
        }
        ids.push(c.ctrl100_turn_close);
        Ok(())
    };

    // Match chat_template.jinja: when no system/developer turn exists, prepend the default System turn.
    if !has_any_system {
        let def_sys = ErgoChatMessage {
            role: "system".into(),
            content: DEFAULT_SYSTEM_PROMPT.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        };
        emit_turn(&mut ids, &mut started, &mut pending_tools, &def_sys)?;
    }

    let mut i = 0usize;
    while i < messages.len() {
        let msg = &messages[i];
        emit_turn(&mut ids, &mut started, &mut pending_tools, msg)?;
        let is_asst_with_calls =
            msg.role.trim().eq_ignore_ascii_case("assistant") && !msg.tool_calls.is_empty();
        i += 1;
        if is_asst_with_calls {
            // Reorder contiguous following tool/function messages to match assistant.tool_calls order by id.
            let mut res_end = i;
            while res_end < messages.len()
                && matches!(
                    messages[res_end].role.trim().to_ascii_lowercase().as_str(),
                    "tool" | "function"
                )
            {
                res_end += 1;
            }
            if res_end > i {
                let results = &messages[i..res_end];
                let mut call_ids: Vec<&str> = Vec::new();
                for tc in &msg.tool_calls {
                    if let Some(ref cid) = tc.id {
                        if !call_ids.contains(&cid.as_str()) {
                            call_ids.push(cid.as_str());
                        }
                    }
                }
                for cid in &call_ids {
                    for r in results {
                        if r.tool_call_id.as_deref() == Some(*cid) {
                            emit_turn(&mut ids, &mut started, &mut pending_tools, r)?;
                        }
                    }
                }
                for r in results {
                    let matched = r
                        .tool_call_id
                        .as_deref()
                        .is_some_and(|id| call_ids.contains(&id));
                    if !matched {
                        emit_turn(&mut ids, &mut started, &mut pending_tools, r)?;
                    }
                }
                i = res_end;
            }
        }
    }

    let mut starts_in_reasoning = false;
    if add_generation_prompt {
        ids.extend(tok.encode_sanitized("\nAssistant")?);
        ids.push(c.ctrl0_turn_open);
        ids.push(c.ctrl1_think_open);
        if enable_thinking {
            starts_in_reasoning = true;
        } else {
            ids.push(c.ctrl2_think_close);
        }
    }

    Ok(ErgoRenderedPrompt {
        token_ids: ids,
        starts_in_reasoning,
    })
}
