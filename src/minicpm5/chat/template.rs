//! `minicpm5::chat::template` — Exact Rust implementation of upstream
//! `openbmb/MiniCPM5-15B-A2.5B/chat_template.jinja`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpm5ToolDef {
    #[serde(rename = "type", default = "default_fn_type")]
    pub kind: String,
    pub function: Value,
}

fn default_fn_type() -> String {
    "function".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MiniCpm5ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
}

const TOOL_GUIDELINES: &str = "\n</tools>\n\nTool usage guidelines:\n\
- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n\
- When calling a function, return an XML object within <function ... </function> using:\n\
<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/// Render OpenAI messages + tools into exact MiniCPM5 ChatML prompt (including `<s>` BOS
/// and `<|im_start|>assistant\n<think>\n` or `<think>\n\n</think>\n\n` per `enable_thinking`).
pub fn render_chat_prompt(
    messages: &[MiniCpm5ChatMessage],
    tools: &[Value],
    enable_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("<s>");

    let has_first_system = messages.first().is_some_and(|m| m.role == "system");
    if !tools.is_empty() {
        let mut tool_defs = String::from(
            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for t in tools {
            tool_defs.push('\n');
            tool_defs.push_str(&serde_json::to_string(t).unwrap_or_default());
        }
        tool_defs.push_str(TOOL_GUIDELINES);

        out.push_str("<|im_start|>system\n");
        if has_first_system {
            let sys = &messages[0].content;
            if sys.contains("<tool_def_sep>") {
                out.push_str(&sys.replace("<tool_def_sep>", &tool_defs));
            } else {
                out.push_str(sys);
                out.push_str("\n\n");
                out.push_str(&tool_defs);
            }
        } else {
            out.push_str(tool_defs.trim_start());
        }
        out.push_str("<|im_end|>\n");
    } else if has_first_system {
        out.push_str("<|im_start|>system\n");
        out.push_str(&messages[0].content);
        out.push_str("<|im_end|>\n");
    }

    for (idx, msg) in messages.iter().enumerate() {
        let content = msg.content.as_str();
        if msg.role == "user" || (msg.role == "system" && idx > 0) {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        } else if msg.role == "assistant" {
            let (reas, body) = if let Some(ref rc) = msg.reasoning_content {
                (rc.as_str(), content)
            } else if let Some(pos) = content.find("</think>") {
                let pre = &content[..pos];
                let r = pre.trim_end_matches('\n')
                    .rsplit("<think>")
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('\n');
                let b = content[pos + "</think>".len()..].trim_start_matches('\n');
                (r, b)
            } else {
                ("", content)
            };

            out.push_str("<|im_start|>assistant\n");
            if !reas.is_empty() {
                out.push_str("<think>\n");
                out.push_str(reas.trim_matches('\n'));
                out.push_str("\n</think>\n\n");
                out.push_str(body.trim_start_matches('\n'));
            } else if !content.contains("<think>") && !content.contains("</think>") {
                out.push_str("<think>\n\n</think>\n\n");
                out.push_str(body.trim_start_matches('\n'));
            } else {
                out.push_str(content);
            }

            for (tc_i, tc) in msg.tool_calls.iter().enumerate() {
                if (tc_i == 0 && !body.is_empty()) || tc_i > 0 {
                    out.push('\n');
                }
                let fobj = tc.get("function").unwrap_or(tc);
                let name = fobj.get("name").and_then(|x| x.as_str()).unwrap_or("");
                out.push_str("<function name=\"");
                out.push_str(name);
                out.push_str("\">");
                if let Some(args_val) = fobj.get("arguments") {
                    let parsed_map = match args_val {
                        Value::Object(m) => Some(m.clone()),
                        Value::String(s) => serde_json::from_str::<serde_json::Map<String, Value>>(s).ok(),
                        _ => None,
                    };
                    if let Some(map) = parsed_map {
                        for (pn, pv) in map {
                            let val_str = match pv {
                                Value::String(s) => s,
                                other => serde_json::to_string(&other).unwrap_or_default(),
                            };
                            out.push_str("<param name=\"");
                            out.push_str(&pn);
                            out.push_str("\">");
                            if val_str.contains('<') || val_str.contains('&') || val_str.contains('\n') {
                                out.push_str("<![CDATA[");
                                out.push_str(&val_str);
                                out.push_str("]]>");
                            } else {
                                out.push_str(&val_str);
                            }
                            out.push_str("</param>");
                        }
                    }
                }
                out.push_str("</function>");
            }
            out.push_str("<|im_end|>\n");
        } else if msg.role == "tool" {
            let prev_is_tool = idx > 0 && messages[idx - 1].role == "tool";
            let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].role == "tool";
            if !prev_is_tool {
                out.push_str("<|im_start|>user");
            }
            out.push_str("\n<tool_response>\n");
            out.push_str(content);
            out.push_str("\n</tool_response>");
            if !next_is_tool {
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    out
}
