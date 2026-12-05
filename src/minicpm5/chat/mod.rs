//! `minicpm5::chat` — HuggingFace BPE tokenizer, exact MiniCPM5 ChatML template renderer
//! (matching upstream `chat_template.jinja`, `enable_thinking`, `<tools>`), and streaming
//! `<think>...</think>` + XML `<function name="..."><param name="...">...</param></function>`
//! (`<![CDATA[...]]>`) tool-call parser.

pub mod parser;
pub mod template;
pub mod tokenizer;

pub use parser::{MiniCpm5ParsedTurn, MiniCpm5StreamParser, MiniCpm5ToolCall, StreamDelta};
pub use template::{render_chat_prompt, MiniCpm5ChatMessage, MiniCpm5ToolDef};
pub use tokenizer::{MiniCpm5SpecialIds, MiniCpm5Tokenizer};
