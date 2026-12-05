//! `ergo::chat` — Amazon Ergo SentencePiece tokenizer (`sanitize_control_tokens`),
//! exact CONTROL-token chat template renderer (`System`/`User`/`Assistant`/`CodeExecutor`),
//! and token-ID streaming parser (`<ctrl1>/<ctrl2>` reasoning, `<ctrl3>/<ctrl4>` tool calls).

pub mod parser;
pub mod template;
pub mod tokenizer;

pub use parser::{ErgoParsedToolCall, ErgoStreamDelta, ErgoStreamParser};
pub use template::{render_chat_prompt, ErgoChatMessage, ErgoRenderedPrompt, ErgoToolDef};
pub use tokenizer::{ErgoControlIds, ErgoTokenizer};
