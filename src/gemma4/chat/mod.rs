//! `gemma4::chat` — Gemma 4 chat template rendering, special tokens, OpenAI request normalization,
//! and streaming/batch parsing of `<|channel>thought` reasoning and `<|tool_call>call:...` tool calls.

pub mod parse;
pub mod request;
pub mod special;
