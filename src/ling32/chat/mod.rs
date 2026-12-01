//! `ling32::chat` — Ling-3.2-air chat template rendering, `<think>...</think>` reasoning separation,
//! and `<tool_call>fn_name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>` streaming/batch parsing.

pub mod parse;
pub mod request;
