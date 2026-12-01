//! Gemma 4 control tokens and structural markers (verified against `tokenizer_config.json` and
//! `chat_template.jinja` of `google/gemma-4-31B-it`).

pub const BOS_TOKEN: &str = "<bos>";
pub const EOS_TOKEN: &str = "<eos>";
pub const TURN_OPEN: &str = "<|turn>";
pub const TURN_CLOSE: &str = "<turn|>";
pub const CHANNEL_OPEN: &str = "<|channel>";
pub const CHANNEL_CLOSE: &str = "<channel|>";
pub const THOUGHT_OPEN: &str = "<|channel>thought\n";
pub const TOOL_DECL_OPEN: &str = "<|tool>";
pub const TOOL_DECL_CLOSE: &str = "<tool|>";
pub const TOOL_CALL_OPEN: &str = "<|tool_call>";
pub const TOOL_CALL_CLOSE: &str = "<tool_call|>";
pub const TOOL_RESP_OPEN: &str = "<|tool_response>";
pub const TOOL_RESP_CLOSE: &str = "<tool_response|>";
pub const ESCAPE_QUOTE: &str = "<|\"|>";
pub const THINK_ENABLE_TOKEN: &str = "<|think|>";
pub const BOI_TOKEN: &str = "<|image>";
pub const IMAGE_TOKEN: &str = "<|image|>";
pub const EOI_TOKEN: &str = "<image|>";

pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 1;
pub const PAD_ID: u32 = 0;
pub const MASK_ID: u32 = 4;
pub const EOT_ID: u32 = 106;
pub const TOOL_RESP_OPEN_ID: u32 = 50;
pub const BOI_ID: u32 = 255_999;
pub const IMAGE_ID: u32 = 258_880;
pub const EOI_ID: u32 = 258_882;
