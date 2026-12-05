//! Flint 1.1 chat protocol (`chat_template.jinja`), dynamic `<think>...</think>` reasoning parser,
//! `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` tool-call parser, and
//! `<think>`-aware JSON Schema FSM guard (`FlintSchemaGuard`, mirroring `FlintGrammarBackend`).

pub mod parse;
pub mod request;

use std::sync::Arc;

/// Special & protocol vocabulary IDs fixed across Flint 1.1 checkpoints (`tokenizer_config.json`).
pub const TOK_BOS: u32 = 150_000;
pub const TOK_EOS: u32 = 150_001;
pub const TOK_SYSTEM: u32 = 150_002;
pub const TOK_USER: u32 = 150_003;
pub const TOK_ASSISTANT: u32 = 150_004;
pub const TOK_OBSERVATION: u32 = 150_005;
pub const TOK_THINK_OPEN: u32 = 150_006;
pub const TOK_THINK_CLOSE: u32 = 150_007;
pub const TOK_TOOLS_OPEN: u32 = 150_008;
pub const TOK_TOOLS_CLOSE: u32 = 150_009;
pub const TOK_TOOL_CALL_OPEN: u32 = 150_010;
pub const TOK_TOOL_CALL_CLOSE: u32 = 150_011;
pub const TOK_ARG_KEY_OPEN: u32 = 150_012;
pub const TOK_ARG_KEY_CLOSE: u32 = 150_013;
pub const TOK_ARG_VAL_OPEN: u32 = 150_014;
pub const TOK_ARG_VAL_CLOSE: u32 = 150_015;
pub const TOK_TOOL_RESP_OPEN: u32 = 150_016;
pub const TOK_TOOL_RESP_CLOSE: u32 = 150_017;
pub const TOK_DEVELOPER: u32 = 150_018;

/// `<think>`-aware JSON Schema FSM wrapper matching `FlintGrammarBackend`:
///   - At token 0 of the turn (when `allow_thinking` is true), permits EITHER `<think>` (`150006`)
///     OR the initial `SchemaTracker` bitset!
///   - Inside `<think>...</think>`, keeps EOS/turn-boundary markers (`150001, 150003, 150005, 150018`) out
///     of reasoning until `</think>` (`150007`) closes the block.
///   - After `</think>` (or immediately if token 0 was not `<think>`), enforces `SchemaTracker` strictly!
#[derive(Clone)]
pub struct FlintSchemaGuard {
    tracker: crate::json_schema::SchemaTracker,
    phase: SchemaPhase,
    vocab_size: usize,
    thinking_mask: Arc<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaPhase {
    TurnStart,
    InThinking,
    JsonActive,
}

impl FlintSchemaGuard {
    pub fn new(mask: Arc<crate::json_schema::SchemaMask>, vocab_size: usize, allow_thinking: bool) -> Self {
        let nw = crate::json_schema::vocab_words(vocab_size);
        let mut thinking_mask = vec![0xFFFF_FFFFu32; nw];
        // Mask out EOS/stop protocol tokens inside `<think>...</think>` (`STOP_MARKERS` in `tool_grammar.py`)
        for &stop in &[TOK_EOS, TOK_USER, TOK_OBSERVATION, TOK_DEVELOPER, TOK_BOS, TOK_SYSTEM, TOK_ASSISTANT] {
            let idx = (stop as usize) >> 5;
            if idx < nw {
                thinking_mask[idx] &= !(1u32 << (stop & 31));
            }
        }
        Self {
            tracker: crate::json_schema::SchemaTracker::new(mask),
            phase: if allow_thinking { SchemaPhase::TurnStart } else { SchemaPhase::JsonActive },
            vocab_size,
            thinking_mask: Arc::new(thinking_mask),
        }
    }

    /// Return the allowed bitset `Option<Arc<Vec<u32>>>` for the current state (compatible with `pack_row_bitsets`).
    pub fn current_bitset(&self) -> Option<Arc<Vec<u32>>> {
        match self.phase {
            SchemaPhase::InThinking => Some(Arc::clone(&self.thinking_mask)),
            SchemaPhase::TurnStart => {
                let mut words = match self.tracker.allowed_bitset() {
                    Some(bs) => (*bs).clone(),
                    None => return None,
                };
                let nw = crate::json_schema::vocab_words(self.vocab_size);
                if words.len() < nw {
                    words.resize(nw, 0);
                }
                let ti = (TOK_THINK_OPEN as usize) >> 5;
                if ti < words.len() {
                    words[ti] |= 1u32 << (TOK_THINK_OPEN & 31);
                }
                Some(Arc::new(words))
            }
            SchemaPhase::JsonActive => self.tracker.allowed_bitset(),
        }
    }

    pub fn pack_single_row(&self) -> Option<(Vec<u32>, Vec<i32>, usize)> {
        crate::json_schema::pack_row_bitsets(&[self.current_bitset()], self.vocab_size)
    }

    /// Build per-row `(words, flags, nw)` for an `M`-token speculative verify batch `[anchor, d_0, ..., d_{K-1}]`
    /// (`M = 1 + draft_tokens.len()`): row 0 validates `d_0` from the current guard state, row `r + 1` validates
    /// `d_{r+1}` (or bonus) after hypothetically stepping `d_0..=d_r`. If a draft token violates the schema,
    /// row `r` already masks `d_r` to `-inf` (guaranteeing rejection at `r`!), and subsequent rows mark empty bitsets.
    pub fn pack_verify_rows(&self, draft_tokens: &[u32]) -> Option<(Vec<u32>, Vec<i32>, usize)> {
        let m = 1 + draft_tokens.len();
        let mut row_masks: Vec<Option<Arc<Vec<u32>>>> = Vec::with_capacity(m);
        let mut sim = self.clone();
        row_masks.push(sim.current_bitset());
        let nw = crate::json_schema::vocab_words(self.vocab_size);
        let empty = Arc::new(vec![0u32; nw]);
        let mut broken = false;
        for &d in draft_tokens {
            if broken {
                row_masks.push(Some(Arc::clone(&empty)));
                continue;
            }
            if let Some(bs) = sim.current_bitset() {
                let wi = (d as usize) >> 5;
                let ok = wi < bs.len() && ((bs[wi] & (1u32 << (d & 31))) != 0);
                if !ok {
                    broken = true;
                    row_masks.push(Some(Arc::clone(&empty)));
                    continue;
                }
            }
            let _done = sim.step(d);
            row_masks.push(sim.current_bitset());
        }
        crate::json_schema::pack_row_bitsets(&row_masks, self.vocab_size)
    }

    /// Advance state by emitted token `tok`. Returns `true` when the JSON schema object is complete!
    pub fn step(&mut self, tok: u32) -> bool {
        match self.phase {
            SchemaPhase::TurnStart => {
                if tok == TOK_THINK_OPEN {
                    self.phase = SchemaPhase::InThinking;
                    false
                } else {
                    self.phase = SchemaPhase::JsonActive;
                    !matches!(self.tracker.step(tok), crate::json_schema::SchemaStep::Continue)
                }
            }
            SchemaPhase::InThinking => {
                if tok == TOK_THINK_CLOSE {
                    self.phase = SchemaPhase::JsonActive;
                }
                false
            }
            SchemaPhase::JsonActive => {
                !matches!(self.tracker.step(tok), crate::json_schema::SchemaStep::Continue)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn bit_set(words: &[u32], tok: u32) -> bool {
        let wi = (tok as usize) >> 5;
        wi < words.len() && ((words[wi] & (1u32 << (tok & 31))) != 0)
    }

    #[test]
    fn real_checkpoint_config_template_and_schema_guard() {
        let nv4 = Path::new("/opt/models/flint-v1.1-nvfp4");
        if !nv4.exists() {
            return;
        }
        let cfg = crate::flint::config::FlintConfig::load(nv4).expect("load nvfp4 config");
        assert_eq!(cfg.num_hidden_layers, 49);
        assert_eq!(cfg.vocab_size, 150_144);
        assert_eq!(cfg.pack_format, crate::flint::config::PackFormat::ModelOptNvfp4);

        let stk = Path::new("/opt/models/flint-v1.1");
        if stk.exists() {
            let scfg = crate::flint::config::FlintConfig::load(stk).expect("load stock config");
            assert_eq!(scfg.num_hidden_layers, 49);
            assert_eq!(scfg.pack_format, crate::flint::config::PackFormat::StockBf16);
        }

        let tok = crate::tokenizer::QwenTokenizer::from_file(&nv4.join("tokenizer.json").to_string_lossy())
            .expect("load flint tokenizer");
        let defs = request::Defaults {
            max_seq_len: 32_768,
            thinking_mode: Some(crate::tokenizer::ThinkingMode::On),
        };

        // Test chat template rendering with thinking on vs off
        let req_on = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello Flint!"}],
            "enable_thinking": true
        });
        let r_on = request::render(&req_on, &defs, &tok).expect("render thinking=true");
        assert!(r_on.enable_thinking);
        assert_eq!(r_on.prompt_ids[0], TOK_USER);
        assert_eq!(*r_on.prompt_ids.last().unwrap(), TOK_ASSISTANT);

        let req_off = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello Flint!"}],
            "enable_thinking": false
        });
        let r_off = request::render(&req_off, &defs, &tok).expect("render thinking=false");
        assert!(!r_off.enable_thinking);
        assert_eq!(
            &r_off.prompt_ids[r_off.prompt_ids.len() - 3..],
            &[TOK_ASSISTANT, TOK_THINK_OPEN, TOK_THINK_CLOSE]
        );

        // Test `<think>`-aware `FlintSchemaGuard` across TurnStart -> InThinking -> JsonActive + `pack_verify_rows`
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "ans",
                "schema": {
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        });
        let req_schema = crate::json_schema::compile_request_schema_with(Some(&rf), &tok, false, None, true);
        assert!(req_schema.enforced());
        let mask = req_schema.mask.expect("schema mask present");
        let mut sg = FlintSchemaGuard::new(mask, cfg.vocab_size, true);

        // TurnStart allows `<think>` AND `{`!
        let bs0 = sg.current_bitset().expect("turn start bitset");
        let brace_id = tok.encode("{", false).expect("encode brace")[0];
        assert!(bit_set(&bs0, TOK_THINK_OPEN), "<think> allowed at TurnStart");
        assert!(bit_set(&bs0, brace_id), "'{{' allowed at TurnStart");
        assert!(!bit_set(&bs0, TOK_EOS), "EOS disallowed before JSON complete");

        // Step into `<think>` -> EOS blocked, `</think>` allowed
        assert!(!sg.step(TOK_THINK_OPEN));
        let bs_think = sg.current_bitset().expect("in-thinking bitset");
        assert!(!bit_set(&bs_think, TOK_EOS), "EOS masked inside <think>");
        assert!(bit_set(&bs_think, TOK_THINK_CLOSE), "</think> allowed inside <think>");

        // Close `</think>` -> strictly JSON active (`<think>` no longer allowed, `{` allowed)
        assert!(!sg.step(TOK_THINK_CLOSE));
        let bs_json = sg.current_bitset().expect("json-active bitset");
        assert!(!bit_set(&bs_json, TOK_THINK_OPEN), "<think> disallowed in JsonActive");
        assert!(bit_set(&bs_json, brace_id), "'{{' allowed in JsonActive");

        // `pack_verify_rows` with an illegal draft token `TOK_EOS` marks subsequent verify rows all-zero
        let (v_words, v_flags, nw) = sg.pack_verify_rows(&[TOK_EOS, brace_id]).expect("pack verify rows");
        assert_eq!(v_flags, vec![1, 1, 1]);
        assert!(v_words[nw..2 * nw].iter().all(|&w| w == 0), "post-violation verify row is empty");
    }
}
