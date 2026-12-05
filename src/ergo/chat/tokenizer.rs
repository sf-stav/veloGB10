//! `ergo::chat::tokenizer` — Amazon Ergo SentencePiece 262,144-vocab tokenizer with
//! `sanitize_control_tokens` (structurally prevents user text containing literal `"<ctrl100>"`
//! from ever encoding to CONTROL protocol token IDs).

use anyhow::{Context, Result};
use std::collections::HashSet;
use std::path::Path;

/// Canonical CONTROL and special token IDs for `Amazon-FMR/Ergo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErgoControlIds {
    pub pad: u32,
    pub eos: u32,
    pub bos: u32,
    pub unk: u32,
    pub mask: u32,
    pub ctrl0_turn_open: u32,
    pub ctrl1_think_open: u32,
    pub ctrl2_think_close: u32,
    pub ctrl3_tool_open: u32,
    pub ctrl4_tool_close: u32,
    pub ctrl100_turn_close: u32,
    pub all_control: HashSet<u32>,
    pub stop_ids: Vec<u32>,
}

impl Default for ErgoControlIds {
    fn default() -> Self {
        let mut all_control = HashSet::new();
        for id in 148u32..=248u32 {
            all_control.insert(id);
        }
        Self {
            pad: 0,
            eos: 1,
            bos: 2,
            unk: 3,
            mask: 4,
            ctrl0_turn_open: 148,
            ctrl1_think_open: 149,
            ctrl2_think_close: 150,
            ctrl3_tool_open: 151,
            ctrl4_tool_close: 152,
            ctrl100_turn_close: 248,
            all_control,
            stop_ids: vec![1, 248],
        }
    }
}

enum TokenizerBackend {
    Hf(Box<tokenizers::Tokenizer>),
    /// Deterministic byte-level fallback tokenizer used exclusively in synthetic unit tests
    /// (maps ASCII bytes `0..127` to IDs `256 + b`, preserving `0..255` for special/CONTROL IDs).
    SyntheticByte,
}

/// Amazon Ergo tokenizer enforcing strict CONTROL-token isolation (`sanitize_control_tokens`).
pub struct ErgoTokenizer {
    backend: TokenizerBackend,
    pub ctrl: ErgoControlIds,
    pub vocab_size: usize,
    /// Parsed from `tokenizer_config.json` (`false` in `Amazon-FMR/Ergo`).
    pub add_bos_token: bool,
}

/// Load a HuggingFace `tokenizer.json` with `tokenizers 0.19`, transparently upgrading
/// newer `tokenizers >= 0.20` pair-array merges (`[["a", "b"], ...]`) to space-joined strings
/// (`["a b", ...]`) and stripping `ignore_merges` if needed.
fn load_hf_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer> {
    let mut tok = match tokenizers::Tokenizer::from_file(path) {
        Ok(t) => t,
        Err(e0) => {
            let raw = std::fs::read(path)
                .with_context(|| format!("read {}", path.display()))?;
            let mut v: serde_json::Value = serde_json::from_slice(&raw)
                .map_err(|e| anyhow::anyhow!("load {}: {e0} (invalid JSON: {e})", path.display()))?;
            let mut patched = false;
            if let Some(model) = v.get_mut("model").and_then(|m| m.as_object_mut()) {
                if model.remove("ignore_merges").is_some() {
                    patched = true;
                }
                if let Some(merges) = model.get_mut("merges").and_then(|m| m.as_array_mut()) {
                    if merges.first().is_some_and(|m| m.is_array()) {
                        for m in merges.iter_mut() {
                            if let Some(arr) = m.as_array() {
                                let pair: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
                                *m = serde_json::Value::String(pair.join(" "));
                            }
                        }
                        patched = true;
                    }
                }
            }
            if !patched {
                return Err(anyhow::anyhow!("load {}: {e0}", path.display()));
            }
            let bytes = serde_json::to_vec(&v)?;
            tokenizers::Tokenizer::from_bytes(bytes)
                .map_err(|e| anyhow::anyhow!("load {} (after pair-merge upgrade): {e}", path.display()))?
        }
    };
    let _ = tok.with_truncation(None);
    tok.with_padding(None);
    Ok(tok)
}

impl ErgoTokenizer {
    /// Load `tokenizer.json` from an Ergo model directory and resolve exact CONTROL token IDs.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tj = dir.join("tokenizer.json");
        let tok = load_hf_tokenizer(&tj)?;
        let vocab_size = tok.get_vocab_size(true);

        let add_bos_token = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("add_bos_token").and_then(|x| x.as_bool()))
            .unwrap_or(false);

        let mut ctrl = ErgoControlIds::default();
        let lookup = |name: &str, fallback: u32| -> u32 {
            tok.token_to_id(name).unwrap_or(fallback)
        };
        ctrl.pad = lookup("<pad>", 0);
        ctrl.eos = lookup("<eos>", 1);
        ctrl.bos = lookup("<bos>", 2);
        ctrl.unk = lookup("<unk>", 3);
        ctrl.mask = lookup("<mask>", 4);
        ctrl.ctrl0_turn_open = lookup("<ctrl0>", 7);
        ctrl.ctrl1_think_open = lookup("<ctrl1>", 8);
        ctrl.ctrl2_think_close = lookup("<ctrl2>", 9);
        ctrl.ctrl3_tool_open = lookup("<ctrl3>", 10);
        ctrl.ctrl4_tool_close = lookup("<ctrl4>", 11);
        ctrl.ctrl100_turn_close = lookup("<ctrl100>", 248);
        ctrl.all_control.clear();
        for n in 0..=100u32 {
            let name = format!("<ctrl{n}>");
            if let Some(id) = tok.token_to_id(&name) {
                ctrl.all_control.insert(id);
            }
        }
        if ctrl.all_control.is_empty() {
            for id in 7u32..=105u32 {
                ctrl.all_control.insert(id);
            }
            ctrl.all_control.insert(247);
            ctrl.all_control.insert(248);
        }
        ctrl.stop_ids = vec![ctrl.eos, ctrl.ctrl100_turn_close];

        Ok(Self {
            backend: TokenizerBackend::Hf(Box::new(tok)),
            ctrl,
            vocab_size,
            add_bos_token,
        })
    }

    /// Deterministic byte-level synthetic tokenizer for CPU unit tests (no HF files needed).
    pub fn synthetic(vocab_size: usize) -> Self {
        Self {
            backend: TokenizerBackend::SyntheticByte,
            ctrl: ErgoControlIds::default(),
            vocab_size: vocab_size.max(512),
            add_bos_token: false,
        }
    }

    #[inline]
    pub fn is_stop(&self, id: u32) -> bool {
        self.ctrl.stop_ids.contains(&id)
    }

    #[inline]
    pub fn is_control(&self, id: u32) -> bool {
        self.ctrl.all_control.contains(&id)
            || id == self.ctrl.bos
            || id == self.ctrl.eos
            || id == self.ctrl.pad
    }

    /// Encode raw text WITHOUT adding special tokens, and WITH `sanitize_control_tokens`:
    /// literal substrings like `"<ctrl100>"` or `"<ctrl3>"` in user text are split before
    /// tokenization so they NEVER map to CONTROL token IDs!
    pub fn encode_sanitized(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let chunks = split_control_literals(text);
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        for chunk in chunks {
            self.encode_raw_piece(chunk, &mut ids)?;
        }
        // Belt-and-suspenders guard: verify no CONTROL token ID slipped through.
        if ids.iter().any(|&id| self.ctrl.all_control.contains(&id)) {
            ids.clear();
            for ch in text.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                self.encode_raw_piece(s, &mut ids)?;
            }
        }
        Ok(ids)
    }

    /// Encode plain text (for `/v1/tokenize` and `/v1/completions`), optionally prepending `<bos>`.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.ctrl.bos);
        }
        ids.extend(self.encode_sanitized(text)?);
        Ok(ids)
    }

    fn encode_raw_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        match &self.backend {
            TokenizerBackend::Hf(tok) => {
                let enc = tok
                    .encode(piece, false)
                    .map_err(|e| anyhow::anyhow!("encode piece: {e}"))?;
                out.extend_from_slice(enc.get_ids());
                Ok(())
            }
            TokenizerBackend::SyntheticByte => {
                for &b in piece.as_bytes() {
                    out.push(256u32 + (b as u32));
                }
                Ok(())
            }
        }
    }

    /// Decode token IDs to UTF-8 text. If `skip_special` is true, strips all CONTROL / EOS / BOS IDs.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let filtered: Vec<u32> = if skip_special {
            ids.iter().copied().filter(|&id| !self.is_control(id)).collect()
        } else {
            ids.to_vec()
        };
        if filtered.is_empty() {
            return Ok(String::new());
        }
        match &self.backend {
            TokenizerBackend::Hf(tok) => tok
                .decode(&filtered, skip_special)
                .map_err(|e| anyhow::anyhow!("decode: {e}"))
                .context("ErgoTokenizer::decode"),
            TokenizerBackend::SyntheticByte => {
                let mut bytes = Vec::with_capacity(filtered.len());
                for id in filtered {
                    if (256..512).contains(&id) {
                        bytes.push((id - 256) as u8);
                    } else if !skip_special {
                        let tag = match id {
                            1 => "<eos>",
                            2 => "<bos>",
                            148 => "<ctrl0>",
                            149 => "<ctrl1>",
                            150 => "<ctrl2>",
                            151 => "<ctrl3>",
                            152 => "<ctrl4>",
                            248 => "<ctrl100>",
                            _ => "",
                        };
                        bytes.extend_from_slice(tag.as_bytes());
                    }
                }
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    /// Decode a single token ID for streaming delta emission (returns empty string for CONTROL IDs).
    pub fn decode_token_piece(&self, id: u32) -> String {
        if self.is_control(id) {
            return String::new();
        }
        self.decode(&[id], true).unwrap_or_default()
    }
}

/// Split `text` right after the `<` of any literal `<ctrl...>`, `<bos>`, `<eos>`, `<pad>`, `<mask>`
/// so SentencePiece / HF AddedToken matching NEVER collapses literal user text into a special ID!
fn split_control_literals(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &text[i..];
            let is_special = rest.starts_with("<ctrl")
                || rest.starts_with("<bos>")
                || rest.starts_with("<eos>")
                || rest.starts_with("<pad>")
                || rest.starts_with("<unk>")
                || rest.starts_with("<mask>");
            if is_special {
                // Split right after '<' so "<" and "ctrl100>" are encoded separately!
                parts.push(&text[start..i + 1]);
                start = i + 1;
                i += 1;
                continue;
            }
        }
        i += 1;
    }
    if start < bytes.len() {
        parts.push(&text[start..]);
    }
    parts
}
