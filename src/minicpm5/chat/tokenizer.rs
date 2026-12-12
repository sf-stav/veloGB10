//! `minicpm5::chat::tokenizer` — HF `tokenizer.json` loader (with `tokenizers >= 0.20`
//! pair-merge upgrade), exact MiniCPM5 special token resolution (`<s>=0`, `</s>=1`,
//! `<|im_start|>`, `<|im_end|>=130073`, `<think>`, `</think>`), plus deterministic
//! byte-level synthetic fallback for unit tests.

use anyhow::{anyhow, Context, Result};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MiniCpm5SpecialIds {
    pub bos: u32,
    pub eos: u32,
    pub im_end: u32,
    pub im_start: Option<u32>,
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    pub stop_ids: Vec<u32>,
}

impl Default for MiniCpm5SpecialIds {
    fn default() -> Self {
        Self {
            bos: 0,
            eos: 1,
            im_end: 130_073,
            im_start: None,
            think_open: None,
            think_close: None,
            stop_ids: vec![1, 130_073],
        }
    }
}

enum Backend {
    Hf(Box<tokenizers::Tokenizer>),
    SyntheticByte,
}

pub struct MiniCpm5Tokenizer {
    backend: Backend,
    pub special: MiniCpm5SpecialIds,
    pub vocab_size: usize,
    /// ST-SERV-020: Load-time pre-decoded single-token table for O(1) lock-free SSE decode!
    tok_cache: Vec<String>,
}

fn load_hf_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer> {
    let mut tok = match tokenizers::Tokenizer::from_file(path) {
        Ok(t) => t,
        Err(e0) => {
            let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            let mut v: serde_json::Value = serde_json::from_slice(&raw)
                .map_err(|e| anyhow!("load {}: {e0} (invalid JSON: {e})", path.display()))?;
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
                return Err(anyhow!("load {}: {e0}", path.display()));
            }
            let bytes = serde_json::to_vec(&v)?;
            tokenizers::Tokenizer::from_bytes(bytes)
                .map_err(|e| anyhow!("load {} (upgraded merges): {e}", path.display()))?
        }
    };
    let _ = tok.with_truncation(None);
    tok.with_padding(None);
    Ok(tok)
}

impl MiniCpm5Tokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tj = dir.join("tokenizer.json");
        let tok = load_hf_tokenizer(&tj)?;
        let vocab_size = tok.get_vocab_size(true);
        let bos = tok.token_to_id("<s>").unwrap_or(0);
        let eos = tok.token_to_id("</s>").unwrap_or(1);
        let im_end = tok.token_to_id("<|im_end|>").unwrap_or(130_073);
        let im_start = tok.token_to_id("<|im_start|>");
        let think_open = tok.token_to_id("<think>");
        let think_close = tok.token_to_id("</think>");
        let mut stop_ids = vec![eos];
        if !stop_ids.contains(&im_end) {
            stop_ids.push(im_end);
        }
        let mut tok_cache = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let tid = id as u32;
            if stop_ids.contains(&tid) {
                tok_cache.push(String::new());
            } else {
                tok_cache.push(tok.decode(&[tid], false).unwrap_or_default());
            }
        }
        Ok(Self {
            backend: Backend::Hf(Box::new(tok)),
            special: MiniCpm5SpecialIds {
                bos,
                eos,
                im_end,
                im_start,
                think_open,
                think_close,
                stop_ids,
            },
            vocab_size,
            tok_cache,
        })
    }

    pub fn synthetic(vocab_size: usize) -> Self {
        let mut special = MiniCpm5SpecialIds::default();
        special.im_end = 2;
        special.stop_ids = vec![1, 2];
        Self { backend: Backend::SyntheticByte, special, vocab_size, tok_cache: Vec::new() }
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.special.stop_ids.contains(&id)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf(tok) => {
                let enc = tok
                    .encode(text, add_special_tokens)
                    .map_err(|e| anyhow!("tokenize error: {e}"))?;
                Ok(enc.get_ids().to_vec())
            }
            Backend::SyntheticByte => {
                let mut ids = Vec::with_capacity(text.len() + 1);
                if add_special_tokens {
                    ids.push(self.special.bos);
                }
                for &b in text.as_bytes() {
                    let id = (32 + b as u32) % (self.vocab_size.max(300) as u32);
                    ids.push(id);
                }
                Ok(ids)
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match &self.backend {
            Backend::Hf(tok) => tok
                .decode(ids, skip_special_tokens)
                .map_err(|e| anyhow!("detokenize error: {e}")),
            Backend::SyntheticByte => {
                let mut bytes = Vec::with_capacity(ids.len());
                for &id in ids {
                    if skip_special_tokens && (id <= 2 || self.special.stop_ids.contains(&id)) {
                        continue;
                    }
                    if id >= 32 && id < 288 {
                        bytes.push((id - 32) as u8);
                    }
                }
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    pub fn decode_single_token(&self, id: u32) -> String {
        if self.is_stop(id) {
            return String::new();
        }
        if let Some(cached) = self.tok_cache.get(id as usize) {
            return cached.clone();
        }
        self.decode(&[id], false).unwrap_or_default()
    }
}
