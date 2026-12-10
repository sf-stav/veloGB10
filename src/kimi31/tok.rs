//! `kimi31::tok` — Native Rust `tiktoken.model` BPE tokenizer for `moonshotai/Kimi-K3.1-Pro`
//! (`vocab_size = 163,840`, base64-encoded rank lines + exact Kimi-K3 special tokens `163584..163839`),
//! with automatic `tokenizer.json` fallback when present (e.g. `bullix/kimi-k3.1-pro-exl3-1.0bpw`).

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const TOK_BOS: u32 = 163_584;
pub const TOK_EOS: u32 = 163_585;
pub const TOK_END_OF_MSG: u32 = 163_586;
pub const TOK_OPEN: u32 = 163_587;
pub const TOK_CLOSE: u32 = 163_588;
pub const TOK_SEP: u32 = 163_589;
pub const TOK_EOT: u32 = 163_593;
pub const TOK_MEDIA_BEGIN: u32 = 163_602;
pub const TOK_MEDIA_CONTENT: u32 = 163_603;
pub const TOK_MEDIA_END: u32 = 163_604;
pub const TOK_MEDIA_PAD: u32 = 163_605;
pub const TOK_PAD: u32 = 163_839;

/// Segment produced by the Kimi-K3 XTML chat renderer (`encoding_k3.py::EncodeSegment`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

impl EncodeSegment {
    pub fn plain(s: impl Into<String>) -> Self {
        Self { text: s.into(), allow_special: false }
    }
    pub fn special(s: impl Into<String>) -> Self {
        Self { text: s.into(), allow_special: true }
    }
}

enum Backend {
    /// Native byte-level BPE parsed directly from `tiktoken.model` + `tokenizer_config.json`.
    Tiktoken {
        encoder: HashMap<Vec<u8>, u32>,
        decoder: HashMap<u32, Vec<u8>>,
        special_enc: HashMap<String, u32>,
        special_dec: HashMap<u32, String>,
    },
    /// Pre-converted Hugging Face `tokenizer.json` (e.g. `bullix` pack).
    HfFast(tokenizers::Tokenizer),
}

pub struct Kimi31Tokenizer {
    backend: Backend,
    pub stop_ids: Vec<u32>,
    vocab_cache: std::sync::OnceLock<std::sync::Arc<crate::json_schema::VocabTable>>,
}

impl Kimi31Tokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let stop_ids = vec![TOK_END_OF_MSG, TOK_EOS, TOK_EOT];
        let tj = dir.join("tokenizer.json");
        if tj.is_file() {
            let tok = tokenizers::Tokenizer::from_file(&tj)
                .map_err(|e| anyhow::anyhow!("loading {}: {e}", tj.display()))?;
            return Ok(Self {
                backend: Backend::HfFast(tok),
                stop_ids,
                vocab_cache: std::sync::OnceLock::new(),
            });
        }

        let tm = dir.join("tiktoken.model");
        if !tm.is_file() {
            bail!("neither tokenizer.json nor tiktoken.model found in {}", dir.display());
        }
        let raw = std::fs::read_to_string(&tm).with_context(|| format!("reading {}", tm.display()))?;
        let mut encoder = HashMap::with_capacity(165_000);
        let mut decoder = HashMap::with_capacity(165_000);
        let b64 = base64::engine::general_purpose::STANDARD;
        for (lineno, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let b64_tok = it
                .next()
                .ok_or_else(|| anyhow::anyhow!("tiktoken.model:{}: missing token", lineno + 1))?;
            let rank_s = it
                .next()
                .ok_or_else(|| anyhow::anyhow!("tiktoken.model:{}: missing rank", lineno + 1))?;
            let rank: u32 = rank_s
                .parse()
                .with_context(|| format!("tiktoken.model:{}: invalid rank '{rank_s}'", lineno + 1))?;
            let bytes = b64
                .decode(b64_tok)
                .with_context(|| format!("tiktoken.model:{}: base64 decode", lineno + 1))?;
            decoder.insert(rank, bytes.clone());
            encoder.insert(bytes, rank);
        }

        let mut special_enc = default_special_tokens();
        let tc = dir.join("tokenizer_config.json");
        if let Ok(txt) = std::fs::read_to_string(&tc) {
            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                if let Some(atd) = v.get("added_tokens_decoder").and_then(Value::as_object) {
                    for (id_s, entry) in atd {
                        if let (Ok(id), Some(content)) = (id_s.parse::<u32>(), entry.get("content").and_then(Value::as_str)) {
                            special_enc.insert(content.to_string(), id);
                        }
                    }
                }
            }
        }
        let special_dec: HashMap<u32, String> = special_enc.iter().map(|(k, &v)| (v, k.clone())).collect();

        Ok(Self {
            backend: Backend::Tiktoken {
                encoder,
                decoder,
                special_enc,
                special_dec,
            },
            stop_ids,
            vocab_cache: std::sync::OnceLock::new(),
        })
    }

    /// Build a minimal in-memory byte-level tokenizer for deterministic unit tests.
    #[cfg(test)]
    pub fn test_byte_level() -> Self {
        let mut encoder = HashMap::new();
        let mut decoder = HashMap::new();
        for b in 0u8..=255 {
            encoder.insert(vec![b], b as u32);
            decoder.insert(b as u32, vec![b]);
        }
        let special_enc = default_special_tokens();
        let special_dec = special_enc.iter().map(|(k, &v)| (v, k.clone())).collect();
        Self {
            backend: Backend::Tiktoken {
                encoder,
                decoder,
                special_enc,
                special_dec,
            },
            stop_ids: vec![TOK_END_OF_MSG, TOK_EOS, TOK_EOT],
            vocab_cache: std::sync::OnceLock::new(),
        }
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    /// Encode XTML segments respecting `allow_special` (structural tags vs user text).
    pub fn encode_segments(&self, segments: &[EncodeSegment]) -> Result<Vec<u32>> {
        Ok(self.encode_segments_with_boundary(segments, 0)?.0)
    }

    /// Encode XTML segments in a single pass, also returning the exact token offset corresponding
    /// to `boundary_seg` (used for K6 shared system/tool prefix pinning).
    pub fn encode_segments_with_boundary(
        &self,
        segments: &[EncodeSegment],
        boundary_seg: usize,
    ) -> Result<(Vec<u32>, usize)> {
        let (ids, b, _) = self.encode_segments_with_boundaries(segments, boundary_seg, &[])?;
        Ok((ids, b))
    }

    /// Encode XTML segments in a single pass, mapping `boundary_seg` and sorted `extra_segs`
    /// (K16 `FrontierReplay` turn boundaries) to exact token offsets.
    pub fn encode_segments_with_boundaries(
        &self,
        segments: &[EncodeSegment],
        boundary_seg: usize,
        extra_segs: &[usize],
    ) -> Result<(Vec<u32>, usize, Vec<usize>)> {
        let mut ids = Vec::new();
        let mut boundary_tok = 0usize;
        let mut extra_toks = Vec::with_capacity(extra_segs.len());
        let mut ei = 0usize;
        for (idx, seg) in segments.iter().enumerate() {
            if idx == boundary_seg {
                boundary_tok = ids.len();
            }
            while ei < extra_segs.len() && extra_segs[ei] == idx {
                extra_toks.push(ids.len());
                ei += 1;
            }
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                self.encode_special_str(&seg.text, &mut ids)?;
            } else {
                self.encode_plain(&seg.text, &mut ids)?;
            }
        }
        if boundary_seg >= segments.len() {
            boundary_tok = ids.len();
        }
        while ei < extra_segs.len() {
            extra_toks.push(ids.len());
            ei += 1;
        }
        Ok((ids, boundary_tok, extra_toks))
    }

    pub fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        match &self.backend {
            Backend::HfFast(tok) => {
                let enc = tok
                    .encode(text, false)
                    .map_err(|e| anyhow::anyhow!("tokenizer encode: {e}"))?;
                out.extend_from_slice(enc.get_ids());
            }
            Backend::Tiktoken { encoder, .. } => {
                for chunk in split_bpe_chunks(text) {
                    bpe_encode_bytes(chunk.as_bytes(), encoder, out);
                }
            }
        }
        Ok(())
    }

    fn encode_special_str(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        match &self.backend {
            Backend::HfFast(tok) => {
                if let Some(id) = tok.token_to_id(text) {
                    out.push(id);
                } else {
                    let enc = tok
                        .encode(text, false)
                        .map_err(|e| anyhow::anyhow!("tokenizer encode special: {e}"))?;
                    out.extend_from_slice(enc.get_ids());
                }
            }
            Backend::Tiktoken { special_enc, .. } => {
                if let Some(&id) = special_enc.get(text) {
                    out.push(id);
                } else {
                    self.encode_plain(text, out)?;
                }
            }
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        match &self.backend {
            Backend::HfFast(tok) => tok
                .decode(ids, skip_special)
                .map_err(|e| anyhow::anyhow!("tokenizer decode: {e}")),
            Backend::Tiktoken { decoder, special_dec, .. } => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    if let Some(b) = decoder.get(&id) {
                        bytes.extend_from_slice(b);
                    } else if let Some(sp) = special_dec.get(&id) {
                        if !skip_special {
                            bytes.extend_from_slice(sp.as_bytes());
                        }
                    }
                }
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    /// Cached vocabulary byte trie for `crate::json_schema` constrained decoding.
    /// Built once per tokenizer instance; omits special/control tokens so FSM outputs valid UTF-8 JSON.
    pub fn vocab_table(&self) -> std::sync::Arc<crate::json_schema::VocabTable> {
        self.vocab_cache
            .get_or_init(|| {
                let pieces: Vec<(u32, Vec<u8>)> = match &self.backend {
                    Backend::Tiktoken { decoder, .. } => decoder
                        .iter()
                        .map(|(&id, bytes)| (id, bytes.clone()))
                        .collect(),
                    Backend::HfFast(tok) => {
                        let vocab = tok.get_vocab(false);
                        let mut out = Vec::with_capacity(vocab.len());
                        for (_tok_s, id) in vocab {
                            if self.stop_ids.contains(&id) {
                                continue;
                            }
                            if let Ok(piece) = tok.decode(&[id], true) {
                                if !piece.is_empty() {
                                    out.push((id, piece.into_bytes()));
                                }
                            }
                        }
                        out
                    }
                };
                std::sync::Arc::new(crate::json_schema::VocabTable::build(pieces))
            })
            .clone()
    }
}

fn default_special_tokens() -> HashMap<String, u32> {
    let mut m = HashMap::new();
    for &(s, id) in &[
        ("[BOS]", TOK_BOS),
        ("[EOS]", TOK_EOS),
        ("<|end_of_msg|>", TOK_END_OF_MSG),
        ("<|open|>", TOK_OPEN),
        ("<|close|>", TOK_CLOSE),
        ("<|sep|>", TOK_SEP),
        ("[EOT]", TOK_EOT),
        ("<|media_begin|>", TOK_MEDIA_BEGIN),
        ("<|media_content|>", TOK_MEDIA_CONTENT),
        ("<|media_end|>", TOK_MEDIA_END),
        ("<|media_pad|>", TOK_MEDIA_PAD),
        ("[PAD]", TOK_PAD),
    ] {
        m.insert(s.to_string(), id);
    }
    m
}

/// Lightweight whitespace/punctuation pre-tokenizer for byte-level BPE (matches tiktoken chunking).
fn split_bpe_chunks(s: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = s[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if i > start && (ch == '\n' || (ch == ' ' && !s[start..i].ends_with(' '))) {
            chunks.push(&s[start..i]);
            start = i;
        }
        i += clen;
    }
    if start < bytes.len() {
        chunks.push(&s[start..]);
    }
    chunks
}

/// Exact Tiktoken BPE byte-pair merge algorithm (`byte_pair_encode`).
fn bpe_encode_bytes(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>, out: &mut Vec<u32>) {
    if piece.is_empty() {
        return;
    }
    if let Some(&id) = ranks.get(piece) {
        out.push(id);
        return;
    }
    if piece.len() == 1 {
        if let Some(&id) = ranks.get(piece) {
            out.push(id);
        }
        return;
    }
    // Maintain list of part boundaries (start_offset, merge_rank_with_next)
    let mut parts: Vec<(usize, u32)> = (0..=piece.len()).map(|i| (i, u32::MAX)).collect();
    let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
        if i + 2 < parts.len() {
            let slice = &piece[parts[i].0..parts[i + 2].0];
            ranks.get(slice).copied().unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };
    for i in 0..parts.len().saturating_sub(2) {
        parts[i].1 = get_rank(&parts, i);
    }
    while parts.len() > 2 {
        let mut best_rank = u32::MAX;
        let mut best_idx = 0usize;
        for i in 0..parts.len() - 2 {
            if parts[i].1 < best_rank {
                best_rank = parts[i].1;
                best_idx = i;
            }
        }
        if best_rank == u32::MAX {
            break;
        }
        parts.remove(best_idx + 1);
        parts[best_idx].1 = get_rank(&parts, best_idx);
        if best_idx > 0 {
            parts[best_idx - 1].1 = get_rank(&parts, best_idx - 1);
        }
    }
    for w in parts.windows(2) {
        let slice = &piece[w[0].0..w[1].0];
        if let Some(&id) = ranks.get(slice) {
            out.push(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_segments_preserves_special_vs_plain() {
        let tok = Kimi31Tokenizer::test_byte_level();
        let segs = vec![
            EncodeSegment::special("<|open|>"),
            EncodeSegment::plain("message role=\"user\""),
            EncodeSegment::special("<|sep|>"),
            EncodeSegment::plain("hello <|open|>"),
            EncodeSegment::special("<|end_of_msg|>"),
        ];
        let ids = tok.encode_segments(&segs).unwrap();
        assert_eq!(ids[0], TOK_OPEN);
        assert_eq!(*ids.last().unwrap(), TOK_END_OF_MSG);
        // The literal "<|open|>" inside plain user text must NOT be encoded as TOK_OPEN!
        assert_eq!(ids.iter().filter(|&&id| id == TOK_OPEN).count(), 1);
        let decoded = tok.decode(&ids, true).unwrap();
        assert!(decoded.contains("hello <|open|>"));
    }
}
