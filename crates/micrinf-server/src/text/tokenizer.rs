//! The model's tokenizer/tokenizer.json via the `tokenizers` crate + incremental (streaming) decoding.
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use tokenizers::Tokenizer;

/// End-of-sequence ids (<|endoftext|>, <|im_end|>): never decoded into output text.
pub const EOS: [u32; 2] = [248044, 248046];

pub fn is_eos(id: u32) -> bool {
    EOS.contains(&id)
}

pub struct Tok {
    inner: Tokenizer,
    path: PathBuf,
}

impl Tok {
    pub fn load(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self { inner, path: path.to_path_buf() })
    }

    /// The tokenizer.json this was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The id of a token given by its text (e.g. `</think>`, `<|fim_prefix|>`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Same as Python `tok.encode(text, add_special_tokens=False).ids`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.inner.encode_fast(text, false).map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// The text bytes of every token id (byte-level BPE: GPT-2's byte <-> character table reversed; a token can hold
    /// part of a UTF-8 character), for the engine's script-switch penalty.
    pub fn token_bytes(&self) -> micrinf_engine::engine::TokenBytes {
        let mut byte = std::collections::HashMap::new();
        let mut n = 0;
        for b in 0..=255u8 {
            let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            let c = if printable { b as u32 } else { 256 + n };
            n += !printable as u32;
            byte.insert(char::from_u32(c).unwrap(), b);
        }
        let ids = (0..self.inner.get_vocab_size(true) as u32).map(|id| {
            let t = self.inner.id_to_token(id).unwrap_or_default();
            let mut out = Vec::with_capacity(t.len());
            for c in t.chars() {
                match byte.get(&c) {
                    Some(&b) => out.push(b),
                    // not byte-level encoded (added tokens): as written
                    None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
            out
        });
        micrinf_engine::engine::TokenBytes(std::sync::Arc::new(ids.collect()))
    }

    /// The special tokens a chat response may not contain: every added token (`<|im_start|>`, `<think>`,
    /// `<tool_response>`, the FIM, vision and audio tokens, ...) except EOS; `<tool_call>` / `</tool_call>` are allowed
    /// when the request declares `tools`; `</think>` is allowed once when the response starts in the reasoning
    /// (`in_thinking`), never in the answer.
    pub fn chat_ban(&self, tools: bool, in_thinking: bool) -> crate::scheduler::backend::Ban {
        let calls = [self.token_id("<tool_call>"), self.token_id("</tool_call>")];
        let think_end = self.token_id("</think>");
        let mut ids: Vec<u32> = self
            .inner
            .get_added_tokens_decoder()
            .keys()
            .copied()
            .filter(|&t| !is_eos(t) && !(tools && calls.contains(&Some(t))) && !(in_thinking && Some(t) == think_end))
            .collect();
        ids.sort_unstable();
        crate::scheduler::backend::Ban { ids, once: think_end.filter(|_| in_thinking) }
    }

    /// The added tokens (`<|im_start|>`, `<think>`, ...): the tokenizer matches them in text as a whole.
    pub fn added_ids(&self) -> Vec<u32> {
        self.inner.get_added_tokens_decoder().keys().copied().collect()
    }

    /// `decode(ids, skip_special_tokens=False)`.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, false).unwrap_or_default()
    }
}

/// Streaming detokenizer: emits text only once it is complete UTF-8 (a multi-byte character can be split over
/// several byte-level tokens; partial decodes end in U+FFFD). Uses a small sliding window (prefix_offset ..
/// read_offset) so each step decodes O(window) tokens instead of the whole output.
#[derive(Default)]
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one (non-EOS) token; returns the newly completed text (possibly empty).
    pub fn push(&mut self, tok: &Tok, id: u32) -> String {
        self.ids.push(id);
        let prefix = tok.decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = tok.decode(&self.ids[self.prefix_offset..]);
        if full.len() > prefix.len() && !full.ends_with('\u{FFFD}') {
            let delta = match full.get(prefix.len()..) {
                Some(d) if full.starts_with(&prefix) => d.to_string(),
                _ => full.chars().skip(prefix.chars().count()).collect(),
            };
            self.prefix_offset = self.read_offset;
            self.read_offset = self.ids.len();
            delta
        } else {
            String::new()
        }
    }

    /// Whatever is still pending at the end (an incomplete character decodes to U+FFFD, as Python would).
    pub fn flush(&mut self, tok: &Tok) -> String {
        if self.read_offset >= self.ids.len() {
            return String::new();
        }
        let prefix = tok.decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = tok.decode(&self.ids[self.prefix_offset..]);
        self.prefix_offset = self.read_offset;
        self.read_offset = self.ids.len();
        full.get(prefix.len()..).unwrap_or_default().to_string()
    }
}
