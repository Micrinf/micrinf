//! Structured outputs: a JSON schema (OpenAI `response_format`, Anthropic `output_format` / `output_config.format`)
//! -> an llguidance grammar -> the allowed tokens of every step ([`TokenMask`], applied by the engine before the
//! lm_head's top-k and sampling, so a disallowed token is never chosen).
//!
//! The token trie is built once from the model's tokenizer.json (lazily, on the first constrained request). The added
//! tokens (`<think>`, `<tool_call>`, `<|fim_*|>`, ...) get no bytes, so the grammar never allows them; `<|im_end|>`
//! is the grammar's EOS (allowed once the JSON value is complete). With thinking on, the mask applies only after
//! `</think>`: the reasoning stays free, the answer is constrained (it may start with up to two newline tokens, as
//! the template's `</think>\n\n` does).
use std::sync::Arc;

use anyhow::{anyhow, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};

use crate::scheduler::backend::TokenMask;
use crate::text::tokenizer::Tok;

/// Whitespace between JSON tokens: bounded, so a model cannot loop on whitespace forever.
const WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,64}";

pub struct Grammars {
    factory: ParserFactory,
    think_end: u32,
    eos: u32,
    /// "\n", "\n\n": allowed before the JSON value after `</think>`
    newlines: Vec<u32>,
}

impl Grammars {
    pub fn new(tok: &Tok) -> Result<Self> {
        let j: Value = serde_json::from_slice(&std::fs::read(tok.path())?)?;
        let mut words = llguidance::token_bytes_from_tokenizer_json(&j)?;
        let id = |t: &str| tok.token_id(t).ok_or_else(|| anyhow!("tokenizer has no {t}"));
        let (eos, think_end) = (id("<|im_end|>")?, id("</think>")?);
        for a in j["added_tokens"].as_array().into_iter().flatten() {
            match a["id"].as_u64() {
                Some(i) if i as u32 != eos && (i as usize) < words.len() => words[i as usize].clear(),
                _ => {}
            }
        }
        let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, eos), &words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        let newlines =
            ["\n", "\n\n"].iter().filter_map(|s| tok.encode(s).ok()).filter(|v| v.len() == 1).map(|v| v[0]).collect();
        Ok(Self { factory, think_end, eos, newlines })
    }

    /// A mask that admits exactly the JSON values of `schema`; with `in_thinking` (the prompt ends in an open
    /// `<think>`) it applies from the token after `</think>` on.
    pub fn json_mask(&self, schema: &Value, in_thinking: bool) -> Result<Box<dyn TokenMask>, String> {
        let mut schema = schema.clone();
        let Some(o) = schema.as_object_mut() else { return Err("the JSON schema must be an object".into()) };
        o.entry("x-guidance").or_insert(json!({"whitespace_pattern": WHITESPACE}));
        let m = Matcher::new(self.factory.create_parser(TopLevelGrammar::from_json_schema(schema)));
        if let Some(e) = m.get_error() {
            return Err(format!("invalid JSON schema: {e}"));
        }
        let (think_end, eos, lead) =
            (self.think_end, self.eos, if in_thinking { self.newlines.clone() } else { vec![] });
        Ok(Box::new(JsonMask { m, active: !in_thinking, think_end, eos, lead, n_lead: 0, bits: vec![] }))
    }
}

/// The JSON schema of a request: OpenAI `response_format` (`json_object` / `json_schema`), Anthropic
/// `output_format` or `output_config.format` (`json_schema`). None: free text.
pub fn requested_schema(body: &Value) -> Result<Option<Value>, String> {
    let rf = body
        .get("response_format")
        .or_else(|| body.get("output_format"))
        .or_else(|| body.get("output_config").and_then(|o| o.get("format")));
    let Some(rf) = rf.filter(|v| !v.is_null()) else { return Ok(None) };
    match rf.get("type").and_then(|t| t.as_str()) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => rf
            .get("json_schema")
            .map(|j| j.get("schema"))
            .unwrap_or_else(|| rf.get("schema"))
            .filter(|s| s.is_object())
            .cloned()
            .map(Some)
            .ok_or_else(|| "response_format: json_schema.schema (an object) is required".to_string()),
        t => Err(format!("response_format: unsupported type {t:?} (text, json_object or json_schema)")),
    }
}

struct JsonMask {
    m: Matcher,
    /// false while the model is still thinking
    active: bool,
    think_end: u32,
    eos: u32,
    /// newline tokens allowed before the value (cleared once the value starts), and how many were taken
    lead: Vec<u32>,
    n_lead: usize,
    bits: Vec<u32>,
}

impl TokenMask for JsonMask {
    fn allowed(&mut self) -> Option<&[u32]> {
        if !self.active {
            return None;
        }
        self.bits = match self.m.compute_mask_or_eos() {
            Ok(v) => v.into(),
            Err(e) => {
                // should not happen (only allowed tokens are pushed): end the answer
                tracing::warn!("structured output: {e}; ending the answer");
                let mut b = vec![0u32; self.eos as usize / 32 + 1];
                b[self.eos as usize / 32] |= 1 << (self.eos % 32);
                b
            }
        };
        for &t in &self.lead {
            if let Some(w) = self.bits.get_mut(t as usize / 32) {
                *w |= 1 << (t % 32);
            }
        }
        Some(&self.bits)
    }

    fn push(&mut self, token: u32) {
        if !self.active {
            self.active = token == self.think_end;
        } else if self.lead.contains(&token) {
            self.n_lead += 1;
            if self.n_lead == 2 {
                self.lead.clear();
            }
        } else if token != self.eos {
            self.lead.clear();
            if let Err(e) = self.m.consume_token(token) {
                tracing::warn!("structured output: token {token} rejected: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_schema_shapes() {
        let s = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        assert_eq!(requested_schema(&json!({})).unwrap(), None);
        assert_eq!(requested_schema(&json!({"response_format": {"type": "text"}})).unwrap(), None);
        assert_eq!(
            requested_schema(&json!({"response_format": {"type": "json_object"}})).unwrap(),
            Some(json!({"type": "object"}))
        );
        let oa = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": s, "strict": true}}});
        assert_eq!(requested_schema(&oa).unwrap(), Some(s.clone()));
        let an = json!({"output_format": {"type": "json_schema", "schema": s}});
        assert_eq!(requested_schema(&an).unwrap(), Some(s.clone()));
        let an2 = json!({"output_config": {"effort": "low", "format": {"type": "json_schema", "schema": s}}});
        assert_eq!(requested_schema(&an2).unwrap(), Some(s));
        assert!(requested_schema(&json!({"response_format": {"type": "json_schema"}})).is_err());
        assert!(requested_schema(&json!({"response_format": {"type": "grammar"}})).is_err());
    }
}
