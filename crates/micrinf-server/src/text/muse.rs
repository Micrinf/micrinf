//! Muse Glimmer's text: what its chat format and tokenizer say. Messages start with `<|start|>`, a reply is a sequence
//! of them (`to=self` is the reasoning, `to=user` the answer, `to=NAME` a tool call) and ends with `<|eot|>`; the model
//! always thinks, in the efforts low, medium, high and xhigh. Its output parser is `crate::text::muse_parser`. The server
//! reaches all of it through `crate::text::dialect`.
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::scheduler::ThinkBudget;
use crate::text::muse_parser::{EOM, START};
use crate::text::sampling::Params;
use crate::text::tokenizer::Tok;

/// Placeholder signature for thinking blocks.
pub const SIGNATURE: &str = "muse-local";

/// What the model card says to sample with when a request says nothing: temperature 1.0, top_p 0.95, top_k 64.
/// The repetition guard of Muse Glimmer by default: the loop stop only (a reply that ends in the same pattern repeated 8
/// times is ended, the value of Qwen4's); DRY is off. No presence penalty, bans or hints.
pub const REPEAT: micrinf_engine::backend::Repeat =
    micrinf_engine::backend::Repeat { multiplier: 0.0, base: 1.75, allowed_len: 2, loop_stop: 8 };
pub const SAMPLING: Params = Params { temperature: 1.0, top_p: 0.95, top_k: 64, presence_penalty: 0.0 };

/// The efforts the model has (the status field `efforts`): it does not turn thinking off.
pub const EFFORTS: [&str; 4] = ["low", "medium", "high", "xhigh"];

/// The text that ends a reasoning that reached its budget: a sentence, the end of the reasoning message and the start
/// of the next one; the model then writes its recipient (the user, or a tool) itself.
pub const EARLY_STOP: &str =
    "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.<|eom|><|start|>assistant";

/// The token the template writes for an image part, and the tokens around the pictures of a prompt.
pub const PATCH: &str = "<|patch|>";
pub const IMAGE_START: &str = "<|image_start|>";
pub const IMAGE_END: &str = "<|image_end|>";

/// The ids of the model folder the dialect needs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ids {
    /// the end tokens (`<|end_of_text|>`, `<|eot|>`): never decoded into the reply
    pub eos: Vec<u32>,
    /// `<|eom|>`, which ends a message of the reply: the first is the reasoning
    pub eom: Option<u32>,
    /// the text the chat template starts with
    pub bos: String,
    /// the tokens of a picture (`<|image_start|>`, the `<|patch|>` the template writes, `<|image_end|>`), none when
    /// the tokenizer lacks them
    pub image: Option<crate::text::dialect::ImageTokens>,
}

fn ids_of(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Number(n)) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect(),
        _ => vec![],
    }
}

impl Ids {
    /// From the model folder's `generation_config.json` (else `config.json`) and the tokenizer.
    pub fn load(dir: &Path, tok: &Tok) -> Result<Ids> {
        let read = |name: &str| -> Option<Value> { serde_json::from_slice(&std::fs::read(dir.join(name)).ok()?).ok() };
        let root = read("config.json").with_context(|| format!("reading {}/config.json", dir.display()))?;
        // (the ids are in the text config)
        let config = root.get("text_config").unwrap_or(&root);
        let mut eos = ids_of(read("generation_config.json").as_ref().and_then(|g| g.get("eos_token_id")));
        if eos.is_empty() {
            eos = ids_of(config.get("eos_token_id"));
        }
        if eos.is_empty() {
            eos = tok.token_id("<|eot|>").into_iter().collect();
        }
        let bos = ids_of(config.get("bos_token_id"))
            .first()
            .map(|&b| tok.decode(&[b]))
            .with_context(|| format!("{}/config.json has no bos_token_id", dir.display()))?;
        let pad = ids_of(root.get("image_token_id").or_else(|| config.get("image_token_id")))
            .first()
            .copied()
            .or_else(|| tok.token_id(PATCH));
        let wrap = tok.token_id(IMAGE_START).zip(tok.token_id(IMAGE_END));
        let image = pad.zip(wrap).map(|(pad, wrap)| crate::text::dialect::ImageTokens { pad, wrap: Some(wrap) });
        Ok(Ids { eos, eom: tok.token_id(EOM), bos, image })
    }
}

/// The template's `reasoning_effort` for an effort of the API: the model always thinks, so `off` is low and `max`
/// (xhigh without a thinking budget) is xhigh.
pub fn effort_of(effort: &str) -> &'static str {
    match effort {
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => "low",
    }
}

pub fn template_args(effort: &str) -> Vec<(&'static str, Value)> {
    vec![("reasoning_effort", Value::from(effort_of(effort)))]
}

/// The Anthropic prefill after the generation prompt `<|start|>assistant`: the reasoning written so far, the
/// answer written so far, or both. Returns whether the response is still in the reasoning.
pub fn prefill(prompt: &mut String, reasoning: &str, text: &str) -> bool {
    if !reasoning.is_empty() {
        prompt.push_str(" to=self<|message|>");
        prompt.push_str(reasoning);
        if text.is_empty() {
            return true;
        }
        prompt.push_str(EOM);
        prompt.push_str(START);
        prompt.push_str("assistant");
    }
    prompt.push_str(" to=user<|message|>");
    prompt.push_str(text);
    false
}

/// The thinking budget: `<|eom|>` ends the reasoning, [`EARLY_STOP`] is forced when the budget is reached. None:
/// `budget` 0 (unlimited) or a tokenizer that cannot say it.
pub fn think_budget(tok: &Tok, ids: &Ids, budget: u32, effort: &str) -> Option<ThinkBudget> {
    if budget == 0 {
        return None;
    }
    let close = ids.eom?;
    let forced = tok.encode(EARLY_STOP).ok().filter(|f| f.contains(&close) && tok.decode(f) == EARLY_STOP)?;
    // (a reply that begins with its message to the user has no reasoning message: the budget is for the reasoning only)
    let no_reasoning = tok.encode(" to=user<|message|>").unwrap_or_default();
    Some(ThinkBudget { hint: None, budget, close, forced, no_reasoning, effort: effort.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model folder of the tests (`MICRINF_TEST_MUSE`), or None with the line that says so.
    fn folder() -> Option<std::path::PathBuf> {
        let dir = std::env::var_os("MICRINF_TEST_MUSE").map(std::path::PathBuf::from);
        if dir.is_none() {
            println!(
                "skipped: MICRINF_TEST_MUSE is not set (the Muse Glimmer model folder; its tokenizer files are read)"
            );
        }
        dir
    }

    #[test]
    fn the_ids_come_from_the_model_folder() {
        let Some(dir) = folder() else { return };
        let tok = Tok::load(&dir.join("tokenizer.json")).unwrap();
        let ids = Ids::load(&dir, &tok).unwrap();
        // <|end_of_text|> and <|eot|>, not <|eom|>
        assert_eq!(ids.eos, vec![tok.token_id("<|end_of_text|>").unwrap(), tok.token_id("<|eot|>").unwrap()]);
        assert_eq!(ids.eom, tok.token_id("<|eom|>"));
        assert_eq!(ids.bos, "<|begin_of_text|>");
    }

    #[test]
    fn the_forced_close_is_the_tokens_the_model_writes() {
        let Some(dir) = folder() else { return };
        let tok = Tok::load(&dir.join("tokenizer.json")).unwrap();
        let ids = Ids::load(&dir, &tok).unwrap();
        let b = think_budget(&tok, &ids, 100, "low").unwrap();
        assert_eq!(tok.decode(&b.forced), EARLY_STOP);
        assert_eq!(Some(b.close), ids.eom);
        // ... <|eom|> <|start|> assistant: what the template writes between two messages of a turn
        let tail = tok.encode("<|eom|><|start|>assistant").unwrap();
        assert!(b.forced.ends_with(&tail), "{:?}", b.forced);
        assert!(think_budget(&tok, &ids, 0, "low").is_none());
    }

    #[test]
    fn efforts_of_the_api() {
        assert_eq!(
            ["off", "low", "medium", "high", "xhigh", "max"].map(effort_of),
            ["low", "low", "medium", "high", "xhigh", "xhigh"]
        );
    }
}
