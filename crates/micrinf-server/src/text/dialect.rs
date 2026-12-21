//! The one place where the server learns how a model's text works. A model family has a dialect: its end tokens, the
//! markers of its reasoning and messages, its output parser, the arguments its chat template takes for an effort, its
//! thinking signature, its sampling defaults and system hints. Everything else (the APIs, the queue, the prompt cache,
//! the tool-call and block builders) is shared and asks the dialect.
//!
//! What a dialect is made of: `qwen4` (Qwen4-35B-A3B) and its parser `qwen4_parser`; `muse` (Muse Glimmer) and
//! `muse_parser`. A new model family adds its two files and an arm to each function below.
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use micrinf_models::Family;
use serde_json::Value;

use crate::scheduler::backend::Ban;
use crate::scheduler::ThinkBudget;
use crate::text::answer_guard::AnswerGuard;
use crate::text::muse;
use crate::text::muse_parser::{self, Start};
use crate::text::parser::ParseEvent;
use crate::text::qwen4;
use crate::text::qwen4_parser::OutputParser;
use crate::text::sampling::Params;
use crate::text::template::ChatTemplate;
use crate::text::think_hint::Source;
use crate::text::tokenizer::Tok;

/// How a picture sits in a prompt. The chat template writes one `pad` for an image part; the request replaces it by
/// the picture's keys (`crate::vision::prompt`), one for each row the image gives, and `wrap` (the tokens before and
/// after them, for a model whose template does not write them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokens {
    pub pad: u32,
    pub wrap: Option<(u32, u32)>,
}

/// The parser of one reply's text, fed with the decoded pieces as they come.
pub trait ReplyParser: Send {
    fn push(&mut self, s: &str) -> Vec<ParseEvent>;
    /// The end of the generation: what is held back.
    fn finish(&mut self) -> Vec<ParseEvent>;
    /// A stop sequence matched or the reply is over: nothing more is read.
    fn is_done(&self) -> bool;
    /// Still inside the reasoning.
    fn in_thinking(&self) -> bool;
    /// A reasoning was opened (also when nothing was written in it): the reply has thinking time.
    fn reasoned(&self) -> bool;
}

impl ReplyParser for OutputParser {
    fn push(&mut self, s: &str) -> Vec<ParseEvent> {
        OutputParser::push(self, s)
    }
    fn finish(&mut self) -> Vec<ParseEvent> {
        OutputParser::finish(self)
    }
    fn is_done(&self) -> bool {
        OutputParser::is_done(self)
    }
    fn in_thinking(&self) -> bool {
        OutputParser::in_thinking(self)
    }
    fn reasoned(&self) -> bool {
        OutputParser::reasoned(self)
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Dialect {
    #[default]
    Qwen4,
    Muse(muse::Ids),
}

/// The tokenizer and the chat template of a model folder, the template carrying the folder's dialect.
pub fn load_text(
    family: Family,
    dir: &Path,
    tokenizer_json: &Path,
    chat_template: &Path,
) -> Result<(Arc<Tok>, Arc<ChatTemplate>)> {
    let tok = Tok::load(tokenizer_json)?;
    let dialect = Dialect::of(family, dir, &tok)?;
    let tpl = ChatTemplate::load(chat_template)?.with_dialect(dialect);
    Ok((Arc::new(tok), Arc::new(tpl)))
}

/// The recipient of the first generated message, decoded incrementally independently of token boundaries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recipient {
    pub tok: Source,
}
impl Recipient {
    pub(crate) fn decoder(&self) -> RecipientDecoder {
        RecipientDecoder {
            tok: self.tok.0.clone(),
            decoder: crate::text::tokenizer::IncrementalDecoder::new(),
            buf: String::new(),
            scanned: 0,
        }
    }
}

/// Per-run incremental decoder for [`Recipient`]: decodes only new tokens and searches only the new tail plus overlap.
pub(crate) struct RecipientDecoder {
    tok: Arc<Tok>,
    decoder: crate::text::tokenizer::IncrementalDecoder,
    buf: String,
    scanned: usize,
}

impl RecipientDecoder {
    pub(crate) fn push(&mut self, new: &[u32]) -> Option<bool> {
        for &id in new {
            let delta = self.decoder.push(&self.tok, id);
            if delta.is_empty() {
                continue;
            }
            self.buf.push_str(&delta);
            let mut start = self.scanned.saturating_sub(muse_parser::MSG.len() - 1);
            while !self.buf.is_char_boundary(start) {
                start += 1;
            }
            if let Some(rel) = self.buf[start..].find(muse_parser::MSG) {
                return muse_parser::Parser::starts_reasoning(&self.buf[..start + rel + muse_parser::MSG.len()]);
            }
            self.scanned = self.buf.len();
        }
        None
    }
}

impl Dialect {
    /// The dialect of the model folder `dir` of `family`; `tok` is its tokenizer.
    pub fn of(family: Family, dir: &Path, tok: &Tok) -> Result<Dialect> {
        Ok(match family {
            Family::Qwen4 => Dialect::Qwen4,
            Family::MuseGlimmer => Dialect::Muse(muse::Ids::load(dir, tok)?),
        })
    }

    /// The family this dialect belongs to.
    pub fn family(&self) -> Family {
        match self {
            Dialect::Qwen4 => Family::Qwen4,
            Dialect::Muse(_) => Family::MuseGlimmer,
        }
    }

    /// The globals the model's chat template reads besides the request (Muse: the text it starts with).
    pub fn template_globals(&self) -> Vec<(&'static str, String)> {
        match self {
            Dialect::Qwen4 => vec![],
            Dialect::Muse(ids) => vec![("bos_token", ids.bos.clone())],
        }
    }

    /// An end-of-sequence token: never decoded into the reply.
    pub fn is_eos(&self, id: u32) -> bool {
        match self {
            Dialect::Qwen4 => qwen4::is_eos(id),
            Dialect::Muse(ids) => ids.eos.contains(&id),
        }
    }

    /// The tokens of a picture in the prompt, None when the model folder cannot write one.
    pub fn image_tokens(&self) -> Option<ImageTokens> {
        match self {
            Dialect::Qwen4 => Some(ImageTokens { pad: micrinf_engine_common::model::IMAGE_PAD, wrap: None }),
            Dialect::Muse(ids) => ids.image,
        }
    }

    /// The ids that end a generation.
    pub fn eos(&self) -> Vec<u32> {
        match self {
            Dialect::Qwen4 => qwen4::EOS.to_vec(),
            Dialect::Muse(ids) => ids.eos.clone(),
        }
    }

    /// The token that starts a message: the boundary of the prompt's checkpoints.
    pub fn boundary(&self, tok: &Tok) -> Option<u32> {
        match self {
            Dialect::Qwen4 => tok.token_id(qwen4::BOUNDARY),
            Dialect::Muse(_) => tok.token_id(muse_parser::START),
        }
    }

    /// Whether a message of the request is one message of the prompt after the boundary token: the position of a
    /// client's `cache_control` mark is counted in them. Muse writes an assistant message as several (its reasoning,
    /// its text, each tool call), so its mark is found by rendering the messages up to it (`api::cache_mark::locate`).
    pub fn marks_messages(&self) -> bool {
        match self {
            Dialect::Qwen4 => true,
            Dialect::Muse(_) => false,
        }
    }

    /// The token that ends the reasoning of a response that starts in it (it ends the thinking time).
    pub fn reasoning_end(&self, tok: &Tok, in_thinking: bool) -> Option<u32> {
        match self {
            Dialect::Qwen4 => qwen4::reasoning_end(tok, in_thinking),
            Dialect::Muse(ids) => in_thinking.then_some(ids.eom).flatten(),
        }
    }

    /// The tokens a chat reply may not contain.
    pub fn chat_ban(&self, tok: &Tok, tools: bool, in_thinking: bool) -> Ban {
        match self {
            Dialect::Qwen4 => qwen4::chat_ban(tok, tools, in_thinking),
            // (the structure tokens are what the model writes its messages with)
            Dialect::Muse(_) => Ban::default(),
        }
    }

    /// The parser of a reply. `in_thinking`: the response starts in the reasoning; `prefilled`: the prompt ends in the
    /// assistant's own start of the reply (the Anthropic prefill).
    pub fn parser(
        &self,
        in_thinking: bool,
        prefilled: bool,
        stops: Vec<String>,
        schemas: HashMap<String, Value>,
    ) -> Box<dyn ReplyParser> {
        match self {
            Dialect::Qwen4 => Box::new(OutputParser::new(in_thinking, stops, schemas)),
            Dialect::Muse(_) => {
                let start = match (prefilled, in_thinking) {
                    (false, _) => Start::Fresh,
                    (true, true) => Start::Reasoning,
                    (true, false) => Start::Text,
                };
                Box::new(muse_parser::Parser::new(start, stops, schemas))
            }
        }
    }

    /// The signature of the thinking blocks of the Anthropic API.
    pub fn signature(&self) -> &'static str {
        match self {
            Dialect::Qwen4 => qwen4::SIGNATURE,
            Dialect::Muse(_) => muse::SIGNATURE,
        }
    }

    /// The efforts to choose from, in order (the status field `efforts`): Qwen4 can turn thinking off and have none
    /// of a budget (`max`); Muse always thinks.
    pub fn efforts(&self) -> &'static [&'static str] {
        match self {
            Dialect::Qwen4 => &["off", "low", "medium", "high", "xhigh", "max"],
            Dialect::Muse(_) => &muse::EFFORTS,
        }
    }

    /// An effort as its thinking budget is chosen: Muse always thinks, so `off` is low and `max` (it has none) xhigh.
    pub fn effort<'a>(&self, effort: &'a str) -> &'a str {
        match (self, effort) {
            (Dialect::Muse(_), "off") => "low",
            (Dialect::Muse(_), "max") => "xhigh",
            _ => effort,
        }
    }

    /// The variables the chat template takes for an effort (`off`, `low`, `medium`, `high`, `xhigh`, `max`).
    pub fn template_args(&self, effort: &str) -> Vec<(&'static str, Value)> {
        match self {
            Dialect::Qwen4 => qwen4::template_args(effort),
            Dialect::Muse(_) => muse::template_args(effort),
        }
    }

    /// Whether the response of a prompt with `effort` starts in the reasoning.
    pub fn thinks(&self, effort: &str) -> bool {
        match self {
            Dialect::Qwen4 => effort != "off",
            Dialect::Muse(_) => true,
        }
    }

    /// The text that continues a prompt with the assistant's own start of the reply (the Anthropic prefill): the
    /// prompt gets it, and the reply goes on from there. Returns whether the response is still in the reasoning.
    pub fn prefill(&self, prompt: &mut String, in_thinking: bool, reasoning: &str, text: &str) -> bool {
        match self {
            Dialect::Qwen4 => qwen4::prefill(prompt, in_thinking, reasoning, text),
            Dialect::Muse(_) => muse::prefill(prompt, reasoning, text),
        }
    }

    /// The thinking budget of a job whose response starts in the reasoning; None: unlimited or not possible.
    pub fn think_budget(&self, tok: &Arc<Tok>, budget: u32, effort: &str) -> Option<ThinkBudget> {
        match self {
            Dialect::Qwen4 => qwen4::think_budget(tok, budget, effort),
            Dialect::Muse(ids) => {
                let mut b = muse::think_budget(tok, ids, budget, effort)?;
                b.recipient = Some(Recipient { tok: Source(tok.clone()) });
                Some(b)
            }
        }
    }

    /// The guard against an answer that repeats itself (it continues the answer from the live state); None: the
    /// dialect has none.
    pub(crate) fn answer_guard(&self, tok: Arc<Tok>, thinking: bool) -> Option<Box<AnswerGuard>> {
        match self {
            Dialect::Qwen4 => AnswerGuard::new(tok, thinking),
            Dialect::Muse(_) => None,
        }
    }

    /// The hint that moves a reasoning that repeats itself on; None: the dialect has none.
    pub(crate) fn think_hint(&self, tok: Arc<Tok>) -> Option<Source> {
        match self {
            Dialect::Qwen4 => Some(Source(tok)),
            Dialect::Muse(_) => None,
        }
    }

    /// The system messages added to a chat whose language mode is `global` (all tokens) or not; empty: none.
    pub fn system_hints(&self, global: bool) -> &'static [&'static str] {
        match self {
            Dialect::Qwen4 if global => &qwen4::GLOBAL_HINTS,
            Dialect::Qwen4 => &qwen4::SYSTEM_HINTS,
            Dialect::Muse(_) => &[],
        }
    }

    /// A penalty on a switch of script (`--script-penalty`, `--foreign-penalty`): they are for Qwen4's Korean
    /// vocabulary, so another model's is 0.
    pub fn script_penalty(&self, penalty: f32) -> f32 {
        if matches!(self, Dialect::Qwen4) {
            penalty
        } else {
            0.0
        }
    }

    /// Whether the output can be made to follow a JSON schema (`response_format`).
    pub fn structured_output(&self) -> bool {
        matches!(self, Dialect::Qwen4)
    }

    /// The prompt of a fill-in-the-middle completion; None: the model has none.
    pub fn fim(&self, prefix: &str, suffix: &str) -> Option<String> {
        match self {
            Dialect::Qwen4 => Some(format!("<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>")),
            Dialect::Muse(_) => None,
        }
    }

    /// The repetition guard when the server's options do not say: Qwen4 the DRY penalty and the loop stop, Muse the
    /// loop stop only.
    pub fn repeat(&self) -> crate::scheduler::backend::Repeat {
        match self {
            Dialect::Qwen4 => crate::text::sampling::REPEAT,
            Dialect::Muse(_) => muse::REPEAT,
        }
    }

    /// The sampling defaults of an effort.
    pub fn sampling_defaults(&self, effort: &str) -> Params {
        match self {
            Dialect::Qwen4 => crate::text::sampling::mode_defaults(effort),
            Dialect::Muse(_) => muse::SAMPLING,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_template_arguments() {
        let d = Dialect::Qwen4;
        assert_eq!(d.template_args("off"), vec![("enable_thinking", Value::Bool(false))]);
        assert_eq!(d.template_args("max"), vec![("reasoning_effort", Value::from("xhigh"))]);
        assert_eq!(d.template_args("low"), vec![("reasoning_effort", Value::from("low"))]);
        assert!(d.thinks("high") && !d.thinks("off"));
        assert_eq!(d.efforts(), &["off", "low", "medium", "high", "xhigh", "max"][..]);
        assert_eq!(d.template_args("medium"), vec![("reasoning_effort", Value::from("high"))]);
    }

    fn muse() -> Dialect {
        Dialect::Muse(muse::Ids { eos: vec![7, 9], eom: Some(5), bos: "<b>".into(), image: None })
    }

    /// Qwen4 has the DRY penalty and the loop stop; Muse the loop stop only (the same value).
    #[test]
    fn the_repetition_guard_of_each_dialect() {
        let (q, m) = (Dialect::Qwen4.repeat(), muse().repeat());
        assert_eq!((q.multiplier, q.loop_stop), (0.8, 8));
        assert_eq!((m.multiplier, m.loop_stop), (0.0, 8));
        assert_eq!((m.base, m.allowed_len), (q.base, q.allowed_len));
        assert_eq!(muse().sampling_defaults("high").presence_penalty, 0.0);
    }

    #[test]
    fn muse_always_thinks_and_has_four_efforts() {
        let d = muse();
        for (asked, template) in
            [("off", "low"), ("low", "low"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh")]
        {
            assert_eq!(d.template_args(asked), vec![("reasoning_effort", Value::from(template))], "{asked}");
            assert!(d.thinks(asked));
        }
        assert_eq!(d.efforts(), &["low", "medium", "high", "xhigh"][..]);
        assert_eq!(d.template_args("medium"), vec![("reasoning_effort", Value::from("medium"))]);
        assert_eq!((d.effort("off"), d.effort("max"), d.effort("medium")), ("low", "xhigh", "medium"));
        assert!(d.is_eos(9) && !d.is_eos(5));
        assert_eq!(d.sampling_defaults("off"), d.sampling_defaults("xhigh"));
        assert_eq!((d.sampling_defaults("high").temperature, d.sampling_defaults("high").top_k), (1.0, 64));
        assert!(
            d.system_hints(false).is_empty()
                && d.script_penalty(2.0) == 0.0
                && Dialect::Qwen4.script_penalty(2.0) == 2.0
                && !d.structured_output()
        );
        assert!(d.fim("a", "b").is_none() && !d.marks_messages() && Dialect::Qwen4.marks_messages());
        assert_eq!(d.template_globals(), vec![("bos_token", "<b>".to_string())]);
    }

    #[test]
    fn muse_prefill_writes_the_messages_it_continues() {
        let d = muse();
        let head = "<|start|>assistant";
        let mut p = head.to_string();
        assert!(d.prefill(&mut p, true, "thinking so far", ""));
        assert_eq!(p, "<|start|>assistant to=self<|message|>thinking so far");
        let mut p = head.to_string();
        assert!(!d.prefill(&mut p, true, "t", "answer so"));
        assert_eq!(p, "<|start|>assistant to=self<|message|>t<|eom|><|start|>assistant to=user<|message|>answer so");
        let mut p = head.to_string();
        assert!(!d.prefill(&mut p, true, "", "answer so"));
        assert_eq!(p, "<|start|>assistant to=user<|message|>answer so");
    }
}
