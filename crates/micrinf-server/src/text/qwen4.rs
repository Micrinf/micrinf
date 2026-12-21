//! Qwen4's text: what its chat format and tokenizer say that no other model's does. The markers of the reasoning and
//! of the messages, the end tokens, the system hints, the thinking budget's early-stop text, the thinking signature.
//! Its output parser is `crate::text::qwen4_parser`. The server reaches all of it through `crate::text::dialect`.
use crate::scheduler::backend::Ban;
use crate::scheduler::ThinkBudget;
use crate::text::tokenizer::Tok;
use serde_json::Value;

/// Ends the reasoning (the prompt opens it with `<think>`).
pub const THINK_END: &str = "</think>";
/// Starts a message; the boundary of the prompt's checkpoints and cache marks.
pub const BOUNDARY: &str = "<|im_start|>";

/// Placeholder signature for thinking blocks (Claude Code sends thinking blocks back with their signature).
pub const SIGNATURE: &str = "qwen4-local";

/// End-of-sequence ids (<|endoftext|>, <|im_end|>): never decoded into output text.
pub const EOS: [u32; 2] = [248044, 248046];

pub fn is_eos(id: u32) -> bool {
    EOS.contains(&id)
}

/// The special tokens a chat response may not contain: every added token (`<|im_start|>`, `<think>`,
/// `<tool_response>`, the FIM, vision and audio tokens, ...) except EOS; `<tool_call>` / `</tool_call>` are allowed
/// when the request declares `tools`; `</think>` is allowed once when the response starts in the reasoning
/// (`in_thinking`), never in the answer.
pub fn chat_ban(tok: &Tok, tools: bool, in_thinking: bool) -> Ban {
    let calls = [tok.token_id("<tool_call>"), tok.token_id("</tool_call>")];
    let think_end = tok.token_id(THINK_END);
    let mut ids: Vec<u32> = tok
        .added_ids()
        .into_iter()
        .filter(|&t| !is_eos(t) && !(tools && calls.contains(&Some(t))) && !(in_thinking && Some(t) == think_end))
        .collect();
    ids.sort_unstable();
    Ban { ids, once: think_end.filter(|_| in_thinking) }
}

/// Qwen's early-stop text: what the model is made to write when its reasoning reaches the budget.
pub const EARLY_STOP: &str =
    "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// The thinking budget of a job whose response starts in the reasoning: `</think>` ends it, the early-stop text is
/// forced when the budget is reached (`crate::scheduler::ThinkBudget`). None: `budget` 0 (unlimited) or a tokenizer
/// without `</think>`.
pub fn think_budget(tok: &Tok, budget: u32, effort: &str) -> Option<ThinkBudget> {
    if budget == 0 {
        return None;
    }
    let close = tok.token_id(THINK_END)?;
    let forced = tok.encode(EARLY_STOP).ok().filter(|f| f.contains(&close))?;
    Some(ThinkBudget { hint: None, budget, close, forced, no_reasoning: Vec::new(), effort: effort.to_string() })
}

/// `</think>` when the response starts in the reasoning (`Job::reasoning_end`: it times the thinking).
pub fn reasoning_end(tok: &Tok, in_thinking: bool) -> Option<u32> {
    in_thinking.then(|| tok.token_id(THINK_END)).flatten()
}

/// The variables the chat template takes for an effort: `off` -> `enable_thinking=false`, `max` -> xhigh (the
/// template knows xhigh, high, low and off; max is xhigh without a thinking budget), `medium` -> high (the template
/// has none: it is ours, with a smaller thinking budget), other efforts as they are.
pub fn template_args(effort: &str) -> Vec<(&'static str, Value)> {
    match effort {
        "off" => vec![("enable_thinking", Value::from(false))],
        "max" => vec![("reasoning_effort", Value::from("xhigh"))],
        "medium" => vec![("reasoning_effort", Value::from("high"))],
        e => vec![("reasoning_effort", Value::from(e))],
    }
}

/// The Anthropic prefill after the generation prompt: the model continues the given assistant text. Returns whether
/// the response is still in the reasoning.
pub fn prefill(prompt: &mut String, in_thinking: bool, reasoning: &str, text: &str) -> bool {
    if in_thinking {
        prompt.push_str(reasoning);
        if !text.is_empty() {
            prompt.push_str(THINK_END);
            prompt.push_str(text);
            return false;
        }
        true
    } else {
        prompt.push_str(text);
        false
    }
}

/// Added to chat requests as two system messages of their own (`--no-system-hint` turns them off), after the
/// request's leading system messages: the output vocabulary has no Hanja/Kanji or kana, so they could only come out as
/// substitutes (loops and glosses like "대례(대례)" after an opening parenthesis), and Korean answers tend to slip
/// English words into sentences. English, so that English conversations are not pulled into Korean; two separate
/// messages, the wording that measured best (one merged paragraph did worse). Only conversations that contain Hangul
/// get them: worded around Korean, they pulled short English questions into Korean answers (five short English
/// prompts, 100 sampled answers: Qwen4-35B-A3B 3.8bit 59 started in Korean, 5.2bit 28, and 0 without the hints).
pub const SYSTEM_HINTS: [&str; 2] = [
    "Chinese characters (Hanja/Kanji) and Japanese kana cannot be output. When answering in Korean, use natural \
     Korean words instead of mixing English words into Korean sentences; proper nouns, code and widely used technical \
     terms may stay in English.",
    "Do not add Hanja glosses in parentheses after Korean words (they cannot be displayed); write the Korean word \
     alone. If the user asks for Hanja, say that Hanja cannot be displayed and explain the meaning of each syllable in \
     Korean instead (e.g., 학: 배울 학).",
];

/// The global mode's hint ([`SYSTEM_HINTS`] without what holds only for the head `a`: the global head outputs
/// Hanja/Kanji and kana): the first message's sentence on English words in Korean answers. Not measured on its own.
pub const GLOBAL_HINTS: [&str; 1] = [
    "When answering in Korean, use natural Korean words instead of mixing English words into Korean sentences; proper \
     nouns, code and widely used technical terms may stay in English.",
];
