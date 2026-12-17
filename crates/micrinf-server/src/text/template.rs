//! The model's tokenizer/chat_template.jinja rendered with minijinja, byte-identical to the Python reference
//! (the Python reference renderer: plain jinja2.Environment, `{% generation %}` tags stripped, `raise_exception` global).
use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use minijinja::value::Value;
use minijinja::{Environment, Error, ErrorKind};

use crate::text::pyjson;

pub struct ChatTemplate {
    env: Environment<'static>,
}

/// Remove `{% generation %}` / `{% endgeneration %}` (with optional `-` whitespace markers), exactly what
/// `re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", src)` does in the Python reference.
pub fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let tag = &rest[i..];
        let Some(end) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        // inner must match `-?\s*(end)?generation\s*-?`
        let mut inner = &tag[2..end];
        inner = inner.strip_prefix('-').unwrap_or(inner);
        inner = inner.strip_suffix('-').unwrap_or(inner);
        let word = inner.trim_matches(|c: char| c.is_whitespace());
        if word == "generation" || word == "endgeneration" {
            rest = &tag[end + 2..];
        } else {
            out.push_str("{%");
            rest = &tag[2..];
        }
    }
    out.push_str(rest);
    out
}

impl ChatTemplate {
    pub fn load(path: &Path) -> Result<Self> {
        let src = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_source(&src)
    }

    pub fn from_source(src: &str) -> Result<Self> {
        let mut env = Environment::new();
        // jinja2 defaults: trim_blocks / lstrip_blocks off, keep_trailing_newline off (minijinja's defaults too)
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        // jinja2's tojson: sorted keys, ensure_ascii, html-safe escapes, Python float repr
        env.add_filter("tojson", |v: Value| -> Result<Value, Error> {
            Ok(Value::from_safe_string(pyjson::tojson(&v)?))
        });
        // jinja2's trim is str.strip(): Python's whitespace set (includes U+001C..U+001F)
        env.add_filter("trim", |v: Value, chars: Option<String>| -> Result<Value, Error> {
            let s = v.to_string();
            let out = match chars {
                Some(cs) => s.trim_matches(|c: char| cs.contains(c)).to_string(),
                None => s.trim_matches(pyjson::py_isspace).to_string(),
            };
            Ok(if v.is_safe() { Value::from_safe_string(out) } else { Value::from(out) })
        });
        env.add_template_owned("chat_template", strip_generation_tags(src)).context("compiling chat template")?;
        Ok(Self { env })
    }

    /// Render like `render_messages` in the Python reference renderer: effort "off" -> enable_thinking=false, "max" ->
    /// reasoning_effort=xhigh, other efforts -> reasoning_effort=<effort>, None -> template default ("high"). `tools` is only passed when non-empty.
    pub fn render(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let mut ctx: BTreeMap<&str, Value> = BTreeMap::new();
        ctx.insert("messages", Value::from(minijinja::value::Serde(messages)));
        ctx.insert("add_generation_prompt", Value::from(add_generation_prompt));
        if let Some(t) = tools {
            if t.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                ctx.insert("tools", Value::from(minijinja::value::Serde(t)));
            }
        }
        match effort {
            Some("off") => {
                ctx.insert("enable_thinking", Value::from(false));
            }
            // max: xhigh without a thinking budget (the template knows xhigh, high, low and off)
            Some("max") => {
                ctx.insert("reasoning_effort", Value::from("xhigh"));
            }
            Some(e) => {
                ctx.insert("reasoning_effort", Value::from(e));
            }
            None => {}
        }
        let tpl = self.env.get_template("chat_template")?;
        tpl.render(ctx).map_err(|e| anyhow::anyhow!("chat template: {e:#}"))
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

/// Whether a message value (plain or multi-part content) contains Hangul syllables or jamo.
fn has_hangul(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::String(s) => {
            s.chars().any(|c| matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}'))
        }
        serde_json::Value::Array(a) => a.iter().any(has_hangul),
        serde_json::Value::Object(o) => o.iter().any(|(k, v)| k != "role" && has_hangul(v)),
        _ => false,
    }
}

/// Insert `hints` ([`SYSTEM_HINTS`], [`GLOBAL_HINTS`]) into template messages as separate system messages, right after
/// the leading system messages of the request (or at the front), if the conversation contains Hangul; otherwise leave
/// them unchanged.
pub fn add_system_hint(messages: &mut Vec<serde_json::Value>, hints: &[&str]) {
    if hints.is_empty() || !messages.iter().any(has_hangul) {
        return;
    }
    let at = messages.iter().take_while(|m| m.get("role").and_then(|r| r.as_str()) == Some("system")).count();
    for (k, h) in hints.iter().enumerate() {
        messages.insert(at + k, serde_json::json!({"role": "system", "content": h}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_generation_tags() {
        let s = "a{%- generation -%}b{% endgeneration %}c{%- if x -%}d{%- endif -%}{%generation%}";
        assert_eq!(strip_generation_tags(s), "abc{%- if x -%}d{%- endif -%}");
    }

    #[test]
    fn system_hints_follow_the_request_system_messages() {
        use serde_json::json;
        let hint = |k: usize| json!({"role": "system", "content": SYSTEM_HINTS[k]});
        let mut m = vec![json!({"role": "user", "content": "안녕"})];
        add_system_hint(&mut m, &SYSTEM_HINTS);
        assert_eq!(m, vec![hint(0), hint(1), json!({"role": "user", "content": "안녕"})]);
        let sys = json!({"role": "system", "content": "Be brief."});
        let mut m = vec![sys.clone(), json!({"role": "user", "content": [{"type": "text", "text": "안녕"}]})];
        add_system_hint(&mut m, &SYSTEM_HINTS);
        assert_eq!(
            m,
            vec![sys, hint(0), hint(1), json!({"role": "user", "content": [{"type": "text", "text": "안녕"}]})]
        );
        assert!(
            SYSTEM_HINTS.iter().chain(&GLOBAL_HINTS).all(|h| !h.contains("  ")),
            "line continuations must not leave double spaces"
        );
        // the global mode's: the same sentence as in the first, nothing about Hanja / kana
        assert!(SYSTEM_HINTS[0].contains(GLOBAL_HINTS[0]));
        assert!(!GLOBAL_HINTS[0].contains("Hanja") && !GLOBAL_HINTS[0].contains("kana"));
        let mut m = vec![json!({"role": "user", "content": "안녕"})];
        add_system_hint(&mut m, &GLOBAL_HINTS);
        assert_eq!(
            m,
            vec![json!({"role": "system", "content": GLOBAL_HINTS[0]}), json!({"role": "user", "content": "안녕"})]
        );
        let mut m = vec![json!({"role": "user", "content": "안녕"})];
        add_system_hint(&mut m, &[]);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn no_system_hints_without_hangul() {
        use serde_json::json;
        let m0 = vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "hi"})];
        let mut m = m0.clone();
        add_system_hint(&mut m, &SYSTEM_HINTS);
        assert_eq!(m, m0);
    }
}
