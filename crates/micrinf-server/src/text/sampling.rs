//! Sampling defaults per mode and explicit overrides. Based on the Qwen4 model card ("Best Practices"), except the
//! thinking temperature: 0.6 instead of 1.0, which gave clearly more accurate Korean answers with this quantized model
//! (fewer invented facts and foreign words) at the same English multiple-choice accuracy; and the thinking-off
//! presence penalty: 0 instead of 1.5, which in long Korean answers pushed the model off common particles and endings
//! into foreign words and repetition loops.
//!
//! | mode | effort | temperature | top_p | top_k | presence_penalty |
//! |---|---|---|---|---|---|
//! | thinking | max, xhigh, high, low | 0.6 | 0.95 | 20 | 0 |
//! | non-thinking | off | 0.7 | 0.8 | 20 | 0 |
//!
//! A value set explicitly (command line, chat command, request field) overrides the mode default; the others follow
//! the effort of each request / turn. So does the thinking budget ([`THINK_BUDGETS`]: low 2048, high 16384, xhigh
//! 32768 reasoning tokens).
use serde_json::Value;

/// Resolved sampling parameters (the seed is chosen per request).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off
    pub top_k: u32,
    /// 0 = off, at most [`MAX_PRESENCE_PENALTY`]
    pub presence_penalty: f32,
}

pub const THINKING: Params = Params { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 0.0 };
pub const NON_THINKING: Params = Params { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 0.0 };
/// Raw text completions (`/v1/completions`, code completion / fill-in-the-middle): no thinking, a low temperature,
/// no presence penalty (code repeats tokens on purpose).
pub const COMPLETION: Params = Params { temperature: 0.2, top_p: 0.95, top_k: 20, presence_penalty: 0.0 };
pub const MAX_PRESENCE_PENALTY: f32 = 2.0;
/// Script-switch penalty of chat requests (`--script-penalty`; raw completions: 0): subtracted from the logit of
/// Latin-initial tokens after Korean text (micrinf-engine engine/script.rs). 2 cut the English words the model
/// inserts into Korean answers ("멸치·again 다시마") without changing the English terms it means to write.
pub const SCRIPT_PENALTY: f32 = 2.0;
pub const MAX_SCRIPT_PENALTY: f32 = 10.0;
/// Foreign-script penalty F of chat requests in the global mode (`--foreign-penalty`; engine/script.rs): subtracted
/// from the logit of tokens that switch into a script the request does not contain (0 = off).
pub const FOREIGN_PENALTY: f32 = 4.0;
/// The share of F a script of the request's own text keeps: a request that quotes a word in Han or Cyrillic does not
/// ask for whole sentences in it, and an answer that should be in it overcomes this much.
pub const FOREIGN_ALLOWED_SHARE: f32 = 0.25;
/// Repetition guard of chat requests (`--dry-multiplier` etc.; raw completions: off): the DRY penalty with
/// llama.cpp / koboldcpp's usual values (multiplier 0.8, base 1.75, allowed length 2) and the loop stop after 8
/// repeats (micrinf-engine engine/repeat.rs). Against the loops the model falls into in ~1-2 % of answers.
pub const REPEAT: micrinf_engine::backend::Repeat =
    micrinf_engine::backend::Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };

pub const MAX_DRY_ALLOWED_LENGTH: u32 = 64;
pub const MAX_LOOP_STOP: u32 = 100;

/// Thinking budget per effort (`--think-budget`): reasoning tokens after which the server ends the reasoning with
/// Qwen's early-stop text and lets the model answer (`crate::scheduler::ThinkBudget`); 0 = unlimited. Against reasoning
/// that loops for paragraphs (the repetition guard only catches short patterns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkBudgets {
    pub low: u32,
    pub medium: u32,
    pub high: u32,
    pub xhigh: u32,
}

pub const THINK_BUDGETS: ThinkBudgets = ThinkBudgets { low: 2048, medium: 8192, high: 16384, xhigh: 32768 };
/// Tokens a thinking budget leaves for the answer within max_tokens ([`think_budget`]).
pub const ANSWER_ROOM: u32 = 256;
/// Smallest budget when max_tokens is short.
pub const MIN_THINK_BUDGET: u32 = 128;

impl Default for ThinkBudgets {
    fn default() -> Self {
        THINK_BUDGETS
    }
}

impl ThinkBudgets {
    /// The budget of an effort (0: unlimited, `max`; `off` has no reasoning).
    pub fn of(&self, effort: &str) -> u32 {
        match effort {
            "low" => self.low,
            "medium" => self.medium,
            "high" => self.high,
            "xhigh" => self.xhigh,
            _ => 0,
        }
    }

    /// `low=2048,medium=8192,high=16384,xhigh=32768`: the efforts given (API name max accepted) replace these values;
    /// a bare number sets every effort.
    pub fn parse_over(mut self, s: &str) -> Result<ThinkBudgets, String> {
        let num = |v: &str| v.trim().parse::<u32>().map_err(|_| format!("expected a token count, got {v:?}"));
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((effort, n)) = part.split_once('=') else {
                let n = num(part)?;
                self = ThinkBudgets { low: n, medium: n, high: n, xhigh: n };
                continue;
            };
            let n = num(n)?;
            match crate::api::server::parse_effort(effort) {
                Some("low") => self.low = n,
                Some("medium") => self.medium = n,
                Some("high") => self.high = n,
                Some("xhigh") => self.xhigh = n,
                Some("max") => return Err("max has no thinking budget (use xhigh=N)".into()),
                _ => return Err(format!("expected low, medium, high or xhigh before '=', got {effort:?}")),
            }
        }
        Ok(self)
    }
}

impl ThinkBudgets {
    /// An effort choice with its thinking budget: `off`, `low (2K)`, `high (16K)`, `xhigh (32K)`, `max (∞)`.
    pub fn label(&self, effort: &str) -> String {
        match (effort, self.of(effort)) {
            ("off", _) => "off".into(),
            (e, 0) => format!("{e} (∞)"),
            (e, n) if n % 1024 == 0 => format!("{e} ({}K)", n / 1024),
            (e, n) => format!("{e} ({n})"),
        }
    }
}

impl std::fmt::Display for ThinkBudgets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "low={},medium={},high={},xhigh={}", self.low, self.medium, self.high, self.xhigh)
    }
}

/// The thinking budget of a request: its own value (`requested`, [`requested_think_budget`]), else its effort's
/// (`default`); 0 = unlimited (None). The answer keeps room: when max_new < budget + [`ANSWER_ROOM`] the budget is
/// max_new - [`ANSWER_ROOM`], at least [`MIN_THINK_BUDGET`] (never above the budget asked for; None when it does not
/// end before max_new).
pub fn think_budget(default: u32, requested: Option<u32>, max_new: u32) -> Option<u32> {
    let b = requested.unwrap_or(default);
    if b == 0 {
        return None;
    }
    let b = if max_new < b.saturating_add(ANSWER_ROOM) {
        max_new.saturating_sub(ANSWER_ROOM).max(MIN_THINK_BUDGET).min(b)
    } else {
        b
    };
    (b < max_new).then_some(b)
}

/// The thinking budget a request asks for: Anthropic `thinking.budget_tokens`, else `thinking_budget` or
/// `chat_template_kwargs.thinking_budget` (OpenAI-style requests); 0 or negative = unlimited (Some(0)). None: not set.
pub fn requested_think_budget(v: &Value) -> Result<Option<u32>, String> {
    let (key, x) = match (
        v.get("thinking").and_then(|t| t.get("budget_tokens")),
        v.get("thinking_budget"),
        v.get("chat_template_kwargs").and_then(|k| k.get("thinking_budget")),
    ) {
        (Some(x), _, _) => ("thinking.budget_tokens", x),
        (None, Some(x), _) => ("thinking_budget", x),
        (None, None, Some(x)) => ("chat_template_kwargs.thinking_budget", x),
        (None, None, None) => return Ok(None),
    };
    match x {
        Value::Null => Ok(None),
        x => match x.as_i64() {
            Some(n) => Ok(Some(n.clamp(0, u32::MAX as i64) as u32)),
            None => Err(format!("{key}: must be an integer, got {x}")),
        },
    }
}

/// Checks the repetition guard values: multiplier 0..=5, base 1..=4, allowed length 1..=[`MAX_DRY_ALLOWED_LENGTH`],
/// loop stop 0 (off) or 2..=[`MAX_LOOP_STOP`] (1 would end any response at once).
pub fn check_repeat(r: micrinf_engine::backend::Repeat) -> Result<micrinf_engine::backend::Repeat, String> {
    let ok = |x: f32, lo: f32, hi: f32| x.is_finite() && (lo..=hi).contains(&x);
    if !ok(r.multiplier, 0.0, 5.0) {
        Err(format!("dry_multiplier: must be between 0 and 5, got {}", r.multiplier))
    } else if !ok(r.base, 1.0, 4.0) {
        Err(format!("dry_base: must be between 1 and 4, got {}", r.base))
    } else if !(1..=MAX_DRY_ALLOWED_LENGTH).contains(&r.allowed_len) {
        Err(format!("dry_allowed_length: must be between 1 and {MAX_DRY_ALLOWED_LENGTH}, got {}", r.allowed_len))
    } else if r.loop_stop == 1 || r.loop_stop > MAX_LOOP_STOP {
        Err(format!("loop_stop: must be 0 (off) or between 2 and {MAX_LOOP_STOP}, got {}", r.loop_stop))
    } else {
        Ok(r)
    }
}

/// Mode defaults for a template effort (`off` = non-thinking).
pub fn mode_defaults(effort: &str) -> Params {
    if effort == "off" {
        NON_THINKING
    } else {
        THINKING
    }
}

/// Explicitly set values (None = the mode default).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Overrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
}

impl Overrides {
    pub fn resolve(&self, effort: &str) -> Params {
        self.resolve_with(mode_defaults(effort))
    }

    /// The set values over the defaults `d`.
    pub fn resolve_with(&self, d: Params) -> Params {
        Params {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            presence_penalty: self.presence_penalty.unwrap_or(d.presence_penalty),
        }
    }

    /// `self` with the values set in `o` replacing its own.
    pub fn or(&self, o: &Overrides) -> Overrides {
        Overrides {
            temperature: o.temperature.or(self.temperature),
            top_p: o.top_p.or(self.top_p),
            top_k: o.top_k.or(self.top_k),
            presence_penalty: o.presence_penalty.or(self.presence_penalty),
        }
    }
}

/// Checks a presence penalty value (0..=2; negative values, which OpenAI allows, are not supported).
pub fn check_presence_penalty(p: f32) -> Result<f32, String> {
    if p.is_finite() && (0.0..=MAX_PRESENCE_PENALTY).contains(&p) {
        Ok(p)
    } else {
        Err(format!("presence_penalty: must be between 0 and {MAX_PRESENCE_PENALTY}, got {p}"))
    }
}

/// A system message the server inserted (`template::add_system_hint`): its content is one of the hints.
fn is_hint(m: &serde_json::Value) -> bool {
    use crate::text::qwen4::{GLOBAL_HINTS, SYSTEM_HINTS};
    m.get("role").and_then(|r| r.as_str()) == Some("system")
        && m.get("content")
            .and_then(|c| c.as_str())
            .is_some_and(|c| SYSTEM_HINTS.iter().chain(&GLOBAL_HINTS).any(|h| *h == c))
}

/// The foreign-script penalty of a chat request: `penalty` F, the scripts of the text of its system, user and tool
/// messages allowed: they get [`FOREIGN_ALLOWED_SHARE`] of F (the assistant's earlier answers do not count: a slip
/// there would allow the next; neither do the system hints the server added, which name Korean and Hanja); off for a
/// request with images (a photo of a sign or a page may ask for any script).
pub fn foreign_of(
    penalty: f32,
    messages: &[serde_json::Value],
    images: bool,
) -> micrinf_engine_common::script::Foreign {
    use micrinf_engine_common::script::Foreign;
    if penalty == 0.0 || images {
        return Foreign::OFF;
    }
    fn text(v: &serde_json::Value, allow: &mut u32) {
        match v {
            serde_json::Value::String(s) => *allow |= Foreign::groups_of(s),
            serde_json::Value::Array(a) => a.iter().for_each(|x| text(x, allow)),
            serde_json::Value::Object(o) => o.values().for_each(|x| text(x, allow)),
            _ => {}
        }
    }
    let mut allow = 0;
    for m in messages {
        if m.get("role").and_then(|r| r.as_str()) != Some("assistant") && !is_hint(m) {
            if let Some(c) = m.get("content") {
                text(c, &mut allow);
                let mut words = String::new();
                gather(c, &mut words);
                allow |= named_groups(&words);
            }
        }
    }
    fn gather(v: &serde_json::Value, out: &mut String) {
        match v {
            serde_json::Value::String(s) => {
                out.push_str(&s.to_lowercase());
                out.push('\n');
            }
            serde_json::Value::Array(a) => a.iter().for_each(|x| gather(x, out)),
            serde_json::Value::Object(o) => o.values().for_each(|x| gather(x, out)),
            _ => {}
        }
    }
    Foreign { penalty, weak: penalty * FOREIGN_ALLOWED_SHARE, allow }
}

/// Names of languages (lower case; English, Korean, Japanese and Chinese spellings) and the script group they are
/// written in: "Translate this into Japanese" asks for kana in a request without any.
const LANGUAGE_NAMES: &[(&str, micrinf_engine_common::script::Group)] = {
    use micrinf_engine_common::script::Group::*;
    &[
        ("korean", Hangul),
        ("한국어", Hangul),
        ("한국말", Hangul),
        ("한글", Hangul),
        ("韓国語", Hangul),
        ("韩语", Hangul),
        ("韩文", Hangul),
        ("japanese", Cjk),
        ("일본어", Cjk),
        ("일어", Cjk),
        ("chinese", Cjk),
        ("mandarin", Cjk),
        ("cantonese", Cjk),
        ("중국어", Cjk),
        ("한자", Cjk),
        ("hanja", Cjk),
        ("kanji", Cjk),
        ("kana", Cjk),
        ("hiragana", Cjk),
        ("katakana", Cjk),
        ("히라가나", Cjk),
        ("가타카나", Cjk),
        ("russian", Cyrillic),
        ("ukrainian", Cyrillic),
        ("bulgarian", Cyrillic),
        ("serbian", Cyrillic),
        ("cyrillic", Cyrillic),
        ("mongolian", Cyrillic),
        ("러시아어", Cyrillic),
        ("우크라이나어", Cyrillic),
        ("ロシア語", Cyrillic),
        ("俄语", Cyrillic),
        ("arabic", Arabic),
        ("persian", Arabic),
        ("farsi", Arabic),
        ("urdu", Arabic),
        ("아랍어", Arabic),
        ("페르시아어", Arabic),
        ("アラビア語", Arabic),
        ("阿拉伯语", Arabic),
        ("greek", Greek),
        ("그리스어", Greek),
        ("ギリシャ語", Greek),
        ("希腊语", Greek),
        ("hebrew", Hebrew),
        ("히브리어", Hebrew),
        ("ヘブライ語", Hebrew),
        ("希伯来语", Hebrew),
        ("thai", Thai),
        ("태국어", Thai),
        ("タイ語", Thai),
        ("泰语", Thai),
        ("hindi", Devanagari),
        ("sanskrit", Devanagari),
        ("nepali", Devanagari),
        ("marathi", Devanagari),
        ("힌디어", Devanagari),
        ("ヒンディー語", Devanagari),
        ("印地语", Devanagari),
    ]
};

/// Words that may follow a Korean language name ("일본어로", "한자를", "한국어와"): particles of one or two syllables.
const KOREAN_PARTICLES: &[&str] =
    &["으로는", "으로", "로는", "로", "를", "을", "는", "은", "가", "이", "와", "과", "의", "도", "만", "에서", "에"];

fn hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}')
}

/// A name in Hangul stands as a word of its own: no syllable before it ("독일어" is not "일어"), and after it no
/// syllable but a particle that ends the word ("한자로", not "한자리" or "일어났다").
fn korean_word(before: Option<char>, after: &str) -> bool {
    if before.is_some_and(hangul) {
        return false;
    }
    !after.chars().next().is_some_and(hangul)
        || KOREAN_PARTICLES
            .iter()
            .any(|p| after.strip_prefix(p).is_some_and(|rest| !rest.chars().next().is_some_and(hangul)))
}

/// The groups of the languages `text` (lower case) names; a name in Latin letters counts as a whole word only ("thai",
/// not "thailand"), a name in Hangul with the rule of [`korean_word`].
fn named_groups(text: &str) -> u32 {
    let mut groups = 0;
    for &(name, g) in LANGUAGE_NAMES {
        let ascii = name.is_ascii();
        let korean = name.chars().any(hangul);
        let mut from = 0;
        while let Some(i) = text[from..].find(name) {
            let (a, b) = (from + i, from + i + name.len());
            let (before, after) = (text[..a].chars().next_back(), &text[b..]);
            let letter = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphabetic());
            let whole = if ascii {
                !letter(before) && !letter(after.chars().next())
            } else {
                !korean || korean_word(before, after)
            };
            if whole {
                groups |= 1 << g as u32;
                break;
            }
            from = b;
        }
    }
    groups
}

/// Checks a script-switch or foreign-script penalty value (0..=10); `name` is the field or flag in the error text.
pub fn check_script_penalty(name: &str, b: f32) -> Result<f32, String> {
    if b.is_finite() && (0.0..=MAX_SCRIPT_PENALTY).contains(&b) {
        Ok(b)
    } else {
        Err(format!("{name}: must be between 0 and {MAX_SCRIPT_PENALTY}, got {b}"))
    }
}

/// OpenAI penalty fields of a request: `presence_penalty` (checked, 0..=2), and the fields only accepted at their
/// neutral value (`frequency_penalty` 0, `repetition_penalty` 1, `min_p` 0). Returns the presence penalty (None: not
/// in the request) and a note for every other field that was set to a non-neutral value and is ignored.
pub fn openai_penalties(v: &Value) -> Result<(Option<f32>, Vec<String>), String> {
    let presence = match v.get("presence_penalty") {
        None | Some(Value::Null) => None,
        Some(x) => {
            let p = x.as_f64().ok_or_else(|| "presence_penalty: must be a number".to_string())? as f32;
            Some(check_presence_penalty(p)?)
        }
    };
    let mut ignored = Vec::new();
    for (k, neutral) in [("frequency_penalty", 0.0), ("repetition_penalty", 1.0), ("min_p", 0.0)] {
        if let Some(x) = v.get(k).and_then(|x| x.as_f64()) {
            if x != neutral {
                ignored.push(format!("{k}={x} ignored (not supported; only {neutral})"));
            }
        }
    }
    Ok((presence, ignored))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn foreign_allows_the_scripts_of_the_request() {
        use micrinf_engine_common::script::{Foreign, Group};
        let bit = |g: Group| 1u32 << g as u32;
        let msgs = vec![
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": [{"type": "text", "text": "學校를 한국어로 설명해"}]}),
            json!({"role": "assistant", "content": "Это ответ"}),
        ];
        let f = foreign_of(4.0, &msgs, false);
        assert_eq!((f.penalty, f.weak), (4.0, 1.0));
        assert_eq!(f.allow, bit(Group::Latin) | bit(Group::Hangul) | bit(Group::Cjk), "not the assistant's Cyrillic");
        assert_eq!(foreign_of(4.0, &msgs, true), Foreign::OFF, "images: everything allowed");
        assert_eq!(foreign_of(0.0, &msgs, false), Foreign::OFF);
        let ask = |t: &str| foreign_of(4.0, &[json!({"role": "user", "content": t})], false).allow;
        assert_eq!(
            ask("Translate 'good morning' into Korean and Japanese."),
            bit(Group::Latin) | bit(Group::Hangul) | bit(Group::Cjk)
        );
        assert_ne!(ask("이 문장을 러시아어로 옮겨 줘") & bit(Group::Cyrillic), 0);
        assert_eq!(ask("Thailand travel tips") & bit(Group::Thai), 0, "a whole word only");
        assert_eq!(ask("What is a Greekish salad?") & bit(Group::Greek), 0);
        for t in ["무슨 일이 일어났는지 설명해 줘", "독일어로 번역해", "한자리 수의 합", "일어나서 한자리를 찾아"]
        {
            assert_eq!(ask(t) & bit(Group::Cjk), 0, "{t}");
        }
        for t in ["일본어로 번역해", "한자로 써 줘", "일어로 번역해", "중국어를 알려줘", "한자, 한글"]
        {
            assert_ne!(ask(t) & bit(Group::Cjk), 0, "{t}");
        }
        // the hints the server inserts name Korean and Hanja, but are not the request's
        let hinted = vec![
            json!({"role": "system", "content": crate::text::qwen4::SYSTEM_HINTS[1]}),
            json!({"role": "user", "content": "hello"}),
        ];
        assert_eq!(foreign_of(4.0, &hinted, false).allow, bit(Group::Latin));
        let mut conv =
            vec![json!({"role": "assistant", "content": "안녕하세요"}), json!({"role": "user", "content": "hi"})];
        crate::text::template::add_system_hint(&mut conv, &crate::text::qwen4::SYSTEM_HINTS);
        assert_eq!(conv.len(), 4);
        assert_eq!(foreign_of(4.0, &conv, false).allow, bit(Group::Latin), "the hint added for the assistant's Hangul");
    }

    #[test]
    fn defaults_follow_effort_unless_set() {
        let o = Overrides::default();
        assert_eq!(o.resolve("high"), THINKING);
        assert_eq!(o.resolve("xhigh"), THINKING);
        assert_eq!(o.resolve("low"), THINKING);
        assert_eq!(o.resolve("off"), NON_THINKING);
        let o = Overrides { temperature: Some(0.3), ..Default::default() };
        let p = o.resolve("off");
        assert_eq!((p.temperature, p.top_p, p.top_k, p.presence_penalty), (0.3, 0.8, 20, 0.0));
        let both = o.or(&Overrides { presence_penalty: Some(0.0), temperature: Some(0.9), ..Default::default() });
        assert_eq!((both.temperature, both.presence_penalty), (Some(0.9), Some(0.0)));
    }

    #[test]
    fn openai_fields() {
        assert_eq!(openai_penalties(&json!({})).unwrap(), (None, vec![]));
        assert_eq!(
            openai_penalties(&json!({"presence_penalty": 1.5, "frequency_penalty": 0, "min_p": 0.0})).unwrap(),
            (Some(1.5), vec![])
        );
        assert!(openai_penalties(&json!({"presence_penalty": -0.5})).is_err());
        assert!(openai_penalties(&json!({"presence_penalty": 2.5})).is_err());
        let (_, ig) =
            openai_penalties(&json!({"frequency_penalty": 0.5, "repetition_penalty": 1.1, "min_p": 0.05})).unwrap();
        assert_eq!(ig.len(), 3);
        assert_eq!(openai_penalties(&json!({"repetition_penalty": 1.0})).unwrap(), (None, vec![]));
    }

    #[test]
    fn think_budget_resolution() {
        let b = THINK_BUDGETS;
        // effort defaults; off has no reasoning
        assert_eq!(think_budget(b.of("low"), None, 32768), Some(2048));
        assert_eq!(think_budget(b.of("xhigh"), None, 64000), Some(32768));
        assert_eq!(think_budget(b.of("off"), None, 32768), None);
        // a request's value wins; 0 = unlimited
        assert_eq!(think_budget(b.of("low"), Some(5000), 32768), Some(5000));
        assert_eq!(think_budget(b.of("high"), Some(0), 32768), None);
        // room for the answer within max_tokens
        assert_eq!(think_budget(b.of("high"), None, 16384), Some(16128));
        assert_eq!(think_budget(b.of("low"), None, 1000), Some(744));
        assert_eq!(think_budget(b.of("low"), None, 300), Some(128));
        assert_eq!(think_budget(b.of("low"), None, 100), None);
        // a budget below MIN_THINK_BUDGET is kept, never raised (nor dropped to unlimited)
        assert_eq!(think_budget(b.of("low"), Some(50), 200), Some(50));
        assert_eq!(think_budget(b.of("low"), Some(50), 100), Some(50));
        assert_eq!(think_budget(b.of("low"), Some(50), 50), None);
        // request fields
        let r = |v: Value| requested_think_budget(&v);
        assert_eq!(r(json!({"thinking": {"type": "enabled", "budget_tokens": 4096}})), Ok(Some(4096)));
        assert_eq!(r(json!({"thinking_budget": 512})), Ok(Some(512)));
        assert_eq!(r(json!({"chat_template_kwargs": {"thinking_budget": -1}})), Ok(Some(0)));
        assert_eq!(r(json!({"thinking": {"type": "adaptive"}})), Ok(None));
        assert!(r(json!({"thinking_budget": "lots"})).is_err());
        // --think-budget
        assert_eq!(
            b.parse_over("low=4096,xhigh=0").unwrap(),
            ThinkBudgets { low: 4096, medium: 8192, high: 16384, xhigh: 0 }
        );
        assert!(b.parse_over("max=4096").is_err());
        assert_eq!(b.of("max"), 0);
        let labels: Vec<String> = ["off", "low", "medium", "high", "xhigh", "max"].iter().map(|e| b.label(e)).collect();
        assert_eq!(labels, ["off", "low (2K)", "medium (8K)", "high (16K)", "xhigh (32K)", "max (∞)"]);
        assert_eq!(b.parse_over("0").unwrap().of("high"), 0);
        assert_eq!(
            THINK_BUDGETS.parse_over(&ThinkBudgets { low: 1, medium: 4, high: 2, xhigh: 3 }.to_string()).unwrap().xhigh,
            3
        );
        assert!(b.parse_over("off=10").is_err() && b.parse_over("low=x").is_err());
    }
}
