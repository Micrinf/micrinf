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
    pub high: u32,
    pub xhigh: u32,
}

pub const THINK_BUDGETS: ThinkBudgets = ThinkBudgets { low: 2048, high: 16384, xhigh: 32768 };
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
            "high" => self.high,
            "xhigh" => self.xhigh,
            _ => 0,
        }
    }

    /// `low=2048,high=16384,xhigh=32768`: the efforts given (API names medium / max accepted) replace these values;
    /// a bare number sets every effort.
    pub fn parse_over(mut self, s: &str) -> Result<ThinkBudgets, String> {
        let num = |v: &str| v.trim().parse::<u32>().map_err(|_| format!("expected a token count, got {v:?}"));
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((effort, n)) = part.split_once('=') else {
                let n = num(part)?;
                self = ThinkBudgets { low: n, high: n, xhigh: n };
                continue;
            };
            let n = num(n)?;
            match crate::api::server::parse_effort(effort) {
                Some("low") => self.low = n,
                Some("high") => self.high = n,
                Some("xhigh") => self.xhigh = n,
                Some("max") => return Err("max has no thinking budget (use xhigh=N)".into()),
                _ => return Err(format!("expected low, high or xhigh before '=', got {effort:?}")),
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
        write!(f, "low={},high={},xhigh={}", self.low, self.high, self.xhigh)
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

/// Checks a script-switch penalty value (0..=10).
pub fn check_script_penalty(b: f32) -> Result<f32, String> {
    if b.is_finite() && (0.0..=MAX_SCRIPT_PENALTY).contains(&b) {
        Ok(b)
    } else {
        Err(format!("script_penalty: must be between 0 and {MAX_SCRIPT_PENALTY}, got {b}"))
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
        assert_eq!(b.parse_over("low=4096,xhigh=0").unwrap(), ThinkBudgets { low: 4096, high: 16384, xhigh: 0 });
        assert!(b.parse_over("max=4096").is_err());
        assert_eq!(b.of("max"), 0);
        let labels: Vec<String> = ["off", "low", "high", "xhigh", "max"].iter().map(|e| b.label(e)).collect();
        assert_eq!(labels, ["off", "low (2K)", "high (16K)", "xhigh (32K)", "max (∞)"]);
        assert_eq!(b.parse_over("0").unwrap().of("high"), 0);
        assert_eq!(THINK_BUDGETS.parse_over(&ThinkBudgets { low: 1, high: 2, xhigh: 3 }.to_string()).unwrap().xhigh, 3);
        assert!(b.parse_over("off=10").is_err() && b.parse_over("low=x").is_err());
    }
}
