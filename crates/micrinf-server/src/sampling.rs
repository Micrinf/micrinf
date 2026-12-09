//! Sampling defaults per mode and explicit overrides. Based on the Qwen4 model card ("Best Practices"), except the
//! thinking temperature: 0.6 instead of 1.0, which gave clearly more accurate Korean answers with this quantized model
//! (fewer invented facts and foreign words) at the same English multiple-choice accuracy; and the thinking-off
//! presence penalty: 0 instead of 1.5, which in long Korean answers pushed the model off common particles and endings
//! into foreign words and repetition loops.
//!
//! | mode | effort | temperature | top_p | top_k | presence_penalty |
//! |---|---|---|---|---|---|
//! | thinking | xhigh, high, low | 0.6 | 0.95 | 20 | 0 |
//! | non-thinking | off | 0.7 | 0.8 | 20 | 0 |
//!
//! A value set explicitly (command line, chat command, request field) overrides the mode default; the others follow
//! the effort of each request / turn.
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
}
