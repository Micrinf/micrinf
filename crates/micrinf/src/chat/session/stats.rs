//! Turn statistics and their status / summary lines.

use super::*;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnStats {
    /// tokens of the rendered prompt
    pub prompt_tokens: usize,
    /// prompt tokens restored from a cached runner state
    pub reused: usize,
    /// prompt tokens actually prefilled (prompt - reused)
    pub sent: usize,
    /// cache base: live | snap | slot:<name> | reset
    pub base: String,
    /// all generated tokens (EOS included) = thinking + answer
    pub gen_tokens: usize,
    /// generated while inside `<think>` (the `</think>` token included)
    pub thinking_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// decode time of the thinking phase (first token -> `</think>`, measured here)
    pub thinking_s: f64,
    /// decode time of the answer phase (`</think>` -> last token, measured here)
    pub answer_s: f64,
    /// tokens in the runner's live state after the turn
    pub context: usize,
    /// eos | length | error
    pub end: String,
    pub wall_s: f64,
}

impl TurnStats {
    pub fn decode_tps(&self) -> f64 {
        self.gen_tokens as f64 / self.decode_s.max(1e-9)
    }
    /// generated after the reasoning (EOS included)
    pub fn answer_tokens(&self) -> usize {
        self.gen_tokens - self.thinking_tokens
    }
    pub fn thinking_tps(&self) -> Option<f64> {
        phase_tps(self.thinking_tokens, self.thinking_s, true)
    }
    pub fn answer_tps(&self) -> Option<f64> {
        phase_tps(self.answer_tokens(), self.answer_s, self.thinking_tokens == 0)
    }
}

/// Tokens/s of one decode phase. The first generated token comes out of the prefill pass, so the phase that
/// contains it (`has_first`) has one token fewer in its decode time. None while there is nothing to measure.
pub fn phase_tps(tokens: usize, secs: f64, has_first: bool) -> Option<f64> {
    let n = if has_first { tokens.saturating_sub(1) } else { tokens };
    (n > 0 && secs >= 0.05).then(|| n as f64 / secs)
}

/// `9.3s`, `2m05s`
pub fn fmt_secs(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.1}s")
    } else {
        let s = s.round() as u64;
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// The persistent line under a finished reply:
/// `✓ 15.5s · thinking 318 tok (9.3s) + answer 96 tok (2.8s) · prefill 0.4s · 34.6 tok/s`.
/// The overall tok/s is the runner's (generated / decode time), as in the status bar and `[stats]`.
pub fn done_line(s: &TurnStats) -> String {
    let mut parts = vec![];
    if s.thinking_tokens > 0 {
        parts.push(format!("thinking {} tok ({})", s.thinking_tokens, fmt_secs(s.thinking_s)));
    }
    if s.answer_tokens() > 0 || s.thinking_tokens == 0 {
        parts.push(format!("answer {} tok ({})", s.answer_tokens(), fmt_secs(s.answer_s)));
    }
    format!(
        "✓ {} · {} · prefill {} · {} tok/s",
        fmt_secs(s.wall_s),
        parts.join(" + "),
        fmt_secs(s.prefill_s),
        fmt_tps(s.gen_tokens, s.decode_s, 1)
    )
}

/// `⏹ interrupted at 4.2s · 120 tok`
pub fn interrupted_line(at: Option<(f64, usize)>) -> String {
    match at {
        Some((secs, n)) => format!("⏹ interrupted at {} · {n} tok", fmt_secs(secs)),
        None => "⏹ interrupted".into(),
    }
}

/// `▸ thinking (318 tok · 9.3s)` stats part: `318 tok · 9.3s`
pub fn thinking_summary(tokens: usize, secs: f64) -> String {
    format!("{tokens} tok · {}", fmt_secs(secs))
}

/// `n / secs` as tokens/s for display ("–" when the time is too small to mean anything).
pub fn fmt_tps(n: usize, secs: f64, decimals: usize) -> String {
    if secs < 1e-3 || n == 0 {
        "–".into()
    } else {
        format!("{:.*}", decimals, n as f64 / secs)
    }
}

/// Live numbers of the running turn, for the status bar and the live line under the reply.
#[derive(Debug, Clone)]
pub struct LiveTurn {
    pub phase: Phase,
    /// the turn is a compaction (summary request)
    pub compacting: bool,
    pub interrupted: bool,
    pub prompt_tokens: usize,
    pub reused: Option<usize>,
    pub sent: Option<usize>,
    pub base: Option<String>,
    pub progress: Option<(usize, usize)>,
    pub gen_tokens: usize,
    pub thinking_tokens: usize,
    /// seconds since the prompt was submitted
    pub elapsed: f64,
    /// seconds since the prefill started (until the first token: prefill time so far)
    pub prefill_elapsed: Option<f64>,
    /// thinking decode time so far (frozen once the answer starts)
    pub thinking_s: f64,
    /// answer decode time so far
    pub answer_s: f64,
    /// tokens/s of the current decode phase (thinking or answer), the number the live line shows
    pub decode_tps: Option<f64>,
    /// (seconds, tokens) at Ctrl+C
    pub interrupted_at: Option<(f64, usize)>,
}

impl LiveTurn {
    pub fn answer_tokens(&self) -> usize {
        self.gen_tokens - self.thinking_tokens
    }
}

/// The live line under the reply being generated:
/// `⏳ reading prompt · 1.2s · 840/2048 tok`, `💭 thinking · 9.3s · 318 tok · 34.1 tok/s`,
/// `✍ answering · 2.8s · 96 tok · 35.2 tok/s`, `⏹ interrupted at 4.2s · 120 tok`.
pub fn live_line(l: &LiveTurn) -> String {
    let tps = |t: Option<f64>| t.map(|t| format!(" · {t:.1} tok/s")).unwrap_or_default();
    if l.interrupted {
        return interrupted_line(l.interrupted_at);
    }
    match l.phase {
        Phase::Queued => format!("⏳ waiting for the model · {}", fmt_secs(l.elapsed)),
        Phase::Prefill => {
            let t = fmt_secs(l.prefill_elapsed.unwrap_or(0.0));
            match l.progress {
                Some((d, n)) => format!("⏳ reading prompt · {t} · {d}/{} tok", n.max(l.sent.unwrap_or(0))),
                None => format!("⏳ reading prompt · {t}"),
            }
        }
        Phase::Thinking => {
            format!("💭 thinking · {} · {} tok{}", fmt_secs(l.thinking_s), l.thinking_tokens, tps(l.decode_tps))
        }
        Phase::Answering => {
            format!("✍ answering · {} · {} tok{}", fmt_secs(l.answer_s), l.answer_tokens(), tps(l.decode_tps))
        }
    }
}

/// One /stats row: `thinking 318 tok 9.3s (34.1 tok/s) · answer 96 tok 2.8s (35.2 tok/s) · prefill 169 tok 0.41s ·
/// 15.5s total · reused 20311 (live)`
pub fn turn_breakdown(s: &TurnStats) -> String {
    let tps = |t: Option<f64>| t.map(|t| format!("{t:.1}")).unwrap_or_else(|| "–".into());
    format!(
        "thinking {} tok {} ({} tok/s) · answer {} tok {} ({} tok/s) · prefill {} tok {:.2}s · {} total · reused {} ({}){}",
        s.thinking_tokens,
        fmt_secs(s.thinking_s),
        tps(s.thinking_tps()),
        s.answer_tokens(),
        fmt_secs(s.answer_s),
        tps(s.answer_tps()),
        s.sent,
        s.prefill_s,
        fmt_secs(s.wall_s),
        s.reused,
        s.base,
        if s.end == "length" { " · max tokens" } else { "" }
    )
}

/// `412 tok · prefill 169 tok 0.41s (412 tok/s) · decode 29.0 tok/s · reused 20311 (live) · ctx 20891`
pub fn stats_line(s: &TurnStats) -> String {
    format!(
        "{} tok{} · prefill {} tok {:.2}s ({} tok/s) · decode {:.2}s ({} tok/s) · reused {} ({}) · ctx {}",
        s.gen_tokens,
        if s.thinking_tokens > 0 { format!(" ({} thinking)", s.thinking_tokens) } else { String::new() },
        s.sent,
        s.prefill_s,
        fmt_tps(s.sent, s.prefill_s, 0),
        s.decode_s,
        fmt_tps(s.gen_tokens, s.decode_s, 1),
        s.reused,
        s.base,
        s.context
    )
}
