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
    /// the speed figures shown (`micrinf_server::scheduler::timing`): the server's, else measured here
    pub timing: Timing,
    /// `timing` came from the server
    pub server_timing: bool,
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
    (n > 0 && secs >= 0.05).then_some(n as f64 / secs)
}

/// `9.3s`, `2m05s`
pub fn fmt_secs(s: f64) -> String {
    micrinf_server::scheduler::timing::fmt_secs(s)
}

/// The persistent line under a finished reply (`micrinf_server::scheduler::timing::done_line`):
/// `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)`.
pub fn done_line(s: &TurnStats) -> String {
    micrinf_server::scheduler::timing::done_line(&s.timing)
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
    /// tokens/s of the current decode phase (thinking or answer)
    pub decode_tps: Option<f64>,
    /// the speed figures so far (measured here: arrival times), the numbers the live line shows
    pub timing: Timing,
    /// (seconds, tokens) at Ctrl+C
    pub interrupted_at: Option<(f64, usize)>,
}

impl LiveTurn {
    pub fn answer_tokens(&self) -> usize {
        self.gen_tokens - self.thinking_tokens
    }
}

/// The live line under the reply being generated: the finished line's fields as they become known
/// (`micrinf_server::scheduler::timing::live_line`), e.g. `1.2s | Prefill …`, `10.5s | Thinking 9.3 s | Prefill 412.8(~500.2)
/// T/s (980 toks/ 2048 cached) | Gen 34.1(~40.8) T/s (318 toks)`; `⏹ interrupted at 4.2s · 120 tok`.
pub fn live_line(l: &LiveTurn) -> String {
    if l.interrupted {
        return interrupted_line(l.interrupted_at);
    }
    micrinf_server::scheduler::timing::live_line(&l.timing, l.elapsed)
}

/// One /stats row: the reply's line, then the cache: `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/
/// 2048 cached) | Gen 34.6(~44.3) T/s (240 toks) | reused 2048 (live)`
pub fn turn_breakdown(s: &TurnStats) -> String {
    format!(
        "{} | reused {} ({}){}",
        done_line(s),
        s.reused,
        s.base,
        if s.end == "length" { " | max tokens" } else { "" }
    )
}

/// The last turn in /stats and the export: its row and the context, `... | reused 20311 (live) | ctx 20891`.
pub fn stats_line(s: &TurnStats) -> String {
    format!("{} | ctx {}", turn_breakdown(s), s.context)
}

/// The conversation's totals (`micrinf_server::scheduler::timing::totals_line`): `12 turns | 3m05s | Thinking 1m10s | Prefill
/// 980.2(~1290.5) T/s (24.1K toks/ 120.0K cached) | Gen 36.0(~45.2) T/s (5.2K toks)`.
pub fn totals_line(turns: &[TurnStats]) -> String {
    let t: Vec<Timing> = turns.iter().map(|x| x.timing.clone()).collect();
    micrinf_server::scheduler::timing::totals_line(&t)
}
