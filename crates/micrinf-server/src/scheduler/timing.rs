//! Speed figures of one generation, measured where the tokens are made: the worker timestamps the backend's events
//! (`crate::scheduler`) as they arrive from the engine thread, which sends a prefill chunk's progress when the chunk is
//! done and every token when it is committed (an MTP / DFlash2 cycle commits its tokens together). Clients show them
//! as one line (`done_line`):
//!
//! `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)`
//!
//! * the first field: request -> last token;
//! * `Thinking`: the first token -> `</think>` (absent without reasoning);
//! * `Prefill avg(~max) T/s (N toks/ C cached)`: N prompt tokens prefilled (C reused from cache), avg = N / prefill
//!   seconds, max = the fastest prefill chunk (its tokens / its seconds);
//! * `Gen avg(~max) T/s (N toks)`: N generated tokens (thinking + answer), avg = N / (first token -> last), max = the
//!   most tokens committed within any 1 s ([`WINDOW`]) of the decode.
//!
//! The server sends them as `usage.micrinf` (OpenAI chat completions, Anthropic messages), `end.timing`
//! (/engine/v1/generate) and `last.timing` (/engine/v1/status); a client without them measures its own with a
//! [`Meter`] fed with its arrival times.
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// The span of the windowed maximum of the generation speed.
pub const WINDOW: Duration = Duration::from_secs(1);

/// Token times kept for the window (far above any decode speed: a bound, not a limit).
const RING: usize = 4096;

/// The shortest measured prefill time that gives a rate, for a meter stamped by the engine (its events carry the
/// engine's own times: a single token's decode step is tens of ms, a real prefill longer still).
pub const MIN_PREFILL_S: f64 = 1e-3;

/// The same for a meter whose events are stamped when a client receives them: a client that gets the start, the chunks
/// and the first token in one poll sees milliseconds between them, which are its own arrival times, not the prefill's
/// (they gave millions of tokens/s). See [`Meter::client_clock`].
pub const MIN_CLIENT_PREFILL_S: f64 = 0.05;

/// Speed figures of one generation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Timing {
    /// prompt tokens prefilled (those reused from a cached state excluded)
    pub prefill_tokens: usize,
    /// prompt tokens reused from a cached state
    pub cached_tokens: usize,
    /// seconds of this request's prefill units (until its first token)
    pub prefill_s: f64,
    /// prefill_tokens / prefill_s (0: nothing prefilled)
    pub prefill_tok_s: f64,
    /// the fastest prefill chunk: its tokens / its seconds
    pub prefill_tok_s_max: f64,
    /// generated tokens (thinking + answer, EOS included)
    pub gen_tokens: usize,
    /// first generated token -> last
    pub decode_s: f64,
    /// gen_tokens / decode_s (0: less than two tokens)
    pub gen_tok_s: f64,
    /// the most tokens committed within one second (gen_tok_s when the decode took less than that)
    pub gen_tok_s_max: f64,
    /// first token -> `</think>` (or the last token while the reasoning did not end); absent without reasoning
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_s: Option<f64>,
    /// request -> last token
    pub duration_s: f64,
}

impl Timing {
    /// The figures of a reply that `reasoned` or not: the meter times the thinking from the first token to the end of
    /// the reasoning, so a reply that has none (a model that may answer at once) must not show its whole time as thinking.
    pub fn reasoned(mut self, reasoned: bool) -> Timing {
        if !reasoned {
            self.thinking_s = None;
        }
        self
    }
}

/// Records one generation's events (see the module doc).
#[derive(Debug, Clone)]
pub struct Meter {
    t0: Instant,
    /// prompt tokens to prefill
    prefill_total: usize,
    /// prompt tokens reused from a cached state
    cached_tokens: usize,
    /// `</think>` when the response starts in the reasoning
    close: Option<u32>,
    /// where the current prefill chunk started (the last chunk's end or the backend call's start)
    mark: Instant,
    prefilled: usize,
    prefill_s: f64,
    chunk_best: f64,
    /// the shortest measured prefill that gives a rate (see [`MIN_PREFILL_S`])
    min_s: f64,
    first: Option<Instant>,
    last: Option<Instant>,
    think_end: Option<Instant>,
    n_gen: usize,
    /// commit times of the decode tokens of the last [`WINDOW`]
    ring: VecDeque<Instant>,
    window_best: usize,
}

impl Meter {
    /// A request made at `t0` that prefills `prefill_total` prompt tokens; `close` = `</think>` when the response
    /// starts in the reasoning.
    pub fn new(t0: Instant, prefill_total: usize, close: Option<u32>) -> Meter {
        Meter {
            t0,
            prefill_total,
            cached_tokens: 0,
            close,
            mark: t0,
            prefilled: 0,
            prefill_s: 0.0,
            chunk_best: 0.0,
            min_s: MIN_PREFILL_S,
            first: None,
            last: None,
            think_end: None,
            n_gen: 0,
            ring: VecDeque::new(),
            window_best: 0,
        }
    }

    /// For a meter fed by a client's arrival times: rates need [`MIN_CLIENT_PREFILL_S`] of measured prefill.
    pub fn client_clock(mut self) -> Meter {
        self.min_s = MIN_CLIENT_PREFILL_S;
        self
    }

    /// The prompt tokens to prefill, once known (a client learns them when the job starts).
    pub fn set_prefill_total(&mut self, n: usize) {
        self.prefill_total = n;
    }

    /// The prompt tokens reused from a cached state, once known.
    pub fn set_cached_tokens(&mut self, n: usize) {
        self.cached_tokens = n;
    }

    /// Work for this request starts at `now` (a backend call): the current prefill chunk is timed from here, so the
    /// time other requests' work took in between does not count.
    pub fn resume(&mut self, now: Instant) {
        self.mark = now;
    }

    /// The prefill reached `done` of its tokens at `now` (a chunk ended).
    pub fn progress(&mut self, done: usize, now: Instant) {
        if self.first.is_some() || done <= self.prefilled {
            return;
        }
        self.chunk(done - self.prefilled, now);
        self.prefilled = done;
    }

    fn chunk(&mut self, n: usize, now: Instant) {
        let dt = now.saturating_duration_since(self.mark).as_secs_f64();
        self.prefill_s += dt;
        // a chunk measured in a few ms (its events arrived together) is no sample of the fastest chunk
        if dt >= self.min_s {
            self.chunk_best = self.chunk_best.max(n as f64 / dt);
        }
        self.mark = now;
    }

    /// A generated token committed at `now`. The first one ends the prefill (its last chunk).
    pub fn token(&mut self, id: u32, now: Instant) {
        match self.first {
            None => {
                let rest = self.prefill_total.saturating_sub(self.prefilled);
                self.chunk(rest, now);
                self.prefilled += rest;
                self.first = Some(now);
            }
            Some(first) => {
                self.ring.push_back(now);
                while let Some(&f) = self.ring.front() {
                    if now.saturating_duration_since(f) >= WINDOW || self.ring.len() > RING {
                        self.ring.pop_front();
                    } else {
                        break;
                    }
                }
                // only windows within the decode (the first token belongs to the prefill)
                if now.saturating_duration_since(first) >= WINDOW {
                    self.window_best = self.window_best.max(self.ring.len());
                }
            }
        }
        self.n_gen += 1;
        self.last = Some(now);
        if self.close == Some(id) && self.think_end.is_none() {
            self.think_end = Some(now);
        }
    }

    /// Tokens the server inserted at `now` (the thinking budget's early-stop text): generated tokens, but not
    /// decoded, so they stay out of the windowed maximum.
    pub fn forced(&mut self, ids: &[u32], now: Instant) {
        if self.first.is_none() {
            // (the budget is at least one token: never before the first)
            self.first = Some(now);
        }
        self.n_gen += ids.len();
        self.last = Some(now);
        if self.think_end.is_none() && self.close.is_some_and(|c| ids.contains(&c)) {
            self.think_end = Some(now);
        }
    }

    /// A token has been generated.
    pub fn started(&self) -> bool {
        self.first.is_some()
    }

    /// Seconds since the prefill started (`resume`) or until it ended.
    pub fn prefill_elapsed(&self, now: Instant) -> f64 {
        self.prefill_s + if self.first.is_none() { now.saturating_duration_since(self.mark).as_secs_f64() } else { 0.0 }
    }

    /// The reasoning ended (`</think>` committed).
    pub fn thinking_ended(&self) -> bool {
        self.think_end.is_some()
    }

    /// The figures so far; `now` ends a reasoning that has not ended and, without tokens, the duration.
    pub fn timing(&self, now: Instant) -> Timing {
        let end = self.last.unwrap_or(now);
        let prefill_tok_s = if self.prefilled > 0 && self.prefill_s >= self.min_s {
            self.prefilled as f64 / self.prefill_s
        } else {
            0.0
        };
        let decode_s = match (self.first, self.last) {
            (Some(f), Some(l)) => l.saturating_duration_since(f).as_secs_f64(),
            _ => 0.0,
        };
        let gen_tok_s = if decode_s > 0.0 { self.n_gen as f64 / decode_s } else { 0.0 };
        let gen_tok_s_max = if decode_s >= WINDOW.as_secs_f64() {
            (self.window_best as f64 / WINDOW.as_secs_f64()).max(gen_tok_s)
        } else {
            gen_tok_s
        };
        let thinking_s = match (self.close, self.first) {
            (Some(_), Some(f)) => Some(self.think_end.unwrap_or(now).saturating_duration_since(f).as_secs_f64()),
            _ => None,
        };
        Timing {
            prefill_tokens: self.prefilled,
            cached_tokens: self.cached_tokens,
            prefill_s: self.prefill_s,
            prefill_tok_s,
            prefill_tok_s_max: if prefill_tok_s > 0.0 { self.chunk_best.max(prefill_tok_s) } else { 0.0 },
            gen_tokens: self.n_gen,
            decode_s,
            gen_tok_s,
            gen_tok_s_max,
            thinking_s,
            duration_s: end.saturating_duration_since(self.t0).as_secs_f64(),
        }
    }
}

// ------------------------------------------------------------------------------------------------- formatting

/// `9.3s`, `2m05s`
pub fn fmt_secs(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.1}s")
    } else {
        let s = s.round() as u64;
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// `412.8(~500.2) T/s (980 toks)`; `– (0 toks)` when there is no rate.
pub fn fmt_rate(avg: f64, max: f64, n: usize) -> String {
    rate_of(avg, max, n, format!("{n} toks"))
}

fn rate_of(avg: f64, max: f64, n: usize, count: String) -> String {
    if n == 0 || avg <= 0.0 || !avg.is_finite() {
        format!("– ({count})")
    } else {
        format!("{avg:.1}(~{:.1}) T/s ({count})", max.max(avg))
    }
}

/// Token counts of the totals: `980`, `24.1K`, `1.2M`.
pub fn fmt_count(n: usize) -> String {
    match n {
        0..=999 => n.to_string(),
        1000..=999_999 => format!("{:.1}K", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

/// The figures of several turns: tokens and seconds summed (avg = tokens / seconds), max = the best turn's max.
pub fn total(turns: &[Timing]) -> Timing {
    let mut t = Timing::default();
    let mut thinking = None;
    for x in turns {
        t.prefill_tokens += x.prefill_tokens;
        t.cached_tokens += x.cached_tokens;
        t.prefill_s += x.prefill_s;
        t.prefill_tok_s_max = t.prefill_tok_s_max.max(x.prefill_tok_s_max);
        t.gen_tokens += x.gen_tokens;
        t.decode_s += x.decode_s;
        t.gen_tok_s_max = t.gen_tok_s_max.max(x.gen_tok_s_max);
        t.duration_s += x.duration_s;
        if let Some(s) = x.thinking_s {
            thinking = Some(thinking.unwrap_or(0.0) + s);
        }
    }
    let rate = |n: usize, s: f64| if n > 0 && s > 0.0 { n as f64 / s } else { 0.0 };
    t.prefill_tok_s = rate(t.prefill_tokens, t.prefill_s);
    t.gen_tok_s = rate(t.gen_tokens, t.decode_s);
    t.thinking_s = thinking;
    t
}

/// The conversation's totals: `12 turns | 3m05s | Thinking 1m10s | Prefill 980.2(~1290.5) T/s (24.1K toks/ 120.0K
/// cached) | Gen 36.0(~45.2) T/s (5.2K toks)` (see [`total`]).
pub fn totals_line(turns: &[Timing]) -> String {
    let t = total(turns);
    let n = turns.len();
    let mut parts = vec![format!("{n} turn{}", if n == 1 { "" } else { "s" }), fmt_secs(t.duration_s)];
    if let Some(s) = t.thinking_s {
        parts.push(format!("Thinking {}", fmt_secs(s)));
    }
    parts.push(format!(
        "Prefill {}",
        rate_of(
            t.prefill_tok_s,
            t.prefill_tok_s_max,
            t.prefill_tokens,
            format!("{} toks/ {} cached", fmt_count(t.prefill_tokens), fmt_count(t.cached_tokens)),
        )
    ));
    parts.push(format!(
        "Gen {}",
        rate_of(t.gen_tok_s, t.gen_tok_s_max, t.gen_tokens, format!("{} toks", fmt_count(t.gen_tokens)))
    ));
    parts.join(" | ")
}

/// `Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached)`
pub fn prefill_field(t: &Timing) -> String {
    format!(
        "Prefill {}",
        rate_of(
            t.prefill_tok_s,
            t.prefill_tok_s_max,
            t.prefill_tokens,
            format!("{} toks/ {} cached", t.prefill_tokens, t.cached_tokens),
        )
    )
}

/// `Gen 34.6(~44.3) T/s (240 toks)`
pub fn gen_field(t: &Timing) -> String {
    format!("Gen {}", fmt_rate(t.gen_tok_s, t.gen_tok_s_max, t.gen_tokens))
}

/// `Thinking 9.3 s`
pub fn thinking_field(s: f64) -> String {
    format!("Thinking {s:.1} s")
}

/// The line under a finished reply: `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen
/// 34.6(~44.3) T/s (240 toks)` (no thinking field without reasoning).
pub fn done_line(t: &Timing) -> String {
    let mut parts = vec![fmt_secs(t.duration_s)];
    if let Some(s) = t.thinking_s {
        parts.push(thinking_field(s));
    }
    parts.push(prefill_field(t));
    parts.push(gen_field(t));
    parts.join(" | ")
}

/// The prefill field of a reply being generated: `Prefill …` while the prompt is still being read and has no rate
/// yet; once the reply has started (or a rate is known) its running figures, `– (…)` when there is no rate. It never
/// reads `…` during the decode.
pub fn live_prefill_field(t: &Timing) -> String {
    if (t.prefill_tokens > 0 && t.prefill_tok_s > 0.0) || t.gen_tokens > 0 {
        prefill_field(t)
    } else {
        "Prefill …".into()
    }
}

/// The line of a reply being generated: the finished line's fields as they become known, `elapsed` counting up.
/// `1.2s | Prefill …` until a prefill chunk ends, then its running figures (tokens done so far); `Thinking` and
/// `Gen` once the reply starts (`Gen …` for its first [`LIVE_MIN_S`]):
/// `10.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.1(~40.8) T/s (318 toks)`.
pub fn live_line(t: &Timing, elapsed: f64) -> String {
    let mut parts = vec![fmt_secs(elapsed)];
    if let Some(s) = t.thinking_s {
        parts.push(thinking_field(s));
    }
    parts.push(live_prefill_field(t));
    if t.gen_tokens > 0 {
        parts.push(if t.decode_s >= LIVE_MIN_S { gen_field(t) } else { "Gen …".into() });
    }
    parts.join(" | ")
}

/// Decode seconds before the live line shows the generation rate (the first tokens' rate means little).
pub const LIVE_MIN_S: f64 = 0.2;

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, s: f64) -> Instant {
        t0 + Duration::from_secs_f64(s)
    }

    #[test]
    fn done_line_format() {
        let t = Timing {
            prefill_tokens: 980,
            cached_tokens: 2048,
            prefill_s: 980.0 / 412.8,
            prefill_tok_s: 412.8,
            prefill_tok_s_max: 500.2,
            gen_tokens: 240,
            decode_s: 240.0 / 34.6,
            gen_tok_s: 34.6,
            gen_tok_s_max: 44.3,
            thinking_s: Some(9.3),
            duration_s: 15.5,
        };
        assert_eq!(
            done_line(&t),
            "15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)"
        );
        let t = Timing { thinking_s: None, duration_s: 65.0, ..t };
        assert_eq!(
            done_line(&t),
            "1m05s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)"
        );
        // everything reused, one token
        let t = Timing { cached_tokens: 512, gen_tokens: 1, duration_s: 0.25, ..Timing::default() };
        assert_eq!(done_line(&t), "0.2s | Prefill – (0 toks/ 512 cached) | Gen – (1 toks)");
        // the max is never shown below the average
        assert_eq!(fmt_rate(30.3, 30.0, 303), "30.3(~30.3) T/s (303 toks)");
    }

    #[test]
    fn totals() {
        let a = Timing {
            prefill_tokens: 20_000,
            cached_tokens: 50_000,
            prefill_s: 20.0,
            prefill_tok_s: 1000.0,
            prefill_tok_s_max: 1290.5,
            gen_tokens: 3000,
            decode_s: 80.0,
            gen_tok_s: 37.5,
            gen_tok_s_max: 45.2,
            thinking_s: Some(50.0),
            duration_s: 110.0,
        };
        let b = Timing {
            prefill_tokens: 4100,
            cached_tokens: 10_000,
            prefill_s: 4.6,
            prefill_tok_s: 891.3,
            prefill_tok_s_max: 1100.0,
            gen_tokens: 2200,
            decode_s: 64.4,
            gen_tok_s: 34.2,
            gen_tok_s_max: 40.0,
            thinking_s: Some(20.0),
            duration_s: 75.0,
        };
        let t = total(&[a.clone(), b]);
        assert!(
            (t.prefill_tok_s - 24_100.0 / 24.6).abs() < 1e-9 && t.gen_tok_s_max == 45.2 && t.cached_tokens == 60_000
        );
        assert_eq!(
            totals_line(&[a.clone(), Timing { thinking_s: None, ..a.clone() }]),
            "2 turns | 3m40s | Thinking 50.0s | Prefill 1000.0(~1290.5) T/s (40.0K toks/ 100.0K cached) | Gen 37.5(~45.2) T/s (6.0K toks)"
        );
        assert_eq!(totals_line(&[]), "0 turns | 0.0s | Prefill – (0 toks/ 0 cached) | Gen – (0 toks)");
        assert_eq!(
            (fmt_count(980), fmt_count(24_100), fmt_count(1_234_567)),
            ("980".into(), "24.1K".into(), "1.2M".into())
        );
    }

    #[test]
    fn unmeasurable_prefill_has_no_speed() {
        // a client drained the start and the first token in one poll: 10 us apart
        let t0 = Instant::now();
        let mut m = Meter::new(t0, 0, None);
        m.set_prefill_total(500);
        m.resume(at(t0, 1.0));
        m.token(7, at(t0, 1.00001));
        let t = m.timing(at(t0, 1.1));
        assert_eq!((t.prefill_tokens, t.prefill_tok_s, t.prefill_tok_s_max), (500, 0.0, 0.0));
        // measured: 500 tokens in 0.5 s
        let mut m = Meter::new(t0, 500, None);
        m.token(7, at(t0, 0.5));
        assert!((m.timing(at(t0, 0.6)).prefill_tok_s - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn live_lines() {
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let mut m = Meter::new(t0, 3000, Some(99));
        m.set_cached_tokens(500);
        m.resume(ms(100));
        assert_eq!(live_line(&m.timing(ms(1200)), 1.2), "1.2s | Prefill …");
        m.progress(2048, ms(2148));
        assert_eq!(live_line(&m.timing(ms(2500)), 2.5), "2.5s | Prefill 1000.0(~1000.0) T/s (2048 toks/ 500 cached)");
        m.token(1, ms(3100));
        let t = m.timing(ms(3150));
        assert_eq!(
            live_line(&t, 3.15),
            "3.1s | Thinking 0.1 s | Prefill 1000.0(~1000.0) T/s (3000 toks/ 500 cached) | Gen …"
        );
        for i in 1..=40 {
            m.token(2, ms(3100 + 100 * i));
        }
        assert_eq!(
            live_line(&m.timing(ms(7150)), 7.15),
            "7.2s | Thinking 4.0 s | Prefill 1000.0(~1000.0) T/s (3000 toks/ 500 cached) | Gen 10.2(~10.2) T/s (41 toks)"
        );
        m.token(99, ms(7200));
        m.token(3, ms(7300));
        let t = m.timing(ms(9000));
        assert_eq!(
            live_line(&t, 9.0),
            "9.0s | Thinking 4.1 s | Prefill 1000.0(~1000.0) T/s (3000 toks/ 500 cached) | Gen 10.2(~10.2) T/s (43 toks)"
        );
        assert_eq!(
            done_line(&t),
            "7.3s | Thinking 4.1 s | Prefill 1000.0(~1000.0) T/s (3000 toks/ 500 cached) | Gen 10.2(~10.2) T/s (43 toks)"
        );
    }

    #[test]
    fn prefill_chunks() {
        let t0 = Instant::now();
        let mut m = Meter::new(t0, 5000, None);
        m.resume(at(t0, 0.1));
        // 2048 rows in 4 s, 2048 in 2 s (another request ran 1 s in between: not counted), 904 + first token in 2 s
        m.progress(2048, at(t0, 4.1));
        m.resume(at(t0, 5.1));
        m.progress(4096, at(t0, 7.1));
        m.token(7, at(t0, 9.1));
        let t = m.timing(at(t0, 9.1));
        assert_eq!(t.prefill_tokens, 5000);
        assert!((t.prefill_s - 8.0).abs() < 1e-9, "{}", t.prefill_s);
        assert!((t.prefill_tok_s - 625.0).abs() < 1e-9);
        assert!((t.prefill_tok_s_max - 1024.0).abs() < 1e-9);
        // one chunk: max = avg
        let mut m = Meter::new(t0, 100, None);
        m.token(1, at(t0, 0.5));
        let t = m.timing(at(t0, 0.5));
        assert_eq!((t.prefill_tok_s, t.prefill_tok_s_max), (200.0, 200.0));
        // everything reused
        let mut m = Meter::new(t0, 0, None);
        m.token(1, at(t0, 0.05));
        let t = m.timing(at(t0, 0.05));
        assert_eq!((t.prefill_tokens, t.prefill_tok_s, t.prefill_tok_s_max), (0, 0.0, 0.0));
    }

    #[test]
    fn windowed_max() {
        let t0 = Instant::now();
        let mut m = Meter::new(t0, 10, None);
        m.token(1, t0);
        // 2 s at 10 tok/s, then 1 s with MTP groups of 3 every 0.1 s (30 tok/s), then 1 s at 10 tok/s
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let mut s = 0;
        for _ in 0..20 {
            s += 100;
            m.token(2, ms(s));
        }
        for _ in 0..10 {
            s += 100;
            for _ in 0..3 {
                m.token(2, ms(s));
            }
        }
        for _ in 0..10 {
            s += 100;
            m.token(2, ms(s));
        }
        let t = m.timing(ms(s));
        assert_eq!(t.gen_tokens, 61);
        assert!((t.decode_s - 4.0).abs() < 1e-6);
        assert!((t.gen_tok_s - 61.0 / 4.0).abs() < 1e-6);
        assert!((t.gen_tok_s_max - 30.0).abs() < 1e-9, "{}", t.gen_tok_s_max);
        // under a second of decode: max = avg
        let mut m = Meter::new(t0, 10, None);
        m.token(1, t0);
        for i in 1..=5 {
            m.token(2, at(t0, 0.1 * i as f64));
        }
        let t = m.timing(at(t0, 0.5));
        assert_eq!(t.gen_tok_s_max, t.gen_tok_s);
        assert!((t.gen_tok_s - 12.0).abs() < 1e-6);
        // steady: the window's count is not below the average
        let mut m = Meter::new(t0, 10, None);
        m.token(1, t0);
        for i in 1..=100 {
            m.token(2, t0 + Duration::from_millis(100 * i));
        }
        let t = m.timing(at(t0, 10.0));
        assert!(t.gen_tok_s_max >= t.gen_tok_s && t.gen_tok_s_max <= 10.2, "{t:?}");
    }

    #[test]
    fn a_reply_without_reasoning_has_no_thinking_time() {
        let t0 = Instant::now();
        let mut m = Meter::new(t0, 4, Some(9));
        m.token(5, at(t0, 1.0));
        m.token(6, at(t0, 3.0));
        let t = m.timing(at(t0, 3.0));
        assert_eq!(t.thinking_s, Some(2.0), "the meter alone cannot tell");
        let (kept, dropped) = (t.clone().reasoned(true), t.reasoned(false));
        assert_eq!((kept.thinking_s, dropped.thinking_s), (Some(2.0), None));
        assert_eq!(dropped.duration_s, kept.duration_s);
    }

    #[test]
    fn thinking_and_forced_tokens() {
        let t0 = Instant::now();
        let close = 99;
        let mut m = Meter::new(t0, 10, Some(close));
        m.token(1, at(t0, 1.0));
        m.token(2, at(t0, 2.0));
        assert_eq!(m.timing(at(t0, 3.0)).thinking_s, Some(2.0));
        assert!(!m.thinking_ended());
        m.token(close, at(t0, 4.0));
        m.token(3, at(t0, 5.0));
        let t = m.timing(at(t0, 6.0));
        assert_eq!((t.thinking_s, t.duration_s, t.gen_tokens), (Some(3.0), 5.0, 4));
        // the budget's early-stop text: counted, not in the window
        let mut m = Meter::new(t0, 10, Some(close));
        m.token(1, at(t0, 1.0));
        for i in 1..=20 {
            m.token(2, at(t0, 1.0 + 0.1 * i as f64));
        }
        m.forced(&[5, 6, 7, close], at(t0, 3.0));
        for i in 1..=10 {
            m.token(2, at(t0, 3.0 + 0.1 * i as f64));
        }
        let t = m.timing(at(t0, 4.0));
        assert_eq!((t.gen_tokens, t.thinking_s), (35, Some(2.0)));
        assert!(t.gen_tok_s_max < 12.0, "{t:?}");
        // no reasoning
        let mut m = Meter::new(t0, 10, None);
        m.token(close, at(t0, 1.0));
        assert_eq!(m.timing(at(t0, 1.0)).thinking_s, None);
    }

    #[test]
    fn events_arriving_together_give_no_spike() {
        // a client that gets the start, three chunks and the first token in one poll: 8000 tokens "prefilled" in 2 ms
        let t0 = Instant::now();
        let mut m = Meter::new(t0, 8000, None).client_clock();
        m.resume(at(t0, 1.0));
        m.progress(2048, at(t0, 1.0002));
        m.progress(4096, at(t0, 1.0004));
        m.progress(6144, at(t0, 1.0006));
        m.token(7, at(t0, 1.0009));
        let t = m.timing(at(t0, 1.001));
        assert_eq!((t.prefill_tokens, t.prefill_tok_s, t.prefill_tok_s_max), (8000, 0.0, 0.0));
        assert_eq!(live_line(&t, 1.001), "1.0s | Prefill – (8000 toks/ 0 cached) | Gen …");
        // one 2048-token chunk measured in 3 ms (682k tok/s if counted) among real ones: no fastest-chunk spike
        let mut m = Meter::new(t0, 4096, None).client_clock();
        m.resume(at(t0, 1.0));
        m.progress(2048, at(t0, 1.003));
        m.progress(4096, at(t0, 3.0));
        m.token(7, at(t0, 3.1));
        let t = m.timing(at(t0, 3.1));
        assert!(t.prefill_tok_s_max.is_finite() && t.prefill_tok_s_max < 5000.0, "{t:?}");
        assert!(t.prefill_tok_s > 1000.0 && t.prefill_tok_s < 2500.0, "{t:?}");
    }

    #[test]
    fn live_prefill_never_reads_dots_in_decode() {
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        // reading the prompt: "…" until a rate exists
        let mut m = Meter::new(t0, 3000, None).client_clock();
        m.resume(ms(0));
        assert_eq!(live_line(&m.timing(ms(500)), 0.5), "0.5s | Prefill …");
        // the first token 20 ms after the start (no progress seen): too short for a rate, and the reply has started: a dash
        m.token(1, ms(20));
        let t = m.timing(ms(700));
        assert!(
            live_line(&t, 0.7).starts_with("0.7s | Prefill – (3000 toks/ 0 cached) | Gen …"),
            "{}",
            live_line(&t, 0.7)
        );
        // a longer first wait gives a measured rate (3000 tokens in 0.6 s)
        let mut m = Meter::new(t0, 3000, None).client_clock();
        m.resume(ms(0));
        m.token(1, ms(600));
        assert!(live_line(&m.timing(ms(700)), 0.7).contains("| Prefill 5000.0(~5000.0) T/s (3000 toks/ 0 cached) |"));
        // fully cached prompt, decoding: a dash with 0 tokens
        let mut m = Meter::new(t0, 0, None);
        m.set_cached_tokens(512);
        m.token(1, ms(100));
        assert_eq!(live_line(&m.timing(ms(200)), 0.2), "0.2s | Prefill – (0 toks/ 512 cached) | Gen …");
    }
}
