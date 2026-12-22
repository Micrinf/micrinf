//! In-process fake model for tests and UI trials: no weights, canned replies, the same live / snap / slot
//! semantics as the engine, and a cancel flag.
//!
//! The reply is chosen from the decoded prompt:
//!   * the last message contains `FAKE_REPLY<<...>>`  -> exactly that text (what the model would generate after
//!     the prompt's `<think>`, e.g. "reasoning</think>answer");
//!   * the last message asks for a conversation summary (`/compact`) -> "...</think>FAKE SUMMARY: <n> messages";
//!   * tool results follow the last assistant turn      -> "...</think>The tool returned its output. Done.";
//!   * the prompt declares <tools>                      -> a Bash tool call (command "ls -la", timeout 5000);
//!   * otherwise                                        -> "The user greets me.</think>Hello! How can I help?".
//!
//! With effort off (prompt ends in `<think></think>`) the reasoning part is cut off, as it is when the response so far
//! already holds `</think>` (a continuation after the thinking budget, `crate::scheduler::ThinkBudget`). The reply is tokenized in pieces
//! split at `~|~` (removed), which gives the non-canonical tokens a sampled reply may have (e.g. `wonder~|~ful`).
//! Tokens the request bans (`Sampling::ban`) are left out. EOS (Qwen4: 248046; Muse: `<|eot|>`) is appended.
//! A raw prompt (no chat template, `/v1/completions`) gets the `FAKE_REPLY<<...>>` text of the prompt or " world".
//! With a token mask (structured outputs) each step emits the next reply token if the mask allows it, else the
//! lowest allowed id. `FAKE_FAIL` in the prompt makes `generate` fail after 2 tokens (as a GPU error would);
//! `FAKE_PANIC` makes it panic. With MICRINF_FAKE_LOOP_STOP=1 the loop stop of the repetition guard
//! (`Sampling::repeat`, micrinf-engine engine/repeat.rs) ends a reply that loops (end reason `loop`; off by default:
//! test replies repeat filler words); the fake has no DRY penalty.
//!
//! Checkpoints (`set_checkpoints`) are token lists of `CHECKPOINT_BYTES` each; the fake also tracks which tokens its
//! "KV rows" hold, and `load_checkpoint` fails when the KV source does not hold the checkpoint's prefix (as the
//! engine would silently compute garbage).
//!
//! With usage statistics on (`--stats`), every prompt and generated token adds synthetic counts (16 n-gram rows of
//! 5000, those < 2500 resident; 8 experts in each of 40 layers) to `micrinf_engine::stats`.
//!
//! Settings (`FakeConfig::from_env`): MICRINF_FAKE_LOG=<file> appends one JSON line per command (tests check the
//! ids received), MICRINF_FAKE_TOKEN_DELAY_MS, MICRINF_FAKE_CHUNK_DELAY_MS (per 2048-token prefill chunk),
//! MICRINF_FAKE_LOOP_STOP. MICRINF_FAKE_UNITS=1 also logs every unit of work (`unit`: a prefill `chunk` or a `token`, with
//! the time it took) before its event goes out: tests check the order of the work with it, not the clock.
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde_json::{json, Value};

use crate::scheduler::backend::{
    Backend, End, EndReason, From, GenEvent, KvSource, PoolStatus, Quota, Resized, RunOut, Sampling, TokenMask,
};
use crate::text::dialect::Dialect;
use crate::text::tokenizer::Tok;

/// Qwen4's `<|im_end|>`; Muse's fake ends with its `<|eot|>`
const QWEN_EOS: u32 = 248046;
/// Splits the tokenization of a reply (see the module doc).
pub const SPLIT: &str = "~|~";
/// Reported size of a fake checkpoint (the real one: ~64.4 MB of DeltaNet + conv state).
pub const CHECKPOINT_BYTES: u64 = 64 << 20;

fn kv_write(kv: &[u32], new: &[u32]) -> Vec<u32> {
    let mut out = new.to_vec();
    if kv.len() > new.len() && kv[..new.len()] == *new {
        out.extend_from_slice(&kv[new.len()..]);
    }
    out
}
/// Synthetic usage statistics of `tokens` (see the module doc).
fn fake_stats(tokens: &[u32]) {
    use micrinf_engine::stats;
    if !stats::on() {
        return;
    }
    let mut rows = Vec::new();
    for &t in tokens {
        for h in 0..16u8 {
            let r = (t.wrapping_mul(31) + h as u32 * 1000) % 5000;
            rows.push((h, r, r < 2500));
        }
    }
    stats::set_resident_rows(2500);
    stats::ngram(tokens.len(), &rows);
    let n = tokens.len() * stats::TOPK;
    let idx: Vec<i32> = (0..40)
        .flat_map(|l| {
            tokens.iter().flat_map(move |&t| (0..8).map(move |j| ((t as usize + l * 7 + j * 32) % 256) as i32))
        })
        .collect();
    stats::experts(&idx, 40, n, tokens.len());
}

/// Marker of the summary request (`crate::chat::session::COMPACT_PROMPT` starts with it).
pub const SUMMARY_MARKER: &str = "Summarize the conversation so far";

#[derive(Debug, Clone, Default)]
pub struct FakeConfig {
    /// the model's text the replies are written in (`crate::text::dialect`)
    pub dialect: Dialect,
    pub log: Option<PathBuf>,
    pub token_delay: Duration,
    pub chunk_delay: Duration,
    /// apply the loop stop (`Sampling::repeat`)
    pub loop_stop: bool,
    /// tokens that still come after a cancel (MICRINF_FAKE_OVERSHOOT: a draft step of the engine reads the flag late)
    pub overshoot: usize,
    /// sequences (MICRINF_FAKE_SEQS, default 1)
    pub seqs: usize,
    /// KV pool in tokens shared by the sequences (MICRINF_FAKE_KV_TOKENS; 0 = unlimited)
    pub kv_tokens: usize,
    /// idle sequences can be swapped out to the SSD (MICRINF_FAKE_SWAP=1; as the Metal engine's engine/swap.rs)
    pub swap: bool,
    /// beyond-RAM contexts up to this many tokens (MICRINF_FAKE_LONG_TOKENS; 0 = off; as the Metal engine's SSD tier,
    /// engine/longseq.rs): a generation that does not fit the KV pool (`kv_tokens`) turns the selected sequence long,
    /// which needs every other sequence to hold no KV; no other sequence can be selected until it is released
    pub long_tokens: usize,
    /// log every unit of work (MICRINF_FAKE_UNITS=1)
    pub units: bool,
    /// `Backend::arithmetic` (MICRINF_FAKE_ARITHMETIC)
    pub arithmetic: String,
    /// the sequences but the first are cold until their first use (MICRINF_FAKE_LAZY=1; as the Muse engine's)
    pub lazy: bool,
}

impl FakeConfig {
    pub fn from_env() -> Self {
        let vars: Vec<String> = std::env::vars().map(|(k, v)| format!("{k}={v}")).collect();
        Self::from_pairs(&vars.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// From `KEY=VALUE` strings (the MICRINF_FAKE_* variables; others are ignored).
    pub fn from_pairs(pairs: &[&str]) -> Self {
        let mut c = Self::default();
        for p in pairs {
            let Some((k, v)) = p.split_once('=') else { continue };
            let ms = || Duration::from_millis(v.parse().unwrap_or(0));
            match k {
                "MICRINF_FAKE_LOG" => c.log = Some(PathBuf::from(v)),
                "MICRINF_FAKE_TOKEN_DELAY_MS" => c.token_delay = ms(),
                "MICRINF_FAKE_CHUNK_DELAY_MS" => c.chunk_delay = ms(),
                "MICRINF_FAKE_LOOP_STOP" => c.loop_stop = v == "1",
                "MICRINF_FAKE_OVERSHOOT" => c.overshoot = v.parse().unwrap_or(0),
                "MICRINF_FAKE_SEQS" => c.seqs = v.parse().unwrap_or(1),
                "MICRINF_FAKE_KV_TOKENS" => c.kv_tokens = v.parse().unwrap_or(0),
                "MICRINF_FAKE_SWAP" => c.swap = v == "1",
                "MICRINF_FAKE_LONG_TOKENS" => c.long_tokens = v.parse().unwrap_or(0),
                "MICRINF_FAKE_UNITS" => c.units = v == "1",
                "MICRINF_FAKE_ARITHMETIC" => c.arithmetic = v.to_string(),
                "MICRINF_FAKE_LAZY" => c.lazy = v == "1",
                _ => {}
            }
        }
        c
    }
}

/// The scripted reply of a prompt in the dialect's own text.
pub fn choose_reply_of(dialect: &Dialect, prompt: &str) -> String {
    match dialect {
        Dialect::Qwen4 => choose_reply(prompt),
        Dialect::Muse(_) => choose_muse_reply(prompt),
    }
}

/// [`choose_reply`] for Muse Glimmer: the same scripts as messages (`to=self` is the reasoning, `to=user` the answer,
/// `to=Bash` the tool call; the reply of `FAKE_REPLY<<reasoning</think>answer>>` has the same two parts).
fn choose_muse_reply(prompt: &str) -> String {
    const GEN: &str = "<|start|>assistant";
    const USER: &str = "<|start|>user<|message|>";
    const CLOSED: &str = "<|eom|><|start|>assistant";
    let Some(last_user) = prompt.rfind(USER) else { return choose_reply(prompt) };
    let last = &prompt[last_user + USER.len()..];
    let last = &last[..last.find("<|eot|>").unwrap_or(last.len())];
    let since_assistant = &prompt[prompt.rfind("<|start|>assistant to=").unwrap_or(0)..];
    let after_tool = since_assistant.contains("<|start|>tool ");
    // (reasoning, the messages after it)
    let (reasoning, rest): (Option<String>, Vec<(&str, String)>) = if let Some(i) = last.find("FAKE_REPLY<<") {
        let rest = &last[i + "FAKE_REPLY<<".len()..];
        let text = &rest[..rest.find(">>").unwrap_or(rest.len())];
        match text.split_once("</think>") {
            Some((r, a)) => (Some(r.to_string()), vec![("user", a.to_string())]),
            None => (None, vec![("user", text.to_string())]),
        }
    } else if last.contains(SUMMARY_MARKER) {
        let n = prompt.matches(USER).count() + prompt.matches("<|start|>assistant to=user").count();
        (Some("I summarize.".into()), vec![("user", format!("FAKE SUMMARY: {n} messages so far."))])
    } else if after_tool {
        (Some("The tool result arrived.".into()), vec![("user", "The tool returned its output. Done.".into())])
    } else if prompt.contains("// Function schemas") {
        let call = "<atem:function_calls>\n<atem:invoke name=\"Bash\">\n<atem:parameter name=\"command\">ls -la</atem:parameter>\n<atem:parameter name=\"timeout\">5000</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        (
            Some("I should list the files.".into()),
            vec![("commentary", "Let me check.".into()), ("Bash", call.to_string())],
        )
    } else {
        (Some("The user greets me.".into()), vec![("user", "Hello! How can I help?".into())])
    };
    // the continuation after a thinking budget: the reasoning is written already
    let reasoning = reasoning.filter(|_| !prompt.ends_with(CLOSED) && prompt.rfind(GEN).is_some());
    let mut messages: Vec<(&str, String)> = reasoning.map(|r| ("self", r)).into_iter().collect();
    messages.extend(rest);
    messages
        .iter()
        .enumerate()
        .map(|(k, (to, body))| {
            format!("{}{to}<|message|>{body}", if k == 0 { " to=" } else { "<|eom|><|start|>assistant to=" })
        })
        .collect()
}

pub fn choose_reply(prompt: &str) -> String {
    if !prompt.contains("<|im_start|>") {
        return match prompt.rfind("FAKE_REPLY<<") {
            Some(i) => {
                let rest = &prompt[i + "FAKE_REPLY<<".len()..];
                rest[..rest.find(">>").unwrap_or(rest.len())].to_string()
            }
            None => " world".to_string(),
        };
    }
    let gen_at = prompt.rfind("<|im_start|>assistant\n").unwrap_or(prompt.len());
    let before = &prompt[..gen_at];
    let last_start = before.rfind("<|im_start|>").map(|i| i + "<|im_start|>".len()).unwrap_or(0);
    let last = &before[last_start..];
    // tool results since the previous assistant turn (Claude Code may append user text after them)
    let since_assistant = &before[before.rfind("<|im_start|>assistant\n").unwrap_or(0)..];
    let after_tool = since_assistant.contains("<|im_start|>tool\n");
    let mut reply = if let Some(i) = last.find("FAKE_REPLY<<") {
        let rest = &last[i + "FAKE_REPLY<<".len()..];
        rest[..rest.find(">>").unwrap_or(rest.len())].to_string()
    } else if last.contains(SUMMARY_MARKER) {
        let n = before.matches("<|im_start|>user\n").count() + before.matches("<|im_start|>assistant\n").count();
        format!("I summarize.</think>FAKE SUMMARY: {n} messages so far.")
    } else if after_tool {
        "The tool result arrived.</think>The tool returned its output. Done.".to_string()
    } else if prompt.contains("<tools>") {
        "I should list the files.</think>Let me check.<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n5000\n</parameter>\n</function>\n</tool_call>".to_string()
    } else {
        "The user greets me.</think>Hello! How can I help?".to_string()
    };
    if prompt.ends_with("<think></think>") || prompt[gen_at..].contains("</think>") {
        if let Some(i) = reply.find("</think>") {
            reply = reply[i + "</think>".len()..].to_string();
        }
    }
    reply
}

/// One sequence's state while another one is selected.
#[derive(Default)]
struct FakeSeq {
    live: Vec<u32>,
    snap: Vec<u32>,
    kv: Vec<u32>,
}

/// A generation in progress (stepwise: `start` + `run`).
struct FakeTask {
    /// tokens that came after the cancel was asked for (`FakeConfig::overshoot`)
    late: usize,
    ids: Vec<u32>,
    max_new: u32,
    s: Sampling,
    mask: Option<Box<dyn TokenMask>>,
    cps: Vec<(usize, String)>,
    /// prompt tokens prefilled (the prompt is consumed at the end of the prefill)
    done: usize,
    /// the reply (set at the end of the prefill)
    gen_ids: Option<Vec<u32>>,
    emitted: Vec<u32>,
    fail: bool,
    history: Option<micrinf_engine::engine::repeat::History>,
    looped: bool,
    t0: Instant,
    t1: Option<Instant>,
    prefill_s: f64,
}

pub struct FakeBackend {
    tok: Arc<Tok>,
    /// the token that ends a reply
    eos: u32,
    cfg: FakeConfig,
    live: Vec<u32>,
    snap: Vec<u32>,
    slots: HashMap<String, Vec<u32>>,
    cancel: Arc<AtomicBool>,
    mask: Option<Box<dyn TokenMask>>,
    /// tokens the KV rows hold
    kv: Vec<u32>,
    checkpoints: HashMap<String, Vec<u32>>,
    next_checkpoints: Vec<(usize, String)>,
    saved: Vec<(String, u64)>,
    /// selected sequence; the others parked
    sel: usize,
    parked: Vec<FakeSeq>,
    tasks: Vec<Option<FakeTask>>,
    /// KV rows reserved per sequence (`reserve`)
    res: Vec<usize>,
    /// KV swapped out per sequence (`swap_out`): back on its next `reserve`
    swapped: Vec<bool>,
    /// the beyond-RAM sequence (`FakeConfig::long_tokens`)
    long: Option<usize>,
    /// the tokens before and of the next generation's first chunk (`prefill_soon`), checked when it starts
    soon: Option<(Vec<u32>, Vec<u32>)>,
    /// the images of the next generation's prompt (`set_images`)
    images: Vec<Arc<crate::vision::PromptImage>>,
    /// per sequence: used once (`FakeConfig::lazy`: the others are cold)
    warm: Vec<bool>,
}

impl FakeBackend {
    /// The token the image keys stand for in the dialect's prompt.
    fn pad(&self) -> u32 {
        self.cfg.dialect.image_tokens().map_or(0, |t| t.pad)
    }

    pub fn new(tok: Arc<Tok>, cfg: FakeConfig) -> Self {
        tracing::info!("fake model ready (no weights)");
        let n = cfg.seqs.max(1);
        let eos = match &cfg.dialect {
            Dialect::Qwen4 => QWEN_EOS,
            Dialect::Muse(ids) => ids.eos.last().copied().unwrap_or(0),
        };
        Self {
            tok,
            eos,
            cfg,
            live: vec![],
            snap: vec![],
            slots: HashMap::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            mask: None,
            kv: vec![],
            checkpoints: HashMap::new(),
            next_checkpoints: vec![],
            saved: vec![],
            sel: 0,
            parked: (0..n).map(|_| FakeSeq::default()).collect(),
            tasks: (0..n).map(|_| None).collect(),
            res: vec![0; n],
            swapped: vec![false; n],
            long: None,
            soon: None,
            images: Vec::new(),
            warm: (0..n).map(|i| i == 0).collect(),
        }
    }

    /// A unit of work of the selected sequence that began at `began` (MICRINF_FAKE_UNITS).
    fn log_unit(&self, kind: &str, began: Instant) {
        if self.cfg.units {
            self.log(json!({"cmd": "unit", "seq": self.sel, "kind": kind, "ms": began.elapsed().as_secs_f64() * 1e3}));
        }
    }

    fn log(&self, v: Value) {
        if let Some(p) = &self.cfg.log {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                // (one write: a test may read the file meanwhile)
                let _ = f.write_all(format!("{v}\n").as_bytes());
            }
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Ok(false): the KV pool cannot give the selected sequence `tokens` rows.
    fn grow(&mut self, tokens: usize) -> bool {
        self.warm[self.sel] = true;
        if self.long == Some(self.sel) {
            // the whole pool is its page cache, the context on the "SSD"
            return tokens <= self.cfg.long_tokens;
        }
        if self.swapped[self.sel] {
            // swapped out: its rows come back first (as the Metal engine's reserve)
            let rows = self.kv.len().max(tokens);
            self.swapped[self.sel] = false;
            if !self.grow(rows) {
                self.swapped[self.sel] = true;
                return false;
            }
            self.log(json!({"cmd": "swap_in", "seq": self.sel, "rows": self.kv.len()}));
            return true;
        }
        let tokens = tokens.min(self.cfg.kv_tokens);
        if self.cfg.kv_tokens == 0 || tokens <= self.res[self.sel] {
            return true;
        }
        let others: usize = (0..self.res.len()).filter(|&i| i != self.sel).map(|i| self.res[i]).sum();
        let want = tokens.div_ceil(256) * 256;
        if others + want <= self.cfg.kv_tokens {
            self.res[self.sel] = want;
            true
        } else if others + tokens <= self.cfg.kv_tokens {
            self.res[self.sel] = tokens;
            true
        } else {
            false
        }
    }

    /// Before a generation that needs `need` tokens: as the Metal engine's `long_switch` (backend.rs), the selected
    /// sequence turns long when `need` does not fit the pool (every other sequence must hold no KV), and a long one
    /// with an empty context that fits again ends.
    fn long_switch(&mut self, need: usize) -> Result<()> {
        let pool = self.cfg.kv_tokens;
        if self.cfg.long_tokens == 0 || pool == 0 {
            return Ok(());
        }
        if self.long == Some(self.sel) {
            if need <= pool && self.live.is_empty() {
                self.long = None;
                self.res[self.sel] = 0;
                self.log(json!({"cmd": "long_off", "seq": self.sel}));
            }
            return Ok(());
        }
        if need <= pool {
            return Ok(());
        }
        if need > self.cfg.long_tokens {
            bail!("context full: {need} > {} (long context limit)", self.cfg.long_tokens);
        }
        if (0..self.res.len()).any(|i| i != self.sel && self.res[i] > 0) {
            bail!("long context: other sequences hold KV pages (they must be released first)");
        }
        self.long = Some(self.sel);
        // the whole pool is its page cache
        self.res[self.sel] = pool;
        self.log(json!({"cmd": "long_on", "seq": self.sel, "need": need}));
        Ok(())
    }

    fn cancel_prefill(&mut self, t: &FakeTask) -> End {
        // state unknown after a cancelled prefill (the server's cache invalidates it)
        self.live.clear();
        self.snap.clear();
        self.kv.clear();
        self.log(json!({"cmd": "end", "reason": "cancelled", "n_gen": 0}));
        End {
            reason: EndReason::Cancelled,
            n_prompt: t.ids.len(),
            n_gen: 0,
            prefill_s: t.t0.elapsed().as_secs_f64(),
            decode_s: 0.0,
            context: 0,
            timing: None,
        }
    }

    /// The end of the prefill: checkpoints, live / snap, the reply.
    fn finish_prefill(&mut self, t: &mut FakeTask) -> Result<()> {
        for (at, name) in std::mem::take(&mut t.cps) {
            if at > 0 && at < t.ids.len() {
                let mut c = self.live.clone();
                c.extend_from_slice(&t.ids[..at]);
                self.log(json!({"cmd": "checkpoint", "name": name, "at": c.len()}));
                self.checkpoints.insert(name.clone(), c);
                self.saved.push((name, CHECKPOINT_BYTES));
            }
        }
        self.live.extend_from_slice(&t.ids);
        self.snap = self.live.clone();
        {
            let _p = micrinf_engine::stats::prefill_scope();
            fake_stats(&t.ids);
        }
        t.prefill_s = t.t0.elapsed().as_secs_f64();
        let prompt = self.tok.decode(&crate::vision::prompt::real_ids(&self.live, self.pad()));
        t.fail = prompt.contains("FAKE_FAIL");
        if prompt.contains("FAKE_PANIC") {
            panic!("fake panic");
        }
        let mut gen_ids = Vec::new();
        for piece in choose_reply_of(&self.cfg.dialect, &prompt).split(SPLIT) {
            gen_ids.extend(self.tok.encode(piece)?);
        }
        // banned tokens have probability 0: left out of the reply (the once token after its first use)
        let mut once_used = false;
        let s = &t.s;
        gen_ids.retain(|&x| {
            let once = s.ban.once == Some(x);
            let keep = !s.ban.ids.contains(&x) && !(once && once_used);
            once_used |= once;
            keep
        });
        gen_ids.push(self.eos);
        t.gen_ids = Some(gen_ids);
        t.t1 = Some(Instant::now());
        // as the engine: no loop stop in constrained generations
        t.history = (self.cfg.loop_stop && t.s.repeat.loop_stop > 0 && t.mask.is_none())
            .then(micrinf_engine::engine::repeat::History::default);
        Ok(())
    }

    fn end_task(&mut self, t: FakeTask, cancelled: bool) -> End {
        let emitted = &t.emitted;
        let n = emitted.len();
        let reason = if cancelled {
            EndReason::Cancelled
        } else if t.looped {
            EndReason::Loop
        } else if emitted.last() == Some(&self.eos) {
            EndReason::Eos
        } else {
            EndReason::Length
        };
        if n > 1 {
            self.live.extend_from_slice(&emitted[..n - 1]);
        }
        self.kv = self.live.clone();
        self.log(json!({"cmd": "end", "reason": reason.as_str(), "n_gen": n}));
        End {
            reason,
            n_prompt: t.ids.len(),
            n_gen: n,
            prefill_s: t.prefill_s,
            decode_s: t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64()),
            context: self.live.len(),
            timing: None,
        }
    }

    /// Runs the selected sequence's task: units (prefill chunk / one token) until it ends, the quota is used or
    /// `cancel()`.
    fn run_task(
        &mut self,
        quota: &Quota,
        cancel: &dyn Fn(&Self) -> bool,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<RunOut> {
        let Some(mut t) = self.tasks[self.sel].take() else { bail!("no generation on sequence {}", self.sel) };
        let mut units = 0;
        loop {
            let began = Instant::now();
            let stop = quota.cancel || cancel(self);
            if t.gen_ids.is_none() {
                // prefill: chunks of 2048 (or the quota's) rows
                let rows = if quota.prefill_rows > 0 { quota.prefill_rows } else { 2048 };
                let n = t.ids.len();
                let s1 = (t.done + rows).min(n);
                if stop {
                    return Ok(RunOut::Done(self.cancel_prefill(&t)));
                }
                if !self.grow(self.live.len() + s1) {
                    self.tasks[self.sel] = Some(t);
                    return Ok(RunOut::Blocked { need: self.live.len() + s1 });
                }
                // one chunk delay per (partial) chunk of 2048 rows, scaled for smaller chunks
                std::thread::sleep(self.cfg.chunk_delay.mul_f64(rows.min(2048) as f64 / 2048.0));
                if stop || cancel(self) {
                    return Ok(RunOut::Done(self.cancel_prefill(&t)));
                }
                t.done = s1;
                self.log_unit("chunk", began);
                if s1 < n {
                    on_event(GenEvent::Progress(s1, n));
                } else {
                    self.finish_prefill(&mut t)?;
                    for (n, b) in self.saved.clone() {
                        on_event(GenEvent::Checkpoint(n, b));
                    }
                }
            } else {
                // the first token comes out of the prefill pass: a cancel stops after at least one token
                if stop && !t.emitted.is_empty() {
                    if t.late >= self.cfg.overshoot {
                        return Ok(RunOut::Done(self.end_task(t, true)));
                    }
                    // (the engine's step that read the flag late: these tokens still come)
                    t.late += 1;
                }
                if !self.grow(self.live.len() + t.emitted.len() + 1) {
                    let need = self.live.len() + t.emitted.len() + 1;
                    self.tasks[self.sel] = Some(t);
                    return Ok(RunOut::Blocked { need });
                }
                std::thread::sleep(self.cfg.token_delay);
                if !t.emitted.is_empty() && self.cfg.overshoot == 0 && cancel(self) {
                    return Ok(RunOut::Done(self.end_task(t, true)));
                }
                // as a cancel flag noticed during the step: the token in progress is not emitted (a scheduler
                // that set the yield flag for a cancel ends the generation with the next call)
                if !t.emitted.is_empty() && quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)) {
                    self.tasks[self.sel] = Some(t);
                    return Ok(RunOut::Yield);
                }
                if t.fail && t.emitted.len() == 2 {
                    self.log(json!({"cmd": "end", "reason": "error"}));
                    bail!("command buffer status Error: Insufficient Memory (fake)");
                }
                let want = t.gen_ids.as_ref().and_then(|g| g.get(t.emitted.len()).copied()).unwrap_or(self.eos);
                let x = match t.mask.as_mut().and_then(|m| m.allowed()) {
                    Some(a) if (a.get(want as usize / 32).copied().unwrap_or(0) >> (want % 32)) & 1 == 0 => {
                        let first = a.iter().position(|&w| w != 0).unwrap_or(self.eos as usize / 32);
                        (first * 32) as u32 + a.get(first).map(|w| w.trailing_zeros()).unwrap_or(self.eos % 32)
                    }
                    _ => want,
                };
                if let Some(m) = t.mask.as_mut() {
                    m.push(x);
                }
                self.log_unit("token", began);
                on_event(GenEvent::Token(x));
                fake_stats(&[x]);
                t.emitted.push(x);
                if let Some(h) = t.history.as_mut().filter(|_| x != self.eos) {
                    h.push(x, self.tok.decode(&[x]).as_bytes());
                    if let Some(p) = h.looped(t.s.repeat.loop_stop) {
                        eprintln!(
                            "loop stop: the response ends in a {p}-token pattern repeated {} times",
                            t.s.repeat.loop_stop
                        );
                        t.looped = true;
                    }
                }
                if t.looped || t.emitted.len() >= t.max_new as usize || x == self.eos {
                    return Ok(RunOut::Done(self.end_task(t, false)));
                }
            }
            units += 1;
            if (quota.units > 0 && units >= quota.units)
                || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            {
                self.tasks[self.sel] = Some(t);
                return Ok(RunOut::Yield);
            }
        }
    }
}

impl Backend for FakeBackend {
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        self.start(from, ids, max_new, s)?;
        match self.run_task(&Quota::default(), &|me: &Self| me.cancelled(), on_event)? {
            RunOut::Done(e) => Ok(e),
            r => bail!("fake: generation stopped: {r:?}"),
        }
    }

    fn sequences(&self) -> usize {
        self.parked.len()
    }

    /// (Muse Glimmer's engine has no work units: its fake runs through the plain worker too)
    fn stepwise(&self) -> bool {
        !matches!(self.cfg.dialect, Dialect::Muse(_))
    }

    fn select(&mut self, seq: usize) -> Result<()> {
        if seq >= self.parked.len() {
            bail!("sequence {seq} of {}", self.parked.len());
        }
        if seq != self.sel && self.long.is_some() {
            bail!("sequence {} is beyond RAM (SSD tier): release it before selecting sequence {seq}", self.sel);
        }
        if seq != self.sel {
            let p = &mut self.parked[self.sel];
            p.live = std::mem::take(&mut self.live);
            p.snap = std::mem::take(&mut self.snap);
            p.kv = std::mem::take(&mut self.kv);
            let q = std::mem::take(&mut self.parked[seq]);
            self.live = q.live;
            self.snap = q.snap;
            self.kv = q.kv;
            self.sel = seq;
            self.log(json!({"cmd": "select", "seq": seq}));
        }
        Ok(())
    }

    fn start(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling) -> Result<()> {
        self.warm[self.sel] = true;
        let from_s = if from == From::Snap { "snap" } else { "live" };
        let mut opts = vec![
            format!("temp={}", s.temperature),
            format!("top_p={}", s.top_p),
            format!("top_k={}", s.top_k),
            format!("presence={}", s.presence_penalty),
            format!("dry={}/{}/{}", s.repeat.multiplier, s.repeat.base, s.repeat.allowed_len),
            format!("loop_stop={}", s.repeat.loop_stop),
        ];
        if let Some(seed) = s.seed {
            opts.push(format!("seed={seed}"));
        }
        self.log(json!({"cmd": "gen", "from": from_s, "max_new": max_new, "n_ids": ids.len(), "ids": ids,
                        "opts": opts, "ban": s.ban.ids, "ban_once": s.ban.once, "seq": self.sel,
                        "live_before": self.live.len(), "snap_before": self.snap.len()}));
        let cps = std::mem::take(&mut self.next_checkpoints);
        self.saved.clear();
        if ids.is_empty() {
            bail!("gen needs at least one id");
        }
        // every image key of the prompt belongs to an image the backend was given (as a real engine needs for the rows)
        let images = std::mem::take(&mut self.images);
        if let Some(k) =
            ids.iter().find(|&&k| crate::vision::prompt::is_key(k) && !images.iter().any(|i| i.keys.contains(&k)))
        {
            bail!("fake: image key {k:#x} without its image");
        }
        if !images.is_empty() {
            let n = |i: &crate::vision::PromptImage| ids.iter().filter(|k| i.keys.contains(k)).count();
            self.log(json!({"cmd": "images", "pads": images.iter().map(|i| i.pads()).collect::<Vec<_>>(),
                            "pads_in_ids": images.iter().map(|i| n(i)).collect::<Vec<_>>(),
                            "grids": images.iter().map(|i| [i.grid.h, i.grid.w]).collect::<Vec<_>>()}));
        }
        if from == From::Snap {
            self.live = self.snap.clone();
            self.kv = kv_write(&self.kv, &self.snap);
        }
        if let Some((before, first)) = self.soon.take() {
            // (a backend would have read the wrong rows)
            if self.live != before || !ids.starts_with(&first) {
                bail!("fake: the generation is not the one prefill_soon named");
            }
        }
        self.long_switch(self.live.len() + ids.len() + max_new as usize)?;
        self.tasks[self.sel] = Some(FakeTask {
            ids: ids.to_vec(),
            max_new,
            s: s.clone(),
            mask: self.mask.take(),
            cps,
            done: 0,
            gen_ids: None,
            emitted: vec![],
            fail: false,
            history: None,
            looped: false,
            late: 0,
            t0: Instant::now(),
            t1: None,
            prefill_s: 0.0,
        });
        Ok(())
    }

    fn run(&mut self, seq: usize, quota: Quota, on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        self.select(seq)?;
        let r = self.run_task(&quota, &|_| false, on_event);
        if r.is_err() {
            self.tasks[seq] = None;
        }
        r
    }

    fn prefill_soon(&mut self, before: &[u32], ids: &[u32], _rows: usize) {
        self.soon = Some((before.to_vec(), ids.to_vec()));
    }

    fn reserve(&mut self, tokens: usize) -> Result<bool> {
        Ok(self.grow(tokens))
    }

    fn merged(&self) -> bool {
        // MICRINF_MERGED=0: interleaved single-sequence units only (as the Metal engine)
        std::env::var("MICRINF_MERGED").map_or(true, |v| v != "0")
    }

    /// One token of each sequence (one unit each); logged as one `merged` command.
    fn run_merged(&mut self, seqs: &[usize], on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        self.log(json!({"cmd": "merged", "seqs": seqs}));
        let mut out = Vec::new();
        for &q in seqs {
            self.select(q)?;
            let quota = Quota { units: 1, ..Quota::default() };
            let r = self.run_task(&quota, &|_| false, &mut |e| on_event(q, e));
            if r.is_err() {
                self.tasks[q] = None;
            }
            out.push(r?);
        }
        Ok(out)
    }

    fn swap_out(&mut self) -> Result<bool> {
        if self.long == Some(self.sel)
            || !self.cfg.swap
            || self.parked.len() < 2
            || self.res[self.sel] == 0
            || self.kv.is_empty()
        {
            return Ok(false);
        }
        self.log(json!({"cmd": "swap_out", "seq": self.sel, "rows": self.kv.len()}));
        self.res[self.sel] = 0;
        self.swapped[self.sel] = true;
        Ok(true)
    }

    fn arithmetic(&self) -> &str {
        &self.cfg.arithmetic
    }

    fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        if self.kv.is_empty() {
            return Ok(None);
        }
        self.log(json!({"cmd": "persist", "seq": self.sel, "rows": self.kv.len()}));
        let s: Vec<String> = self.kv.iter().map(|t| t.to_string()).collect();
        std::fs::write(path.with_extension("fake"), s.join(","))?;
        Ok(Some(self.kv.len() as u64 * 4))
    }

    fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        let Ok(s) = std::fs::read_to_string(path.with_extension("fake")) else { return Ok(None) };
        let ids: Vec<u32> = s.split(',').filter_map(|x| x.parse().ok()).collect();
        self.live.clear();
        self.snap.clear();
        self.kv.clear();
        if ids.is_empty() || !self.grow(ids.len() + 1) {
            return Ok(None);
        }
        self.log(json!({"cmd": "load_persisted", "seq": self.sel, "rows": ids.len()}));
        self.live = ids.clone();
        self.kv = ids;
        Ok(Some(self.kv.len()))
    }

    fn release(&mut self) -> Result<()> {
        if self.long == Some(self.sel) {
            self.long = None;
            self.log(json!({"cmd": "long_off", "seq": self.sel}));
        }
        self.swapped[self.sel] = false;
        self.log(json!({"cmd": "release", "seq": self.sel}));
        self.live.clear();
        self.snap.clear();
        self.kv.clear();
        self.tasks[self.sel] = None;
        self.res[self.sel] = 0;
        Ok(())
    }

    fn pool(&self) -> Option<PoolStatus> {
        let seqs = (0..self.parked.len())
            .map(|i| (self.res[i], if i == self.sel { self.live.len() } else { self.parked[i].live.len() }))
            .collect();
        Some(PoolStatus {
            capacity: self.cfg.kv_tokens,
            seqs,
            long: self.long,
            long_max: if self.cfg.kv_tokens > 0 { self.cfg.long_tokens } else { 0 },
            cold: if self.cfg.lazy { self.warm.iter().map(|w| !w).collect() } else { Vec::new() },
            ..Default::default()
        })
    }
    fn save(&mut self, name: &str) -> Result<()> {
        if self.swapped[self.sel] {
            // its rows come back first (as in the Metal and CUDA engines)
            let rows = self.live.len() + 1;
            if !self.grow(rows) {
                bail!("save {name}: no room for the swapped-out sequence {}", self.sel);
            }
        }
        self.log(json!({"cmd": "save", "name": name, "live": self.live.len()}));
        self.slots.insert(name.to_string(), self.live.clone());
        Ok(())
    }

    fn load(&mut self, name: &str) -> Result<()> {
        self.log(json!({"cmd": "load", "name": name}));
        match self.slots.get(name) {
            Some(s) => {
                self.live = s.clone();
                self.kv = kv_write(&self.kv, s);
                Ok(())
            }
            None => bail!("no such slot {name}"),
        }
    }

    fn set_checkpoints(&mut self, at: Vec<(usize, String)>) -> Result<()> {
        self.next_checkpoints = at;
        Ok(())
    }

    fn take_checkpoints(&mut self) -> Vec<(String, u64)> {
        std::mem::take(&mut self.saved)
    }

    fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        let src = match &kv {
            KvSource::Live => "live".to_string(),
            KvSource::Slot(n) => format!("slot:{n}"),
            KvSource::Snap => "snap".to_string(),
            KvSource::Seq(n) => format!("seq:{n}"),
        };
        self.log(json!({"cmd": "load_checkpoint", "name": name, "kv": src}));
        let Some(cp) = self.checkpoints.get(name).cloned() else { bail!("no such checkpoint {name}") };
        let rows = match &kv {
            KvSource::Live => Some(&self.kv),
            KvSource::Slot(n) => self.slots.get(n),
            KvSource::Snap => Some(&self.snap),
            KvSource::Seq(n) if *n == self.sel => None,
            KvSource::Seq(n) => self.parked.get(*n).map(|p| &p.kv),
        };
        if !rows.map(|r| r.len() >= cp.len() && r[..cp.len()] == cp[..]).unwrap_or(false) {
            bail!("checkpoint {name}: the KV source {src} does not hold its {} tokens", cp.len());
        }
        self.kv = kv_write(&self.kv, &cp);
        self.live = cp;
        Ok(())
    }

    fn drop_slot(&mut self, name: &str) -> Result<()> {
        self.log(json!({"cmd": "drop", "name": name}));
        self.slots.remove(name);
        self.checkpoints.remove(name);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.log(json!({"cmd": "reset"}));
        self.live.clear();
        self.snap.clear();
        self.kv.clear();
        Ok(())
    }

    fn set_mask(&mut self, mask: Box<dyn TokenMask>) -> Result<()> {
        self.mask = Some(mask);
        Ok(())
    }

    fn set_images(&mut self, images: Vec<Arc<crate::vision::PromptImage>>) -> Result<()> {
        self.images = images;
        Ok(())
    }

    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(self.cancel.clone())
    }

    /// As the engine: live kept (its KV rows only), what no longer fits dropped; no capacity is enforced otherwise.
    fn resize(&mut self, tokens: usize) -> Result<Resized> {
        let cap = tokens.div_ceil(2048) * 2048;
        self.log(json!({"cmd": "resize", "capacity": cap, "live": self.live.len()}));
        let most = self.parked.iter().map(|p| p.live.len()).chain([self.live.len()]).max().unwrap_or(0);
        if cap == 0 || cap < most {
            bail!("capacity {cap} is below the {most} tokens of the live context");
        }
        self.kv.truncate(self.live.len());
        if self.snap.len() > cap {
            self.snap.clear();
        }
        self.slots.retain(|_, s| s.len() <= cap);
        self.checkpoints.retain(|_, c| c.len() <= cap);
        Ok(Resized { capacity: cap, kept: self.live.len(), seconds: 0.0 })
    }
}
