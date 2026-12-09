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
//! With effort off (prompt ends in `<think></think>`) the reasoning part is cut off. The reply is tokenized in pieces
//! split at `~|~` (removed), which gives the non-canonical tokens a sampled reply may have (e.g. `wonder~|~ful`).
//! Tokens the request bans (`Sampling::ban`) are left out. EOS (248046) is appended.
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
//! MICRINF_FAKE_LOOP_STOP.
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde_json::{json, Value};

use crate::backend::{Backend, End, EndReason, From, GenEvent, KvSource, Resized, Sampling, TokenMask};
use crate::tokenizer::Tok;

const EOS: u32 = 248046;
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
    pub log: Option<PathBuf>,
    pub token_delay: Duration,
    pub chunk_delay: Duration,
    /// apply the loop stop (`Sampling::repeat`)
    pub loop_stop: bool,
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
                _ => {}
            }
        }
        c
    }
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
    if prompt.ends_with("<think></think>") {
        if let Some(i) = reply.find("</think>") {
            reply = reply[i + "</think>".len()..].to_string();
        }
    }
    reply
}

pub struct FakeBackend {
    tok: Arc<Tok>,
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
}

impl FakeBackend {
    pub fn new(tok: Arc<Tok>, cfg: FakeConfig) -> Self {
        tracing::info!("fake model ready (no weights)");
        Self {
            tok,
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
        }
    }

    fn log(&self, v: Value) {
        if let Some(p) = &self.cfg.log {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                let _ = writeln!(f, "{v}");
            }
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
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
                        "opts": opts, "ban": s.ban.ids, "ban_once": s.ban.once,
                        "live_before": self.live.len(), "snap_before": self.snap.len()}));
        let cps = std::mem::take(&mut self.next_checkpoints);
        self.saved.clear();
        if ids.is_empty() {
            bail!("gen needs at least one id");
        }
        if from == From::Snap {
            self.live = self.snap.clone();
            self.kv = kv_write(&self.kv, &self.snap);
        }
        let t0 = Instant::now();
        let cancel_prefill = |me: &mut Self| {
            // state unknown after a cancelled prefill (the server's cache invalidates it)
            me.live.clear();
            me.snap.clear();
            me.kv.clear();
            me.log(json!({"cmd": "end", "reason": "cancelled", "n_gen": 0}));
            End {
                reason: EndReason::Cancelled,
                n_prompt: ids.len(),
                n_gen: 0,
                prefill_s: t0.elapsed().as_secs_f64(),
                decode_s: 0.0,
                context: 0,
            }
        };
        for done in (2048..ids.len()).step_by(2048) {
            std::thread::sleep(self.cfg.chunk_delay);
            if self.cancelled() {
                return Ok(cancel_prefill(self));
            }
            on_event(GenEvent::Progress(done, ids.len()));
        }
        std::thread::sleep(self.cfg.chunk_delay);
        if self.cancelled() {
            return Ok(cancel_prefill(self));
        }
        for (at, name) in cps {
            if at > 0 && at < ids.len() {
                let mut t = self.live.clone();
                t.extend_from_slice(&ids[..at]);
                self.log(json!({"cmd": "checkpoint", "name": name, "at": t.len()}));
                self.checkpoints.insert(name.clone(), t);
                self.saved.push((name, CHECKPOINT_BYTES));
            }
        }
        self.live.extend_from_slice(ids);
        self.snap = self.live.clone();
        {
            let _p = micrinf_engine::stats::prefill_scope();
            fake_stats(ids);
        }
        let prefill_s = t0.elapsed().as_secs_f64();
        let prompt = self.tok.decode(&self.live);
        let fail = prompt.contains("FAKE_FAIL");
        if prompt.contains("FAKE_PANIC") {
            panic!("fake panic");
        }
        let mut gen_ids = Vec::new();
        for piece in choose_reply(&prompt).split(SPLIT) {
            gen_ids.extend(self.tok.encode(piece)?);
        }
        // banned tokens have probability 0: left out of the reply (the once token after its first use)
        let mut once_used = false;
        gen_ids.retain(|&t| {
            let once = s.ban.once == Some(t);
            let keep = !s.ban.ids.contains(&t) && !(once && once_used);
            once_used |= once;
            keep
        });
        gen_ids.push(EOS);
        let t1 = Instant::now();
        let mut mask = self.mask.take();
        let mut emitted = Vec::new();
        let mut cancelled = false;
        // as the engine: no loop stop in constrained generations
        let mut history = (self.cfg.loop_stop && s.repeat.loop_stop > 0 && mask.is_none())
            .then(micrinf_engine::engine::repeat::History::default);
        let mut looped = false;
        while emitted.len() < max_new as usize && emitted.last() != Some(&EOS) {
            std::thread::sleep(self.cfg.token_delay);
            // the first token comes out of the prefill pass: a cancel stops after at least one token
            if !emitted.is_empty() && self.cancelled() {
                cancelled = true;
                break;
            }
            if fail && emitted.len() == 2 {
                self.log(json!({"cmd": "end", "reason": "error"}));
                bail!("command buffer status Error: Insufficient Memory (fake)");
            }
            let want = gen_ids.get(emitted.len()).copied().unwrap_or(EOS);
            let t = match mask.as_mut().and_then(|m| m.allowed()) {
                Some(a) if (a.get(want as usize / 32).copied().unwrap_or(0) >> (want % 32)) & 1 == 0 => {
                    let first = a.iter().position(|&w| w != 0).unwrap_or(EOS as usize / 32);
                    (first * 32) as u32 + a.get(first).map(|w| w.trailing_zeros()).unwrap_or(EOS % 32)
                }
                _ => want,
            };
            if let Some(m) = mask.as_mut() {
                m.push(t);
            }
            on_event(GenEvent::Token(t));
            fake_stats(&[t]);
            emitted.push(t);
            if let Some(h) = history.as_mut().filter(|_| t != EOS) {
                h.push(t, self.tok.decode(&[t]).as_bytes());
                if let Some(p) = h.looped(s.repeat.loop_stop) {
                    eprintln!(
                        "loop stop: the response ends in a {p}-token pattern repeated {} times",
                        s.repeat.loop_stop
                    );
                    looped = true;
                    break;
                }
            }
        }
        let n = emitted.len();
        let reason = if cancelled {
            EndReason::Cancelled
        } else if looped {
            EndReason::Loop
        } else if emitted.last() == Some(&EOS) {
            EndReason::Eos
        } else {
            EndReason::Length
        };
        if n > 1 {
            self.live.extend_from_slice(&emitted[..n - 1]);
        }
        self.kv = self.live.clone();
        self.log(json!({"cmd": "end", "reason": reason.as_str(), "n_gen": n}));
        Ok(End {
            reason,
            n_prompt: ids.len(),
            n_gen: n,
            prefill_s,
            decode_s: t1.elapsed().as_secs_f64(),
            context: self.live.len(),
        })
    }

    fn save(&mut self, name: &str) -> Result<()> {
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
        };
        self.log(json!({"cmd": "load_checkpoint", "name": name, "kv": src}));
        let Some(cp) = self.checkpoints.get(name).cloned() else { bail!("no such checkpoint {name}") };
        let rows = match &kv {
            KvSource::Live => Some(&self.kv),
            KvSource::Slot(n) => self.slots.get(n),
            KvSource::Snap => Some(&self.snap),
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

    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(self.cancel.clone())
    }

    /// As the engine: live kept (its KV rows only), what no longer fits dropped; no capacity is enforced otherwise.
    fn resize(&mut self, tokens: usize) -> Result<Resized> {
        let cap = tokens.div_ceil(2048) * 2048;
        self.log(json!({"cmd": "resize", "capacity": cap, "live": self.live.len()}));
        if cap == 0 || cap < self.live.len() {
            bail!("capacity {cap} is below the {} tokens of the live context", self.live.len());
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
