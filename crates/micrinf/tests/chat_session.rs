//! The chat session logic (no terminal) driving the in-process fake model over several turns: checks that only
//! the prompt remainder is sent each turn (prefix reuse through the live / snap state), cancel and compaction.
#[path = "../../micrinf-server/tests/common/mod.rs"]
mod common;

/// Session settings with thinking on (the default effort is off; most tests exercise the thinking path).
fn thinking() -> micrinf::chat::session::SessionConfig {
    micrinf::chat::session::SessionConfig { effort: "high".into(), ..Default::default() }
}

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;

use micrinf::chat::command::{self, Outcome};
use micrinf::chat::session::{done_line, live_line, Phase, Role, Session, SessionConfig, SessionEvent, TurnStats};
use micrinf_server::fake::FakeConfig;
use micrinf_server::template::ChatTemplate;
use micrinf_server::tokenizer::Tok;

struct Fake {
    session: Session,
    log: PathBuf,
}

impl Fake {
    fn start(name: &str, env: &[&str], cfg: SessionConfig) -> Fake {
        let log = std::env::temp_dir().join(format!("micrinf-{}-{name}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&log);
        let tok = Arc::new(Tok::load(&common::tokenizer_json()).unwrap());
        let tpl = Arc::new(ChatTemplate::load(&common::chat_template()).unwrap());
        // per-test settings without touching this process's env
        let mut pairs: Vec<String> = vec![format!("MICRINF_FAKE_LOG={}", log.display())];
        pairs.extend(env.iter().map(|s| s.to_string()));
        let fake = FakeConfig::from_pairs(&pairs.iter().map(String::as_str).collect::<Vec<_>>());
        let session = Session::spawn_fake(tok, tpl, fake, cfg, 0);
        Fake { session, log }
    }

    /// Commands the fake received (without its `end` records).
    fn runner_log(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.log)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|c| c["cmd"] != "end")
            .collect()
    }

    fn gens(&self) -> Vec<Value> {
        self.runner_log().into_iter().filter(|c| c["cmd"] == "gen").collect()
    }

    fn turn(&mut self, text: &str) -> (TurnStats, Vec<SessionEvent>) {
        self.session.submit(text).unwrap();
        let evs = self.session.wait_turn();
        match evs.last() {
            Some(SessionEvent::Finished { stats, .. }) => (stats.clone(), evs),
            other => panic!("turn did not finish: {other:?} ({evs:?})"),
        }
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.session.shutdown(std::time::Duration::from_secs(5));
        let _ = std::fs::remove_file(&self.log);
    }
}

#[test]
fn three_turns_reuse_the_prefix() {
    let mut f =
        Fake::start("3turns", &[], SessionConfig { system: Some("You are a helpful assistant.".into()), ..thinking() });
    f.session.wait_ready().unwrap();

    // turn 1: reasoning + an answer with a code block
    let (s1, evs) =
        f.turn("Show code. FAKE_REPLY<<I will show a snippet.</think>Here:\n\n```rust\nfn main() {}\n```>>");
    assert!(evs.iter().any(|e| matches!(e, SessionEvent::Thinking(_))));
    assert!(evs.iter().any(|e| matches!(e, SessionEvent::AnswerStarted)));
    let a1 = &f.session.messages[1];
    assert_eq!(a1.role, Role::Assistant);
    assert_eq!(a1.reasoning, "I will show a snippet.");
    assert_eq!(a1.content(), "Here:\n\n```rust\nfn main() {}\n```");
    assert_eq!(a1.thinking_tokens, f.session.tokenizer().encode("I will show a snippet.</think>").unwrap().len());
    assert!(!a1.interrupted && !a1.truncated && a1.in_history);
    assert_eq!((s1.base.as_str(), s1.reused, s1.sent), ("reset", 0, s1.prompt_tokens));
    assert!(s1.gen_tokens > 5 && s1.context == s1.prompt_tokens + s1.gen_tokens - 1);

    // turn 2: the runner's live state (prompt + reply, EOS excluded) is reused; only the new user turn is sent
    let (s2, _) = f.turn("hello");
    assert_eq!(f.session.messages[3].content(), "Hello! How can I help?");
    assert_eq!((s2.base.as_str(), s2.reused), ("live", s1.context));
    assert_eq!(s2.sent, s2.prompt_tokens - s1.context);
    assert!(s2.sent < 20, "sent {} of {}", s2.sent, s2.prompt_tokens);
    let (prompt, in_thinking) = f.session.render_prompt().unwrap();
    assert!(in_thinking);
    assert!(prompt.starts_with(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    ));
    assert!(prompt.contains("<|im_start|>assistant\n<think>I will show a snippet.</think>Here:"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
    assert_eq!(f.session.context_used, s2.context);
    assert_eq!(f.session.history_stats.len(), 2);

    // turn 3: again only the remainder
    let (s3, _) = f.turn("Thanks! FAKE_REPLY<<Wrap up.</think>You're welcome.>>");
    assert_eq!(f.session.messages[5].content(), "You're welcome.");
    assert_eq!((s3.base.as_str(), s3.reused), ("live", s2.context));
    assert!(s3.sent < 40, "sent {} of {}", s3.sent, s3.prompt_tokens);

    // what the runner actually received
    let gens = f.gens();
    assert_eq!(gens.len(), 3);
    let got: Vec<(String, u64, u64)> = gens
        .iter()
        .map(|g| {
            (g["from"].as_str().unwrap().to_string(), g["n_ids"].as_u64().unwrap(), g["live_before"].as_u64().unwrap())
        })
        .collect();
    assert_eq!(
        got,
        vec![
            ("live".into(), s1.prompt_tokens as u64, 0),
            ("live".into(), s2.sent as u64, s1.context as u64),
            ("live".into(), s3.sent as u64, s2.context as u64),
        ]
    );
    // sampling options are passed (thinking defaults: temperature 0.6 -> a seed)
    let opts: Vec<&str> = gens[0]["opts"].as_array().unwrap().iter().map(|o| o.as_str().unwrap()).collect();
    assert!(
        opts.contains(&"temp=0.6")
            && opts.contains(&"top_p=0.95")
            && opts.contains(&"top_k=20")
            && opts.contains(&"presence=0")
    );
    assert!(opts.iter().any(|o| o.starts_with("seed=")));
    assert!(!f.runner_log().iter().any(|c| c["cmd"] == "reset"));

    // the remainder sent in turn 3 decodes to exactly: end of reply 2 + user turn 3 + generation prompt
    let ids: Vec<u32> = gens[2]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let tok = f.session.tokenizer();
    assert_eq!(
        tok.decode(&ids),
        "<|im_end|>\n<|im_start|>user\nThanks! FAKE_REPLY<<Wrap up.</think>You're welcome.>><|im_end|>\n<|im_start|>assistant\n<think>"
    );

    // /stats, /save, /reset through the shared command layer
    let Outcome::Notice(stats) = command::execute(&mut f.session, command::parse("/stats").unwrap().unwrap(), None)
    else {
        panic!()
    };
    assert!(stats.contains("\nall: 3 turns | "), "{stats}");
    let md_path = std::env::temp_dir().join(format!("micrinf-{}-export.md", std::process::id()));
    let cmd = command::parse(&format!("/save {}", md_path.display())).unwrap().unwrap();
    assert!(matches!(command::execute(&mut f.session, cmd, None), Outcome::Notice(_)));
    let md = std::fs::read_to_string(&md_path).unwrap();
    let _ = std::fs::remove_file(&md_path);
    assert!(md.contains("## System\n\nYou are a helpful assistant."));
    assert!(md.contains("```rust\nfn main() {}\n```"));
    assert_eq!(md.matches("## Assistant").count(), 3);

    assert_eq!(command::execute(&mut f.session, command::Command::Reset, None), Outcome::Reset);
    let (s4, _) = f.turn("hello again");
    assert_eq!((s4.base.as_str(), s4.reused), ("reset", 0));
    assert_eq!(f.runner_log().iter().filter(|c| c["cmd"] == "reset").count(), 1);
}

#[test]
fn interrupt_cancels_then_reuses_the_prefix() {
    // 15 ms per token: slow enough to interrupt in the middle of the reply
    let mut f = Fake::start("interrupt", &["MICRINF_FAKE_TOKEN_DELAY_MS=15"], thinking());
    let long = format!("FAKE_REPLY<<{}</think>{}>>", "reason ".repeat(10), "answer ".repeat(40));
    f.session.submit(&long).unwrap();
    assert!(f.session.is_busy());
    assert!(f.session.submit("second").unwrap_err().contains("Ctrl+C"));
    assert!(f.session.reset().is_err());
    // runner is still loading: the prompt is queued
    loop {
        let evs = f.session.wait();
        if evs.iter().any(|e| matches!(e, SessionEvent::Text(_))) {
            break;
        }
    }
    assert!(f.session.can_cancel());
    let t0 = std::time::Instant::now();
    assert!(f.session.interrupt());
    assert!(!f.session.interrupt());
    assert!(f.session.is_busy() && f.session.is_finishing());
    assert!(f.session.submit("too early").unwrap_err().contains("finishing"));
    let shown = f.session.messages[1].content();
    let evs = f.session.wait_turn();
    let Some(SessionEvent::Finished { stats, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
    // no more output after the interrupt
    assert!(!evs.iter().any(|e| matches!(e, SessionEvent::Text(_) | SessionEvent::Thinking(_))));
    // the backend stopped right away (the rest of the reply would take ~0.5 s more)
    assert!(
        t0.elapsed().as_secs_f64() < 0.2 * (if std::env::var_os("CI").is_some() { 10.0 } else { 1.0 }),
        "{:?}",
        t0.elapsed()
    ); // shared CI runners are slow
    assert_eq!(stats.end, "cancelled");
    let full = f
        .session
        .tokenizer()
        .encode(&format!("{}</think>{}", "reason ".repeat(10), "answer ".repeat(40)))
        .unwrap()
        .len();
    assert!(stats.gen_tokens < full - 10, "{} of {full}", stats.gen_tokens);
    assert_eq!(f.session.messages[1].content(), shown);
    assert!(shown.len() < "answer ".repeat(40).trim().len());
    assert!(f.session.messages[1].interrupted && f.session.messages[1].in_history);

    // next turn: the shown part of the reply stays in the history; the cached prefix is reused (snap = the
    // interrupted prompt, or live if the reply re-renders exactly as generated)
    let (s2, _) = f.turn("hello");
    assert!(matches!(s2.base.as_str(), "snap" | "live"), "{s2:?}");
    assert!(s2.reused >= stats.prompt_tokens, "{s2:?}");
    assert_eq!(f.session.messages[3].content(), "Hello! How can I help?");
    assert!(f.session.render_prompt().unwrap().0.contains(&format!("{}<|im_end|>", shown.trim())));
}

#[test]
fn phases_are_timed_and_counted() {
    // 100 ms prefill, 10 ms per token
    let mut f =
        Fake::start("phases", &["MICRINF_FAKE_TOKEN_DELAY_MS=10", "MICRINF_FAKE_CHUNK_DELAY_MS=100"], thinking());
    f.session.wait_ready().unwrap();
    let reasoning = "I think, therefore I count. ".repeat(4);
    let answer = "The answer is forty-two, as usual. ".repeat(3);
    f.session.submit(&format!("Q FAKE_REPLY<<{reasoning}</think>{answer}>>")).unwrap();
    let mut phases: Vec<(Phase, String)> = vec![];
    let mut last_tps = None;
    while f.session.is_busy() {
        let evs = f.session.wait_timeout(std::time::Duration::from_millis(30));
        if let Some(l) = f.session.live() {
            if phases.last().map(|(p, _)| *p) != Some(l.phase) {
                phases.push((l.phase, live_line(&l)));
            }
            // the live numbers are per phase
            match l.phase {
                Phase::Thinking => assert_eq!(l.gen_tokens, l.thinking_tokens),
                Phase::Answering => assert!(l.thinking_tokens > 0 && l.answer_s >= 0.0),
                _ => assert_eq!(l.gen_tokens, 0),
            }
            if l.phase == Phase::Answering && l.answer_tokens() > 5 {
                last_tps = l.decode_tps;
            }
        }
        if evs.iter().any(|e| matches!(e, SessionEvent::Finished { .. })) {
            break;
        }
    }
    let order: Vec<Phase> = phases.iter().map(|(p, _)| *p).filter(|p| *p != Phase::Queued).collect();
    assert_eq!(order, vec![Phase::Prefill, Phase::Thinking, Phase::Answering], "{phases:?}");
    // the finished line's fields as they become known
    for (p, line) in &phases {
        let ok = match p {
            Phase::Queued | Phase::Prefill => line.ends_with("s | Prefill …"),
            Phase::Thinking => {
                line.contains("s | Thinking ") && line.contains(" | Prefill ") && line.contains(" | Gen ")
            }
            Phase::Answering => line.contains(" | Gen "),
        };
        assert!(ok, "{p:?}: {line}");
    }
    // ~100 tok/s at 10 ms per token (well below with scheduling noise; shared CI runners can be 5x slower)
    let tps = last_tps.expect("answer rate");
    assert!(tps > 5.0 && tps < 130.0, "{tps}");

    let st = f.session.last.clone().unwrap();
    let tok = f.session.tokenizer();
    let n_think = tok.encode(&format!("{reasoning}</think>")).unwrap().len();
    let n_answer = tok.encode(&answer).unwrap().len() + 1; // + EOS
    assert_eq!((st.thinking_tokens, st.answer_tokens()), (n_think, n_answer));
    assert_eq!(st.gen_tokens, n_think + n_answer);
    // thinking: first token -> </think> = n_think - 1 token intervals; answer: n_answer intervals
    assert!(st.thinking_s >= (n_think - 1) as f64 * 0.009, "{st:?}");
    assert!(st.answer_s >= n_answer as f64 * 0.009, "{st:?}");
    assert!(st.wall_s >= st.thinking_s + st.answer_s + 0.09, "{st:?}");
    let (tt, ta) = (st.thinking_tps().unwrap(), st.answer_tps().unwrap());
    assert!(tt > 5.0 && tt < 130.0 && ta > 5.0 && ta < 130.0, "{tt} {ta}");
    let m = &f.session.messages[1];
    assert_eq!((m.thinking_tokens, m.thinking_s), (st.thinking_tokens, st.thinking_s));
    // the engine's figures (the in-process worker measured them)
    assert!(st.server_timing && st.timing.gen_tokens == st.gen_tokens, "{st:?}");
    let ts = st.timing.thinking_s.expect("thinking time");
    assert!((ts - st.thinking_s).abs() < 0.05, "{ts} {st:?}");
    assert!(st.timing.gen_tok_s > 5.0 && st.timing.gen_tok_s <= st.timing.gen_tok_s_max, "{st:?}");
    let line = done_line(&st);
    assert!(line.contains(&format!("s | Thinking {ts:.1} s | Prefill ")), "{line}");
    assert!(line.contains(&format!(" T/s ({} toks/ {} cached) | Gen ", st.sent, st.reused)), "{line}");
    assert!(line.ends_with(&format!(" T/s ({} toks)", st.gen_tokens)), "{line}");
    println!("{line}");

    // effort off: no thinking part
    f.session.set_effort("off").unwrap();
    let (s2, _) = f.turn("FAKE_REPLY<<no reasoning</think>Just this.>>");
    assert_eq!((s2.thinking_tokens, s2.thinking_s), (0, 0.0));
    let line = done_line(&s2);
    assert!(!line.contains("Thinking") && line.ends_with(&format!(" T/s ({} toks)", s2.gen_tokens)), "{line}");

    // /stats: one row per turn with the thinking / answer split
    let Outcome::Notice(stats) = command::execute(&mut f.session, command::Command::Stats, None) else { panic!() };
    assert!(stats.contains(&format!("#1   {} | reused ", done_line(&st))), "{stats}");
    assert!(stats.contains(&format!("#2   {} | reused ", done_line(&s2))), "{stats}");
    assert!(stats.contains("\nall: 2 turns | ") && stats.contains(" | Thinking "), "{stats}");
    println!("{stats}");
}

#[test]
fn interrupt_records_where_it_stopped() {
    let mut f = Fake::start("int-at", &["MICRINF_FAKE_TOKEN_DELAY_MS=10"], thinking());
    f.session.submit(&format!("FAKE_REPLY<<{}</think>{}>>", "hmm ".repeat(10), "word ".repeat(30))).unwrap();
    while f.session.live().map(|l| l.phase != Phase::Answering).unwrap_or(true) {
        f.session.wait();
    }
    assert!(f.session.interrupt());
    let l = f.session.live().unwrap();
    let (at, n) = l.interrupted_at.unwrap();
    assert!(at > 0.0 && n == l.gen_tokens && n >= l.thinking_tokens);
    assert!(live_line(&l).starts_with(&format!("⏹ interrupted at {at:.1}s · {n} tok")), "{}", live_line(&l));
    let evs = f.session.wait_turn();
    let Some(SessionEvent::Finished { stats, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
    assert_eq!(f.session.messages[1].interrupted_at, Some((at, n)));
    // stopped right after the interrupt; its stats split thinking / answer correctly
    assert_eq!(stats.end, "cancelled");
    assert_eq!(
        stats.thinking_tokens,
        f.session.tokenizer().encode(&format!("{}</think>", "hmm ".repeat(10))).unwrap().len()
    );
    assert!(stats.answer_tokens() >= n - stats.thinking_tokens && stats.gen_tokens <= n + 3, "{stats:?} {n}");
}

#[test]
fn compact_replaces_the_history_with_a_summary() {
    let mut f = Fake::start("compact", &[], thinking());
    assert!(matches!(
        command::execute(&mut f.session, command::parse("/compact").unwrap().unwrap(), None),
        Outcome::Error(e) if e.contains("nothing to compact")
    ));
    let (s1, _) = f.turn("hello");
    let (s2, _) = f.turn("Tell me more. FAKE_REPLY<<more</think>Here is more.>>");
    assert_eq!(
        command::execute(&mut f.session, command::parse("/compact keep it short").unwrap().unwrap(), None),
        Outcome::TurnStarted
    );
    assert!(f.session.is_compacting());
    let evs = f.session.wait_turn();
    assert!(matches!(evs.first(), Some(SessionEvent::CompactStarted { auto: false, .. })), "{evs:?}");
    let Some(SessionEvent::Compacted { before, after, resumed: false }) = evs.last() else { panic!("{evs:?}") };
    let stats = evs.iter().find_map(|e| match e {
        SessionEvent::Finished { stats, .. } => Some(stats.clone()),
        _ => None,
    });
    // the summary request continued from the cached conversation: only the request was prefilled
    let st = stats.unwrap();
    assert_eq!((st.base.as_str(), st.reused), ("live", s2.context));
    assert!(st.sent < 120, "{st:?}");
    assert_eq!(*before, st.prompt_tokens);
    assert!(*after < *before / 2, "{before} -> {after}");
    assert!(s1.context < *before);

    // everything before is out of the model's history (still on screen); the summary is the new context
    let msgs = &f.session.messages;
    let summary = msgs.last().unwrap();
    assert_eq!(summary.role, Role::Summary);
    assert!(summary.text.starts_with("FAKE SUMMARY: "), "{}", summary.text);
    assert_eq!(summary.compacted, Some((*before, *after)));
    assert!(msgs[..msgs.len() - 1].iter().all(|m| !m.in_history));
    assert!(
        msgs[msgs.len() - 3].compact && msgs[msgs.len() - 3].text.contains("Additional instructions: keep it short")
    );
    let tm = f.session.template_messages();
    assert_eq!(tm.len(), 1);
    assert_eq!(tm[0]["role"], "user");
    assert!(tm[0]["content"].as_str().unwrap().starts_with("This conversation continues an earlier one"));
    assert_eq!(f.session.context_used, *after);
    // the request carried the extra instructions
    let ids: Vec<u32> = f.gens()[2]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert!(f.session.tokenizer().decode(&ids).contains("keep it short"));

    // the conversation goes on from the summary (a new prompt: nothing cached matches it)
    let (s4, _) = f.turn("hello again");
    assert_eq!((s4.base.as_str(), s4.reused), ("reset", 0));
    assert!(s4.prompt_tokens < *before);
    assert_eq!(f.session.template_messages().len(), 3);
    let md = f.session.to_markdown();
    assert!(md.contains("## Summary (conversation compacted)\n\nFAKE SUMMARY"), "{md}");
    assert!(md.contains("## User\n\n/compact\n"), "{md}");
}

#[test]
fn auto_compact_before_a_long_prompt_then_sends_it() {
    let cfg = SessionConfig { max_context: 600, compact_at: 0.5, max_new: 100, ..thinking() };
    let mut f = Fake::start("autocompact", &[], cfg);
    let (s1, _) = f.turn(&format!("{} FAKE_REPLY<<ok</think>Noted.>>", "alpha ".repeat(150)));
    assert!(s1.prompt_tokens < 300);
    // this prompt would reach 50 % of the context: compact first, then send it
    let second = format!("{} FAKE_REPLY<<fine</think>Second answer.>>", "beta ".repeat(150));
    f.session.submit(&second).unwrap();
    let evs = f.session.wait_turn();
    let kinds: Vec<&str> = evs
        .iter()
        .filter_map(|e| match e {
            SessionEvent::CompactStarted { auto: true, .. } => Some("compact-started"),
            SessionEvent::Finished { .. } => Some("finished"),
            SessionEvent::Compacted { resumed: true, .. } => Some("compacted"),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec!["compact-started", "finished", "compacted", "finished"], "{evs:?}");
    let msgs = &f.session.messages;
    let last = msgs.last().unwrap();
    assert_eq!((last.role, last.content().as_str(), last.in_history), (Role::Assistant, "Second answer.", true));
    let tm = f.session.template_messages();
    assert_eq!(tm.len(), 3, "{tm:?}");
    assert!(tm[0]["content"].as_str().unwrap().contains("FAKE SUMMARY"));
    assert_eq!(tm[1]["content"], second.as_str());
    assert!(f.session.context_used < 300, "{}", f.session.context_used);

    // interrupted compaction: the conversation is unchanged
    let mut f = Fake::start("compact-int", &["MICRINF_FAKE_TOKEN_DELAY_MS=30"], thinking());
    f.turn("hello");
    let before = f.session.template_messages();
    f.session.compact(None).unwrap();
    f.session.wait();
    assert!(f.session.interrupt());
    let evs = f.session.wait_turn();
    assert!(evs.iter().any(|e| matches!(e, SessionEvent::CompactAborted { pending: None, .. })), "{evs:?}");
    assert_eq!(f.session.template_messages(), before);
    assert!(!f.session.messages.iter().any(|m| m.role == Role::Summary));
}

/// The sampling defaults follow /effort (thinking: 0.6 / 0.95 / 20 / presence 0; off: 0.7 / 0.8 / 20 / presence 0)
/// except for values set explicitly (/temp, /penalty, back to the default with `auto`).
#[test]
fn sampling_defaults_follow_effort() {
    use micrinf::chat::command::{self, Outcome};
    let mut f = Fake::start("sampling-effort", &[], thinking());
    f.session.wait_ready().unwrap();
    let run = |f: &mut Fake, cmd: &str| -> Outcome {
        command::execute(&mut f.session, command::parse(cmd).unwrap().unwrap(), None)
    };
    let opts = |f: &Fake| -> Vec<String> {
        f.gens().last().unwrap()["opts"].as_array().unwrap().iter().map(|o| o.as_str().unwrap().to_string()).collect()
    };
    let has = |o: &[String], want: &[&str]| want.iter().all(|w| o.iter().any(|x| x == w));
    f.turn("one FAKE_REPLY<<t</think>a>>");
    assert!(has(&opts(&f), &["temp=0.6", "top_p=0.95", "top_k=20", "presence=0"]), "{:?}", opts(&f));
    match run(&mut f, "/effort off") {
        Outcome::Notice(n) => assert!(n.contains("temperature 0.7 top_p 0.8 top_k 20 presence 0"), "{n}"),
        o => panic!("{o:?}"),
    }
    f.turn("two FAKE_REPLY<<a>>");
    assert!(has(&opts(&f), &["temp=0.7", "top_p=0.8", "top_k=20", "presence=0"]), "{:?}", opts(&f));
    // explicit values stay across effort changes
    run(&mut f, "/temp 0.5");
    run(&mut f, "/penalty 0.2");
    f.turn("three FAKE_REPLY<<a>>");
    assert!(has(&opts(&f), &["temp=0.5", "top_p=0.8", "presence=0.2"]), "{:?}", opts(&f));
    run(&mut f, "/effort high");
    f.turn("four FAKE_REPLY<<t</think>a>>");
    assert!(has(&opts(&f), &["temp=0.5", "top_p=0.95", "presence=0.2"]), "{:?}", opts(&f));
    run(&mut f, "/temp auto");
    run(&mut f, "/penalty auto");
    run(&mut f, "/effort off");
    f.turn("five FAKE_REPLY<<a>>");
    assert!(has(&opts(&f), &["temp=0.7", "presence=0"]), "{:?}", opts(&f));
}

/// `/mode`: shown, checked against the modes the model offers, and switched by loading a new backend while the
/// conversation stays (the next turn sends it in full); the choice is remembered.
#[test]
fn mode_switch_keeps_the_conversation() {
    use micrinf::chat::prefs;
    use micrinf::chat::session::ModeInfo;
    use micrinf_models::{LangMode, BOTH_MODES, KOREAN_ONLY};

    let mut f = Fake::start("mode", &[], thinking());
    f.session.wait_ready().unwrap();
    let dir = std::env::temp_dir().join(format!("micrinf-mode-{}", std::process::id()));
    let prefs_path = prefs::path(&dir);
    f.session.prefs = Some(prefs_path.clone());
    let run = |s: &mut Session, text: &str| command::execute(s, command::parse(text).unwrap().unwrap(), None);

    // one head: korean only
    f.session.mode = Some(ModeInfo { active: LangMode::Korean, modes: KOREAN_ONLY });
    assert!(
        matches!(run(&mut f.session, "/mode"), Outcome::Notice(n) if n.contains("global (all languages) is not available"))
    );
    assert!(
        matches!(run(&mut f.session, "/mode global"), Outcome::Error(e) if e.contains("not available for this model"))
    );

    // both heads, no way to restart (a server started elsewhere)
    f.session.mode = Some(ModeInfo { active: LangMode::Korean, modes: BOTH_MODES });
    assert!(
        matches!(run(&mut f.session, "/mode"), Outcome::Notice(n) if n.starts_with("mode: korean (") && n.contains("also: global"))
    );
    assert!(matches!(run(&mut f.session, "/mode global"), Outcome::Error(e) if e.contains("--mode global")));
    assert!(matches!(run(&mut f.session, "/mode korean"), Outcome::Notice(n) if n == "mode: already korean"));
    assert_eq!(prefs::load(&prefs_path).mode, Some(LangMode::Korean));

    let (s1, _) = f.turn("hello");
    let msgs = f.session.messages.len();
    // the reload builds a new (fake) backend in the asked mode
    let asked = Arc::new(std::sync::Mutex::new(vec![]));
    let a2 = asked.clone();
    f.session.reload = Some(Box::new(move |m| {
        a2.lock().unwrap().push(m);
        let tok = Arc::new(Tok::load(&common::tokenizer_json()).unwrap());
        let tpl = Arc::new(ChatTemplate::load(&common::chat_template()).unwrap());
        let mut s = Session::spawn_fake(tok, tpl, FakeConfig::from_pairs(&[]), thinking(), 0);
        s.mode = Some(ModeInfo { active: m, modes: BOTH_MODES });
        Ok(s)
    }));
    assert_eq!(run(&mut f.session, "/mode global"), Outcome::SwitchMode(LangMode::Global));
    f.session.switch_mode(LangMode::Global).unwrap();
    assert_eq!(*asked.lock().unwrap(), [LangMode::Global]);
    assert_eq!(f.session.mode.as_ref().map(|m| m.active), Some(LangMode::Global));
    assert_eq!(f.session.messages.len(), msgs, "the conversation stays");
    assert_eq!(prefs::load(&prefs_path).mode, Some(LangMode::Global));
    f.session.wait_ready().unwrap();
    let (s2, _) = f.turn("again");
    assert_eq!((s2.reused, s2.sent), (0, s2.prompt_tokens), "a new engine: the whole conversation is sent");
    assert!(s2.prompt_tokens > s1.context);
    assert_eq!(f.session.history_stats.len(), 2);
    // a failed reload of an in-process engine leaves no engine
    f.session.reload = Some(Box::new(|_| anyhow::bail!("no memory")));
    assert_eq!(f.session.switch_mode(LangMode::Korean), Err("no memory".into()));
    assert_eq!(f.session.runner_state(), micrinf::chat::session::RunnerState::Failed);
    assert_eq!(prefs::load(&prefs_path).mode, Some(LangMode::Global));
    let _ = std::fs::remove_dir_all(&dir);
}
