use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use super::*;
use crate::chat::command::{self, Outcome};
use micrinf_server::backend::{From, GenEvent};

use super::test_model as common;

/// thinking on (the default effort is off)
fn thinking() -> SessionConfig {
    SessionConfig { effort: "high".into(), ..Default::default() }
}

fn assets() -> (Arc<Tok>, Arc<ChatTemplate>) {
    (
        Arc::new(Tok::load(&common::tokenizer_json()).unwrap()),
        Arc::new(ChatTemplate::load(&common::chat_template()).unwrap()),
    )
}

#[derive(Debug, Clone, PartialEq)]
struct GenCall {
    from: From,
    n_ids: usize,
    live_before: usize,
    temperature: f32,
    seed: Option<u64>,
}

/// In-process protocol-v2 model: replays scripted replies (text after the prompt's `<think>`), tracks
/// live / snap like the runner.
struct Mock {
    tok: Arc<Tok>,
    replies: Arc<Mutex<VecDeque<String>>>,
    calls: Arc<Mutex<Vec<GenCall>>>,
    delay: Duration,
    live: Vec<u32>,
    snap: Vec<u32>,
}

impl Backend for Mock {
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> anyhow::Result<End> {
        if from == From::Snap {
            self.live = self.snap.clone();
        }
        self.calls.lock().unwrap().push(GenCall {
            from,
            n_ids: ids.len(),
            live_before: self.live.len(),
            temperature: s.temperature,
            seed: s.seed,
        });
        self.live.extend_from_slice(ids);
        self.snap = self.live.clone();
        let reply = self.replies.lock().unwrap().pop_front().unwrap_or_else(|| "ok</think>ok".into());
        let mut gen = self.tok.encode(&reply)?;
        gen.push(248046);
        gen.truncate(max_new as usize);
        for &t in &gen {
            std::thread::sleep(self.delay);
            on_event(GenEvent::Token(t));
        }
        let reason = if gen.last() == Some(&248046) { EndReason::Eos } else { EndReason::Length };
        if gen.len() > 1 {
            self.live.extend_from_slice(&gen[..gen.len() - 1]);
        }
        Ok(End {
            reason,
            n_prompt: ids.len(),
            n_gen: gen.len(),
            prefill_s: 0.01,
            decode_s: 0.02,
            context: self.live.len(),
        })
    }
    fn save(&mut self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    fn load(&mut self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    fn drop_slot(&mut self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        self.live.clear();
        self.snap.clear();
        Ok(())
    }
}

struct Harness {
    s: Session,
    replies: Arc<Mutex<VecDeque<String>>>,
    calls: Arc<Mutex<Vec<GenCall>>>,
}

fn harness(delay_ms: u64, cfg: SessionConfig) -> Harness {
    let (tok, tpl) = assets();
    let replies = Arc::new(Mutex::new(VecDeque::new()));
    let calls = Arc::new(Mutex::new(vec![]));
    let mock = Mock {
        tok: tok.clone(),
        replies: replies.clone(),
        calls: calls.clone(),
        delay: Duration::from_millis(delay_ms),
        live: vec![],
        snap: vec![],
    };
    let s =
        Session::with_backend(tok, tpl, move || Ok(Box::new(mock) as Box<dyn Backend>), cfg, StateCache::new(0, 1024));
    Harness { s, replies, calls }
}

impl Harness {
    fn turn(&mut self, user: &str, reply: &str) -> TurnStats {
        self.replies.lock().unwrap().push_back(reply.into());
        self.s.submit(user).unwrap();
        let evs = self.s.wait_turn();
        match evs.last() {
            Some(SessionEvent::Finished { stats, .. }) => stats.clone(),
            other => panic!("turn did not finish: {other:?}"),
        }
    }
    fn last_call(&self) -> GenCall {
        self.calls.lock().unwrap().last().unwrap().clone()
    }
}

#[test]
fn turns_reuse_the_live_prefix() {
    let mut h = harness(0, SessionConfig { system: Some("Be brief.".into()), ..thinking() });
    h.s.wait_ready().unwrap();
    let s1 = h.turn("Hi", "Greeting.</think>Hello!");
    assert_eq!((s1.reused, s1.base.as_str(), s1.sent), (0, "reset", s1.prompt_tokens));
    let m = &h.s.messages[1];
    assert_eq!((m.role, m.reasoning.as_str(), m.content().as_str()), (Role::Assistant, "Greeting.", "Hello!"));
    assert_eq!(m.thinking_tokens, h.s.tokenizer().encode("Greeting.</think>").unwrap().len());
    assert!(!m.interrupted && !m.truncated && m.in_history);

    // canonical re-render: everything the runner holds (prompt + reply but EOS) is reused
    let s2 = h.turn("And now?", "Hmm.</think>Now this.");
    assert_eq!((s2.base.as_str(), s2.reused), ("live", s1.context));
    assert_eq!(s2.sent, s2.prompt_tokens - s1.context);
    let c = h.last_call();
    assert_eq!((c.from, c.n_ids, c.live_before), (From::Live, s2.sent, s1.context));

    let (prompt, in_thinking) = h.s.render_prompt().unwrap();
    assert!(in_thinking);
    assert!(prompt.starts_with(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"
    ));
    assert!(prompt.contains("<|im_start|>assistant\n<think>Greeting.</think>Hello!<|im_end|>\n"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
    assert_eq!(h.s.context_used, s2.context);
    assert_eq!(h.s.history_stats.len(), 2);
}

#[test]
fn non_canonical_reply_falls_back_to_snap_and_effort_change_resets() {
    let mut h = harness(0, thinking());
    // whitespace around </think> is trimmed by the template: the reply cannot be reused, the prompt can
    let s1 = h.turn("Q1", "\nthink\n</think>\n\nanswer\n");
    assert_eq!(h.s.messages[1].reasoning, "\nthink\n");
    assert_eq!(h.s.messages[1].content(), "answer");
    let s2 = h.turn("Q2", "x</think>y");
    assert_eq!((s2.base.as_str(), s2.reused), ("snap", s1.prompt_tokens));
    assert_eq!(h.last_call().from, From::Snap);
    // the effort is in the first system line: nothing matches
    h.s.set_effort("off").unwrap();
    let s3 = h.turn("Q3", "plain answer");
    assert_eq!((s3.base.as_str(), s3.reused), ("reset", 0));
    assert!(h.s.render_prompt().unwrap().0.ends_with("<think></think>"));
    let m = h.s.messages.last().unwrap();
    assert_eq!((m.reasoning.as_str(), m.content().as_str(), m.thinking_tokens), ("", "plain answer", 0));
}

#[test]
fn busy_and_interrupt() {
    let mut h = harness(3, thinking());
    h.replies.lock().unwrap().push_back(format!("{}</think>{}", "think ".repeat(30), "word ".repeat(60)));
    h.s.submit("long one").unwrap();
    assert!(h.s.is_busy());
    assert!(h.s.submit("second").unwrap_err().contains("Ctrl+C"));
    assert!(h.s.reset().is_err());
    // wait for some answer text, then interrupt
    loop {
        let evs = h.s.wait();
        if evs.iter().any(|e| matches!(e, SessionEvent::Text(_))) {
            break;
        }
    }
    assert!(h.s.interrupt());
    assert!(!h.s.interrupt());
    assert!(h.s.is_finishing());
    assert!(h.s.submit("third").unwrap_err().contains("finishing"));
    let shown = h.s.messages[1].content();
    let evs = h.s.wait_turn();
    // no more output after the interrupt, but the turn ends normally
    assert!(!evs.iter().any(|e| matches!(e, SessionEvent::Text(_) | SessionEvent::Thinking(_))));
    let Some(SessionEvent::Finished { stats, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
    assert_eq!(stats.end, "eos");
    let m = &h.s.messages[1];
    assert_eq!(m.content(), shown);
    assert!(m.interrupted && m.in_history && !m.content().contains(&"word ".repeat(60)));
    // the partial reply is what the model sees next: the prompt (snap) is reused
    let s2 = h.turn("next", "a</think>b");
    assert_eq!((s2.base.as_str(), s2.reused), ("snap", stats.prompt_tokens));
    assert!(h.s.render_prompt().unwrap().0.contains(&format!("{}<|im_end|>", shown.trim())));
}

#[test]
fn interrupt_before_output_keeps_an_empty_reply() {
    let mut h = harness(0, thinking());
    h.turn("Q1", "t</think>A1");
    h.replies.lock().unwrap().push_back("t2</think>A2".into());
    h.s.submit("never mind").unwrap();
    assert!(h.s.interrupt());
    let evs = h.s.wait_turn();
    let Some(SessionEvent::Finished { stats: s2, interrupted: true, .. }) = evs.last() else { panic!("{evs:?}") };
    let m = &h.s.messages[3];
    assert!(m.interrupted && m.in_history && m.reasoning.is_empty() && m.blocks.is_empty());
    assert_eq!(m.thinking_tokens, 0);
    let prompt = h.s.render_prompt().unwrap().0;
    assert!(prompt.contains("never mind<|im_end|>\n<|im_start|>assistant\n<think></think><|im_end|>\n"));
    // the runner's snap (= the interrupted turn's prompt) is a prefix of the next prompt
    let s3 = h.turn("Q3", "t3</think>A3");
    if s2.end == "cancelled" {
        // cancelled while still queued: the backend never saw it, the previous turn's state is reused
        assert_eq!((s3.base.as_str(), s3.reused), ("live", h.s.history_stats[0].context));
    } else {
        // the backend (no cancel) ran it to the end: the runner's snap is the interrupted turn's prompt
        assert_eq!((s3.base.as_str(), s3.reused), ("snap", s2.prompt_tokens));
    }
}

#[test]
fn tool_calls_length_and_commands() {
    let mut h = harness(0, SessionConfig { max_new: 1000, ..thinking() });
    // canonical form (the template puts the call right after the trimmed text)
    let call = "t</think>Checking.<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";
    h.turn("list files", call);
    let m = &h.s.messages[1];
    assert_eq!(m.content(), "Checking.");
    assert_eq!(m.tool_calls(), vec![("Bash", &json!({"command": "ls -la"}))]);
    let tm = h.s.template_messages();
    assert_eq!(tm[1]["tool_calls"][0]["function"], json!({"name": "Bash", "arguments": {"command": "ls -la"}}));
    // canonical tool-call render: the whole reply is reused
    let s2 = h.turn("ok", "t</think>fine");
    assert_eq!(s2.base, "live");

    // /temp 0 -> greedy, no seed
    assert_eq!(
        command::execute(&mut h.s, command::parse("/temp 0").unwrap().unwrap(), None),
        Outcome::Notice("temperature 0 (greedy)".into())
    );
    h.s.cfg.max_new = 3;
    let s3 = h.turn("go", "one two three four five six");
    let c = h.last_call();
    assert_eq!((c.temperature, c.seed), (0.0, None));
    assert_eq!((s3.end.as_str(), s3.gen_tokens), ("length", 3));
    assert!(h.s.messages.last().unwrap().truncated);

    let md = h.s.to_markdown();
    assert!(md.contains("## User\n\nlist files"));
    assert!(md.contains("```tool_call\nBash {\n  \"command\": \"ls -la\"\n}\n```"));
    assert!(md.contains("<details><summary>Thinking"));
    assert!(md.contains("*[max tokens reached]*"));
    assert!(h.s.stats_text().contains("all 3 turns"));

    assert_eq!(command::execute(&mut h.s, command::Command::Reset, None), Outcome::Reset);
    assert!(h.s.messages.is_empty());
    let s4 = h.turn("fresh", "t</think>new");
    assert_eq!((s4.base.as_str(), s4.reused), ("reset", 0));
}

#[test]
fn too_long_prompt_is_refused() {
    let mut h = harness(0, SessionConfig { max_context: 40, ..thinking() });
    let e = h.s.submit(&"word ".repeat(100)).unwrap_err();
    assert!(e.contains("too long"), "{e}");
    assert!(h.s.messages.is_empty() && !h.s.is_busy());
    assert!(h.s.submit("   ").is_err());
}
