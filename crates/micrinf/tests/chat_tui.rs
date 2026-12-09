//! TUI smoke test: the real `App` rendered into ratatui's `TestBackend` (no terminal), with the in-process fake.
#[path = "../../micrinf-server/tests/common/mod.rs"]
mod common;

/// Session settings with thinking on (the default effort is off; most tests exercise the thinking path).
fn thinking() -> micrinf::chat::session::SessionConfig {
    micrinf::chat::session::SessionConfig { effort: "high".into(), ..Default::default() }
}

use std::sync::Arc;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers};
use ratatui::Terminal;

use micrinf::chat::session::{done_line, fmt_tps, Phase, Session, SessionConfig};
use micrinf::chat::session::{Role, TurnStats};
use micrinf::tui::app::DOUBLE_PRESS;
use micrinf::tui::App;
use micrinf_server::backend::{Backend, End, From, GenEvent, Sampling};
use micrinf_server::cache::StateCache;
use micrinf_server::fake::{FakeBackend, FakeConfig};
use micrinf_server::template::ChatTemplate;
use micrinf_server::tokenizer::Tok;

fn assets() -> (Arc<Tok>, Arc<ChatTemplate>) {
    let tok = Arc::new(Tok::load(&common::tokenizer_json()).unwrap());
    let tpl = Arc::new(ChatTemplate::load(&common::chat_template()).unwrap());
    (tok, tpl)
}

fn session(env: &[&str]) -> Session {
    session_cfg(env, thinking())
}

fn session_cfg(env: &[&str], cfg: SessionConfig) -> Session {
    let (tok, tpl) = assets();
    Session::spawn_fake(tok, tpl, FakeConfig::from_pairs(env), cfg, 0)
}

/// The fake without a cancel flag (a backend that cannot stop early): it generates to the end.
struct NoCancel(FakeBackend);

impl Backend for NoCancel {
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        on: &mut dyn FnMut(GenEvent),
    ) -> anyhow::Result<End> {
        self.0.generate(from, ids, max_new, s, on)
    }
    fn save(&mut self, n: &str) -> anyhow::Result<()> {
        self.0.save(n)
    }
    fn load(&mut self, n: &str) -> anyhow::Result<()> {
        self.0.load(n)
    }
    fn drop_slot(&mut self, n: &str) -> anyhow::Result<()> {
        self.0.drop_slot(n)
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        self.0.reset()
    }
}

fn session_without_cancel(env: &[&str]) -> Session {
    let (tok, tpl) = assets();
    let (t2, cfg) = (tok.clone(), FakeConfig::from_pairs(env));
    Session::with_backend(
        tok,
        tpl,
        move || Ok(Box::new(NoCancel(FakeBackend::new(t2, cfg))) as Box<dyn Backend>),
        thinking(),
        StateCache::new(0, 1024),
    )
}

fn screen(term: &Terminal<TestBackend>) -> String {
    let buf = term.backend().buffer();
    let mut s = String::new();
    for y in 0..buf.area.height {
        let mut skip = 0;
        for x in 0..buf.area.width {
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let sym = buf[(x, y)].symbol();
            // wide characters occupy two cells; the second one is a blank continuation
            skip = unicode_width::UnicodeWidthStr::width(sym).saturating_sub(1);
            s.push_str(sym);
        }
        s.push('\n');
    }
    s
}

/// MICRINF_TUI_DUMP=1 cargo test --test chat_tui -- --nocapture prints the rendered screens.
fn dump(s: &str) {
    if std::env::var_os("MICRINF_TUI_DUMP").is_some() {
        eprintln!("{s}");
    }
}

fn key(code: KeyCode, m: KeyModifiers) -> Event {
    Event::Key(KeyEvent { code, modifiers: m, kind: KeyEventKind::Press, state: KeyEventState::NONE })
}

fn type_text(app: &mut App, s: &str) {
    for c in s.chars() {
        app.handle_event(key(KeyCode::Char(c), KeyModifiers::NONE));
    }
}

#[test]
fn renders_conversation_with_thinking_and_code() {
    let mut app = App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=10"]), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 60)).unwrap();

    // loading screen
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    assert!(s.contains("micrinf"), "{s}");

    // type a prompt (with a Shift+Enter newline) and send it with Enter
    type_text(&mut app, "Show me code.");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::SHIFT));
    type_text(&mut app, "FAKE_REPLY<<The user wants a **snippet**. Let me write one with a loop.</think># Example\n\nUse `main`:\n\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\n\n- first\n- second>>");
    assert!(app.input.text().contains("code.\nFAKE_REPLY"));
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(app.input.is_empty());
    assert!(app.session.is_busy());

    // while thinking: the block is expanded and counts tokens
    let mut saw_thinking = false;
    while app.session.is_busy() {
        app.tick();
        if let Some(l) = app.session.live() {
            if l.phase == Phase::Thinking && l.thinking_tokens > 3 && !saw_thinking {
                term.draw(|f| app.draw(f)).unwrap();
                let s = screen(&term);
                assert!(s.contains("thinking…"), "{s}");
                assert!(s.contains("💭 thinking · "), "{s}");
                // the thinking text itself (gutter "│ "), not the user message that contains the canned reply
                assert!(s.contains("│ The user wants a"), "{s}");
                assert!(s.contains("generating… Ctrl+C to interrupt"), "{s}");
                saw_thinking = true;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(saw_thinking);
    app.tick();
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    // user message, collapsed thinking, markdown answer, status bar
    assert!(s.contains("❯ Show me code."), "{s}");
    assert!(s.contains("▸ thinking ("), "{s}");
    assert!(s.contains(" — Ctrl+T"), "{s}");
    assert!(s.contains("✓ "), "{s}");
    assert!(!s.contains("│ The user wants a"), "{s}");
    // the heading is rendered without its '#'
    assert!(s.lines().any(|l| l.trim() == "Example"), "{s}");
    assert!(s.contains("Use main:"), "{s}");
    assert!(s.contains("┌── rust"), "{s}");
    assert!(s.contains("│ fn main() {"), "{s}");
    assert!(s.contains("│     println!(\"hi\");"), "{s}");
    assert!(s.contains("└──"), "{s}");
    assert!(s.contains("• first"), "{s}");
    assert!(s.contains("● ready"), "{s}");
    assert!(s.contains("qwen4-35b-a3b"), "{s}");
    assert!(s.contains("effort high"), "{s}");
    assert!(s.contains("decode"), "{s}");
    assert!(s.contains("ctx "), "{s}");
    assert!(s.contains("reused 0 (reset)"), "{s}");

    // Ctrl+T expands the thinking block
    app.handle_event(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("│ The user wants a **snippet**."), "{s}");

    // second turn: Korean input (IME-composed syllables arrive as chars); release events are ignored
    type_text(&mut app, "안녕하세요");
    app.handle_event(Event::Key(KeyEvent {
        code: KeyCode::Char('요'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: KeyEventState::NONE,
    }));
    assert_eq!(app.input.text(), "안녕하세요");
    term.draw(|f| app.draw(f)).unwrap();
    assert!(screen(&term).contains("안녕하세요"));
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    while app.session.is_busy() {
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    app.tick();
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("❯ 안녕하세요"), "{s}");
    assert!(s.contains("Hello! How can I help?"), "{s}");
    // prefix reuse is visible in the status bar
    assert!(s.contains("(live) sent"), "{s}");

    // commands
    type_text(&mut app, "/effort low");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    type_text(&mut app, "/help");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    assert!(s.contains("effort low"), "{s}");
    assert!(s.contains("Ctrl+T"), "{s}");
    type_text(&mut app, "/quit");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(app.quit);
}

#[test]
fn ctrl_c_stops_the_reply() {
    let mut app = App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=15"]), false, None);
    let mut term = Terminal::new(TestBackend::new(90, 30)).unwrap();
    type_text(&mut app, &format!("FAKE_REPLY<<{}</think>{}>>", "hmm ".repeat(5), "word ".repeat(150)));
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    while app.session.live().map(|l| l.phase != Phase::Answering).unwrap_or(true) {
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    app.tick();
    assert!(app.session.can_cancel());
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("⏹ interrupted at "), "{s}");
    assert!(s.contains("stopping…"), "{s}");
    // the backend stops at once (150 words would take > 2 s)
    let t0 = std::time::Instant::now();
    while app.session.is_busy() {
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        t0.elapsed().as_secs_f64() < 0.5 * (if std::env::var_os("CI").is_some() { 10.0 } else { 1.0 }),
        "{:?}",
        t0.elapsed()
    ); // shared CI runners are slow
    let st = app.session.last.clone().unwrap();
    assert_eq!(st.end, "cancelled");
    app.tick();
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    assert!(s.contains("⏹ interrupted at ") && !s.contains("stopping…") && !s.contains("✓ "), "{s}");
    assert!(s.contains("● ready"), "{s}");
    // the next prompt is accepted right away
    type_text(&mut app, "next");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(app.input.is_empty() && app.session.is_busy());
}

#[test]
fn ctrl_c_without_backend_cancel_shows_finishing() {
    let mut app = App::new(session_without_cancel(&["MICRINF_FAKE_TOKEN_DELAY_MS=15"]), false, None);
    let mut term = Terminal::new(TestBackend::new(90, 30)).unwrap();
    type_text(&mut app, &format!("FAKE_REPLY<<{}</think>{}>>", "hmm ".repeat(5), "word ".repeat(60)));
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    // wait for the answer to start
    while app.session.live().map(|l| l.phase != Phase::Answering).unwrap_or(true) {
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.session.is_finishing());
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("finishing…"), "{s}");
    assert!(s.contains("⏹ interrupted at "), "{s}");
    assert!(s.contains("finishing in the background"), "{s}");
    // a new prompt is queued until the runner's `end`, then sent
    type_text(&mut app, "next");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(app.input.is_empty());
    assert_eq!(app.queue.len(), 1);
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    assert!(s.contains("⧗ queued (1)") && s.contains("1. next"), "{s}");
    while app.session.is_finishing() {
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(app.session.last.as_ref().unwrap().end, "eos");
    let interrupted = &app.session.messages[1];
    assert!(interrupted.interrupted && interrupted.stats.is_some());
    wait_idle(&mut app);
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("⏹ interrupted at "), "{s}");
    assert!(!s.contains("finishing…") && !s.contains("finishing in the background"), "{s}");
    // the interrupted reply has no ✓ summary; the queued one, sent after it, has
    assert_eq!(s.matches("✓ ").count(), 1, "{s}");
    assert!(s.contains("❯ next") && s.contains("Hello! How can I help?"), "{s}");
    assert!(s.contains("● ready") && !s.contains("queued ("), "{s}");
}

/// The screen line that contains `needle`, trimmed.
fn line_with(s: &str, needle: &str) -> String {
    s.lines()
        .find(|l| l.contains(needle))
        .map(|l| l.trim().to_string())
        .unwrap_or_else(|| panic!("no {needle:?} in\n{s}"))
}

/// The number before ` tok/s` / ` t/s` in a line (the status bar's after `decode `).
fn rate_in(line: &str, unit: &str) -> String {
    let line = line.split_once("decode ").map(|(_, r)| r).unwrap_or(line);
    let i = line.find(unit).unwrap_or_else(|| panic!("no {unit:?} in {line:?}"));
    line[..i].rsplit(' ').next().unwrap().to_string()
}

#[test]
fn live_line_follows_the_phases() {
    // a ~5K-token prompt: the fake runner reports prefill progress per 2048-token chunk (250 ms each)
    let mut app =
        App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=20", "MICRINF_FAKE_CHUNK_DELAY_MS=250"]), false, None);
    let mut term = Terminal::new(TestBackend::new(110, 30)).unwrap();
    app.session.wait_ready().unwrap();
    let reasoning = "Let me think about this step by step. ".repeat(4);
    let answer = "Here is the answer, written out in a few words. ".repeat(3);
    app.input.set_text(&format!("{} FAKE_REPLY<<{reasoning}</think>{answer}>>", "context ".repeat(5000)));
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(app.session.is_busy());

    let mut phases: Vec<Phase> = vec![];
    let (mut prefill_screen, mut thinking_screen, mut answering_screen) = (None, None, None);
    while app.session.is_busy() {
        app.tick();
        term.draw(|f| app.draw(f)).unwrap();
        let Some(l) = app.live().cloned() else { continue };
        if phases.last() != Some(&l.phase) {
            phases.push(l.phase);
        }
        let s = screen(&term);
        match l.phase {
            Phase::Prefill if l.progress.is_some() && prefill_screen.is_none() => {
                let line = line_with(&s, "⏳ reading prompt · ");
                assert!(line.contains("2048/") && line.ends_with(" tok"), "{line}");
                // no token arrives during the prefill, yet the elapsed time moves (~5×/s refresh)
                std::thread::sleep(std::time::Duration::from_millis(220));
                app.tick();
                term.draw(|f| app.draw(f)).unwrap();
                let s2 = screen(&term);
                if app.live().map(|l| l.phase) == Some(Phase::Prefill) {
                    assert_ne!(line_with(&s2, "⏳ reading prompt · "), line, "{s2}");
                }
                prefill_screen = Some(s);
            }
            Phase::Thinking if l.thinking_tokens > 6 && thinking_screen.is_none() => {
                let line = line_with(&s, "💭 thinking · ");
                assert!(
                    line.contains(&format!(" · {} tok · ", l.thinking_tokens)) && line.ends_with(" tok/s"),
                    "{line}"
                );
                // the status bar's decode rate is the live line's
                assert_eq!(rate_in(&line_with(&s, "decode "), " t/s"), rate_in(&line, " tok/s"), "{s}");
                assert!(s.contains("thinking…") && s.contains("│ Let me think"), "{s}");
                thinking_screen = Some(s);
            }
            Phase::Answering if l.answer_tokens() > 6 && answering_screen.is_none() => {
                let line = line_with(&s, "✍ answering · ");
                assert!(
                    line.contains(&format!(" · {} tok · ", l.answer_tokens())) && line.ends_with(" tok/s"),
                    "{line}"
                );
                assert_eq!(rate_in(&line_with(&s, "decode "), " t/s"), rate_in(&line, " tok/s"), "{s}");
                // the reasoning collapsed into a header with its stats
                let header = line_with(&s, "▸ thinking (");
                assert!(header.starts_with(&format!("▸ thinking ({} tok · ", l.thinking_tokens)), "{header}");
                assert!(header.ends_with("s) — Ctrl+T"), "{header}");
                assert!(!s.contains("│ Let me think"), "{s}");
                answering_screen = Some(s);
            }
            _ => {}
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    app.tick();
    term.draw(|f| app.draw(f)).unwrap();
    let done = screen(&term);
    let p: Vec<Phase> = phases.iter().copied().filter(|p| *p != Phase::Queued).collect();
    assert_eq!(p, vec![Phase::Prefill, Phase::Thinking, Phase::Answering]);
    for s in [&prefill_screen, &thinking_screen, &answering_screen] {
        assert!(s.is_some(), "missing a phase screen: {phases:?}");
    }

    // finished: the persistent ✓ line, the header keeps the thinking stats, the status bar agrees
    let st = app.session.last.clone().unwrap();
    let tok = app.session.tokenizer();
    assert_eq!(st.thinking_tokens, tok.encode(&format!("{reasoning}</think>")).unwrap().len());
    assert_eq!(st.answer_tokens(), tok.encode(&answer).unwrap().len() + 1); // + EOS
    assert!(st.thinking_s > 0.0 && st.answer_s > 0.0);
    let line = line_with(&done, "✓ ");
    assert_eq!(line, done_line(&st), "{done}");
    assert!(line.contains(&format!("thinking {} tok (", st.thinking_tokens)), "{line}");
    assert!(line.contains(&format!(" + answer {} tok (", st.answer_tokens())), "{line}");
    assert!(line.contains(" · prefill "), "{line}");
    assert!(
        line_with(&done, "▸ thinking (").starts_with(&format!("▸ thinking ({} tok · ", st.thinking_tokens)),
        "{done}"
    );
    assert_eq!(rate_in(&line, " tok/s"), fmt_tps(st.gen_tokens, st.decode_s, 1));
    assert_eq!(rate_in(&line_with(&done, "decode "), " t/s"), rate_in(&line, " tok/s"), "{done}");
    assert!(!done.contains("✍ answering") && !done.contains("💭"), "{done}");

    for (name, s) in [("prefill", &prefill_screen), ("thinking", &thinking_screen), ("answering", &answering_screen)] {
        dump(&format!("--- {name}\n{}", s.as_ref().unwrap()));
    }
    dump(&format!("--- done\n{done}"));

    // /stats has the per-turn split
    type_text(&mut app, "/stats");
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
    let stats = &app.session.messages.last().unwrap().text;
    assert!(stats.contains(&format!("#1   thinking {} tok ", st.thinking_tokens)), "{stats}");
    assert!(stats.contains(&format!("answer {} tok ", st.answer_tokens())), "{stats}");
}

#[test]
fn compact_shows_the_summary_and_a_divider() {
    let mut app = App::new(session(&[]), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    app.session.wait_ready().unwrap();
    let run = |app: &mut App, text: &str| {
        type_text(app, text);
        app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
        while app.session.is_busy() {
            app.tick();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        app.tick();
    };
    run(&mut app, "hello");
    run(&mut app, "/compact");
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&s);
    assert!(s.contains("❯ /compact · summarizing the conversation"), "{s}");
    assert!(s.contains("● Qwen4 · summary") && s.contains("FAKE SUMMARY: "), "{s}");
    assert!(s.contains("conversation compacted: ") && s.contains(" tokens · the summary is the new context"), "{s}");
    // context meter: the summary only
    let ctx = app.session.context_used;
    assert!(s.contains(&format!("ctx {ctx}/66K")), "{s}");
}

fn enter(app: &mut App) {
    app.handle_event(key(KeyCode::Enter, KeyModifiers::NONE));
}

fn send(app: &mut App, text: &str) {
    type_text(app, text);
    enter(app);
}

/// Tick until `cond` holds (panics after 20 s).
fn tick_until(app: &mut App, mut cond: impl FnMut(&App) -> bool) {
    let t0 = std::time::Instant::now();
    while !cond(app) {
        assert!(t0.elapsed().as_secs() < 20, "timed out");
        app.tick();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Tick until no turn runs and nothing is left to send.
fn wait_idle(app: &mut App) {
    tick_until(app, |a| !a.session.is_busy() && (a.queue.is_empty() || a.queue.paused));
    app.tick();
}

fn user_texts(app: &App) -> Vec<String> {
    app.session.messages.iter().filter(|m| m.role == Role::User && !m.compact).map(|m| m.text.clone()).collect()
}

fn replies(app: &App) -> Vec<String> {
    app.session.messages.iter().filter(|m| m.role == Role::Assistant && !m.compact).map(|m| m.content()).collect()
}

#[test]
fn queue_sends_entries_in_order_after_each_answer() {
    let mut app = App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=10"]), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 32)).unwrap();
    app.session.wait_ready().unwrap();
    let a = format!("FAKE_REPLY<<a</think>{}omega>>", "alpha ".repeat(40));
    let b = "FAKE_REPLY<<b</think>Answer B.>>";
    let c =
        "Third question, a long one that is cut in the queue preview because it does not fit on the line.\nSecond line";
    send(&mut app, &a);
    assert!(app.session.is_busy());
    // Enter while a reply runs queues the entry (commands too) and empties the input
    send(&mut app, b);
    send(&mut app, "/effort low");
    send(&mut app, c);
    assert!(app.input.is_empty());
    assert_eq!(app.queue.iter().cloned().collect::<Vec<_>>(), vec![b.to_string(), "/effort low".into(), c.into()]);
    assert_eq!(app.session.cfg.effort, "high", "a queued command waits for its turn");
    tick_until(&mut app, |a| a.session.live().map(|l| l.phase == Phase::Answering).unwrap_or(false));
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&format!("--- queue while generating\n{s}"));
    assert!(s.contains("⧗ queued (3) · sent after the current reply · Ctrl+U removes the last"), "{s}");
    assert!(s.contains("  1. FAKE_REPLY<<b</think>Answer B.>>"), "{s}");
    assert!(s.contains("  2. /effort low"), "{s}");
    let third = line_with(&s, "3. Third question");
    assert!(third.ends_with('…') && !third.contains("Second line"), "{third}");
    assert!(s.contains("generating… Ctrl+C to interrupt · Enter queues"), "{s}");
    assert!(s.contains("Enter queue · Ctrl+U unqueue last"), "{s}");
    // the queue area sits right above the input box
    let lines: Vec<&str> = s.lines().collect();
    let i = lines.iter().position(|l| l.contains("3. Third question")).unwrap();
    assert!(lines[i + 1].trim_start().starts_with('╭'), "{s}");

    // one entry per finished answer: the queue length whenever a new turn starts
    let mut at_start = vec![app.queue.len()];
    let mut cur = app.session.current_message();
    tick_until(&mut app, |a| {
        let c = a.session.current_message();
        if c.is_some() && c != cur {
            at_start.push(a.queue.len());
            cur = c;
        }
        !a.session.is_busy() && a.queue.is_empty()
    });
    // A (3 waiting), B (2 waiting); /effort runs as soon as B is done, and C starts right after it
    assert_eq!(at_start, vec![3, 2, 0]);
    assert_eq!(app.session.cfg.effort, "low");
    assert_eq!(user_texts(&app), vec![a.clone(), b.into(), c.into()]);
    assert_eq!(
        replies(&app),
        vec![format!("{}omega", "alpha ".repeat(40)), "Answer B.".into(), "Hello! How can I help?".into()]
    );
    let notice = app
        .session
        .messages
        .iter()
        .position(|m| m.role == Role::Notice && m.text.starts_with("effort set to low"))
        .unwrap();
    let c_at = app.session.messages.iter().position(|m| m.text == c).unwrap();
    assert!(notice < c_at);
    // each queued message is a new turn on top of the earlier answers
    let h: Vec<TurnStats> = app.session.history_stats.clone();
    assert_eq!((h[1].base.as_str(), h[1].reused), ("live", h[0].context));
    assert!(h[2].prompt_tokens > h[1].context, "{h:?}");
    assert_eq!(app.session.template_messages().len(), 6);

    app.tick();
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&format!("--- queue drained\n{s}"));
    assert!(!s.contains("queued (") && s.contains("● ready") && s.contains("effort low"), "{s}");
}

#[test]
fn queue_keys_ctrl_u_and_ctrl_c() {
    let mut app = App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=15"]), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    app.session.wait_ready().unwrap();
    let a = format!("FAKE_REPLY<<{}</think>{}>>", "hmm ".repeat(5), "word ".repeat(150));
    send(&mut app, &a);
    tick_until(&mut app, |a| a.session.live().map(|l| l.phase == Phase::Answering).unwrap_or(false));
    send(&mut app, "hello");
    send(&mut app, "second");
    send(&mut app, "third");
    assert_eq!(app.queue.len(), 3);

    // Ctrl+U on an empty input removes the last queued entry; with text it edits the line
    app.handle_event(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert_eq!(app.queue.iter().cloned().collect::<Vec<_>>(), vec!["hello".to_string(), "second".into()]);
    term.draw(|f| app.draw(f)).unwrap();
    assert!(screen(&term).contains("removed from the queue: third"));
    type_text(&mut app, "xyz");
    app.handle_event(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert!(app.input.is_empty());
    assert_eq!(app.queue.len(), 2);

    // Ctrl+C stops only the current reply; the queue waits DOUBLE_PRESS, then continues
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    let t_int = std::time::Instant::now();
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    assert!(s.contains("interrupted · 2 queued continue · Ctrl+C again clears the queue"), "{s}");
    tick_until(&mut app, |a| !a.session.is_busy());
    assert_eq!(app.session.last.as_ref().unwrap().end, "cancelled");
    app.tick();
    if t_int.elapsed() < DOUBLE_PRESS / 2 {
        assert!(!app.session.is_busy() && app.queue.len() == 2);
        term.draw(|f| app.draw(f)).unwrap();
        let s = screen(&term);
        dump(&format!("--- held after Ctrl+C\n{s}"));
        assert!(s.contains("⧗ queued (2) · continues in ") && s.contains("s · Ctrl+C clears"), "{s}");
    }
    tick_until(&mut app, |a| a.session.is_busy());
    assert!(t_int.elapsed() >= DOUBLE_PRESS);
    assert_eq!(app.queue.iter().cloned().collect::<Vec<_>>(), vec!["second".to_string()]);
    assert_eq!(user_texts(&app).last().unwrap(), "hello");

    // Ctrl+C twice quickly: stop this reply and clear the queue
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.queue.is_empty());
    term.draw(|f| app.draw(f)).unwrap();
    assert!(screen(&term).contains("queue cleared (1 entry)"));
    assert!(!app.quit);
    tick_until(&mut app, |a| !a.session.is_busy());
    let t0 = std::time::Instant::now();
    while t0.elapsed() < DOUBLE_PRESS + std::time::Duration::from_millis(200) {
        app.tick();
        assert!(!app.session.is_busy(), "nothing is left to send");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(user_texts(&app), vec![a, "hello".into()]);

    // idle with a (paused) queue: Ctrl+C clears the input, then the queue, then arms quitting
    app.queue.push("later");
    app.queue.paused = true;
    type_text(&mut app, "draft");
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.input.is_empty() && app.queue.len() == 1);
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.queue.is_empty() && !app.quit);
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.quit);
}

#[test]
fn queue_pauses_when_a_message_is_refused() {
    let cfg = SessionConfig { max_context: 400, compact_at: 0.0, max_new: 100, ..thinking() };
    let mut app = App::new(session_cfg(&["MICRINF_FAKE_TOKEN_DELAY_MS=5"], cfg), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    app.session.wait_ready().unwrap();
    send(&mut app, "FAKE_REPLY<<a</think>First answer.>>");
    let long = "word ".repeat(500).trim().to_string();
    app.input.set_text(&long);
    enter(&mut app);
    send(&mut app, "hello");
    assert_eq!(app.queue.len(), 2);
    wait_idle(&mut app);
    // the refused message is back in the input box; what follows it waits
    assert_eq!(app.input.text(), long);
    assert!(app.queue.paused);
    assert_eq!(app.queue.iter().cloned().collect::<Vec<_>>(), vec!["hello".to_string()]);
    assert!(app
        .session
        .messages
        .iter()
        .any(|m| m.role == Role::Error && m.text.starts_with("queued message not sent: the conversation is too long")));
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&format!("--- paused queue\n{s}"));
    assert!(s.contains("⧗ queued (1) · paused after an error · Enter resumes"), "{s}");
    for _ in 0..20 {
        app.tick();
    }
    assert!(!app.session.is_busy());
    // drop the long message (Ctrl+C clears the input), Enter on the empty input resumes the queue
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.input.is_empty() && app.queue.len() == 1);
    enter(&mut app);
    assert!(!app.queue.paused);
    wait_idle(&mut app);
    assert_eq!(user_texts(&app), vec!["FAKE_REPLY<<a</think>First answer.>>".to_string(), "hello".into()]);
    assert!(app.queue.is_empty());

    // paused queue + a new message: it is sent first, then the queue resumes
    app.queue.push("FAKE_REPLY<<q</think>From the queue.>>");
    app.queue.paused = true;
    send(&mut app, "FAKE_REPLY<<n</think>Sent first.>>");
    assert!(app.session.is_busy() && !app.queue.paused);
    wait_idle(&mut app);
    let r = replies(&app);
    assert_eq!(&r[r.len() - 2..], &["Sent first.".to_string(), "From the queue.".into()]);
}

#[test]
fn quit_and_help_run_at_once_while_busy() {
    let mut app = App::new(session(&["MICRINF_FAKE_TOKEN_DELAY_MS=15"]), false, None);
    app.session.wait_ready().unwrap();
    send(&mut app, &format!("FAKE_REPLY<<a</think>{}>>", "word ".repeat(100)));
    send(&mut app, "queued");
    // /help is shown right away (not queued); a mistyped command is reported right away
    send(&mut app, "/help");
    assert!(app.session.messages.iter().any(|m| m.role == Role::Notice && m.text.contains("Ctrl+U on an empty input")));
    send(&mut app, "/frobnicate");
    assert!(app.session.messages.iter().any(|m| m.role == Role::Error && m.text.contains("unknown command")));
    assert_eq!(app.queue.len(), 1);
    assert!(app.session.is_busy());
    // /quit exits at once; the queue is dropped with the app
    send(&mut app, "/quit");
    assert!(app.quit);
    assert_eq!(app.queue.len(), 1);
}

#[test]
fn auto_compact_and_queued_compact_between_queued_turns() {
    let cfg = SessionConfig { max_context: 600, compact_at: 0.5, max_new: 100, ..thinking() };
    let mut app = App::new(session_cfg(&[], cfg), false, None);
    let mut term = Terminal::new(TestBackend::new(100, 40)).unwrap();
    app.session.wait_ready().unwrap();
    let a = format!("{} FAKE_REPLY<<ok</think>Noted.>>", "alpha ".repeat(150));
    let b = format!("{} FAKE_REPLY<<fine</think>Second answer.>>", "beta ".repeat(150));
    send(&mut app, &a);
    // b would reach 50 % of the context: it is compacted before b is sent
    send(&mut app, &b);
    send(&mut app, "/compact");
    send(&mut app, "hello");
    assert_eq!(app.queue.len(), 3);
    wait_idle(&mut app);
    assert!(app.queue.is_empty());
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&format!("--- compactions between queued turns\n{s}"));

    let m = &app.session.messages;
    let pos = |pred: &dyn Fn(&micrinf::chat::session::ChatMessage) -> bool| m.iter().position(pred).unwrap();
    let summaries: Vec<usize> = m.iter().enumerate().filter(|(_, x)| x.role == Role::Summary).map(|(i, _)| i).collect();
    assert_eq!(summaries.len(), 2, "auto + /compact");
    let (a_at, b_at, c_at) = (pos(&|x| x.text == a), pos(&|x| x.text == b), pos(&|x| x.text == "hello"));
    assert!(
        a_at < summaries[0] && summaries[0] < b_at && b_at < summaries[1] && summaries[1] < c_at,
        "{a_at} {summaries:?} {b_at} {c_at}"
    );
    assert_eq!(replies(&app), vec!["Noted.".to_string(), "Second answer.".into(), "Hello! How can I help?".into()]);
    // the model's context: the second summary (which covers b's answer) and the last turn
    let tm = app.session.template_messages();
    assert_eq!(tm.len(), 3, "{tm:?}");
    assert!(tm[0]["content"].as_str().unwrap().contains("FAKE SUMMARY"));
    assert_eq!(tm[1]["content"], "hello");
    assert!(s.contains("conversation compacted: "), "{s}");
}

/// The real server binary with the fake model (killed on drop).
struct FakeServer {
    child: std::process::Child,
    base: String,
    state_dir: std::path::PathBuf,
}

impl FakeServer {
    fn start(name: &str, env: &[(&str, &str)]) -> FakeServer {
        use std::io::BufRead;
        let state_dir = std::env::temp_dir().join(format!("micrinf-tui-state-{}-{name}", std::process::id()));
        let model = common::model_dir();
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_micrinf"));
        cmd.args([
            "serve",
            "--model",
            model.to_str().unwrap(),
            "--fake",
            "--port",
            "0",
            "--state-dir",
            state_dir.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().unwrap();
        let mut lines = std::io::BufReader::new(child.stderr.take().unwrap()).lines();
        let base = loop {
            let line = lines.next().expect("server exited before listening").unwrap();
            if let Some(a) = line.strip_prefix("listening on ") {
                break a.trim().to_string();
            }
        };
        std::thread::spawn(move || for _ in lines.map_while(Result::ok) {});
        FakeServer { child, base, state_dir }
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.state_dir);
    }
}

#[test]
fn queue_works_attached_to_a_server() {
    use micrinf::chat::session::AttachInfo;
    use micrinf_server::client::RemoteEngine;
    let server = FakeServer::start("queue", &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10")]);
    let (tok, tpl) = assets();
    let info = AttachInfo { url: server.base.clone(), pid: server.child.id(), started: false, load_s: None };
    let session = Session::attach(tok, tpl, RemoteEngine::new(server.base.clone(), None), info, thinking(), None);
    let mut app = App::new(session, false, None);
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    app.session.wait_ready().unwrap();
    assert!(app.session.attached.is_some());

    let a = format!("FAKE_REPLY<<a</think>{}>>", "word ".repeat(200));
    send(&mut app, &a);
    tick_until(&mut app, |a| a.session.live().map(|l| l.phase == Phase::Answering).unwrap_or(false));
    send(&mut app, "FAKE_REPLY<<b</think>Answer B.>>");
    send(&mut app, "/effort low");
    send(&mut app, "hello");
    term.draw(|f| app.draw(f)).unwrap();
    let s = screen(&term);
    dump(&format!("--- attached, queue while generating\n{s}"));
    assert!(s.contains("⧗ queued (3)") && s.contains("1. FAKE_REPLY<<b") && s.contains("3. hello"), "{s}");

    // Ctrl+C stops the first reply on the server; the queue then runs in order
    app.handle_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL));
    wait_idle(&mut app);
    assert!(app.queue.is_empty());
    let h = &app.session.history_stats;
    assert_eq!(h.iter().map(|s| s.end.as_str()).collect::<Vec<_>>(), vec!["cancelled", "eos", "eos"]);
    assert_eq!(user_texts(&app), vec![a, "FAKE_REPLY<<b</think>Answer B.>>".into(), "hello".into()]);
    let r = replies(&app);
    assert_eq!(&r[1..], &["Answer B.".to_string(), "Hello! How can I help?".into()]);
    assert_eq!(app.session.cfg.effort, "low");
    // the second turn reused the interrupted prompt cached on the server
    assert!(matches!(h[1].base.as_str(), "live" | "snap") && h[1].reused >= h[0].prompt_tokens, "{h:?}");
    drop(app);
    drop(server);
}
