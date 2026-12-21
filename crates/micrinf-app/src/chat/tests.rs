use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use serde_json::{json, Value};

use super::*;
use crate::settings::Settings;

#[test]
fn effort_is_always_explicit() {
    let m: Vec<&str> =
        ["off", "low", "medium", "high", "xhigh", "max", "?"].iter().map(|e| super::reasoning_effort(e)).collect();
    assert_eq!(m, ["none", "low", "medium", "high", "xhigh", "max", "none"]);
}

#[test]
fn only_what_the_server_needs_is_sent() {
    use serde_json::json;
    let h = vec![
        json!({"role": "user", "content": "S", "summary": true}),
        json!({"role": "assistant", "content": "a", "reasoning_content": "", "stats": "✓ 1s", "finish": "stop"}),
        json!({"role": "assistant", "content": "b", "reasoning_content": "r"}),
        json!({"role": "notice", "content": "x"}),
        json!({"role": "user"}),
    ];
    assert_eq!(
        super::api_messages(&h),
        [
            json!({"role": "user", "content": "S"}),
            json!({"role": "assistant", "content": "a"}),
            json!({"role": "assistant", "content": "b", "reasoning_content": "r"}),
        ]
    );
}

#[test]
fn fitting_a_conversation_for_the_summary() {
    use super::{fit_messages, Fit};
    use serde_json::json;
    let msg = |role: &str, n: usize, r: usize| json!({"role": role, "content": "가".repeat(n), "reasoning_content": "r".repeat(r)});
    let total = |v: &[serde_json::Value]| v.iter().map(super::chars).sum::<usize>();
    let h =
        vec![msg("user", 1000, 0), msg("assistant", 2000, 3000), msg("user", 500, 0), msg("assistant", 30000, 5000)];
    // fits: unchanged
    let (out, fit) = fit_messages(&h, 100_000);
    assert_eq!((out, fit), (h.clone(), Fit::default()));
    // cutting the long last reply is enough: everything before it stays as it was (the server's cached prefix)
    let (out, fit) = fit_messages(&h, 34_000);
    assert_eq!((fit.truncated, fit.omitted), (1, 0), "{fit:?}");
    assert!(total(&out) <= 34_000, "{}", total(&out));
    assert_eq!(out[..3], h[..3]);
    assert!(out[3]["content"].as_str().unwrap().contains("characters left out"));
    // the long last reply is cut in the middle; the short messages stay whole
    let (out, fit) = fit_messages(&h, 8000);
    assert_eq!((fit.truncated, fit.omitted), (1, 0), "{fit:?}");
    assert!(total(&out) <= 8000, "{}", total(&out));
    assert_eq!(out.len(), 4);
    assert_eq!(out[0]["content"], h[0]["content"]);
    assert!(out[3]["content"].as_str().unwrap().contains("characters left out"));
    // very small: the oldest messages are left out (with a note), the rest is cut
    let many: Vec<_> = (0..40).map(|i| msg(if i % 2 == 0 { "user" } else { "assistant" }, 3000, 100)).collect();
    let (out, fit) = fit_messages(&many, 5000);
    assert!(fit.omitted > 0, "{fit:?}");
    assert!(total(&out) <= 5000 + 200, "{}", total(&out));
    assert!(out[0]["content"].as_str().unwrap().contains(&format!("first {} messages", fit.omitted)));
    assert!(out.last().unwrap()["content"].as_str().unwrap().chars().count() <= 3000);
    assert_eq!(super::refused_tokens("However, your messages resulted in 4321 tokens."), Some(4321));
    assert_eq!(super::refused_tokens("prompt is too long"), None);
    assert!(super::COMPACT_PROMPT.starts_with("Summarize the conversation so far"));
}

#[test]
fn context_thresholds() {
    use super::{compact_due, context_notice};
    use serde_json::json;
    // the notice from 80 %
    assert!(!context_notice(3276, 4096) && context_notice(3277, 4096));
    assert!(!context_notice(0, 0));
    assert!(!context_notice(104_857, 131_072) && context_notice(104_858, 131_072));
    // auto-compact when the next message takes the conversation over 90 %
    let conv = |reply: usize, next: usize| {
        vec![
            json!({"role": "user", "content": "q".repeat(100)}),
            json!({"role": "assistant", "content": "a".repeat(reply)}),
            json!({"role": "user", "content": "n".repeat(next)}),
        ]
    };
    // 1 token per character: 3000 used + a short message stays under 3686 (90 % of 4096)
    assert!(!compact_due(&conv(2900, 10), 3000, 4096));
    assert!(compact_due(&conv(2900, 700), 3000, 4096));
    // 85 % in use (over the notice, under auto-compact) and a short message: not yet
    assert!(context_notice(3482, 4096) && !compact_due(&conv(3382, 20), 3482, 4096));
    assert!(compact_due(&conv(3600, 100), 3700, 4096));
    // nothing to summarize (no reply yet, or a continued chat holding only its summary)
    let first = vec![json!({"role": "user", "content": "x".repeat(5000)})];
    assert!(!compact_due(&first, 0, 4096));
    let cont = vec![
        json!({"role": "user", "content": "summary", "summary": true}),
        json!({"role": "user", "content": "x".repeat(5000)}),
    ];
    assert!(!compact_due(&cont, 60, 4096));
    assert!(!compact_due(&[], 4000, 4096));
}

#[test]
fn merges_split_tool_calls() {
    use serde_json::json;
    let mut calls = vec![];
    super::merge_tool_call(
        &mut calls,
        &json!({"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"pa"}}),
    );
    super::merge_tool_call(&mut calls, &json!({"index": 0, "function": {"arguments": "th\": \"a\"}"}}));
    super::merge_tool_call(
        &mut calls,
        &json!({"index": 1, "id": "call_2", "function": {"name": "list_dir", "arguments": "{}"}}),
    );
    assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"a\"}");
    assert_eq!(calls[1]["id"], "call_2");
}

/// A `micrinf-server --fake` on a free port, for as long as this lives.
struct FakeServer {
    child: Child,
    url: String,
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The release build of the server (`cargo build --release -p micrinf-server`), or None to skip the test. A build older
/// than the sources it is made of would test the old server, so that fails; and a missing one fails too where CI is set.
fn server_binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MICRINF_TEST_SERVER") {
        return Some(PathBuf::from(p));
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| root.join("target"));
    let bin = target.join("release/micrinf-server");
    let Ok(built) = std::fs::metadata(&bin).and_then(|m| m.modified()) else {
        assert!(std::env::var_os("CI").is_none(), "no micrinf-server binary: cargo build --release -p micrinf-server");
        return None;
    };
    fn newest(dir: &Path) -> std::time::SystemTime {
        let mut t = std::time::SystemTime::UNIX_EPOCH;
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                t = t.max(newest(&p));
            } else if p.extension().is_some_and(|x| x == "rs") {
                t = t.max(e.metadata().and_then(|m| m.modified()).unwrap_or(t));
            }
        }
        t
    }
    for src in ["micrinf-server/src", "engine/common/src"] {
        let newer = newest(&root.join("crates").join(src)) > built;
        assert!(!newer, "{src} is newer than the micrinf-server binary: cargo build --release -p micrinf-server");
    }
    Some(bin)
}

fn start_fake(tmp: &Path, extra: &[&str], env: &[(&str, &str)]) -> Option<FakeServer> {
    start_fake_with(tmp, extra, env, false)
}

/// `vision`: the model folder has a vision part (empty files, the fake reads none), so the server takes images.
fn start_fake_with(tmp: &Path, extra: &[&str], env: &[(&str, &str)], vision: bool) -> Option<FakeServer> {
    let Some(bin) = server_binary() else {
        eprintln!(
            "skipped: no micrinf-server binary (cargo build --release -p micrinf-server, or set MICRINF_TEST_SERVER)"
        );
        return None;
    };
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-server/tests/fixtures/model");
    let model = tmp.join("model");
    std::fs::create_dir_all(model.join("tokenizer")).unwrap();
    let tok = Command::new("/usr/bin/gunzip").arg("-c").arg(fixtures.join("tokenizer.json.gz")).output().unwrap();
    std::fs::write(model.join("tokenizer/tokenizer.json"), tok.stdout).unwrap();
    std::fs::copy(fixtures.join("chat_template.jinja"), model.join("tokenizer/chat_template.jinja")).unwrap();
    if vision {
        std::fs::create_dir_all(model.join("vision")).unwrap();
        for f in ["config.json", "vision.safetensors"] {
            std::fs::write(model.join("vision").join(f), b"{}").unwrap();
        }
    }
    let mut child = Command::new(bin)
        .args(["--fake", "--port", "0", "--no-state-file"])
        .args(extra)
        .arg("--model")
        .arg(&model)
        .arg("--state-dir")
        .arg(tmp.join("state"))
        // memory checks as on a 64 GB Mac whatever runs the test (CI runners have a few GB); a test's own env wins
        .env("MICRINF_WORKING_SET", (48u64 << 30).to_string())
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(u) = line.split("listening on ").nth(1) {
                let _ = tx.send(u.trim().to_string());
            }
        }
    });
    let url = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("the fake server did not start");
    let s = FakeServer { child, url };
    let server = Server { url: s.url.clone(), api_key: None };
    for _ in 0..100 {
        if crate::server::daemon::probe(&server).is_some_and(|st| st["state"] == "ready") {
            return Some(s);
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("the fake server did not get ready");
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("micrinf-chat-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn chat_turn_against_the_fake_server() {
    let d = tmp("turn");
    let Some(server) = start_fake(&d, &[], &[]) else { return };
    let events = Mutex::new(vec![]);
    let active = Mutex::new(Active::default());
    let t = Turn {
        server: Server { url: server.url.clone(), api_key: None },
        id: 7,
        history: vec![json!({"role": "user", "content": "FAKE_REPLY<<think</think>Hello there.>>"})],
        effort: "high".into(),
        settings: crate::settings::Settings::default(),
        docs: None,
    };
    turn(t, &active, &|e| events.lock().unwrap().push(e));
    let events = events.into_inner().unwrap();
    let done = events.iter().rev().find(|e| e["ev"] == "done" || e["ev"] == "error").expect("no done event");
    assert_eq!(done["ev"], "done", "{done}");
    assert_eq!(done["cancelled"], false);
    let msgs = done["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0]["role"], "assistant");
    assert_eq!(msgs[0]["content"], "Hello there.");
    assert_eq!(msgs[0]["reasoning_content"], "think");
    assert!(events.iter().any(|e| e["ev"] == "think"));
    assert!(events.iter().any(|e| e["ev"] == "text"));
}

/// Stop during the answer: the server ends the job, so the partial answer is all the text it generated and the
/// next turn continues from live (only the new messages are prefilled).
#[test]
fn stopped_answer_continues_from_live() {
    let d = tmp("stop");
    let Some(fake) = start_fake(&d, &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]) else { return };
    let server = || Server { url: fake.url.clone(), api_key: None };
    let reply = "Here is a long~|~ish answer that keeps go~|~ing for a while, word after word, un~|~til the user \
                 stops it some~|~where in the mid~|~dle of it. "
        .repeat(3);
    let mut history = vec![json!({"role": "user", "content": format!("FAKE_REPLY<<{reply}>>")})];
    let events = Mutex::new(vec![]);
    let active = Mutex::new(Active::default());
    let t = Turn {
        server: server(),
        id: 1,
        history: history.clone(),
        effort: "off".into(),
        settings: Settings::default(),
        docs: None,
    };
    turn(t, &active, &|e| {
        let n = events.lock().unwrap().iter().filter(|e: &&Value| e["ev"] == "text").count();
        if e["ev"] == "text" && n == 20 {
            stop(&active);
        }
        events.lock().unwrap().push(e);
    });
    let events = events.into_inner().unwrap();
    let done = events.iter().find(|e| e["ev"] == "done").expect("no done event");
    assert_eq!(done["cancelled"], true, "{done}");
    let content = done["messages"][0]["content"].as_str().unwrap().to_string();
    let full = reply.replace("~|~", "");
    assert!(full.starts_with(&content) && content.len() > 10 && content.len() < full.len() - 20, "{content:?}");
    // the server ended the stream (its usage chunk arrived)
    let answer = done["usage"]["completion_tokens"].as_u64().expect("no usage");
    assert!(answer >= 20, "{done}");

    history.extend(done["messages"].as_array().unwrap().iter().cloned());
    history.push(json!({"role": "user", "content": "go on"}));
    let ev = run(|a, emit| {
        turn(
            Turn { server: server(), id: 2, history, effort: "off".into(), settings: Settings::default(), docs: None },
            a,
            emit,
        )
    });
    let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
    // closing the connection instead: live holds tokens the app never got, so the server continues from the
    // first prompt and prefills the whole partial answer again
    let u = &done["usage"];
    let prefilled =
        u["prompt_tokens"].as_u64().unwrap() - u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(prefilled < answer, "only the new messages are prefilled: {u}");
}

/// Two requests at once (`--max-concurrency 2`): the status lists both; the app's reply is interactive (its
/// header) and named as this app's, another request keeps the priority it asks for.
#[test]
fn active_requests_in_the_status() {
    use crate::server::daemon::{active_requests, probe, Rates};
    let d = tmp("conc");
    let Some(fake) = start_fake(&d, &["--max-concurrency", "2"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]) else {
        return;
    };
    let server = Server { url: fake.url.clone(), api_key: None };
    let long = format!("FAKE_REPLY<<{}>>", "word after word, ".repeat(150));
    // another client's request, asking for the side priority
    let body = json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": long}]});
    let (resp, other) = http::request(
        &server.url,
        "POST",
        "/v1/chat/completions",
        None,
        &[("x-micrinf-priority", "side")],
        Some(&body),
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let reader = std::thread::spawn(move || resp.read_all().unwrap_or_default());
    let active = Mutex::new(Active::default());
    let mut seen = vec![];
    std::thread::scope(|sc| {
        let t = Turn {
            server: server.clone(),
            id: 1,
            history: vec![json!({"role": "user", "content": long.clone()})],
            effort: "off".into(),
            settings: Settings::default(),
            docs: None,
        };
        let a = &active;
        sc.spawn(move || turn(t, a, &|_| {}));
        let mut rates = Rates::default();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15) {
            let own = active.lock().unwrap().job_id();
            let st = probe(&server).unwrap();
            seen = active_requests(&st, own, &mut rates, t0.elapsed().as_secs_f64());
            if own.is_some() && seen.len() == 2 && seen.iter().all(|r| r.state == "decode") {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        stop(&active);
    });
    http::abort(&other);
    let _ = reader.join();
    assert_eq!(seen.len(), 2, "{seen:?}");
    let mine = seen.iter().find(|r| r.priority == "interactive").expect("no interactive request");
    assert_eq!(mine.client, "app");
    let side = seen.iter().find(|r| r.priority == "side").expect("no side request");
    assert_eq!(side.client, "app", "named by the server from the User-Agent");
    assert_ne!(mine.req_id, side.req_id);
}

fn run(f: impl FnOnce(&Mutex<Active>, &dyn Fn(Value))) -> Vec<Value> {
    let events = Mutex::new(vec![]);
    let active = Mutex::new(Active::default());
    f(&active, &|e| events.lock().unwrap().push(e));
    events.into_inner().unwrap()
}

/// The live context change against the fake server: `POST /engine/v1/context` changes the size (the status then
/// reports it), and the server has the plan for the slider of Settings.
#[test]
fn live_context_change_or_fallback() {
    use crate::server::daemon::{context_plan, probe, set_context, ContextChange};
    let d = tmp("ctx");
    let Some(fake) = start_fake(&d, &["--max-context", "4096"], &[]) else { return };
    let server = Server { url: fake.url.clone(), api_key: None };
    let ContextChange::Changed { max_context, previous, .. } = set_context(&server, 8192) else {
        panic!("the server of this build changes the context live")
    };
    assert_eq!((max_context, previous), (8192, Some(4096)));
    assert_eq!(probe(&server).unwrap()["max_context"], 8192);
    // the server's plan limits the slider of Settings
    let sp = context_plan(&server).expect("no plan");
    assert!(sp["max_context_fits"].as_u64().is_some_and(|fits| fits >= 8192), "{sp}");
    // out of range: the server's 400
    assert!(matches!(set_context(&server, 0), ContextChange::Invalid(_)));
}

/// A small context (4096) filled by one long reply: finish_reason=length at the full context, a refused
/// follow-up, then Compact (shortening the conversation to fit) and the continued chat's first turn.
#[test]
fn full_context_and_compact_against_the_fake_server() {
    let d = tmp("compact");
    let Some(fake) = start_fake(&d, &["--max-context", "4096"], &[]) else { return };
    let server = || Server { url: fake.url.clone(), api_key: None };
    let words = "lorem ipsum dolor sit amet ".repeat(500);
    let first = format!("FAKE_REPLY<<{words}>>");
    let mut history = vec![json!({"role": "user", "content": first})];
    let ev = run(|a, emit| {
        turn(
            Turn {
                server: server(),
                id: 1,
                history: history.clone(),
                effort: "off".into(),
                settings: Settings::default(),
                docs: None,
            },
            a,
            emit,
        )
    });
    let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
    assert_eq!(done["finish"], "length", "{done}");
    let u = &done["usage"];
    let used = u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap();
    assert!(used >= 4094, "the reply should fill the context: {u}");
    history.extend(done["messages"].as_array().unwrap().iter().cloned());
    history.last_mut().unwrap()["stats"] = json!("✓ display only");
    // the page shows the 80 % notice; with auto-compact on (the default) the app summarizes before the next
    // message instead of sending it
    assert!(context_notice(used as usize, 4096));
    let mut next = history.clone();
    next.push(json!({"role": "user", "content": "and then?"}));
    assert!(compact_due(&next, used as usize, 4096));
    // an earlier, shorter state of the same chat: no notice, no compaction
    assert!(!context_notice(3000, 4096) && !compact_due(&next, 3000, 4096));

    // with auto-compact off the message is sent and does not fit: refused with the server's message (the page
    // shows one line with "summarize and continue" and "increase context")
    let ev = run(|a, emit| {
        turn(
            Turn {
                server: server(),
                id: 2,
                history: next,
                effort: "off".into(),
                settings: Settings::default(),
                docs: None,
            },
            a,
            emit,
        )
    });
    let err = ev.iter().find(|e| e["ev"] == "error").expect("no refusal");
    assert_eq!(err["refused"], true);
    assert_eq!(err["status"], 400);
    assert!(err["msg"].as_str().unwrap().contains("maximum context length"), "{err}");

    // Compact, with the context size known from the last turn: shortened up front, then summarized
    for (id, tokens) in [(3u64, used as usize), (4, 10)] {
        // tokens = 10: a wrong estimate, so the server refuses the first try and the app measures and cuts again
        let ev = run(|a, emit| {
            compact(Compact { server: server(), id, history: history.clone(), tokens, max_context: 4096 }, a, emit)
        });
        let c = ev.iter().find(|e| e["ev"] == "compacted").expect("no compacted event");
        assert!(c.get("error").is_none(), "{c}");
        assert_eq!(c["cancelled"], false);
        assert!(c["summary"].as_str().unwrap().starts_with("FAKE SUMMARY"), "{c}");
        assert!(c["content"].as_str().unwrap().starts_with(SUMMARY_INTRO));
        assert!(c["fit"]["truncated"].as_u64().unwrap() > 0, "{c}");
        assert_eq!(ev.iter().any(|e| e["ev"] == "compact_note"), tokens == 10, "{ev:?}");

        // the continued chat: the summary (a user message) and the next question
        let cont = vec![
            json!({"role": "user", "content": c["content"], "summary": true}),
            json!({"role": "user", "content": "FAKE_REPLY<<Continuing.>>"}),
        ];
        let ev = run(|a, emit| {
            turn(
                Turn {
                    server: server(),
                    id: 9,
                    history: cont,
                    effort: "off".into(),
                    settings: Settings::default(),
                    docs: None,
                },
                a,
                emit,
            )
        });
        let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
        assert_eq!(done["messages"][0]["content"], "Continuing.");
        assert_eq!(done["finish"], "stop");
    }
}

fn picture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-server/tests/fixtures/images").join(name);
    let mime = if name.ends_with(".png") { "image/png" } else { "image/jpeg" };
    json!({"mime": mime, "data": crate::base64(&std::fs::read(path).unwrap()), "w": 24, "h": 16})
}

#[test]
fn images_become_content_parts_of_their_user_message() {
    let (a, b) = (picture("rgb.png"), picture("baseline.jpg"));
    let h = vec![
        json!({"role": "user", "content": "what are these?", "images": [a, b]}),
        json!({"role": "assistant", "content": "two pictures", "images": [a]}),
        json!({"role": "user", "content": "", "images": [a]}),
        // not taken: an odd type, no data, and a message whose images are all of that kind
        json!({"role": "user", "content": "x", "images": [{"mime": "image/gif", "data": "R0lG"}, {"mime": "image/png", "data": ""}]}),
    ];
    let sent = api_messages(&h);
    let url = |i: &Value| format!("data:{};base64,{}", i["mime"].as_str().unwrap(), i["data"].as_str().unwrap());
    assert_eq!(
        sent[0],
        json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url(&a)}},
            {"type": "image_url", "image_url": {"url": url(&b)}},
            {"type": "text", "text": "what are these?"}]})
    );
    // only user messages carry images
    assert_eq!(sent[1], json!({"role": "assistant", "content": "two pictures"}));
    // images alone: no empty text part
    assert_eq!(sent[2]["content"].as_array().unwrap().len(), 1);
    // nothing usable left: the message is sent as plain text, as one without images
    assert_eq!(sent[3], json!({"role": "user", "content": "x"}));
}

#[test]
fn a_chat_without_images_is_sent_as_before() {
    let h = vec![
        json!({"role": "user", "content": "q", "images": []}),
        json!({"role": "assistant", "content": "a", "reasoning_content": "r", "stats": "s"}),
    ];
    assert_eq!(
        api_messages(&h),
        [
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a", "reasoning_content": "r"})
        ]
    );
}

#[test]
fn images_count_as_prompt_tokens_in_the_estimates() {
    let big = json!({"mime": "image/png", "data": "AA", "w": 2000, "h": 2000});
    let small = json!({"mime": "image/png", "data": "AA", "w": 100, "h": 100});
    let unknown = json!({"mime": "image/png", "data": "AA"});
    let tokens = |i: &Value| image_tokens(&json!({"role": "user", "content": "", "images": [i]}));
    // one token per 32 x 32 pixels, between the server's smallest and largest area
    assert_eq!((tokens(&big), tokens(&small), tokens(&unknown)), (1536, 64, 1536));
    // a message of images alone makes the conversation due for a summary earlier than its text says
    let h = vec![
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "a"}),
        json!({"role": "user", "content": "look", "images": [big.clone(), big.clone()]}),
    ];
    assert!(compact_due(&h, 1000, 4096));
    assert!(!compact_due(
        &h[..2].iter().cloned().chain([json!({"role": "user", "content": "look"})]).collect::<Vec<_>>(),
        1000,
        4096
    ));
    // after a long text an image still counts at its own tokens, not at the text's tokens per character
    let h = vec![
        json!({"role": "user", "content": "a".repeat(9000)}),
        json!({"role": "assistant", "content": "b".repeat(3000)}),
        json!({"role": "user", "content": "look", "images": [big]}),
    ];
    assert!(compact_due(&h, 3000, 4096 + 512));
}

#[test]
fn fitting_keeps_the_images_of_the_messages_it_keeps() {
    let img = json!({"mime": "image/png", "data": "AA", "w": 1024, "h": 1024});
    let h = vec![
        json!({"role": "user", "content": "a".repeat(20_000), "images": [img.clone()]}),
        json!({"role": "assistant", "content": "b".repeat(20_000)}),
        json!({"role": "user", "content": "c".repeat(3000), "images": [img.clone()]}),
    ];
    let (out, fit) = fit_messages(&plain_messages(&h), 12_000);
    assert!(fit.truncated > 0 || fit.omitted > 0, "{fit:?}");
    let total: usize = out.iter().map(chars).sum();
    assert!(total <= 12_000, "{total}");
    for m in &out {
        if m["images"].is_array() {
            assert_eq!(m["images"].as_array().unwrap().len(), 1);
        }
    }
    // a conversation of images that fits is returned as it is
    let (same, fit) = fit_messages(&plain_messages(&h[2..]), 50_000);
    assert_eq!((same.len(), fit), (1, Fit::default()));
}

/// The images reach the model: the prompt of the same words is longer by the image's rows (the fake server counts
/// them as the real one), a chat can go on after the image message, and Compact reads a conversation with images.
#[test]
fn images_against_the_fake_server() {
    let d = tmp("images");
    let Some(fake) = start_fake_with(&d, &[], &[], true) else { return };
    let server = || Server { url: fake.url.clone(), api_key: None };
    let st = crate::server::daemon::probe(&server()).unwrap();
    assert_eq!(st["images"], true);
    let ask = |id: u64, history: Vec<Value>| {
        let ev = run(|a, emit| {
            turn(
                Turn { server: server(), id, history, effort: "off".into(), settings: Settings::default(), docs: None },
                a,
                emit,
            )
        });
        ev.into_iter().find(|e| e["ev"] == "done" || e["ev"] == "error").expect("no end event")
    };
    let words = "FAKE_REPLY<<A picture.>>";
    let plain = ask(1, vec![json!({"role": "user", "content": words})]);
    let with = ask(2, vec![json!({"role": "user", "content": words, "images": [picture("rgb.png")]})]);
    assert_eq!(with["ev"], "done", "{with}");
    assert_eq!(with["messages"][0]["content"], "A picture.");
    let rows = with["usage"]["prompt_tokens"].as_u64().unwrap() - plain["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(rows >= 64, "the image should add its rows to the prompt, added {rows}");

    // the next turn of that chat, and the summary of it
    let mut h = vec![json!({"role": "user", "content": words, "images": [picture("rgb.png")], "stats": "x"})];
    h.extend(with["messages"].as_array().unwrap().iter().cloned());
    h.push(json!({"role": "user", "content": "FAKE_REPLY<<And more.>>"}));
    assert_eq!(ask(3, h.clone())["messages"][0]["content"], "And more.");
    h.pop();
    let ev =
        run(|a, emit| compact(Compact { server: server(), id: 4, history: h, tokens: 0, max_context: 65536 }, a, emit));
    let c = ev.iter().find(|e| e["ev"] == "compacted").unwrap();
    assert!(c.get("error").is_none() && c["summary"].as_str().unwrap().starts_with("FAKE SUMMARY"), "{c}");

    // more than the server takes in one request is refused with its message, not lost
    let most = st["max_images"].as_u64().unwrap() as usize;
    let more = vec![json!({"role": "user", "content": words, "images": vec![picture("rgb.png"); most + 1]})];
    let e = ask(5, more);
    assert_eq!((e["ev"].as_str(), e["status"].as_u64()), (Some("error"), Some(400)), "{e}");
}

/// A server whose model has no vision part says so, and answers a message with images in text.
#[test]
fn a_model_without_a_vision_part_is_told_apart() {
    let d = tmp("no-images");
    let Some(fake) = start_fake(&d, &[], &[]) else { return };
    let st = crate::server::daemon::probe(&Server { url: fake.url.clone(), api_key: None }).unwrap();
    assert_eq!(st["images"], false);
}
