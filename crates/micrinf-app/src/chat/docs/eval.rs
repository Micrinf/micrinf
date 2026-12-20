//! A measurement, not a test (`cargo test -p micrinf-app eval -- --ignored --nocapture`): the questions of
//! `$MICRINF_EVAL/questions.json` asked through the app's own turn code against the server at `$MICRINF_EVAL_URL`, with the
//! documents of `$MICRINF_HOME`. Settings (environment):
//! - `MICRINF_EVAL_MODE`: `tools` (the app's turn: catalogue, rules, tools), `whole` (all the documents' text in the user
//!   message), `none` (the question alone), `rules` (only the rules as a system message), `empty` (tools and rules, no
//!   document).
//! - `MICRINF_EVAL_STYLE`: the catalogue's style (0 outline, 1 names and pages, 2 count only).
//! - `MICRINF_EVAL_ONLY` (kinds), `MICRINF_EVAL_IDX` (question numbers), `MICRINF_EVAL_SCOPE` (document ids) limit the run.
//! - `MICRINF_EVAL_SEQ`: `chat:question,chat:question,...` runs the questions in that order, a new chat label starting a
//!   new conversation, an old one continuing it (the figures of each turn tell what the server reused).
//! - `MICRINF_EVAL_HISTORY`: a file with the messages (JSON array) every chat starts with.
//! - `MICRINF_EVAL_EFFORT` (default `off`), `MICRINF_EVAL_GREEDY` (any value: temperature 0).
//!
//! One JSON line per question goes to `$MICRINF_EVAL_OUT`.
use std::io::Write;
use std::time::Instant;

use super::*;
use crate::settings::Settings;

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}
fn list(k: &str) -> Vec<String> {
    env(k).map(|s| s.split(',').map(String::from).collect()).unwrap_or_default()
}

#[test]
#[ignore = "needs a running server and the documents of the evaluation"]
fn eval() {
    let Some(url) = env("MICRINF_EVAL_URL") else { return };
    let dir = PathBuf::from(env("MICRINF_EVAL").unwrap());
    let mode = env("MICRINF_EVAL_MODE").unwrap_or_else(|| "tools".into());
    if env("MICRINF_EVAL_LAYOUT").as_deref() == Some("after") {
        crate::chat::docs::LIST_IN_QUESTION.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(s) = env("MICRINF_EVAL_STYLE") {
        crate::docsearch::tools::STYLE.store(s.parse().unwrap(), std::sync::atomic::Ordering::Relaxed);
    }
    let (only, idx, scope_ids, seq) =
        (list("MICRINF_EVAL_ONLY"), list("MICRINF_EVAL_IDX"), list("MICRINF_EVAL_SCOPE"), list("MICRINF_EVAL_SEQ"));
    let qs: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("questions.json")).unwrap()).unwrap();
    let qs = qs["questions"].as_array().unwrap().clone();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(env("MICRINF_EVAL_OUT").unwrap()).unwrap();
    let home = crate::ocr::home();
    let entries = crate::ocr::list(&home).unwrap();
    let ids: Vec<String> =
        if scope_ids.is_empty() { entries.iter().map(|e| e.id.clone()).collect() } else { scope_ids };
    let docs = crate::ocr::chatdocs::load_docs(&home, &entries, &ids).unwrap();
    let whole_text: String = docs
        .iter()
        .map(|d| format!("<document name=\"{}\">\n{}\n</document>", d.name, d.pages.join("\n\n")))
        .collect::<Vec<_>>()
        .join("\n\n");
    // what to ask: (chat label, question number)
    let plan: Vec<(String, usize)> = if seq.is_empty() {
        (0..qs.len())
            .filter(|n| idx.is_empty() || idx.contains(&n.to_string()))
            .filter(|n| only.is_empty() || only.iter().any(|k| k == qs[*n]["kind"].as_str().unwrap()))
            .map(|n| (format!("q{n}"), n))
            .collect()
    } else {
        seq.iter()
            .map(|s| {
                let (c, n) = s.split_once(':').unwrap();
                (c.to_string(), n.parse().unwrap())
            })
            .collect()
    };
    if mode == "tools" && env("MICRINF_EVAL_WARM").is_some() {
        // the app's warm-up before the first chat: the start of a chat with these documents, one token
        let on: HashSet<String> = ids.iter().cloned().collect();
        let ctx = DocCtx {
            index: Arc::new(Index::new(docs.clone())),
            scope: Box::new(move || on.clone()),
            vision: false,
            max_images: 0,
            home: home.clone(),
        };
        let t0 = Instant::now();
        super::warm(
            &super::super::Server { url: url.clone(), api_key: None },
            "off",
            &Settings::default(),
            &ctx,
            &Mutex::new(Active::default()),
            &std::sync::atomic::AtomicBool::new(false),
        );
        eprintln!("warm-up: {:.2} s", t0.elapsed().as_secs_f64());
    }
    let mut settings = Settings::default();
    if env("MICRINF_EVAL_GREEDY").is_some() {
        settings.sampling.mode = "greedy".into();
    }
    let start: Vec<Value> = env("MICRINF_EVAL_HISTORY")
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .unwrap_or_default();
    let mut chats: std::collections::HashMap<String, Vec<Value>> = Default::default();
    let mut turn_no: std::collections::HashMap<String, usize> = Default::default();
    for (label, n) in plan {
        let q = &qs[n];
        let (kind, question) = (q["kind"].as_str().unwrap(), q["q"].as_str().unwrap());
        let hist = chats.entry(label.clone()).or_insert_with(|| start.clone());
        let content = if mode == "whole" && hist.is_empty() {
            format!("{whole_text}\n\n{question}")
        } else {
            question.to_string()
        };
        hist.push(json!({"role": "user", "content": content}));
        let mut history = hist.clone();
        if mode == "rules" && history.len() == 1 {
            history.insert(0, json!({"role": "system", "content": RULES}));
        }
        let ctx = (mode == "tools" || mode == "empty").then(|| {
            let (docs, on): (Vec<_>, HashSet<String>) =
                if mode == "empty" { (vec![], HashSet::new()) } else { (docs.clone(), ids.iter().cloned().collect()) };
            DocCtx {
                index: Arc::new(Index::new(docs)),
                scope: Box::new(move || on.clone()),
                vision: false,
                max_images: 0,
                home: home.clone(),
            }
        });
        let events = Mutex::new(Vec::new());
        let active = Mutex::new(Active::default());
        let t = Turn {
            server: super::super::Server { url: url.clone(), api_key: None },
            id: 1,
            history,
            effort: env("MICRINF_EVAL_EFFORT").unwrap_or_else(|| "off".into()),
            settings: settings.clone(),
            docs: ctx,
        };
        let t0 = Instant::now();
        let first = Mutex::new(None::<f64>);
        super::super::turn(t, &active, &|e| {
            if matches!(e["ev"].as_str(), Some("text" | "think" | "doc_step")) && first.lock().unwrap().is_none() {
                *first.lock().unwrap() = Some(t0.elapsed().as_secs_f64());
            }
            events.lock().unwrap().push(e)
        });
        let secs = t0.elapsed().as_secs_f64();
        let ev = events.into_inner().unwrap();
        let done = ev.iter().find(|e| e["ev"] == "done" || e["ev"] == "error").cloned().unwrap_or(Value::Null);
        let msgs = done["messages"].as_array().cloned().unwrap_or_default();
        let answer = msgs.last().and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
        // the chat goes on: the note the turn made stays with its user message, then what the turn added
        if let Some(note) = ev.iter().find(|e| e["ev"] == "docs_note") {
            if let Some(last) = hist.iter_mut().rev().find(|m| m["role"] == "user") {
                last["docs_note"] = note["note"].clone();
            }
        }
        hist.extend(msgs);
        let calls: Vec<Value> = ev.iter().filter(|e| e["ev"] == "doc_step").map(|e| e["step"].clone()).collect();
        let tn = turn_no.entry(label.clone()).or_default();
        *tn += 1;
        let usage = &done["usage"];
        let (pt, cached) = (
            usage["prompt_tokens"].as_u64().unwrap_or(0),
            usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
        );
        let line = json!({"n": n, "mode": mode, "style": env("MICRINF_EVAL_STYLE"), "scope": ids.len(), "chat": label, "turn": *tn, "kind": kind, "q": question,
            "expect": q["expect"], "answer": answer, "rounds": ev.iter().filter(|e| e["ev"] == "round").count() + 1, "calls": calls,
            "prompt_tokens": pt, "new_tokens": pt.saturating_sub(cached), "completion_tokens": usage["completion_tokens"], "cached": cached,
            "secs": secs, "first_token": *first.lock().unwrap(), "error": done["msg"]});
        writeln!(out, "{line}").unwrap();
        println!(
            "{label}#{tn} {kind}: {secs:.1}s prompt {pt} new {} -> {}",
            pt.saturating_sub(cached),
            answer.chars().take(60).collect::<String>()
        );
    }
}
