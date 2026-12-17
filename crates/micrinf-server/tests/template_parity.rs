//! Byte-for-byte parity of the minijinja chat-template rendering (and the Rust tokenizer's ids) with the Python
//! reference. Expected outputs were rendered once with the Python reference (jinja2 + tokenizers) and are checked in.
mod common;

use std::path::PathBuf;

use micrinf_server::text::template::ChatTemplate;
use micrinf_server::text::tokenizer::Tok;

fn first_diff(a: &str, b: &str) -> String {
    let i = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    let lo = i.saturating_sub(60);
    let ctx = |s: &str| s.get(lo..(i + 60).min(s.len())).unwrap_or("<non-boundary>").to_string();
    format!("first difference at byte {i}\n  rust:   {:?}\n  python: {:?}", ctx(a), ctx(b))
}

#[test]
fn template_matches_python_jinja2() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("template_cases.json")).unwrap()).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("template_expected.json")).unwrap()).unwrap();
    let tpl = ChatTemplate::load(&common::chat_template()).unwrap();
    let tok = Tok::load(&common::tokenizer_json()).unwrap();

    let mut failures = vec![];
    let (mut n_text, mut n_ids, mut n_err) = (0, 0, 0);
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let exp = &expected[name];
        let tools = case.get("tools").filter(|t| !t.is_null());
        let effort = case.get("effort").and_then(|e| e.as_str());
        let got = tpl.render(&case["messages"], tools, effort, true);
        match (got, exp.get("error")) {
            (Err(_), Some(_)) => n_err += 1,
            (Err(e), None) => failures.push(format!("{name}: rust error {e:#}, python rendered fine")),
            (Ok(_), Some(pe)) => failures.push(format!("{name}: rust rendered, python raised {pe}")),
            (Ok(text), None) => {
                let want = exp["text"].as_str().unwrap();
                if text != want {
                    failures.push(format!("{name}: text differs; {}", first_diff(&text, want)));
                    continue;
                }
                n_text += 1;
                let ids = tok.encode(&text).unwrap();
                let want_ids: Vec<u32> =
                    exp["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
                if ids != want_ids {
                    failures.push(format!("{name}: token ids differ ({} vs {})", ids.len(), want_ids.len()));
                } else {
                    n_ids += 1;
                }
            }
        }
    }
    println!(
        "template parity: {} cases, {n_text} identical texts, {n_ids} identical token ids, {n_err} errors raised by both",
        cases.len()
    );
    assert!(failures.is_empty(), "parity failures:\n{}", failures.join("\n"));
}

/// `Tok::token_bytes` (the engine's script-switch penalty): the bytes of a text's tokens concatenate to the text.
#[test]
fn token_bytes_concatenate_to_the_text() {
    let tok = Tok::load(&common::tokenizer_json()).unwrap();
    let tb = tok.token_bytes();
    for text in
        ["멸치·again 다시마", "부추 1 bunch\n\n```python\nx = [i for i in r]\n```", "<think>\n\n</think>\n\n세계 🌏 é"]
    {
        let ids = tok.encode(text).unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| tb.0[i as usize].iter().copied()).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
    }
    assert_eq!(tb.0[tok.token_id("</think>").unwrap() as usize], b"</think>");
}
