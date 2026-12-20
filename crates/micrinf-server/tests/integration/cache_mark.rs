//! The `cache_control` mark of a chat-completions message: a checkpoint at its end, whatever the minimum says.
use super::*;

fn chat(s: &Server, list: &str, question: &str, mark: bool) -> Value {
    let mut note = json!({"role": "user", "content": list});
    if mark {
        note["cache_control"] = json!({"type": "ephemeral"});
    }
    let body = json!({"model": "m", "max_tokens": 50, "stream": false, "reasoning_effort": "none",
        "messages": [{"role": "system", "content": "Rules."}, note, {"role": "user", "content": question}]});
    let r = client().post(s.url("/v1/chat/completions")).json(&body).send();
    futures_block(r)
}

fn futures_block(r: impl std::future::Future<Output = reqwest::Result<reqwest::Response>>) -> Value {
    tokio::task::block_in_place(|| {
        tokio::runtime::Handle::current().block_on(async { r.await.unwrap().json::<Value>().await.unwrap() })
    })
}

fn checkpoints(s: &Server) -> Vec<Value> {
    s.runner_log().into_iter().filter(|c| c["cmd"] == "checkpoint").collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_marked_message_gets_a_checkpoint_and_a_new_chat_reads_only_its_question() {
    // a minimum no prompt here reaches: only the mark makes a checkpoint
    let s = Server::start("mark", &["--checkpoint-min-tokens", "100000", "--max-concurrency", "1"], &[]);
    let list = "Documents on:\n- d1 \"Annual report\" 12p\n- d2 \"Minutes\" 3p";
    let r = chat(&s, list, "First question", false);
    assert!(r["choices"][0]["message"].is_object(), "{r}");
    assert!(checkpoints(&s).is_empty(), "without a mark nothing is saved");

    // marked: one checkpoint, at the start of the question
    let first = chat(&s, list, "Second question", true);
    let cps = checkpoints(&s);
    assert_eq!(cps.len(), 1, "{cps:?}");
    let at = cps[0]["at"].as_u64().unwrap();
    let n1 = first["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(at > 0 && at < n1, "{at} of {n1}");

    // a new chat with the same list and another question: only the question is new
    let second = chat(&s, list, "Another, longer question than before", true);
    let g = s.last_gen();
    assert_eq!(g["from"], "live", "{g}");
    let n2 = second["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(g["n_ids"].as_u64().unwrap(), n2 - at, "{g}");
    assert_eq!(checkpoints(&s).len(), 1, "the same position again makes no second copy");
    assert!(s.runner_log().iter().any(|c| c["cmd"] == "load_checkpoint"));
}

#[tokio::test]
async fn the_anthropic_endpoint_ignores_marks() {
    let s = Server::start("mark-anthropic", &["--checkpoint-min-tokens", "100000"], &[]);
    let body = json!({"model": "m", "max_tokens": 50, "stream": false, "system": "Rules.",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "list", "cache_control": {"type": "ephemeral"}}]},
                     {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]}]});
    let r: Value = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["type"], "message", "{r}");
    assert!(checkpoints(&s).is_empty());
}

/// The start marked by one chat is put over another conversation whose rows are on the SSD: that conversation comes back
/// first, so that it can be kept (its rows are not in the pool: the engine ended here).
#[tokio::test(flavor = "multi_thread")]
async fn a_marked_start_over_a_swapped_out_conversation_keeps_that_conversation() {
    let s = Server::start(
        "mark-swap",
        &["--checkpoint-min-tokens", "100000", "--max-concurrency", "2"],
        &[("MICRINF_FAKE_KV_TOKENS", "8000"), ("MICRINF_FAKE_SWAP", "1")],
    );
    let ask = |list: &str, rest: &[(&str, &str)], mark: bool| {
        let mut note = json!({"role": "user", "content": list});
        if mark {
            note["cache_control"] = json!({"type": "ephemeral"});
        }
        let mut msgs = vec![note];
        msgs.extend(rest.iter().map(|(role, text)| json!({"role": role, "content": text})));
        let body =
            json!({"model": "m", "max_tokens": 50, "stream": false, "reasoning_effort": "none", "messages": msgs});
        let r = futures_block(client().post(s.url("/v1/chat/completions")).json(&body).send());
        r["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("{r}")).to_string()
    };
    let (list, other) = ("document ".repeat(4400), "another thing ".repeat(2200));
    let a = ask(&list, &[("user", "First")], true);
    let b = ask(&other, &[("user", "Second")], false);
    // the first chat goes on: the second conversation makes room for it
    ask(&list, &[("user", "First"), ("assistant", &a), ("user", "More")], true);
    let swapped = |s: &Server| s.runner_log().iter().filter(|c| c["cmd"] == "swap_out").count();
    assert!(swapped(&s) >= 2, "{:?}", s.runner_log());
    // a new chat with the same start takes the second one's place
    ask(&list, &[("user", "New chat")], true);
    let log = s.runner_log();
    let save = log.iter().rposition(|c| c["cmd"] == "save").unwrap_or_else(|| panic!("not kept: {log:?}"));
    assert!(log[..save].iter().any(|c| c["cmd"] == "swap_in"), "{log:?}");
    // and the second conversation goes on from what was kept
    ask(&other, &[("user", "Second"), ("assistant", &b), ("user", "More")], false);
    let g = s.last_gen();
    assert!(g["n_ids"].as_u64().unwrap() < 100, "{g}");
}
