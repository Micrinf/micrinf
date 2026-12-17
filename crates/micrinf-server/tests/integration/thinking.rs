//! Special tokens, loop stop, the thinking budget and its hints, and the answer guard.
use super::*;

/// Special tokens a chat answer must not contain are banned (the fake leaves banned tokens out of its reply, as the
/// engine gives them probability 0): `</tool_call>` and the FIM tokens without tools, `</think>` after the reasoning
/// or with effort off; `<tool_call>` / `</tool_call>` stay allowed with tools; `/v1/completions` bans nothing.
#[tokio::test]
async fn special_tokens_are_banned_in_chat_answers() {
    let s = Server::start("ban", &[], &[]);
    let c = client();
    let ban = |g: &Value| -> Vec<u64> { g["ban"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect() };
    // thinking, no tools: the end of the reasoning once, then banned
    let body = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "adaptive"}, "messages": [{"role": "user",
        "content": "FAKE_REPLY<<plan</think>과</tool_call>(과기원)<|fim_prefix|></think> done<tool_call>!>>"}]});
    let m: Value = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"][0]["thinking"], "plan");
    assert_eq!(m["content"][1], json!({"type": "text", "text": "과(과기원) done!"}), "{m}");
    assert_eq!(m["stop_reason"], "end_turn");
    let g = s.last_gen();
    let b = ban(&g);
    for t in [248045, 248047, 248058, 248059, 248060, 248066, 248067, 248068, 248076] {
        assert!(b.contains(&t), "{t} not banned: {g}");
    }
    for t in [248044, 248046, 248069] {
        assert!(!b.contains(&t), "{t} banned: {g}");
    }
    assert_eq!(g["ban_once"], 248069);
    // effort off (OpenAI): </think> is banned from the start
    let body = json!({"model": "m", "reasoning_effort": "none",
                      "messages": [{"role": "user", "content": "FAKE_REPLY<<과</tool_call>(과기원)<tool_response>.>>"}]});
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["content"], "과(과기원).", "{m}");
    let g = s.last_gen();
    assert!(ban(&g).contains(&248069) && g["ban_once"].is_null(), "{g}");
    // with tools: a tool call goes through
    let body = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "adaptive"}, "tools": [bash_tool()],
        "messages": [{"role": "user", "content":
            "FAKE_REPLY<<t</think>Run.<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n>>"}]});
    let m: Value = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["stop_reason"], "tool_use", "{m}");
    assert_eq!(m["content"][2]["input"], json!({"command": "ls"}));
    let b = ban(&s.last_gen());
    assert!(!b.contains(&248058) && !b.contains(&248059) && b.contains(&248045));
    // raw completions: nothing banned
    let r: Value = c
        .post(s.url("/v1/completions"))
        .json(&json!({"prompt": "FAKE_REPLY<<a<|object_ref_start|>b>>"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["choices"][0]["text"], "a<|object_ref_start|>b");
    assert!(ban(&s.last_gen()).is_empty(), "{r}");
}

/// The repetition guard: chat requests carry the server's DRY / loop-stop settings (raw completions: off), and a
/// reply that loops is ended by the loop stop: a normal stop for the client, `loop` in the fake's log and `end=loop`
/// in the request's log line. `--loop-stop 0` lets the loop run to its end.
#[tokio::test]
async fn loop_stop_ends_a_looping_reply() {
    let looping = format!("FAKE_REPLY<<plan</think>北京은{}>>", " Beijing".repeat(40));
    let body = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "adaptive"},
                      "messages": [{"role": "user", "content": looping}]});
    let s = Server::start("loop", &[], &[("MICRINF_FAKE_LOOP_STOP", "1")]);
    let c = client();
    let m: Value = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["stop_reason"], "end_turn", "{m}");
    let text = m["content"][1]["text"].as_str().unwrap();
    assert_eq!(text.matches("Beijing").count(), 8, "{m}");
    assert_eq!(s.ends().last().unwrap(), "loop");
    let opts = s.last_gen()["opts"].clone();
    for o in ["dry=0.8/1.75/2", "loop_stop=8"] {
        assert!(opts.as_array().unwrap().iter().any(|x| x == o), "{o}: {opts}");
    }
    // OpenAI: finish_reason stop
    let ob = json!({"model": "m", "reasoning_effort": "none", "messages": [{"role": "user", "content": looping}]});
    let r: Value = c.post(s.url("/v1/chat/completions")).json(&ob).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["choices"][0]["finish_reason"], "stop", "{r}");
    // a reply that does not loop long enough is untouched
    let short = format!("FAKE_REPLY<<plan</think>北京은{}.>>", " Beijing".repeat(7));
    let b2 = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "adaptive"},
                    "messages": [{"role": "user", "content": short}]});
    let m: Value = c.post(s.url("/v1/messages")).json(&b2).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"][1]["text"].as_str().unwrap().matches("Beijing").count(), 7, "{m}");
    assert_eq!(s.ends().last().unwrap(), "eos");
    // raw completions: no guard
    c.post(s.url("/v1/completions")).json(&json!({"prompt": looping})).send().await.unwrap();
    let opts = s.last_gen()["opts"].clone();
    assert!(opts.as_array().unwrap().iter().any(|x| x == "loop_stop=0"), "{opts}");
    assert_eq!(s.ends().last().unwrap(), "eos");
    let lines = s.log_lines();
    assert!(lines.iter().any(|l| l.contains(" end=loop ")), "{lines:#?}");
    drop(s);

    let s =
        Server::start("loop-off", &["--loop-stop", "0", "--dry-multiplier", "0"], &[("MICRINF_FAKE_LOOP_STOP", "1")]);
    let m: Value = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"][1]["text"].as_str().unwrap().matches("Beijing").count(), 40, "{m}");
    let opts = s.last_gen()["opts"].clone();
    assert!(opts.as_array().unwrap().iter().any(|x| x == "dry=0/1.75/2"), "{opts}");
}

/// The thinking budget: a reasoning that reaches it is ended with Qwen's early-stop text (streamed as reasoning) and
/// the model answers. The first generation stops at the budget (cancelled at a unit boundary), the second continues
/// live with its last token and the early-stop text; the client sees one response with a normal stop. The budget
/// comes from the effort (`--think-budget`) or the request (`thinking_budget`), also for requests decoded together.
#[tokio::test]
async fn thinking_budget_ends_a_long_reasoning() {
    let long = format!("FAKE_REPLY<<{}</think>The answer is 42.>>", "Let me think again. ".repeat(100));
    let s = Server::start("think", &["--think-budget", "low=64"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "3")]);
    let c = client();
    let body = json!({"model": "m", "max_tokens": 4000, "stream": true, "output_config": {"effort": "low"},
                      "thinking": {"type": "adaptive"}, "messages": [{"role": "user", "content": long}]});
    let (m, _, _) = stream(&s, &body).await;
    let thinking = m["content"][0]["thinking"].as_str().unwrap();
    assert!(thinking.trim_end().ends_with("based on the thinking directly now."), "{m}");
    assert!((5..30).contains(&thinking.matches("think again").count()), "{m}");
    assert_eq!(
        (m["content"][1]["text"].as_str(), m["stop_reason"].as_str()),
        (Some("The answer is 42."), Some("end_turn"))
    );
    let log = s.full_log();
    let gens: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "gen").collect();
    let ends: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "end").collect();
    assert_eq!(
        (gens.len(), ends[0]["reason"].as_str(), ends[1]["reason"].as_str()),
        (2, Some("cancelled"), Some("eos"))
    );
    let (n1, forced) = (ends[0]["n_gen"].as_u64().unwrap(), gens[1]["n_ids"].as_u64().unwrap() - 1);
    assert!((64..70).contains(&n1), "{log:?}");
    assert_eq!(gens[1]["from"], "live");
    assert_eq!(gens[1]["max_new"].as_u64().unwrap(), 4000 - n1 - forced);
    // `</think>` was allowed once in the reasoning; banned in the answer
    assert!(gens[1]["ban_once"].is_null() && gens[1]["ban"].as_array().unwrap().contains(&gens[0]["ban_once"]));
    let n_gen = n1 + forced + ends[1]["n_gen"].as_u64().unwrap();
    assert_eq!(m["usage"]["output_tokens"].as_u64().unwrap(), n_gen);
    let st: Value = c.get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!((st["last"]["think_budget"].as_u64(), st["last"]["gen_tokens"].as_u64()), (Some(64), Some(n_gen)));
    let lines = s.log_lines();
    assert!(lines.iter().any(|l| l.contains("thinking budget reached") && l.contains("effort low")), "{lines:#?}");
    // the prefix cache tracks both generations
    assert!(!lines.iter().any(|l| l.contains("marked unknown")), "{lines:#?}");

    // OpenAI: the request's budget over the effort's (high: 16384), two requests decoded together
    let ob = json!({"model": "m", "reasoning_effort": "high", "thinking_budget": 40,
                    "messages": [{"role": "user", "content": long}]});
    let post = || async { c.post(s.url("/v1/chat/completions")).json(&ob).send().await.unwrap().json::<Value>().await };
    let (a, b) = tokio::join!(post(), post());
    for r in [a.unwrap(), b.unwrap()] {
        let msg = &r["choices"][0]["message"];
        assert!(msg["reasoning_content"].as_str().unwrap().trim_end().ends_with("directly now."), "{r}");
        assert_eq!(
            (msg["content"].as_str(), r["choices"][0]["finish_reason"].as_str()),
            (Some("The answer is 42."), Some("stop"))
        );
    }
    assert!(s.full_log().iter().any(|c| c["cmd"] == "merged"), "decoded together");
    // without a budget the reasoning runs to its end
    let ob = json!({"model": "m", "reasoning_effort": "high", "messages": [{"role": "user", "content": long}]});
    let r: Value = c.post(s.url("/v1/chat/completions")).json(&ob).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["choices"][0]["message"]["reasoning_content"].as_str().unwrap().matches("think again").count(), 100);
}

#[tokio::test]
async fn thinking_hint_resumes_live_once_before_budget() {
    let s = Server::start("think-hint", &["--max-concurrency", "1"], &[]);
    let passage="The same historical detail is still uncertain. I need to recall the actual names again. Maybe I should verify the earlier assumption. ";
    let body = json!({"model":"m","max_tokens":3000,"stream":true,"output_config":{"effort":"low"},"thinking":{"type":"adaptive"},
        "messages":[{"role":"user","content":format!("FAKE_REPLY<<{}</think>Final answer.>>",passage.repeat(72))}]});
    let (m, _, _) = stream(&s, &body).await;
    let r = m["content"][0]["thinking"].as_str().unwrap();
    let hint = "I should move on from repeated checks.";
    assert!(!r.contains(hint));
    assert!(r.contains("historical detail"));
    assert!(r.contains("Considering the limited time"));
    assert_eq!(m["content"][1]["text"], "Final answer.");
    let log = s.full_log();
    let gens: Vec<_> = log.iter().filter(|c| c["cmd"] == "gen").collect();
    assert_eq!(gens.len(), 3);
    assert_eq!(gens[1]["from"], "live");
    assert_eq!(gens[2]["from"], "live");
    assert!(gens[1]["n_ids"].as_u64().unwrap() < 100);
    assert_eq!(gens[1]["ban_once"], gens[0]["ban_once"]);
    assert!(gens[2]["ban_once"].is_null());
    assert!(!s.log_lines().iter().any(|l| l.contains("marked unknown")));
}

#[tokio::test]
async fn thinking_hint_closes_naturally_without_polluting_history() {
    let s = Server::start("hint-natural", &["--max-concurrency", "1"], &[]);
    let passage="The same historical detail is still uncertain. I need to recall the actual names again. Maybe I should verify the earlier assumption. ";
    let mut messages = vec![
        json!({"role":"user","content":format!("FAKE_REPLY<<{}</think>Final answer.>>",passage.repeat(15).trim_end())}),
    ];
    let c = client();
    for turn in 0..2 {
        let body = json!({"model":"m","max_tokens":3000,"reasoning_effort":"low","messages":messages});
        let result: Value =
            c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
        if turn == 0 {
            let reply = &result["choices"][0]["message"];
            let r = reply["reasoning_content"].as_str().unwrap();
            assert!(!r.contains("I should move on from repeated checks."));
            assert_eq!(s.full_log().iter().filter(|v| v["cmd"] == "gen").count(), 2);
            assert!(!r.contains("Considering the limited time"));
            assert_eq!(reply["content"], "Final answer.");
            messages.push(reply.clone());
            messages.push(json!({"role":"user","content":"Thanks."}));
        } else {
            let prompt = result["usage"]["prompt_tokens"].as_u64().unwrap();
            let cached = result["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
            assert_eq!(cached, 0, "{cached}/{prompt}");
        }
    }
}

#[tokio::test]
async fn answer_guard_chat_paths_and_code() {
    let s = Server::start("recover", &["--max-concurrency", "1"], &[("MICRINF_FAKE_LOOP_STOP", "1")]);
    let c = client();
    let line = "A foggy morning gradually gives way to a sunny afternoon.";
    let repeated = format!("FAKE_REPLY<<{}>>", [line; 5].join(" "));
    let ob =
        json!({"model":"m","reasoning_effort":"off","max_tokens":512,"messages":[{"role":"user","content":repeated}]});
    let reply: Value = c.post(s.url("/v1/chat/completions")).json(&ob).send().await.unwrap().json().await.unwrap();
    let text = reply["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(text.matches(line).count(), 1, "{text}");
    assert!(text.contains("Hello!"), "{text}");
    assert!(!text.contains("Skip the repeated"));
    assert_eq!(s.last_gen()["from"], "live");
    let body = json!({"model":"m","max_tokens":512,"stream":true,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":repeated}]});
    let (m, _, _) = stream(&s, &body).await;
    let text = m["content"][0]["text"].as_str().unwrap();
    assert_eq!(text.matches(line).count(), 1, "{text}");
    assert!(!text.contains("Continue the answer"));
    let mut explicit = ob.clone();
    explicit["messages"][0]["content"] = json!(format!("Write it five times. {repeated}"));
    let r: Value = c.post(s.url("/v1/chat/completions")).json(&explicit).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap().matches(line).count(), 5);
    let code = format!("```python\ns = \"{}\"\n```", "a".repeat(512));
    for raw in [
        code,
        format!("{line} {line} Different ending."),
        format!("{line} {line} A foggy morning gradually gives way to rain."),
        format!("{line} {line}"),
        format!("{line} A foggy morning can be pleasant."),
    ] {
        let mut v = ob.clone();
        v["messages"][0]["content"] = json!(format!("FAKE_REPLY<<{raw}>>"));
        let r: Value = c.post(s.url("/v1/chat/completions")).json(&v).send().await.unwrap().json().await.unwrap();
        assert_eq!(r["choices"][0]["message"]["content"], raw);
    }
}
