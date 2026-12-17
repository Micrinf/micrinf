//! Prefix and state reuse across requests: tool turns, snapshots and slots, re-injected reasoning, text matching.
use super::*;

#[tokio::test]
async fn tool_use_then_tool_result_reuses_prefix() {
    let s = Server::start("tools", &[], &[]);
    let mut body = json!({
        "model": "m", "max_tokens": 1000, "stream": true, "thinking": {"type": "adaptive"},
        "system": "You are Claude Code.",
        "tools": [bash_tool(), {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "messages": [{"role": "user", "content": "list the files"}]
    });
    // (b) tool call
    let (msg, _, _) = stream(&s, &body).await;
    assert_eq!(msg["stop_reason"], "tool_use");
    let c = msg["content"].as_array().unwrap();
    assert_eq!(c.len(), 3, "{msg}");
    assert_eq!(c[0]["type"], "thinking");
    assert_eq!(c[1], json!({"type": "text", "text": "Let me check."}));
    assert_eq!(c[2]["type"], "tool_use");
    assert_eq!(c[2]["name"], "Bash");
    assert_eq!(c[2]["input"], json!({"command": "ls -la", "timeout": 5000}));
    let tool_id = c[2]["id"].as_str().unwrap().to_string();
    assert!(tool_id.starts_with("toolu_"));
    let first = s.last_gen();
    let p1 = first["n_ids"].as_u64().unwrap() as usize;
    let n_gen = msg["usage"]["output_tokens"].as_u64().unwrap() as usize;

    // (c) follow-up with the assistant turn (thinking + text + tool_use) and a tool_result
    body["messages"] = json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": msg["content"]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": [{"type": "text", "text": "a.txt\nb.txt"}]},
            {"type": "text", "text": "<system-reminder>keep going</system-reminder>"}]}
    ]);
    let n_prompt2 = count(&s, &body).await;
    let (msg2, _, _) = stream(&s, &body).await;
    assert_eq!(msg2["stop_reason"], "end_turn");
    assert_eq!(msg2["content"][1]["text"], "The tool returned its output. Done.");
    let g = s.last_gen();
    assert_eq!(g["from"], "live", "{g}");
    let live = p1 + n_gen - 1; // prompt + generated ids except the final EOS
    assert_eq!(g["live_before"].as_u64().unwrap() as usize, live);
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n_prompt2 - live, "only the remainder is sent");
    assert_eq!(msg2["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize, live);
    assert_eq!(msg2["usage"]["input_tokens"].as_u64().unwrap() as usize, n_prompt2 - live);
    println!("prefix reuse: prompt {n_prompt2} tokens, reused {live}, sent {}", n_prompt2 - live);
}

#[tokio::test]
async fn snap_reuse_slots_and_aux_requests() {
    // one sequence: aux requests make it save / load slots (with several they run on other sequences)
    let s = Server::start("slots", &["--slot-min-tokens", "10", "--max-concurrency", "1"], &[]);
    // a reply with whitespace the template trims away -> live does not match next time, snap does
    let main1 = json!({"model": "m", "max_tokens": 100, "stream": false, "system": "MAIN SYSTEM PROMPT",
        "messages": [{"role": "user", "content": "FAKE_REPLY<<pondering</think>\n\n  Answer one.  >>"}]});
    let m1: Value = client().post(s.url("/v1/messages")).json(&main1).send().await.unwrap().json().await.unwrap();
    assert_eq!(m1["content"][1]["text"], "Answer one.");
    let mut main2 = main1.clone();
    main2["messages"] = json!([main1["messages"][0], {"role": "assistant", "content": m1["content"]},
                               {"role": "user", "content": "second question"}]);
    let p1 = s.last_gen()["n_ids"].as_u64().unwrap() as usize;
    let m2: Value = client().post(s.url("/v1/messages")).json(&main2).send().await.unwrap().json().await.unwrap();
    let g = s.last_gen();
    assert_eq!(g["from"], "snap", "{g}");
    assert_eq!(m2["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize, p1);

    // auxiliary request (different system prompt): live is saved to a slot, runner reset
    let aux = json!({"model": "haiku", "max_tokens": 50, "system": "Generate a title.",
                     "messages": [{"role": "user", "content": "title please"}]});
    let r = client().post(s.url("/v1/messages")).json(&aux).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let log = s.runner_log();
    let n = log.len();
    assert_eq!(log[n - 3]["cmd"], "save", "{:?}", &log[n - 3..]);
    assert_eq!(log[n - 2]["cmd"], "reset");
    assert_eq!(log[n - 1]["cmd"], "gen");

    // main conversation resumes: the slot is loaded and only the remainder is sent
    let mut main3 = main2.clone();
    main3["messages"] = json!([main2["messages"][0], main2["messages"][1], main2["messages"][2],
                               {"role": "assistant", "content": m2["content"]},
                               {"role": "user", "content": "third question"}]);
    let n3 = count(&s, &main3).await;
    let m3: Value = client().post(s.url("/v1/messages")).json(&main3).send().await.unwrap().json().await.unwrap();
    let log = s.runner_log();
    let n = log.len();
    assert_eq!(log[n - 2]["cmd"], "load", "{:?}", &log[n - 3..]);
    let g = &log[n - 1];
    assert_eq!(g["from"], "live");
    let reused = m3["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize;
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n3 - reused);
    assert!(reused > n3 / 2, "reused {reused} of {n3}");
    println!("slot reuse: prompt {n3}, reused {reused}");
}

/// A client that drops `reasoning_content` from the assistant turns it sends back: the server puts the reasoning it
/// generated back in, so the prompt renders as generated and the whole previous turn is reused (live), as for a
/// client that sends it.
#[tokio::test]
async fn reasoning_reinjection_keeps_prefix_reuse() {
    let s = Server::start("reasoning", &[], &[]);
    let c = client();
    let tools = json!([{"type": "function", "function": {"name": "Bash", "description": "run",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}]);
    let mut msgs = vec![json!({"role": "user", "content": "list the files"})];
    let mut report = vec![];
    for turn in 0..3 {
        let body = json!({"messages": msgs, "tools": tools});
        let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
        let (prompt, cached) = (
            m["usage"]["prompt_tokens"].as_u64().unwrap(),
            m["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(),
        );
        report.push((turn, prompt, cached));
        let mut a = m["choices"][0]["message"].clone();
        assert!(a["reasoning_content"].is_string());
        a.as_object_mut().unwrap().remove("reasoning_content"); // the client drops it
        msgs.push(a.clone());
        match a["tool_calls"].as_array() {
            Some(calls) => msgs.push(json!({"role": "tool", "tool_call_id": calls[0]["id"], "content": "a.txt b.txt"})),
            None => msgs.push(json!({"role": "user", "content": "thanks; list them again"})),
        }
    }
    println!("turn, prompt tokens, cached tokens: {report:?}");
    let base: Vec<String> =
        s.runner_log().iter().filter(|g| g["cmd"] == "gen").map(|g| g["from"].as_str().unwrap().to_string()).collect();
    // turns 2 and 3 continue from live: every token of the previous turn is reused, only the new message is sent
    assert_eq!(base, ["live", "live", "live"], "{base:?}");
    for w in report.windows(2) {
        assert!(w[1].2 > w[0].1, "turn {} reused {} <= previous prompt {}", w[1].0, w[1].2, w[0].1);
    }
}

/// A sampled reply is often not the canonical tokenization of its text (the fake: `~|~` splits it). When a client sends
/// it back as text, the prompt's tokens differ from live's; the text match continues from live anyway: after a full
/// reply, over a cancelled partial answer, and with the reasoning re-inserted by the server.
#[tokio::test]
async fn text_match_reuses_non_canonical_replies() {
    let tok = micrinf_server::text::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    assert_ne!(enc("The answer is wonderful"), [enc("The answer is wonder"), enc("ful")].concat());
    let s = Server::start("textmatch", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10")]);
    let c = client();
    let chat = |msgs: &Value, effort: &str| {
        let r =
            c.post(s.url("/v1/chat/completions")).json(&json!({"messages": msgs, "reasoning_effort": effort})).send();
        async move { r.await.unwrap().json::<Value>().await.unwrap() }
    };
    let text_matches =
        || s.log_lines().iter().filter(|l| l.contains("prefix: reused") && l.contains("(live, text match)")).count();
    // the next turn continues from live (only the new messages are prefilled) through a text match
    let continues_live = |m: &Value, live: usize, matches: usize| {
        let g = s.last_gen();
        assert_eq!((g["from"].as_str(), g["live_before"].as_u64()), (Some("live"), Some(live as u64)), "{g}");
        let u = &m["usage"];
        let sent = g["n_ids"].as_u64().unwrap();
        assert!(sent < 30, "{g}");
        assert_eq!(
            u["prompt_tokens"].as_u64().unwrap() - u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(),
            sent
        );
        assert_eq!(text_matches(), matches);
        live + sent as usize + u["completion_tokens"].as_u64().unwrap() as usize - 1
    };

    // a whole reply, then two more turns (live keeps the non-canonical tokens)
    let mut msgs =
        vec![json!({"role": "user", "content": "FAKE_REPLY<<The answer is wonder~|~ful and com~|~plete.>>"})];
    let mut m = chat(&json!(msgs), "none").await;
    assert_eq!(m["choices"][0]["message"]["content"], "The answer is wonderful and complete.");
    let u = &m["usage"];
    let mut live = (u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap() - 1) as usize;
    for (turn, q) in ["thanks", "once more"].iter().enumerate() {
        msgs.push(json!({"role": "assistant", "content": m["choices"][0]["message"]["content"]}));
        msgs.push(json!({"role": "user", "content": q}));
        m = chat(&json!(msgs), "none").await;
        assert_eq!(m["choices"][0]["message"]["content"], "Hello! How can I help?");
        live = continues_live(&m, live, turn + 1);
    }

    // a cancelled partial answer: the client stops reading, then sends what it got
    let reply = "Here is a long~|~ish answer that keeps go~|~ing for a while, word after word, un~|~til the client \
                 stops reading it some~|~where in the mid~|~dle of it.";
    let msgs = vec![json!({"role": "user", "content": format!("FAKE_REPLY<<{reply}>>")})];
    let mut partial = String::new();
    {
        let body = json!({"messages": msgs, "reasoning_effort": "none", "stream": true});
        let mut r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
        let mut buf = String::new();
        while partial.len() < 40 {
            buf.push_str(&String::from_utf8_lossy(&r.chunk().await.unwrap().unwrap()));
            while let Some(i) = buf.find("\n\n") {
                let ev: String = buf.drain(..i + 2).collect();
                if let Some(d) = ev.trim().strip_prefix("data: ").and_then(|d| serde_json::from_str::<Value>(d).ok()) {
                    partial.push_str(d["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
                }
            }
        }
    }
    assert!(partial.len() < reply.len() - 20, "{partial:?}");
    let msgs = vec![
        msgs[0].clone(),
        json!({"role": "assistant", "content": partial}),
        json!({"role": "user", "content": "go on"}),
    ];
    let m = chat(&json!(msgs), "none").await;
    assert_eq!(s.wait_ends(4)[3], "cancelled");
    let g = s.last_gen();
    let first = &s.runner_log().into_iter().filter(|c| c["cmd"] == "gen").collect::<Vec<_>>()[3];
    assert!(g["live_before"].as_u64().unwrap() > first["n_ids"].as_u64().unwrap(), "{g}");
    // the server may have written more tokens than the client read before it noticed; live is past the text then, and
    // the end of the user turn (a snapshot) serves instead
    let mut matches = 2;
    if g["from"] == "live" {
        matches += 1;
        continues_live(&m, g["live_before"].as_u64().unwrap() as usize, matches);
    } else {
        assert_eq!(g["from"], "snap", "{g}");
    }

    // reasoning: the client drops it, the server puts it back, the text match continues from live
    let mut msgs = vec![
        json!({"role": "user", "content": "FAKE_REPLY<<I am think~|~ing hard</think>The answer is wonder~|~ful.>>"}),
    ];
    let m = chat(&json!(msgs), "high").await;
    let a = &m["choices"][0]["message"];
    assert_eq!(
        (a["reasoning_content"].as_str(), a["content"].as_str()),
        (Some("I am thinking hard"), Some("The answer is wonderful."))
    );
    let u = &m["usage"];
    let live = (u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap() - 1) as usize;
    msgs.push(json!({"role": "assistant", "content": a["content"]}));
    msgs.push(json!({"role": "user", "content": "thanks"}));
    let m = chat(&json!(msgs), "high").await;
    continues_live(&m, live, matches + 1);

    // the status reports the last generation and the thermal state (Linux: no thermal state, "unknown")
    let st = s.idle_status().await;
    let states: &[&str] =
        if cfg!(target_os = "macos") { &["nominal", "fair", "serious", "critical"] } else { &["unknown"] };
    assert!(states.contains(&st["thermal_state"].as_str().unwrap()), "{st}");
    let last = &st["last"];
    assert_eq!(last["gen_tokens"], m["usage"]["completion_tokens"], "{st}");
    assert_eq!(last["end"], "eos");
    assert!(
        last["reused_tokens"].as_u64().unwrap() == live as u64 && last["decode_tok_s"].as_f64().unwrap() > 0.0,
        "{st}"
    );
    assert!(st["resident_bytes"].as_u64().unwrap() > 1 << 20);
    let lines = s.log_lines();
    assert!(lines.iter().any(|l| l.contains(" thermal=")), "{lines:#?}");
}

/// Stopping a streamed answer. Ended by the server (`POST /engine/v1/cancel` with the stream's `x-micrinf-job`), the
/// stream still delivers every generated token, so the partial answer the client sends back continues from live.
/// A client that closes the connection instead has fewer tokens than live holds (those in flight), and live cannot be
/// rewound: the next turn continues from the last message boundary (snap: the end of the user turn) and prefills
/// only the partial answer again.
#[tokio::test]
async fn stopped_answer_reuse() {
    let s = Server::start("stopped", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10")]);
    let c = client();
    let reply = "Here is a long~|~ish answer that keeps go~|~ing for a while, word after word, un~|~til the user \
                 stops it some~|~where in the mid~|~dle of it, and then it goes on for a good while longer.";
    let full = &reply.replace("~|~", "");
    // stream a reply and stop it on the server after ~40 characters: (content, usage)
    let stopped = |q: &str| {
        let body = json!({"messages": [{"role": "user", "content": format!("{q} FAKE_REPLY<<{reply}>>")}],
                          "reasoning_effort": "none", "stream": true, "stream_options": {"include_usage": true}});
        let r = c.post(s.url("/v1/chat/completions")).json(&body).send();
        let (c, cancel_url) = (c.clone(), s.url("/engine/v1/cancel"));
        async move {
            let mut r = r.await.unwrap();
            let job: u64 = r.headers()["x-micrinf-job"].to_str().unwrap().parse().unwrap();
            let (mut buf, mut datas, mut content, mut asked) = (String::new(), vec![], String::new(), false);
            while let Some(b) = r.chunk().await.unwrap() {
                buf.push_str(&String::from_utf8_lossy(&b));
                while let Some(i) = buf.find("\n\n") {
                    let ev: String = buf.drain(..i + 2).collect();
                    let Some(d) = ev.trim().strip_prefix("data: ") else { continue };
                    if let Ok(v) = serde_json::from_str::<Value>(d) {
                        content.push_str(v["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
                    }
                    datas.push(d.to_string());
                }
                if content.len() >= 40 && !asked {
                    asked = true;
                    let v: Value =
                        c.post(&cancel_url).json(&json!({"job": job})).send().await.unwrap().json().await.unwrap();
                    assert_eq!(v["cancelled"], true, "{v}");
                }
            }
            let (content, _, _, finish, usage) = assemble_openai(&datas);
            assert_eq!(finish, "stop");
            assert!(full.starts_with(&content) && content.len() < full.len() - 20, "{content:?}");
            (content, usage.expect("a usage chunk"))
        }
    };
    let next = |q: &str, answer: &str| {
        let msgs = json!([{"role": "user", "content": format!("{q} FAKE_REPLY<<{reply}>>")},
                          {"role": "assistant", "content": answer}, {"role": "user", "content": "go on"}]);
        let r =
            c.post(s.url("/v1/chat/completions")).json(&json!({"messages": msgs, "reasoning_effort": "none"})).send();
        async move { r.await.unwrap().json::<Value>().await.unwrap()["usage"].clone() }
    };
    let tokens = |u: &Value, k: &str| u.pointer(k).and_then(Value::as_u64).unwrap();

    // stopped on the server: the next turn continues from live (only the new messages are prefilled)
    let (answer, u) = stopped("A.").await;
    assert_eq!(s.wait_ends(1), ["cancelled"]);
    let live = tokens(&u, "/prompt_tokens") + tokens(&u, "/completion_tokens") - 1;
    let u2 = next("A.", &answer).await;
    let g = s.last_gen();
    assert_eq!((g["from"].as_str(), g["live_before"].as_u64()), (Some("live"), Some(live)), "{g}");
    assert!(g["n_ids"].as_u64().unwrap() < 30, "{g}");
    assert_eq!(
        tokens(&u2, "/prompt_tokens") - tokens(&u2, "/prompt_tokens_details/cached_tokens"),
        tokens(&g, "/n_ids")
    );

    // the client lost the last tokens (as when it closes the connection): the end of the user turn is reused
    let (answer, u) = stopped("B.").await;
    // (two words: the last token of a stopped answer is in no KV row yet, so without only that one live still serves)
    let cut = answer.rfind(' ').and_then(|i| answer[..i].rfind(' ')).unwrap();
    let u2 = next("B.", &answer[..cut]).await;
    let g = s.last_gen();
    assert_eq!(g["from"], "snap", "{g}");
    assert_eq!(tokens(&u2, "/prompt_tokens_details/cached_tokens"), tokens(&u, "/prompt_tokens"), "{u2}");
}

/// Near `--max-context`: a non-canonical reply is longer than the canonical tokens of its text, so a prompt that fits
/// may not fit as the text match's tokens; the exact-token plan serves it then (prompt + max_new within the KV
/// capacity). With room, the text match keeps the request's max_tokens.
#[tokio::test]
async fn text_match_near_the_context_limit() {
    let q = json!({"role": "user", "content": "FAKE_REPLY<<The answer is wonder~|~ful and com~|~plete.>>"});
    let two = json!([q, {"role": "assistant", "content": "The answer is wonderful and complete."},
                     {"role": "user", "content": "thanks"}]);
    let chat = |s: &Server, msgs: &Value, max_tokens: Option<u32>| {
        let mut body = json!({"messages": msgs, "reasoning_effort": "none"});
        if let Some(m) = max_tokens {
            body["max_tokens"] = json!(m);
        }
        let r = client().post(s.url("/v1/chat/completions")).json(&body).send();
        async move {
            let r = r.await.unwrap();
            assert_eq!(r.status(), 200);
            r.json::<Value>().await.unwrap()
        }
    };
    let text_matches =
        |s: &Server| s.log_lines().iter().filter(|l| l.contains("prefix: reused") && l.contains("text match)")).count();
    // the KV rows the gen fills: its starting state + the ids sent + max_new
    let filled = |g: &Value| {
        let base = if g["from"] == "snap" { &g["snap_before"] } else { &g["live_before"] };
        base.as_u64().unwrap() + g["n_ids"].as_u64().unwrap() + g["max_new"].as_u64().unwrap()
    };

    // room: the text match, and max_new as asked
    let s = Server::start("textlimit-room", &[], &[]);
    chat(&s, &json!([q]), None).await;
    let m = chat(&s, &two, Some(5)).await;
    assert_eq!((text_matches(&s), s.last_gen()["max_new"].as_u64()), (1, Some(5)));
    let n = m["usage"]["prompt_tokens"].as_u64().unwrap();

    // the prompt fits with one token to spare, its text match's tokens do not: the exact-token plan
    let cap = n + 1;
    let s = Server::start("textlimit-full", &["--max-context", &cap.to_string()], &[]);
    chat(&s, &json!([q]), None).await;
    let m = chat(&s, &two, None).await;
    assert_eq!(m["usage"]["prompt_tokens"].as_u64(), Some(n));
    let g = s.last_gen();
    assert_eq!(text_matches(&s), 0);
    assert!(filled(&g) <= cap, "{g}");
    assert_eq!(s.ends().last().map(String::as_str), Some("length"));
}

/// The text match at the byte level: a reply written byte by byte (a UTF-8 character over several tokens) that live
/// ends inside of, and an added token the reply spelled as plain text (never matched to the real one).
#[test]
fn text_match_byte_boundaries_and_added_tokens() {
    use micrinf_server::cache::{Base, StateCache, TextMatch};
    let tok = std::sync::Arc::new(micrinf_server::text::tokenizer::Tok::load(&common::tokenizer_json()).unwrap());
    let enc = |s: &str| tok.encode(s).unwrap();
    let tb = tok.token_bytes().0;
    let byte = |b: u8| tb.iter().position(|x| x.as_slice() == [b]).unwrap() as u32;
    let head = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>";
    let tail = "<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think></think>";
    let p1 = enc(head);

    // "과기원" generated one byte per token; live (all but the last generated token) ends inside "기"
    let mut c = StateCache::new(0, 1).with_text(TextMatch::new(tok.clone()));
    c.plan(&p1);
    let gen: Vec<u32> = "과기".bytes().map(byte).collect();
    c.after_gen(&p1, &gen, None);
    let live = [p1.as_slice(), &gen[..gen.len() - 1]].concat();
    let p2 = enc(&format!("{head}과기원{tail}"));
    let plan = c.plan(&p2);
    assert_eq!((plan.base.clone(), plan.reused), (Base::Live, live.len()));
    let ids = plan.text_ids.unwrap();
    let rest = [vec![gen[gen.len() - 1]], enc(&format!("원{tail}"))].concat();
    assert_eq!(ids, [live.as_slice(), &rest].concat());
    assert_eq!(tok.decode(&ids), tok.decode(&p2));

    // "<think>" written as plain text does not stand for the added token <think> of the prompt
    let mut c = StateCache::new(0, 1).with_text(TextMatch::new(tok.clone()));
    c.plan(&p1);
    let gen = [enc("a <"), enc("think"), enc("> b"), enc(" c")].concat();
    assert_eq!(tok.decode(&gen), "a <think> b c");
    c.after_gen(&p1, &gen, None);
    let p2 = enc(&format!("{head}a <think> b c{tail}"));
    let plan = c.plan(&p2);
    assert_eq!((plan.base, plan.reused, plan.text_ids), (Base::Snap, p1.len(), None));
}

/// The text match after an image: a reply that is not the canonical tokenization of its text, sent back in a prompt
/// whose earlier part holds image keys, still reuses the conversation (the match works on what follows the last image).
#[test]
fn text_match_after_an_image() {
    use micrinf_server::cache::{Base, StateCache, TextMatch};
    use micrinf_server::vision::prompt::KEY_BIT;
    let tok = std::sync::Arc::new(micrinf_server::text::tokenizer::Tok::load(&common::tokenizer_json()).unwrap());
    let enc = |s: &str| tok.encode(s).unwrap();
    let keys: Vec<u32> = (0..6).map(|i| KEY_BIT | (100 + i)).collect();
    let head = |t: &str| {
        [enc("<|im_start|>user\n"), keys.clone(), enc(&format!("{t}<|im_end|>\n<|im_start|>assistant\n"))].concat()
    };
    let p1 = head("what is this?");
    let mut c = StateCache::new(0, 1).with_text(TextMatch::new(tok.clone()));
    c.plan(&p1);
    // the reply "hello world" in a tokenization other than the canonical one
    let gen = [enc("hel"), enc("lo wor"), enc("ld")].concat();
    assert_ne!(gen, enc("hello world"));
    c.after_gen(&p1, &gen, None);
    let p2 =
        [p1.clone(), enc("hello world<|im_end|>\n<|im_start|>user\nand?<|im_end|>\n<|im_start|>assistant\n")].concat();
    let live = [p1.as_slice(), &gen[..gen.len() - 1]].concat();
    let plan = c.plan(&p2);
    assert_eq!(plan.base, Base::Live);
    assert_eq!(plan.reused, live.len());
    assert_eq!(tok.decode(plan.text_ids.as_deref().unwrap()), tok.decode(&p2));
    // a prompt with another image after the cached ones is not text-matched
    let mut p3 = p2.clone();
    p3.extend(keys.iter().map(|k| k + 1));
    let mut c = StateCache::new(0, 1).with_text(TextMatch::new(tok.clone()));
    c.plan(&p1);
    c.after_gen(&p1, &gen, None);
    assert_eq!(c.plan(&p3).text_ids, None);
}
