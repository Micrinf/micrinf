//! The shared server with Muse Glimmer's dialect (the fake model answers in its messages). They need the model's
//! tokenizer files: `MICRINF_TEST_MUSE=<model folder>`; without it each test prints `skipped: ...` and passes.
use super::*;

/// A folder with the files of the Muse model folder that the server reads with the fake model, or None.
fn muse_dir() -> Option<PathBuf> {
    muse_dir_in("", false)
}

/// [`muse_dir`] in a folder of its own, with a (fake) `vision/` part when asked: the server then takes images.
pub(super) fn muse_dir_in(name: &str, vision: bool) -> Option<PathBuf> {
    let Some(src) = std::env::var_os("MICRINF_TEST_MUSE").map(PathBuf::from) else {
        println!("skipped: MICRINF_TEST_MUSE is not set (the Muse Glimmer model folder; its tokenizer files are read)");
        return None;
    };
    let dir = std::env::temp_dir().join(format!("micrinf-test-muse{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"] {
        let link = dir.join(f);
        if !link.exists() {
            // (tests race: the one that loses finds the link there)
            let _ = std::os::unix::fs::symlink(src.join(f), link);
        }
    }
    if vision {
        std::fs::create_dir_all(dir.join("vision")).unwrap();
        // (Muse's image part is one file, no config beside it)
        std::fs::write(dir.join("vision").join("vision-codes.safetensors"), b"{}").unwrap();
    }
    Some(dir)
}

fn muse_server(name: &str, extra: &[&str]) -> Option<Server> {
    muse_dir().map(|d| Server::start_in(&d, name, extra, &[]))
}

/// The prompt of the fake's last generation, as text.
fn prompt_of(s: &Server, dir: &std::path::Path) -> String {
    let tok = micrinf_server::text::tokenizer::Tok::load(&dir.join("tokenizer.json")).unwrap();
    let ids: Vec<u32> = s.last_gen()["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    tok.decode(&ids)
}

#[tokio::test]
async fn openai_chat_answers_in_muse_messages_with_its_defaults() {
    let Some(s) = muse_server("muse-oa", &[]) else { return };
    let c = client();
    let ask = |effort: &str| {
        json!({"model": "m", "reasoning_effort": effort,
               "messages": [{"role": "user", "content": "FAKE_REPLY<<plan</think>It is 4.>>"}]})
    };
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&ask("none")).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["reasoning_content"], "plan", "{m}");
    assert_eq!(m["choices"][0]["message"]["content"], "It is 4.", "{m}");
    assert_eq!(m["choices"][0]["finish_reason"], "stop");
    // the card's sampling, and no thinking-off: low is the lowest strength
    let g = s.last_gen();
    let opts: Vec<&str> = g["opts"].as_array().unwrap().iter().map(|o| o.as_str().unwrap()).collect();
    for want in ["temp=1", "top_p=0.95", "top_k=64"] {
        assert!(opts.contains(&want), "{want} not in {opts:?}");
    }
    assert!(g["ban"].as_array().unwrap().is_empty(), "{g}");
    let dir = muse_dir().unwrap();
    assert!(prompt_of(&s, &dir).contains("Reasoning strength: 8."));
    // max is xhigh
    c.post(s.url("/v1/chat/completions")).json(&ask("max")).send().await.unwrap();
    assert!(prompt_of(&s, &dir).contains("Reasoning strength: 512."));
    assert!(prompt_of(&s, &dir).ends_with("<|start|>assistant"));
}

#[tokio::test]
async fn anthropic_messages_stream_thinking_text_and_tool_calls() {
    let Some(s) = muse_server("muse-anthropic", &[]) else { return };
    let body = json!({"model": "m", "max_tokens": 1000, "stream": true, "thinking": {"type": "adaptive"},
        "tools": [bash_tool()], "messages": [{"role": "user", "content": "list the files"}]});
    let (msg, _, _) = stream(&s, &body).await;
    assert_eq!(msg["stop_reason"], "tool_use", "{msg}");
    let c = msg["content"].as_array().unwrap();
    assert_eq!(c.len(), 3, "{msg}");
    assert_eq!(
        (c[0]["type"].as_str(), c[0]["thinking"].as_str()),
        (Some("thinking"), Some("I should list the files."))
    );
    assert_eq!(c[0]["signature"], "muse-local");
    assert_eq!(c[1], json!({"type": "text", "text": "Let me check."}));
    assert_eq!(c[2]["input"], json!({"command": "ls -la", "timeout": 5000}));
    // the same request, counted, is the prompt the model got
    assert_eq!(count(&s, &body).await, s.last_gen()["n_ids"].as_u64().unwrap() as usize);

    // the conversation goes on from the live state: only what follows the reply is read
    let first = s.last_gen();
    let (p1, n_gen) =
        (first["n_ids"].as_u64().unwrap() as usize, msg["usage"]["output_tokens"].as_u64().unwrap() as usize);
    let mut next = body.clone();
    next["messages"] = json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": msg["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": c[2]["id"], "content": "a.txt\nb.txt"}]}
    ]);
    let n_prompt2 = count(&s, &next).await;
    let (msg2, _, _) = stream(&s, &next).await;
    assert_eq!(msg2["content"][1]["text"], "The tool returned its output. Done.", "{msg2}");
    let g = s.last_gen();
    let live = p1 + n_gen - 1;
    assert_eq!((g["from"].as_str(), g["live_before"].as_u64().unwrap() as usize), (Some("live"), live), "{g}");
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n_prompt2 - live);
    let prompt = prompt_of(&s, &muse_dir().unwrap());
    assert!(prompt.contains("<|start|>tool Bash<|message|><tool_output name=\"Bash\">\na.txt\nb.txt"), "{prompt}");
}

#[tokio::test]
async fn stop_sequences_end_the_answer() {
    let Some(s) = muse_server("muse-stop", &[]) else { return };
    let body = json!({"model": "m", "max_tokens": 200, "stop_sequences": ["END"],
        "messages": [{"role": "user", "content": "FAKE_REPLY<<think</think>one two END three>>"}]});
    let m: Value = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["stop_reason"], "stop_sequence", "{m}");
    assert_eq!(m["stop_sequence"], "END");
    // (Muse's template does not trim the text, so neither does the parser: what is before the stop is kept)
    assert_eq!(m["content"][1]["text"], "one two ");
}

/// A `cache_control` mark is found in Muse's prompt by rendering the messages up to the marked one: the position is the
/// start of the next message, also when an assistant message of the history is several messages of the prompt.
#[tokio::test]
async fn a_cache_mark_is_found_by_rendering_the_messages_up_to_it() {
    let Some(dir) = muse_dir() else { return };
    let (tok, tpl) = micrinf_server::text::dialect::load_text(
        micrinf_models::Family::MuseGlimmer,
        &dir,
        &dir.join("tokenizer.json"),
        &dir.join("chat_template.jinja"),
    )
    .unwrap();
    use micrinf_server::api::{cache_mark, mapping::map_openai, server::render_mapped};
    let mark = |msgs: Value, tools: Value| {
        let body = json!({"reasoning_effort": "high", "tools": tools, "messages": msgs});
        let prepared = render_mapped(&tpl, &tok, map_openai(&body, "off").unwrap()).unwrap();
        let m = cache_mark::find(&body)?;
        let p = cache_mark::locate(&tpl, &tok, &prepared, &m)?;
        Some((tok.decode(&prepared.ids[..p]), tok.decode(&prepared.ids[p..])))
    };
    let ephemeral = json!({"type": "ephemeral"});
    // the marked message is the last user message: the generation prompt follows
    let (head, tail) = mark(
        json!([{"role": "system", "content": "Docs."},
               {"role": "user", "content": "list", "cache_control": ephemeral}]),
        json!([]),
    )
    .unwrap();
    assert!(head.ends_with("list<|eot|>") && tail == "<|start|>assistant", "{head:?} {tail:?}");
    // an assistant message with reasoning and a tool call is several messages of the prompt; the mark is before them
    let tool = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let (head, tail) = mark(
        json!([{"role": "user", "content": "list", "cache_control": ephemeral},
               {"role": "assistant", "content": "ok", "reasoning_content": "think"},
               {"role": "user", "content": "more"}]),
        tool,
    )
    .unwrap();
    assert!(head.ends_with("list<|eot|>"), "{head:?}");
    assert!(tail.starts_with("<|start|>assistant to=") && tail.ends_with("more<|eot|><|start|>assistant"), "{tail:?}");
}

/// One server for both families: Muse's context is 256K by default and at most 256K (also live), it runs one request at a
/// time, and the memory figures come from its profile.
#[tokio::test]
async fn the_family_profile_sets_context_sequences_and_memory() {
    let Some(s) = muse_server("muse-profile", &[]) else { return };
    let c = client();
    let status = || async { c.get(s.url("/engine/v1/status")).send().await.unwrap().json::<Value>().await.unwrap() };
    let st = status().await;
    assert_eq!(st["max_context"], 262_144, "{st}");
    assert_eq!(st["sequences"].as_array().unwrap().len(), 1, "{st}");
    assert_eq!(
        (st["sequences"][0]["state"].as_str(), st["sequences"][0]["kv_tokens"].as_u64()),
        (Some("idle"), Some(262_144)),
        "{st}"
    );
    let ctx = |n: u64| {
        let r = c.post(s.url("/engine/v1/context")).json(&json!({"max_context": n}));
        async move {
            let r = r.send().await.unwrap();
            (r.status().as_u16(), r.json::<Value>().await.unwrap())
        }
    };
    let (code, v) = ctx((1 << 20) + 1).await;
    assert_eq!(code, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("1048576"), "{v}");
    let (code, v) = ctx(100_000).await;
    assert_eq!((code, v["max_context"].as_u64()), (200, Some(100_352)), "{v}");
    assert_eq!(status().await["max_context"], 100_352);
    // the plan lists no size beyond the model's
    let plan: Value = c.get(s.url("/engine/v1/context/plan")).send().await.unwrap().json().await.unwrap();
    let sizes: Vec<u64> =
        plan["candidates"].as_array().unwrap().iter().map(|c| c["max_context"].as_u64().unwrap()).collect();
    assert_eq!(sizes, [65_536, 131_072, 262_144, 524_288, 1_048_576], "{plan}");
}

/// A reply that goes straight to the user has no thinking time: the status must not show its whole time as thinking.
#[tokio::test]
async fn a_reply_without_reasoning_has_no_thinking_time() {
    let Some(s) = muse_server("muse-no-reasoning", &[]) else { return };
    let ask = |text: &str| {
        let body = json!({"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": text}]});
        let req = client().post(s.url("/v1/chat/completions")).json(&body);
        async move { req.send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let direct = ask("FAKE_REPLY<<just the answer>>").await;
    assert_eq!(direct["choices"][0]["message"]["content"], "just the answer", "{direct}");
    assert!(direct["usage"]["micrinf"]["duration_s"].as_f64().is_some_and(|d| d > 0.0), "{direct}");
    assert!(direct["usage"]["micrinf"].get("thinking_s").is_none(), "{direct}");
    let thought = ask("FAKE_REPLY<<some reasoning</think>the answer>>").await;
    assert!(thought["usage"]["micrinf"]["thinking_s"].as_f64().is_some(), "{thought}");
}

#[tokio::test]
async fn what_muse_cannot_do_is_refused_in_words() {
    let Some(s) = muse_server("muse-refuse", &[]) else { return };
    let c = client();
    let status: Value = c.get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(status["efforts"], json!(["low", "medium", "high", "xhigh"]));
    assert_eq!(status["images"], false);
    let schema = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}});
    let r = c
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "response_format": schema, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    assert!(r.text().await.unwrap().contains("JSON schema"));
    let r =
        c.post(s.url("/v1/completions")).json(&json!({"prompt": "fn main() {", "suffix": "}"})).send().await.unwrap();
    assert_eq!(r.status(), 400);
    assert!(r.text().await.unwrap().contains("fill-in-the-middle"));
    // a plain completion works
    let r: Value = c
        .post(s.url("/v1/completions"))
        .json(&json!({"prompt": "FAKE_REPLY<<abc>>"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["choices"][0]["text"], "abc");
}

/// The terminal chat's endpoint: the client sends the ids of its prompt and gets the reply's tokens, the end token
/// among them.
#[tokio::test]
async fn the_engine_endpoint_generates_from_muse_ids() {
    let Some(s) = muse_server("muse-engine", &[]) else { return };
    let dir = muse_dir().unwrap();
    let tok = micrinf_server::text::tokenizer::Tok::load(&dir.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|start|>user<|message|>FAKE_REPLY<<a</think>b>><|eot|><|start|>assistant").unwrap();
    let body = json!({"ids": ids, "max_new": 100, "thinking": true, "think": null,
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0}});
    let r = client().post(s.url("/engine/v1/generate")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let text = r.text().await.unwrap();
    let events: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let toks: Vec<u32> =
        events.iter().filter(|e| e["event"] == "token").map(|e| e["id"].as_u64().unwrap() as u32).collect();
    let eot = tok.token_id("<|eot|>").unwrap();
    assert_eq!(toks.last(), Some(&eot));
    assert_eq!(
        tok.decode(&toks[..toks.len() - 1]),
        " to=self<|message|>a<|eom|><|start|>assistant to=user<|message|>b"
    );
    assert_eq!(events.last().unwrap()["reason"], "eos");
}

/// The thinking budget closes a reasoning message: the early-stop sentence, `<|eom|>` and the start of the next
/// message are forced, and the model writes the recipient itself. The default budgets are Qwen4's table (low 2K, high 16K, xhigh 32K).
#[tokio::test]
async fn a_thinking_budget_closes_the_reasoning_message() {
    let long = format!("FAKE_REPLY<<{}</think>The answer is 42.>>", "Let me think again. ".repeat(100));
    let Some(dir) = muse_dir() else { return };
    let s =
        Server::start_in(&dir, "muse-budget", &["--think-budget", "low=64"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "3")]);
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
    let ends: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "end").collect();
    assert_eq!((ends[0]["reason"].as_str(), ends[1]["reason"].as_str()), (Some("cancelled"), Some("eos")));
    let prompt = prompt_of(&s, &dir);
    assert!(prompt.ends_with("directly now.<|eom|><|start|>assistant"), "{}", &prompt[prompt.len() - 120..]);
    // without --think-budget the table of Qwen4 applies (low: 2K): a reasoning that does not end is closed
    let long = format!("FAKE_REPLY<<{}</think>The answer is 42.>>", "Let me think again. ".repeat(800));
    let s = Server::start_in(&dir, "muse-default-budget", &[], &[]);
    let r: Value = client()
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "reasoning_effort": "low", "max_tokens": 8000,
                      "messages": [{"role": "user", "content": long}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let m = &r["choices"][0]["message"];
    assert!(m["reasoning_content"].as_str().unwrap().trim_end().ends_with("directly now."), "{r}");
    assert_eq!(m["content"], "The answer is 42.");
    // (the request's own budget works as for Qwen4)
    let r: Value = client()
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "reasoning_effort": "low", "thinking_budget": 0, "max_tokens": 8000,
                      "messages": [{"role": "user", "content": long}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["choices"][0]["message"]["reasoning_content"].as_str().unwrap().matches("think again").count(), 800);
}

/// The engine reads the cancel flag a step late (a draft of several tokens): when the model closes its reasoning in
/// those tokens itself, the early-stop text is not forced into the answer it has begun.
#[tokio::test]
async fn a_reasoning_that_closes_as_the_budget_is_reached_gets_no_forced_text() {
    let Some(dir) = muse_dir() else { return };
    let tok = micrinf_server::text::tokenizer::Tok::load(&dir.join("tokenizer.json")).unwrap();
    // the reasoning ends a few tokens after the budget of 64 (its message header counts too)
    let mut reps = 1;
    while tok.encode(&format!(" to=self<|message|>{}", "Let me think again. ".repeat(reps))).unwrap().len() < 67 {
        reps += 1;
    }
    let reply = format!(
        "FAKE_REPLY<<{}</think>The answer is 42, as computed above, and nothing more.>>",
        "Let me think again. ".repeat(reps)
    );
    let s = Server::start_in(
        &dir,
        "muse-budget-late",
        &["--think-budget", "low=64"],
        &[("MICRINF_FAKE_OVERSHOOT", "8"), ("MICRINF_FAKE_TOKEN_DELAY_MS", "2")],
    );
    let r: Value = client()
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "reasoning_effort": "low", "max_tokens": 4000,
                      "messages": [{"role": "user", "content": reply}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let m = &r["choices"][0]["message"];
    assert_eq!(m["content"], "The answer is 42, as computed above, and nothing more.", "{r}");
    let thinking = m["reasoning_content"].as_str().unwrap();
    assert!(!thinking.contains("Considering the limited time"), "{r}");
    assert_eq!(thinking.matches("think again").count(), reps, "the reasoning is the model's own: {r}");
    // the generation went on from the live state with nothing inserted but the last token
    let log = s.full_log();
    let gens: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "gen").collect();
    assert_eq!(gens.len(), 2, "{log:?}");
    assert_eq!(gens[1]["n_ids"], 1, "{}", gens[1]);
}

/// A reply that goes straight to the user has no reasoning message: the thinking budget does not apply to its answer.
#[tokio::test]
async fn an_answer_without_reasoning_is_not_cut_by_the_thinking_budget() {
    let Some(dir) = muse_dir() else { return };
    let answer = "This answer comes straight to the user and is longer than the thinking budget. ".repeat(8);
    let s = Server::start_in(&dir, "muse-budget-no-reasoning", &["--think-budget", "low=64"], &[]);
    let r: Value = client()
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "reasoning_effort": "low", "max_tokens": 4000,
                      "messages": [{"role": "user", "content": format!("FAKE_REPLY<<{answer}>>")}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let m = &r["choices"][0]["message"];
    assert_eq!(m["content"], answer.as_str(), "{r}");
    assert!(m.get("reasoning_content").is_none_or(|v| v.is_null() || v == ""), "{r}");
    let log = s.full_log();
    assert_eq!(log.iter().filter(|c| c["cmd"] == "gen").count(), 1, "the generation was not interrupted: {log:?}");
}

/// Muse's repetition guard is the loop stop only; an option of the server wins.
#[tokio::test]
async fn muse_has_the_loop_stop_only_unless_an_option_says_more() {
    let Some(dir) = muse_dir() else { return };
    let ask = |s: &Server| {
        let (c, u) = (client(), s.url("/v1/chat/completions"));
        async move {
            let b = json!({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]});
            assert_eq!(c.post(u).json(&b).send().await.unwrap().status(), 200);
        }
    };
    let opts = |s: &Server| {
        s.last_gen()["opts"].as_array().unwrap().iter().map(|o| o.as_str().unwrap().to_string()).collect::<Vec<_>>()
    };
    let s = Server::start_in(&dir, "muse-repeat-default", &[], &[]);
    ask(&s).await;
    let o = opts(&s);
    assert!(o.contains(&"dry=0/1.75/2".to_string()) && o.contains(&"loop_stop=8".to_string()), "{o:?}");
    assert!(o.contains(&"presence=0".to_string()), "{o:?}");
    let s = Server::start_in(&dir, "muse-repeat-option", &["--dry-multiplier", "0.5", "--loop-stop", "0"], &[]);
    ask(&s).await;
    let o = opts(&s);
    assert!(o.contains(&"dry=0.5/1.75/2".to_string()) && o.contains(&"loop_stop=0".to_string()), "{o:?}");
}

/// Muse runs through the plain worker: a SIGTERM stops the running reply and the one queued behind it.
#[tokio::test]
async fn muse_shutdown_with_a_running_and_a_queued_request() {
    let Some(dir) = muse_dir() else { return };
    let mut s = Server::start_in(&dir, "muse-shutdown", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "25")]);
    let long = format!("FAKE_REPLY<<{}>>", "word ".repeat(2000));
    let messages =
        json!({"model": "m", "stream": true, "max_tokens": 4000, "messages": [{"role": "user", "content": long}]});
    let chat =
        json!({"model": "m", "stream": true, "max_tokens": 4000, "messages": [{"role": "user", "content": long}]});
    let t =
        super::api::sigterm_with_open(&mut s, vec![("/v1/messages", messages), ("/v1/chat/completions", chat)]).await;
    assert!(t.is_some_and(|t| t < Duration::from_secs(10)), "{t:?}");
}

/// An OpenAI conversation with a tool call (its arguments are JSON text, its content parts) renders in the model's
/// own template: the bos text, the effort, the messages of the assistant, the tool's output.
#[tokio::test]
async fn the_real_template_renders_a_tool_conversation() {
    let Some(dir) = muse_dir() else { return };
    let s = Server::start_in(&dir, "muse-template", &[], &[]);
    let body = json!({"model": "m", "reasoning_effort": "high", "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Weather in"}, {"type": "text", "text": "Seoul?"}]},
            {"role": "assistant", "content": null, "reasoning_content": "need the tool", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Seoul\", \"days\": 3}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "user", "content": "thanks"}]});
    let r = client().post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let p = prompt_of(&s, &dir);
    let want = [
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model",
        "Be brief.",
        "Reasoning strength: 256.",
        "<|start|>user<|message|>Weather in\n\nSeoul?<|eot|>",
        "<|start|>assistant to=self<|message|>need the tool<|eom|>",
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Seoul</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
        "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n</tool_output><|eot|>",
        "<|start|>user<|message|>thanks<|eot|><|start|>assistant",
    ];
    let mut at = 0;
    for w in want {
        let i = p[at..].find(w).unwrap_or_else(|| panic!("{w:?} not found after byte {at} in\n{p}"));
        at += i + w.len();
    }
}
