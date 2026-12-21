//! The Anthropic Messages and OpenAI routes: streaming and not, sampling, stop conditions, errors, completions,
//! structured output.
use super::*;

#[tokio::test]
async fn plain_streaming_and_non_streaming() {
    // one sequence: the identical prompt below resets it (with several it would go to a fresh one)
    let s = Server::start("plain", &["--max-concurrency", "1"], &[]);
    let body = json!({
        "model": "claude-sonnet-whatever", "max_tokens": 1000, "stream": true,
        "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "adaptive"}, "metadata": {"user_id": "u"}, "context_management": {"edits": []},
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    });
    // (a) streaming
    let (msg, _, _) = stream(&s, &body).await;
    assert_eq!(msg["model"], "claude-sonnet-whatever");
    assert_eq!(msg["content"][0]["type"], "thinking");
    assert_eq!(msg["content"][0]["thinking"], "The user greets me.");
    assert_eq!(msg["content"][0]["signature"], "qwen4-local");
    assert_eq!(msg["content"][1], json!({"type": "text", "text": "Hello! How can I help?"}));
    assert_eq!(msg["content"].as_array().unwrap().len(), 2);
    assert_eq!(msg["stop_reason"], "end_turn");
    let n_prompt = count(&s, &body).await; // (d)
    assert_eq!(msg["usage"]["input_tokens"].as_u64().unwrap() as usize, n_prompt);
    assert_eq!(msg["usage"]["cache_read_input_tokens"], 0);
    let g = s.last_gen();
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n_prompt);
    // thinking-mode defaults: temperature 0.6 (Qwen4 card: 1.0), top_p 0.95, top_k 20, no presence penalty
    let opts = g["opts"].as_array().unwrap();
    for o in ["temp=0.6", "top_p=0.95", "top_k=20", "presence=0"] {
        assert!(opts.iter().any(|x| x == o), "default {o}: {g}");
    }
    let n_out = msg["usage"]["output_tokens"].as_u64().unwrap();
    assert!(n_out > 5);
    // the server's speed figures (crate::timing) in the streamed message_delta usage
    let mi = &msg["usage"]["micrinf"];
    assert_eq!(mi["gen_tokens"].as_u64(), Some(n_out), "{msg}");
    assert_eq!(mi["prefill_tokens"].as_u64().unwrap() as usize, n_prompt, "{msg}");
    assert!(mi["thinking_s"].as_f64().is_some() && mi["duration_s"].as_f64().unwrap() > 0.0, "{msg}");
    assert!(mi["gen_tok_s_max"].as_f64().unwrap() >= mi["gen_tok_s"].as_f64().unwrap(), "{msg}");

    // (e) non-streaming, identical request -> snap == prompt is not a proper prefix -> full prefill (reset)
    let mut b2 = body.clone();
    b2["stream"] = json!(false);
    b2["temperature"] = json!(0.0);
    let r = client().post(s.url("/v1/messages")).json(&b2).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let m: Value = r.json().await.unwrap();
    assert_eq!(m["type"], "message");
    assert_eq!(m["role"], "assistant");
    assert!(m["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(m["content"], msg["content"]);
    assert_eq!(m["stop_reason"], "end_turn");
    assert_eq!(m["usage"]["output_tokens"].as_u64().unwrap(), n_out);
    let g = s.last_gen();
    assert!(g["opts"].as_array().unwrap().iter().any(|o| o == "temp=0"), "request temperature: {g}");
    let log = s.runner_log();
    assert_eq!(log[log.len() - 2]["cmd"], "reset");

    // effort off: no thinking block
    let mut b3 = b2.clone();
    b3["thinking"] = json!({"type": "disabled"});
    let m: Value = client().post(s.url("/v1/messages")).json(&b3).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"], json!([{"type": "text", "text": "Hello! How can I help?"}]));
    // effort off: the non-thinking defaults for what the request does not set (temperature 0 is set)
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    for o in ["temp=0", "top_p=0.8", "top_k=20", "presence=0"] {
        assert!(opts.iter().any(|x| x == o), "effort off {o}: {g}");
    }
    // the Anthropic API has no presence_penalty: a stray field is ignored
    let mut b4 = b3.clone();
    b4.as_object_mut().unwrap().remove("temperature");
    b4["presence_penalty"] = json!(0.3);
    let r = client().post(s.url("/v1/messages")).json(&b4).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    assert!(opts.iter().any(|x| x == "temp=0.7") && opts.iter().any(|x| x == "presence=0"), "{g}");
}

#[tokio::test]
async fn force_sampling_and_command_line_values() {
    // --force-sampling: Claude Code's temperature 1 is ignored; --presence-penalty / --top-k override both modes
    let s = Server::start("force", &["--force-sampling", "--presence-penalty", "0.5", "--top-k", "40"], &[]);
    let body = json!({"model": "m", "max_tokens": 50, "temperature": 1, "top_p": 0.5,
                      "messages": [{"role": "user", "content": "hi"}]});
    let r = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    for o in ["temp=0.6", "top_p=0.95", "top_k=40", "presence=0.5"] {
        assert!(opts.iter().any(|x| x == o), "{o}: {g}");
    }
    let mut b = body.clone();
    b["thinking"] = json!({"type": "disabled"});
    client().post(s.url("/v1/messages")).json(&b).send().await.unwrap();
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    for o in ["temp=0.7", "top_p=0.8", "top_k=40", "presence=0.5"] {
        assert!(opts.iter().any(|x| x == o), "{o}: {g}");
    }
}

/// Web pages cannot call the server: an `Origin` of another site, or a `Host` that is not this machine (DNS
/// rebinding), gets 403 on every endpoint; clients without `Origin` (the app, the CLI) and local pages pass.
#[tokio::test]
async fn cross_site_requests_are_refused() {
    let s = Server::start("origin", &[], &[]);
    let c = client();
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5});
    let chat = |headers: &[(&str, &str)]| {
        let mut r = c.post(s.url("/v1/chat/completions")).json(&body);
        for (k, v) in headers {
            r = r.header(*k, *v);
        }
        async move { r.send().await.unwrap() }
    };
    for h in [("origin", "https://evil.example"), ("origin", "null"), ("host", "evil.example:8484")] {
        let r = chat(&[h]).await;
        assert_eq!(r.status(), 403, "{h:?}");
        let e: Value = r.json().await.unwrap();
        assert_eq!(e["error"]["type"], "permission_error", "{h:?}");
    }
    let r = c.post(s.url("/engine/v1/shutdown")).header("origin", "https://evil.example").send().await.unwrap();
    assert_eq!(r.status(), 403);
    assert!(s.runner_log().iter().all(|c| c["cmd"] != "gen"), "a refused request reached the model");

    for h in [&[][..], &[("origin", "http://localhost:3000")], &[("origin", "http://127.0.0.1:8484")]] {
        let r = chat(h).await;
        assert_eq!(r.status(), 200, "{h:?}");
        let m: Value = r.json().await.unwrap();
        assert_eq!(m["object"], "chat.completion");
    }
}

#[tokio::test]
async fn stop_sequences_max_tokens_pings_errors_auth() {
    let s = Server::start(
        "misc",
        &["--api-key", "sekret", "--ping-secs", "0.1"],
        &[("MICRINF_FAKE_CHUNK_DELAY_MS", "150"), ("MICRINF_FAKE_TOKEN_DELAY_MS", "1")],
    );
    let c = client();
    // auth
    let body = json!({"model": "m", "max_tokens": 100, "stream": true,
        "messages": [{"role": "user", "content": format!("FAKE_REPLY<<t</think>one two STOP three{}>>", " more".repeat(200))}],
        "stop_sequences": ["STOP"]});
    let r = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "authentication_error");
    let r = c.post(s.url("/v1/messages")).header("authorization", "Bearer sekret").json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let events = parse_sse(&r.text().await.unwrap());
    let (msg, _) = assemble(&events);
    assert_eq!(msg["stop_reason"], "stop_sequence");
    assert_eq!(msg["stop_sequence"], "STOP");
    assert_eq!(msg["content"][1]["text"], "one two");
    // the server stops the generation after the stop sequence
    assert_eq!(s.wait_ends(1)[0], "cancelled");

    // max_tokens inside the thinking block
    let body = json!({"model": "m", "max_tokens": 3, "stream": true,
        "messages": [{"role": "user", "content": "FAKE_REPLY<<a long long long long thought</think>x>>"}]});
    let r = c.post(s.url("/v1/messages")).header("x-api-key", "sekret").json(&body).send().await.unwrap();
    let (msg, _) = assemble(&parse_sse(&r.text().await.unwrap()));
    assert_eq!(msg["stop_reason"], "max_tokens");
    assert_eq!(msg["content"].as_array().unwrap().len(), 1);
    assert_eq!(msg["content"][0]["type"], "thinking");
    assert_eq!(msg["usage"]["output_tokens"], 3);

    // long prompt (> 2048 tokens): the fake prefill sleeps per chunk -> pings keep the stream alive
    let long = "word ".repeat(5000);
    let body =
        json!({"model": "m", "max_tokens": 100, "stream": true, "messages": [{"role": "user", "content": long}]});
    let r = c.post(s.url("/v1/messages")).header("x-api-key", "sekret").json(&body).send().await.unwrap();
    let (msg, pings) = assemble(&parse_sse(&r.text().await.unwrap()));
    assert_eq!(msg["stop_reason"], "end_turn");
    assert!(pings >= 3, "pings during prefill: {pings}");

    // errors are Anthropic-shaped
    let r = c.post(s.url("/v1/messages")).header("x-api-key", "sekret").body("{not json").send().await.unwrap();
    assert_eq!(r.status(), 400);
    let e: Value = r.json().await.unwrap();
    assert_eq!(e["type"], "error");
    assert_eq!(e["error"]["type"], "invalid_request_error");
    let r = c
        .post(s.url("/v1/messages"))
        .header("x-api-key", "sekret")
        .json(&json!({"model": "m", "max_tokens": 5, "messages": [{"role": "robot", "content": "x"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);

    // models / hello
    let r = c.get(s.url("/v1/models")).header("x-api-key", "sekret").send().await.unwrap();
    let m: Value = r.json().await.unwrap();
    assert_eq!(m["data"][0]["type"], "model");
    assert_eq!(m["data"][0]["object"], "model"); // OpenAI shape too
    assert_eq!(m["object"], "list");
    assert_eq!(m["has_more"], false);
    assert_eq!(m["first_id"], m["data"][0]["id"]);
    let r = c.head(s.url("/api/hello")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r = c.get(s.url("/")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r = c.get(s.url("/v1/nope")).send().await.unwrap();
    assert_eq!(r.status(), 404);

    // the server logs one line per finished request
    let lines = s.log_lines();
    assert!(lines.iter().filter(|l| l.contains(" prompt=") && l.contains(" reused=")).count() >= 3, "{lines:#?}");
}

#[tokio::test]
async fn client_disconnect_mid_stream_cancels_the_generation() {
    let s = Server::start("disconnect", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "20")]);
    let body = json!({"model": "m", "max_tokens": 200, "stream": true,
        "messages": [{"role": "user", "content": "FAKE_REPLY<<thinking a while about many things here</think>and a fairly long answer text follows here>>"}]});
    {
        let mut r = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap();
        let _first = r.chunk().await.unwrap();
        // drop the response: client disconnects
    }
    // the abandoned generation is cancelled, and the next request is served correctly
    let body2 =
        json!({"model": "m", "max_tokens": 50, "stream": false, "messages": [{"role": "user", "content": "hi"}]});
    let m: Value = client().post(s.url("/v1/messages")).json(&body2).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"][1]["text"], "Hello! How can I help?");
    let log = s.runner_log();
    assert_eq!(log.iter().filter(|c| c["cmd"] == "gen").count(), 2);
    assert_eq!(s.ends(), vec!["cancelled", "eos"]);
}

// ---- OpenAI chat completions -------------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_completions() {
    let s = Server::start("openai", &["--ping-secs", "0.1"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "1")]);
    let c = client();
    // non-streaming: reasoning_content + content + usage
    let body = json!({"model": "gpt-whatever", "messages": [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let m: Value = r.json().await.unwrap();
    assert_eq!(m["object"], "chat.completion");
    assert_eq!(m["model"], "gpt-whatever");
    let msg = &m["choices"][0]["message"];
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["content"], "Hello! How can I help?");
    assert_eq!(msg["reasoning_content"], "The user greets me.");
    assert_eq!(m["choices"][0]["finish_reason"], "stop");
    let u = &m["usage"];
    let n_prompt = u["prompt_tokens"].as_u64().unwrap();
    assert_eq!(n_prompt as usize, s.last_gen()["n_ids"].as_u64().unwrap() as usize);
    assert_eq!(u["total_tokens"].as_u64().unwrap(), n_prompt + u["completion_tokens"].as_u64().unwrap());
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(u["micrinf"]["gen_tokens"], u["completion_tokens"], "{u}");
    assert_eq!(u["micrinf"]["prefill_tokens"], u["prompt_tokens"], "{u}");

    // streaming with tools: reasoning deltas, content deltas, one tool call, finish tool_calls, usage chunk
    let tools = json!([{"type": "function", "function": {"name": "Bash", "description": "run",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}]);
    let body = json!({"model": "m", "stream": true, "stream_options": {"include_usage": true}, "tools": tools,
                      "messages": [{"role": "user", "content": "list the files"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let datas = sse_data(&r.text().await.unwrap());
    let (content, reasoning, calls, finish, usage) = assemble_openai(&datas);
    assert_eq!(reasoning, "I should list the files.");
    assert_eq!(content, "Let me check.");
    assert_eq!(finish, "tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "Bash");
    let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"command": "ls -la", "timeout": 5000}));
    let call_id = calls[0]["id"].as_str().unwrap().to_string();
    assert!(call_id.starts_with("call_"));
    let usage = usage.expect("usage chunk with include_usage");
    let p1 = usage["prompt_tokens"].as_u64().unwrap() as usize;
    let g1 = usage["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(usage["micrinf"]["gen_tokens"].as_u64().unwrap() as usize, g1, "{usage}");
    assert!(usage["micrinf"]["prefill_tok_s"].as_f64().unwrap() > 0.0, "{usage}");

    // the tool result turn (assistant tool_calls with JSON-string arguments) reuses the cached prefix
    let body = json!({"model": "m", "stream": false, "tools": tools, "messages": [
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": content, "reasoning_content": reasoning,
         "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "Bash", "arguments": calls[0]["function"]["arguments"]}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "a.txt\nb.txt"}]});
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["content"], "The tool returned its output. Done.");
    let g = s.last_gen();
    assert_eq!(g["from"], "live", "canonical re-render of the tool call: everything reused");
    assert_eq!(m["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize, p1 + g1 - 1);

    // stop (string), max_tokens -> length, reasoning_effort none -> no reasoning
    let body = json!({"model": "m", "stop": "STOP", "reasoning_effort": "none",
                      "messages": [{"role": "user", "content": "FAKE_REPLY<<t</think>alpha STOP beta>>"}]});
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["content"], "alpha");
    assert!(m["choices"][0]["message"].get("reasoning_content").is_none());
    assert_eq!(m["choices"][0]["finish_reason"], "stop");
    let body = json!({"model": "m", "max_tokens": 3, "stream": true,
                      "messages": [{"role": "user", "content": "FAKE_REPLY<<a long long long long thought</think>x>>"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    let (_, reasoning, _, finish, usage) = assemble_openai(&sse_data(&r.text().await.unwrap()));
    assert_eq!(finish, "length");
    assert!(!reasoning.is_empty());
    assert!(usage.is_none(), "no usage chunk without include_usage");
    let g = s.last_gen();
    assert!(g["opts"].as_array().unwrap().iter().any(|o| o == "temp=0.6"), "default temperature: {g}");
    // presence_penalty from the request; reasoning_effort none -> the non-thinking defaults for the rest
    let body = json!({"model": "m", "presence_penalty": 0.5, "frequency_penalty": 0, "repetition_penalty": 1.0, "min_p": 0,
                      "reasoning_effort": "none", "max_completion_tokens": 5, "messages": [{"role": "user", "content": "hi"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    for o in ["temp=0.7", "top_p=0.8", "top_k=20", "presence=0.5"] {
        assert!(opts.iter().any(|x| x == o), "{o}: {g}");
    }
    let body = json!({"model": "m", "reasoning_effort": "none", "max_completion_tokens": 5, "frequency_penalty": 0.4,
                      "messages": [{"role": "user", "content": "hi"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200, "non-neutral frequency_penalty is ignored");
    assert!(s.last_gen()["opts"].as_array().unwrap().iter().any(|x| x == "presence=0"));
    for bad in [json!(-0.5), json!(2.5), json!("x")] {
        let body = json!({"model": "m", "presence_penalty": bad, "messages": [{"role": "user", "content": "hi"}]});
        let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
        assert_eq!(r.status(), 400, "presence_penalty {bad}");
        let e: Value = r.json().await.unwrap();
        assert!(e["error"]["message"].as_str().unwrap().contains("presence_penalty"), "{e}");
    }
    let body = json!({"model": "m", "temperature": 0, "top_p": 0.5, "max_completion_tokens": 5,
                      "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]});
    c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    let g = s.last_gen();
    let opts = g["opts"].as_array().unwrap();
    assert!(opts.iter().any(|o| o == "temp=0") && opts.iter().any(|o| o == "top_p=0.5"), "{g}");
    assert_eq!(g["max_new"], 5);

    // errors are OpenAI-shaped
    let r = c.post(s.url("/v1/chat/completions")).body("{nope").send().await.unwrap();
    assert_eq!(r.status(), 400);
    let e: Value = r.json().await.unwrap();
    assert_eq!(e["error"]["type"], "invalid_request_error");
    let r = c.post(s.url("/v1/chat/completions")).json(&json!({"model": "m", "messages": []})).send().await.unwrap();
    assert_eq!(r.status(), 400);
    let r = c
        .post(s.url("/v1/chat/completions"))
        .json(&json!({"model": "m", "n": 2, "messages": [{"role": "user", "content": "x"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);

    // keep-alive comments during a long prefill do not break the stream
    let body = json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "word ".repeat(5000)}]});
    let s2 = Server::start("openai-ka", &["--ping-secs", "0.05"], &[("MICRINF_FAKE_CHUNK_DELAY_MS", "100")]);
    let r = c.post(s2.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    let text = r.text().await.unwrap();
    assert!(text.contains(": keep-alive"), "{text}");
    let (content, ..) = assemble_openai(&sse_data(&text));
    assert_eq!(content, "Hello! How can I help?");
}

// ---- engine endpoints (what the chat client attaches through) --------------------------------------------

#[tokio::test]
async fn text_completions_fim_and_embeddings() {
    let s = Server::start("completions", &[], &[]);
    let c = client();
    let tok = micrinf_server::text::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
    let post = |body: Value| c.post(s.url("/v1/completions")).json(&body).send();

    // raw prompt: no chat template, leading whitespace kept, completion defaults (no thinking, temperature 0.2)
    let r: Value =
        post(json!({"model": "m", "prompt": "x FAKE_REPLY<<    return 1>>"})).await.unwrap().json().await.unwrap();
    assert_eq!(r["object"], "text_completion");
    assert_eq!(r["choices"][0]["text"], "    return 1");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(tok.decode(&ids_of(&s.last_gen())), "x FAKE_REPLY<<    return 1>>");
    assert!(s.last_gen()["opts"].as_array().unwrap().contains(&json!("temp=0.2")));
    let u = &r["usage"];
    assert_eq!(
        u["total_tokens"].as_u64().unwrap(),
        u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()
    );

    // fill-in-the-middle: Qwen's layout; a FIM special token ends the completion
    let r: Value = post(json!({"prompt": ["def f():\n    # FAKE_REPLY<<return 2<|fim_pad|>junk>>\n"], "suffix": "\nprint(f())\n", "max_tokens": 64}))
        .await.unwrap().json().await.unwrap();
    assert_eq!(r["choices"][0]["text"], "return 2");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        tok.decode(&ids_of(&s.last_gen())),
        "<|fim_prefix|>def f():\n    # FAKE_REPLY<<return 2<|fim_pad|>junk>>\n<|fim_suffix|>\nprint(f())\n<|fim_middle|>"
    );

    // stop strings, max_tokens
    let r: Value =
        post(json!({"prompt": "FAKE_REPLY<<abc\ndef>>", "stop": ["\n"]})).await.unwrap().json().await.unwrap();
    assert_eq!(
        (r["choices"][0]["text"].as_str(), r["choices"][0]["finish_reason"].as_str()),
        (Some("abc"), Some("stop"))
    );
    let r: Value = post(json!({"prompt": "FAKE_REPLY<<one two three four>>", "max_tokens": 2}))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        (r["choices"][0]["text"].as_str(), r["choices"][0]["finish_reason"].as_str()),
        (Some("one two"), Some("length"))
    );

    // streaming: text_completion chunks, a usage chunk, [DONE]
    let r = post(json!({"prompt": "FAKE_REPLY<<a b c>>", "stream": true, "stream_options": {"include_usage": true}}))
        .await
        .unwrap();
    let datas = sse_data(&r.text().await.unwrap());
    assert_eq!(datas.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = datas[..datas.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    let text: String = chunks.iter().filter_map(|c| c["choices"][0]["text"].as_str()).collect();
    assert_eq!(text, "a b c");
    assert!(chunks.iter().all(|c| c["object"] == "text_completion"));
    assert_eq!(chunks[chunks.len() - 2]["choices"][0]["finish_reason"], "stop");
    assert!(chunks.last().unwrap()["usage"]["completion_tokens"].as_u64().unwrap() > 0);

    // unsupported options, embeddings
    assert_eq!(post(json!({"prompt": "a", "echo": true})).await.unwrap().status(), 400);
    assert_eq!(post(json!({"prompt": ["a", "b"]})).await.unwrap().status(), 400);
    let r = c.post(s.url("/v1/embeddings")).json(&json!({"input": "a", "model": "m"})).send().await.unwrap();
    assert_eq!(r.status(), 501);
    let e: Value = r.json().await.unwrap();
    assert!(e["error"]["message"].as_str().unwrap().contains("not an embedding model"));
}

#[tokio::test]
async fn structured_outputs() {
    let s = Server::start("structured", &[], &[]);
    let c = client();
    let schema = json!({"type": "object", "properties": {"name": {"enum": ["Ada", "Bob"]}, "age": {"type": "integer"}},
                        "required": ["name", "age"], "additionalProperties": false});
    let rf = json!({"type": "json_schema", "json_schema": {"name": "person", "strict": true, "schema": schema}});
    let chat = |text: &str, effort: &str, rf: &Value| json!({"messages": [{"role": "user", "content": text}], "reasoning_effort": effort, "response_format": rf});
    let ask = |body: Value| {
        let r = c.post(s.url("/v1/chat/completions")).json(&body).send();
        async move { r.await.unwrap().json::<Value>().await.unwrap() }
    };
    let valid = |content: &str| {
        let v: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("not JSON ({e}): {content:?}"));
        assert!(v["name"] == "Ada" || v["name"] == "Bob", "{v}");
        assert!(v["age"].as_f64().is_some_and(|x| x.fract() == 0.0), "{v}"); // an integer ("-0" parses as a float)
        assert_eq!(v.as_object().unwrap().len(), 2, "{v}");
    };
    // a reply that fits the schema passes unchanged
    let m = ask(chat("FAKE_REPLY<<{\"name\": \"Bob\", \"age\": 7}>>", "none", &rf)).await;
    assert_eq!(m["choices"][0]["message"]["content"], "{\"name\": \"Bob\", \"age\": 7}");
    // one that does not is forced into the schema (the fake takes the lowest allowed token where its own is not)
    let m = ask(chat("FAKE_REPLY<<Sure! Here is a person.>>", "none", &rf)).await;
    valid(m["choices"][0]["message"]["content"].as_str().unwrap());
    // thinking stays free; the answer after </think> is constrained
    let m =
        ask(chat("FAKE_REPLY<<Let me think {not json}</think>{\"name\": \"Ada\", \"age\": 36}>>", "high", &rf)).await;
    assert_eq!(m["choices"][0]["message"]["reasoning_content"], "Let me think {not json}");
    valid(m["choices"][0]["message"]["content"].as_str().unwrap());
    // json_object (the fake's free-form fallback never closes a string: give it an object to write)
    let m = ask(chat("FAKE_REPLY<<{\"ok\": [1, 2]}>>", "none", &json!({"type": "json_object"}))).await;
    assert_eq!(m["choices"][0]["message"]["content"], "{\"ok\": [1, 2]}");
    // Anthropic output_format
    let body = json!({"model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
                      "output_format": {"type": "json_schema", "schema": schema},
                      "messages": [{"role": "user", "content": "FAKE_REPLY<<no json here>>"}]});
    let m: Value = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap().json().await.unwrap();
    valid(m["content"][0]["text"].as_str().unwrap());
    // a bad schema / type is a 400
    let bad = chat("hi", "none", &json!({"type": "json_schema", "json_schema": {"schema": {"type": "frobnicate"}}}));
    assert_eq!(c.post(s.url("/v1/chat/completions")).json(&bad).send().await.unwrap().status(), 400);
    let bad = chat("hi", "none", &json!({"type": "regex"}));
    assert_eq!(c.post(s.url("/v1/chat/completions")).json(&bad).send().await.unwrap().status(), 400);
}

/// A generation that fails (here: the fake's injected "Insufficient Memory" error, or a panic) ends the response
/// with an error and leaves the queue free for the next request.
#[tokio::test]
async fn generation_failure_ends_stream_and_frees_the_queue() {
    let s = Server::start("failure", &[], &[]);
    let c = client();
    // OpenAI stream: an error object, then [DONE]
    let body = json!({"stream": true, "messages": [{"role": "user", "content": "FAKE_FAIL please"}]});
    let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    let datas = sse_data(&r.text().await.unwrap());
    assert_eq!(datas.last().unwrap(), "[DONE]");
    let err: Value = serde_json::from_str(&datas[datas.len() - 2]).unwrap();
    assert!(err["error"]["message"].as_str().unwrap().contains("Insufficient Memory"), "{err}");
    // Anthropic stream: an error event
    let body = json!({"model": "m", "max_tokens": 100, "stream": true, "messages": [{"role": "user", "content": "FAKE_FAIL again"}]});
    let r = c.post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    let events = parse_sse(&r.text().await.unwrap());
    assert_eq!(events.last().unwrap().0, "error");
    // non-streaming: 500; a panic in the backend: also 500
    for text in ["FAKE_FAIL", "FAKE_PANIC"] {
        let body = json!({"messages": [{"role": "user", "content": text}]});
        let r = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
        assert_eq!(r.status(), 500, "{text}");
    }
    let st = s.idle_status().await;
    assert_eq!((st["busy"].as_bool(), st["queued"].as_u64()), (Some(false), Some(0)), "{st}");
    // the next request is served normally
    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["content"], "Hello! How can I help?");
}

/// Opens each request (streams), waits until the first one has begun to answer, sends SIGTERM and returns how long the
/// server took to exit (None: it did not within 15 s).
pub(super) async fn sigterm_with_open(s: &mut Server, requests: Vec<(&str, Value)>) -> Option<Duration> {
    let mut open = Vec::new();
    for (path, body) in requests {
        let mut r = client().post(s.url(path)).json(&body).send().await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        if open.is_empty() {
            assert!(r.chunk().await.unwrap().is_some(), "the reply has begun");
        }
        open.push(r);
    }
    let t = Instant::now();
    let pid = s.child.id().to_string();
    assert!(Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
    while t.elapsed() < Duration::from_secs(15) {
        if s.child.try_wait().unwrap().is_some() {
            return Some(t.elapsed());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    None
}

fn long_reply() -> String {
    format!("FAKE_REPLY<<{}>>", "word ".repeat(2000))
}

/// A SIGTERM with a stream still being written ends the server within seconds: the open job is stopped, the server
/// does not wait for the whole reply (it waited for the 30 s of saving the prefix cache).
#[tokio::test]
async fn shutdown_with_an_open_request_does_not_wait_for_the_reply() {
    let mut s = Server::start("shutdown-open", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "25")]);
    let body = json!({"model": "m", "stream": true, "max_tokens": 4000, "messages": [{"role": "user", "content": long_reply()}]});
    let t = sigterm_with_open(&mut s, vec![("/v1/chat/completions", body)]).await;
    assert!(t.is_some_and(|t| t < Duration::from_secs(10)), "{t:?}");
}

/// Requests queued behind the running one are stopped too, and so is a running `/v1/messages` stream.
#[tokio::test]
async fn shutdown_with_queued_requests_and_a_messages_stream() {
    let long = long_reply();
    let messages =
        json!({"model": "m", "stream": true, "max_tokens": 4000, "messages": [{"role": "user", "content": long}]});
    let chat =
        json!({"model": "m", "stream": true, "max_tokens": 4000, "messages": [{"role": "user", "content": long}]});
    let env = [("MICRINF_FAKE_TOKEN_DELAY_MS", "25")];
    // one at a time: the second and third wait behind the first
    let mut s = Server::start("shutdown-queued", &["--max-concurrency", "1"], &env);
    let t = sigterm_with_open(
        &mut s,
        vec![
            ("/v1/messages", messages.clone()),
            ("/v1/chat/completions", chat.clone()),
            ("/v1/messages", messages.clone()),
        ],
    )
    .await;
    assert!(t.is_some_and(|t| t < Duration::from_secs(10)), "queued: {t:?}");
}
