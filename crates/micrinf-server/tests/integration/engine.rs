//! The engine endpoints (stream, cancel, status), checkpoints and effort, usage statistics and live context resize.
use super::*;

#[tokio::test]
async fn engine_api_stream_cancel_status_shutdown() {
    let s = Server::start("engine", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "20")]);
    let c = client();
    let st: Value = c.get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(st["server"], "micrinf");
    assert_eq!(st["engine"], "fake");
    assert_eq!(st["can_cancel"], true);
    assert_eq!(st["max_context"], 65536);
    assert_eq!(st["model_dir"].as_str().unwrap(), std::path::absolute(common::model_dir()).unwrap().to_str().unwrap());
    assert_eq!(st["pid"].as_u64().unwrap() as u32, s.child.id());
    assert!(st["memory_bytes"].as_u64().unwrap() > 1 << 20);
    // the state file describes this server
    let f: Value = serde_json::from_str(&std::fs::read_to_string(s.state_dir.join("server.json")).unwrap()).unwrap();
    assert_eq!(f["pid"], st["pid"]);
    assert_eq!(f["url"].as_str().unwrap(), s.base);

    // a short generation: queued, started, tokens, end
    let tok = micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
    let ids =
        tok.encode("<|im_start|>user\nFAKE_REPLY<<a</think>b>><|im_end|>\n<|im_start|>assistant\n<think>").unwrap();
    let req = json!({"ids": ids, "max_new": 50, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 1.25}, "label": "test"});
    let r = c.post(s.url("/engine/v1/generate")).json(&req).send().await.unwrap();
    assert_eq!(r.headers()["content-type"], "application/x-ndjson");
    let lines: Vec<Value> = r.text().await.unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["event"], "queued");
    assert_eq!(lines[1], json!({"event": "started", "reused": 0, "base": "reset"}));
    let toks: Vec<u32> =
        lines.iter().filter(|l| l["event"] == "token").map(|l| l["id"].as_u64().unwrap() as u32).collect();
    assert_eq!(tok.decode(&toks), "a</think>b<|im_end|>");
    let end = lines.last().unwrap();
    assert_eq!(end["event"], "end");
    assert_eq!(end["reason"], "eos");
    assert_eq!(end["n_gen"].as_u64().unwrap() as usize, toks.len());
    assert!(s.last_gen()["opts"].as_array().unwrap().iter().any(|o| o == "presence=1.25"), "{}", s.last_gen());
    let bad = json!({"ids": ids, "max_new": 5, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 3.0}});
    assert_eq!(c.post(s.url("/engine/v1/generate")).json(&bad).send().await.unwrap().status(), 400);

    // a long one, cancelled through /engine/v1/cancel after a few tokens
    let ids = tok
        .encode(&format!(
            "<|im_start|>user\nFAKE_REPLY<<{}>><|im_end|>\n<|im_start|>assistant\n<think>",
            "w ".repeat(300)
        ))
        .unwrap();
    let req = json!({"ids": ids, "max_new": 1000, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}});
    let mut r = c.post(s.url("/engine/v1/generate")).json(&req).send().await.unwrap();
    let mut buf = String::new();
    let mut job = None;
    let mut n_tok = 0;
    let t0 = std::time::Instant::now();
    let mut end = Value::Null;
    while let Some(chunk) = r.chunk().await.unwrap() {
        buf.push_str(std::str::from_utf8(&chunk).unwrap());
        while let Some(i) = buf.find('\n') {
            let line: Value = serde_json::from_str(&buf[..i]).unwrap();
            buf.drain(..=i);
            match line["event"].as_str().unwrap() {
                "queued" => job = line["job"].as_u64(),
                "token" => {
                    n_tok += 1;
                    if n_tok == 5 {
                        let v: Value = c
                            .post(s.url("/engine/v1/cancel"))
                            .json(&json!({"job": job}))
                            .send()
                            .await
                            .unwrap()
                            .json()
                            .await
                            .unwrap();
                        assert_eq!(v["cancelled"], true);
                    }
                }
                "end" => end = line,
                _ => {}
            }
        }
    }
    assert_eq!(end["reason"], "cancelled", "{end}");
    assert!(n_tok < 20, "stopped right after the cancel: {n_tok} tokens");
    assert!(t0.elapsed().as_secs_f64() < 2.0 * (if std::env::var_os("CI").is_some() { 10.0 } else { 1.0 }));
    // cancelling a finished job is harmless
    let v: Value =
        c.post(s.url("/engine/v1/cancel")).json(&json!({"job": job})).send().await.unwrap().json().await.unwrap();
    assert_eq!(v["cancelled"], false);

    // bad requests
    let r = c
        .post(s.url("/engine/v1/generate"))
        .json(&json!({"ids": [], "max_new": 1, "sampling": {"temperature": 0, "top_p": 1, "top_k": 0}}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);

    // shutdown: the process exits and removes its state file
    let r = c.post(s.url("/engine/v1/shutdown")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let mut s = s;
    let t0 = std::time::Instant::now();
    loop {
        if let Some(st) = s.child.try_wait().unwrap() {
            assert!(st.success(), "{st:?}");
            break;
        }
        assert!(t0.elapsed().as_secs() < 10, "server did not exit");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(!s.state_dir.join("server.json").exists());
}

/// Claude Code-like traffic: two sessions with the same tools + system prompt, an effort switch, an auxiliary
/// request. Checkpoints at the message starts serve the second session; the x-micrinf-effort header pins the
/// effort; misses are explained in the log.
#[tokio::test]
async fn checkpoints_serve_new_sessions_and_effort_is_pinned() {
    // one sequence: the KV rows come from a slot (with several, from the other sequence: tests/concurrency.rs)
    let s = Server::start(
        "checkpoints",
        &["--slot-min-tokens", "10", "--checkpoint-min-tokens", "10", "--max-concurrency", "1"],
        &[],
    );
    let system = "You are an interactive CLI tool. ".repeat(20);
    let session = |user: &str, effort: &str| {
        json!({"model": "m", "max_tokens": 50, "stream": false, "system": system, "tools": [bash_tool()],
               "output_config": {"effort": effort},
               "messages": [{"role": "user", "content": format!("FAKE_REPLY<<ok</think>{user} done>> {user}")}]})
    };
    let post = |body: Value, effort: Option<&'static str>| {
        let mut r = client().post(s.url("/v1/messages")).json(&body);
        if let Some(e) = effort {
            r = r.header("x-micrinf-effort", e);
        }
        async move {
            let r = r.send().await.unwrap();
            let st = r.status();
            (st, r.json::<Value>().await.unwrap())
        }
    };
    // session 1 (pinned low although it asks for high): checkpoints at the start of the system prompt and of the
    // first user message
    let (st, m1) = post(session("first", "high"), Some("low")).await;
    assert_eq!(st, 200, "{m1}");
    let log = s.runner_log();
    let cps: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "checkpoint").collect();
    assert_eq!(cps.len(), 2, "{log:?}");
    let at2 = cps[1]["at"].as_u64().unwrap() as usize;
    // auxiliary request (other system prompt, no tools): overwrites the KV rows; live goes into a slot
    let aux = json!({"model": "haiku", "max_tokens": 20, "system": "Generate a title.",
                     "messages": [{"role": "user", "content": "title please"}]});
    assert_eq!(post(aux, None).await.0, 200);
    // session 2: same tools + system prompt -> checkpoint 2 over the KV rows of the slot
    let (st, m2) = post(session("second", "high"), Some("low")).await;
    assert_eq!(st, 200, "{m2}");
    let log = s.runner_log();
    let n = log.len();
    let load = log.iter().rev().find(|c| c["cmd"] == "load_checkpoint").expect("checkpoint loaded");
    assert_eq!(load["name"], cps[1]["name"]);
    assert!(load["kv"].as_str().unwrap().starts_with("slot:"), "{load}");
    assert_eq!(log[n - 1]["cmd"], "gen");
    assert_eq!(log[n - 1]["live_before"].as_u64().unwrap() as usize, at2);
    assert_eq!(m2["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize, at2);
    // the same session switches effort (no header): the first line differs, nothing is reused, and the log says why
    let (st, _) = post(session("second", "high"), None).await;
    assert_eq!(st, 200);
    assert_eq!(s.last_gen()["live_before"], 0);
    let lines = s.log_lines();
    assert!(lines.iter().any(|l| l.contains("effort=low (pinned; request: high)")), "{lines:#?}");
    assert!(lines.iter().any(|l| l.contains("reasoning effort differs (cached low, new high)")), "{lines:#?}");
    assert!(lines.iter().any(|l| l.contains("checkpoints: saved")), "{lines:#?}");
    // a bad header value is rejected
    let (st, e) = post(session("x", "high"), Some("medium-ish")).await;
    assert_eq!(st, 400, "{e}");
}

#[tokio::test]
async fn force_effort_overrides_requests_and_headers() {
    let s = Server::start("force-effort", &["--force-effort", "off"], &[]);
    let body = json!({"model": "m", "max_tokens": 50, "stream": false, "output_config": {"effort": "high"},
                      "messages": [{"role": "user", "content": "FAKE_REPLY<<thinking</think>answer>>"}]});
    let r = client().post(s.url("/v1/messages")).header("x-micrinf-effort", "high").json(&body).send().await.unwrap();
    let m: Value = r.json().await.unwrap();
    // effort off: the prompt ends in <think></think> and the reply has no thinking block
    assert_eq!(m["content"].as_array().unwrap().len(), 1, "{m}");
    assert_eq!(m["content"][0]["text"], "answer");
}

/// Usage statistics (`--stats`): the fake model's synthetic counts through GET /engine/v1/stats, the files, reset,
/// the save at shutdown; nothing without --stats.
#[tokio::test]
async fn usage_stats_endpoint_files_reset() {
    let body = json!({"model": "m", "max_tokens": 100, "stream": true,
                      "messages": [{"role": "user", "content": "hi"}]});
    let c = client();
    let get = |s: &Server| {
        let (c, u) = (c.clone(), s.url("/engine/v1/stats"));
        async move { c.get(u).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    // off: nothing collected, no files
    let off = Server::start("stats-off", &[], &[]);
    stream(&off, &body).await;
    let v = get(&off).await;
    assert_eq!((v["enabled"].clone(), v["since_unix"].clone()), (json!(false), json!(0)), "{v}");
    assert!(!off.state_dir.join("stats").exists());
    drop(off);

    let s = Server::start("stats-on", &["--stats"], &[]);
    let (msg, _, _) = stream(&s, &body).await;
    let n_prompt = s.last_gen()["n_ids"].as_u64().unwrap();
    let n_out = msg["usage"]["output_tokens"].as_u64().unwrap();
    let v = get(&s).await;
    assert_eq!(v["enabled"], true, "{v}");
    let n = &v["summary"]["ngram"];
    assert_eq!(n["prefill"]["tokens"].as_u64().unwrap(), n_prompt, "{v}");
    assert_eq!(n["decode"]["tokens"].as_u64().unwrap(), n_out, "{v}");
    assert_eq!(n["lookups"].as_u64().unwrap(), 16 * (n_prompt + n_out));
    assert!(n["rows_touched"].as_u64().unwrap() > 0);
    assert_eq!(n["decode"]["ram_hit_per_head"].as_array().unwrap().len(), 16);
    let e = &v["summary"]["experts"];
    assert_eq!(e["all"]["layers"].as_array().unwrap().len(), 40);
    assert_eq!(e["prefill"]["tokens"].as_u64().unwrap(), n_prompt);
    assert_eq!(e["all"]["layers"][0]["selections"].as_u64().unwrap(), 8 * (n_prompt + n_out));
    let dir = s.state_dir.join("stats");
    assert!(dir.join("stats.json").exists() && dir.join("ngram-rows.npy").exists());
    let rows = std::fs::read(dir.join("ngram-rows.npy")).unwrap();
    assert!(rows.starts_with(b"\x93NUMPY"));
    // the human summary of the report
    let rep: micrinf_server::stats::Report = serde_json::from_value(v.clone()).unwrap();
    let text = micrinf_server::stats::human(&rep);
    assert!(text.contains("RAM hits") && text.contains("L39"), "{text}");

    // a second request merges into the files
    stream(&s, &body).await;
    let v2 = get(&s).await;
    assert!(v2["summary"]["ngram"]["lookups"].as_u64().unwrap() > n["lookups"].as_u64().unwrap());
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("stats.json")).unwrap()).unwrap();
    assert_eq!(saved["summary"], v2["summary"]);
    // the counters file holds no text and no token ids
    assert!(saved.get("prompt").is_none() && !saved.to_string().contains("hi\""));

    // reset
    let r = c.post(s.url("/engine/v1/stats/reset")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(!dir.join("stats.json").exists() && !dir.join("ngram-rows.npy").exists());
    assert_eq!(get(&s).await["since_unix"], 0);

    // counts of the last request are saved at shutdown
    stream(&s, &body).await;
    c.post(s.url("/engine/v1/shutdown")).send().await.unwrap();
    let mut s = s;
    let t0 = std::time::Instant::now();
    while s.child.try_wait().unwrap().is_none() {
        assert!(t0.elapsed().as_secs() < 10, "server did not exit");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("stats.json")).unwrap()).unwrap();
    assert_eq!(saved["prefill"]["ngram_tokens"].as_u64().unwrap(), n_prompt, "{saved}");
}

/// NDJSON lines of one /engine/v1/generate call.
async fn engine_gen(s: &Server, ids: &[u32]) -> Vec<Value> {
    let req = json!({"ids": ids, "max_new": 50, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}});
    let r = client().post(s.url("/engine/v1/generate")).json(&req).send().await.unwrap();
    r.text().await.unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[tokio::test]
#[cfg_attr(not(target_os = "macos"), ignore = "the expected sizes follow the Mac (Metal) memory model")]
async fn live_context_resize() {
    // a fake GPU working set of 24 GB: 22.5 GB for the engine, whose weights take 20.9 GB (published sizes; Linux:
    // the CUDA prefill buffers of the estimate on top)
    let ws = (24_000_000_000 + micrinf_server::memory::CUDA_PREFILL).to_string();
    let s = Server::start(
        "resize",
        &["--max-context", "16384"],
        &[("MICRINF_WORKING_SET", ws.as_str()), ("MICRINF_FAKE_TOKEN_DELAY_MS", "5")],
    );
    let c = client();
    let ctx = |body: Value| {
        let c = c.clone();
        let url = s.url("/engine/v1/context");
        async move {
            let r = c.post(url).json(&body).send().await.unwrap();
            (r.status().as_u16(), r.json::<Value>().await.unwrap())
        }
    };
    let status = || async { c.get(s.url("/engine/v1/status")).send().await.unwrap().json::<Value>().await.unwrap() };

    // a conversation in live
    let tok = micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
    let p1 =
        tok.encode("<|im_start|>user\nFAKE_REPLY<<a</think>b>><|im_end|>\n<|im_start|>assistant\n<think>").unwrap();
    let lines = engine_gen(&s, &p1).await;
    let gen1: Vec<u32> =
        lines.iter().filter(|l| l["event"] == "token").map(|l| l["id"].as_u64().unwrap() as u32).collect();
    let live = p1.len() + gen1.len() - 1;
    assert_eq!(status().await["live_tokens"], live);

    // invalid sizes: 400
    for body in
        [json!({}), json!({"max_context": 0}), json!({"max_context": 2_000_000}), json!({"max_context": live - 1})]
    {
        let (code, v) = ctx(body.clone()).await;
        assert_eq!((code, v["error"]["type"].as_str()), (400, Some("invalid_request_error")), "{body}: {v}");
    }
    // too large for the (fake) GPU memory: 409 memory, with the figures and the largest size that fits
    let (code, v) = ctx(json!({"max_context": 1 << 20})).await;
    assert_eq!((code, v["error"]["type"].as_str()), (409, Some("memory")), "{v}");
    let e = &v["error"];
    assert!(e["needed_bytes"].as_u64().unwrap() > e["available_bytes"].as_u64().unwrap(), "{v}");
    assert_eq!(e["available_bytes"], 22_500_000_000u64 + micrinf_server::memory::CUDA_PREFILL);
    let fits = e["max_context_fits"].as_u64().unwrap();
    assert!((65536..131072).contains(&fits), "{v}");
    assert_eq!(status().await["max_context"], 16384, "unchanged");

    // the plan: the same figures
    let p: Value = c.get(s.url("/engine/v1/context/plan?n=100000")).send().await.unwrap().json().await.unwrap();
    assert_eq!((p["max_context"].as_u64(), p["max_context_fits"].as_u64()), (Some(16384), Some(fits)), "{p}");
    assert_eq!(
        (p["kv_cache"].as_str(), p["mtp"].as_bool(), p["block"].as_u64()),
        (Some("int8"), Some(true), Some(2048))
    );
    let cands = p["candidates"].as_array().unwrap();
    let sizes: Vec<u64> = cands.iter().map(|c| c["max_context"].as_u64().unwrap()).collect();
    assert_eq!(sizes, vec![65536, 131072, 262144, 524288, 1048576, 100352]);
    // in the fake 22.5 GB: 64K and the custom 100352 fit (since the raw indexer keys are rings), 128K+ do not
    assert_eq!(cands[0]["fits"], true, "{p}");
    assert!(cands[1..5].iter().all(|c| c["fits"] == false), "{p}");
    assert_eq!(cands[5]["fits"], true, "{p}");
    assert!(cands.iter().all(|c| c["extra_bytes"].as_i64().unwrap() > 0), "{p}");
    assert!(cands[0]["total_bytes"].as_u64().unwrap() > cands[0]["gpu_bytes"].as_u64().unwrap());
    assert_eq!(c.get(s.url("/engine/v1/context/plan?n=abc")).send().await.unwrap().status(), 400);

    // grow (rounded up to a multiple of 2048): 200, live kept
    let (code, v) = ctx(json!({"max_context": 40000})).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!((v["max_context"].as_u64(), v["previous"].as_u64()), (Some(40960), Some(16384)));
    assert_eq!(v["kept_tokens"], live);
    assert!(v["seconds"].as_f64().unwrap() >= 0.0);
    let st = status().await;
    assert_eq!((st["max_context"].as_u64(), st["live_tokens"].as_u64()), (Some(40960), Some(live as u64)));
    let f: Value = serde_json::from_str(&std::fs::read_to_string(s.state_dir.join("server.json")).unwrap()).unwrap();
    assert_eq!(f["max_context"], 40960);
    let r = s.runner_log().into_iter().rfind(|c| c["cmd"] == "resize").unwrap();
    assert_eq!((r["capacity"].as_u64(), r["live"].as_u64()), (Some(40960), Some(live as u64)));

    // the conversation continues from live: only the new message is prefilled
    let mut p2 = p1.clone();
    p2.extend_from_slice(&gen1[..gen1.len() - 1]);
    let user2 = tok
        .encode("<|im_end|>\n<|im_start|>user\nFAKE_REPLY<<c</think>d>><|im_end|>\n<|im_start|>assistant\n<think>")
        .unwrap();
    p2.extend_from_slice(&user2);
    let lines = engine_gen(&s, &p2).await;
    assert_eq!(lines[1], json!({"event": "started", "reused": live, "base": "live"}));
    let g = s.last_gen();
    assert_eq!((g["from"].as_str(), g["n_ids"].as_u64()), (Some("live"), Some(user2.len() as u64)), "{g}");
    // requests are checked against the new size: 20000 tokens fit now (not at 16384)
    let long = vec![p1[0]; 20000];
    let req = json!({"ids": long, "max_new": 1, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}});
    let r = c.post(s.url("/engine/v1/generate")).json(&req).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.text().await.unwrap().contains("\"end\""));
    assert_eq!(status().await["live_tokens"], 20000);

    // shrink: not below the live length, down to it is fine
    let (code, v) = ctx(json!({"max_context": 19999})).await;
    assert_eq!((code, v["error"]["type"].as_str()), (400, Some("invalid_request_error")), "below live: {v}");
    let (code, v) = ctx(json!({"max_context": 20000})).await;
    assert_eq!((code, v["max_context"].as_u64(), v["kept_tokens"].as_u64()), (200, Some(20480), Some(20000)), "{v}");

    // busy while a generation runs: 409 busy
    let ids = tok
        .encode(&format!(
            "<|im_start|>user\nFAKE_REPLY<<{}>><|im_end|>\n<|im_start|>assistant\n<think>",
            "w ".repeat(300)
        ))
        .unwrap();
    let req = json!({"ids": ids, "max_new": 1000, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}});
    let mut r = c.post(s.url("/engine/v1/generate")).json(&req).send().await.unwrap();
    let mut buf = String::new();
    while !buf.contains("\"token\"") {
        buf.push_str(std::str::from_utf8(&r.chunk().await.unwrap().unwrap()).unwrap());
    }
    let (code, v) = ctx(json!({"max_context": 32768})).await;
    assert_eq!((code, v["error"]["type"].as_str()), (409, Some("busy")), "{v}");
    drop(r);
}
