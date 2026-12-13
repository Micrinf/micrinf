//! End-to-end tests: the real server binary with the in-process fake model (no weights are loaded).
mod common;

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

struct Server {
    child: Child,
    base: String,
    log_path: PathBuf,
    state_dir: PathBuf,
    stderr: Arc<Mutex<Vec<String>>>,
}

impl Server {
    fn start(name: &str, extra: &[&str], env: &[(&str, &str)]) -> Server {
        let log_path = std::env::temp_dir().join(format!("micrinf-fake-{}-{name}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&log_path);
        let state_dir = std::env::temp_dir().join(format!("micrinf-state-{}-{name}", std::process::id()));
        let model = common::model_dir();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_micrinf-server"));
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--fake",
            "--port",
            "0",
            "--state-dir",
            state_dir.to_str().unwrap(),
        ])
        .args(extra);
        if !extra.contains(&"--default-effort") {
            // most tests exercise the thinking path (the server's default is off)
            cmd.args(["--default-effort", "high"]);
        }
        cmd.env("MICRINF_FAKE_LOG", &log_path).stdout(Stdio::null()).stderr(Stdio::piped());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let base = loop {
            let line = lines.next().expect("server exited before listening").unwrap();
            if let Some(a) = line.strip_prefix("listening on ") {
                break a.trim().to_string();
            }
        };
        let stderr = Arc::new(Mutex::new(vec![]));
        let s2 = stderr.clone();
        std::thread::spawn(move || {
            for l in lines.map_while(Result::ok) {
                s2.lock().unwrap().push(l);
            }
        });
        Server { child, base, log_path, state_dir, stderr }
    }

    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.base)
    }

    /// Commands the fake model received (without its `end` records).
    fn runner_log(&self) -> Vec<Value> {
        self.full_log().into_iter().filter(|c| c["cmd"] != "end" && c["cmd"] != "select").collect()
    }

    fn full_log(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.log_path)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// End reasons of the generations, in order.
    fn ends(&self) -> Vec<String> {
        self.full_log()
            .into_iter()
            .filter(|c| c["cmd"] == "end")
            .map(|c| c["reason"].as_str().unwrap().to_string())
            .collect()
    }

    fn last_gen(&self) -> Value {
        self.runner_log().into_iter().rfind(|c| c["cmd"] == "gen").unwrap()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.log_path);
        let _ = std::fs::remove_dir_all(&self.state_dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::new()
}

/// Parse an SSE body into (event, data) pairs.
fn parse_sse(body: &str) -> Vec<(String, Value)> {
    let mut out = vec![];
    for chunk in body.split("\n\n").filter(|c| !c.trim().is_empty()) {
        let mut ev = String::new();
        let mut data = String::new();
        for line in chunk.lines() {
            if let Some(e) = line.strip_prefix("event:") {
                ev = e.trim().to_string();
            } else if let Some(d) = line.strip_prefix("data:") {
                data.push_str(d.trim_start());
            }
        }
        out.push((ev, serde_json::from_str(&data).unwrap_or(Value::Null)));
    }
    out
}

/// Validate Anthropic event order and assemble the message. Returns (message, number of pings).
fn assemble(events: &[(String, Value)]) -> (Value, usize) {
    let pings = events.iter().filter(|(e, _)| e == "ping").count();
    let evs: Vec<&(String, Value)> = events.iter().filter(|(e, _)| e != "ping").collect();
    for (e, d) in &evs {
        assert_eq!(d["type"].as_str().unwrap(), e.as_str(), "event name matches data.type");
    }
    assert_eq!(evs[0].0, "message_start", "first event");
    let mut msg = evs[0].1["message"].clone();
    assert_eq!(msg["content"], json!([]));
    let mut content: Vec<Value> = vec![];
    let mut i = 1;
    let mut partial_json = String::new();
    while evs[i].0 == "content_block_start" {
        let index = evs[i].1["index"].as_u64().unwrap() as usize;
        assert_eq!(index, content.len(), "block indices are consecutive");
        let mut block = evs[i].1["content_block"].clone();
        i += 1;
        partial_json.clear();
        while evs[i].0 == "content_block_delta" {
            assert_eq!(evs[i].1["index"].as_u64().unwrap() as usize, index);
            let d = &evs[i].1["delta"];
            match d["type"].as_str().unwrap() {
                "thinking_delta" => {
                    assert_eq!(block["type"], "thinking");
                    block["thinking"] =
                        json!(block["thinking"].as_str().unwrap().to_string() + d["thinking"].as_str().unwrap());
                }
                "signature_delta" => block["signature"] = d["signature"].clone(),
                "text_delta" => {
                    assert_eq!(block["type"], "text");
                    block["text"] = json!(block["text"].as_str().unwrap().to_string() + d["text"].as_str().unwrap());
                }
                "input_json_delta" => partial_json.push_str(d["partial_json"].as_str().unwrap()),
                other => panic!("unexpected delta {other}"),
            }
            i += 1;
        }
        assert_eq!(evs[i].0, "content_block_stop");
        assert_eq!(evs[i].1["index"].as_u64().unwrap() as usize, index);
        if block["type"] == "tool_use" {
            block["input"] = serde_json::from_str(&partial_json).unwrap();
        }
        if block["type"] == "thinking" {
            assert!(!block["signature"].as_str().unwrap().is_empty(), "thinking block has a signature");
        }
        content.push(block);
        i += 1;
    }
    assert_eq!(evs[i].0, "message_delta", "after blocks");
    msg["stop_reason"] = evs[i].1["delta"]["stop_reason"].clone();
    msg["stop_sequence"] = evs[i].1["delta"]["stop_sequence"].clone();
    for (k, v) in evs[i].1["usage"].as_object().unwrap() {
        msg["usage"][k] = v.clone();
    }
    assert_eq!(evs[i + 1].0, "message_stop");
    assert_eq!(evs.len(), i + 2, "nothing after message_stop");
    msg["content"] = Value::Array(content);
    (msg, pings)
}

async fn stream(s: &Server, body: &Value) -> (Value, usize, Vec<(String, Value)>) {
    let r = client().post(s.url("/v1/messages?beta=true")).json(body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let text = r.text().await.unwrap();
    let events = parse_sse(&text);
    let (msg, pings) = assemble(&events);
    (msg, pings, events)
}

async fn count(s: &Server, body: &Value) -> usize {
    let r = client().post(s.url("/v1/messages/count_tokens?beta=true")).json(body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.json::<Value>().await.unwrap()["input_tokens"].as_u64().unwrap() as usize
}

fn bash_tool() -> Value {
    json!({"name": "Bash", "description": "Run a shell command", "strict": true, "defer_loading": false,
           "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
                            "required": ["command"], "additionalProperties": false}})
}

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
    let lines = s.stderr.lock().unwrap().clone();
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
    let lines = s.stderr.lock().unwrap().clone();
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
    for _ in 0..100 {
        if !s.ends().is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(s.ends()[0], "cancelled");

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
    let lines = s.stderr.lock().unwrap().clone();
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
    let t0 = std::time::Instant::now();
    let m: Value = client().post(s.url("/v1/messages")).json(&body2).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["content"][1]["text"], "Hello! How can I help?");
    let log = s.runner_log();
    assert_eq!(log.iter().filter(|c| c["cmd"] == "gen").count(), 2);
    assert_eq!(s.ends(), vec!["cancelled", "eos"]);
    // ~30 tokens * 20 ms remained of the first reply: it did not run to the end
    assert!(
        t0.elapsed().as_secs_f64() < 1.5 * (if std::env::var_os("CI").is_some() { 10.0 } else { 1.0 }),
        "{:?}",
        t0.elapsed()
    ); // shared CI runners are slow
}

// ---- OpenAI chat completions -------------------------------------------------------------------------------

/// `data:` payloads of an OpenAI SSE body (comments skipped); the last one must be `[DONE]`.
fn sse_data(body: &str) -> Vec<String> {
    let mut out = vec![];
    for chunk in body.split("\n\n").filter(|c| !c.trim().is_empty()) {
        let data: Vec<&str> = chunk.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim_start).collect();
        if !data.is_empty() {
            out.push(data.join("\n"));
        }
    }
    out
}

/// Assemble streamed chunks into (content, reasoning, tool_calls, finish_reason, usage chunk).
fn assemble_openai(datas: &[String]) -> (String, String, Vec<Value>, String, Option<Value>) {
    assert_eq!(datas.last().map(String::as_str), Some("[DONE]"), "ends with [DONE]");
    let chunks: Vec<Value> = datas[..datas.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    let id = chunks[0]["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("chatcmpl-"));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant", "first chunk carries the role");
    let (mut content, mut reasoning, mut calls, mut finish, mut usage) =
        (String::new(), String::new(), vec![], String::new(), None);
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["id"], id.as_str(), "one id per stream");
        let choices = c["choices"].as_array().unwrap();
        if choices.is_empty() {
            usage = Some(c["usage"].clone());
            continue;
        }
        assert!(finish.is_empty(), "nothing after finish_reason but the usage chunk");
        let d = &choices[0]["delta"];
        if let Some(t) = d["content"].as_str() {
            content.push_str(t);
        }
        if let Some(t) = d["reasoning_content"].as_str() {
            reasoning.push_str(t);
        }
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            assert_eq!(tc["index"].as_u64().unwrap() as usize, calls.len());
            calls.push(tc.clone());
        }
        if let Some(f) = choices[0]["finish_reason"].as_str() {
            finish = f.to_string();
        }
    }
    (content, reasoning, calls, finish, usage)
}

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

#[tokio::test]
async fn text_completions_fim_and_embeddings() {
    let s = Server::start("completions", &[], &[]);
    let c = client();
    let tok = micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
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

fn ids_of(gen: &Value) -> Vec<u32> {
    gen["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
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

/// A generation that fails (here: the fake's injected "Insufficient Memory" error, or a panic) ends the response
/// with an error and leaves the queue free for the next request.
#[tokio::test]
async fn generation_failure_ends_stream_and_frees_the_queue() {
    let s = Server::start("failure", &[], &[]);
    let c = client();
    let status = || async { c.get(s.url("/engine/v1/status")).send().await.unwrap().json::<Value>().await.unwrap() };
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
    let st = status().await;
    assert_eq!((st["busy"].as_bool(), st["queued"].as_u64()), (Some(false), Some(0)), "{st}");
    // the next request is served normally
    let body = json!({"messages": [{"role": "user", "content": "hi"}]});
    let m: Value = c.post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap().json().await.unwrap();
    assert_eq!(m["choices"][0]["message"]["content"], "Hello! How can I help?");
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
    let lines = s.stderr.lock().unwrap().clone();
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

/// A sampled reply is often not the canonical tokenization of its text (the fake: `~|~` splits it). When a client sends
/// it back as text, the prompt's tokens differ from live's; the text match continues from live anyway: after a full
/// reply, over a cancelled partial answer, and with the reasoning re-inserted by the server.
#[tokio::test]
async fn text_match_reuses_non_canonical_replies() {
    let tok = micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    assert_ne!(enc("The answer is wonderful"), [enc("The answer is wonder"), enc("ful")].concat());
    let s = Server::start("textmatch", &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10")]);
    let c = client();
    let chat = |msgs: &Value, effort: &str| {
        let r =
            c.post(s.url("/v1/chat/completions")).json(&json!({"messages": msgs, "reasoning_effort": effort})).send();
        async move { r.await.unwrap().json::<Value>().await.unwrap() }
    };
    let text_matches = || {
        s.stderr
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.contains("prefix: reused") && l.contains("(live, text match)"))
            .count()
    };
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
    assert_eq!(s.ends()[3], "cancelled");
    let g = s.last_gen();
    let first = &s.runner_log().into_iter().filter(|c| c["cmd"] == "gen").collect::<Vec<_>>()[3];
    assert!(g["live_before"].as_u64().unwrap() > first["n_ids"].as_u64().unwrap(), "{g}");
    let live = g["live_before"].as_u64().unwrap() as usize;
    continues_live(&m, live, 3);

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
    continues_live(&m, live, 4);

    // the status reports the last generation and the thermal state (Linux: no thermal state, "unknown")
    let st: Value = c.get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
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
    let lines = s.stderr.lock().unwrap().clone();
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
    assert_eq!(s.ends(), ["cancelled"]);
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
    let cut = answer.rfind(' ').unwrap();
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
    let text_matches = |s: &Server| {
        s.stderr.lock().unwrap().iter().filter(|l| l.contains("prefix: reused") && l.contains("text match)")).count()
    };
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
    let tok = std::sync::Arc::new(micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap());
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
    assert!(!s.stderr.lock().unwrap().iter().any(|l| l.contains("marked unknown")));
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
    let repeated = format!("FAKE_REPLY<<{}>>", vec![line; 5].join(" "));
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
