//! End-to-end tests: the real server binary with the in-process fake model (no weights are loaded).
#[path = "../common/mod.rs"]
mod common;

mod api;
mod engine;
mod reuse;
mod thinking;

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
        let s = Server { child, base, log_path, state_dir, stderr };
        // (after `s` exists: a panic here stops the server)
        common::wait_ready(&s.base, common::api_key(extra));
        s
    }

    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.base)
    }

    /// Commands the fake model received (without its `end` records).
    /// The server's log so far. A thread of this program collects it, so a line the server wrote before it answered
    /// may arrive a moment after the answer: this waits until no line has come for 50 ms.
    fn log_lines(&self) -> Vec<String> {
        let (mut n, mut since) = (self.stderr.lock().unwrap().len(), Instant::now());
        while since.elapsed() < Duration::from_millis(50) {
            std::thread::sleep(Duration::from_millis(5));
            let now = self.stderr.lock().unwrap().len();
            if now != n {
                (n, since) = (now, Instant::now());
            }
        }
        self.stderr.lock().unwrap().clone()
    }

    /// The status once no request runs. An answer goes out just before the server counts the request as done, so
    /// right after one it may still say `busy` (at most 5 s here; the caller checks the result).
    async fn idle_status(&self) -> Value {
        let start = Instant::now();
        loop {
            let st: Value = client().get(self.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
            if st["busy"] == false || start.elapsed() > Duration::from_secs(5) {
                return st;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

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

    /// The end reasons once at least `n` generations have ended (the server writes them just after it answers).
    fn wait_ends(&self, n: usize) -> Vec<String> {
        let t0 = Instant::now();
        loop {
            let e = self.ends();
            if e.len() >= n {
                return e;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "fewer than {n} generations ended: {e:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Waits for the process to exit (after a shutdown request) and returns its status.
    fn wait_exit(&mut self) -> std::process::ExitStatus {
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                return st;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "server did not exit");
            std::thread::sleep(Duration::from_millis(20));
        }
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

fn ids_of(gen: &Value) -> Vec<u32> {
    gen["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}
