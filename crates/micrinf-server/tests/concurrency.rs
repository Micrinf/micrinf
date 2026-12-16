//! Several requests at once (`--max-concurrency`): interleaving, priorities, cancel while interleaved, the KV
//! budget. The real server binary with the fake model (MICRINF_FAKE_* settings).
mod common;

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct Server {
    child: Child,
    base: String,
    log_path: PathBuf,
    state_dir: PathBuf,
}

impl Server {
    fn start(name: &str, extra: &[&str], env: &[(&str, &str)]) -> Server {
        let log_path = std::env::temp_dir().join(format!("micrinf-conc-{}-{name}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&log_path);
        let state_dir = std::env::temp_dir().join(format!("micrinf-conc-state-{}-{name}", std::process::id()));
        let model = common::model_dir();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_micrinf-server"));
        cmd.args(["--model", model.to_str().unwrap(), "--fake", "--port", "0", "--state-dir"])
            .arg(&state_dir)
            .args(extra)
            .env("MICRINF_FAKE_LOG", &log_path)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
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
        std::thread::spawn(move || for _ in lines.map_while(Result::ok) {});
        Server { child, base, log_path, state_dir }
    }

    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.base)
    }

    fn log(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.log_path)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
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

fn slow(f: f64) -> f64 {
    if std::env::var_os("CI").is_some() {
        f * 10.0
    } else {
        f
    }
}

fn tok() -> micrinf_server::tokenizer::Tok {
    micrinf_server::tokenizer::Tok::load(&common::tokenizer_json()).unwrap()
}

/// Prompt ids whose fake reply is `reply` (+ EOS); `pad` filler words in the prompt make it longer.
fn ids_for(reply: &str, pad: usize) -> Vec<u32> {
    ids_with(reply, pad, "pad")
}

/// As [`ids_for`] with another filler word (prompts that share no prefix).
fn ids_with(reply: &str, pad: usize, word: &str) -> Vec<u32> {
    tok()
        .encode(&format!(
            "<|im_start|>user\n{}FAKE_REPLY<<{reply}>><|im_end|>\n<|im_start|>assistant\n<think>",
            format!("{word} ").repeat(pad)
        ))
        .unwrap()
}

/// What one /engine/v1/generate call saw.
#[derive(Debug, Default)]
struct Run {
    job: Option<u64>,
    /// arrival time of each token (from the start of the test)
    tokens: Vec<(u32, f64)>,
    end: Value,
}

/// Streams a /engine/v1/generate call; `cancel_after`: cancel it after this many tokens.
async fn generate(
    s: &Server,
    ids: Vec<u32>,
    max_new: u32,
    prio: Option<&str>,
    cancel_after: Option<usize>,
    t0: Instant,
) -> Run {
    let c = reqwest::Client::new();
    let req = json!({"ids": ids, "max_new": max_new, "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}});
    let mut rb = c.post(s.url("/engine/v1/generate")).json(&req);
    if let Some(p) = prio {
        rb = rb.header("x-micrinf-priority", p);
    }
    let mut r = rb.send().await.unwrap();
    let mut out = Run::default();
    let mut buf = String::new();
    while let Some(chunk) = r.chunk().await.unwrap() {
        buf.push_str(std::str::from_utf8(&chunk).unwrap());
        while let Some(i) = buf.find('\n') {
            let line: Value = serde_json::from_str(&buf[..i]).unwrap();
            buf.drain(..=i);
            match line["event"].as_str().unwrap() {
                "queued" => out.job = line["job"].as_u64(),
                "token" => {
                    out.tokens.push((line["id"].as_u64().unwrap() as u32, t0.elapsed().as_secs_f64()));
                    if cancel_after == Some(out.tokens.len()) {
                        let v: Value = c
                            .post(s.url("/engine/v1/cancel"))
                            .json(&json!({"job": out.job}))
                            .send()
                            .await
                            .unwrap()
                            .json()
                            .await
                            .unwrap();
                        assert_eq!(v["cancelled"], true);
                    }
                }
                "end" => out.end = line,
                _ => {}
            }
        }
    }
    out
}

fn text(r: &Run) -> String {
    tok().decode(&r.tokens.iter().map(|t| t.0).collect::<Vec<_>>())
}

/// Two long replies at --max-concurrency 2 progress together (tokens interleaved, both correct); at 1 the second
/// waits for the first.
#[tokio::test]
async fn two_requests_interleave() {
    let s = Server::start("interleave", &["--max-concurrency", "2"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]);
    let t0 = Instant::now();
    let (ra, rb) = (format!("a</think>{}", "x ".repeat(60)), format!("b</think>{}", "y ".repeat(60)));
    let (a, b) = tokio::join!(generate(&s, ids_for(&ra, 0), 500, None, None, t0), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        generate(&s, ids_for(&rb, 3), 500, None, None, t0).await
    });
    assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
    assert_eq!(b.end["reason"], "eos", "{:?}", b.end);
    assert_eq!(text(&a), format!("{ra}<|im_end|>"));
    assert_eq!(text(&b), format!("{rb}<|im_end|>"));
    // b's first token came long before a's last one: they were interleaved
    let (a_last, b_first) = (a.tokens.last().unwrap().1, b.tokens[0].1);
    assert!(b_first < a_last - 1.0, "b first token {b_first:.2}s, a last {a_last:.2}s");
    // the fake saw both sequences
    let seqs: Vec<u64> = s.log().iter().filter(|c| c["cmd"] == "gen").map(|c| c["seq"].as_u64().unwrap()).collect();
    assert_eq!(seqs.len(), 2);
    assert_ne!(seqs[0], seqs[1]);
    // status: per-sequence entries
    let st: Value = reqwest::get(s.url("/engine/v1/status")).await.unwrap().json().await.unwrap();
    assert_eq!(st["sequences"].as_array().unwrap().len(), 2, "{st}");

    // the same at concurrency 1: the second starts after the first ended
    let s1 = Server::start("serial", &["--max-concurrency", "1"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]);
    let t0 = Instant::now();
    let (a, b) = tokio::join!(generate(&s1, ids_for(&ra, 0), 500, None, None, t0), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        generate(&s1, ids_for(&rb, 3), 500, None, None, t0).await
    });
    assert!(b.tokens[0].1 >= a.tokens.last().unwrap().1);
    assert_eq!(text(&b), format!("{rb}<|im_end|>"));
}

/// Queued jobs start by priority (interactive before side), and a running interactive job gets most of the time.
#[tokio::test]
async fn priorities_order_the_queue_and_share_the_time() {
    let s = Server::start("prio", &["--max-concurrency", "1"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]);
    let t0 = Instant::now();
    let long = format!("m</think>{}", "z ".repeat(40));
    let (_m, side, inter) = tokio::join!(
        generate(&s, ids_for(&long, 0), 500, Some("main"), None, t0),
        async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            generate(&s, ids_for("side</think>s", 1), 50, Some("side"), None, t0).await
        },
        async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            generate(&s, ids_for("inter</think>i", 2), 50, Some("interactive"), None, t0).await
        }
    );
    assert!(inter.tokens[0].1 < side.tokens[0].1, "interactive {:?} side {:?}", inter.tokens[0], side.tokens[0]);

    // two at once, both answering: the priority no longer counts once a job decodes, they share the time equally
    // (time slicing: without merged passes, where every decoding job gets one token per pass)
    let s2 = Server::start(
        "share",
        &["--max-concurrency", "2"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "15"), ("MICRINF_MERGED", "0")],
    );
    let t0 = Instant::now();
    let (side, inter) = tokio::join!(
        generate(&s2, ids_for(&format!("s</think>{}", "q ".repeat(200)), 1), 1000, Some("side"), None, t0),
        async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            generate(&s2, ids_for(&format!("i</think>{}", "r ".repeat(60)), 2), 1000, Some("interactive"), None, t0)
                .await
        }
    );
    let (i0, i1) = (inter.tokens[0].1, inter.tokens.last().unwrap().1);
    let side_during = side.tokens.iter().filter(|t| t.1 >= i0 && t.1 <= i1).count();
    let n = inter.tokens.len();
    assert!(
        side_during * 2 >= n && side_during <= n * 2,
        "side got {side_during} tokens while interactive got {n} (equal shares expected)"
    );
    assert_eq!(side.end["reason"], "eos");
    assert_eq!(inter.end["reason"], "eos");
}

/// The v0.2.0 starvation case: the app's chat (interactive) writes a long answer when Zed sends a 16K-token prompt
/// (main). The prompt is read at about half its speed alone (it used to get 2/10 of the GPU: 94 tok/s instead of
/// ~600 on the real model), and the answer keeps coming meanwhile.
#[tokio::test]
async fn long_prompt_keeps_half_speed_beside_an_answer() {
    // a 2048-row chunk takes 200 ms (16K tokens alone: 8 chunks, 1.6 s), a token 10 ms
    let s = Server::start(
        "starve",
        &["--max-concurrency", "2", "--max-context", "65536"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10"), ("MICRINF_FAKE_CHUNK_DELAY_MS", "200")],
    );
    let t0 = Instant::now();
    let answer = format!("a</think>{}", "x ".repeat(600));
    let prompt = ids_for("z</think>read it", 16000);
    assert!(prompt.len() > 15_000, "{}", prompt.len());
    let alone = 0.2 * prompt.len().div_ceil(2048) as f64;
    let sent = 1.0;
    let (chat, zed) = tokio::join!(generate(&s, ids_for(&answer, 0), 2000, Some("interactive"), None, t0), async {
        tokio::time::sleep(Duration::from_secs_f64(sent)).await;
        generate(&s, prompt, 20, Some("main"), None, t0).await
    });
    assert_eq!(chat.end["reason"], "eos", "{:?}", chat.end);
    assert_eq!(zed.end["reason"], "eos", "{:?}", zed.end);
    assert_eq!(text(&chat), format!("{answer}<|im_end|>"));
    // the prompt: about half speed (50 % of the time; 20 % would take 5x as long as alone)
    let ttft = zed.tokens[0].1 - sent;
    assert!(ttft < slow(alone * 3.0), "16K prompt read in {ttft:.2} s beside the answer, {alone:.2} s alone");
    // the answer kept coming while the prompt was read, at a fair share (a token every 10 ms alone)
    let during = chat.tokens.iter().filter(|t| t.1 > sent && t.1 < zed.tokens[0].1).count();
    eprintln!(
        "16K prompt beside an answer: read in {ttft:.2} s ({alone:.2} s alone), {during} answer tokens meanwhile"
    );
    // (a token every 10 ms alone; slower runners: the same allowance as the time bounds)
    assert!(during as f64 > ttft / slow(0.010) * 0.3, "{during} answer tokens in the {ttft:.2} s of the prompt");
    // a new interactive request still goes first: its first token comes within about one chunk while a long prompt
    // is read
    let t1 = Instant::now();
    let other = ids_with("y</think>read again", 16000, "fill");
    let (zed2, chat2) = tokio::join!(generate(&s, other, 20, Some("main"), None, t1), async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        generate(&s, ids_with("q</think>quick", 2, "hey"), 20, Some("interactive"), None, t1).await
    });
    assert_eq!(zed2.end["reason"], "eos", "{:?}", zed2.end);
    let first = chat2.tokens[0].1 - 0.5;
    assert!(first < slow(0.8), "interactive first token after {first:.2} s during a long prompt");
    assert!(chat2.tokens[0].1 < zed2.tokens[0].1);
}

/// `/engine/v1/shutdown` while a request runs: the server exits soon after the request is cancelled (the persistent
/// cache's save used to wait for another message, then its 30 s timeout).
#[tokio::test]
async fn shutdown_while_busy_exits_promptly() {
    let mut s = Server::start("shutdown", &["--max-concurrency", "2"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "20")]);
    let t0 = Instant::now();
    let reply = format!("a</think>{}", "x ".repeat(500));
    let (a, _) = tokio::join!(generate(&s, ids_for(&reply, 0), 1000, None, None, t0), async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        reqwest::Client::new().post(s.url("/engine/v1/shutdown")).send().await.unwrap();
    });
    assert_eq!(a.end["reason"], "cancelled", "{:?}", a.end);
    let asked = Instant::now();
    let st = loop {
        if let Some(st) = s.child.try_wait().unwrap() {
            break st;
        }
        assert!(asked.elapsed().as_secs_f64() < slow(8.0), "the server did not exit after the shutdown");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(st.success(), "{st:?}");
}

/// The SSD tier (`--kv-tier ssd`; the fake's MICRINF_FAKE_LONG_TOKENS): requests run side by side as usual; one that
/// does not fit the KV pool waits for the running ones, then runs alone (the status says so), and a request that
/// comes meanwhile waits for it. The next conversation releases the idle long one.
#[tokio::test]
async fn beyond_ram_request_runs_alone() {
    let s = Server::start(
        "long",
        &["--max-concurrency", "3", "--max-context", "65536"],
        &[
            ("MICRINF_FAKE_TOKEN_DELAY_MS", "20"),
            ("MICRINF_FAKE_CHUNK_DELAY_MS", "100"),
            ("MICRINF_FAKE_KV_TOKENS", "4000"),
            ("MICRINF_FAKE_LONG_TOKENS", "60000"),
        ],
    );
    let t0 = Instant::now();
    // normal concurrency with the tier on
    let (ra, rb) = (format!("a</think>{}", "x ".repeat(100)), format!("b</think>{}", "y ".repeat(40)));
    let (a, b) = tokio::join!(generate(&s, ids_for(&ra, 0), 500, Some("main"), None, t0), async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        generate(&s, ids_for(&rb, 3), 500, Some("main"), None, t0).await
    });
    assert_eq!(text(&a), format!("{ra}<|im_end|>"));
    assert_eq!(text(&b), format!("{rb}<|im_end|>"));
    assert!(b.tokens[0].1 < a.tokens.last().unwrap().1 - 0.5, "not side by side");

    // a running (a), a long one (l: 5000 tokens > the 4000-token pool) and one more (c) after it
    let t0 = Instant::now();
    let rl = "l</think>long done";
    let states = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let (st2, url) = (states.clone(), s.url("/engine/v1/status"));
    // polls until aborted below (a fixed number of polls ran out before "running" on a slow CI runner)
    let watch = tokio::spawn(async move {
        loop {
            let v: Value = reqwest::get(&url).await.unwrap().json().await.unwrap();
            if let Some(o) = v["one_at_a_time"]["state"].as_str() {
                assert!(v["one_at_a_time"]["note"].as_str().unwrap().contains("one at a time"), "{v}");
                let mut g = st2.lock().unwrap();
                if g.last().map(String::as_str) != Some(o) {
                    g.push(o.to_string());
                }
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    });
    let (a, l, c) = tokio::join!(
        generate(&s, ids_for(&ra, 10), 500, Some("main"), None, t0),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            generate(&s, ids_for(rl, 5000), 50, Some("main"), None, t0).await
        },
        async {
            // sent once the long request is known to wait (a fixed delay raced the long request's admission on a
            // slow CI runner)
            let t = Instant::now();
            while !states.lock().unwrap().iter().any(|x| x == "waiting") && t.elapsed() < Duration::from_secs(60) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            generate(&s, ids_for("c</think>after", 12), 50, Some("main"), None, t0).await
        }
    );
    watch.abort();
    for (r, want) in [(&a, ra.as_str()), (&l, rl), (&c, "c</think>after")] {
        assert_eq!(r.end["reason"], "eos", "{:?}", r.end);
        assert_eq!(text(r), format!("{want}<|im_end|>"));
    }
    // l waited for a; c (queued after l) waited for l
    assert!(l.tokens[0].1 >= a.tokens.last().unwrap().1, "the long request did not wait");
    assert!(c.tokens[0].1 >= l.tokens.last().unwrap().1, "a request ran beside the long one");
    let seen = states.lock().unwrap().clone();
    assert!(seen.contains(&"waiting".to_string()) && seen.contains(&"running".to_string()), "{seen:?}");
    let log = s.log();
    let on: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "long_on").collect();
    assert_eq!(on.len(), 1, "{log:?}");
    // c's conversation needed the sequences: the idle long one was released
    assert!(log.iter().any(|x| x["cmd"] == "long_off" && x["seq"] == on[0]["seq"]), "{log:?}");
    let st: Value = reqwest::get(s.url("/engine/v1/status")).await.unwrap().json().await.unwrap();
    assert!(st["one_at_a_time"].is_null(), "{st}");
}

/// Cancelling one of two interleaved jobs stops it; the other finishes intact, and the next request reuses its
/// conversation.
#[tokio::test]
async fn cancel_during_interleave() {
    let s = Server::start("cancel", &["--max-concurrency", "2"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]);
    let t0 = Instant::now();
    let rb = format!("b</think>{}", "y ".repeat(50));
    let (a, b) = tokio::join!(
        generate(&s, ids_for(&format!("a</think>{}", "x ".repeat(200)), 0), 1000, None, Some(10), t0),
        async {
            tokio::time::sleep(Duration::from_millis(30)).await;
            generate(&s, ids_for(&rb, 3), 1000, None, None, t0).await
        }
    );
    assert_eq!(a.end["reason"], "cancelled", "{:?}", a.end);
    assert!(a.tokens.len() < 40, "{} tokens after the cancel", a.tokens.len());
    assert_eq!(b.end["reason"], "eos");
    assert_eq!(text(&b), format!("{rb}<|im_end|>"));
    let st: Value = reqwest::get(s.url("/engine/v1/status")).await.unwrap().json().await.unwrap();
    assert_eq!(st["busy"], false, "{st}");
    // b's conversation continues on its sequence: only the new tokens are sent
    let mut ids = ids_for(&rb, 3);
    ids.extend(b.tokens.iter().map(|t| t.0).take(b.tokens.len() - 1));
    ids.extend(
        tok()
            .encode("<|im_end|>\n<|im_start|>user\nFAKE_REPLY<<c</think>d>><|im_end|>\n<|im_start|>assistant\n<think>")
            .unwrap(),
    );
    let c = generate(&s, ids, 50, None, None, t0).await;
    assert_eq!(text(&c), "c</think>d<|im_end|>");
    let last = s.log().into_iter().rfind(|c| c["cmd"] == "gen").unwrap();
    assert!(last["n_ids"].as_u64().unwrap() < 30, "{last}");
}

/// With a KV pool too small for two prompts, the second request waits until the first ends (its KV is then
/// released), and both are served.
#[tokio::test]
async fn memory_budget_queues_then_releases() {
    let s = Server::start(
        "budget",
        &["--max-concurrency", "2"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "5"), ("MICRINF_FAKE_KV_TOKENS", "1600")],
    );
    let t0 = Instant::now();
    let (a, b) = tokio::join!(generate(&s, ids_for("a</think>long answer here", 600), 100, None, None, t0), async {
        tokio::time::sleep(Duration::from_millis(30)).await;
        generate(&s, ids_for("b</think>other answer", 601), 100, None, None, t0).await
    });
    assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
    assert_eq!(b.end["reason"], "eos", "{:?}", b.end);
    // b started only after a ended, and a's sequence was released for it
    assert!(b.tokens[0].1 >= a.tokens.last().unwrap().1);
    let log = s.log();
    assert!(log.iter().any(|c| c["cmd"] == "release"), "{log:?}");
    assert!(slow(1.0) > 0.0);
}

/// With the KV pool short and swap enabled (track E, engine/swap.rs: the fake's MICRINF_FAKE_SWAP), an idle
/// sequence is swapped out instead of released: its conversation survives, and its next turn only sends the new
/// tokens after its rows are swapped back in.
#[tokio::test]
async fn idle_sequence_is_swapped_out_not_released() {
    let s = Server::start(
        "swap",
        &["--max-concurrency", "2"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "2"), ("MICRINF_FAKE_KV_TOKENS", "1600"), ("MICRINF_FAKE_SWAP", "1")],
    );
    let t0 = Instant::now();
    let ra = "a</think>long answer here";
    let a = generate(&s, ids_for(ra, 600), 100, None, None, t0).await;
    assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
    // another conversation: no room next to a's KV, so a's sequence is swapped out
    let b = generate(&s, ids_for("b</think>other answer", 601), 100, None, None, t0).await;
    assert_eq!(b.end["reason"], "eos", "{:?}", b.end);
    // a's next turn: back on its sequence (b's is swapped out for the room), only the new tokens prefilled
    let mut ids = ids_for(ra, 600);
    ids.extend(a.tokens.iter().map(|t| t.0).take(a.tokens.len() - 1));
    ids.extend(
        tok()
            .encode("<|im_end|>\n<|im_start|>user\nFAKE_REPLY<<c</think>d>><|im_end|>\n<|im_start|>assistant\n<think>")
            .unwrap(),
    );
    let c = generate(&s, ids, 50, None, None, t0).await;
    assert_eq!(text(&c), "c</think>d<|im_end|>");
    let log = s.log();
    let cmds: Vec<&str> = log.iter().filter_map(|c| c["cmd"].as_str()).collect();
    assert!(cmds.contains(&"swap_out") && cmds.contains(&"swap_in"), "{cmds:?}");
    assert!(!cmds.contains(&"release"), "a sequence was released instead of swapped: {cmds:?}");
    let last = log.iter().rfind(|c| c["cmd"] == "gen").unwrap();
    assert!(last["n_ids"].as_u64().unwrap() < 30, "{last}");
}

/// A swapped-out sequence reports no KV rows, so the next eviction picks another idle sequence instead of the
/// swapped one again (which would release its conversation or loop): two conversations are swapped out in turn, none
/// released, and both resume with only their new tokens.
#[tokio::test]
async fn swapped_sequences_are_not_evicted_again() {
    let s = Server::start(
        "swap3",
        &["--max-concurrency", "3"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "2"), ("MICRINF_FAKE_KV_TOKENS", "1600"), ("MICRINF_FAKE_SWAP", "1")],
    );
    let t0 = Instant::now();
    let replies = ["a</think>long answer here", "b</think>other answer", "c</think>third answer"];
    let mut done = Vec::new();
    for (i, r) in replies.iter().enumerate() {
        let g = generate(&s, ids_for(r, 600 + i), 100, None, None, t0).await;
        assert_eq!(g.end["reason"], "eos", "{:?}", g.end);
        done.push(g);
    }
    let log = s.log();
    let cmds: Vec<&str> = log.iter().filter_map(|c| c["cmd"].as_str()).collect();
    assert_eq!(cmds.iter().filter(|c| **c == "swap_out").count(), 2, "{cmds:?}");
    assert!(!cmds.contains(&"release"), "a conversation was released: {cmds:?}");
    // the swapped-out sequences are distinct
    let seqs: Vec<u64> = log.iter().filter(|c| c["cmd"] == "swap_out").map(|c| c["seq"].as_u64().unwrap()).collect();
    assert_ne!(seqs[0], seqs[1], "{log:?}");
    // the first two conversations continue: swapped back in, only the new tokens prefilled
    for (i, r) in replies.iter().take(2).enumerate() {
        let mut ids = ids_for(r, 600 + i);
        ids.extend(done[i].tokens.iter().map(|t| t.0).take(done[i].tokens.len() - 1));
        ids.extend(
            tok()
                .encode(
                    "<|im_end|>\n<|im_start|>user\nFAKE_REPLY<<x</think>y>><|im_end|>\n<|im_start|>assistant\n<think>",
                )
                .unwrap(),
        );
        let c = generate(&s, ids, 50, None, None, t0).await;
        assert_eq!(text(&c), "x</think>y<|im_end|>");
        let log = s.log();
        let last = log.iter().rfind(|c| c["cmd"] == "gen").unwrap();
        assert!(last["n_ids"].as_u64().unwrap() < 30, "{last}");
    }
    let cmds: Vec<String> = s.log().iter().filter_map(|c| c["cmd"].as_str().map(String::from)).collect();
    assert_eq!(cmds.iter().filter(|c| *c == "swap_in").count(), 2, "{cmds:?}");
    assert!(!cmds.iter().any(|c| c == "release"), "{cmds:?}");
}

/// Persistent prefix cache: a conversation saved at shutdown is restored at the next start (same state directory),
/// so its next turn only sends the new tokens.
#[tokio::test]
async fn conversation_survives_a_restart() {
    let env = [("MICRINF_FAKE_TOKEN_DELAY_MS", "2"), ("MICRINF_PERSIST_MIN_TOKENS", "100")];
    let mut s1 = Server::start("persist", &["--max-concurrency", "2"], &env);
    let t0 = Instant::now();
    let ra = "a</think>long answer here";
    let a = generate(&s1, ids_for(ra, 600), 100, None, None, t0).await;
    assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
    reqwest::Client::new().post(s1.url("/engine/v1/shutdown")).send().await.unwrap();
    let st = s1.child.wait().unwrap();
    assert!(st.success(), "{st:?}");
    let saved: Vec<Value> = s1.log().into_iter().filter(|c| c["cmd"] == "persist").collect();
    assert_eq!(saved.len(), 1, "{:?}", s1.log());
    // restart on the same state directory: the conversation is back on its sequence
    let s2 = Server::start("persist", &["--max-concurrency", "2"], &env);
    let mut ids = ids_for(ra, 600);
    ids.extend(a.tokens.iter().map(|t| t.0).take(a.tokens.len() - 1));
    ids.extend(
        tok()
            .encode("<|im_end|>\n<|im_start|>user\nFAKE_REPLY<<c</think>d>><|im_end|>\n<|im_start|>assistant\n<think>")
            .unwrap(),
    );
    let c = generate(&s2, ids, 50, None, None, t0).await;
    assert_eq!(text(&c), "c</think>d<|im_end|>");
    let log = s2.log();
    assert!(log.iter().any(|c| c["cmd"] == "load_persisted"), "{log:?}");
    let last = log.iter().rfind(|c| c["cmd"] == "gen").unwrap();
    assert!(last["n_ids"].as_u64().unwrap() < 30, "{last}");
    // loaded once: the files are gone
    assert!(!s2.state_dir.join("kvcache").exists());
}

/// A conversation saved by another model (here: the index names another model, as after the model is re-downloaded in
/// place by a new version) is not restored, and the files are removed.
#[tokio::test]
async fn conversation_of_another_model_is_not_restored() {
    let env = [("MICRINF_FAKE_TOKEN_DELAY_MS", "2"), ("MICRINF_PERSIST_MIN_TOKENS", "100")];
    let mut s1 = Server::start("persist-other", &["--max-concurrency", "2"], &env);
    let t0 = Instant::now();
    let a = generate(&s1, ids_for("a</think>long answer here", 600), 100, None, None, t0).await;
    assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
    reqwest::Client::new().post(s1.url("/engine/v1/shutdown")).send().await.unwrap();
    assert!(s1.child.wait().unwrap().success());
    let index = s1.state_dir.join("kvcache/index.json");
    let mut v: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&index).unwrap()).unwrap();
    assert!(v[0]["model"].is_string(), "{v:?}");
    v[0]["model"] = json!("another model");
    std::fs::write(&index, serde_json::to_string(&v).unwrap()).unwrap();
    let s2 = Server::start("persist-other", &["--max-concurrency", "2"], &env);
    let c = generate(&s2, ids_for("c</think>d", 10), 50, None, None, t0).await;
    assert_eq!(c.end["reason"], "eos", "{:?}", c.end);
    assert!(!s2.log().iter().any(|c| c["cmd"] == "load_persisted"), "{:?}", s2.log());
    assert!(!s2.state_dir.join("kvcache").exists());
}

/// A conversation computed with another setting of the engine's sums is not continued (the setting is part of what the
/// index names); with the same setting it is.
#[tokio::test]
async fn conversation_of_another_setting_is_not_restored() {
    for (next, restored) in [("cores", false), ("mixed", true)] {
        let env = |a: &'static str| {
            [
                ("MICRINF_FAKE_TOKEN_DELAY_MS", "2"),
                ("MICRINF_PERSIST_MIN_TOKENS", "100"),
                ("MICRINF_FAKE_ARITHMETIC", a),
            ]
        };
        let name = format!("persist-setting-{next}");
        let mut s1 = Server::start(&name, &["--max-concurrency", "2"], &env("mixed"));
        let t0 = Instant::now();
        let a = generate(&s1, ids_for("a</think>long answer here", 600), 100, None, None, t0).await;
        assert_eq!(a.end["reason"], "eos", "{:?}", a.end);
        reqwest::Client::new().post(s1.url("/engine/v1/shutdown")).send().await.unwrap();
        assert!(s1.child.wait().unwrap().success());
        let s2 = Server::start(&name, &["--max-concurrency", "2"], &env(next));
        let c = generate(&s2, ids_for("c</think>d", 10), 50, None, None, t0).await;
        assert_eq!(c.end["reason"], "eos", "{:?}", c.end);
        let log = s2.log();
        assert_eq!(log.iter().any(|c| c["cmd"] == "load_persisted"), restored, "{next}: {log:?}");
    }
}

/// A second agent session with the same system prompt + tools, while the first one's sequence is busy: it starts on
/// another sequence from the first one's checkpoint, the KV rows copied (only the rest is prefilled).
#[tokio::test]
async fn shared_prefix_is_copied_from_a_busy_sequence() {
    let s = Server::start(
        "shared",
        &["--max-concurrency", "2", "--checkpoint-min-tokens", "10", "--default-effort", "low"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")],
    );
    let c = reqwest::Client::new();
    let system = "You are an interactive CLI tool. ".repeat(20);
    let tool = json!({"name": "Bash", "description": "Run a command",
                      "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}});
    let session = |msgs: Value, max: u32| {
        json!({"model": "m", "max_tokens": max, "stream": false, "system": system, "tools": [tool.clone()],
               "messages": msgs})
    };
    let post = |body: Value| {
        let r = c.post(s.url("/v1/messages")).json(&body).send();
        async move { r.await.unwrap().json::<Value>().await.unwrap() }
    };
    // session 1, turn 1: its checkpoints are recorded
    let u1 = json!({"role": "user", "content": "FAKE_REPLY<<ok</think>first done>> first"});
    let m1 = post(session(json!([u1]), 50)).await;
    assert_eq!(m1["stop_reason"], "end_turn", "{m1}");
    // session 1, turn 2: a long reply keeps sequence 0 busy; session 2 arrives meanwhile
    let a1 = json!({"role": "assistant", "content": m1["content"]});
    let u2 = json!({"role": "user", "content": format!("FAKE_REPLY<<ok</think>{}>> go on", "w ".repeat(150))});
    let u3 = json!({"role": "user", "content": "FAKE_REPLY<<ok</think>second done>> second"});
    let (busy, m2) = tokio::join!(post(session(json!([u1, a1, u2]), 500)), async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        post(session(json!([u3]), 50)).await
    });
    assert_eq!(busy["stop_reason"], "end_turn");
    assert_eq!(m2["stop_reason"], "end_turn", "{m2}");
    let log = s.log();
    let Some(load) = log.iter().find(|c| c["cmd"] == "load_checkpoint") else {
        panic!("no checkpoint loaded: {log:#?}")
    };
    assert!(load["kv"].as_str().unwrap().starts_with("seq:"), "{load}");
    let read = m2["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert!(read > 100, "{m2}");
    let g = log.iter().rfind(|c| c["cmd"] == "gen").unwrap();
    assert_eq!(g["live_before"].as_u64().unwrap(), read, "{g}");
}

/// Several decoding jobs share merged passes (one token each per pass); the replies are intact.
#[tokio::test]
async fn decoding_jobs_share_merged_passes() {
    let s = Server::start("merged", &["--max-concurrency", "4"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "10")]);
    let t0 = Instant::now();
    let replies: Vec<String> = (0..3).map(|k| format!("r{k}</think>{}", "w ".repeat(30 + 10 * k))).collect();
    let (a, b, c) = tokio::join!(
        generate(&s, ids_for(&replies[0], 0), 500, None, None, t0),
        generate(&s, ids_for(&replies[1], 1), 500, None, None, t0),
        generate(&s, ids_for(&replies[2], 2), 500, None, None, t0)
    );
    for (r, want) in [a, b, c].iter().zip(&replies) {
        assert_eq!(r.end["reason"], "eos", "{:?}", r.end);
        assert_eq!(text(r), format!("{want}<|im_end|>"));
    }
    let log = s.log();
    let merged: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "merged").collect();
    assert!(merged.len() > 20, "{} merged passes", merged.len());
    assert!(merged.iter().any(|c| c["seqs"].as_array().unwrap().len() == 3), "no 3-row pass");
}

/// Agents started together with the same long system prompt + tools: the first prefills it, the others wait for its
/// checkpoint and copy the prefix (they prefill only their own messages), instead of three full prefills at once.
#[tokio::test]
async fn simultaneous_sessions_share_one_prefill() {
    let s = Server::start(
        "burst",
        &["--max-concurrency", "4", "--checkpoint-min-tokens", "10", "--default-effort", "low"],
        &[("MICRINF_FAKE_TOKEN_DELAY_MS", "5"), ("MICRINF_FAKE_CHUNK_DELAY_MS", "300")],
    );
    let c = reqwest::Client::new();
    let system = "You are an interactive CLI tool that helps with software engineering. ".repeat(250);
    let tool = json!({"name": "Bash", "description": "Run a command",
                      "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}});
    let post = |k: usize, delay: u64| {
        let body = json!({"model": "m", "max_tokens": 50, "stream": false, "system": system, "tools": [tool.clone()],
                          "messages": [{"role": "user", "content": format!("FAKE_REPLY<<ok</think>agent {k}>> task {k}")}]});
        let r = c.post(s.url("/v1/messages")).json(&body);
        async move {
            tokio::time::sleep(Duration::from_millis(delay)).await;
            r.send().await.unwrap().json::<Value>().await.unwrap()
        }
    };
    let (m0, m1, m2) = tokio::join!(post(0, 0), post(1, 100), post(2, 200));
    for m in [&m0, &m1, &m2] {
        assert_eq!(m["stop_reason"], "end_turn", "{m}");
    }
    let log = s.log();
    let gens: Vec<&Value> = log.iter().filter(|c| c["cmd"] == "gen").collect();
    assert_eq!(gens.len(), 3);
    let full = gens.iter().map(|g| g["n_ids"].as_u64().unwrap()).max().unwrap();
    let small = gens.iter().filter(|g| g["n_ids"].as_u64().unwrap() * 4 < full).count();
    assert_eq!(
        small,
        2,
        "one full prefill, two prefix copies: {:?}",
        gens.iter().map(|g| &g["n_ids"]).collect::<Vec<_>>()
    );
    assert_eq!(
        log.iter().filter(|c| c["cmd"] == "load_checkpoint" && c["kv"].as_str().unwrap().starts_with("seq:")).count(),
        2
    );
}
