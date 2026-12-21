//! Client of a running server's engine endpoints (`crate::api::engine_api`): the chat session submits jobs here
//! instead of to an in-process engine and receives the same `WorkerEvent`s, so the UI and its live stats are
//! identical in both modes.
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::api::engine_api::{GenerateRequest, WireEvent, WireSampling};
use crate::scheduler::{CancelHandle, Job, WorkerEvent};

/// Runtime for client I/O (HTTP streams), shared by every client in the process. Blocking helpers use
/// `block_on`, so they must not be called from inside another tokio runtime.
pub fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("micrinf-client")
            .enable_all()
            .build()
            .expect("client runtime")
    })
}

fn http() -> reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().no_proxy().build().expect("http client")).clone()
}

fn with_key(rb: reqwest::RequestBuilder, key: Option<&str>) -> reqwest::RequestBuilder {
    match key {
        Some(k) => rb.header("x-api-key", k),
        None => rb,
    }
}

/// GET `<base>/engine/v1/status`; None unless this is our server and it answers within `timeout`.
pub async fn probe_async(base: &str, key: Option<&str>, timeout: Duration) -> Option<Value> {
    let r = with_key(http().get(format!("{base}/engine/v1/status")), key).timeout(timeout).send().await.ok()?;
    if !r.status().is_success() {
        return None;
    }
    let v: Value = r.json().await.ok()?;
    (v.get("server").and_then(|s| s.as_str()) == Some(crate::run::brand::SERVER_ID)).then_some(v)
}

pub fn probe(base: &str, key: Option<&str>, timeout: Duration) -> Option<Value> {
    rt().block_on(probe_async(base, key, timeout))
}

/// POST a JSON body, return the JSON answer.
pub fn post_json(base: &str, path: &str, key: Option<&str>, body: &Value, timeout: Duration) -> Result<Value> {
    let (status, v) = post_json_status(base, path, key, body, timeout)?;
    if !(200..300).contains(&status) {
        bail!("{path}: HTTP {status}: {v}");
    }
    Ok(v)
}

/// POST a JSON body, return the HTTP status and the JSON answer (error answers included).
pub fn post_json_status(
    base: &str,
    path: &str,
    key: Option<&str>,
    body: &Value,
    timeout: Duration,
) -> Result<(u16, Value)> {
    rt().block_on(async {
        let r = with_key(http().post(format!("{base}{path}")), key).json(body).timeout(timeout).send().await?;
        let status = r.status().as_u16();
        Ok((status, r.json().await.unwrap_or(Value::Null)))
    })
}

/// GET `<base><path>`, return the JSON answer.
pub fn get_json(base: &str, path: &str, key: Option<&str>, timeout: Duration) -> Result<Value> {
    rt().block_on(async {
        let r = with_key(http().get(format!("{base}{path}")), key).timeout(timeout).send().await?;
        let status = r.status();
        let v: Value = r.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            bail!("{path}: HTTP {status}: {v}");
        }
        Ok(v)
    })
}

#[derive(Debug, Clone)]
pub struct RemoteEngine {
    pub base: String,
    pub api_key: Option<String>,
}

impl RemoteEngine {
    pub fn new(base: impl Into<String>, api_key: Option<String>) -> Self {
        Self { base: base.into().trim_end_matches('/').to_string(), api_key }
    }

    pub fn status(&self) -> Result<Value> {
        probe(&self.base, self.api_key.as_deref(), Duration::from_secs(3))
            .ok_or_else(|| anyhow!("no server answers at {}", self.base))
    }

    /// Ask the server to exit (unloads the model).
    pub fn shutdown(&self) -> Result<()> {
        post_json(&self.base, "/engine/v1/shutdown", self.api_key.as_deref(), &json!({}), Duration::from_secs(5))
            .map(|_| ())
    }

    /// Report the server's start-up result once (`Ok` = ready) on `tx`; polls the status endpoint. While it
    /// loads, new lines of `log` (the daemon's log file) are forwarded to `tracing` (the TUI's loading screen).
    pub fn watch_ready(&self, tx: std::sync::mpsc::Sender<Result<(), String>>, log: Option<PathBuf>) {
        let (base, key) = (self.base.clone(), self.api_key.clone());
        rt().spawn(async move {
            let mut offset = log.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
            let mut unreachable_since: Option<Instant> = None;
            loop {
                if let Some(p) = &log {
                    forward_log(p, &mut offset);
                }
                match probe_async(&base, key.as_deref(), Duration::from_secs(2)).await {
                    Some(v) => {
                        unreachable_since = None;
                        match v.get("state").and_then(|s| s.as_str()) {
                            Some("ready") => {
                                let _ = tx.send(Ok(()));
                                return;
                            }
                            Some("failed") => {
                                let e = v.get("error").and_then(|e| e.as_str()).unwrap_or("unknown error");
                                let _ = tx.send(Err(format!("the server failed to load the model: {e}")));
                                return;
                            }
                            _ => {}
                        }
                    }
                    None => {
                        let since = *unreachable_since.get_or_insert_with(Instant::now);
                        if since.elapsed() > Duration::from_secs(15) {
                            let _ = tx.send(Err(format!("the server at {base} stopped answering")));
                            return;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        });
    }

    /// Stream a job through `/engine/v1/generate`. The handle cancels it on the server.
    pub fn submit(&self, job: Job) -> Result<CancelHandle, String> {
        // (server job id once known, cancel requested)
        let state: Arc<Mutex<(Option<u64>, bool)>> = Arc::new(Mutex::new((None, false)));
        let (base, key) = (self.base.clone(), self.api_key.clone());
        let st = state.clone();
        let req = GenerateRequest {
            ids: job.ids,
            max_new: job.max_new,
            sampling: WireSampling::from(&job.sampling),
            label: Some(job.label),
            think: job.think.map(|t| crate::api::engine_api::WireThink { budget: t.budget, effort: t.effort }),
            thinking: job.reasoning_end.is_some(),
            // (the keys of a job's images cannot be sent: a client with pictures sends the files itself)
            images: Vec::new(),
        };
        let events = job.events;
        rt().spawn(async move {
            let fail = |m: String| {
                let _ = events.send(WorkerEvent::Error(m));
            };
            let resp = match with_key(http().post(format!("{base}/engine/v1/generate")), key.as_deref())
                .json(&req)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => return fail(format!("cannot reach the server at {base}: {e}")),
            };
            if !resp.status().is_success() {
                let status = resp.status();
                let v: Value = resp.json().await.unwrap_or(Value::Null);
                let msg = v
                    .pointer("/error/message")
                    .and_then(|m| m.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| v.to_string());
                return fail(format!("server: HTTP {status}: {msg}"));
            }
            let mut body = resp.bytes_stream();
            let mut buf: Vec<u8> = Vec::new();
            while let Some(chunk) = body.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => return fail(format!("lost the connection to the server: {e}")),
                };
                buf.extend_from_slice(&chunk);
                while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=nl).collect();
                    let Ok(ev) = serde_json::from_slice::<WireEvent>(&line) else { continue };
                    if let WireEvent::Queued { job } = ev {
                        let cancel_now = {
                            let mut s = st.lock().unwrap();
                            s.0 = Some(job);
                            s.1
                        };
                        if cancel_now {
                            let _ = send_cancel(&base, key.as_deref(), job).await;
                        }
                        continue;
                    }
                    let last = matches!(ev, WireEvent::End { .. } | WireEvent::Error { .. });
                    if let Some(w) = ev.to_worker() {
                        let _ = events.send(w);
                    }
                    if last {
                        return;
                    }
                }
            }
            fail("the server closed the stream before the end of the reply".into());
        });
        let (base, key) = (self.base.clone(), self.api_key.clone());
        Ok(CancelHandle::new(move || {
            let id = {
                let mut s = state.lock().unwrap();
                s.1 = true;
                s.0
            };
            if let Some(job) = id {
                let (base, key) = (base.clone(), key.clone());
                rt().spawn(async move {
                    let _ = send_cancel(&base, key.as_deref(), job).await;
                });
            }
        }))
    }
}

async fn send_cancel(base: &str, key: Option<&str>, job: u64) -> Result<()> {
    with_key(http().post(format!("{base}/engine/v1/cancel")), key)
        .json(&json!({"job": job}))
        .timeout(Duration::from_secs(5))
        .send()
        .await?;
    Ok(())
}

fn forward_log(path: &std::path::Path, offset: &mut u64) {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else { return };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len < *offset {
        *offset = 0;
    }
    if len == *offset || f.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut s = String::new();
    if f.read_to_string(&mut s).is_err() {
        return;
    }
    // only whole lines
    let end = s.rfind('\n').map(|i| i + 1).unwrap_or(0);
    *offset += end as u64;
    for line in s[..end].lines().filter(|l| !l.trim().is_empty()) {
        tracing::info!(target: "server", "{}", strip_ansi(line));
    }
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\x1b' {
            for d in it.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}
