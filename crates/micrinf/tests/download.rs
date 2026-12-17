//! `micrinf download` against a local fixture of the Hugging Face API (no network, a few hundred KB): listing with
//! pages, token, resumed `.part` files (Range), SHA-256 check, skipping complete files, `--include`, JSON progress,
//! retried server errors, large files in ranges (resumed from their list or from a single-stream `.part`).
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use axum::extract::{Path as UrlPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const REPO: &str = micrinf_server::run::brand::MODEL_REPO;

struct Fixture {
    files: Vec<(String, Vec<u8>, bool)>,
    /// (path, Range header) of every file request
    log: Mutex<Vec<(String, Option<String>)>>,
    /// statuses to answer the next file requests with (in order) instead of the file
    fail: Mutex<Vec<u16>>,
    /// statuses to answer the next requests for a Range (`bytes=a-b`) with
    fail_range: Mutex<HashMap<String, Vec<u16>>>,
}

/// The files a download looks for in the listing to know the model's current edition (none on the Mac).
fn edition_files() -> &'static [&'static str] {
    micrinf_models::by_repo(REPO).map_or(&[], micrinf_models::edition_files)
}

fn fixture(mut files: Vec<(&str, Vec<u8>, bool)>) -> Arc<Fixture> {
    files.extend(edition_files().iter().map(|&p| (p, b"{}".to_vec(), false)));
    Arc::new(Fixture {
        files: files.into_iter().map(|(p, d, lfs)| (p.to_string(), d, lfs)).collect(),
        log: Mutex::new(vec![]),
        fail: Mutex::new(vec![]),
        fail_range: Mutex::new(HashMap::new()),
    })
}

fn authorized(h: &HeaderMap) -> bool {
    h.get("authorization").and_then(|v| v.to_str().ok()) == Some("Bearer secret")
}

async fn tree(State(f): State<Arc<Fixture>>, h: HeaderMap, q: axum::extract::RawQuery) -> Response {
    if !authorized(&h) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let entry = |(p, d, lfs): &(String, Vec<u8>, bool)| {
        let mut e = json!({"type": "file", "path": p, "size": d.len(), "oid": "0"});
        if *lfs {
            e["lfs"] = json!({"oid": format!("{:x}", Sha256::digest(d)), "size": d.len()});
        }
        e
    };
    // two pages: the first file, then the rest (and a directory entry, which is skipped)
    if q.0.as_deref().unwrap_or("").contains("cursor=2") {
        let mut page: Vec<Value> = f.files[1..].iter().map(entry).collect();
        page.push(json!({"type": "directory", "path": "d4p-rows4", "oid": "1", "size": 0}));
        Json(page).into_response()
    } else {
        let mut r = Json(vec![entry(&f.files[0])]).into_response();
        let next = format!(
            "<http://{}/api/models/{REPO}/tree/main?recursive=1&cursor=2>; rel=\"next\"",
            h["host"].to_str().unwrap()
        );
        r.headers_mut().insert("link", next.parse().unwrap());
        r
    }
}

async fn resolve(
    State(f): State<Arc<Fixture>>,
    h: HeaderMap,
    UrlPath((_, _, path)): UrlPath<(String, String, String)>,
) -> Response {
    if !authorized(&h) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let range = h.get("range").and_then(|v| v.to_str().ok()).map(str::to_string);
    f.log.lock().unwrap().push((path.clone(), range.clone()));
    let fail = {
        let mut fail = f.fail.lock().unwrap();
        (!fail.is_empty()).then(|| fail.remove(0))
    };
    let fail = fail.or_else(|| {
        let mut fail = f.fail_range.lock().unwrap();
        fail.get_mut(range.as_deref()?).filter(|s| !s.is_empty()).map(|s| s.remove(0))
    });
    if let Some(s) = fail {
        return StatusCode::from_u16(s).unwrap().into_response();
    }
    // like Hugging Face: a redirect to the CDN, which the Range header follows
    (StatusCode::FOUND, [("location", format!("/cdn/{path}"))]).into_response()
}

/// `bytes=a-` or `bytes=a-b`
async fn cdn(State(f): State<Arc<Fixture>>, h: HeaderMap, UrlPath(path): UrlPath<String>) -> Response {
    let Some((_, data, _)) = f.files.iter().find(|(p, _, _)| *p == path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let range = h.get("range").and_then(|v| v.to_str().ok()).and_then(|r| r.strip_prefix("bytes=")?.split_once('-'));
    match range {
        Some((a, b)) => {
            let from: usize = a.parse().unwrap();
            let to = if b.is_empty() { data.len() } else { b.parse::<usize>().unwrap() + 1 };
            (StatusCode::PARTIAL_CONTENT, data[from..to].to_vec()).into_response()
        }
        None => data.clone().into_response(),
    }
}

fn serve(f: Arc<Fixture>) -> String {
    let app = Router::new()
        .route("/api/models/{org}/{name}/tree/main", get(tree))
        .route("/{org}/{name}/resolve/main/{*path}", get(resolve))
        .route("/cdn/{*path}", get(cdn))
        .with_state(f);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async { axum::serve(tokio::net::TcpListener::from_std(listener).unwrap(), app).await.unwrap() });
    });
    format!("http://{addr}")
}

fn download(base: &str, dir: &Path, extra: &[&str], token: &str) -> (bool, Vec<Value>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_micrinf"))
        .args(["download", "--json", "--dir", dir.to_str().unwrap()])
        .args(extra)
        .env("HF_ENDPOINT", base)
        .env("HF_TOKEN", token)
        // never the user's token file, settings or models folder
        .env("HF_HOME", dir.join("no-hf-home"))
        .env("HOME", dir.join("no-home"))
        .env("MICRINF_HOME", dir.join("no-home"))
        .env("MICRINF_APP_SETTINGS", dir.join("no-home/app.json"))
        .env_remove("MICRINF_MODELS_DIR")
        .env("MICRINF_NO_UPDATE_CHECK", "1")
        .output()
        .unwrap();
    let events = String::from_utf8_lossy(&out.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    (out.status.success(), events, String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn download_resumes_verifies_and_skips() {
    let big: Vec<u8> = (0..300_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
    let fx = fixture(vec![
        ("README.md", b"# model\n".to_vec(), false),
        ("d4p-rows4/experts.bin", big.clone(), true),
        ("tokenizer/tokenizer.json", b"{\"model\": {}}".to_vec(), true),
    ]);
    let base = serve(fx.clone());
    let dir = std::env::temp_dir().join(format!("micrinf-download-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("d4p-rows4")).unwrap();

    // no token: a clear error
    let (ok, events, _) = download(&base, &dir, &[], "");
    assert!(!ok);
    assert!(events.last().unwrap()["message"].as_str().unwrap().contains("HF_TOKEN"), "{events:?}");

    // a corrupt partial file: resumed with a Range request, then rejected by the SHA-256 check (and removed)
    std::fs::write(dir.join("d4p-rows4/experts.bin.part"), vec![0u8; 1000]).unwrap();
    let (ok, events, _) = download(&base, &dir, &["--include", "d4p-rows4/"], "secret");
    assert!(!ok);
    assert!(events.last().unwrap()["message"].as_str().unwrap().contains("SHA-256 mismatch"), "{events:?}");
    assert!(fx.log.lock().unwrap().contains(&("d4p-rows4/experts.bin".into(), Some("bytes=1000-".into()))));
    assert!(!dir.join("d4p-rows4/experts.bin.part").exists());

    // a good partial file: only the rest is fetched; --include limits the files
    std::fs::write(dir.join("d4p-rows4/experts.bin.part"), &big[..100_000]).unwrap();
    let (ok, events, err) = download(&base, &dir, &["--include", "d4p-rows4/", "--include", "README.md"], "secret");
    assert!(ok, "{err}");
    assert_eq!(std::fs::read(dir.join("d4p-rows4/experts.bin")).unwrap(), big);
    assert_eq!(std::fs::read(dir.join("README.md")).unwrap(), b"# model\n");
    assert!(!dir.join("tokenizer/tokenizer.json").exists());
    assert!(fx.log.lock().unwrap().contains(&("d4p-rows4/experts.bin".into(), Some("bytes=100000-".into()))));
    let start = events.iter().find(|e| e["event"] == "start").unwrap();
    assert_eq!((start["files"].as_u64(), start["have"].as_u64()), (Some(2), Some(100_000)));
    assert_eq!(events.last().unwrap()["event"], "done");

    // everything: complete LFS files (same SHA-256) are skipped (no request), small non-LFS files and the rest are
    // fetched; the model checks then fail (a fixture, not the model), which is reported
    fx.log.lock().unwrap().clear();
    let (ok, events, _) = download(&base, &dir, &[], "secret");
    let mut got: Vec<String> = fx.log.lock().unwrap().iter().map(|l| l.0.clone()).collect();
    got.sort();
    let mut want = [&["README.md", "tokenizer/tokenizer.json"], edition_files()].concat();
    want.sort();
    assert_eq!(got, want);
    assert_eq!(std::fs::read(dir.join("tokenizer/tokenizer.json")).unwrap(), b"{\"model\": {}}");
    assert!(!ok && events.last().unwrap()["message"].as_str().unwrap().contains("checks"), "{events:?}");

    // a file of the same size from another version (an older index.npy, say) is replaced
    let mut old = big.clone();
    old[123] ^= 0xff;
    std::fs::write(dir.join("d4p-rows4/experts.bin"), &old).unwrap();
    fx.log.lock().unwrap().clear();
    let (ok, _, err) = download(&base, &dir, &["--include", "d4p-rows4/"], "secret");
    assert!(ok, "{err}");
    assert_eq!(fx.log.lock().unwrap().iter().map(|l| l.0.as_str()).collect::<Vec<_>>(), ["d4p-rows4/experts.bin"]);
    assert_eq!(std::fs::read(dir.join("d4p-rows4/experts.bin")).unwrap(), big);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An HTTP 5xx answer to a file request is retried (after the backoff of 2 s); a 404 is not. That 429 is retried too
/// is checked in the unit test `download::tests::helpers` (a second retry here would wait 4 s more).
#[test]
fn download_retries_server_errors() {
    let fx = fixture(vec![("README.md", b"# model\n".to_vec(), false), ("config.json", b"{}".to_vec(), false)]);
    fx.fail.lock().unwrap().push(503);
    let base = serve(fx.clone());
    let dir = std::env::temp_dir().join(format!("micrinf-download-retry-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (ok, events, err) = download(&base, &dir, &["--include", "README.md"], "secret");
    assert!(ok, "{err}");
    let retries: Vec<&str> =
        events.iter().filter(|e| e["event"] == "retry").map(|e| e["error"].as_str().unwrap()).collect();
    assert!(retries.len() == 1 && retries[0].contains("HTTP 503"), "{events:?}");
    assert_eq!(std::fs::read(dir.join("README.md")).unwrap(), b"# model\n");

    fx.fail.lock().unwrap().push(404);
    let (ok, events, _) = download(&base, &dir, &["--include", "config.json"], "secret");
    assert!(!ok && events.iter().all(|e| e["event"] != "retry"), "{events:?}");
    assert!(events.last().unwrap()["message"].as_str().unwrap().contains("HTTP 404"), "{events:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A large file in ranges (64 KB here, `--range-size`): written at their offsets, the finished ones listed in
/// `<file>.part.ranges`; a range that fails stops the file and a new run fetches only the missing ranges; a range
/// answered with HTTP 503 is retried; a `.part` of a single-stream download resumes at its last whole range; a SHA-256
/// mismatch removes the `.part` and its list.
#[test]
fn download_in_ranges() {
    const STEP: usize = 65_536;
    let big: Vec<u8> = (0..600_000u32).map(|i| (i * 13 + i / 509) as u8).collect(); // 10 ranges, the last short
    let fx = fixture(vec![("README.md", b"# model\n".to_vec(), false), ("d4p-rows4/experts.bin", big.clone(), true)]);
    let base = serve(fx.clone());
    let dir = std::env::temp_dir().join(format!("micrinf-download-ranges-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dest, part, list) = (
        dir.join("d4p-rows4/experts.bin"),
        dir.join("d4p-rows4/experts.bin.part"),
        dir.join("d4p-rows4/experts.bin.part.ranges"),
    );
    let range = |i: usize| format!("bytes={}-{}", i * STEP, ((i + 1) * STEP).min(big.len()) - 1);
    let requested = |fx: &Fixture| -> Vec<String> {
        let log = fx.log.lock().unwrap();
        log.iter().filter(|l| l.0 == "d4p-rows4/experts.bin").filter_map(|l| l.1.clone()).collect()
    };
    let args = ["--include", "d4p-rows4/", "--range-size", "65536"];

    // one connection: ranges 0-2 finish, range 3 fails (404, not retried), which stops the file
    fx.fail_range.lock().unwrap().insert(range(3), vec![404]);
    let (ok, events, _) = download(&base, &dir, &[&args[..], &["--jobs", "1"]].concat(), "secret");
    assert!(!ok);
    let msg = events.last().unwrap()["message"].as_str().unwrap();
    assert!(msg.contains("HTTP 404") && msg.contains("bytes 196608-262143"), "{events:?}");
    assert_eq!(requested(&fx), (0..4).map(range).collect::<Vec<_>>());
    assert_eq!(std::fs::read_to_string(&list).unwrap(), "micrinf-ranges 600000 65536\n0\n1\n2\n");
    assert_eq!(std::fs::read(&part).unwrap()[..3 * STEP], big[..3 * STEP]);

    // resumed with 8 connections (the default): only ranges 3-9, range 5 retried after a 503
    fx.log.lock().unwrap().clear();
    fx.fail_range.lock().unwrap().insert(range(5), vec![503]);
    let (ok, events, err) = download(&base, &dir, &args, "secret");
    assert!(ok, "{err}");
    assert_eq!(std::fs::read(&dest).unwrap(), big);
    assert!(!part.exists() && !list.exists());
    let mut got = requested(&fx);
    got.sort_by_key(|r| r[6..].split('-').next().unwrap().parse::<usize>().unwrap());
    let mut want: Vec<String> = (3..10).map(range).collect();
    want.insert(3, range(5));
    assert_eq!(got, want);
    let start = events.iter().find(|e| e["event"] == "start").unwrap();
    assert_eq!(start["have"].as_u64(), Some(3 * STEP as u64));
    let retries: Vec<&Value> = events.iter().filter(|e| e["event"] == "retry").collect();
    assert!(retries.len() == 1 && retries[0]["error"].as_str().unwrap().contains("HTTP 503"), "{events:?}");

    // a single-stream .part of 200,000 bytes: ranges 0-2 are done (196,608 bytes), the rest is fetched
    std::fs::remove_file(&dest).unwrap();
    std::fs::write(&part, &big[..200_000]).unwrap();
    fx.log.lock().unwrap().clear();
    let (ok, events, err) = download(&base, &dir, &args, "secret");
    assert!(ok, "{err}");
    assert_eq!(std::fs::read(&dest).unwrap(), big);
    let mut got = requested(&fx);
    got.sort();
    let mut want: Vec<String> = (3..10).map(range).collect();
    want.sort();
    assert_eq!(got, want);
    assert_eq!(events.iter().find(|e| e["event"] == "start").unwrap()["have"].as_u64(), Some(3 * STEP as u64));

    // a list that claims ranges of zeros: the SHA-256 check fails, the .part and its list are removed
    std::fs::remove_file(&dest).unwrap();
    std::fs::write(&part, vec![0u8; big.len()]).unwrap();
    std::fs::write(
        &list,
        format!("micrinf-ranges 600000 65536\n{}", (0..9).map(|i| format!("{i}\n")).collect::<String>()),
    )
    .unwrap();
    fx.log.lock().unwrap().clear();
    let (ok, events, _) = download(&base, &dir, &args, "secret");
    assert!(!ok);
    assert!(events.last().unwrap()["message"].as_str().unwrap().contains("SHA-256 mismatch"), "{events:?}");
    assert_eq!(requested(&fx), [range(9)]);
    assert!(!part.exists() && !list.exists() && !dest.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--vision`: only `vision/` of a model downloaded earlier. Nothing else is requested, hashed or deleted, and no
/// download marker is written, so the model stays complete whatever happens; a repository without the files is an
/// error.
#[test]
fn download_vision_part_only() {
    let weights: Vec<u8> = (0..100_000u32).map(|i| (i * 13 + i / 7) as u8).collect();
    let fx = fixture(vec![
        ("README.md", b"# model\n".to_vec(), false),
        ("tokenizer/tokenizer.json", b"{\"model\": {}}".to_vec(), true),
        ("vision/config.json", b"{\"depth\": 1}".to_vec(), false),
        ("vision/vision.safetensors", weights.clone(), true),
    ]);
    let base = serve(fx.clone());
    let root = std::env::temp_dir().join(format!("micrinf-download-vision-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join(micrinf_models::by_repo(REPO).unwrap().name());
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    // a model downloaded earlier (its tokenizer differs from the listed one: it must not be looked at), a leftover
    // file that a full download would report, and a stopped download of the model itself
    std::fs::write(dir.join("tokenizer/tokenizer.json"), b"{\"model\": {}}").unwrap();
    std::fs::write(dir.join("leftover.bin"), b"keep me").unwrap();
    std::fs::write(dir.join("README.md.part"), b"half").unwrap();

    let (ok, events, err) = download(&base, &dir, &["--vision"], "secret");
    assert!(ok, "{err}");
    let mut got: Vec<String> = fx.log.lock().unwrap().iter().map(|l| l.0.clone()).collect();
    got.sort();
    assert_eq!(got, ["vision/config.json", "vision/vision.safetensors"]);
    assert_eq!(std::fs::read(dir.join("vision/vision.safetensors")).unwrap(), weights);
    assert_eq!(micrinf_models::vision_state(&dir), "ready");
    assert!(!dir.join(micrinf_models::INSTALL_PENDING).exists(), "no marker for the vision part");
    assert!(
        !dir.join(".micrinf-verified.json").exists()
            || !std::fs::read_to_string(dir.join(".micrinf-verified.json")).unwrap().contains("tokenizer")
    );
    assert_eq!(std::fs::read(dir.join("leftover.bin")).unwrap(), b"keep me");
    assert!(dir.join("README.md.part").exists());
    let start = events.iter().find(|e| e["event"] == "start").unwrap();
    assert_eq!((start["files"].as_u64(), start["total"].as_u64()), (Some(2), Some(weights.len() as u64 + 12)));
    assert_eq!(events.last().unwrap()["event"], "done");

    // run again: complete files are not fetched again (the LFS one is the same by hash)
    fx.log.lock().unwrap().clear();
    let (ok, _, err) = download(&base, &dir, &["--vision"], "secret");
    assert!(ok, "{err}");
    assert_eq!(fx.log.lock().unwrap().iter().map(|l| l.0.as_str()).collect::<Vec<_>>(), ["vision/config.json"]);

    // a stopped one: resumed, and the model is never "incomplete" meanwhile
    std::fs::remove_dir_all(dir.join("vision")).unwrap();
    std::fs::create_dir_all(dir.join("vision")).unwrap();
    std::fs::write(dir.join("vision/vision.safetensors.part"), &weights[..40_000]).unwrap();
    assert_eq!(micrinf_models::vision_state(&dir), "partial");
    fx.log.lock().unwrap().clear();
    let (ok, _, err) = download(&base, &dir, &["--vision"], "secret");
    assert!(ok, "{err}");
    assert!(fx.log.lock().unwrap().contains(&("vision/vision.safetensors".into(), Some("bytes=40000-".into()))));
    assert_eq!(micrinf_models::vision_state(&dir), "ready");

    // no vision files in the repository: a clear error, nothing written
    let none = fixture(vec![("README.md", b"# model\n".to_vec(), false)]);
    let base = serve(none);
    let other = root.join("other");
    let (ok, events, _) = download(&base, &other, &["--vision"], "secret");
    assert!(!ok);
    assert!(events.last().unwrap()["message"].as_str().unwrap().contains("no vision files"), "{events:?}");
    assert!(!other.exists());
    let _ = std::fs::remove_dir_all(&root);
}
