//! Image input: the prompt's pads, the limits, remote addresses, and the prompt cache (with the fake model, which
//! takes images when its model folder has a `vision/` part).
use base64::Engine;

use super::*;

fn image(name: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    base64::engine::general_purpose::STANDARD.encode(std::fs::read(dir.join(name)).unwrap())
}

fn block(name: &str) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image(name)}})
}

fn ids_of(g: &Value) -> Vec<u32> {
    g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn keys(ids: &[u32]) -> Vec<u32> {
    ids.iter().copied().filter(|&i| i >= 1 << 31).collect()
}

const START: u32 = 248053;
const END: u32 = 248054;
const PAD: u32 = 248056;

#[tokio::test]
async fn an_image_becomes_its_pads() {
    let s = Server::start_in(&common::vision_model_dir(), "vision", &["--max-concurrency", "1"], &[]);
    let body = json!({"model": "m", "max_tokens": 100, "stream": false, "system": "S",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, block("rgb.png")]}]});
    let r = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let g = s.last_gen();
    let ids = ids_of(&g);
    // 24 x 16 pixels are scaled up to 224 x 320: 14 x 20 patches, 70 rows
    let k = keys(&ids);
    assert_eq!(k.len(), 70);
    let first = ids.iter().position(|&i| i >= 1 << 31).unwrap();
    assert_eq!(ids[first - 1], START);
    assert_eq!(ids[first + 70], END);
    assert!(!ids.contains(&PAD), "the single pad of the template was replaced");
    let log = s.runner_log();
    let im = log.iter().find(|c| c["cmd"] == "images").expect("the backend was given the image");
    assert_eq!(im["pads"], json!([70]));
    assert_eq!(im["pads_in_ids"], json!([70]));
    assert_eq!(im["grids"], json!([[14, 20]]));
    assert_eq!(count(&s, &body).await, ids.len());

    // the same image in the OpenAI API
    let url = format!("data:image/png;base64,{}", image("rgb.png"));
    let oa = json!({"model": "m", "max_tokens": 100, "messages": [
        {"role": "system", "content": "S"},
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": url}}]}]});
    let r = client().post(s.url("/v1/chat/completions")).json(&oa).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(keys(&ids_of(&s.last_gen())), k, "the same image gets the same keys in both APIs");
}

#[tokio::test]
async fn without_a_vision_part_images_stay_placeholders() {
    let s = Server::start("no-vision", &[], &[]);
    let body = json!({"model": "m", "max_tokens": 100, "stream": false,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, block("rgb.png")]}]});
    let r = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let ids = ids_of(&s.last_gen());
    assert!(keys(&ids).is_empty() && !ids.contains(&PAD) && !ids.contains(&START));
    // even a remote address is no error there
    let remote = json!({"model": "m", "max_tokens": 10, "stream": false, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]});
    assert_eq!(client().post(s.url("/v1/messages")).json(&remote).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn remote_addresses_and_bad_images_are_refused() {
    let s = Server::start_in(&common::vision_model_dir(), "vision-bad", &[], &[]);
    let post = |path: &'static str, b: Value| {
        let (c, u) = (client(), s.url(path));
        async move {
            let r = c.post(u).json(&b).send().await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };
    let msg =
        |content: Value| json!({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": content}]});
    let (st, t) = post(
        "/v1/messages",
        msg(json!([{"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:1/a.png"}}])),
    )
    .await;
    assert_eq!(st, 400, "{t}");
    assert!(t.contains("not fetched"), "{t}");
    let oa = |url: &str| json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]});
    let (st, t) = post("/v1/chat/completions", oa("https://example.com/a.png")).await;
    assert_eq!(st, 400, "{t}");
    assert!(t.contains("not fetched"), "{t}");
    // not an image; a GIF; too many images
    let (st, t) = post("/v1/chat/completions", oa("data:image/png;base64,aGVsbG8=")).await;
    assert_eq!(st, 400, "{t}");
    assert!(t.contains("PNG and JPEG"), "{t}");
    let many: Vec<Value> = (0..33).map(|_| block("rgb.png")).collect();
    let (st, t) = post("/v1/messages", msg(Value::Array(many))).await;
    assert_eq!(st, 400, "{t}");
    assert!(t.contains("at most 32"), "{t}");
    // a pad in the user's own text is not an image
    let (st, t) = post("/v1/messages", msg(json!([{"type": "text", "text": "<|image_pad|>"}, block("rgb.png")]))).await;
    assert_eq!(st, 400, "{t}");
    assert!(t.contains("placeholders"), "{t}");
}

/// Two images of the same size never share a cached prefix; the same image does.
#[tokio::test]
async fn the_prompt_cache_tells_images_apart() {
    let s = Server::start_in(&common::vision_model_dir(), "vision-cache", &["--max-concurrency", "1"], &[]);
    let turn1 = |img: &str| {
        json!({"model": "m", "max_tokens": 1000, "stream": true, "thinking": {"type": "adaptive"},
               "messages": [{"role": "user", "content": [block(img), {"type": "text", "text": "list the files"}]}]})
    };
    let (msg, _, _) = stream(&s, &turn1("rgb.png")).await;
    let g1 = s.last_gen();
    let p1 = g1["n_ids"].as_u64().unwrap() as usize;
    let n_gen = msg["usage"]["output_tokens"].as_u64().unwrap() as usize;
    let follow = |img: &str| {
        let mut b = turn1(img);
        b["messages"] = json!([b["messages"][0], {"role": "assistant", "content": msg["content"]},
                               {"role": "user", "content": "and now?"}]);
        b
    };
    // the same image: the conversation continues from live, only the new turn is sent
    let n2 = count(&s, &follow("rgb.png")).await;
    stream(&s, &follow("rgb.png")).await;
    let g = s.last_gen();
    let live = p1 + n_gen - 1;
    assert_eq!(g["from"], "live", "{g}");
    assert_eq!(g["live_before"].as_u64().unwrap() as usize, live);
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n2 - live, "{g}");
    // an image of the same size and, once decoded, the same pixels (an RGBA file of it): another image
    let n3 = count(&s, &follow("rgba.png")).await;
    assert_eq!(n3, n2, "the same number of pads");
    stream(&s, &follow("rgba.png")).await;
    let g = s.last_gen();
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, n3, "all of the prompt is prefilled again: {g}");
    assert_eq!(keys(&ids_of(&g)).len(), 70);
    assert_ne!(keys(&ids_of(&g)), keys(&ids_of(&g1)), "other keys");
}

#[tokio::test]
async fn status_tells_whether_the_model_takes_images() {
    let status = |s: &Server| {
        let (c, u) = (client(), s.url("/engine/v1/status"));
        async move { c.get(u).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let with = Server::start_in(&common::vision_model_dir(), "vision-status", &[], &[]);
    let st = status(&with).await;
    assert_eq!((&st["images"], &st["max_images"]), (&json!(true), &json!(32)));
    let without = Server::start("no-vision-status", &[], &[]);
    let st = status(&without).await;
    assert_eq!((&st["images"], &st["max_images"]), (&json!(false), &Value::Null));
}
