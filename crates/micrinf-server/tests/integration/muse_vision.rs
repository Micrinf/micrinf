//! Pictures with Muse Glimmer's dialect (the fake model, the real template and tokenizer): the template's `<|patch|>`
//! becomes `<|image_start|>`, one key for each row of the picture, `<|image_end|>`; the same in the OpenAI API, the
//! Anthropic API and the engine endpoint; and the prompt cache tells pictures apart. Needs `MICRINF_TEST_MUSE` (see `muse`).
use base64::Engine;

use super::muse::muse_dir_in;
use super::*;

const PATCH: u32 = 200092;
const START: u32 = 200080;
const END: u32 = 200081;

fn file(name: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    base64::engine::general_purpose::STANDARD.encode(std::fs::read(dir.join(name)).unwrap())
}

fn openai_part(name: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", file(name))}})
}

fn anthropic_part(name: &str) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": file(name)}})
}

fn ids_of(g: &Value) -> Vec<u32> {
    g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn keys(ids: &[u32]) -> Vec<u32> {
    ids.iter().copied().filter(|&i| i >= 1 << 31).collect()
}

fn server(name: &str) -> Option<Server> {
    let dir = muse_dir_in("-vision", true)?;
    let tok = micrinf_server::text::tokenizer::Tok::load(&dir.join("tokenizer.json")).unwrap();
    // (the ids the tests assume are the model's)
    assert_eq!(
        (tok.token_id("<|patch|>"), tok.token_id("<|image_start|>"), tok.token_id("<|image_end|>")),
        (Some(PATCH), Some(START), Some(END))
    );
    Some(Server::start_in(&dir, name, &["--max-concurrency", "1"], &[]))
}

async fn chat(s: &Server, content: Value) -> Value {
    let body = json!({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": content}]});
    let r = client().post(s.url("/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.json().await.unwrap()
}

#[tokio::test]
async fn a_picture_is_wrapped_and_has_a_key_for_each_of_its_rows() {
    let Some(s) = server("muse-image") else { return };
    chat(&s, json!([{"type": "text", "text": "what is this?"}, openai_part("rgb.png")])).await;
    let ids = ids_of(&s.last_gen());
    let k = keys(&ids);
    assert!(!k.is_empty() && k.len() <= 2560, "{} rows", k.len());
    let first = ids.iter().position(|&i| i >= 1 << 31).unwrap();
    assert_eq!((ids[first - 1], ids[first + k.len()]), (START, END));
    assert!(!ids.contains(&PATCH), "the template's single patch was replaced");
    let log = s.runner_log();
    let im = log.iter().find(|c| c["cmd"] == "images").expect("the backend was given the picture");
    assert_eq!((&im["pads"], &im["pads_in_ids"]), (&json!([k.len()]), &json!([k.len()])));
    // the grid counts patches of 14 pixels: 2 x 2 of them are one row
    let g = &im["grids"][0];
    assert_eq!(g[0].as_u64().unwrap() * g[1].as_u64().unwrap() / 4, k.len() as u64);

    // the Anthropic API: the same picture, the same keys; the count of the prompt is the prompt's
    let body = json!({"model": "m", "max_tokens": 100, "stream": false,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, anthropic_part("rgb.png")]}]});
    let r = client().post(s.url("/v1/messages")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    // the same request through the other API: a checkpoint (after 64 tokens) or the live state serves the text before
    // the picture, and the same picture serves the rest up to the question
    let g = s.last_gen();
    let (a, live) = (ids_of(&g), g["live_before"].as_u64().unwrap() as usize);
    let n = count(&s, &body).await;
    assert_eq!(live + a.len(), n, "the reused tokens and the rest are the prompt: {g}");
    let (start_at, end_at) = (first - 1, ids.iter().position(|&i| i == END).unwrap());
    if live <= start_at {
        assert_eq!(keys(&a), k, "the same picture gets the same keys in both APIs");
    } else {
        assert!(live > end_at, "a reuse that ends inside the picture: {g}");
        assert!(keys(&a).is_empty());
    }

    // the status says the model takes pictures
    let st: Value = client().get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!((&st["images"], &st["max_images"]), (&json!(true), &json!(32)));
}

#[tokio::test]
async fn several_pictures_keep_their_order_and_their_own_keys() {
    let Some(s) = server("muse-images") else { return };
    chat(
        &s,
        json!([{"type": "text", "text": "compare"}, openai_part("rgb.png"), {"type": "text", "text": "and"},
               openai_part("rgba.png")]),
    )
    .await;
    let ids = ids_of(&s.last_gen());
    let starts: Vec<usize> = ids.iter().enumerate().filter(|(_, &i)| i == START).map(|(p, _)| p).collect();
    let ends: Vec<usize> = ids.iter().enumerate().filter(|(_, &i)| i == END).map(|(p, _)| p).collect();
    assert_eq!((starts.len(), ends.len()), (2, 2));
    let (a, b) = (&ids[starts[0] + 1..ends[0]], &ids[starts[1] + 1..ends[1]]);
    assert!(a.iter().chain(b).all(|&i| i >= 1 << 31));
    assert!(a.iter().all(|k| !b.contains(k)), "no key is shared by two pictures");
    assert!(ends[0] < starts[1]);
    let im = s.runner_log().into_iter().find(|c| c["cmd"] == "images").unwrap();
    assert_eq!(im["pads"], json!([a.len(), b.len()]));
}

/// The conversation goes on from the cache with the same picture, and does not with another picture of the same size.
#[tokio::test]
async fn the_prompt_cache_tells_pictures_apart() {
    let Some(s) = server("muse-image-cache") else { return };
    let user =
        |img: &str| json!({"role": "user", "content": [openai_part(img), {"type": "text", "text": "list the files"}]});
    let ask = |messages: Vec<Value>| json!({"model": "m", "max_tokens": 100, "messages": messages});
    let post = |b: Value| {
        let (c, u) = (client(), s.url("/v1/chat/completions"));
        async move { c.post(u).json(&b).send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let r = post(ask(vec![user("rgb.png")])).await;
    let first = ids_of(&s.last_gen());
    let rows = keys(&first).len();
    let m = &r["choices"][0]["message"];
    let reply = json!({"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"]});
    let follow = |img: &str| ask(vec![user(img), reply.clone(), json!({"role": "user", "content": "and now?"})]);
    post(follow("rgb.png")).await;
    let g = s.last_gen();
    assert_eq!(g["from"], "live", "{g}");
    let live = g["live_before"].as_u64().unwrap() as usize;
    assert!(live > first.iter().position(|&i| i == END).unwrap(), "the picture is in the cache: live {live}");
    assert!(g["n_ids"].as_u64().unwrap() as usize + live > first.len());
    // the same size, other pixels: another picture, the whole prompt is read again
    post(follow("rgba.png")).await;
    let g = s.last_gen();
    assert_ne!(keys(&ids_of(&g)), keys(&first));
    assert_eq!(keys(&ids_of(&g)).len(), rows);
    // (a checkpoint after 64 tokens may serve the text before the picture, not a token of it)
    let live = g["live_before"].as_u64().unwrap() as usize;
    let at = ids_of(&g).iter().position(|&i| i == START).expect("the new picture is read again");
    assert!(live + at <= first.iter().position(|&i| i == START).unwrap(), "reuse reaches into the picture: {g}");
    assert_eq!(g["n_ids"].as_u64().unwrap() as usize, ids_of(&g).len());
}

/// A mark of `cache_control` after a picture is found: the picture's rows are counted in its position.
#[tokio::test]
async fn a_cache_mark_after_a_picture_counts_its_rows() {
    let Some(dir) = muse_dir_in("-vision", true) else { return };
    let (tok, tpl) = micrinf_server::text::dialect::load_text(
        micrinf_models::Family::MuseGlimmer,
        &dir,
        &dir.join("tokenizer.json"),
        &dir.join("chat_template.jinja"),
    )
    .unwrap();
    use micrinf_server::api::{cache_mark, mapping::map_openai_vision, server::render_mapped};
    let cfg = micrinf_server::vision::VisionConfig::of(micrinf_models::Family::MuseGlimmer);
    let body = json!({"reasoning_effort": "high", "messages": [
        {"role": "user", "content": [openai_part("rgb.png")], "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "a picture"},
        {"role": "user", "content": "more"}]});
    let mapped = map_openai_vision(&body, "off", Some(&cfg)).unwrap();
    let mut prepared = render_mapped(&tpl, &tok, mapped).unwrap();
    let tokens = tpl.dialect().image_tokens().unwrap();
    (prepared.ids, prepared.images) = micrinf_server::vision::prompt::attach(
        std::mem::take(&mut prepared.mapped.images),
        cfg.sizing,
        tokens,
        &prepared.ids,
    )
    .unwrap();
    let rows = prepared.images[0].pads();
    let m = cache_mark::find(&body).unwrap();
    let at = cache_mark::locate(&tpl, &tok, &prepared, &m).unwrap();
    let head = micrinf_server::vision::prompt::real_ids(&prepared.ids[..at], tokens.pad).into_owned();
    assert_eq!(head.iter().filter(|&&i| i == PATCH).count(), rows);
    assert!(tok.decode(&head).ends_with("<|image_end|><|eot|>"), "{}", tok.decode(&head));
}

/// The terminal chat's endpoint takes the files next to the ids, with one patch token for each.
#[tokio::test]
async fn the_engine_endpoint_takes_pictures() {
    let Some(s) = server("muse-image-engine") else { return };
    let dir = muse_dir_in("-vision", true).unwrap();
    let tok = micrinf_server::text::tokenizer::Tok::load(&dir.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|start|>user<|message|>FAKE_REPLY<|patch|> and <|patch|><|eot|><|start|>assistant").unwrap();
    let body = |images: Vec<String>| {
        json!({"ids": ids, "max_new": 20, "thinking": true, "images": images,
               "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0}})
    };
    let post = |b: Value| {
        let (c, u) = (client(), s.url("/engine/v1/generate"));
        async move { c.post(u).json(&b).send().await.unwrap() }
    };
    let r = post(body(vec![file("rgb.png"), file("rgba.png")])).await;
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let _ = r.text().await;
    let sent = ids_of(&s.last_gen());
    assert_eq!(sent.iter().filter(|&&i| i == START).count(), 2);
    assert!(!sent.contains(&PATCH));
    let im = s.runner_log().into_iter().find(|c| c["cmd"] == "images").unwrap();
    assert_eq!(im["pads"].as_array().unwrap().len(), 2);
    // a picture too few or too many for the patch tokens is refused in words
    let r = post(body(vec![file("rgb.png")])).await;
    assert_eq!(r.status(), 400);
    assert!(r.text().await.unwrap().contains("2 image placeholders for 1 images"));
    let r = post(body(vec!["!!!".into(), file("rgb.png")])).await;
    assert_eq!(r.status(), 400);
}

#[tokio::test]
async fn without_a_vision_part_pictures_stay_placeholders() {
    let Some(dir) = muse_dir_in("", false) else { return };
    let s = Server::start_in(&dir, "muse-no-image", &[], &[]);
    chat(&s, json!([{"type": "text", "text": "what is this?"}, openai_part("rgb.png")])).await;
    let ids = ids_of(&s.last_gen());
    assert!(keys(&ids).is_empty() && !ids.contains(&START) && !ids.contains(&PATCH));
    let st: Value = client().get(s.url("/engine/v1/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!((&st["images"], &st["max_images"]), (&json!(false), &Value::Null));
}
