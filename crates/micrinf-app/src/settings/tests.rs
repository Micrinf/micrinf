use super::*;

#[test]
fn defaults_validate_and_args() {
    let s = Settings::default();
    assert!(validate(&s).is_empty(), "{:?}", validate(&s));
    assert_eq!(
        serve_args(&s, Path::new("/nonexistent/m")),
        ["--max-context", "0", "--kv-cache", "int8", "--port", "8484", "--max-concurrency", "4"]
    );
    assert_eq!(from_json(&json!({})).idle_unlock_minutes, 10);
    let off = Settings { idle_unlock_minutes: 0, ..Settings::default() };
    assert!(serve_args(&off, Path::new("/nonexistent")).windows(2).any(|w| w == ["--idle-unlock-minutes", "0"]));
    assert!(s.menubar_with_cli && s.auto_compact);
    assert_eq!(s.quick_shortcut, crate::quick::hotkey::DEFAULT);
    assert_eq!(s.capture_shortcut, crate::quick::hotkey::DEFAULT_CAPTURE);
    assert_eq!(s.quick_actions, crate::quick::default_actions(crate::quick::Kind::Selection));
    let s2 = Settings { api_key: "k".into(), max_concurrency: 1, ..s.clone() };
    assert_eq!(
        serve_args(&s2, Path::new("/nonexistent/m")),
        ["--max-context", "0", "--kv-cache", "int8", "--port", "8484", "--api-key", "k", "--max-concurrency", "1"]
    );
}

/// MTP is always on from the app: an older settings file with `"mtp": false` is read as on (the field is gone),
/// a server is never started with `--mtp 0`, and saving drops the field.
#[test]
fn mtp_is_always_on() {
    let s = from_json(&json!({"mtp": false, "max_context": 262144, "auto_compact": false}));
    assert_eq!(s.max_context, 262144, "the other fields are kept");
    assert!(!s.auto_compact);
    assert!(
        !serve_args(&s, Path::new("/nonexistent/m")).iter().any(|a| a.contains("mtp")),
        "{:?}",
        serve_args(&s, Path::new("/nonexistent/m"))
    );
    assert!(serde_json::to_value(&s).unwrap().get("mtp").is_none());
    // the estimate includes the MTP head
    let f = Files::read(None);
    assert_eq!(f.gpu(131072, "int8") - f.gpu(0, "int8"), (12_608 + 2048 + 1 + 8) * 131072);
    assert!(f.gpu(0, "int8") > f.experts + f.dense + f.mtp - 1);
    // a server that runs without MTP (started with --mtp 0 elsewhere) is not a restart difference
    assert!(!RESTART_FIELDS.contains(&"mtp"));
}

#[test]
fn port_setting() {
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    // a file without a port gets the default
    assert_eq!(read(r#"{"model_dir": "/x", "effort": "off"}"#).port, DEFAULT_PORT);
    assert_eq!(read(r#"{"port": 8080}"#).port, 8080);
    assert!(!read(r#"{"menubar_with_cli": false}"#).menubar_with_cli);
    assert_eq!(read(r#"{"quick_shortcut": ""}"#).quick_shortcut, "");
    assert_eq!(read(r#"{"port": 9000}"#).settings_version, SETTINGS_VERSION);
    // which ports were chosen (else the Settings page shows the attached server's)
    let explicit = |text: &str| explicit_port_in(&serde_json::from_str(text).unwrap());
    assert_eq!(explicit(r#"{"effort": "off"}"#), None);
    assert_eq!(explicit(r#"{"port": 8080}"#), Some(8080));
}

/// The chat starts with the effort chosen last (the default only before any choice); max is an effort; the thinking
/// text is hidden unless chosen otherwise.
#[test]
fn effort_and_thinking_view() {
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    let s = read(r#"{"effort": "high"}"#);
    assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("high", "hide"));
    let s = read(r#"{"effort": "off", "last_effort": "max", "thinking_view": "show"}"#);
    assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("max", "show"));
    let s = read(r#"{"last_effort": "huge", "thinking_view": "sometimes"}"#);
    assert_eq!((s.chat_effort(), s.thinking_view.as_str()), ("off", "hide"));
    assert!(validate(&Settings { effort: "max".into(), ..Settings::default() }).is_empty());
    // medium is an effort of its own (an older file without it reads as before)
    let s = read(r#"{"effort": "medium", "last_effort": "medium"}"#);
    assert_eq!((s.effort.as_str(), s.chat_effort()), ("medium", "medium"));
    assert!(validate(&s).is_empty());
    let bad = validate(&Settings { thinking_view: "x".into(), ..Settings::default() });
    assert_eq!(bad[0].0, "thinking_view");
}

/// The display language: this Mac's (empty) unless ko or en was chosen; anything else reads as empty.
#[test]
fn ui_lang() {
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    assert_eq!(read("{}").ui_lang, "");
    assert_eq!(read(r#"{"ui_lang": "en"}"#).ui_lang, "en");
    assert_eq!(read(r#"{"ui_lang": "ko"}"#).ui_lang, "ko");
    assert_eq!(read(r#"{"ui_lang": "fr"}"#).ui_lang, "");
    assert_eq!(validate(&Settings { ui_lang: "fr".into(), ..Settings::default() })[0].0, "ui_lang");
}

/// The appearance: the system's (empty) unless light or dark was chosen; anything else reads as empty.
#[test]
fn theme() {
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    assert_eq!(read("{}").theme, "");
    assert_eq!(read(r#"{"theme": "light"}"#).theme, "light");
    assert_eq!(read(r#"{"theme": "dark"}"#).theme, "dark");
    assert_eq!(read(r#"{"theme": "sepia"}"#).theme, "");
    assert_eq!(validate(&Settings { theme: "sepia".into(), ..Settings::default() })[0].0, "theme");
}

/// The language mode: korean unless chosen; global only for a model with both output heads (a server for a model
/// with one starts in korean, and that is no restart difference).
#[test]
fn language_mode() {
    let read = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "korean");
    let read_elsewhere = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "global");
    assert_eq!(Settings::default().lang_mode, "korean");
    // no choice yet (a new or older file): this Mac's language decides (Korean: korean, else global)
    assert_eq!(read(r#"{"port": 9000}"#).lang_mode, "korean", "older files on a Korean Mac");
    assert_eq!(read_elsewhere(r#"{"port": 9000}"#).lang_mode, "global", "older files elsewhere");
    assert_eq!(read_elsewhere("{}").lang_mode, "global");
    // the last choice is kept
    assert_eq!(read(r#"{"lang_mode": "global"}"#).lang_mode, "global");
    assert_eq!(read_elsewhere(r#"{"lang_mode": "korean"}"#).lang_mode, "korean");
    assert_eq!(read(r#"{"lang_mode": "full", "port": 9000}"#).lang_mode, "korean");
    assert_eq!(read_elsewhere(r#"{"lang_mode": "full"}"#).lang_mode, "global");
    let saved = serde_json::to_value(read_elsewhere("{}")).unwrap();
    assert_eq!(read(&saved.to_string()).lang_mode, "global", "remembered once saved");
    assert_eq!(validate(&Settings { lang_mode: "x".into(), ..Settings::default() })[0].0, "lang_mode");
    assert!(RESTART_FIELDS.contains(&"lang_mode"));
    // a model folder with both heads (the header of dense-remote.safetensors names lm_head_full)
    let both = std::env::temp_dir().join(format!("micrinf-app-mode-{}", std::process::id()));
    std::fs::create_dir_all(&both).unwrap();
    let h = br#"{"lm_head.c8_words":{},"lm_head_full.c8_words":{},"lm_head_full.s1_words":{}}"#;
    let mut f = (h.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(h);
    std::fs::write(both.join("dense-remote.safetensors"), f).unwrap();
    let one = Path::new("/nonexistent/m");
    let g = Settings { lang_mode: "global".into(), ..Settings::default() };
    assert!(serve_args(&g, &both).windows(2).any(|w| w == ["--mode", "global"]), "{:?}", serve_args(&g, &both));
    assert!(!serve_args(&g, one).contains(&"--mode".to_string()), "one head: korean (the server's default)");
    assert!(!serve_args(&Settings::default(), &both).contains(&"--mode".to_string()));
    assert_eq!((effective_mode(&g, Some(&both)), effective_mode(&g, Some(one))), ("global", "korean"));
    // a switch is a restart difference for a model with both heads only
    let ours = |s: &Settings, m: &Path| Applied::from_settings(s, m);
    let k = Settings { model_dir: Some(both.display().to_string()), ..Settings::default() };
    let g2 = Settings { lang_mode: "global".into(), ..k.clone() };
    assert!(ours(&k, &both).differs(&k).is_empty());
    assert_eq!(ours(&k, &both).differs(&g2), ["lang_mode"]);
    assert_eq!(ours(&g2, &both).lang_mode.as_deref(), Some("global"));
    assert_eq!(ours(&g2, &both).differs(&k), ["lang_mode"]);
    assert!(ours(&Settings::default(), one)
        .differs(&Settings { lang_mode: "global".into(), ..Settings::default() })
        .is_empty());
    // an older server that does not report its mode: no difference
    assert!(Applied { lang_mode: None, ..ours(&k, &both) }.differs(&g2).is_empty());
    let _ = std::fs::remove_dir_all(&both);
}

/// The models folder: an older file names only the model folder (its parent becomes the models folder); a file
/// with the setting keeps it (null: the default); the update check is on unless turned off.
#[test]
fn models_folder_setting() {
    let read = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "korean");
    let old = read(r#"{"model_dir": "/Users/x/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"}"#);
    assert_eq!(old.models_dir.as_deref(), Some("/Users/x/.micrinf/models"));
    assert_eq!(old.model_dir.as_deref(), Some("/Users/x/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"));
    assert_eq!(models_dir(&old), PathBuf::from("/Users/x/.micrinf/models"));
    let s = read(r#"{"models_dir": "/Volumes/ssd/m", "model_dir": "/elsewhere/model"}"#);
    assert_eq!(s.models_dir.as_deref(), Some("/Volumes/ssd/m"));
    let s = read(r#"{"models_dir": null, "model_dir": "/elsewhere/model"}"#);
    assert_eq!((s.models_dir, models_dir(&read("{}"))), (None, micrinf_models::default_models_dir()));
    assert_eq!(read(r#"{"model_dir": ""}"#).models_dir, None);
    // saved and read again: the same
    let back = read(&serde_json::to_string(&old).unwrap());
    assert_eq!(back, old);
    // a models folder that is not there is refused
    let bad = Settings { models_dir: Some("/nonexistent/models".into()), ..Settings::default() };
    assert_eq!(validate(&bad)[0].0, "models_dir");
    assert!(RESTART_FIELDS.contains(&"models_dir"));
    // the update check: on for a new file and a file without the setting
    assert!(Settings::default().check_updates && read("{}").check_updates);
    assert!(read(r#"{"port": 9000}"#).check_updates);
    assert!(!read(r#"{"check_updates": false}"#).check_updates);
}

/// Requests at once: older files get the default, a bad value is kept out by the lenient reader or refused on save,
/// and a change needs a restart.
#[test]
fn max_concurrency_setting() {
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    assert_eq!(read(r#"{"port": 9000, "settings_version": 2}"#).max_concurrency, DEFAULT_CONCURRENCY);
    assert_eq!(read(r#"{"max_concurrency": 2}"#).max_concurrency, 2);
    assert_eq!(read(r#"{"max_concurrency": 9}"#).max_concurrency, MAX_CONCURRENCY);
    assert_eq!(read(r#"{"max_concurrency": 0}"#).max_concurrency, 1);
    let s = read(r#"{"max_concurrency": "many", "port": 9000}"#);
    assert_eq!((s.max_concurrency, s.port), (DEFAULT_CONCURRENCY, 9000), "the other fields are kept");
    for (n, ok) in [(0, false), (1, true), (4, true), (5, false)] {
        let s = Settings { max_concurrency: n, ..Settings::default() };
        assert_eq!(validate(&s).is_empty(), ok, "{n}: {:?}", validate(&s));
    }
    assert!(RESTART_FIELDS.contains(&"max_concurrency"));
    let a = Applied { max_concurrency: Some(1), ..Applied::default() };
    assert_eq!(a.differs(&Settings::default()), ["max_concurrency"]);
    // unknown (an older server without `sequences`): no difference
    assert!(Applied::default().differs(&Settings::default()).is_empty());
}

#[test]
fn greedy_is_local_unless_explicitly_forced() {
    let mut s = from_json(&json!({"sampling":{"mode":"manual","temperature":0.75}}));
    let dir = Path::new("/nonexistent/m");
    let before = Applied::from_settings(&s, dir);
    assert_eq!(request_fields(&s)["temperature"], 0.75);
    assert!(!s.sampling.force_greedy);
    s.sampling.mode = "greedy".into();
    assert!(validate(&s).is_empty());
    assert_eq!(request_fields(&s)["temperature"], 0.0);
    assert!(!request_fields(&s).contains_key("top_k"));
    assert!(!serve_args(&s, dir).iter().any(|v| v == "--temperature" || v == "--force-sampling"));
    assert!(before.differs(&s).is_empty());
    s.sampling.force_greedy = true;
    let s = from_json(&serde_json::to_value(s).unwrap());
    assert_eq!(before.differs(&s), ["sampling.force_greedy"]);
    let args = serve_args(&s, dir);
    assert!(args.windows(2).any(|w| w == ["--temperature", "0"]));
    assert!(args.contains(&"--force-sampling".to_string()));
    let forced = Applied::from_settings(&s, dir);
    let mut auto = s;
    auto.sampling.mode = "auto".into();
    assert!(!request_fields(&auto).contains_key("temperature"));
    assert_eq!(forced.differs(&auto), ["sampling.force_greedy"]);
    assert!(!serve_args(&auto, dir).contains(&"--force-sampling".to_string()));
    assert_eq!(auto.sampling.temperature, 0.75);
}

#[test]
fn rejects_bad_values() {
    let mut s = Settings::default();
    s.max_context = 100;
    s.sampling.mode = "manual".into();
    s.sampling.top_p = 0.0;
    s.port = 80;
    s.api_key = "a b".into();
    let fields: Vec<String> = validate(&s).into_iter().map(|(f, _)| f).collect();
    for f in ["max_context", "sampling.top_p", "port", "api_key", "max_tokens"] {
        assert!(fields.iter().any(|x| x == f), "{f} not in {fields:?}");
    }
}

#[test]
fn restart_differences() {
    let s = Settings::default();
    let mut a = Applied::from_settings(&s, Path::new("/nonexistent/m"));
    a.model_dir = None;
    assert!(a.differs(&s).is_empty());
    a.max_context = Some(131072);
    a.port = Some(9000);
    assert_eq!(a.differs(&s), ["max_context", "port"]);
}

/// a 32 GB M5 (recommendedMaxWorkingSetSize, micrinf-server memory.rs tests; hw.memsize)
const M5_32: Mac =
    Mac { working_set: Some(26_800_603_136), physical: Some(32 << 30), wire_limit: Some(27_144_193_310) };

#[test]
fn ssd_tier_options() {
    let f = Files::read(None);
    let p = context_plan("int8", 1, &f, M5_32, true);
    let points = p["points"].as_array().unwrap();
    // the slider goes to 1M; a size that fits is unchanged, a larger one keeps a part on the SSD
    assert_eq!(points.last().unwrap()["context"], 1 << 20);
    for o in points {
        let c = o["context"].as_u64().unwrap();
        let beyond = c > f.max_context("int8", M5_32.working_set).unwrap() as u64;
        assert_eq!(o["ssd_bytes"].as_u64(), beyond.then_some(10 * 4 * 272 * c), "{c}");
        assert!(o["total_bytes"].as_u64() <= p["limit_bytes"].as_u64(), "{c}");
    }
    assert!(context_refusal_tier(1 << 20, "int8", &f, M5_32.working_set, true).is_none());
    assert!(context_refusal_tier(1 << 20, "int8", &f, M5_32.working_set, false).is_some());
    let s = Settings { kv_tier: true, ..Settings::default() };
    assert!(serve_args(&s, Path::new("/nonexistent/m")).ends_with(&["--kv-tier".to_string(), "ssd".to_string()]));
    assert!(!serve_args(&Settings::default(), Path::new("/nonexistent/m")).contains(&"--kv-tier".to_string()));
}

/// the 0.2.x 3.8-bit model's files (the context limits of these tests were measured with them)
fn v02() -> Files {
    Files {
        experts: 16_545_430_016,
        dense: 3_438_339_040,
        mtp: 887_341_795,
        draft: 0,
        ngram: 412_500_128,
        profile: micrinf_models::Family::Qwen4.profile(),
    }
}

#[test]
fn memory_follows_speculation() {
    let dir = std::env::temp_dir().join(format!("micrinf-app-draft-{}", std::process::id()));
    let d = dir.join("dflash2");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("config.json"), b"{}").unwrap();
    std::fs::write(dir.join("blob"), [0u8; 256]).unwrap();
    std::os::unix::fs::symlink(dir.join("blob"), d.join("model.safetensors")).unwrap();
    let estimate =
        |mode: &str| Files::for_settings(&Settings { speculate: mode.into(), ..Settings::default() }, Some(&dir));
    let (auto, off, mtp) = (estimate("auto"), estimate("off"), estimate("mtp"));
    assert_eq!(auto.gpu(8192, "int8") - off.gpu(8192, "int8"), 128);
    assert_eq!(mtp.gpu(8192, "int8") - off.gpu(8192, "int8"), mtp.mtp + (1088 + 8) * 8192);
    assert_eq!(off.kv_bytes("f16"), 21120);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn published_model_limits() {
    // the server's limit on a 32 GB M5 with INT8 KV and MTP (memory.rs: 294912; 8192 steps there)
    let f = v02(); // the 0.2.x 3.8-bit model (the limits were measured with it)
    let with = f.max_context("int8", M5_32.working_set).unwrap();
    assert!((294_912..294_912 + 8192).contains(&with), "{with}");
    assert!(context_refusal(131072, "int8", &f, M5_32.working_set).is_none());
    let (msg, max) = context_refusal(327680, "int8", &f, M5_32.working_set).unwrap();
    assert_eq!(max, with);
    assert!(msg.contains("too large"), "{msg}");
    // unknown working set (no Metal device): not checked, as the server skips the check
    assert!(context_refusal(1 << 20, "int8", &f, None).is_none());
}

/// The 2.5-bit model: its expert store (the other files are the same), also before it is downloaded.
#[test]
fn small_bit_model_estimate() {
    let base = Files::read(Some(Path::new("/nonexistent/Qwen4-35B-A3B-Trellis-3.8bit-Mac")));
    let small = Files::read(Some(Path::new("/nonexistent/Qwen4-35B-A3B-Trellis-2.5bit-Mac")));
    assert_eq!(base.experts, Files::read(None).experts);
    assert_eq!(small.experts, 10_304_993_792);
    assert_eq!((small.dense, small.ngram), (base.dense, base.ngram));
    let s = Settings::default();
    let gb = |f: &Files| f.total(s.max_context, &s.kv_cache) as f64 / 1e9;
    assert!((gb(&base) - gb(&small) - 6.245).abs() < 0.01, "{} {}", gb(&base), gb(&small));
    assert!(small.fits(s.max_context, &s.kv_cache, M5_32.working_set));
    assert!(small.fits(131072, &s.kv_cache, M5_32.working_set));
}

#[test]
fn custom_context_parsing() {
    assert_eq!(parse_context("300K"), Some(307_200));
    assert_eq!(parse_context("300k"), Some(307_200));
    assert_eq!(parse_context("1M"), Some(1 << 20));
    assert_eq!(parse_context(" 1.5 M "), Some(1_572_864));
    assert_eq!(parse_context("200000"), Some(200_000));
    assert_eq!(parse_context("200,000"), Some(200_000));
    assert_eq!(parse_context("256K"), Some(262_144));
    for bad in ["", "K", "abc", "-5K", "1G", "12KM"] {
        assert_eq!(parse_context(bad), None, "{bad}");
    }
}

/// The slider on a 32 GB M5: from 32K in steps of 16K to the largest size that fits, with the size to recommend.
#[test]
fn context_slider() {
    let f = v02();
    let p = context_plan("int8", 1, &f, M5_32, false);
    let points = p["points"].as_array().unwrap();
    let at = |c: u64| points.iter().find(|x| x["context"] == c).unwrap();
    assert_eq!((points[0]["context"].as_u64(), points[1]["context"].as_u64()), (Some(32768), Some(49152)));
    // 294,912 fits (micrinf-server memory.rs)
    assert_eq!((p["mac_max"].as_u64(), points.last().unwrap()["context"].as_u64()), (Some(294_912), Some(294_912)));
    let per_token = 12_608 + 2048 + 1 + 8;
    let total = |c: u64| at(c)["total_bytes"].as_u64().unwrap();
    assert_eq!(total(131_072) - total(65_536), per_token * 65_536);
    assert_eq!(total(65_536) - p["model_bytes"].as_u64().unwrap(), per_token * 65_536);
    assert!(total(294_912) <= p["limit_bytes"].as_u64().unwrap());
    assert_eq!(p["recommended"], 131_072);
    // what can stay locked: the system's limit without the headroom and what others have wired
    assert_eq!(p["lockable_bytes"], 27_144_193_310u64 - (3 << 30) - 1_000_000_000);
    // an unknown Mac: every size, nothing about its limits
    let p = context_plan("int8", 1, &f, Mac::default(), false);
    assert_eq!((p["mac_max"].as_u64(), p["recommended"].as_u64()), (Some(1 << 20), Some(131_072)));
    assert!(p["limit_bytes"].is_null() && p["lockable_bytes"].is_null());
}

/// Smaller Macs: the routed experts are not locked by default, the recommendation shrinks, and a model that leaves no room for
/// 32K offers nothing.
#[test]
fn context_slider_of_smaller_macs() {
    let small = Files {
        experts: 7_803_943_424,
        dense: 2_180_000_000,
        mtp: 0,
        draft: 395_000_000,
        ngram: 412_500_128,
        profile: micrinf_models::Family::Qwen4.profile(),
    };
    let mac = |gib: u64, ws: u64| Mac { working_set: Some(ws), physical: Some(gib << 30), wire_limit: None };
    let p = context_plan("int8", 1, &small, mac(24, 19_069_670_000), false);
    assert_eq!(p["recommended"], 131_072);
    let first = &p["points"][0];
    assert_eq!(first["total_bytes"].as_u64().unwrap() - first["lock_bytes"].as_u64().unwrap(), 500_000_000);
    assert_eq!((p["expert_share"].as_u64(), p["expert_bytes"].as_u64()), (Some(0), Some(small.experts)));
    // 16 GB: 32K is the recommendation, a little more is possible
    let p = context_plan("int8", 1, &small, mac(16, 12_713_120_000), false);
    assert_eq!((p["recommended"].as_u64(), p["mac_max"].as_u64()), (Some(32_768), Some(49_152)));
    // the 3.8-bit model on 16 GB
    let p = context_plan("int8", 1, &v02(), mac(16, 12_713_120_000), false);
    assert!(p["points"].as_array().unwrap().is_empty() && p["recommended"].is_null() && p["mac_max"].is_null());
}

/// The share of the routed experts to lock: an option of the server only when it is set.
#[test]
fn lock_experts_setting() {
    let args =
        |share| serve_args(&Settings { lock_experts: share, ..Settings::default() }, Path::new("/nonexistent/m"));
    assert!(args(Some(50)).ends_with(&["--lock-experts".to_string(), "50".to_string()]));
    assert!(args(Some(0)).ends_with(&["--lock-experts".to_string(), "0".to_string()]));
    assert!(!args(None).contains(&"--lock-experts".to_string()));
    assert_eq!(from_json(&json!({"lock_experts": 200})).lock_experts, Some(100));
    assert_eq!(from_json(&json!({})).lock_experts, None);
}

/// A running server says how far it can grow live: the slider ends there.
#[test]
fn server_plan_limits_the_slider() {
    let f = v02();
    let last = |p: &Value| p["points"].as_array().unwrap().last().unwrap()["context"].as_u64().unwrap();
    let mut p = context_plan("int8", 1, &f, M5_32, false);
    let initial = p.clone();
    merge_server_plan(&mut p, &json!({"family":"muse_glimmer","max_context_fits":65536}));
    assert_eq!(p, initial);
    merge_server_plan(&mut p, &json!({"family":"qwen4","max_context_fits": 270_336, "candidates": []}));
    assert_eq!((last(&p), p["mac_max"].as_u64()), (262_144, Some(262_144)));
    merge_server_plan(&mut p, &json!({"family":"qwen4","max_context_fits": 70_000}));
    assert_eq!((last(&p), p["recommended"].as_u64()), (65_536, Some(65_536)));
    // with the SSD tier it still goes to 1M
    let mut p = context_plan("int8", 1, &f, M5_32, true);
    merge_server_plan(&mut p, &json!({"family":"qwen4","max_context_fits": 270_336}));
    assert_eq!((last(&p), p["mac_max"].as_u64()), (1 << 20, Some(262_144)));
    // another server's answer changes nothing
    let before = p.clone();
    merge_server_plan(&mut p, &json!({"error": "x"}));
    assert_eq!(p, before);
}

/// With several requests at once the server's KV pool is at least 128K (micrinf-server `memory::pool_tokens`):
/// the 64K default is estimated at 128K's memory, one at a time at 64K's; 256K is unchanged.
#[test]
fn shared_pool_estimate() {
    let f = Files::read(None);
    let s = Settings::default();
    assert_eq!((s.max_context, s.max_concurrency), (65536, 4));
    let gb = |s: &Settings| estimate_with(s, &f, M5_32)["total_bytes"].as_u64().unwrap();
    assert_eq!(gb(&s), f.total(131072, "int8"));
    assert_eq!(gb(&Settings { max_concurrency: 1, ..s.clone() }), f.total(65536, "int8"));
    assert!(gb(&s) < 24_000_000_000, "{}", gb(&s));
    let big = Settings { max_context: 262144, ..s.clone() };
    assert_eq!(gb(&big), f.total(262144, "int8"));
    // the slider: 64K and 128K cost the same with 4 at once
    let p = context_plan("int8", 4, &f, M5_32, false);
    let total = |c: u64| {
        let points = p["points"].as_array().unwrap();
        points.iter().find(|x| x["context"] == c).unwrap()["total_bytes"].as_u64().unwrap()
    };
    assert_eq!(total(65_536), total(131_072));
    assert_eq!(pool_tokens(65536, 4, &f, "int8", Some(16_000_000_000)), 65536, "128K does not fit");
}

#[test]
fn estimate_matches_server_calibration() {
    // micrinf-server memory.rs: the larger build (experts 18.3 GB, n-gram tiers 2.5 GB) at 131072 tokens, f16
    // KV, MTP on -> about 29.2 GB measured with capacity-sized raw indexer keys; the per-sequence rings take
    // 0.25 GB off (335 MB of keys, 84 MB of rings)
    let larger = Files {
        experts: 18_274_793_984,
        dense: 3_438_339_040,
        mtp: 887_341_795,
        draft: 0,
        ngram: 2_475_000_128,
        profile: micrinf_models::Family::Qwen4.profile(),
    };
    let e = estimate_with(
        &Settings { kv_cache: "f16".into(), max_context: 131072, ..Settings::default() },
        &larger,
        Mac::default(),
    );
    let gb = e["total_bytes"].as_u64().unwrap() as f64 / 1e9;
    assert!((gb - 28.95).abs() < 0.2, "{gb}");
}

#[test]
fn capture_shortcut_rules() {
    let with = |quick: &str, capture: &str| {
        validate(&Settings { quick_shortcut: quick.into(), capture_shortcut: capture.into(), ..Settings::default() })
    };
    // an older file has none: the default
    assert_eq!(from_json(&json!({"port": 9000})).capture_shortcut, "alt+shift+Digit4");
    // off, on, and both off
    assert!(with("alt+shift+Space", "").is_empty());
    assert!(with("", "alt+shift+Digit4").is_empty());
    assert!(with("", "").is_empty());
    // the same keys twice are refused, on the capture shortcut
    let e = with("alt+shift+Digit4", "alt+shift+Digit4");
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].0, "capture_shortcut");
    // the same checks as the quick panel's: a letter alone is no shortcut
    assert_eq!(with("alt+shift+Space", "Digit4")[0].0, "capture_shortcut");
    assert_eq!(with("alt+shift+Space", "nonsense")[0].0, "capture_shortcut");
}

#[test]
fn the_capture_buttons_are_a_list_of_their_own() {
    use crate::quick::{buttons, default_actions, Action, Kind};
    // a file without the field gets the built-in three
    let s = from_json(&json!({"port": 9000}));
    assert_eq!(s.capture_actions, default_actions(Kind::Capture));
    assert_eq!(buttons(Kind::Capture, &s.capture_actions, "en").len(), 3);
    // the two lists are independent: editing one leaves the other as it was
    let own = |n: &str| Action { id: String::new(), name: n.into(), prompt: "p".into() };
    let s = from_json(&json!({"capture_actions": [own("A")], "quick_actions": []}));
    assert_eq!(s.capture_actions, vec![own("A")]);
    assert!(validate(&s).iter().any(|(f, _)| f == "quick_actions"), "an empty quick list is refused");
    assert!(!validate(&s).iter().any(|(f, _)| f == "capture_actions"));
    let s = from_json(&json!({"capture_actions": [own("A")]}));
    assert_eq!(s.quick_actions, default_actions(Kind::Selection));
    assert!(validate(&s).is_empty());
    // 1 to 4 buttons, each with a name and a request
    let with = |a: Vec<Action>| validate(&Settings { capture_actions: a, ..Settings::default() });
    assert!(with(vec![]).iter().any(|(f, _)| f == "capture_actions"));
    assert!(with(vec![own("1"), own("2"), own("3"), own("4")]).is_empty());
    assert!(with(vec![own("1"), own("2"), own("3"), own("4"), own("5")]).iter().any(|(f, _)| f == "capture_actions"));
    assert!(!with(vec![Action { name: "x".into(), ..Action::default() }]).is_empty());
    // the built-in buttons follow the language; an edited one and one of your own stay as typed
    let mut a = default_actions(Kind::Capture);
    a[1].prompt = "한 줄로.".into();
    a[2] = own("Mine");
    let b = buttons(Kind::Capture, &a, "ko");
    assert_eq!((b[0].0.as_str(), b[1].1.as_str(), b[2].0.as_str()), ("번역", "한 줄로.", "Mine"));
    assert_eq!(buttons(Kind::Capture, &a, "en")[0].0, "Translate");
    // the requests of the page are texts: removing or editing a button later does not change a follow-up
    let turn = json!({"request": b[1].1, "answer": "A"});
    a.remove(1);
    assert_eq!(crate::quick::capture::request_of(&turn).as_deref(), Some("한 줄로."));
}

/// There is no OCR model folder setting: the models live in the models folder. A key of an earlier build in app.json
/// is ignored without an error and is not written again.
#[test]
fn an_old_ocr_dir_key_is_ignored() {
    let old = json!({"port": 9000, "ocr_dir": "/nonexistent-micrinf-ocr"});
    let s = from_json_with(&old, "korean");
    assert_eq!(s.port, 9000);
    assert!(validate(&s).is_empty(), "{:?}", validate(&s));
    assert!(serde_json::to_value(&s).unwrap().get("ocr_dir").is_none());
    assert!(serde_json::from_value::<Settings>(old).is_ok());
}

/// The OCR model folder in the models directory is not a chat model: the model table's "other models" and the model
/// choices of a models folder (a temporary one, never the user's) do not list it, however complete it looks.
#[test]
fn the_ocr_folder_is_not_listed_as_a_chat_model() {
    let models = std::env::temp_dir().join(format!("micrinf-ocr-listing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&models);
    let ocr = models.join(micrinf_models::ocr::FOLDER);
    for f in ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"]
        .iter()
        .chain(micrinf_models::ocr::FILES)
    {
        std::fs::create_dir_all(ocr.join(f).parent().unwrap()).unwrap();
        std::fs::write(ocr.join(f), b"x").unwrap();
    }
    assert!(other_models(&models).is_empty());
    assert_eq!(model_in(&models, None), None);
    let choices = crate::server::daemon::model_choices_in(&models, None).to_string();
    assert!(!choices.contains(micrinf_models::ocr::FOLDER), "{choices}");
    let _ = std::fs::remove_dir_all(&models);
}

/// The OCR switch: on by default and in a file without it; off is kept; the form's save does not undo it.
#[test]
fn ocr_switch() {
    assert!(Settings::default().ocr_enabled);
    let read = |text: &str| from_json(&serde_json::from_str(text).unwrap());
    assert!(read(r#"{"port": 9000}"#).ocr_enabled);
    assert!(!read(r#"{"ocr_enabled": false}"#).ocr_enabled);
    let off = Settings { ocr_enabled: false, ..Settings::default() };
    let text = serde_json::to_string(&off).unwrap();
    assert!(!read(&text).ocr_enabled);
}

/// Muse Glimmer has a context size of its own (256K at first): choosing one for it leaves the other models' as it is.
#[test]
fn muse_has_its_own_context() {
    let read = |text: &str| from_json_with(&serde_json::from_str(text).unwrap(), "korean");
    let d = std::env::temp_dir().join(format!("micrinf-muse-context-{}", std::process::id()));
    let (muse, other) = (d.join("muse"), d.join("other"));
    std::fs::create_dir_all(&muse).unwrap();
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(muse.join("config.json"), r#"{"model_type": "muse_glimmer"}"#).unwrap();
    let mut s = read(r#"{"max_context": 131072}"#);
    assert_eq!((s.context(Some(&muse)), s.context(Some(&other))), (262_144, 131_072));
    let arg = |s: &Settings, m: &Path| serve_args(s, m)[..2].join(" ");
    assert_eq!((arg(&s, &muse), arg(&s, &other)), ("--max-context 0".into(), "--max-context 131072".into()));
    s.speculate = "mtp".into();
    assert!(!serve_args(&s, &muse).contains(&"--speculate".into()));
    assert_eq!(effective_speculate(&s, Some(&muse)), "off");
    std::fs::create_dir_all(muse.join("dflash2")).unwrap();
    std::fs::write(muse.join("dflash2/config.json"), "{}").unwrap();
    std::fs::write(muse.join("dflash2/model.safetensors"), "x").unwrap();
    assert_eq!(effective_speculate(&s, Some(&muse)), "dflash2");
    s.set_context(Some(&muse), 262_144);
    assert_eq!(arg(&s, &muse), "--max-context 262144");
    s.set_context(Some(&muse), 65_536);
    assert_eq!(
        (s.contexts["muse_glimmer"], s.max_context, arg(&s, &muse)),
        (65_536, 131_072, "--max-context 65536".into())
    );
    // the settings' model decides when none is named; a server started with them does not differ from them
    s.model_dir = Some(muse.display().to_string());
    assert_eq!(s.context(None), 65_536);
    assert_eq!(Applied::from_settings(&s, &muse).differs(&s), Vec::<&str>::new());
    assert_eq!(read(r#"{"contexts": {"muse_glimmer": 9999999}}"#).contexts["muse_glimmer"], 1 << 20);
    // a family this version does not know stays in the file as it is, and a file without the entry gives the default
    let kept = read(r#"{"contexts": {"later_family": 5000}}"#);
    assert_eq!(kept.contexts["later_family"], 5000);
    assert_eq!(kept.context(Some(&muse)), 262_144);
    assert_eq!(Settings::context_field(micrinf_models::Family::MuseGlimmer), "contexts.muse_glimmer");
    // the plan carries the size the server starts with, also when nothing is saved (the page reads it, not 64K)
    let fresh = read("{}");
    let mac32 = Mac { working_set: Some(26_800_000_000), physical: Some(32 << 30), wire_limit: None };
    let files = Files::for_settings(&fresh, Some(&muse));
    assert_eq!(files.gpu(2048, "f16") - files.gpu(2048, "int8"), (13_312 - 6_760) * 2048);
    let p = context_plan_of(&fresh, &files, mac32);
    assert_eq!(
        (p["field"].as_str(), p["current"].as_u64(), p["ssd_tier"].as_bool()),
        (Some("contexts.muse_glimmer"), Some(262_144), Some(false))
    );
    let q = context_plan_of(&fresh, &Files::for_settings(&fresh, Some(&other)), mac32);
    assert_eq!(
        (q["field"].as_str(), q["current"].as_u64(), q["ssd_tier"].as_bool()),
        (Some("max_context"), Some(65_536), Some(true))
    );
    // the slider goes to 1M (the model's own limit; these test weights are small) and recommends 256K on a 32 GB Mac
    let files = Files::for_settings(&s, Some(&muse));
    let mac = Mac { working_set: Some(26_800_000_000), physical: Some(32 << 30), wire_limit: None };
    let plan = context_plan("int8", 1, &files, mac, false);
    assert_eq!((plan["recommended"].as_u64(), plan["mac_max"].as_u64()), (Some(262_144), Some(1 << 20)));
    std::fs::remove_dir_all(&d).unwrap();
}
