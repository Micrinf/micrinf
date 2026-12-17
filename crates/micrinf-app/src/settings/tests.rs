use super::*;

#[test]
fn defaults_validate_and_args() {
    let s = Settings::default();
    assert!(validate(&s).is_empty(), "{:?}", validate(&s));
    assert_eq!(
        serve_args(&s, Path::new("/nonexistent/m")),
        ["--max-context", "65536", "--kv-cache", "int8", "--port", "8484", "--max-concurrency", "4"]
    );
    assert_eq!(from_json(&json!({})).idle_unlock_minutes, 10);
    let off = Settings { idle_unlock_minutes: 0, ..Settings::default() };
    assert!(serve_args(&off, Path::new("/nonexistent")).windows(2).any(|w| w == ["--idle-unlock-minutes", "0"]));
    assert!(s.menubar_with_cli && s.auto_compact);
    assert_eq!(s.quick_shortcut, crate::quick::hotkey::DEFAULT);
    assert_eq!(s.quick_actions, crate::quick::default_actions());
    let s2 = Settings { api_key: "k".into(), max_concurrency: 1, ..s.clone() };
    assert_eq!(
        serve_args(&s2, Path::new("/nonexistent/m")),
        ["--max-context", "65536", "--kv-cache", "int8", "--port", "8484", "--api-key", "k", "--max-concurrency", "1"]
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
    assert!(f.gpu(0, "int8") > f.experts + f.dense + f.lm4 + f.mtp - 1);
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
    assert_eq!(explicit(r#"{"port": 9000}"#), Some(9000));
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
const M5_32: Mac = Mac { working_set: Some(26_800_603_136), physical: Some(32 << 30) };

#[test]
fn ssd_tier_options() {
    let f = Files::read(None);
    let tier = |c: usize| context_option_tier(c, 1, "int8", &f, M5_32, true);
    // sizes that fit are unchanged; 512K and 1M fit with a RAM pool and say so
    assert!(tier(131072)["ssd"].is_null());
    for c in [524288usize, 1 << 20] {
        let o = tier(c);
        assert_eq!(o["fits"], true, "{c}");
        let pool = o["ssd"]["pool"].as_u64().unwrap() as usize;
        assert!((32768..c).contains(&pool), "{c}: {pool}");
        assert_eq!(o["ssd"]["disk_bytes"], 10 * 4 * 272 * c as u64);
        assert!(!context_option(c, 1, "int8", &f, M5_32)["fits"].as_bool().unwrap());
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
        dense: 3_277_197_792,
        lm4: 161_141_248,
        mtp: 887_341_795,
        draft: 0,
        ngram: 412_500_128,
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

/// The Settings choices on a 32 GB M5 with the published model: the extra memory compared with the default (64K)
/// and the caution for the sizes that do not fit (512K needs 36 GB, 1M 48 GB), and the largest for this Mac (288K);
/// a custom size typed as text gets the same.
#[test]
fn context_plan_per_option() {
    let f = v02();
    let p = context_plan("int8", 1, &f, M5_32, Some("300K"));
    let o = p["options"].as_array().unwrap();
    let ctx: Vec<u64> = o.iter().map(|x| x["context"].as_u64().unwrap()).collect();
    assert_eq!(ctx, [65536, 131072, 262144, 524288, 1 << 20]);
    let per_token = (12_608 + 2048 + 1 + 8) as i64;
    let extra = |x: &Value| x["extra_bytes"].as_i64().unwrap();
    assert_eq!(extra(&o[0]), 0);
    assert_eq!(extra(&o[1]), per_token * 65536); // about 1.1 GB
    assert_eq!(extra(&o[4]), per_token * ((1 << 20) - 65536)); // about 17.0 GB
    let fit = |x: &Value| (x["fits"].as_bool().unwrap(), x["tight"].as_bool().unwrap(), x["needs_gb"].as_u64());
    assert_eq!(fit(&o[0]), (true, false, None));
    assert_eq!(fit(&o[1]), (true, false, None));
    // 256K fits since the raw indexer keys are per-sequence rings (it needed a 36 GB Mac before)
    assert_eq!(fit(&o[2]), (true, true, None));
    assert_eq!(fit(&o[3]), (false, false, Some(36)));
    assert_eq!(fit(&o[4]), (false, false, Some(48)));
    assert_eq!(p["physical_gb"], 32);
    let max = p["max_fits"].as_u64().unwrap();
    assert!((294_912..294_912 + 8192).contains(&max), "{max}");
    // "Max for this Mac": rounded down to 16K (240K before the indexer key rings)
    assert_eq!(p["mac_max"], 294_912);
    assert!(context_plan("int8", 1, &f, Mac::default(), None)["mac_max"].is_null());
    // custom: parsed and estimated like the others
    assert_eq!(p["custom"]["context"], 307_200);
    assert_eq!(fit(&p["custom"]), (false, false, Some(36)));
    assert_eq!(context_plan("int8", 1, &f, M5_32, Some("1M"))["custom"]["context"], 1 << 20);
    let c = context_plan("int8", 1, &f, M5_32, Some("180K"))["custom"].clone();
    assert_eq!((c["context"].as_u64(), fit(&c)), (Some(184_320), (true, false, None)), "{c}");
    // less than 1 GB of the GPU working set to spare: tight
    let c = context_plan("int8", 1, &f, M5_32, Some("250000"))["custom"].clone();
    assert_eq!((c["context"].as_u64(), fit(&c)), (Some(250_000), (true, true, None)), "{c}");
    // just below the largest size that fits: tight
    let c = context_plan("int8", 1, &f, M5_32, Some(&max.to_string()))["custom"].clone();
    assert_eq!(fit(&c), (true, true, None));
    // smaller than the default: less memory
    assert!(extra(&context_plan("int8", 1, &f, M5_32, Some("32K"))["custom"]) < 0);
    // out of range or not a size
    let p = context_plan("int8", 1, &f, M5_32, Some("2M"));
    assert!(p["custom"].is_null() && p["custom_error"].is_string());
    assert!(context_plan("int8", 1, &f, M5_32, Some("lots"))["custom_error"].is_string());
    assert!(context_plan("int8", 1, &f, M5_32, None)["custom"].is_null());
    // a 64 GB Mac holds them all
    let m64 = Mac { working_set: Some(51_539_607_552), physical: Some(64 << 30) };
    let p = context_plan("int8", 1, &f, m64, None);
    assert!(p["options"].as_array().unwrap().iter().all(|x| x["fits"] == true), "{p}");
}

/// With a server running, its plan replaces the app's figures: here a live change to 256K fits (tight) and 512K
/// does not, though the app's start-up estimate says otherwise for 256K; "Max for this Mac" follows the server's.
#[test]
fn server_plan_replaces_the_estimate() {
    let f = v02();
    let mut p = context_plan("int8", 1, &f, M5_32, Some("300K"));
    let cand = |n: u64, total: u64, peak: u64, fits: bool| json!({"max_context": n, "total_bytes": total, "gpu_bytes": total - 900_000_000, "peak_bytes": peak, "fits": fits});
    let server = json!({
        "max_context": 131072, "kv_cache": "int8", "mtp": true, "available_bytes": 25_300_000_000u64,
        "max_context_fits": 270336,
        "candidates": [cand(65536, 22_900_000_000, 22_000_000_000, true),
                       cand(131072, 24_000_000_000, 23_100_000_000, true), cand(262144, 25_800_000_000, 24_900_000_000, true),
                       cand(524288, 30_000_000_000, 29_500_000_000, false), cand(1 << 20, 39_000_000_000, 38_500_000_000, false),
                       cand(307200, 26_400_000_000, 25_500_000_000, false)],
    });
    merge_server_plan(&mut p, &server);
    let o = p["options"].as_array().unwrap();
    let fit = |x: &Value| (x["fits"].as_bool().unwrap(), x["tight"].as_bool().unwrap(), x["needs_gb"].as_u64());
    assert_eq!(o[2]["extra_bytes"], 2_900_000_000i64);
    assert_eq!(fit(&o[0]), (true, false, None));
    assert_eq!(fit(&o[1]), (true, false, None));
    assert_eq!(fit(&o[2]), (true, true, None));
    assert_eq!(fit(&o[3]), (false, false, Some(36)));
    assert_eq!(fit(&p["custom"]), (false, false, Some(36)));
    assert_eq!((p["max_fits"].as_u64(), p["source"].as_str()), (Some(270336), Some("server")));
    assert_eq!(p["mac_max"], 262_144);
    // an answer without candidates (another server) changes nothing
    let mut q = context_plan("int8", 1, &f, M5_32, None);
    let before = q.clone();
    merge_server_plan(&mut q, &json!({"error": "x"}));
    assert_eq!(q, before);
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
    // the Settings choices: 64K and 128K cost the same with 4 at once; extra memory counts from the default's pool
    let p = context_plan("int8", 4, &f, M5_32, None);
    assert_eq!(p["options"][0]["total_bytes"], p["options"][1]["total_bytes"]);
    assert_eq!(p["options"][1]["extra_bytes"], 0);
    assert_eq!(pool_tokens(65536, 4, &f, "int8", Some(16_000_000_000)), 65536, "128K does not fit");
}

#[test]
fn estimate_matches_server_calibration() {
    // micrinf-server memory.rs: the larger build (experts 18.3 GB, n-gram tiers 2.5 GB) at 131072 tokens, f16
    // KV, MTP on -> about 29.2 GB measured with capacity-sized raw indexer keys; the per-sequence rings take
    // 0.25 GB off (335 MB of keys, 84 MB of rings)
    let larger = Files {
        experts: 18_274_793_984,
        dense: 3_277_197_792,
        lm4: 161_141_248,
        mtp: 887_341_795,
        draft: 0,
        ngram: 2_475_000_128,
    };
    let e = estimate_with(
        &Settings { kv_cache: "f16".into(), max_context: 131072, ..Settings::default() },
        &larger,
        Mac::default(),
    );
    let gb = e["total_bytes"].as_u64().unwrap() as f64 / 1e9;
    assert!((gb - 28.95).abs() < 0.2, "{gb}");
}
