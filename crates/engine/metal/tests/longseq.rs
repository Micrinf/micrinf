//! Beyond-RAM sequences (engine/longseq.rs) against the normal path, on one engine:
//! - the long prefill (K / V streamed through the window and the SSD file) gives the same logits as the normal
//!   prefill, bit for bit, and with every page resident the relaxed decode gives the same greedy tokens and logits;
//! - with a pool smaller than the context the decode runs (relaxed) and the file is deleted at the end;
//! - a live conversation moved to the SSD (`long_begin_from_live`) continues exactly (pool large enough);
//! - save / resume continues exactly.
//!
//! Loads the model, so it runs only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test longseq -- --nocapture
use micrinf_engine_metal::engine::longseq::LongOpts;
use micrinf_engine_metal::engine::{Engine, EngineOpts};

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

fn bits(e: &Engine) -> Vec<u32> {
    e.logits().iter().map(|x| x.to_bits()).collect()
}

fn decode(e: &mut Engine, first: u32, n: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let (mut out, mut lg) = (vec![first], Vec::new());
    for _ in 0..n {
        out.push(e.step(*out.last().unwrap()).unwrap().token);
        lg.push(bits(e));
    }
    (out, lg)
}

/// Tokens and logits bit for bit; on a mismatch the first differing step and its largest logit difference.
fn same(a: &(Vec<u32>, Vec<Vec<u32>>), b: &(Vec<u32>, Vec<Vec<u32>>), what: &str) {
    if a == b {
        return;
    }
    let k = a.1.iter().zip(&b.1).position(|(x, y)| x != y).unwrap_or(0);
    let d =
        a.1[k].iter().zip(&b.1[k]).map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs()).fold(0f32, f32::max);
    panic!("{what} differs: tokens {:?} vs {:?}; first logits difference at step {k}, max |diff| {d}", a.0, b.0);
}

#[test]
fn long_sequence_matches_the_normal_path() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return;
    };
    let dir = std::env::temp_dir().join(format!("micrinf-longseq-test-{}", std::process::id()));
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    let a = prompt(9000, 1);
    // reference: the normal path
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let l0 = bits(&e);
    let want = decode(&mut e, st.step.token, 24);
    let cp_ref = e.snapshot_state();
    let _ = cp_ref;
    e.reset();

    // 1. long prefill (two calls) + decode with every page resident: identical
    e.long_begin(LongOpts::new(dir.clone(), 65536)).unwrap();
    e.prefill(&a[..4096], &mut |_, _| {}).unwrap(); // (a chunk boundary: the DeltaNet 16-row blocks stay aligned)
    let st = e.prefill(&a[4096..], &mut |_, _| {}).unwrap();
    assert_eq!(bits(&e), l0, "long prefill logits differ");
    assert_eq!(st.step.token, want.0[0]);
    let got = decode(&mut e, st.step.token, 24);
    assert_eq!(got.0, want.0, "greedy tokens differ");
    same(&got, &want, "resident decode");
    // the probe step after a restore is neutral; save / resume continues exactly
    let sp = dir.join("saved");
    e.long_save(&sp).unwrap();
    let cp = e.snapshot_state();
    let more = decode(&mut e, *got.0.last().unwrap(), 8);
    e.restore_state(&cp, None).unwrap();
    let more_probe = decode(&mut e, *got.0.last().unwrap(), 8);
    same(&more_probe, &more, "after a restore (probe step)");
    e.long_end();
    let pos = e.long_resume(LongOpts::new(dir.clone(), 65536), &sp).unwrap();
    assert_eq!(pos, a.len() + 24);
    let again = decode(&mut e, *got.0.last().unwrap(), 8);
    same(&again, &more, "resumed sequence");
    e.long_end();

    // 2. a live conversation moved to the SSD continues exactly
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let first = decode(&mut e, st.step.token, 8);
    e.long_begin_from_live(LongOpts::new(dir.clone(), 65536)).unwrap();
    let rest = decode(&mut e, *first.0.last().unwrap(), 16);
    let mut joined = first.0.clone();
    joined.extend(&rest.0[1..]);
    assert_eq!(joined, want.0, "moved conversation differs");
    let file_count = || {
        std::fs::read_dir(&dir)
            .map(|d| {
                d.filter(|f| f.as_ref().is_ok_and(|f| f.file_name().to_string_lossy().starts_with("micrinf-long-")))
                    .count()
            })
            .unwrap_or(0)
    };
    assert_eq!(file_count(), 1);
    e.long_end();
    assert_eq!(file_count(), 0, "sequence file not deleted");

    // 2b. a follow-up prompt after decode steps (the decode-written rows of the incomplete page reach the file before
    // the prefill reads it): identical to the normal path
    let b2 = prompt(3001, 3);
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let d1 = decode(&mut e, st.step.token, 7);
    let st = e.prefill(&b2, &mut |_, _| {}).unwrap();
    let ref2 = (bits(&e), decode(&mut e, st.step.token, 8));
    e.reset();
    e.long_begin(LongOpts::new(dir.clone(), 65536)).unwrap();
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    assert_eq!(decode(&mut e, st.step.token, 7), d1);
    let st = e.prefill(&b2, &mut |_, _| {}).unwrap();
    assert_eq!(bits(&e), ref2.0, "follow-up prefill logits differ");
    same(&decode(&mut e, st.step.token, 8), &ref2.1, "follow-up decode");
    e.long_end();

    // 3. a context 4x the pool: runs (relaxed), tokens reported
    let big = prompt(60000, 2);
    e.long_begin(LongOpts::new(dir.clone(), 65536)).unwrap();
    let t = std::time::Instant::now();
    let st = e.prefill(&big, &mut |_, _| {}).unwrap();
    let pf = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let out = decode(&mut e, st.step.token, 32);
    let s = e.long().unwrap().stats.clone();
    eprintln!(
        "60K tokens in a 16K pool: prefill {pf:.1} s, decode {:.1} tok/s, {:.1} pages read / step, dropped {:.2} %",
        32.0 / t.elapsed().as_secs_f64(),
        s.loads as f64 / s.steps as f64,
        100.0 * s.dropped / s.steps as f64
    );
    assert_eq!(out.0.len(), 33);
    e.long_end();
    let _ = std::fs::remove_dir_all(&dir);
}
