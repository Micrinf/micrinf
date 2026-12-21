//! Beyond-RAM sequences and the ring of the indexer keys.
//!
//! Beyond-RAM sequences (engine/longseq.rs) against the normal path, on one engine:
//! - the long prefill (K / V streamed through the window and the SSD file) gives the same logits as the normal
//!   prefill, bit for bit, and with every page resident the relaxed decode gives the same greedy tokens and logits;
//! - with a pool smaller than the context (10,000 tokens in 8,192 rows) the decode runs (relaxed) and the file is deleted at the end;
//! - a live conversation moved to the SSD (`long_begin_from_live`) continues exactly (pool large enough);
//! - save / resume continues exactly.
//!
//! The raw indexer keys live in a per-sequence ring of `kv::IK_RING` (8192) rows: a light checkpoint taken in the
//! middle of an indexer group, restored after the ring has wrapped over that group's rows (the live KV reused, as the
//! server's prefix cache does), continues exactly like a fresh run of the same prefix.
use crate::prompt;
use micrinf_engine_metal::qwen4::context::longseq::LongOpts;
use micrinf_engine_metal::qwen4::context::IK_RING;
use micrinf_engine_metal::qwen4::run::{Engine, EngineOpts};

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
    let Some(model) = crate::model() else { return };
    let dir = std::env::temp_dir().join(format!("micrinf-longseq-test-{}", std::process::id()));
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 8192;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    let a = prompt(5000, 1);
    // reference: the normal path
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let l0 = bits(&e);
    let want = decode(&mut e, st.step.token, 24);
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
    let b2 = prompt(1001, 3);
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

    // 3. a context larger than the pool: runs (relaxed), tokens reported
    let big = prompt(10000, 2);
    e.long_begin(LongOpts::new(dir.clone(), 65536)).unwrap();
    let t = std::time::Instant::now();
    let st = e.prefill(&big, &mut |_, _| {}).unwrap();
    let pf = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let out = decode(&mut e, st.step.token, 32);
    let s = e.long().unwrap().stats.clone();
    eprintln!(
        "10K tokens in an 8K pool: prefill {pf:.1} s, decode {:.1} tok/s, {:.1} pages read / step, dropped {:.2} %",
        32.0 / t.elapsed().as_secs_f64(),
        s.loads as f64 / s.steps as f64,
        100.0 * s.dropped / s.steps as f64
    );
    assert_eq!(out.0.len(), 33);
    e.long_end();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Several sequences (v0.2.1): a conversation of sequence 0 whose KV pages are not in order (sequence 1 took the
/// first ones) moves to the SSD once sequence 1 has released its pages, and continues exactly; while it is long no
/// other sequence can be selected; afterwards the pool is free again.
#[test]
fn long_sequence_beside_other_sequences() {
    let Some(model) = crate::model() else { return };
    let dir = std::env::temp_dir().join(format!("micrinf-longseq2-test-{}", std::process::id()));
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 2;
    let mut e = Engine::new(&o).unwrap();
    let a = prompt(5000, 1);
    // reference: sequence 0 alone
    e.select(0).unwrap();
    assert!(e.reserve(a.len() + 64).unwrap());
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let want = decode(&mut e, st.step.token, 24);
    e.release();

    // sequence 1 takes the first pages, then sequence 0 reads the same prompt into later ones
    e.select(1).unwrap();
    let c = prompt(1000, 5);
    assert!(e.reserve(c.len() + 64).unwrap());
    e.prefill(&c, &mut |_, _| {}).unwrap();
    e.select(0).unwrap();
    assert!(e.reserve(a.len() + 64).unwrap());
    let st = e.prefill(&a, &mut |_, _| {}).unwrap();
    let first = decode(&mut e, st.step.token, 8);
    assert_eq!(first.0, want.0[..9], "paged sequence differs");
    // not while sequence 1 holds pages
    assert!(e.long_begin_from_live(LongOpts::new(dir.clone(), 65536)).is_err());
    e.select(1).unwrap();
    e.release();
    e.select(0).unwrap();
    e.long_begin_from_live(LongOpts::new(dir.clone(), 65536)).unwrap();
    assert!(e.select(1).is_err(), "another sequence selected beside a long one");
    let rest = decode(&mut e, *first.0.last().unwrap(), 16);
    let mut joined = first.0.clone();
    joined.extend(&rest.0[1..]);
    assert_eq!(joined, want.0, "moved conversation differs");
    assert_eq!(e.pool().long, Some(0));
    e.long_end();
    let p = e.pool();
    assert_eq!((p.long, p.free_rows), (None, p.capacity), "pool not free after the long sequence");
    e.select(1).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Logits steps that differ (bitwise) between two decodes.
fn diff(a: &[Vec<u32>], b: &[Vec<u32>]) -> Vec<usize> {
    a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect()
}

#[test]
fn checkpoint_restored_after_the_ring_wrapped() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 12288;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    // p = 2 mod 4: the checkpoint's last group is incomplete (its 2 raw keys must survive the wrap)
    let p = 2302;
    let ids = prompt(p + IK_RING + 16, 0);
    // reference: never leaving the state; then checkpoint at p, `extra` more tokens, restore, decode: 0 (control),
    // 100 (inside the ring), 8192 + 16 (the ring wraps over the checkpoint's incomplete group). All bit-identical.
    let mut runs = Vec::new();
    let f0 = e.prefill(&ids[..p], &mut |_, _| {}).unwrap().step.token;
    runs.push((usize::MAX, decode(&mut e, f0, 24)));
    let mut first = Some(f0);
    for extra in [0, 100, IK_RING + 16] {
        e.reset();
        let f = e.prefill(&ids[..p], &mut |_, _| {}).unwrap().step.token;
        assert_eq!(*first.get_or_insert(f), f);
        let cp = e.snapshot_state();
        if extra > 0 {
            e.prefill(&ids[p..p + extra], &mut |_, _| {}).unwrap();
        }
        e.restore_state(&cp, None).unwrap();
        runs.push((extra, decode(&mut e, f, 24)));
    }
    let want = &runs[0].1;
    let mut bad = Vec::new();
    for (extra, got) in &runs[1..] {
        let d = diff(&got.1, &want.1);
        eprintln!("extra {extra}: tokens equal {}; logits differ at steps {d:?}", got.0 == want.0);
        if got.0 != want.0 || !d.is_empty() {
            bad.push(*extra);
        }
    }
    assert!(bad.is_empty(), "restores that differ from the uninterrupted run: extra {bad:?}");
}
