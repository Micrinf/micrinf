//! Things that must not change an output: resizing the context, reading ahead, the start-up measurement.
//!
//! Live context resizing on the real model (`MetalBackend::resize`, engine/resize.rs): greedy output after resizing
//! equals greedy output of an engine loaded with that capacity, and the bounds are enforced (two engines, one after
//! the other).
//!
//! Reading a chunk's embedding and n-gram rows ahead never changes an output, however far the reading is when the chunk
//! starts: the same logits, bit for bit, without it, after it has finished, and from the reading of a longer chunk.
//!
//! The start-up measurement of the verify passes (engine/sums.rs) leaves no trace: prompts, decode steps and tree passes
//! after it give the same logits, bit for bit, as an engine that has not measured.
use crate::greedy;
use micrinf_engine_metal::backend::{From, MetalBackend};
use micrinf_engine_metal::qwen4::run::{Engine, EngineOpts};

const SMALL: usize = 4096;

const LARGE: usize = 8192;

fn gen(b: &mut MetalBackend, ids: &[u32], n: u32) -> Vec<u32> {
    let mut out = Vec::new();
    b.generate(From::Live, ids, n, &greedy(), None, &mut |ev| {
        if let micrinf_engine_metal::backend::GenEvent::Token(t) = ev {
            out.push(t)
        }
    })
    .unwrap();
    out
}

/// What one run produced: the first reply, the reply after the (possible) resize, the same from a slot saved before
/// it, the reply after shrinking.
#[derive(Debug, PartialEq)]
struct Run {
    first: Vec<u32>,
    second: Vec<u32>,
    from_slot: Vec<u32>,
    third: Vec<u32>,
}

fn run(model: &std::path::Path, capacity: usize, resize: bool) -> Run {
    let mut o = EngineOpts::new(model);
    o.capacity = capacity;
    o.mtp = 1;
    let mut b = MetalBackend::spawn(o).unwrap();
    // 2500 tokens: past the sparse-attention threshold (2051) and over two prefill chunks
    let prompt: Vec<u32> = (0..2500u32).map(|i| 1000 + (i * 7919) % 20000).collect();
    let first = gen(&mut b, &prompt, 8);
    // live = prompt + the reply but its last token (fed next)
    let live = prompt.len() + first.len() - 1;
    b.save("s").unwrap();
    if resize {
        let r = b.resize(LARGE).unwrap();
        assert_eq!((r.capacity, r.kept), (LARGE, live));
        println!("resized {SMALL} -> {LARGE} in {:.2} s", r.seconds);
    }
    let second = gen(&mut b, &first[first.len() - 1..], 64);
    b.load("s").unwrap();
    let from_slot = gen(&mut b, &first[first.len() - 1..], 64);
    let live = live + from_slot.len();
    if resize {
        // below the live length (capacities are multiples of 2048): refused, nothing changes
        assert!(b.resize(2048).is_err());
        let r = b.resize(live + 1).unwrap();
        assert_eq!((r.capacity, r.kept), (SMALL, live));
    }
    let third = gen(&mut b, &from_slot[from_slot.len() - 1..], 32);
    Run { first, second, from_slot, third }
}

#[test]
fn resize_keeps_greedy_output() {
    let Some(model) = crate::model() else { return };
    let reference = run(&model.dir, LARGE, false);
    let resized = run(&model.dir, SMALL, true);
    println!("reference {:?}\nresized   {:?}", reference.second, resized.second);
    assert_eq!(reference.second, reference.from_slot);
    assert_eq!(reference, resized);
}

#[test]
fn reading_ahead_never_changes_the_logits() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 8192;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    let ids: Vec<u32> = (0..3000u32).map(|i| 1000 + (i * 7919 + 104729) % 20000).collect();
    // one long chunk, one of a length of its own, two chunks. The outputs must not depend on how far the reading is
    // when the chunk starts (the chunk waits for it): just started, or finished (given time, for a longer chunk)
    for n in [2048, 1700, 2500] {
        let mut want: Option<Vec<u32>> = None;
        for (how, ahead, wait) in [
            ("not read ahead", 0, 0),
            ("read ahead, still running", n, 0),
            ("read for a longer chunk, finished", n + 300, 1500),
        ] {
            e.reset();
            if ahead > 0 {
                e.prefill_soon(&[], &ids[..ahead], 0);
                std::thread::sleep(std::time::Duration::from_millis(wait));
            }
            e.prefill(&ids[..n], &mut |_, _| {}).unwrap();
            let got: Vec<u32> = e.logits().iter().map(|x| x.to_bits()).collect();
            let same = want.get_or_insert_with(|| got.clone()) == &got;
            assert!(same, "{n} tokens, {how}: other logits than without reading ahead");
            e.drop_read_ahead();
        }
    }
}

#[test]
fn the_measurement_leaves_no_trace() {
    let Some(model) = crate::model() else { return };
    let run = |measure: bool| {
        let mut o = EngineOpts::new(&model.dir);
        o.capacity = 8192;
        o.mtp = 0;
        let mut e = Engine::new(&o).unwrap();
        e.enable_tree().unwrap();
        if measure {
            let ms = e.measure_sums().unwrap().expect("a measurement");
            assert!(ms.cores.iter().chain(&ms.mixed).all(|&x| x > 0.0), "{ms:?}");
            assert_eq!(e.pos, 0);
        }
        let mut out: Vec<Vec<f32>> = Vec::new();
        for n in [40, 2300u32] {
            // (the first prompt finds the engine as the measurement left it)
            if !out.is_empty() {
                e.reset();
            }
            let ids: Vec<u32> = (0..n).map(|i| 1000 + (i * 7919) % 20000).collect();
            let mut t = e.prefill(&ids, &mut |_, _| {}).unwrap().step.token;
            out.push(e.logits());
            for _ in 0..3 {
                t = e.step(t).unwrap().token;
                out.push(e.logits());
            }
            e.spec_verify_tree(&[t, 1001, 1002, 1003], &[-1, 0, 1, 0]).unwrap();
            out.extend((0..4).map(|r| e.spec_logits(r)));
            e.spec_commit_tree(&[0]).unwrap();
        }
        out
    };
    let (a, b) = (run(false), run(true));
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()), "logits {i} differ after the measurement");
    }
}
