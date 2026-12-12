//! Live context resizing on the real model (`MetalBackend::resize`, engine/resize.rs): greedy output after resizing
//! equals greedy output of an engine loaded with that capacity, and the bounds are enforced (two engines, one after
//! the other).

use micrinf_engine_metal::backend::{From, MetalBackend, Sampling};
use micrinf_engine_metal::engine::EngineOpts;

const SMALL: usize = 4096;
const LARGE: usize = 8192;

fn greedy() -> Sampling {
    Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}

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
    if crate::common::gpu().is_none() {
        return;
    }
    let Some(model) = crate::model() else { return };
    let reference = run(&model.dir, LARGE, false);
    let resized = run(&model.dir, SMALL, true);
    println!("reference {:?}\nresized   {:?}", reference.second, resized.second);
    assert_eq!(reference.second, reference.from_slot);
    assert_eq!(reference, resized);
}
