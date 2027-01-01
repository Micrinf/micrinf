//! Muse Glimmer on the real model: run only with `MICRINF_TEST_MUSE_MODEL=<model folder>` (the Mac edition's folder, with
//! or without the CUDA edition's `cuda/`), one check at a time:
//!   MICRINF_TEST_MUSE_MODEL=<folder> cargo test --release -p micrinf-engine-cuda --test model muse:: -- --nocapture
//! Speculative decoding (the DFlash2 draft, trees and prompt lookup) must give plain greedy decoding's tokens; a
//! generation from the snapshot of the last prompt must give what the whole prompt gives from the start; a prompt
//! read in work units must give what it gives whole.
use micrinf_engine_cuda::backend::{CudaBackend, From, GenEvent, Quota, RunOut};
use micrinf_engine_cuda::engine::EngineOpts;

use crate::common::{agree, gen, greedy, lock, prompt, Held};

fn muse(draft: bool, capacity: usize) -> Option<(Held, CudaBackend)> {
    let Some(dir) = std::env::var_os("MICRINF_TEST_MUSE_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MUSE_MODEL not set");
        return None;
    };
    let held = lock();
    let dir = std::path::PathBuf::from(dir);
    let mut o = EngineOpts::new(&dir);
    o.capacity = capacity;
    o.capacity_auto = false;
    o.dflash = if draft { Some(dir.join("dflash2")) } else { None };
    Some((held, CudaBackend::spawn(o).unwrap()))
}

/// A prompt of text-like tokens with a repeated stretch (prompt lookup finds it).
fn text_prompt() -> Vec<u32> {
    let mut p = prompt(600, 3);
    let copy: Vec<u32> = p[100..260].to_vec();
    p.extend_from_slice(&copy);
    p
}

#[test]
fn muse_speculative_equals_plain() {
    let p = text_prompt();
    let plain = {
        let Some((_held, mut b)) = muse(false, 8192) else { return };
        gen(&mut b, From::Live, &p, 160, &greedy()).0
    };
    let Some((_held, mut b)) = muse(true, 8192) else { return };
    let spec = gen(&mut b, From::Live, &p, 160, &greedy()).0;
    assert_eq!(agree(&plain, &spec), plain.len().max(spec.len()), "speculative tokens differ from plain greedy ones");
}

#[test]
fn muse_snapshot_continues() {
    let Some((_held, mut b)) = muse(true, 8192) else { return };
    let a = prompt(300, 5);
    let _ = gen(&mut b, From::Live, &a, 40, &greedy());
    let more = prompt(50, 9);
    let from_snap = gen(&mut b, From::Snap, &more, 64, &greedy()).0;
    b.reset().unwrap();
    let whole: Vec<u32> = a.iter().chain(&more).copied().collect();
    let fresh = gen(&mut b, From::Live, &whole, 64, &greedy()).0;
    assert_eq!(from_snap, fresh, "from the snapshot: different tokens");
}

#[test]
fn muse_work_units_equal_whole() {
    let Some((_held, mut b)) = muse(true, 8192) else { return };
    let p = prompt(700, 7);
    let whole = gen(&mut b, From::Live, &p, 48, &greedy()).0;
    b.reset().unwrap();
    b.start(From::Live, &p, 48, &greedy(), Vec::new()).unwrap();
    let mut units = Vec::new();
    loop {
        let r = b
            .run(0, Quota { units: 1, ..Default::default() }, &mut |ev| {
                if let GenEvent::Token(t) = ev {
                    units.push(t)
                }
            })
            .unwrap();
        if let RunOut::Done(_) = r {
            break;
        }
    }
    assert_eq!(units, whole);
}

/// Sampled generations speculate too (speculative sampling's walk): they run to their length, and a seed repeats them.
#[test]
fn muse_sampled_speculation_is_seeded() {
    let Some((_held, mut b)) = muse(true, 8192) else { return };
    let s =
        micrinf_engine_cuda::backend::Sampling { temperature: 1.0, top_p: 0.95, top_k: 64, seed: Some(42), ..greedy() };
    let p = text_prompt();
    let one = gen(&mut b, From::Live, &p, 96, &s).0;
    b.reset().unwrap();
    let two = gen(&mut b, From::Live, &p, 96, &s).0;
    assert!(!one.is_empty());
    assert_eq!(one, two, "the same seed gave different tokens");
}
