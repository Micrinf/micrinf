// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The raw indexer keys live in a per-sequence ring of `kv::IK_RING` (8192) rows (the Metal engine's tests/ik_ring.rs):
//! a snapshot taken in the middle of an indexer group, restored after the ring has wrapped over that group's rows,
//! continues exactly like an uninterrupted run of the same prefix (logits bit for bit). Loads the model, so it runs
//! only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU lock):
//!   MICRINF_TEST_MODEL=<model dir> cargo test --release -p micrinf-engine-cuda --test ik_ring -- --nocapture
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::engine::{Engine, EngineOpts};
use micrinf_engine_cuda::kv::IK_RING;

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919) % 20000).collect()
}

fn prefill(e: &mut Engine, ids: &[u32]) -> u32 {
    let (st, n) = e.prefill_cancellable(ids, &mut |_, _| {}, &|| false).unwrap();
    assert_eq!(n, ids.len());
    st.unwrap().token
}

/// Greedy tokens and the logits of every step (compared bit for bit: a wrong group key changes them even when the
/// greedy token does not move).
fn decode(e: &mut Engine, first: u32, n: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let mut out = vec![first];
    let mut lg = Vec::new();
    for _ in 0..n {
        out.push(e.step(*out.last().unwrap()).unwrap().token);
        lg.push(e.logits().iter().map(|x| x.to_bits()).collect());
    }
    (out, lg)
}

/// Logits steps that differ (bitwise) between two decodes.
fn diff(a: &[Vec<u32>], b: &[Vec<u32>]) -> Vec<usize> {
    a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect()
}

#[test]
fn snapshot_restored_after_the_ring_wrapped() {
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL").filter(|v| !v.is_empty()) else {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 20480;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    // p = 2 mod 4: the snapshot's last group is incomplete (its 2 raw keys must survive the wrap)
    let p = 9002;
    let ids = prompt(p + IK_RING + 16);
    // reference: never leaving the state; then snapshot at p, `extra` more tokens, restore, decode: 0 (control),
    // 100 (inside the ring), 8192 + 16 (the ring wraps over the snapshot's incomplete group). All bit-identical.
    let mut runs = Vec::new();
    let f0 = prefill(&mut e, &ids[..p]);
    runs.push((usize::MAX, decode(&mut e, f0, 24)));
    for extra in [0, 100, IK_RING + 16] {
        e.reset();
        let f = prefill(&mut e, &ids[..p]);
        assert_eq!(f, f0);
        let snap = e.snapshot().unwrap();
        if extra > 0 {
            prefill(&mut e, &ids[p..p + extra]);
        }
        e.restore(&snap).unwrap();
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
