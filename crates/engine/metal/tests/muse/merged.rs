//! Merged passes on the real model (`MICRINF_TEST_MUSE_MODEL`, see model.rs): the rows of several sequences in one pass
//! have the bits of their own passes, and conversations decoded together get the answers they get alone.
use std::sync::atomic::AtomicBool;

use micrinf_engine_metal::muse::draft::Draft;
use micrinf_engine_metal::muse::engine::{Engine, Event, ADAPTIVE};
use micrinf_engine_metal::muse::model::Want;
use micrinf_engine_metal::muse::sample::{SampleOpts, Sampler};
use micrinf_engine_metal::muse::task::{Step, Task};
use micrinf_engine_metal::muse::Model;

use super::model::{lock, model_dir, prompt};

/// The prompts of three conversations of different lengths (their positions, and so their runs of keys, differ).
fn prompts() -> Vec<Vec<u32>> {
    [90usize, 300, 2100].iter().map(|&n| prompt(n + 7)[7..].to_vec()).collect()
}

/// Rows of three sequences in one pass (one row each; then a line of 4 each) against each sequence's own pass of the same
/// rows: the same logits, bit for bit, and the caches hold the same rows afterwards (the next pass agrees too).
#[test]
fn merged_rows_have_the_bits_of_their_own_passes() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let vocab = model.cfg.vocab;
    let ps = prompts();
    let fresh = |model: &mut Model| {
        ps.iter()
            .map(|p| {
                let mut kv = model.new_kv(4096).unwrap();
                model.forward(&mut kv, p, Want::Rows(1), None).unwrap();
                kv
            })
            .collect::<Vec<_>>()
    };
    let (mut alone, mut merged) = (fresh(&mut model), fresh(&mut model));
    for (round, width) in [1usize, 1, 4, 1].into_iter().enumerate() {
        let rows: Vec<Vec<u32>> =
            (0..ps.len()).map(|j| (0..width).map(|r| 1000 + (round * 97 + j * 13 + r * 7) as u32).collect()).collect();
        let mut want = Vec::new();
        for (kv, ids) in alone.iter_mut().zip(&rows) {
            model.forward(kv, ids, Want::Rows(ids.len()), None).unwrap();
            want.extend((0..ids.len()).map(|r| model.logits_vec(r)));
        }
        let mut kvs: Vec<_> = merged.iter_mut().collect();
        let refs: Vec<&[u32]> = rows.iter().map(|x| &x[..]).collect();
        model.forward_merged(&mut kvs, &refs).unwrap();
        for (r, w) in want.iter().enumerate() {
            let got = model.logits_vec(r);
            assert_eq!(got.len(), vocab);
            let differ = got.iter().zip(w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "round {round}: row {r} of the merged pass differs in {differ} logits");
        }
        for (a, m) in alone.iter().zip(&merged) {
            assert_eq!(a.len, m.len);
        }
    }
}

/// Runs the tasks to their ends: each alone to its first token, then merged passes over all that decode.
fn decode_together(engine: &mut Engine, tasks: &mut [(usize, Task)], out: &mut [Vec<u32>]) {
    for (q, t) in tasks.iter_mut() {
        engine.select(*q).unwrap();
        let q = *q;
        while t.anchor().is_none() {
            let step = engine.unit(t, &mut |e| {
                if let Event::Token(x) = e {
                    out[q].push(x)
                }
            });
            match step.unwrap() {
                Step::More => {}
                Step::Done(_) => break,
                Step::Blocked(n) => panic!("sequence {q}: no room for {n} rows"),
            }
        }
    }
    let mut live: Vec<bool> = tasks.iter().map(|(_, t)| t.anchor().is_some()).collect();
    while live.iter().any(|&l| l) {
        let mut parts: Vec<(usize, &mut Task)> =
            tasks.iter_mut().zip(&live).filter(|(_, &l)| l).map(|((q, t), _)| (*q, t)).collect();
        let steps = engine
            .merged(&mut parts, &mut |q, e| {
                if let Event::Token(x) = e {
                    out[q].push(x)
                }
            })
            .unwrap();
        let qs: Vec<usize> = parts.iter().map(|p| p.0).collect();
        for (q, s) in qs.into_iter().zip(steps) {
            assert!(!matches!(s, Step::Blocked(_)), "a pool of 3 x 4096 rows has room");
            if let Step::Done(_) = s {
                live[tasks.iter().position(|t| t.0 == q).unwrap()] = false;
            }
        }
    }
}

/// Three conversations decoded together (merged passes) give the greedy answers they give alone, without the draft and
/// with lines of drafts in the merged passes.
#[test]
fn conversations_decoded_together_get_their_own_answers() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let draft =
        dir.join("dflash2").join("config.json").is_file().then(|| Draft::load(&dir.join("dflash2"), &model).unwrap());
    let with_draft = draft.is_some();
    let mut engine = Engine::with_seqs(model, draft, 3 * 4096, 3).unwrap();
    let ps = prompts();
    let new = 48;
    for drafts in if with_draft { vec![0, ADAPTIVE] } else { vec![0] } {
        let mut alone = Vec::new();
        for p in &ps {
            engine.select(0).unwrap();
            engine.release();
            let mut toks = Vec::new();
            let mut sampler = Sampler::new(SampleOpts::default());
            engine
                .generate(false, p, new, drafts, &[], &[], &[], &mut sampler, &AtomicBool::new(false), &mut |e| {
                    if let Event::Token(x) = e {
                        toks.push(x)
                    }
                })
                .unwrap();
            alone.push(toks);
        }
        let mut tasks = Vec::new();
        for (q, p) in ps.iter().enumerate() {
            engine.select(q).unwrap();
            engine.release();
            let t = engine.start(false, p, new, drafts, &[], &[], &[], Sampler::new(SampleOpts::default())).unwrap();
            tasks.push((q, t));
        }
        let mut together = vec![Vec::new(); ps.len()];
        decode_together(&mut engine, &mut tasks, &mut together);
        for (q, (a, t)) in alone.iter().zip(&together).enumerate() {
            assert_eq!(a.len(), new);
            assert_eq!(t, a, "drafts {drafts}: sequence {q} decoded with the others");
        }
    }
}
