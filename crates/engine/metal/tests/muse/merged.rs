//! Merged passes on the real model (`MICRINF_TEST_MUSE_MODEL`, see model.rs): the rows of several sequences in one pass
//! have the bits of their own passes, and conversations decoded together get the answers they get alone.
use std::sync::atomic::AtomicBool;

use micrinf_engine_metal::muse::draft::Draft;
use micrinf_engine_metal::muse::engine::{Engine, Event, ADAPTIVE};
use micrinf_engine_metal::muse::model::Want;
use micrinf_engine_metal::muse::sample::{SampleOpts, Sampler};
use micrinf_engine_metal::muse::task::{Step, Task};
use micrinf_engine_metal::muse::Model;

use super::model::{argmax, cache_rows_that_differ, lock, model_dir, prompt};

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

/// Three conversations decoded together (merged passes) give the greedy answers they give alone, without the draft, with
/// trees of drafts (the adaptive count) and with lines (a fixed count) in the merged passes.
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
    for drafts in if with_draft { vec![0, ADAPTIVE, 3] } else { vec![0] } {
        let mut alone = Vec::new();
        for p in &ps {
            engine.select(0).unwrap();
            engine.release().unwrap();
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
            engine.release().unwrap();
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

/// The draft's block pass over three conversations at once, and its context rows for them in one pass, against one
/// pass per conversation: the same drafts, the same candidates (the logits bit for bit), and contexts that propose the
/// same next blocks.
#[test]
fn batched_draft_passes_have_the_bits_of_their_own() {
    use micrinf_engine_metal::device::gpu::Arg;
    use micrinf_engine_metal::muse::draft::{Block, Context, ContextRows};
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    if !dir.join("dflash2").join("config.json").is_file() {
        println!("skipped: the model folder has no dflash2/");
        return;
    }
    let mut draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    model.enable_capture(&draft.cfg.target_layers).unwrap();
    let ps = prompts();
    // per conversation: its cache, a context for each way, its position and its last token
    let (mut kvs, mut alone, mut together, mut pos, mut anchor) = (vec![], vec![], vec![], vec![], vec![]);
    for p in &ps {
        let mut kv = model.new_kv(4096).unwrap();
        let mut two: Vec<Context> = (0..2).map(|_| draft.new_context(&model).unwrap()).collect();
        // (the prompt in passes of 256 tokens, each pass's features into both contexts, as a prefill does)
        for chunk in p.chunks(256) {
            let pos0 = kv.len;
            model.forward(&mut kv, chunk, Want::Rows(1), None).unwrap();
            let f = model.features().unwrap().clone();
            for c in two.iter_mut() {
                draft.swap_context(c);
                draft.push_context(&mut model, &f, chunk.len(), pos0).unwrap();
                draft.swap_context(c);
            }
        }
        together.push(two.pop().unwrap());
        alone.push(two.pop().unwrap());
        anchor.push(model.logits_vec(0).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
        pos.push(p.len());
        kvs.push(kv);
    }
    let lattice_bits =
        |d: &Draft| -> Vec<(u32, u32)> { d.lattice().cands.iter().flatten().map(|&(v, t)| (v.to_bits(), t)).collect() };
    let drafts = [3usize, 4, 3];
    for round in 0..3 {
        // one block pass per conversation
        let mut want = Vec::new();
        for j in 0..ps.len() {
            draft.swap_context(&mut alone[j]);
            let p = draft.propose(&mut model, anchor[j], pos[j], drafts[j]).unwrap();
            want.push((p.tokens, p.alts, lattice_bits(&draft)));
            draft.swap_context(&mut alone[j]);
        }
        // one for all
        let got = {
            let mut blocks: Vec<Block> = together
                .iter_mut()
                .enumerate()
                .map(|(j, ctx)| Block { ctx, anchor: anchor[j], pos: pos[j], drafts: drafts[j] })
                .collect();
            draft.propose_blocks(&mut model, &mut blocks).unwrap()
        };
        for (j, (p, w)) in got.into_iter().zip(&want).enumerate() {
            assert_eq!((&p.tokens, &p.alts), (&w.0, &w.1), "round {round}: the drafts of conversation {j}");
            draft.swap_context(&mut together[j]);
            assert!(lattice_bits(&draft) == w.2, "round {round}: the candidates of conversation {j}");
            draft.swap_context(&mut together[j]);
        }
        // the target verifies the blocks; each conversation keeps a few rows (as many as its acceptance would)
        let blocks: Vec<Vec<u32>> = (0..ps.len()).map(|j| [vec![anchor[j]], want[j].0.clone()].concat()).collect();
        let refs: Vec<&[u32]> = blocks.iter().map(|b| &b[..]).collect();
        let mut kv_refs: Vec<_> = kvs.iter_mut().collect();
        model.forward_merged(&mut kv_refs, &refs).unwrap();
        let f = model.features().unwrap().clone();
        let width = model.feature_row_bytes();
        let keep: Vec<usize> = (0..ps.len()).map(|j| (round + j) % blocks[j].len() + 1).collect();
        let row0: Vec<usize> = blocks.iter().scan(0, |at, b| Some(std::mem::replace(at, *at + b.len()))).collect();
        let total: usize = blocks.iter().map(Vec::len).sum();
        for j in 0..ps.len() {
            draft.swap_context(&mut alone[j]);
            draft.push_context_from(&mut model, Arg { buf: &f, offset: row0[j] * width }, keep[j], pos[j]).unwrap();
            draft.swap_context(&mut alone[j]);
        }
        let mut parts: Vec<ContextRows> = together
            .iter_mut()
            .enumerate()
            .map(|(j, ctx)| ContextRows { ctx, row0: row0[j], rows: keep[j], pos0: pos[j] })
            .collect();
        draft.push_rows(&mut model, (&f).into(), total, &mut parts).unwrap();
        for j in 0..ps.len() {
            anchor[j] = blocks[j][keep[j] - 1].wrapping_add(1 + round as u32) % 30000 + 2000;
            pos[j] += keep[j];
            kvs[j].len = pos[j];
        }
    }
}

/// Trees of three sequences in one merged pass against each tree's own pass (`forward_tree`), for a few cycles that follow
/// the greedy answer: the same logits bit for bit, and once each keeps its path (`keep_path_at`, from its first row in the
/// pass) the caches and the captured features hold the same rows as after its own pass.
#[test]
fn merged_trees_have_the_bits_of_their_own_passes() {
    use micrinf_engine_metal::draft::tree::{build_with_shape, AcceptModel, Shape, TreeCost};
    use micrinf_engine_metal::muse::draft::Context;
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    if !dir.join("dflash2").join("config.json").is_file() || !model.trees() {
        println!("skipped: no dflash2/ or no tree passes on this GPU");
        return;
    }
    let mut draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    model.enable_capture(&draft.cfg.target_layers).unwrap();
    let width = model.feature_row_bytes();
    let ps = prompts();
    let (mut alone, mut merged, mut ctxs, mut pos, mut anchor) = (vec![], vec![], vec![], vec![], vec![]);
    for p in &ps {
        let (mut a, mut m) = (model.new_kv(4096).unwrap(), model.new_kv(4096).unwrap());
        let mut c: Context = draft.new_context(&model).unwrap();
        draft.swap_context(&mut c);
        for chunk in p.chunks(256) {
            let pos0 = a.len;
            model.forward(&mut m, chunk, Want::Nothing, None).unwrap();
            model.forward(&mut a, chunk, Want::Rows(1), None).unwrap();
            let f = model.features().unwrap().clone();
            draft.push_context(&mut model, &f, chunk.len(), pos0).unwrap();
        }
        draft.swap_context(&mut c);
        anchor.push(argmax(&model.logits_vec(0)));
        pos.push(p.len());
        alone.push(a);
        merged.push(m);
        ctxs.push(c);
    }
    let cost = TreeCost::fixed(vec![1.0; 16], 0.2);
    for (round, sizes) in [[6usize, 5, 5], [8, 4, 3], [1, 9, 6]].into_iter().enumerate() {
        // each sequence's tree over its own proposal, of the round's size
        let mut trees = Vec::new();
        for j in 0..ps.len() {
            draft.swap_context(&mut ctxs[j]);
            draft.propose(&mut model, anchor[j], pos[j], 4).unwrap();
            let lat = draft.lattice().clone();
            let scores = |prev: u32, d: usize| {
                Ok(lat.cands.get(d).map(|c| (c.iter().map(|x| x.1).collect(), draft.scores(&lat, d, prev).unwrap())))
            };
            let shape = Shape { kids: 4, sampled: None };
            trees.push(
                build_with_shape(scores, anchor[j], &AcceptModel::default(), sizes[j], &cost, &[], &shape).unwrap(),
            );
            draft.swap_context(&mut ctxs[j]);
        }
        let rows_of = |j: usize| -> Vec<[u32; 2]> {
            let t = &trees[j];
            let mut rows: Vec<[u32; 2]> = vec![];
            for (i, &p) in t.parents.iter().enumerate() {
                rows.push([(pos[j] + t.depth[i]) as u32, if p < 0 { 0 } else { rows[p as usize][1] } | 1 << i]);
            }
            rows
        };
        // alone: each tree's pass, its greedy path, the kept rows' features
        let (mut want, mut paths, mut feats) = (vec![], vec![], vec![]);
        for j in 0..ps.len() {
            let t = &trees[j];
            model.forward_tree(&mut alone[j], &t.ids, &rows_of(j)).unwrap();
            let got: Vec<Vec<f32>> = (0..t.ids.len()).map(|r| model.logits_vec(r)).collect();
            let (mut path, mut next) = (vec![0usize], argmax(&got[0]));
            while let Some(c) = t.children(path[path.len() - 1]).find(|&c| t.ids[c] == next) {
                path.push(c);
                next = argmax(&got[c]);
            }
            model.keep_path(&mut alone[j], pos[j], &path);
            feats.push(model.features().unwrap().to_vec::<u8>()[..path.len() * width].to_vec());
            want.extend(got);
            paths.push((path, next));
        }
        // together
        let ids: Vec<&[u32]> = trees.iter().map(|t| &t.ids[..]).collect();
        let shapes: Vec<Vec<[u32; 2]>> = (0..ps.len()).map(rows_of).collect();
        let shape_refs: Vec<Option<&[[u32; 2]]>> = shapes.iter().map(|r| Some(&r[..])).collect();
        let mut kvs: Vec<_> = merged.iter_mut().collect();
        model.forward_merged_trees(&mut kvs, &ids, &shape_refs).unwrap();
        for (r, w) in want.iter().enumerate() {
            let differ = model.logits_vec(r).iter().zip(w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "round {round}: row {r} of the merged pass differs in {differ} logits");
        }
        let mut row0 = 0;
        for j in 0..ps.len() {
            let (path, next) = &paths[j];
            model.keep_path_at(&mut merged[j], pos[j], path, row0);
            let f = model.features().unwrap().to_vec::<u8>();
            assert!(f[row0 * width..(row0 + path.len()) * width] == feats[j][..], "round {round}: features of {j}");
            let bad = cache_rows_that_differ(&alone[j], &merged[j], pos[j], path.len());
            assert!(bad.is_empty(), "round {round}: sequence {j}'s cache rows {bad:?} differ");
            assert_eq!(merged[j].len, alone[j].len);
            // the draft's context takes the kept rows (the features as its own pass left them)
            let fb = model.gpu.buffer_from(&feats[j]).unwrap();
            draft.swap_context(&mut ctxs[j]);
            draft.push_context(&mut model, &fb, path.len(), pos[j]).unwrap();
            draft.swap_context(&mut ctxs[j]);
            row0 += trees[j].ids.len();
            pos[j] += path.len();
            anchor[j] = *next;
        }
    }
}

/// Two sequences in a pool of 3 x 2048 rows: a refused generation keeps the caller's sampler; the second sequence is made
/// at its first use (cold before); a checkpoint copied from
/// the first one's rows (`Rows::Seq`) continues as the first one continues it; and a prompt the pool has no room for
/// beside the first one's conversation is blocked until that conversation is released (its sequence then reports no
/// rows).
#[test]
fn sequences_share_a_pool_and_are_made_at_first_use() {
    use micrinf_engine_metal::muse::engine::Rows;
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let mut engine = Engine::with_seqs(model, None, 3 * 2048, 2).unwrap();
    assert_eq!(engine.pool().cold, [false, true]);
    let p = prompt(3200);
    let gen = |e: &mut Engine, ids: &[u32], stops: &[(usize, String)]| -> Vec<u32> {
        let (mut out, mut s) = (Vec::new(), Sampler::new(SampleOpts::default()));
        e.generate(false, ids, 8, 0, &[], stops, &[], &mut s, &AtomicBool::new(false), &mut |ev| {
            if let Event::Token(t) = ev {
                out.push(t)
            }
        })
        .unwrap();
        out
    };
    // a generation refused before it starts leaves the caller its sampler (here: no room for it in the pool)
    let mut s = Sampler::new(SampleOpts { temperature: 0.7, ..SampleOpts::default() });
    let cancel = AtomicBool::new(false);
    assert!(engine.generate(false, &p, 4000, 0, &[], &[], &[], &mut s, &cancel, &mut |_| {}).is_err());
    assert_eq!(s.opts.temperature, 0.7, "the caller's sampler");
    // sequence 0: a long conversation with a checkpoint after 1,000 tokens
    gen(&mut engine, &p[..2500], &[(1000, "cp".to_string())]);
    // sequence 1, made now: the checkpoint over sequence 0's rows, then 200 more tokens
    engine.select(1).unwrap();
    engine.load_checkpoint_over("cp", Rows::Seq(0)).unwrap();
    assert_eq!(engine.pool().cold, [false, false]);
    let copied = gen(&mut engine, &p[1000..1200], &[]);
    // sequence 0: the same checkpoint over its own rows, the same 200 tokens
    engine.select(0).unwrap();
    engine.load_checkpoint_over("cp", Rows::Live).unwrap();
    let own = gen(&mut engine, &p[1000..1200], &[]);
    assert_eq!(copied, own, "a checkpoint over another sequence's rows");
    // sequence 0 grows to 2,600 tokens: 2 of the 3 chunks; sequence 1's 3,000-token prompt needs 2 more
    gen(&mut engine, &p[1200..2600], &[]);
    engine.select(1).unwrap();
    engine.reset();
    let mut t = engine.start(false, &p[..3000], 4, 0, &[], &[], &[], Sampler::new(SampleOpts::default())).unwrap();
    let run = |e: &mut Engine, t: &mut Task| loop {
        match e.unit(t, &mut |_| {}).unwrap() {
            Step::More => {}
            s => return s,
        }
    };
    assert!(matches!(run(&mut engine, &mut t), Step::Blocked(_)), "no room beside sequence 0");
    engine.select(0).unwrap();
    engine.release().unwrap();
    engine.select(1).unwrap();
    assert!(matches!(run(&mut engine, &mut t), Step::Done(_)), "room once sequence 0 is released");
    let pool = engine.pool();
    assert_eq!((pool.seqs[0].0.len, pool.seqs[0].1), (0, 0), "a released sequence holds no rows");
}
