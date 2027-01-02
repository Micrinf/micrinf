//! Muse Glimmer on the real model: what must hold for every pass, tree and product. Each check loads the model, one at a
//! time (the checks of this program take a lock). `MICRINF_TEST_MUSE_MODEL=<model folder>` names the model; without it
//! the checks print `skipped: ...` and pass. The logits against the BF16 reference also need
//! `MICRINF_TEST_DATA=<folder>` (per document `<id>`: `<id>.ids`, `<id>.topi.i32`, `<id>.topv.f32`, `<id>.v2.lp.f32`).
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, MutexGuard};

use micrinf_engine_metal::draft::tree::{build_with_shape, AcceptModel, Shape, TreeCost};
use micrinf_engine_metal::engine::{repeat::Repeat, TokenBytes};
use micrinf_engine_metal::muse::draft::Draft;
use micrinf_engine_metal::muse::engine::{Engine, Event, Reason, ADAPTIVE};
use micrinf_engine_metal::muse::kv::Kv;
use micrinf_engine_metal::muse::model::Want;
use micrinf_engine_metal::muse::sample::{SampleOpts, Sampler};
use micrinf_engine_metal::muse::Model;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MICRINF_TEST_MUSE_MODEL").map(PathBuf::from);
    if dir.is_none() {
        println!("skipped: MICRINF_TEST_MUSE_MODEL is not set");
    }
    dir
}

/// `n` token ids that look like text to the model's embedding table, the same on every run.
pub(crate) fn prompt(n: usize) -> Vec<u32> {
    let mut seed = 20240901u64;
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            2000 + (seed >> 33) as u32 % 28000
        })
        .collect()
}

pub(crate) fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap() as u32
}

/// The logits of the last row of a prompt run as a prefill of `ids[..len - last]` and a pass of the last `last` tokens.
fn last_row(model: &mut Model, ids: &[u32], last: usize) -> Vec<f32> {
    let mut kv = model.new_kv(ids.len() + 16).unwrap();
    let n = ids.len() - last;
    if n > 0 {
        model.forward(&mut kv, &ids[..n], Want::Nothing, None).unwrap();
    }
    model.forward(&mut kv, &ids[n..], Want::Rows(1), None).unwrap();
    model.logits_vec(0)
}

/// A row's result does not depend on how many rows share its pass: the last token of a prompt of 90 tokens has the
/// same logits, bit for bit, whether it is alone, with 3, 15, 16, 17, 40 others or the whole prompt is one pass.
#[test]
fn a_row_has_the_same_bits_for_every_pass_size() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let ids = prompt(90);
    let want = last_row(&mut model, &ids, 1);
    for last in [2, 4, 16, 17, 18, 41, 90] {
        let got = last_row(&mut model, &ids, last);
        let differ = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(
            differ, 0,
            "the last row of a pass of {last} rows differs from the one of a pass of 1 in {differ} logits"
        );
    }
}

fn greedy(engine: &mut Engine, ids: &[u32], new: usize, drafts: usize) -> Vec<u32> {
    engine.reset();
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut sampler = Sampler::new(SampleOpts::default());
    engine
        .generate(false, ids, new, drafts, &[], &[], &[], &mut sampler, &cancel, &mut |e| {
            if let Event::Token(t) = e {
                out.push(t)
            }
        })
        .unwrap();
    out
}

/// Generation with the draft's trees gives the tokens of generation without a draft (greedy).
#[test]
fn tree_answers_are_the_answers_without_the_draft() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    let mut engine = Engine::new(model, Some(draft), 2048).unwrap();
    let ids = prompt(300);
    let plain = greedy(&mut engine, &ids, 64, 0);
    let trees = greedy(&mut engine, &ids, 64, ADAPTIVE);
    let fixed = greedy(&mut engine, &ids, 64, 7);
    assert_eq!(plain.len(), 64);
    assert_eq!(trees, plain, "adaptive trees");
    assert_eq!(fixed, plain, "a line of 7 drafts");
}

/// A prompt that repeats itself (a passage twice, then its start again) offers the trees a prompt lookup chain: the answers
/// are still the answers without the draft, and the chain was offered.
#[test]
fn trees_with_a_lookup_chain_give_the_answers_without_the_draft() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    let mut engine = Engine::new(model, Some(draft), 2048).unwrap();
    // (twice, then its start: a model goes on copying what it saw repeated)
    let passage = prompt(240);
    let ids = [&passage[..], &passage[..], &passage[..40]].concat();
    let plain = greedy(&mut engine, &ids, 48, 0);
    engine.reset();
    let (mut trees, mut sampler) = (Vec::new(), Sampler::new(SampleOpts::default()));
    let (_, st) = engine
        .generate(false, &ids, 48, ADAPTIVE, &[], &[], &[], &mut sampler, &AtomicBool::new(false), &mut |e| {
            if let Event::Token(t) = e {
                trees.push(t)
            }
        })
        .unwrap();
    assert_eq!(trees, plain, "trees with the lookup chain");
    if micrinf_engine_metal::draft::lookup::min_match().is_some() {
        assert!(st.chained > 0, "a repeated passage offers a chain ({} passes)", st.cycles);
    }
}

/// A pass over a tree against a pass over each of its paths alone, for a few cycles that follow the greedy answer: the
/// logits of the rows on the first path are the same bits, the rows of the other branches have the same best token;
/// the cache a path leaves behind holds the same bytes as the cache of the same tokens run as one line.
#[test]
fn a_tree_pass_is_the_pass_of_each_path() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let mut draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    model.enable_capture(&draft.cfg.target_layers).unwrap();
    let ids = prompt(200);
    let mut kv = model.new_kv(ids.len() + 1024).unwrap();
    model.forward(&mut kv, &ids, Want::Rows(1), None).unwrap();
    let f = model.features().unwrap().clone();
    draft.push_context(&mut model, &f, ids.len(), 0).unwrap();
    let mut pos = ids.len();
    let mut line_kv = model.new_kv(ids.len() + 1024).unwrap();
    line_kv.copy_from(&model.gpu, &kv).unwrap();
    let mut anchor = argmax(&model.logits_vec(0));
    for cycle in 0..4 {
        draft.propose(&mut model, anchor, pos, 15).unwrap();
        let lat = draft.lattice().clone();
        let scores = |prev: u32, d: usize| {
            Ok(lat.cands.get(d).map(|c| (c.iter().map(|x| x.1).collect(), draft.scores(&lat, d, prev).unwrap())))
        };
        let shape = Shape { kids: 4, sampled: None };
        let cost = TreeCost::fixed(vec![1.0; 16], 0.2);
        let t = build_with_shape(scores, anchor, &AcceptModel::default(), 16, &cost, &[], &shape).unwrap();
        let n = t.ids.len();
        assert!(n > 1, "cycle {cycle}: the tree has one row");
        let mut alone: Vec<Option<Vec<f32>>> = vec![None; n];
        for leaf in (0..n).filter(|&r| t.children(r).next().is_none()) {
            let mut path = vec![leaf];
            while t.parents[path[path.len() - 1]] >= 0 {
                path.push(t.parents[path[path.len() - 1]] as usize);
            }
            path.reverse();
            kv.len = pos;
            let p: Vec<u32> = path.iter().map(|&r| t.ids[r]).collect();
            model.forward(&mut kv, &p, Want::Rows(p.len()), None).unwrap();
            for (d, &r) in path.iter().enumerate() {
                alone[r] = Some(model.logits_vec(d));
            }
        }
        kv.len = pos;
        let mut rows: Vec<[u32; 2]> = vec![];
        for (i, &p) in t.parents.iter().enumerate() {
            rows.push([(pos + t.depth[i]) as u32, if p < 0 { 0 } else { rows[p as usize][1] } | 1 << i]);
        }
        model.forward_tree(&mut kv, &t.ids, &rows).unwrap();
        let got: Vec<Vec<f32>> = (0..n).map(|r| model.logits_vec(r)).collect();
        for r in 0..n {
            let want = alone[r].as_ref().unwrap();
            assert!(got[r].iter().all(|x| x.is_finite()), "cycle {cycle}, row {r}: logits are not finite");
            if r == t.depth[r] {
                let differ = got[r].iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(differ, 0, "cycle {cycle}, row {r} (first path): {differ} logits differ");
            }
            assert_eq!(argmax(&got[r]), argmax(want), "cycle {cycle}, row {r}: another best token");
        }
        let (mut path, mut next) = (vec![0usize], argmax(&got[0]));
        while let Some(c) = t.children(path[path.len() - 1]).find(|&c| t.ids[c] == next) {
            path.push(c);
            next = argmax(&got[c]);
        }
        model.keep_path(&mut kv, pos, &path);
        let f = model.gpu.buffer_from(&model.features().unwrap().to_vec::<u16>()).unwrap();
        let p: Vec<u32> = path.iter().map(|&r| t.ids[r]).collect();
        model.forward(&mut line_kv, &p, Want::Rows(p.len()), None).unwrap();
        let bad = cache_rows_that_differ(&kv, &line_kv, pos, p.len());
        assert!(bad.is_empty(), "cycle {cycle}: the cache rows {bad:?} differ from the same tokens as one line");
        draft.push_context(&mut model, &f, path.len(), pos).unwrap();
        pos += path.len();
        anchor = next;
    }
}

/// The block a cycle proposes in the pass of the cycle before's context rows (`push_and_propose`, then `propose` takes it)
/// against the context rows and the block in passes of their own: the same drafts and the same candidates (bit for bit),
/// cycle after cycle, with 1 to 16 rows kept; a context rewound in between proposes anew.
#[test]
fn a_block_proposed_with_the_context_rows_is_the_block_proposed_after_them() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let mut draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    model.enable_capture(&draft.cfg.target_layers).unwrap();
    let ids = prompt(300);
    let mut kv = model.new_kv(ids.len() + 1024).unwrap();
    model.forward(&mut kv, &ids, Want::Rows(1), None).unwrap();
    let f = model.features().unwrap().clone();
    let mut other = draft.new_context(&model).unwrap();
    for _ in 0..2 {
        draft.push_context(&mut model, &f, ids.len(), 0).unwrap();
        draft.swap_context(&mut other);
    }
    let bits =
        |d: &Draft| -> Vec<(u32, u32)> { d.lattice().cands.iter().flatten().map(|&(v, t)| (v.to_bits(), t)).collect() };
    let (mut pos, mut anchor) = (ids.len(), argmax(&model.logits_vec(0)));
    let mut p = draft.propose(&mut model, anchor, pos, 15).unwrap();
    draft.swap_context(&mut other);
    assert_eq!(draft.propose(&mut model, anchor, pos, 15).unwrap().tokens, p.tokens);
    draft.swap_context(&mut other);
    for (cycle, keep) in [1usize, 16, 3, 7].into_iter().enumerate() {
        let block: Vec<u32> = [vec![anchor], p.tokens.clone()].concat();
        kv.len = pos;
        model.forward(&mut kv, &block, Want::Rows(block.len()), None).unwrap();
        let f = model.features().unwrap().clone();
        let next = argmax(&model.logits_vec(keep - 1));
        // `draft`'s own context: rows and block apart; `other`: in one pass
        draft.push_context(&mut model, &f, keep, pos).unwrap();
        let want = draft.propose(&mut model, next, pos + keep, 15).unwrap();
        let want_bits = bits(&draft);
        draft.swap_context(&mut other);
        draft.push_and_propose(&mut model, &f, keep, pos, next, 15).unwrap();
        let got = draft.propose(&mut model, next, pos + keep, 15).unwrap();
        assert_eq!((&got.tokens, &got.alts), (&want.tokens, &want.alts), "cycle {cycle}: the drafts");
        assert!(bits(&draft) == want_bits, "cycle {cycle}: the candidates");
        draft.swap_context(&mut other);
        (pos, anchor, p) = (pos + keep, next, want);
    }
    // a proposal made ahead and then rewound over is not taken
    draft.swap_context(&mut other);
    let block: Vec<u32> = [vec![anchor], p.tokens.clone()].concat();
    kv.len = pos;
    model.forward(&mut kv, &block, Want::Rows(block.len()), None).unwrap();
    let f = model.features().unwrap().clone();
    draft.push_and_propose(&mut model, &f, 2, pos, block[2], 15).unwrap();
    draft.push_context(&mut model, &f, 1, pos).unwrap();
    let anew = draft.propose(&mut model, block[1], pos + 1, 15).unwrap();
    draft.swap_context(&mut other);
    draft.push_context(&mut model, &f, 1, pos).unwrap();
    assert_eq!(draft.propose(&mut model, block[1], pos + 1, 15).unwrap().tokens, anew.tokens, "after a rewind");
}

/// The names of the cache rows (`k3/1`: the K of layer 3 at the second new position) of `len` positions from `pos` that differ.
pub(crate) fn cache_rows_that_differ(a: &Kv, b: &Kv, pos: usize, len: usize) -> Vec<String> {
    let mut bad = vec![];
    for (i, (a, b)) in a.layers.iter().zip(&b.layers).enumerate() {
        let rows = 2 * a.slots;
        let mut pairs = vec![("k", &a.k, &b.k), ("v", &a.v, &b.v)];
        if let (Some(x), Some(y)) = (&a.scales, &b.scales) {
            pairs.extend([("ks", &x[0], &y[0]), ("vs", &x[2], &y[2])]);
        }
        for (name, x, y) in pairs {
            let w = x.len() / rows;
            let (x, y) = (x.to_vec::<u8>(), y.to_vec::<u8>());
            for d in 0..len {
                for h in 0..2 {
                    let at = (h * a.slots + (pos + d) % a.slots) * w;
                    if x[at..at + w] != y[at..at + w] {
                        bad.push(format!("{name}{i}/{d}"));
                    }
                }
            }
        }
    }
    bad
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let mx = l.iter().cloned().fold(f32::MIN, f32::max);
    let lse = mx as f64 + l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
    l.iter().map(|&v| v as f64 - lse).collect()
}

/// The prompt pass with its products on the Neural Engine against the pass on the GPU alone: the distributions of the last 16
/// rows of a prompt the plan reads on the Neural Engine (at least 400 tokens) are the same to within the rounding of INT8
/// products.
#[test]
fn the_neural_engine_pass_follows_the_gpu_pass() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    // the first length of at least 400 tokens that the plan reads (in part) on the Neural Engine
    let Some(first) = model.first_ane_length(400) else {
        println!("skipped: the Neural Engine is off");
        return;
    };
    let ids = prompt(first);
    let run = |model: &mut Model| -> Vec<Vec<f64>> {
        let mut kv = model.new_kv(ids.len() + 16).unwrap();
        model.forward(&mut kv, &ids, Want::Rows(16), None).unwrap();
        (0..16).map(|r| log_softmax(&model.logits_vec(r))).collect()
    };
    let ane = run(&mut model);
    model.disable_ane();
    let gpu = run(&mut model);
    let mut worst = 0f64;
    for (a, g) in ane.iter().zip(&gpu) {
        // KL(gpu || ane) over the whole vocabulary
        let kl: f64 = g.iter().zip(a).map(|(lg, la)| lg.exp() * (lg - la)).sum();
        println!("KL(gpu || ane) of a row: {kl:.5}");
        worst = worst.max(kl);
    }
    assert!(worst < KL_ANE_VS_GPU, "the Neural Engine's pass is {worst:.5} nats away from the GPU's");
}

const KL_ANE_VS_GPU: f64 = 0.005;

/// A Neural Engine pass that fails while its products are queued leaves nothing behind: the pass after it gives the same rows as
/// the GPU's, and does not wait for a product that was never queued.
#[test]
fn a_failed_neural_engine_pass_does_not_disturb_the_next_one() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let Some(first) = model.first_ane_length(400) else {
        println!("skipped: the Neural Engine is off");
        return;
    };
    let ids = prompt(first);
    let run = |model: &mut Model| -> Result<Vec<Vec<f64>>, String> {
        let mut kv = model.new_kv(ids.len() + 16).unwrap();
        model.forward(&mut kv, &ids, Want::Rows(16), None).map_err(|e| e.0)?;
        Ok((0..16).map(|r| log_softmax(&model.logits_vec(r))).collect())
    };
    let t = std::time::Instant::now();
    model.inject_ane_failure(14);
    let failed = run(&mut model);
    assert!(failed.as_ref().is_err_and(|e| e.contains("injected")), "{failed:?}");
    let again = run(&mut model).expect("the pass after a failed one");
    assert!(
        t.elapsed().as_secs() < 30,
        "the passes took {:?}: something waited for a product that never came",
        t.elapsed()
    );
    model.disable_ane();
    let gpu = run(&mut model).unwrap();
    let worst = again
        .iter()
        .zip(&gpu)
        .map(|(a, g)| g.iter().zip(a).map(|(lg, la)| lg.exp() * (lg - la)).sum::<f64>())
        .fold(0f64, f64::max);
    assert!(worst < KL_ANE_VS_GPU, "the pass after the failed one is {worst:.5} nats away from the GPU's");
}

/// A pass the Neural Engine takes whole in two halves of a graph of 2048 rows whose second half's attention, in slices of 256
/// rows, leaves a remainder of 16 rows or fewer (it joins the slice before): 1793 to 1808 rows, as the Mac's table cuts.
fn halves_with_a_remainder(model: &Model) -> Option<usize> {
    (1793..=1808).find(|&t| model.passes(t) == [t])
}

/// The pass in two halves of rows: from position 0 and far into the context, where the global layers' ffn runs in halves beside
/// the attention in slices and the layer before is interleaved (after 8192: its second half's attention ends in a slice of more
/// than 256 rows). The last 16 rows against the GPU's pass.
#[test]
fn the_neural_engine_pass_in_halves_follows_the_gpu_pass() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let Some(t) = halves_with_a_remainder(&model) else {
        println!("skipped: the Neural Engine is off (or does not take such a pass whole)");
        return;
    };
    let long = prompt(8192 + t);
    let run = |model: &mut Model, ids: &[u32], first: usize| -> Vec<Vec<f64>> {
        let mut kv = model.new_kv(ids.len() + 16).unwrap();
        if first > 0 {
            model.forward(&mut kv, &ids[..first], Want::Nothing, None).unwrap();
        }
        model.forward(&mut kv, &ids[first..], Want::Rows(16), None).unwrap();
        (0..16).map(|r| log_softmax(&model.logits_vec(r))).collect()
    };
    let short = prompt(t);
    let ane = [run(&mut model, &short, 0), run(&mut model, &long, 8192)];
    model.disable_ane();
    let gpu = [run(&mut model, &short, 0), run(&mut model, &long, 8192)];
    for (case, (a, g)) in [format!("{t} rows from 0"), format!("{t} rows from 8192")].iter().zip(ane.iter().zip(&gpu)) {
        let worst = a
            .iter()
            .zip(g)
            .map(|(a, g)| g.iter().zip(a).map(|(lg, la)| lg.exp() * (lg - la)).sum::<f64>())
            .fold(0f64, f64::max);
        println!("{case}: KL(gpu || ane) at most {worst:.5}");
        assert!(worst < KL_ANE_VS_GPU, "{case}: the Neural Engine's pass is {worst:.5} nats away from the GPU's");
    }
}

/// A pass far into the context that fails while its products are queued, at the points where the attention's queue waits for the
/// main queue (the interleaved start of a global layer, its first half's o): the pass ends in an error, nothing waits for ever,
/// and the pass after it gives the same bits as before the failures.
#[test]
fn a_failed_pass_in_halves_does_not_hang_or_disturb_the_next_one() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let mut model = Model::load(&dir).unwrap();
    let Some(t) = halves_with_a_remainder(&model) else {
        println!("skipped: the Neural Engine is off (or does not take such a pass whole)");
        return;
    };
    let ids = prompt(8192 + t);
    let mut kv = model.new_kv(ids.len() + 16).unwrap();
    model.forward(&mut kv, &ids[..8192], Want::Nothing, None).unwrap();
    let mut pass = |model: &mut Model| -> Result<Vec<u32>, String> {
        kv.len = 8192;
        model.forward(&mut kv, &ids[8192..], Want::Rows(16), None).map_err(|e| e.0)?;
        Ok((0..16).flat_map(|r| model.logits_vec(r)).map(f32::to_bits).collect())
    };
    let want = pass(&mut model).unwrap();
    let t = std::time::Instant::now();
    // products of the pass: 11 for each of layers 0 and 1; layer 2 (before the first global one): q 22, o1 23, its first half's
    // ffn 24-32, o2 33, the global layer's q1 34, the second half's ffn 35-43, q2 44; layer 3: o1 45 (its second half's attention
    // not yet submitted), the first half's ffn 46-54, o2 55
    for after in [22, 34, 44, 45, 55] {
        model.inject_ane_failure(after);
        let failed = pass(&mut model);
        assert!(failed.as_ref().is_err_and(|e| e.contains("injected")), "{after}: {failed:?}");
    }
    let again = pass(&mut model).expect("the pass after the failed ones");
    assert!(
        t.elapsed().as_secs() < 120,
        "the passes took {:?}: something waited for a command that never came",
        t.elapsed()
    );
    assert!(again == want, "the pass after the failed ones differs from the one before");
}

/// Rows `rows` of matrix `name` of a pack folder in the model's domain, from the pack's file: the CPU decoders' codes
/// (`muse::tcq` of the words, or the levels of the level indices) times the kernels' scale / 32, unrotated.
fn pack_rows(
    weights: &micrinf_engine_metal::muse::weights::Weights,
    lin: &micrinf_engine_metal::muse::weights::Linear,
    name: &str,
    rows: &[usize],
) -> Vec<Vec<f64>> {
    use micrinf_engine_metal::muse::codes::{rotation_block, unrotate};
    use micrinf_engine_metal::muse::weights::{BcqKind, Format, TcqKind};
    let (scale, signs) = match &lin.fmt {
        Format::Tcq { scale, signs, .. } | Format::Bcq { scale, signs, .. } => {
            (scale.buf.to_vec::<f32>(), signs.buf.to_vec::<i8>())
        }
        _ => panic!("{name}: a pack folder's matrix loaded as another format"),
    };
    let (fmt, k) = (&weights.pack_metadata(name).unwrap()["fmt"], lin.k);
    rows.iter()
        .map(|&r| {
            let codes: Vec<i32> = match TcqKind::from_name(fmt) {
                Some(kind) => {
                    let (bytes, nw) = (weights.bytes(&format!("{name}.pack_words")).unwrap(), kind.words());
                    (0..k)
                        .map(|c| {
                            let at = (r * (k / 128) + c / 128) * nw * 4;
                            let w: Vec<u32> = bytes[at..at + nw * 4]
                                .chunks_exact(4)
                                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect();
                            i32::from(micrinf_engine_metal::muse::tcq::weight(kind, &w, c % 128))
                        })
                        .collect()
                }
                None => {
                    let levels = micrinf_engine_metal::muse::bcq::levels(BcqKind::from_name(fmt).unwrap());
                    let z = weights.bytes(&format!("{name}.pack_z")).unwrap();
                    (0..k).map(|c| levels[usize::from(z[r * k + c])]).collect()
                }
            };
            let q: Vec<f32> = codes.iter().map(|&c| c as f32 * scale[r] / 32.0).collect();
            unrotate(&q, rotation_block(k), &signs[..k])
        })
        .collect()
}

/// The trellis products and the embedding lookup of the first layer against the CPU decoder of `codes.rs`; a matrix that
/// a BCQ overlay (`MICRINF_BCQ_OVERLAY_DIR`) replaces, against the CPU decoder of `bcq.rs` and the overlay's words, and
/// one of a pack folder against the pack's file (`pack_rows`).
#[test]
fn the_trellis_products_match_the_cpu_decoder() {
    use micrinf_engine_metal::device::gpu::Gpu;
    use micrinf_engine_metal::muse::codes::read_converted;
    use micrinf_engine_metal::muse::kernels::Pipes;
    use micrinf_engine_metal::muse::linear::Params;
    use micrinf_engine_metal::muse::weights::{Format, Weights};
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let gpu = Gpu::new().unwrap();
    let weights = Weights::open(&dir).unwrap();
    let mut pipes = Pipes::new(&gpu).unwrap();
    pipes.enable_trellis(&gpu, &weights.trellis_bits()).unwrap();
    let mut params = Params::new(&gpu).unwrap();
    params.enable_rotation(&gpu, 2048, 19968).unwrap();
    let bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    };
    let unbf16 = |h: u16| f32::from_bits((h as u32) << 16);
    let mut seed = 12345u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / 8388608.0) - 1.0
    };
    let shard = dir.join("L00.safetensors");
    for name in ["model.language_model.layers.0.mlp.down_proj", "model.language_model.layers.0.self_attn.q_proj"] {
        // (a slim folder has no codes of a matrix its pack replaces: the sizes are those of the row scales and the signs)
        let base = weights.pack_metadata(name).is_none().then(|| read_converted(&shard, name).unwrap());
        let size = |t: &str| weights.shape(&format!("{name}.{t}")).unwrap()[0];
        let (n, k) = base.as_ref().map_or_else(|| (size("pack_rscale"), size("weight_tsigns")), |t| (t.rows, t.cols));
        let lin = weights.linear(&gpu, name, n, k).unwrap();
        let rows: Vec<usize> = (0..48).map(|i| (i * 7919 + i * i * 13) % n).collect();
        let dense: Vec<Vec<f64>> = match (&lin.fmt, &base) {
            (_, None) => {
                println!("{name}: {} (pack folder)", weights.pack_metadata(name).unwrap()["fmt"]);
                pack_rows(&weights, &lin, name, &rows)
            }
            (Format::Bcq { kind, .. }, Some(_)) => {
                let overlay = std::env::var_os("MICRINF_BCQ_OVERLAY_DIR").map_or_else(|| dir.clone(), PathBuf::from);
                let b = micrinf_engine_metal::muse::bcq::read(&overlay.join("bcq_L00.safetensors"), name)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{name}: BCQ on the GPU, none in the overlay"));
                assert_eq!((b.kind, b.rows, b.cols), (*kind, n, k), "{name}");
                println!("{name}: BCQ {} (overlay)", kind.name());
                rows.iter().map(|&r| b.weight_row(r)).collect()
            }
            (_, Some(t)) => rows.iter().map(|&r| t.weight_row(r)).collect(),
        };
        // every kernel variant: 1 to 64 tokens
        for m in [1usize, 2, 3, 4, 5, 8, 9, 16, 31, 33, 64] {
            let x: Vec<u16> = (0..m * k).map(|i| bf16(rnd() * if i % 97 == 0 { 40.0 } else { 1.0 })).collect();
            let xb = gpu.buffer_from(&x).unwrap();
            for f32_out in [false, true] {
                params.reset();
                let out = gpu.buffer(m * n * 4).unwrap();
                gpu.run(|enc| {
                    lin.apply(enc, &pipes, &params, (&xb).into(), (&out).into(), m, f32_out)
                        .map_err(|e| micrinf_engine_common::Error(e.0))
                })
                .map_err(|e| e.0)
                .unwrap();
                let got: Vec<f64> = if f32_out {
                    out.to_vec::<f32>().iter().map(|&v| v as f64).collect()
                } else {
                    out.to_vec::<u16>().iter().take(m * n).map(|&h| unbf16(h) as f64).collect()
                };
                let (mut worst, mut mx) = (0f64, 0f64);
                for i in 0..m {
                    for (j, &r) in rows.iter().enumerate() {
                        let want: f64 = (0..k).map(|c| dense[j][c] * unbf16(x[i * k + c]) as f64).sum();
                        mx = mx.max(want.abs());
                        worst = worst.max((got[i * n + r] - want).abs());
                    }
                }
                println!("{name} m={m:2} {}: max err {:.2e}", if f32_out { "f32" } else { "bf16" }, worst / mx);
                assert!(worst / mx < PRODUCT_ERROR, "{name}, {m} tokens: error {:.2e} of the largest |y|", worst / mx);
            }
        }
    }
}

const PRODUCT_ERROR: f64 = 0.05;

/// The logits of the last positions of reference documents against the BF16 reference's top-63 log-probabilities: the
/// truncated KL(reference || engine) is no worse than that of the edition's own fake-quantized run (`v2`) by more than 0.03
/// on average, and the best token agrees with that run's at 13 of 16 positions or more (the mean |difference| of the
/// log-probs is printed: it varies a lot between documents and says little).
#[test]
fn the_logits_follow_the_bf16_reference() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let Some(data) = std::env::var_os("MICRINF_TEST_DATA").map(PathBuf::from) else {
        println!("skipped: MICRINF_TEST_DATA is not set");
        return;
    };
    let docs: Vec<String> = ["en00", "ko00", "code00", "math00", "agentic00", "chat00"]
        .iter()
        .filter(|d| data.join(format!("{d}.ids")).is_file())
        .map(|d| d.to_string())
        .collect();
    if docs.is_empty() {
        println!("skipped: no reference documents in {}", data.display());
        return;
    }
    let f32s = |p: PathBuf| -> Vec<f32> {
        std::fs::read(&p)
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let mut model = Model::load(&dir).unwrap();
    for id in &docs {
        let ids: Vec<u32> = std::fs::read_to_string(data.join(format!("{id}.ids")))
            .unwrap()
            .trim()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        let n = ids.len();
        let topi: Vec<i32> = std::fs::read(data.join(format!("{id}.topi.i32")))
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let topv = f32s(data.join(format!("{id}.topv.f32")));
        let run = f32s(data.join(format!("{id}.v2.lp.f32")));
        // the logits are those of the last rows of the last pass: it may hold fewer than 16
        let r_all = 16.min(*model.passes(n - 1).last().unwrap());
        if r_all < 8 {
            println!("{id}: skipped, the last pass holds {r_all} rows (too few positions for a mean)");
            continue;
        }
        let mut kv = model.new_kv(n + 16).unwrap();
        model.forward(&mut kv, &ids[..n - 1], Want::Rows(r_all), None).unwrap();
        #[allow(non_snake_case)]
        let R = r_all;
        let (mut dlogp, mut kl_diff, mut agree) = (0f64, 0f64, 0usize);
        for r in 0..R {
            let p = n - 1 - R + r; // the position whose next token is ids[p + 1]
            let l = model.logits_vec(r);
            let lp = log_softmax(&l);
            let ours: Vec<f64> = (0..63).map(|j| lp[topi[p * 63 + j] as usize]).collect();
            let kl = |q: &dyn Fn(usize) -> f64| -> f64 {
                (0..63).map(|j| (topv[p * 63 + j] as f64).exp() * (topv[p * 63 + j] as f64 - q(j))).sum()
            };
            let row = &run[p * 66..p * 66 + 66];
            dlogp += (0..63).map(|j| (ours[j] - row[j] as f64).abs()).sum::<f64>() / 63.0;
            kl_diff += kl(&|j| ours[j]) - kl(&|j| row[j] as f64);
            agree += (argmax(&l) as i64 == row[64] as i64) as usize;
        }
        println!(
            "{id}: mean |dlogp| {:.4}, KL difference {:+.4}, best token agrees at {agree}/{R}",
            dlogp / R as f64,
            kl_diff / R as f64
        );
        assert!(kl_diff / (R as f64) < 0.03, "{id}: KL difference {:+.4}", kl_diff / R as f64);
        assert!(agree * 16 >= 13 * R, "{id}: the best token agrees at {agree} of {R} positions");
    }
}

fn run(engine: &mut Engine, from_snap: bool, ids: &[u32], stops: &[(usize, String)], new: usize) -> Vec<u32> {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut sampler = Sampler::new(SampleOpts::default());
    engine
        .generate(from_snap, ids, new, 0, &[], stops, &[], &mut sampler, &cancel, &mut |e| {
            if let Event::Token(t) = e {
                out.push(t)
            }
        })
        .unwrap();
    out
}

/// Going back to a checkpoint, the snapshot or a slot and running the rest of the prompt again gives the same answer
/// as the first run, whatever the cache held in between; a checkpoint another conversation rewrote is refused; a slot
/// holds the rows in use only.
#[test]
fn checkpoints_snapshots_and_slots_return_to_the_same_state() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let mut engine = Engine::new(model, None, 4096).unwrap();
    let ids = prompt(700);
    let stops = [(300, "mid".to_string())];
    let first = run(&mut engine, false, &ids, &stops, 24);
    // (a checkpoint holds the ring slots of its 300 rows: 12 MB, not the whole rings)
    let held = engine.checkpoint_bytes("mid").expect("the checkpoint");
    assert!(held < 16 << 20, "a checkpoint of 300 rows holds {held} bytes");
    // the checkpoint inside the prompt: back to it and on from there
    engine.load_checkpoint("mid", None).unwrap();
    assert_eq!(engine.len(), 300);
    assert_eq!(run(&mut engine, false, &ids[300..], &[], 24), first, "from the checkpoint");
    // the snapshot of the last prompt (the 700 tokens) with 5 more: the answer of the prompt run in one piece
    let extra = prompt(5).into_iter().map(|t| t + 1).collect::<Vec<_>>();
    let from_snap = run(&mut engine, true, &extra, &[], 16);
    engine.reset();
    let whole = run(&mut engine, false, &[ids.clone(), extra.clone()].concat(), &[], 16);
    assert_eq!(from_snap, whole, "from the snapshot");
    // a slot keeps the state while another conversation runs, and holds the rows in use only
    let at = engine.len();
    let bytes = engine.save("keep").unwrap();
    // (the rings hold the slots in use only: 700 rows are 28 MB of them, the 13 global layers' rows 5 MB; the whole rings are 160 MB)
    assert!(bytes < 48 << 20, "a slot of {at} rows holds {bytes} bytes");
    assert_eq!(engine.slot_bytes("keep"), Some(bytes));
    let next = prompt(7).into_iter().map(|t| t + 2).collect::<Vec<_>>();
    let a = run(&mut engine, false, &next, &[], 12);
    let other = prompt(500).into_iter().rev().collect::<Vec<_>>();
    engine.reset();
    run(&mut engine, false, &other, &[], 8);
    // the other conversation started at row 0: no checkpoint of the first one is left to be asked for
    let live = engine.len();
    assert!(engine.load_checkpoint("mid", None).is_err(), "rows below the checkpoint were rewritten");
    assert_eq!(engine.len(), live, "a refused restore changes nothing");
    engine.load("keep").unwrap();
    assert_eq!(engine.len(), at, "the slot's length");
    assert_eq!(run(&mut engine, false, &next, &[], 12), a, "from the slot");
}

/// A resize carries the global rows of a kept checkpoint above the live length too: going back to it afterwards and reading the rest
/// of the prompt gives the first run's answer.
#[test]
fn a_resize_keeps_the_rows_of_a_checkpoint_above_the_live_length() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let mut engine = Engine::new(model, None, 4096).unwrap();
    let ids = prompt(700);
    let stops = [(300, "mid".to_string()), (600, "late".to_string())];
    let first = run(&mut engine, false, &ids, &stops, 16);
    // the live length goes back below the later checkpoint (its rows stay in the cache)
    engine.load_checkpoint("mid", None).unwrap();
    assert_eq!(engine.len(), 300);
    engine.resize(8192).unwrap();
    engine.load_checkpoint("late", None).unwrap();
    assert_eq!(engine.len(), 600);
    assert_eq!(run(&mut engine, false, &ids[600..], &[], 16), first, "from the checkpoint above the live length");
}

/// The first start on a Mac measures which prompts the Neural Engine reads and keeps the seconds; the second start reads the
/// file and plans the same, without measuring. The table is printed beside the built-in one (an M5 Air's).
#[test]
fn the_first_start_measures_once_and_the_second_reads_it() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let cache = std::env::temp_dir().join(format!("micrinf-muse-measure-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    let mut first = Model::load(&dir).unwrap();
    let builtin = first.ane_costs().cloned();
    let t = std::time::Instant::now();
    first.tune_ane(Some(&cache), &dir);
    let measuring = t.elapsed().as_secs_f64();
    let measured = first.ane_costs().cloned();
    drop(first);
    assert!(cache.join("measured-costs.txt").is_file(), "the table was kept");
    let mut second = Model::load(&dir).unwrap();
    let t = std::time::Instant::now();
    second.tune_ane(Some(&cache), &dir);
    let reading = t.elapsed().as_secs_f64();
    println!("built-in {builtin:?}\nmeasured {measured:?} in {measuring:.1} s\nsecond start {reading:.2} s");
    assert_eq!(second.ane_costs().cloned(), measured, "the second start plans from the file");
    assert!(reading < 1.0, "reading the file took {reading} s");
    assert!(measuring < 5.0, "the measurement took {measuring} s");
    let _ = std::fs::remove_dir_all(&cache);
}

fn guarded(
    engine: &mut Engine,
    ids: &[u32],
    new: usize,
    drafts: usize,
    repeat: Repeat,
    ban: Vec<u32>,
) -> (Vec<u32>, Reason) {
    engine.reset();
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    // (the text of a token: its id spelled out, which has no break or code in it)
    let texts = TokenBytes(std::sync::Arc::new((0..202_048u32).map(|i| format!("t{i} ").into_bytes()).collect()));
    let opts = SampleOpts { repeat, ban, presence_penalty: 0.3, ..SampleOpts::default() };
    let mut sampler = Sampler::new(opts).with_texts(Some(texts));
    let (reason, _) = engine
        .generate(false, ids, new, drafts, &[], &[], &[], &mut sampler, &cancel, &mut |e| {
            if let Event::Token(t) = e {
                out.push(t)
            }
        })
        .unwrap();
    (out, reason)
}

/// The repetition guard, a ban and the presence penalty judge every row of a verify pass with the history of its own branch:
/// the greedy answer with the draft (trees, and a line of 7) is the answer without it, on a text that repeats (where the
/// DRY penalty acts) and on an ordinary one, and a loop stop ends at the same token.
#[test]
fn the_repetition_guard_gives_the_same_answers_with_the_draft() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let model = Model::load(&dir).unwrap();
    let draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    let mut engine = Engine::new(model, Some(draft), 2048).unwrap();
    let period = prompt(8);
    let repeating: Vec<u32> = (0..40).flat_map(|_| period.clone()).collect();
    let dry = Repeat { multiplier: 3.0, ..Repeat::default() };
    let stop = Repeat { loop_stop: 3, ..Repeat::default() };
    let both = Repeat { multiplier: 3.0, loop_stop: 4, ..Repeat::default() };
    let ban = vec![period[0]];
    let mut acted = false;
    for (name, ids) in [("repeating", &repeating), ("ordinary", &prompt(300))] {
        for (what, repeat, ban) in [("dry", dry, vec![]), ("stop", stop, vec![]), ("both and a ban", both, ban.clone())]
        {
            let plain = guarded(&mut engine, ids, 96, 0, repeat, ban.clone());
            let unguarded = guarded(&mut engine, ids, 96, 0, Repeat::default(), vec![]);
            acted |= plain.0 != unguarded.0;
            for drafts in [ADAPTIVE, 7] {
                let with = guarded(&mut engine, ids, 96, drafts, repeat, ban.clone());
                assert_eq!(with, plain, "{name}, {what}, drafts {drafts:?}");
            }
            println!("{name}, {what}: {} tokens, {:?}", plain.0.len(), plain.1);
            if name == "repeating" && what == "stop" {
                assert_eq!(plain.1, Reason::Loop, "the loop stop ended the repeating text");
            }
        }
    }
    assert!(acted, "the guard changed no answer: the text did not make it act");
}
