//! Tree verify passes (engine/tree.rs) on the real model: every row of a 16-row tree (branches at several depths,
//! dense and sparse attention, every position mod 4) gives exactly the logits and greedy token of plain decoding
//! along its path, with and without the presence penalty; committing a root path (the main chain, side branches,
//! the root alone) continues exactly like plain decoding, and the path's captured feature rows move to rows 0..k.
use micrinf_engine_metal::engine::sums::{set_sums, Sums};
use micrinf_engine_metal::engine::{Engine, EngineOpts, TREE_MAX_ROWS};

/// rows of the test trees (guard flags cover 16 rows: exact trees stay at most 16)
const ROWS: usize = 16;
const _: () = assert!(ROWS <= TREE_MAX_ROWS);

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

const CAPTURE: [usize; 5] = [20, 24, 28, 32, 36];

/// 16 rows: the main chain 0..5 (greedy tokens), branches off rows 0, 1, 2 and 6, depth up to 5
const PARENTS: [i32; 16] = [-1, 0, 1, 2, 3, 4, 0, 6, 7, 2, 9, 1, 11, 12, 6, 14];

fn engine(dir: &std::path::Path) -> Engine {
    let mut o = EngineOpts::new(dir);
    o.capacity = 8192;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    e.set_capture(&CAPTURE).unwrap();
    e.enable_tree().unwrap();
    e
}

fn path(r: usize) -> Vec<usize> {
    let mut p = vec![r];
    while PARENTS[*p.last().unwrap()] >= 0 {
        p.push(PARENTS[*p.last().unwrap()] as usize);
    }
    p.reverse();
    p
}

/// Feature rows of the last verify call as raw fp16.
fn features(e: &Engine) -> Vec<u16> {
    e.settle().unwrap();
    let f = e.spec_features().expect("features captured");
    let n = f.rows * micrinf_engine_metal::dflash::FEAT;
    f.buf.to_vec::<u16>()[f.offset / 2..f.offset / 2 + n].to_vec()
}

/// The response state before the tree's root token: presence penalty `p` with g0 generated.
fn guards(e: &mut Engine, p: f32, g0: u32) {
    e.penalty_reset(p, 0.0);
    e.penalty_add(g0);
}

#[test]
fn tree_rows_are_decode_steps_and_commits_continue_like_decoding() {
    let Some(model) = crate::model() else { return };
    // dense (600..603) and sparse (> 2051 tokens) attention, the tree's root at every position mod 4
    let all = [(600, 1, 0.0), (601, 2, 1.5), (602, 3, 0.0), (603, 4, 0.0), (2300, 5, 0.0), (2302, 6, 1.5)];
    rows_and_commits(&mut engine(&model.dir), &all);
}

/// The same with every sum in value order on the plain cores (engine/sums.rs).
#[test]
fn tree_rows_are_decode_steps_on_the_plain_cores() {
    let Some(model) = crate::model() else { return };
    set_sums(Sums::Cores);
    let mut e = engine(&model.dir);
    rows_and_commits(&mut e, &[(601, 2, 1.5), (2300, 5, 0.0)]);
    set_sums(Sums::Mixed);
}

/// `cases`: prompt length, its salt, presence penalty
fn rows_and_commits(e: &mut Engine, cases: &[(usize, u32, f32)]) {
    assert_eq!(PARENTS.len(), ROWS);
    for &(n, salt, p) in cases {
        e.reset();
        let pr = prompt(n, salt);
        let g0 = e.prefill(&pr, &mut |_, _| {}).unwrap().step.token;
        let snap = e.snapshot();
        guards(e, p, g0);
        // the main chain: greedy tokens
        let mut g = vec![g0];
        for _ in 0..8 {
            let t = e.step(*g.last().unwrap()).unwrap().token;
            e.penalty_add(t);
            g.push(t);
        }
        let ids: Vec<u32> =
            (0..16).map(|r| if r <= 5 { g[r] } else { 1000 + ((r as u32) * 7907 + salt * 31) % 30000 }).collect();
        e.restore(&snap);
        guards(e, p, g0);
        let t = e.spec_verify_tree(&ids, &PARENTS).unwrap();
        let lg: Vec<Vec<f32>> = (0..16).map(|r| e.spec_logits(r)).collect();
        let feat = features(e);
        // drop the pass (commit the root) before the reference decoding
        e.spec_commit_tree(&[0]).unwrap();
        for r in 0..16 {
            e.restore(&snap);
            guards(e, p, g0);
            let mut tok = 0;
            for (j, &a) in path(r).iter().enumerate() {
                tok = e.step(ids[a]).unwrap().token;
                if j + 1 < path(r).len() {
                    e.penalty_add(ids[path(r)[j + 1]]);
                }
            }
            assert_eq!(t[r], tok, "n {n} p {p}: row {r} (path {:?})", path(r));
            let want = e.logits();
            let same = want.iter().zip(&lg[r]).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "n {n} p {p}: row {r}: logits differ from the decode step's");
        }
        // commits of root paths, then plain decoding on
        let fw = micrinf_engine_metal::dflash::FEAT;
        for keep_path in [
            vec![0],
            vec![0, 1, 2, 3, 4, 5],
            vec![0, 6, 7, 8],
            vec![0, 1, 2, 9, 10],
            vec![0, 1, 11, 12, 13],
            vec![0, 6, 14, 15],
        ] {
            // reference: plain decoding along the path, its greedy token (the bonus), then 6 more steps
            e.restore(&snap);
            guards(e, p, g0);
            let mut cur = 0;
            for (j, &a) in keep_path.iter().enumerate() {
                cur = e.step(ids[a]).unwrap().token;
                if j + 1 < keep_path.len() {
                    e.penalty_add(ids[keep_path[j + 1]]);
                }
            }
            let mut want = vec![cur];
            e.penalty_add(cur);
            for _ in 0..6 {
                cur = e.step(cur).unwrap().token;
                e.penalty_add(cur);
                want.push(cur);
            }
            // tree verify + commit, then the same steps
            e.restore(&snap);
            guards(e, p, g0);
            let pos0 = e.pos;
            let t = e.spec_verify_tree(&ids, &PARENTS).unwrap();
            let last = *keep_path.last().unwrap();
            assert_eq!(t[last], want[0], "n {n}: bonus after {keep_path:?}");
            e.spec_commit_tree(&keep_path).unwrap();
            assert_eq!(e.pos, pos0 + keep_path.len());
            // the path's drafts were emitted
            for &r in &keep_path[1..] {
                e.penalty_add(ids[r]);
            }
            let f = features(e);
            for (d, &r) in keep_path.iter().enumerate() {
                assert!(
                    f[d * fw..(d + 1) * fw] == feat[r * fw..(r + 1) * fw],
                    "n {n}: feature row {d} after {keep_path:?}"
                );
            }
            let mut cur = t[last];
            e.penalty_add(cur);
            for (j, w) in want.iter().enumerate().skip(1) {
                cur = e.step(cur).unwrap().token;
                e.penalty_add(cur);
                assert_eq!(cur, *w, "n {n} p {p}: token {j} after committing {keep_path:?}");
            }
        }
        eprintln!("n {n} p {p}: 16 tree rows = decode steps (logits bit for bit), 6 root paths commit like decoding");
    }
}

/// Two tree passes in a row (the second one's root continuing the first's accepted path) equal decode steps.
#[test]
fn consecutive_tree_passes() {
    let Some(model) = crate::model() else { return };
    let mut e = engine(&model.dir);
    let pr = prompt(900, 9);
    let g0 = e.prefill(&pr, &mut |_, _| {}).unwrap().step.token;
    let snap = e.snapshot();
    let mut g = vec![g0];
    for _ in 0..30 {
        let t = e.step(*g.last().unwrap()).unwrap().token;
        g.push(t);
    }
    e.restore(&snap);
    // cycles: a tree whose main chain is the greedy continuation for `a` rows, then a wrong token; side branches
    let mut cur = 0usize;
    for (cycle, a) in [3usize, 1, 5, 0, 2, 4].into_iter().enumerate() {
        let mut ids = vec![g[cur]];
        let mut parents = vec![-1i32];
        for d in 1..=5 {
            ids.push(if d <= a { g[cur + d] } else { 1234 + d as u32 });
            parents.push(d as i32 - 1);
        }
        // a sibling of every main-chain row (never the greedy token)
        for d in 1..=4 {
            ids.push(if g[cur + d] == 777 { 778 } else { 777 });
            parents.push(d as i32 - 1);
        }
        let t = e.spec_verify_tree(&ids, &parents).unwrap();
        for d in 0..=a {
            assert_eq!(t[d], g[cur + d + 1], "cycle {cycle}: row {d}");
        }
        let keep: Vec<usize> = (0..=a).collect();
        e.spec_commit_tree(&keep).unwrap();
        cur += a + 1;
        // (a snapshot while the commit still runs)
        if cycle % 3 == 2 {
            let s = e.snapshot();
            assert_eq!(e.step(g[cur]).unwrap().token, g[cur + 1], "cycle {cycle}: a step after the snapshot");
            e.restore(&s);
        }
    }
    for j in 0..4 {
        let t = e.step(g[cur + j]).unwrap().token;
        assert_eq!(t, g[cur + j + 1], "plain step {j} after the cycles");
    }
    // a new conversation right after a commit
    e.restore(&snap);
    e.spec_verify_tree(&[g0, g[1]], &[-1, 0]).unwrap();
    e.spec_commit_tree(&[0, 1]).unwrap();
    e.reset();
    assert_eq!(e.prefill(&pr, &mut |_, _| {}).unwrap().step.token, g0, "a prompt after a commit and a reset");
    assert_eq!(e.step(g0).unwrap().token, g[1]);
    eprintln!("6 consecutive tree passes + commits = decode steps");
}

/// Trees of three sequences in one pass (Engine::forest_verify): tokens, logits and captured features of every row are
/// those of the sequence's own tree pass, and after the commits every sequence goes on like plain decoding. Dense and
/// sparse attention, a selected and parked sequences, a presence penalty in one of them, side branches kept.
#[test]
fn trees_of_several_sequences() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 3;
    let mut e = Engine::new(&o).unwrap();
    e.set_capture(&CAPTURE).unwrap();
    e.enable_tree().unwrap();
    let fw = micrinf_engine_metal::dflash::FEAT;
    let cases = [(601usize, 21u32, 0.0f32), (2302, 22, 1.5), (903, 23, 0.0)];
    // per pass and sequence: (parents, rows on the greedy path from the root, the path that is kept)
    type Tree = (&'static [i32], usize, &'static [usize]);
    let passes: [[Tree; 3]; 4] = [
        [(&[-1, 0, 1, 0, 3, 0], 2, &[0, 1, 2]), (&[-1, 0, 1, 2, 0, 4], 1, &[0, 4, 5]), (&[-1, 0, 1, 0], 0, &[0])],
        [
            (&[-1], 0, &[0]),
            (&[-1, 0, 1, 2, 3, 4, 5, 6, 0], 7, &[0, 1, 2, 3, 4, 5, 6, 7]),
            (&[-1, 0, 0, 2], 0, &[0, 2, 3]),
        ],
        [(&[-1, 0, 0, 2, 3], 0, &[0, 2, 3, 4]), (&[-1, 0], 1, &[0, 1]), (&[-1, 0, 1, 2, 3, 4, 5, 2], 5, &[0, 1, 2, 7])],
        [(&[-1, 0, 1], 2, &[0, 1, 2]), (&[-1, 0, 1], 2, &[0, 1]), (&[-1, 0, 1], 2, &[0, 1, 2])],
    ];
    let mut snaps = Vec::new();
    let mut roots = Vec::new();
    for (q, &(n, salt, _)) in cases.iter().enumerate() {
        e.select(q).unwrap();
        assert!(e.reserve(n + 200).unwrap());
        roots.push(e.prefill(&prompt(n, salt), &mut |_, _| {}).unwrap().step.token);
        snaps.push(e.snapshot());
    }
    // each sequence alone: its tree passes, then plain decoding
    let mut alone = Vec::new();
    for (q, &(_, salt, p)) in cases.iter().enumerate() {
        e.select(q).unwrap();
        let mut root = roots[q];
        let mut seen = Vec::new();
        e.restore(&snaps[q]);
        guards(&mut e, p, root);
        for (i, pass) in passes.iter().enumerate() {
            let (parents, on, keep) = pass[q];
            // the greedy continuation, for the rows that shall hold it
            let s = e.snapshot();
            let mut g = vec![root];
            for _ in 0..on {
                let t = e.step(*g.last().unwrap()).unwrap().token;
                e.penalty_add(t);
                g.push(t);
            }
            e.restore(&s);
            guards(&mut e, p, roots[q]);
            seen.iter().flat_map(|x: &Seen| &x.kept).for_each(|&t| e.penalty_add(t));
            let ids: Vec<u32> = (0..parents.len())
                .map(|r| if r <= on { g[r] } else { 1000 + (r as u32 * 7907 + salt * 31 + i as u32) % 30000 })
                .collect();
            let toks = e.spec_verify_tree(&ids, parents).unwrap();
            let logits = (0..ids.len()).map(|r| e.spec_logits(r)).collect();
            e.spec_commit_tree(keep).unwrap();
            let feat = features(&e)[..keep.len() * fw].to_vec();
            root = toks[*keep.last().unwrap()];
            let kept: Vec<u32> = keep[1..].iter().map(|&r| ids[r]).chain([root]).collect();
            kept.iter().for_each(|&t| e.penalty_add(t));
            seen.push(Seen { ids, toks, logits, feat, kept });
        }
        let mut after = vec![root];
        for _ in 0..8 {
            let t = e.step(*after.last().unwrap()).unwrap().token;
            e.penalty_add(t);
            after.push(t);
        }
        alone.push((seen, after));
    }
    // together, with each of the sequences selected once
    for sel in 0..3 {
        for q in 0..3 {
            e.select(q).unwrap();
            e.restore(&snaps[q]);
            guards(&mut e, cases[q].2, roots[q]);
        }
        e.select(sel).unwrap();
        // (the order of the trees in the pass is not the sequences')
        let order = [(sel + 1) % 3, sel, (sel + 2) % 3];
        for (i, pass) in passes.iter().enumerate() {
            let x: Vec<_> = order.iter().map(|&q| (q, &alone[q].0[i].ids[..], pass[q].0)).collect();
            let toks = e.forest_verify(&x).unwrap();
            for (g, &q) in order.iter().enumerate() {
                let want = &alone[q].0[i];
                assert_eq!(toks[g], want.toks, "pass {i}, sequence {q}: tokens");
                let r0 = e.forest_row(q).unwrap();
                for (r, w) in want.logits.iter().enumerate() {
                    let same = e.spec_logits(r0 + r).iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "pass {i}, sequence {q}, row {r}: logits differ from its own pass");
                }
            }
            e.forest_commit(&order.map(|q| pass[q].2)).unwrap();
            e.settle().unwrap();
            for &q in &order {
                let want = &alone[q].0[i];
                let f = e.forest_features(q).unwrap();
                let got = &f.buf.to_vec::<u16>()[f.offset / 2..f.offset / 2 + want.feat.len()];
                assert!(got == &want.feat[..], "pass {i}, sequence {q}: features of the kept path");
                want.kept.iter().for_each(|&t| e.penalty_add_slot(q, t));
            }
        }
        for q in 0..3 {
            e.select(q).unwrap();
            for w in alone[q].1.windows(2) {
                let t = e.step(w[0]).unwrap().token;
                e.penalty_add(t);
                assert_eq!(t, w[1], "sequence {q}: plain decoding after the passes (selected: {sel})");
            }
        }
    }
    eprintln!("trees of 3 sequences in one pass = their own passes (4 passes, each sequence selected once)");
}

/// What one tree pass of a sequence gave.
struct Seen {
    ids: Vec<u32>,
    toks: Vec<u32>,
    logits: Vec<Vec<f32>>,
    feat: Vec<u16>,
    /// the tokens emitted: the kept drafts and the one after them
    kept: Vec<u32>,
}
