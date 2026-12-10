//! Merged decode passes (engine/multi.rs): rows of several sequences (engine/seq.rs: the selected one and parked
//! ones, each with its own KV region, DeltaNet / PLE / penalty state) in one forward give every sequence exactly the
//! tokens of its own decode steps, with one row per sequence and with draft rows (2 + 1 + 1), dense (< 2051 tokens)
//! and sparse attention. Loads the model, so it runs only when `MICRINF_TEST_MODEL=<model dir>` is set (under the GPU
//! lock):
//!   MICRINF_TEST_MODEL=~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac \
//!     cargo test --release -p micrinf-engine-metal --test merged -- --nocapture
use micrinf_engine_metal::engine::{Engine, EngineOpts};

/// splitmix64
struct Rng(u64);
impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// temperature 0.7 / top-k 20 / top-p 0.8 sampling over vocabulary-A logits (as the server's non-thinking default);
/// returns the logit index
fn sample(logits: &[f32], rng: &mut Rng) -> usize {
    let mut c: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &l)| (l / 0.7, i)).collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0));
    c.truncate(20);
    let m = c[0].0;
    let mut p: Vec<f64> = c.iter().map(|x| ((x.0 - m) as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= z);
    let (mut acc, mut n) = (0.0, 0);
    for &x in &p {
        if n > 0 && acc >= 0.8 {
            break;
        }
        acc += x;
        n += 1;
    }
    let z: f64 = p[..n].iter().sum();
    let mut u = rng.f64() * z;
    for j in 0..n {
        if u < p[j] {
            return c[j].1;
        }
        u -= p[j];
    }
    c[n - 1].1
}

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

/// The tests each load the model (~20 GB): one at a time, whatever `--test-threads` says.
static MODEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn merged_passes_match_decode_steps() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 3;
    let mut e = Engine::new(&o).unwrap();
    e.enable_verify().unwrap();
    // 2600 tokens: sparse attention; 700 / 300: dense
    let prompts = [prompt(700, 1), prompt(2600, 2), prompt(300, 3)];
    let n = 20;
    let mut snaps = Vec::new();
    let mut first = Vec::new();
    for (q, p) in prompts.iter().enumerate() {
        e.select(q).unwrap();
        assert!(e.reserve(p.len() + n + 8).unwrap());
        first.push(e.prefill(p, &mut |_, _| {}).unwrap().step.token);
        snaps.push(e.snapshot());
    }
    // reference: decode steps of each sequence alone
    let mut want = Vec::new();
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        let mut t = vec![first[q]];
        for _ in 0..n {
            let s = e.step(*t.last().unwrap()).unwrap();
            t.push(s.token);
        }
        want.push(t);
    }
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
    }
    // merged: 6 passes of one row per sequence, then passes of 2 + 1 + 1 rows (sequence 0's draft = its reference
    // continuation, accepted while the pass agrees)
    let slots = [0usize, 1, 2];
    let mut got: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pass = 0;
    while got.iter().all(|g| g.len() < n) {
        let ids: Vec<Vec<u32>> = (0..3)
            .map(|q| {
                let l = got[q].len();
                let mut v = vec![got[q][l - 1]];
                if pass >= 6 && q == 0 {
                    v.push(want[0][l]);
                }
                v
            })
            .collect();
        let idr: Vec<&[u32]> = ids.iter().map(|v| &v[..]).collect();
        let res = e.multi_verify(&slots, &idr).unwrap();
        let mut keeps = Vec::new();
        for q in 0..3 {
            let mut keep = 1;
            while keep < ids[q].len() && res[q][keep - 1] == ids[q][keep] {
                keep += 1;
            }
            got[q].extend_from_slice(&res[q][..keep]);
            keeps.push(keep);
        }
        e.multi_commit(&slots, &keeps).unwrap();
        pass += 1;
    }
    for q in 0..3 {
        let l = got[q].len();
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: merged tokens differ from its decode steps");
        eprintln!("sequence {q}: {l} tokens equal");
    }
    // the sequences continue as single sequences afterwards (state committed into the parked / selected fields)
    for q in 0..3 {
        e.select(q).unwrap();
        assert_eq!(e.pos, prompts[q].len() + got[q].len() - 1, "sequence {q}: position");
    }
}

/// Sampled decoding with presence penalty 1.5 and banned tokens: the logits of every merged row (row 0 of each
/// sequence, and the draft row of a sequence with 2 rows) equal the logits of that sequence's own decode step bit for
/// bit, so the same RNG stream samples the same tokens.
#[test]
fn merged_passes_match_sampled_decode() {
    let _one = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = std::env::var_os("MICRINF_TEST_MODEL") else {
        eprintln!("MICRINF_TEST_MODEL not set: skipped");
        return;
    };
    let mut o = EngineOpts::new(std::path::PathBuf::from(model));
    o.capacity = 16384;
    o.mtp = 0;
    o.seqs = 3;
    let mut e = Engine::new(&o).unwrap();
    e.enable_verify().unwrap();
    let prompts = [prompt(700, 4), prompt(2600, 5), prompt(300, 6)];
    let n = 16;
    let ban = [1001u32, 1002, 1003];
    let pen = |e: &mut Engine| {
        e.penalty_reset(1.5, 0.0);
        e.ban_set(&ban, None);
    };
    let mut snaps = Vec::new();
    let mut first = Vec::new();
    for (q, p) in prompts.iter().enumerate() {
        e.select(q).unwrap();
        assert!(e.reserve(p.len() + n + 8).unwrap());
        first.push(e.prefill(p, &mut |_, _| {}).unwrap().step.token);
        snaps.push(e.snapshot());
    }
    // reference: each sequence alone, sampled decode steps (logits kept)
    let mut want: Vec<Vec<u32>> = Vec::new();
    let mut want_l: Vec<Vec<Vec<f32>>> = Vec::new();
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        pen(&mut e);
        e.penalty_add(first[q]);
        let mut rng = Rng(100 + q as u64);
        let (mut t, mut ls) = (vec![first[q]], Vec::new());
        for _ in 0..n {
            e.step(*t.last().unwrap()).unwrap();
            let l = e.logits();
            let tok = e.vocab_map[sample(&l, &mut rng)] as u32;
            e.penalty_add(tok);
            t.push(tok);
            ls.push(l);
        }
        want.push(t);
        want_l.push(ls);
    }
    for q in 0..3 {
        e.select(q).unwrap();
        e.restore(&snaps[q]);
        pen(&mut e);
        e.penalty_add(first[q]);
    }
    // merged: one row each; from pass 4 sequence 0 has 2 rows (its draft = its reference token, accepted when the
    // sampled row-0 token equals it, as speculative sampling with a deterministic draft would)
    let slots = [0usize, 1, 2];
    let mut rngs: Vec<Rng> = (0..3).map(|q| Rng(100 + q as u64)).collect();
    let mut got: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut pass = 0;
    let mut rows_checked = 0;
    while got.iter().all(|g| g.len() < n) {
        let ids: Vec<Vec<u32>> = (0..3)
            .map(|q| {
                let l = got[q].len();
                let mut v = vec![got[q][l - 1]];
                if pass >= 4 && q == 0 {
                    v.push(want[0][l]);
                }
                v
            })
            .collect();
        let idr: Vec<&[u32]> = ids.iter().map(|v| &v[..]).collect();
        e.multi_verify(&slots, &idr).unwrap();
        let mut keeps = Vec::new();
        for q in 0..3 {
            let mut keep = 0;
            for row in 0..ids[q].len() {
                let l = e.multi_row_logits(q, row).unwrap();
                let step = got[q].len() - 1;
                assert!(l == want_l[q][step], "sequence {q} step {step}: merged row {row} logits differ");
                rows_checked += 1;
                let tok = e.vocab_map[sample(&l, &mut rngs[q])] as u32;
                got[q].push(tok);
                e.penalty_add_slot(q, tok);
                keep += 1;
                // the next row (draft) holds only if this row's token is the draft
                if ids[q].get(row + 1) != Some(&tok) {
                    break;
                }
            }
            keeps.push(keep);
        }
        e.multi_commit(&slots, &keeps).unwrap();
        pass += 1;
    }
    for q in 0..3 {
        let l = got[q].len();
        assert_eq!(got[q][..], want[q][..l], "sequence {q}: sampled tokens differ");
        eprintln!("sequence {q}: {l} sampled tokens equal");
    }
    eprintln!("{rows_checked} merged rows: logits bit-identical to the decode steps");
}
