//! Presence-penalty kernels of the two-stage lm_head (`head_penalty_topk`, `head_penalty_argmax`, kernels/head.metal;
//! see src/engine/penalty.rs) against a CPU reference on synthetic logits (vocabulary A size, 3 verify rows), with no
//! model: candidate sets, final logits (bit for bit), greedy pick, the per-row verify drafts, the claim that the
//! final top-k equals a full-vocabulary penalized top-k (including penalized tokens leaving and unpenalized ones
//! entering the top-k, which a final-logits-only penalty would miss), and exact identity with the unpenalized
//! kernels (`head_block_topk`, `draft_mtp_argmax`) when the penalty is 0. Also the allowed-token mask (constrained
//! decoding): candidates are the top allowed entries, disallowed final logits are -inf, the pick is allowed. And the
//! script-switch penalty (engine/script.rs): B on the Latin-bitmap entries of the flagged rows, alone and with P. And
//! banned tokens: the ban bitmap in every row and the once token in the flagged rows get -inf, alone and with P, B
//! and the mask. And the DRY penalty (engine/repeat.rs): per-row (index, amount) lists added to the shift, alone and
//! with P, B and the ban. And the foreign-script penalty (engine/script.rs): F on the entries whose group is in the
//! row's mask, alone and with P and B.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
use crate::common;
use crate::common::Rng;
use micrinf_engine_metal::device::gpu::{Arg, Buffer};
use micrinf_engine_metal::qwen4::specs::mtp::{self as specs, i, Kernels};
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};
use std::collections::HashSet;

const V: usize = 148_000; // the crafted cases below are tuned for this size (kernels take any V: also checked at 148_104)
const BLOCK: usize = 2048;
const TOPK: usize = 64;
const NB: usize = V.div_ceil(BLOCK);
const R: usize = 3;
const HEAD: usize = 16;
/// rows with flags / DRY entries / path masks (engine/penalty.rs FLAGS)
const FL: usize = 16;
const WORDS: usize = V.div_ceil(32);

struct Case {
    /// exact (INT8 stage) and approximate (4-bit stage) logits, fp16 bits, R rows of V
    exact: Vec<u16>,
    approx: Vec<u16>,
    /// generated-token bitmap and verify drafts (row m penalizes drafts[..m])
    gen: Vec<bool>,
    drafts: Vec<u32>,
    p: f32,
    /// allowed-token mask (empty: off)
    allowed: Vec<bool>,
    /// script-switch penalty: B, the Latin bitmap (empty: none) and the row flags
    beta: f32,
    latin: Vec<bool>,
    flags: [bool; R],
    /// banned tokens (empty: off), the once token and the rows that ban it
    ban: Vec<bool>,
    once: Option<usize>,
    once_rows: [bool; R],
    /// DRY penalty on, and each row's (index, amount) entries (at most 16)
    dry_on: bool,
    dry: [Vec<(usize, f32)>; R],
    /// foreign-script penalty: F, Fw and the allowed groups, each entry's group (empty: all 0) and each row's mask
    foreign: f32,
    weak: f32,
    allow: u32,
    groups: Vec<u8>,
    group_rows: [u32; R],
}

/// Background logits ~ U(-4, 4) with approximate = exact + U(-0.01, 0.01); 600 "high" tokens per row at distinct
/// values on a 1/64 grid in [6, 15.4) with approximate = exact + 1/128; a cluster of 200 of them in block 5 holds
/// the 200 highest values.
/// Two thirds of the cluster, half of the other high tokens and 1 % of the rest are marked generated; the drafts are
/// high tokens not marked.
fn make_case(seed: u64, p: f32) -> Case {
    let mut r = Rng(seed);
    let mut exact = vec![0u16; R * V];
    let mut approx = vec![0u16; R * V];
    let mut gen = vec![false; V];
    let mut high: Vec<usize> = Vec::new();
    let mut seen = HashSet::new();
    while high.len() < 600 {
        let t = if high.len() < 200 { 5 * BLOCK + r.below(BLOCK) } else { r.below(V) };
        if seen.insert(t) {
            high.push(t);
        }
    }
    for (j, &t) in high.iter().enumerate() {
        // the cluster: two thirds generated (so its unpenalized stage-1 top 64 is mostly penalized tokens)
        if if j < 200 { j % 3 != 0 } else { j % 2 == 0 } {
            gen[t] = true;
        }
    }
    for g in gen.iter_mut() {
        if r.below(100) == 0 {
            *g = true;
        }
    }
    let drafts: Vec<u32> = high.iter().filter(|&&t| !gen[t]).take(R - 1).map(|&t| t as u32).collect();
    for m in 0..R {
        let row = m * V;
        for t in 0..V {
            exact[row + t] = f32_to_f16(r.f() * 8.0 - 4.0);
        }
        // a per-row permutation of the grid values over the high tokens; the cluster holds the 200 highest
        let mut vals: Vec<usize> = (400..600).collect();
        let mut rest: Vec<usize> = (0..400).collect();
        for v in [&mut vals, &mut rest] {
            for k in (1..v.len()).rev() {
                v.swap(k, r.below(k + 1));
            }
        }
        vals.extend(rest);
        for t in 0..V {
            approx[row + t] = f32_to_f16(f16_to_f32(exact[row + t]) + (r.f() - 0.5) * 0.02);
        }
        for (j, &t) in high.iter().enumerate() {
            let e = 6.0 + vals[j] as f32 / 64.0;
            exact[row + t] = f32_to_f16(e);
            // the 4-bit error of the high tokens: a common bias (order-preserving, values exact in fp16)
            approx[row + t] = f32_to_f16(e + 1.0 / 128.0);
        }
    }
    Case {
        exact,
        approx,
        gen,
        drafts,
        p,
        allowed: vec![],
        beta: 0.0,
        latin: vec![],
        flags: [false; R],
        ban: vec![],
        once: None,
        once_rows: [false; R],
        dry_on: false,
        dry: Default::default(),
        foreign: 0.0,
        weak: 0.0,
        allow: 0,
        groups: vec![],
        group_rows: [0; R],
    }
}

/// the shift of entry t in row m (0: none): P if presence-penalized, + B if Latin in a flagged row, + the DRY amount
/// (kernel order)
fn amount(c: &Case, m: usize, t: usize) -> f32 {
    let mut s = 0.0f32;
    if c.p != 0.0 && (c.gen[t] || c.drafts[..m].contains(&(t as u32))) {
        s = c.p;
    }
    if c.beta != 0.0 && c.flags[m] && c.latin.get(t) == Some(&true) {
        s += c.beta;
    }
    if c.foreign != 0.0 {
        let g = c.groups.get(t).copied().unwrap_or(0);
        if (c.group_rows[m] >> g) & 1 != 0 {
            s += if (c.allow >> g) & 1 != 0 { c.weak } else { c.foreign };
        }
    }
    if c.dry_on {
        for &(i, a) in &c.dry[m] {
            if i == t {
                s += a;
            }
        }
    }
    s
}

fn penalized(c: &Case, m: usize, t: usize) -> bool {
    amount(c, m, t) != 0.0
}

/// -inf in row m: disallowed by the mask, banned, or the once token in a flagged row
fn masked(c: &Case, m: usize, t: usize) -> bool {
    (!c.allowed.is_empty() && !c.allowed[t])
        || c.ban.get(t) == Some(&true)
        || (!c.ban.is_empty() && c.once == Some(t) && c.once_rows[m])
}

const NEG_INF: u16 = 0xFC00;

fn shift(c: &Case, m: usize, t: usize, h: u16) -> u16 {
    f32_to_f16(f16_to_f32(h) - amount(c, m, t))
}

/// head_block_topk's unique key: fp16 order bits << 16 | (0xFFFF - index in block)
fn key(h: u16, local: usize) -> u32 {
    let ord = if h & 0x8000 != 0 { !h } else { h | 0x8000 };
    ((ord as u32) << 16) | (0xFFFF - local as u32)
}

/// CPU stage 1: per (row, block) the TOPK entries by (penalized when `pen_stage1`) approximate key
fn cpu_cand(c: &Case, pen_stage1: bool) -> Vec<HashSet<usize>> {
    let mut out = Vec::new();
    for m in 0..R {
        for b in 0..NB {
            let mut keys: Vec<(u32, usize)> = (b * BLOCK..((b + 1) * BLOCK).min(V))
                .map(|t| {
                    let a = c.approx[m * V + t];
                    let a = if pen_stage1 && penalized(c, m, t) { shift(c, m, t, a) } else { a };
                    // disallowed: below every allowed key, unique
                    let k = if masked(c, m, t) { 0xFFFF - (t - b * BLOCK) as u32 } else { key(a, t - b * BLOCK) };
                    (k, t)
                })
                .collect();
            keys.sort_by_key(|k| std::cmp::Reverse(k.0));
            out.push(keys.iter().take(TOPK).map(|k| k.1).collect());
        }
    }
    out
}

/// CPU final logits of row m: exact on the candidates, approximate elsewhere, then the penalty
fn cpu_final(c: &Case, cand: &[HashSet<usize>], m: usize) -> Vec<u16> {
    let in_cand: HashSet<usize> = (0..NB).flat_map(|b| cand[m * NB + b].iter().copied()).collect();
    (0..V)
        .map(|t| {
            let v = if in_cand.contains(&t) { c.exact[m * V + t] } else { c.approx[m * V + t] };
            if masked(c, m, t) {
                NEG_INF
            } else if penalized(c, m, t) {
                shift(c, m, t, v)
            } else {
                v
            }
        })
        .collect()
}

/// indices of the k largest fp16 values (ties: lower index first)
fn topk(row: &[u16], k: usize) -> Vec<usize> {
    let mut ix: Vec<usize> = (0..row.len()).collect();
    ix.sort_by(|&a, &b| f16_to_f32(row[b]).total_cmp(&f16_to_f32(row[a])).then(a.cmp(&b)));
    ix.truncate(k);
    ix
}

struct Gpus {
    gpu: common::Held,
    k: Kernels,
}

fn tb() -> Vec<(&'static str, micrinf_engine_metal::specs::mlx_kernel::TArg)> {
    vec![("V", i(V)), ("BLOCK", i(BLOCK)), ("TOPK", i(TOPK))]
}
fn ta() -> Vec<(&'static str, micrinf_engine_metal::specs::mlx_kernel::TArg)> {
    vec![("V", i(V)), ("VP", i(V))]
}

fn setup() -> Option<Gpus> {
    Some(build(common::gpu()?))
}

fn build(gpu: common::Held) -> Gpus {
    let insts = vec![
        specs::spec("head_penalty_topk").instance(&tb()),
        specs::spec("head_penalty_argmax").instance(&ta()),
        specs::spec("head_block_topk").instance(&tb()),
        specs::spec("draft_mtp_argmax").instance(&ta()),
    ];
    let k = Kernels::build(&gpu, &insts).unwrap();
    Gpus { gpu, k }
}

fn pen_buffer(g: &Gpus, c: &Case) -> Buffer {
    let xw = HEAD + 4 * WORDS + 5 + 4 * FL + 32 * FL;
    let mut w = vec![0u32; xw + 3 + FL + V.div_ceil(8)];
    w[0] = c.p.to_bits();
    w[1..HEAD].fill(u32::MAX);
    for (e, &d) in c.drafts.iter().enumerate() {
        w[1 + e] = d;
    }
    for (t, &on) in c.gen.iter().enumerate() {
        if on {
            w[HEAD + t / 32] |= 1 << (t % 32);
        }
    }
    if !c.allowed.is_empty() {
        w[HEAD + WORDS] = 1;
        for (t, &on) in c.allowed.iter().enumerate() {
            if on {
                w[HEAD + WORDS + 1 + t / 32] |= 1 << (t % 32);
            }
        }
    }
    let sw = HEAD + 2 * WORDS + 1;
    w[sw] = c.beta.to_bits();
    for (m, &f) in c.flags.iter().enumerate() {
        w[sw + 1 + m] = f as u32;
    }
    for (t, &on) in c.latin.iter().enumerate() {
        if on {
            w[sw + 1 + FL + t / 32] |= 1 << (t % 32);
        }
    }
    let bw = HEAD + 3 * WORDS + 2 + FL;
    if !c.ban.is_empty() {
        w[bw] = 1;
        w[bw + 1] = c.once.map_or(u32::MAX, |t| t as u32);
        for (m, &f) in c.once_rows.iter().enumerate() {
            w[bw + 2 + m] = f as u32;
        }
        for (t, &on) in c.ban.iter().enumerate() {
            if on {
                w[bw + 2 + FL + t / 32] |= 1 << (t % 32);
            }
        }
    }
    let dw = HEAD + 4 * WORDS + 4 + 2 * FL;
    w[dw] = c.dry_on as u32;
    for (m, list) in c.dry.iter().enumerate() {
        w[dw + 1 + m] = list.len() as u32;
        for (e, &(i, a)) in list.iter().enumerate() {
            w[dw + 1 + FL + 32 * m + 2 * e] = i as u32;
            w[dw + 1 + FL + 32 * m + 2 * e + 1] = a.to_bits();
        }
    }
    // chain rows: row m penalizes drafts 0..m
    for m in 0..FL {
        w[dw + 1 + 33 * FL + m] = (1u32 << m.min(HEAD - 1)) - 1;
    }
    w[xw] = c.foreign.to_bits();
    w[xw + 1] = c.weak.to_bits();
    w[xw + 2] = c.allow;
    for (m, &g) in c.group_rows.iter().enumerate() {
        w[xw + 3 + m] = g;
    }
    for (t, &g) in c.groups.iter().enumerate() {
        w[xw + 3 + FL + t / 8] |= (g as u32) << (4 * (t % 8));
    }
    g.gpu.buffer_from(&w).unwrap()
}

/// GPU: head_penalty_topk over the approximate logits, the exact rows scattered on the candidates (CPU),
/// head_penalty_argmax. Returns (candidates per (row, block) in kernel order, final logits, out).
fn run_pen(g: &Gpus, c: &Case) -> (Vec<i32>, Vec<u16>, Vec<i32>) {
    let logits = g.gpu.buffer_from(&c.approx).unwrap();
    let cand = g.gpu.buffer(R * NB * TOPK * 4).unwrap();
    let pen = pen_buffer(g, c);
    let vmap: Vec<i32> = (0..V as i32).map(|t| t + 1000).collect();
    let vmap = g.gpu.buffer_from(&vmap).unwrap();
    let out = g.gpu.buffer(2 * R * 4).unwrap();
    let pt = g.k.get("head_penalty_topk", &tb()).unwrap();
    g.gpu
        .run(|e| {
            e.dispatch(pt, &[Arg::from(&logits), Arg::from(&pen), Arg::from(&cand)], [NB * 256, R, 1], [256, 1, 1])
        })
        .unwrap();
    let cv = cand.to_vec::<i32>();
    // stage 2 (kQ8Rows + draft_mtp_scatter in the engine): exact values written over the candidates
    {
        // SAFETY: GPU idle
        let l = unsafe { logits.as_mut_slice::<u16>() };
        for m in 0..R {
            for &t in &cv[m * NB * TOPK..(m + 1) * NB * TOPK] {
                l[m * V + t as usize] = c.exact[m * V + t as usize];
            }
        }
    }
    let pa = g.k.get("head_penalty_argmax", &ta()).unwrap();
    g.gpu
        .run(|e| {
            e.dispatch(
                pa,
                &[Arg::from(&vmap), Arg::from(&pen), Arg::from(&logits), Arg::from(&out)],
                [1024, R, 1],
                [1024, 1, 1],
            )
        })
        .unwrap();
    (cv, logits.to_vec::<u16>(), out.to_vec::<i32>())
}

fn sets(cv: &[i32]) -> Vec<HashSet<usize>> {
    cv.chunks(TOPK).map(|ch| ch.iter().map(|&t| t as usize).collect()).collect()
}

fn check_against_cpu(g: &Gpus, c: &Case) -> Vec<Vec<u16>> {
    let (cv, fin, out) = run_pen(g, c);
    let want_cand = cpu_cand(c, true);
    let got_cand = sets(&cv);
    assert_eq!(got_cand.len(), want_cand.len());
    for (j, (a, b)) in got_cand.iter().zip(&want_cand).enumerate() {
        assert_eq!(a, b, "candidates of row {} block {}", j / NB, j % NB);
    }
    let mut rows = Vec::new();
    for m in 0..R {
        let want = cpu_final(c, &want_cand, m);
        let got = &fin[m * V..(m + 1) * V];
        let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "row {m}: {bad} final logits differ");
        let am = topk(&want, 1)[0];
        assert_eq!((out[2 * m] as usize, out[2 * m + 1]), (am, am as i32 + 1000), "row {m}: argmax");
        rows.push(want);
    }
    rows
}

#[test]
fn penalty_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p) in [(1u64, 1.5f32), (2, 0.25), (3, 2.0)] {
        let c = make_case(seed, p);
        check_against_cpu(&g, &c);
        println!("seed {seed} P {p}: candidates, final logits and argmax match the CPU reference ({R} rows)");
    }
}

/// The final top-k equals the top-k of the full exact penalized vector, with exact logits; the naive variant (penalty
/// on the final logits only) does not on the same data: penalized tokens leave the top-k and tokens from outside the
/// unpenalized stage-1 candidates enter it with their 4-bit approximate logits.
#[test]
fn penalized_topk_equals_full_vocab_topk() {
    let Some(g) = setup() else { return };
    // P = 1.5 + 1/128: penalized values fall between the 1/64 grid of the high tokens (no ties), every value exact
    let c = make_case(7, 1.5078125);
    let rows = check_against_cpu(&g, &c);
    let mut naive_differs = 0;
    for (m, fin) in rows.iter().enumerate() {
        let full: Vec<u16> = (0..V)
            .map(|t| if penalized(&c, m, t) { shift(&c, m, t, c.exact[m * V + t]) } else { c.exact[m * V + t] })
            .collect();
        let unpen: Vec<u16> = c.exact[m * V..(m + 1) * V].to_vec();
        for k in [20usize, 40, 64] {
            let want = topk(&full, k);
            assert_eq!(topk(fin, k), want, "row {m} top-{k}");
            // every token of the top-k carries its exact (stage-2) penalized logit
            assert!(want.iter().all(|&t| fin[t] == full[t]), "row {m} top-{k}: approximate logits");
            // the penalty changes the top-k (tokens leave and enter)
            let before: HashSet<usize> = topk(&unpen, k).into_iter().collect();
            let after: HashSet<usize> = want.iter().copied().collect();
            assert!(
                before.difference(&after).count() > 0 && after.difference(&before).count() > 0,
                "row {m} top-{k} unchanged"
            );
        }
        // naive: stage 1 without the penalty, penalty applied to the final values only: tokens that enter the top-k
        // through the penalty were not candidates and keep their 4-bit approximation
        let naive_cand = cpu_cand(&c, false);
        let naive = cpu_final(&c, &naive_cand, m);
        let want = topk(&full, 40);
        if want.iter().any(|&t| naive[t] != full[t]) {
            naive_differs += 1;
        }
    }
    assert!(naive_differs > 0, "the cluster should defeat a final-logits-only penalty");
    println!("top-20/40/64 equal the full-vocabulary penalized top-k (exact values) on {R} rows; a final-only penalty leaves approximate logits in the top-40 on {naive_differs}");
}

/// The allowed-token mask, with and without a penalty: candidates, final logits (-inf where disallowed) and the pick
/// match the CPU reference, also for blocks with fewer allowed entries than TOPK; the top-k (k < 64) of the final logits is
/// the top-k of the exact masked logits.
#[test]
fn mask_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p) in [(21u64, 1.5f32), (22, 0.0)] {
        let mut c = make_case(seed, p);
        let mut r = Rng(seed);
        // ~3 % of the vocabulary, every other high token of the cluster block, 5 entries of block 9, nothing in block 10
        c.allowed = (0..V).map(|_| r.below(32) == 0).collect();
        for t in 5 * BLOCK..6 * BLOCK {
            c.allowed[t] = c.exact[t] > f32_to_f16(5.0) && t % 2 == 0;
        }
        for t in 9 * BLOCK..11 * BLOCK {
            c.allowed[t] = t < 9 * BLOCK + 5;
        }
        let rows = check_against_cpu(&g, &c);
        for (m, fin) in rows.iter().enumerate() {
            let full: Vec<u16> = (0..V)
                .map(|t| {
                    if masked(&c, m, t) {
                        NEG_INF
                    } else if penalized(&c, m, t) {
                        shift(&c, m, t, c.exact[m * V + t])
                    } else {
                        c.exact[m * V + t]
                    }
                })
                .collect();
            for k in [1usize, 20, 40] {
                let want = topk(&full, k);
                assert_eq!(topk(fin, k), want, "row {m} top-{k}");
                assert!(want.iter().all(|&t| c.allowed[t] && fin[t] == full[t]), "row {m} top-{k}");
            }
        }
        println!("mask (P {p}): candidates, final logits, pick and top-40 match the masked CPU reference");
    }
}

/// The script-switch penalty, alone and with the presence penalty: candidates, final logits (bit for bit) and pick
/// match the CPU reference with rows flagged and not; the final top-k is the top-k of the full exact penalized vector.
#[test]
fn script_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p, beta) in [(31u64, 0.0f32, 2.0f32), (32, 1.5, 2.0), (33, 0.0, 3.0078125)] {
        let mut c = make_case(seed, p);
        let mut r = Rng(seed);
        // a quarter of the vocabulary, two thirds of the cluster block's entries
        c.latin =
            (0..V).map(|t| if (5 * BLOCK..6 * BLOCK).contains(&t) { t % 3 != 0 } else { r.below(4) == 0 }).collect();
        c.beta = beta;
        c.flags = [true, false, true];
        let rows = check_against_cpu(&g, &c);
        for (m, fin) in rows.iter().enumerate() {
            let full: Vec<u16> = (0..V)
                .map(|t| if penalized(&c, m, t) { shift(&c, m, t, c.exact[m * V + t]) } else { c.exact[m * V + t] })
                .collect();
            for k in [1usize, 20, 40] {
                let want = topk(&full, k);
                assert_eq!(topk(fin, k), want, "row {m} top-{k}");
                assert!(want.iter().all(|&t| fin[t] == full[t]), "row {m} top-{k}: approximate logits");
            }
            if !c.flags[m] && p == 0.0 {
                assert!((0..V).all(|t| !penalized(&c, m, t)), "unflagged row {m}");
            }
        }
        println!("script B {beta} (P {p}): candidates, final logits, pick and top-40 match the CPU reference");
    }
}

/// Puts the groups the host table gives to Greek tokens into the cluster block (token_group of the token texts): the
/// Greek words are group 6, the symbols (a single Greek letter, alone or with Latin, digits, punctuation) group 0.
fn greek_tokens(groups: &mut [u8]) {
    use micrinf_engine_common::script::token_group;
    let words = [" λόγος", "Ελλάδα", " ΔΣ"];
    let symbols = ["π", " μm", " Δt", "Ω", "α-", " Σ"];
    for (j, text) in words.iter().chain(&symbols).enumerate() {
        let g = token_group(text.as_bytes());
        assert_eq!(g, if j < words.len() { 6 } else { 0 }, "{text}");
        for t in (5 * BLOCK + 1 + 4 * j..6 * BLOCK).step_by(64) {
            groups[t] = g;
        }
    }
}

/// The foreign-script penalty, alone and with P and B: candidates, final logits (bit for bit) and pick match the CPU
/// reference, with rows of different group masks and one of none; the final top-k is the top-k of the full exact
/// penalized vector.
#[test]
fn foreign_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p, beta, f) in [(41u64, 0.0f32, 0.0f32, 4.0f32), (42, 1.5, 2.0, 8.0), (43, 0.0, 2.0, 3.0078125)] {
        let mut c = make_case(seed, p);
        let mut r = Rng(seed);
        // groups 0..=10 over the vocabulary; the cluster block mostly group 3 (CJK)
        c.groups = (0..V)
            .map(|t| if (5 * BLOCK..6 * BLOCK).contains(&t) && t % 4 != 0 { 3 } else { r.below(11) as u8 })
            .collect();
        greek_tokens(&mut c.groups);
        c.latin = c.groups.iter().map(|&g| g == 2).collect();
        c.beta = beta;
        c.flags = [true, true, false];
        c.foreign = f;
        // CJK allowed by the request: the weak amount
        c.weak = f / 4.0;
        c.allow = 1 << 3;
        // row 0: after Hangul (all but 1 and 2), row 1: after CJK with Cyrillic allowed, row 2: none
        c.group_rows = [0b11_1111_1000, 0b11_1110_0010, 0];
        let rows = check_against_cpu(&g, &c);
        for (m, fin) in rows.iter().enumerate() {
            let full: Vec<u16> = (0..V)
                .map(|t| if penalized(&c, m, t) { shift(&c, m, t, c.exact[m * V + t]) } else { c.exact[m * V + t] })
                .collect();
            for k in [1usize, 20, 40] {
                let want = topk(&full, k);
                assert_eq!(topk(fin, k), want, "row {m} top-{k}");
                assert!(want.iter().all(|&t| fin[t] == full[t]), "row {m} top-{k}: approximate logits");
            }
        }
        println!("foreign F {f} (P {p}, B {beta}): candidates, final logits, pick and top-40 match the CPU reference");
    }
}

/// Banned tokens, alone and with P, B and the mask: candidates, final logits (-inf where banned, bit for bit) and pick
/// match the CPU reference; the banned set holds the best tokens of every row (so the unbanned pick differs) and the
/// once token is banned only in its flagged rows; the final top-k is the top-k of the full exact vector with the
/// banned entries removed.
#[test]
fn ban_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p, beta, mask) in [(41u64, 0.0f32, 0.0f32, false), (42, 1.5, 2.0, false), (43, 0.0, 2.0, true)] {
        let mut c = make_case(seed, p);
        let mut r = Rng(seed);
        // ~33 special tokens at the top of the vocabulary plus the 8 highest entries of each row; the once token: the
        // highest remaining entry of row 1
        c.ban = (0..V).map(|t| t >= V - 33).collect();
        for m in 0..R {
            for t in topk(&c.exact[m * V..(m + 1) * V], 8) {
                c.ban[t] = true;
            }
        }
        let row1: Vec<u16> = (0..V).map(|t| if c.ban[t] { NEG_INF } else { c.exact[V + t] }).collect();
        c.once = Some(topk(&row1, 1)[0]);
        c.once_rows = [false, true, true];
        if beta != 0.0 {
            c.latin = (0..V).map(|_| r.below(4) == 0).collect();
            c.beta = beta;
            c.flags = [true, false, true];
        }
        if mask {
            c.allowed = (0..V).map(|_| r.below(2) == 0).collect();
            for m in 0..R {
                // the best banned tokens stay allowed by the mask: the ban removes them
                for t in topk(&c.exact[m * V..(m + 1) * V], 4) {
                    c.allowed[t] = true;
                }
            }
        }
        let rows = check_against_cpu(&g, &c);
        for (m, fin) in rows.iter().enumerate() {
            let full: Vec<u16> = (0..V)
                .map(|t| {
                    if masked(&c, m, t) {
                        NEG_INF
                    } else if penalized(&c, m, t) {
                        shift(&c, m, t, c.exact[m * V + t])
                    } else {
                        c.exact[m * V + t]
                    }
                })
                .collect();
            for k in [1usize, 20, 40] {
                let want = topk(&full, k);
                assert_eq!(topk(fin, k), want, "row {m} top-{k}");
                assert!(want.iter().all(|&t| !masked(&c, m, t) && fin[t] == full[t]), "row {m} top-{k}");
            }
            assert!((0..V).filter(|&t| c.ban[t]).all(|t| fin[t] == NEG_INF), "row {m}: banned not -inf");
            let o = c.once.unwrap();
            assert_eq!(fin[o] == NEG_INF, c.once_rows[m] || (mask && !c.allowed[o]), "row {m}: once token");
        }
        println!(
            "ban (P {p}, B {beta}, mask {mask}): candidates, final logits, pick and top-40 match the CPU reference"
        );
    }
}

/// The DRY penalty, alone and with P, B and the ban: candidates, final logits (bit for bit) and pick match the CPU
/// reference with 16, a few and no entries per row (entries on the best tokens of each row, in the cluster block,
/// on high tokens elsewhere and at the vocabulary's last index); the final top-k is the top-k of the full exact
/// penalized vector.
#[test]
fn dry_kernels_match_cpu() {
    let Some(g) = setup() else { return };
    for (seed, p, beta, ban) in [(51u64, 0.0f32, 0.0f32, false), (52, 1.5, 2.0, false), (53, 0.0, 0.0, true)] {
        let mut c = make_case(seed, p);
        let mut r = Rng(seed);
        if beta != 0.0 {
            c.latin = (0..V).map(|_| r.below(4) == 0).collect();
            c.beta = beta;
            c.flags = [true, false, true];
        }
        if ban {
            c.ban = (0..V).map(|t| t >= V - 33).collect();
        }
        c.dry_on = true;
        // row 0: its 12 best tokens (amounts 0.8 .. 30: they leave the top-k), 3 random ones, the last index;
        // row 1: three entries; row 2: none
        let best0 = topk(&c.exact[..V], 12);
        let mut l0: Vec<(usize, f32)> =
            best0.iter().enumerate().map(|(e, &t)| (t, (0.8 * 1.75f32.powi(e as i32)).min(30.0))).collect();
        l0.extend((0..3).map(|_| (r.below(V), 1.4)));
        l0.push((V - 1, 2.45));
        let best1 = topk(&c.exact[V..2 * V], 3);
        c.dry = [l0, best1.iter().map(|&t| (t, 4.0078125)).collect(), vec![]];
        let rows = check_against_cpu(&g, &c);
        for (m, fin) in rows.iter().enumerate() {
            let full: Vec<u16> = (0..V)
                .map(|t| {
                    if masked(&c, m, t) {
                        NEG_INF
                    } else if penalized(&c, m, t) {
                        shift(&c, m, t, c.exact[m * V + t])
                    } else {
                        c.exact[m * V + t]
                    }
                })
                .collect();
            for k in [1usize, 20, 40] {
                let want = topk(&full, k);
                assert_eq!(topk(fin, k), want, "row {m} top-{k}");
                assert!(want.iter().all(|&t| fin[t] == full[t]), "row {m} top-{k}: approximate logits");
            }
        }
        // the entries changed the pick of rows 0 and 1
        let (_, _, out) = run_pen(&g, &c);
        assert!(!best0.contains(&(out[0] as usize)) && !best1.contains(&(out[2] as usize)), "pick unchanged");
        println!("DRY (P {p}, B {beta}, ban {ban}): candidates, final logits, pick and top-40 match the CPU reference");
    }
}

/// P = 0, B = 0 and F = 0: head_penalty_topk / head_penalty_argmax are exactly head_block_topk / draft_mtp_argmax (same
/// candidate sets, logits untouched, same pick), whatever the bitmaps, drafts and row flags hold.
#[test]
fn penalty_zero_is_bit_identical() {
    let Some(g) = setup() else { return };
    let c = make_case(11, 0.0);
    // DRY entries with the DRY flag off: ignored
    let dry = [vec![(5, 3.0), (V - 1, 1.0)], vec![(7, 2.0)], vec![]];
    let (cv, fin, out) = run_pen(
        &g,
        &Case {
            gen: vec![true; V],
            latin: vec![true; V],
            flags: [true; R],
            dry,
            groups: vec![3; V],
            group_rows: [u32::MAX; R],
            ..c
        },
    );
    let c = make_case(11, 0.0);
    // reference kernels on the same data
    let logits = g.gpu.buffer_from(&c.approx).unwrap();
    let cand = g.gpu.buffer(R * NB * TOPK * 4).unwrap();
    let vmap: Vec<i32> = (0..V as i32).map(|t| t + 1000).collect();
    let vmap = g.gpu.buffer_from(&vmap).unwrap();
    let outb = g.gpu.buffer(2 * R * 4).unwrap();
    let bt = g.k.get("head_block_topk", &tb()).unwrap();
    g.gpu.run(|e| e.dispatch(bt, &[Arg::from(&logits), Arg::from(&cand)], [NB * 256, R, 1], [256, 1, 1])).unwrap();
    let cr = cand.to_vec::<i32>();
    // the radix select writes each block's candidates in arbitrary (atomic) order: compare the sets
    assert_eq!(sets(&cv), sets(&cr), "candidates");
    {
        // SAFETY: GPU idle
        let l = unsafe { logits.as_mut_slice::<u16>() };
        for m in 0..R {
            for &t in &cr[m * NB * TOPK..(m + 1) * NB * TOPK] {
                l[m * V + t as usize] = c.exact[m * V + t as usize];
            }
        }
    }
    let before = logits.to_vec::<u16>();
    let am = g.k.get("draft_mtp_argmax", &ta()).unwrap();
    g.gpu
        .run(|e| e.dispatch(am, &[Arg::from(&logits), Arg::from(&vmap), Arg::from(&outb)], [1024, R, 1], [1024, 1, 1]))
        .unwrap();
    assert_eq!(fin, before, "logits");
    assert_eq!(out, outb.to_vec::<i32>(), "argmax");
    println!("P = 0: identical candidates, logits and argmax");
}
