// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The lm_head: two-stage pick, script-switch penalty, banned tokens and the repetition guard words.
use super::*;

// ------------------------------------------------------------------------------------------------- lm_head
#[test]
fn lm_head_two_stage() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(11);
    let (v, k) = (2048 * 5 + 100, 2048);
    // stage 2 rows: FP16 weights (the lm_head rescoring rows decoded at load)
    let w16 = hv(&q8(&mut r, v, k, 0.05).w);
    let wd = dev16(&w16);
    let x = hv(&r.vec(k, 1.0));
    let nb = v.div_ceil(2048);
    let xd = dev16(&x);
    // stage 1: approximate logits = the exact ones with a small error (as the real stage 1 gives)
    let exact = matvec(&w16, &x, v, k);
    let mut approx = vec![0u16; nb * 2048];
    for (a, e) in approx.iter_mut().zip(&exact) {
        *a = f32_to_f16(e + (r.f() - 0.5) * 0.02);
    }
    let logits = DevBuf::from_slice(&approx).unwrap();
    // penalty: P = 2 on a few tokens; candidates, exact rows, argmax
    let mut pen = vec![0u32; 8 + v.div_ceil(32)];
    pen[0] = 2.0f32.to_bits();
    pen[1..8].fill(u32::MAX);
    let best = (0..v).max_by(|&a, &b| exact[a].total_cmp(&exact[b])).unwrap();
    for &t in &[best, 7, 4000] {
        pen[8 + t / 32] |= 1 << (t % 32);
    }
    let (pd, cand) = (DevBuf::from_slice(&pen).unwrap(), DevBuf::zeroed(nb * 64 * 4).unwrap());
    // script-switch penalty off (B = 0)
    let scr = DevBuf::zeroed((SCR_HEAD + v.div_ceil(32)) * 4).unwrap();
    // banned tokens and DRY penalty off
    let gd = DevBuf::zeroed((GD_HEAD + v.div_ceil(32)) * 4).unwrap();
    run(
        &c,
        "pen_topk",
        [nb as u32, 1, 1],
        [256, 1, 1],
        0,
        &PenTopkP {
            approx: logits.ptr,
            pen: pd.ptr,
            scr: scr.ptr,
            gd: gd.ptr,
            cand: cand.ptr,
            v: v as i32,
            ..Default::default()
        },
    );
    let m = nb * 64;
    run(
        &c,
        "h_rows_scatter",
        [m.div_ceil(8) as u32, 1, 1],
        [256, 1, 1],
        0,
        &Q8RowsP { x: xd.ptr, w: wd.ptr, s: 0, b: 0, idx: cand.ptr, logits: logits.ptr, m: m as i32 },
    );
    let vmap: Vec<i32> = (0..v as i32).map(|i| i + 1000).collect();
    let (vm, out) = (DevBuf::from_slice(&vmap).unwrap(), DevBuf::zeroed(16).unwrap());
    run(
        &c,
        "pen_argmax",
        [1, 1, 1],
        [1024, 1, 1],
        0,
        &PenArgmaxP {
            vmap: vm.ptr,
            pen: pd.ptr,
            scr: scr.ptr,
            gd: gd.ptr,
            logits: logits.ptr,
            out: out.ptr,
            v: v as i32,
            vp: v as i32,
            ..Default::default()
        },
    );
    let pexact: Vec<f32> =
        (0..v).map(|i| exact[i] - if (pen[8 + i / 32] >> (i % 32)) & 1 == 1 { 2.0 } else { 0.0 }).collect();
    let want = (0..v).max_by(|&a, &b| pexact[a].total_cmp(&pexact[b]).then(b.cmp(&a))).unwrap();
    let o: Vec<i32> = out.to_vec().unwrap();
    let final_l = get16(&logits, v);
    eprintln!("argmax {} (want {want}), logit {} vs exact {}", o[0], final_l[o[0] as usize], pexact[want]);
    assert_eq!(o[0] as usize, want, "penalized argmax");
    assert_eq!(o[1], vmap[want]);
    // candidates hold exact values
    let cands: Vec<i32> = cand.to_vec().unwrap();
    let ce: Vec<f32> = cands.iter().map(|&i| final_l[i as usize]).collect();
    let cr: Vec<f32> = cands.iter().map(|&i| pexact[i as usize]).collect();
    check("exact candidate rows", &ce, &cr, 3e-3);
}

// ------------------------------------------------------------------------------------------------- script-switch penalty
// pen_topk / pen_argmax with the script-switch penalty: B on the Latin-bitmap entries of the flagged rows, alone and
// with the presence penalty (bitmap + verify drafts). The cases are checked in `guard_two_stage` against a CPU reference
// of the whole two-stage head; B = 0 and F = 0 are bit-identical to the presence-only path
// (`script_penalty_zero_is_bit_identical`). The foreign-script penalty F (row masks of groups, the token-group table
// by pointer) is checked in `guard_two_stage` alone and with P, B and the guard.
const SV: usize = 2048 * 5 + 100;

const SR: usize = 3;

struct ScriptCase {
    /// exact (second stage) and approximate (first stage) logits per row, fp16 bits
    exact: Vec<u16>,
    approx: Vec<u16>,
    /// presence penalty P, the generated-token bitmap and the verify drafts (row m penalizes drafts[..m])
    p: f32,
    gen: Vec<bool>,
    drafts: Vec<u32>,
    /// script-switch penalty B, the Latin-initial bitmap and the row flags
    b: f32,
    latin: Vec<bool>,
    flags: [bool; SR],
    /// foreign-script penalty F, its weak amount Fw and the allowed groups, each entry's group and each row's mask
    f: f32,
    fw: f32,
    allow: u32,
    groups: Vec<u8>,
    group_rows: [u32; SR],
}

/// Words of act.scr before the Latin bitmap (run/mod.rs `SCR_HEAD`): B, the row flags, F, Fw, the allowed groups, the
/// row masks.
const SCR_HEAD: usize = 20;

/// Background exact logits ~ U(-4, 4), approximate = exact + U(-0.01, 0.01); 300 high tokens per row at distinct values
/// 5 + 0.05 j, half of them packed into block 2 (two thirds of that block Latin), the rest spread out.
fn script_case(seed: u64, p: f32, b: f32) -> ScriptCase {
    let mut r = Rng(seed);
    let (mut exact, mut approx) = (vec![0u16; SR * SV], vec![0u16; SR * SV]);
    for m in 0..SR {
        let mut vals: Vec<f32> = (0..SV).map(|_| r.f() * 8.0 - 4.0).collect();
        for j in 0..300 {
            let t = if j < 150 { 2 * 2048 + 13 * j } else { (r.u() as usize) % SV };
            vals[t] = 5.0 + 0.05 * ((j * 7 + m * 31) % 300) as f32;
        }
        for t in 0..SV {
            let e = f32_to_f16(vals[t]);
            exact[m * SV + t] = e;
            approx[m * SV + t] = f32_to_f16(f16_to_f32(e) + (r.f() - 0.5) * 0.02);
        }
    }
    let row0 = |t: usize| f16_to_f32(exact[t]);
    let mut top: Vec<usize> = (0..SV).collect();
    top.sort_by(|&a, &b| row0(b).total_cmp(&row0(a)));
    let mut gen = vec![false; SV];
    for &t in top.iter().step_by(3).take(20) {
        gen[t] = true;
    }
    let drafts = vec![top[1] as u32, top[4] as u32];
    let latin =
        (0..SV).map(|t| if (2 * 2048..3 * 2048).contains(&t) { t % 3 != 0 } else { r.u().is_multiple_of(4) }).collect();
    ScriptCase {
        exact,
        approx,
        p,
        gen,
        drafts,
        b,
        latin,
        flags: [true, false, true],
        f: 0.0,
        fw: 0.0,
        allow: 0,
        groups: vec![0; SV],
        group_rows: [0; SR],
    }
}

/// Turns the foreign-script penalty F on: groups 0..=10 over the vocabulary, the cluster block mostly group 3 (CJK,
/// allowed by the request: the weak amount F / 4); row 0 after Hangul (all but 1 and 2), row 1 after CJK with
/// Cyrillic allowed too, row 2 no mask.
fn with_foreign(k: &mut ScriptCase, f: f32) {
    let mut r = Rng(k.exact.len() as u64 ^ 0xf0e1);
    k.groups =
        (0..SV).map(|t| if (2 * 2048..3 * 2048).contains(&t) && t % 4 != 0 { 3 } else { (r.u() % 11) as u8 }).collect();
    // the groups the host table gives to Greek tokens (token_group of the token texts) in the cluster block: Greek words
    // are group 6, symbols (a single Greek letter, alone or with Latin, digits, punctuation) group 0
    let words = [" λόγος", "Ελλάδα", " ΔΣ"];
    let symbols = ["π", " μm", " Δt", "Ω", "α-", " Σ"];
    for (j, text) in words.iter().chain(&symbols).enumerate() {
        let g = micrinf_engine_common::script::token_group(text.as_bytes());
        assert_eq!(g, if j < words.len() { 6 } else { 0 }, "{text}");
        for t in (2 * 2048 + 1 + 4 * j..3 * 2048).step_by(64) {
            k.groups[t] = g;
        }
    }
    k.f = f;
    k.fw = f / 4.0;
    k.allow = 1 << 3;
    k.group_rows = [0b11_1111_1000, 0b11_1110_0010, 0];
}

/// the shift of entry t in row m: P if presence-penalized, + B if Latin in a flagged row, + F (Fw if its group is
/// allowed) if its group is in the row's mask (the kernels' order)
fn script_amount(c: &ScriptCase, m: usize, t: usize) -> f32 {
    let mut s = 0.0f32;
    if c.p != 0.0 && (c.gen[t] || c.drafts[..m.min(c.drafts.len())].contains(&(t as u32))) {
        s = c.p;
    }
    if c.b != 0.0 && c.flags[m] && c.latin[t] {
        s += c.b;
    }
    if c.f != 0.0 && (c.group_rows[m] >> c.groups[t]) & 1 != 0 {
        s += if (c.allow >> c.groups[t]) & 1 != 0 { c.fw } else { c.f };
    }
    s
}

fn script_shift(c: &ScriptCase, m: usize, t: usize, h: u16) -> u16 {
    let s = script_amount(c, m, t);
    if s == 0.0 {
        h
    } else {
        f32_to_f16(f16_to_f32(h) - s)
    }
}

/// pen / scr / grp words of a case: scr as act.scr's row part (header, Latin bitmap), grp the token groups
fn script_words(c: &ScriptCase) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let w = SV.div_ceil(32);
    let mut pen = vec![0u32; 8 + w];
    pen[0] = c.p.to_bits();
    pen[1..8].fill(u32::MAX);
    for (e, &d) in c.drafts.iter().enumerate() {
        pen[1 + e] = d;
    }
    for t in 0..SV {
        if c.gen[t] {
            pen[8 + t / 32] |= 1 << (t % 32);
        }
    }
    let mut scr = vec![0u32; SCR_HEAD + w];
    scr[0] = c.b.to_bits();
    for (m, &f) in c.flags.iter().enumerate() {
        scr[1 + m] = f as u32;
    }
    scr[9] = c.f.to_bits();
    scr[10] = c.fw.to_bits();
    scr[11] = c.allow;
    scr[12..12 + SR].copy_from_slice(&c.group_rows);
    for t in 0..SV {
        if c.latin[t] {
            scr[SCR_HEAD + t / 32] |= 1 << (t % 32);
        }
    }
    let mut grp = vec![0u32; SV.div_ceil(8)];
    for (t, &g) in c.groups.iter().enumerate() {
        grp[t / 8] |= (g as u32) << (4 * (t % 8));
    }
    (pen, scr, grp)
}

/// The two-stage head on the GPU: pen_topk on the approximate logits, the exact values of the candidates written in
/// (what h_rows_scatter does), pen_argmax. Returns (candidates per row and block, final logits, out).
fn script_gpu(c: &Cuda, k: &ScriptCase, words: &(Vec<u32>, Vec<u32>, Vec<u32>)) -> (Vec<i32>, Vec<u16>, Vec<i32>) {
    guard_gpu(c, &k.approx, &k.exact, words, &vec![0u32; GD_HEAD + SV.div_ceil(32)])
}

/// As `script_gpu` with the guard words `gd` (banned tokens, DRY lists).
fn guard_gpu(
    c: &Cuda,
    approx: &[u16],
    exact: &[u16],
    (pen, scr, grp): &(Vec<u32>, Vec<u32>, Vec<u32>),
    gd: &[u32],
) -> (Vec<i32>, Vec<u16>, Vec<i32>) {
    let nb = SV.div_ceil(2048);
    let (pd, sd, gdd, grd) = (
        DevBuf::from_slice(pen).unwrap(),
        DevBuf::from_slice(scr).unwrap(),
        DevBuf::from_slice(gd).unwrap(),
        DevBuf::from_slice(grp).unwrap(),
    );
    let logits = DevBuf::from_slice(approx).unwrap();
    let cand = DevBuf::zeroed(SR * nb * 64 * 4).unwrap();
    let p = PenTopkP {
        approx: logits.ptr,
        pen: pd.ptr,
        scr: sd.ptr,
        gd: gdd.ptr,
        grp: grd.ptr,
        cand: cand.ptr,
        v: SV as i32,
        ..Default::default()
    };
    run(c, "pen_topk", [nb as u32, SR as u32, 1], [256, 1, 1], 0, &p);
    let cv: Vec<i32> = cand.to_vec().unwrap();
    let mut l = approx.to_vec();
    for m in 0..SR {
        for &i in &cv[m * nb * 64..(m + 1) * nb * 64] {
            l[m * SV + i as usize] = exact[m * SV + i as usize];
        }
    }
    let logits = DevBuf::from_slice(&l).unwrap();
    let vmap: Vec<i32> = (0..SV as i32).map(|i| i + 7).collect();
    let (vm, out) = (DevBuf::from_slice(&vmap).unwrap(), DevBuf::zeroed(SR * 8).unwrap());
    let p = PenArgmaxP {
        vmap: vm.ptr,
        pen: pd.ptr,
        scr: sd.ptr,
        gd: gdd.ptr,
        grp: grd.ptr,
        logits: logits.ptr,
        out: out.ptr,
        v: SV as i32,
        vp: SV as i32,
        ..Default::default()
    };
    run(c, "pen_argmax", [1, SR as u32, 1], [1024, 1, 1], 0, &p);
    let fin: Vec<u16> = logits.to_vec().unwrap();
    (cv, fin[..SR * SV].to_vec(), out.to_vec::<i32>().unwrap()[..2 * SR].to_vec())
}

/// The candidate sets (one per row and block) of a head run, and the check that two runs give the same head: candidate
/// sets, final logits and picks.
fn assert_same_head(a: &(Vec<i32>, Vec<u16>, Vec<i32>), b: &(Vec<i32>, Vec<u16>, Vec<i32>), what: &str) {
    let sets = |cv: &[i32]| {
        cv.chunks(64).map(|x| x.iter().copied().collect::<std::collections::BTreeSet<_>>()).collect::<Vec<_>>()
    };
    assert_eq!(sets(&a.0), sets(&b.0), "{what}: candidates");
    assert!(a.1 == b.1, "{what}: final logits differ");
    assert_eq!(a.2, b.2, "{what}: pick");
}

/// fp16 order of the stage-1 keys
fn ord16(h: u16) -> u32 {
    (if h & 0x8000 != 0 { !h } else { h | 0x8000 }) as u32
}

fn topk16(v: &[u16], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..v.len()).collect();
    i.sort_by(|&a, &b| f16_to_f32(v[b]).total_cmp(&f16_to_f32(v[a])).then(a.cmp(&b)));
    i.truncate(k);
    i
}

#[test]
fn script_penalty_zero_is_bit_identical() {
    let Some(c) = cuda() else { return };
    for p in [0.0f32, 1.5] {
        // B = 0 with every row flagged and every entry Latin vs an all-zero script buffer
        let mut k = script_case(41, p, 0.0);
        k.flags = [true; SR];
        k.latin = vec![true; SV];
        // and F = 0 with every group in every row's mask (the group table is read only when F is on)
        with_foreign(&mut k, 0.0);
        k.group_rows = [u32::MAX; SR];
        k.allow = 0b101;
        let words = script_words(&k);
        let a = script_gpu(&c, &k, &words);
        let b = script_gpu(&c, &k, &(words.0.clone(), vec![0u32; words.1.len()], vec![0u32; words.2.len()]));
        assert_same_head(&a, &b, &format!("P {p}"));
        if p == 0.0 {
            // nothing penalized: the final logits are the unshifted two-stage values
            assert!(a.1.iter().enumerate().all(|(i, &x)| x == k.exact[i] || x == k.approx[i]));
        }
    }
}

// ------------------------------------------------------------------------------------------------- banned tokens, DRY
// pen_topk / pen_argmax with the guard words (engine_guard.rs): banned tokens (bitmap, the once token in flagged rows)
// and per-row DRY lists (vocabulary-A index, amount), alone and with the presence and script-switch penalties, against
// a CPU reference of the whole two-stage head: candidate sets per block (banned entries ranked last), final logits bit
// for bit (banned: -inf), the pick and the top-k of the full exact penalized vector. The first three cases have the
// guard off and only the script-switch / presence penalties. Guard words off are bit-identical to the path without them.
const GD_HEAD: usize = 275;

const GD_ONCE_ROWS: usize = 2;

const GD_DRY: usize = 10;

const GD_DRY_N: usize = 11;

const GD_DRY_E: usize = 19;

struct GuardCase {
    k: ScriptCase,
    ban_on: bool,
    ban: Vec<bool>,
    once: Option<usize>,
    once_rows: [bool; SR],
    dry_on: bool,
    /// per row: (vocabulary-A index, amount), in list order
    dry: Vec<Vec<(usize, f32)>>,
}

/// DRY lists: row 0 the row's top tokens (block 2 among them) and tokens sharing a thread of a block / of the final
/// argmax, row 1 a full list of 16, row 2 empty; amounts as repeat.rs makes them (0.8 * 1.75^n, clamped at 30).
fn guard_case(seed: u64, p: f32, b: f32, ban_on: bool, dry_on: bool) -> GuardCase {
    let k = script_case(seed, p, b);
    let mut r = Rng(seed ^ 0x5eed);
    let amt = |n: i32| (0.8f32 * 1.75f32.powi(n)).min(30.0);
    let mut dry = Vec::new();
    for m in 0..SR {
        let row = |t: usize| f16_to_f32(k.exact[m * SV + t]);
        let mut top: Vec<usize> = (0..SV).collect();
        top.sort_by(|&a, &b| row(b).total_cmp(&row(a)));
        let list: Vec<(usize, f32)> = match m {
            // the top 3, two entries in one thread of block 2 (same index mod 256), two in one thread of the argmax
            // (same index mod 1024), a token past the high ones
            0 => vec![
                (top[0], amt(0)),
                (top[1], amt(3)),
                (top[2], 30.0),
                (2 * 2048 + 5, amt(1)),
                (2 * 2048 + 5 + 256, amt(2)),
                (3 * 1024 + 17, amt(4)),
                (5 * 1024 + 17, amt(5)),
                (SV - 1, amt(0)),
            ],
            1 => (0..16).map(|j| (top[j * 3 + (r.u() as usize % 3)], amt((j % 7) as i32))).collect(),
            _ => vec![],
        };
        let mut seen = std::collections::HashSet::new();
        dry.push(list.into_iter().filter(|x| seen.insert(x.0)).collect());
    }
    let row0 = |t: usize| f16_to_f32(k.exact[t]);
    let mut top: Vec<usize> = (0..SV).collect();
    top.sort_by(|&a, &b| row0(b).total_cmp(&row0(a)));
    // banned: the top token of row 0, a few high ones, every 7th token of block 4; the once token: row 0's second
    let mut ban = vec![false; SV];
    ban[top[0]] = true;
    for &t in &top[5..9] {
        ban[t] = true;
    }
    for t in (4 * 2048..SV).step_by(7) {
        ban[t] = true;
    }
    GuardCase { k, ban_on, ban, once: Some(top[1]), once_rows: [false, true, true], dry_on, dry }
}

fn guard_words(g: &GuardCase) -> Vec<u32> {
    let w = SV.div_ceil(32);
    let mut gd = vec![0u32; GD_HEAD + w];
    gd[0] = g.ban_on as u32;
    gd[1] = g.once.map_or(u32::MAX, |t| t as u32);
    for (m, &f) in g.once_rows.iter().enumerate() {
        gd[GD_ONCE_ROWS + m] = f as u32;
    }
    gd[GD_DRY] = g.dry_on as u32;
    for (m, list) in g.dry.iter().enumerate() {
        gd[GD_DRY_N + m] = list.len() as u32;
        for (e, &(t, a)) in list.iter().enumerate() {
            gd[GD_DRY_E + 32 * m + 2 * e] = t as u32;
            gd[GD_DRY_E + 32 * m + 2 * e + 1] = a.to_bits();
        }
    }
    for t in 0..SV {
        if g.ban[t] {
            gd[GD_HEAD + t / 32] |= 1 << (t % 32);
        }
    }
    gd
}

fn guard_banned(g: &GuardCase, m: usize, t: usize) -> bool {
    g.ban_on && (g.ban[t] || (g.once == Some(t) && g.once_rows[m]))
}

/// the shift of entry t in row m: P, B as script_amount, then the DRY amount (the kernels' order)
fn guard_shift(g: &GuardCase, m: usize, t: usize, h: u16) -> u16 {
    let mut s = script_amount(&g.k, m, t);
    if g.dry_on {
        if let Some(&(_, a)) = g.dry[m].iter().find(|x| x.0 == t) {
            s += a;
        }
    }
    if s == 0.0 {
        h
    } else {
        f32_to_f16(f16_to_f32(h) - s)
    }
}

/// final value of entry t in row m (banned: -inf)
fn guard_final(g: &GuardCase, m: usize, t: usize, h: u16) -> u16 {
    if guard_banned(g, m, t) {
        0xFC00
    } else {
        guard_shift(g, m, t, h)
    }
}

#[test]
fn guard_two_stage() {
    let Some(c) = cuda() else { return };
    let nb = SV.div_ceil(2048);
    // (seed, P, B, F, ban, DRY): F alone, with P and B, with the guard
    for (seed, p, b, f, ban_on, dry_on) in [
        (31u64, 0.0f32, 2.0f32, 0.0f32, false, false),
        (32, 1.5, 2.0, 0.0, false, false),
        (33, 0.0, 3.0078125, 0.0, false, false),
        (51, 0.0, 0.0, 0.0, false, true),
        (52, 1.5, 2.0, 0.0, true, true),
        (53, 0.0, 0.0, 0.0, true, false),
        (54, 1.5, 0.0, 0.0, false, true),
        (71, 0.0, 0.0, 4.0, false, false),
        (72, 1.5, 2.0, 8.0, false, false),
        (73, 0.0, 2.0, 3.0078125, false, false),
        (74, 1.5, 2.0, 4.0, true, true),
    ] {
        let mut g = guard_case(seed, p, b, ban_on, dry_on);
        if f != 0.0 {
            with_foreign(&mut g.k, f);
        }
        let words = script_words(&g.k);
        let gd = guard_words(&g);
        let (cv, fin, out) = guard_gpu(&c, &g.k.approx, &g.k.exact, &words, &gd);
        let mut changed = 0;
        for m in 0..SR {
            let mut cands = std::collections::HashSet::new();
            for blk in 0..nb {
                let key = |t: usize| {
                    let li = (0xFFFF - (t - blk * 2048)) as u32;
                    if guard_banned(&g, m, t) {
                        li
                    } else {
                        (ord16(guard_shift(&g, m, t, g.k.approx[m * SV + t])) << 16) | li
                    }
                };
                let mut keys: Vec<(u32, usize)> =
                    (blk * 2048..((blk + 1) * 2048).min(SV)).map(|t| (key(t), t)).collect();
                keys.sort_by_key(|a| std::cmp::Reverse(a.0));
                let want: std::collections::HashSet<usize> = keys[..64].iter().map(|x| x.1).collect();
                let got: std::collections::HashSet<usize> =
                    cv[(m * nb + blk) * 64..(m * nb + blk + 1) * 64].iter().map(|&i| i as usize).collect();
                assert_eq!(got, want, "seed {seed} row {m} block {blk}: candidates");
                cands.extend(want);
            }
            let want: Vec<u16> = (0..SV)
                .map(|t| {
                    guard_final(
                        &g,
                        m,
                        t,
                        if cands.contains(&t) { g.k.exact[m * SV + t] } else { g.k.approx[m * SV + t] },
                    )
                })
                .collect();
            let bad: Vec<usize> = (0..SV).filter(|&t| fin[m * SV + t] != want[t]).collect();
            assert!(
                bad.is_empty(),
                "seed {seed} row {m}: {} final logits differ, e.g. {:?}",
                bad.len(),
                &bad[..bad.len().min(5)]
            );
            let pick = (0..SV).fold(0usize, |bi, t| if f16_to_f32(want[t]) > f16_to_f32(want[bi]) { t } else { bi });
            assert_eq!((out[2 * m] as usize, out[2 * m + 1]), (pick, pick as i32 + 7), "seed {seed} row {m}: pick");
            assert!(!guard_banned(&g, m, pick), "seed {seed} row {m}: a banned pick");
            let full: Vec<u16> = (0..SV).map(|t| guard_final(&g, m, t, g.k.exact[m * SV + t])).collect();
            let row = &fin[m * SV..(m + 1) * SV];
            for kk in [1usize, 20, 40] {
                let w = topk16(&full, kk);
                assert_eq!(topk16(row, kk), w, "seed {seed} row {m}: top-{kk}");
                assert!(w.iter().all(|&t| row[t] == full[t]), "seed {seed} row {m}: top-{kk} not exact");
            }
            // what the guard changes (with the guard off: what the penalties change) in the top 40
            let base: Vec<u16> = (0..SV)
                .map(|t| {
                    let h = g.k.exact[m * SV + t];
                    if ban_on || dry_on {
                        script_shift(&g.k, m, t, h)
                    } else {
                        h
                    }
                })
                .collect();
            if topk16(&base, 40) != topk16(&full, 40) {
                changed += 1;
            }
        }
        assert!(changed > 0, "seed {seed}: the penalties never changed a top-40");
        eprintln!(
            "P {p}, B {b}, F {f}, ban {ban_on}, DRY {dry_on}: candidates, final logits, pick and top-1/20/40 match the CPU reference"
        );
    }
}

#[test]
fn guard_off_is_bit_identical() {
    let Some(c) = cuda() else { return };
    for (p, b) in [(0.0f32, 0.0f32), (1.5, 0.0), (0.0, 2.0), (1.5, 2.0)] {
        // ban and DRY flags off with every other word filled vs an all-zero guard buffer
        let g = guard_case(61, p, b, false, false);
        let words = script_words(&g.k);
        let mut gd = guard_words(&g);
        for m in 0..SR {
            gd[GD_DRY_N + m] = 16;
        }
        let a = guard_gpu(&c, &g.k.approx, &g.k.exact, &words, &gd);
        let z = guard_gpu(&c, &g.k.approx, &g.k.exact, &words, &vec![0u32; gd.len()]);
        assert_same_head(&a, &z, &format!("P {p} B {b}"));
        // DRY on with empty lists, ban on with an empty bitmap and no once token: also unchanged
        let mut e = vec![0u32; gd.len()];
        e[0] = 1;
        e[1] = u32::MAX;
        e[GD_ONCE_ROWS..GD_ONCE_ROWS + SR].fill(1);
        e[GD_DRY] = 1;
        let o = guard_gpu(&c, &g.k.approx, &g.k.exact, &words, &e);
        assert_same_head(&o, &z, &format!("P {p} B {b}: on but empty"));
    }
}
