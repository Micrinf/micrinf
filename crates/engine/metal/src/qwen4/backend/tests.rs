use super::*;
use crate::backend::idle::PinRetry;

/// Keep-warm holds every buffer wired: it stops as soon as a part of the experts is to stay unlocked.
#[test]
fn no_keep_warm_with_unlocked_experts() {
    use crate::device::mlock;
    let _g = mlock::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut warm = KeepWarm::new();
    for (share, warms) in [(100, true), (90, false), (0, false), (100, false)] {
        mlock::set_expert_share(Some(share));
        if share == 100 && warms {
            warm.active();
        }
        assert_eq!(warm.wait().is_some(), warms, "{share} %");
    }
    warm.active();
    assert!(warm.wait().is_some());
    mlock::set_expert_share(None);
}

/// after the load, pending memory is retried early even while keep-warm runs; nothing pending: no attempts
#[test]
fn pin_retry_early_after_load() {
    use std::time::Duration;
    let now = Instant::now();
    let warm = Some(now + Duration::from_secs(300));
    let mut p = PinRetry {
        last: now,
        next: Some(now + Duration::from_secs(45)),
        idle: Duration::from_secs(45),
        start: now,
        early: 0,
    };
    // the first early attempt at 5 s, not after the keep-warm window
    let w = p.wait(warm).unwrap();
    assert!(w <= Duration::from_secs(5) && w > Duration::from_secs(4), "{w:?}");
    // loaded 20 s ago: the 5 s and 15 s attempts are due now and consumed by one retry; next at 30 s
    p.start = now - Duration::from_secs(20);
    assert_eq!(p.wait(warm), Some(Duration::ZERO));
    p.early = 0;
    while p.early_at().is_some_and(|t| t <= Instant::now()) {
        p.early += 1;
    }
    assert_eq!(p.early, 2);
    let w = p.wait(warm).unwrap();
    assert!(w > Duration::from_secs(9) && w <= Duration::from_secs(10), "{w:?}");
    // all early attempts made: back to the idle rule (after the keep-warm window)
    p.early = PinRetry::EARLY.len();
    assert!(p.wait(warm).unwrap() > Duration::from_secs(300));
    // nothing pending
    p.next = None;
    p.early = 0;
    assert_eq!(p.wait(warm), None);
}

/// speculative sampling with a deterministic draft reproduces the target distribution
#[test]
fn spec_pick_matches_target() {
    let logits = [2.0f32, 1.0, 0.5, -1.0, 0.0];
    let s = Sampling {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 4,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Ban::default(),
        repeat: Repeat::default(),
        seed: None,
    };
    let (cand, p) = dist(&logits, &s);
    let mut rng = Rng::new(1);
    for draft in [0usize, 2, 3] {
        let n = 400_000;
        let mut hist = vec![0usize; logits.len()];
        for _ in 0..n {
            let t = spec_pick(&cand, &p, Some(draft), &mut rng).unwrap_or(draft);
            hist[t] += 1;
        }
        for (j, c) in cand.iter().enumerate() {
            let emp = hist[c.1] as f64 / n as f64;
            assert!((emp - p[j]).abs() < 4e-3, "draft {draft} token {}: {emp} vs {}", c.1, p[j]);
        }
        let outside: usize = (0..logits.len()).filter(|i| !cand.iter().any(|c| c.1 == *i)).map(|i| hist[i]).sum();
        assert_eq!(outside, 0);
    }
}

// ------------------------------------------------------------------ presence penalty: MTP vs plain decoding
//
// A toy base model over V tokens (vocabulary A = token ids) whose logits depend on the last token, with the
// presence penalty applied exactly as the engine applies it (ops/head.rs): `gen` is the bitmap (tokens
// recorded through `add`, i.e. Engine::penalty_add after every emitted token), and verify row m also penalizes
// the drafts ids[1..=m] (Engine's SpecBase::verify). Drafts come from a deterministic toy drafter. The emitted
// sequences of `mtp::cycle` + `Pick` must follow the distribution of plain penalized sampling.
//
// The script-switch penalty too: token t has the text TEXT[t]; the toy keeps the text state of the emitted tokens
// (engine/script.rs, fed like Engine::penalty_add) and row m of a verify pass takes its flag from
// `Script::row_flags` over the drafts (as Engine::penalty_drafts), plain decoding from the state itself.

use crate::qwen4::mtp::cycle::{BusView, Drafter, SpecBase};
use crate::qwen4::mtp::SpecStats;
use crate::qwen4::run::repeat::History;
use crate::qwen4::run::script::{Foreign, Script};

const V: usize = 5;
/// token texts: Hangul, a Latin word, punctuation, an opening bracket, a Latin letter
const TEXT: [&str; V] = ["가", " go", "·", "(", "b"];
/// the texts of the foreign-script tests: Hangul, a Latin word, punctuation, Han, Cyrillic
const FOREIGN_TEXT: [&str; V] = ["가", " go", "·", "前", "д"];

thread_local! {
    /// the foreign-script tests' texts instead of `TEXT`
    static FOREIGN_TOY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets `FOREIGN_TOY` for one test and clears it when the test ends, so that a later test on the same thread reads
/// `TEXT` again.
struct ForeignToy;

impl ForeignToy {
    fn on() -> Self {
        FOREIGN_TOY.with(|f| f.set(true));
        ForeignToy
    }
}

impl Drop for ForeignToy {
    fn drop(&mut self) {
        FOREIGN_TOY.with(|f| f.set(false));
    }
}

fn text(t: u32) -> &'static str {
    if FOREIGN_TOY.with(|f| f.get()) {
        FOREIGN_TEXT[t as usize]
    } else {
        TEXT[t as usize]
    }
}

/// the script-switch penalty `b` on the Latin-initial tokens when `flag` is set
fn latin(mut l: Vec<f32>, flag: bool, b: f32) -> Vec<f32> {
    for (t, x) in l.iter_mut().enumerate() {
        if flag && crate::qwen4::run::script::latin_initial(text(t as u32).as_bytes()) {
            *x -= b;
        }
    }
    l
}

/// the foreign-script penalty on the tokens of the groups in `mask` (the kernels' rule, `Foreign::amount`)
fn foreign(mut l: Vec<f32>, mask: u32, f: &Foreign) -> Vec<f32> {
    for (t, x) in l.iter_mut().enumerate() {
        *x -= f.amount(mask, crate::qwen4::run::script::token_group(text(t as u32).as_bytes()));
    }
    l
}

/// banned tokens: -inf (the once token when `hit`: generated before the row)
fn banned(mut l: Vec<f32>, ban: &Ban, hit: bool) -> Vec<f32> {
    for (t, x) in l.iter_mut().enumerate() {
        if ban.ids.contains(&(t as u32)) || (hit && ban.once == Some(t as u32)) {
            *x = f32::NEG_INFINITY;
        }
    }
    l
}

/// the DRY penalty of a row: its (token, amount) list (engine/repeat.rs, as Engine::penalty_drafts writes it)
fn dry(mut l: Vec<f32>, list: &[(u32, f32)]) -> Vec<f32> {
    for &(t, a) in list {
        l[t as usize] -= a;
    }
    l
}

fn history_of(seq: &[u32]) -> History {
    let mut h = History::default();
    seq.iter().for_each(|&t| h.push(t, text(t).as_bytes()));
    h
}

fn script_of(seq: &[u32]) -> Script {
    let mut s = Script::default();
    seq.iter().for_each(|&t| s.push(text(t).as_bytes()));
    s
}

thread_local! {
    /// logit bonus of repeating the last token (the DRY test raises it: loops become likely)
    static SELF_BONUS: std::cell::Cell<f32> = const { std::cell::Cell::new(1.5) };
}

fn toy_logits(last: u32) -> [f32; V] {
    let mut l = [0f32; V];
    let bonus = SELF_BONUS.with(|b| b.get());
    for (t, x) in l.iter_mut().enumerate() {
        // a peaked, last-token dependent distribution: repeats are likely without a penalty
        *x = ((t as u32 * 7 + last * 3) % 5) as f32 * 0.9 + if t as u32 == last { bonus } else { 0.0 };
    }
    l
}

fn penalized(last: u32, gen: &[bool; V], extra: &[u32], p: f32) -> Vec<f32> {
    let mut l = toy_logits(last).to_vec();
    for (t, x) in l.iter_mut().enumerate() {
        if gen[t] || extra.contains(&(t as u32)) {
            *x -= p;
        }
    }
    l
}

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[b] {
            b = i;
        }
    }
    b as u32
}

struct Toy {
    p: f32,
    gen: [bool; V],
    /// logits of the first token (after prefill) or of the verify rows
    rows: Vec<Vec<f32>>,
    /// script-switch penalty and the text state of the emitted tokens
    b: f32,
    foreign: Foreign,
    script: Script,
    /// banned tokens; the once token was emitted
    ban: Ban,
    once_done: bool,
    /// repetition guard and the response history
    rep: Repeat,
    hist: History,
}

impl Toy {
    fn add(&mut self, t: u32) {
        self.hist.push(t, text(t).as_bytes());
        self.gen[t as usize] = true;
        self.script.push(text(t).as_bytes());
        self.once_done |= self.ban.once == Some(t);
    }

    /// the once token is banned in a row conditioned on `drafts` (Engine::penalty_drafts)
    fn once_hit(&self, drafts: &[u32]) -> bool {
        self.once_done || self.ban.once.is_some_and(|o| drafts.contains(&o))
    }

    /// the DRY list of a row conditioned on `drafts`
    fn dry_list(&self, drafts: &[u32]) -> Vec<(u32, f32)> {
        let d: Vec<(u32, &[u8])> = drafts.iter().map(|&t| (t, text(t).as_bytes())).collect();
        self.hist.penalties(&self.rep, &d)
    }
}

impl SpecBase for Toy {
    fn is_eos(&self, _: u32) -> bool {
        false
    }
    fn chunk(&self) -> usize {
        64
    }
    fn prefill(&mut self, ids: &[u32], last: bool) -> crate::device::gpu::Result<Option<u32>> {
        // prompt: nothing generated yet
        let l = penalized(*ids.last().unwrap(), &self.gen, &[], self.p);
        let l = foreign(latin(l, self.script.penalize(), self.b), self.script.foreign(), &self.foreign);
        let l = dry(l, &self.dry_list(&[]));
        self.rows = vec![banned(l, &self.ban, self.once_done)];
        Ok(last.then(|| argmax(&self.rows[0])))
    }
    fn verify(&mut self, ids: &[u32]) -> crate::device::gpu::Result<Vec<u32>> {
        let flags: [bool; 8] = self.script.row_flags(ids[1..].iter().map(|&d| text(d).as_bytes()));
        let masks: [u32; 8] = self.script.row_masks(ids[1..].iter().map(|&d| text(d).as_bytes()));
        self.rows = (0..ids.len())
            .map(|m| {
                let l = latin(penalized(ids[m], &self.gen, &ids[1..=m], self.p), flags[m], self.b);
                let l = foreign(l, masks[m], &self.foreign);
                banned(dry(l, &self.dry_list(&ids[1..=m])), &self.ban, self.once_hit(&ids[1..=m]))
            })
            .collect();
        Ok(self.rows.iter().map(|r| argmax(r)).collect())
    }
    fn commit(&mut self, _: &[u32], _: usize) -> crate::device::gpu::Result<()> {
        Ok(())
    }
    fn bus(&self) -> Option<BusView<'_>> {
        None
    }
}

impl RowLogits for Toy {
    fn first_logits(&self) -> Vec<f32> {
        self.rows[0].clone()
    }
    fn row_logits(&self, row: usize) -> Vec<f32> {
        self.rows[row].clone()
    }
    fn token(&self, index: usize) -> u32 {
        index as u32
    }
}

/// deterministic drafts that are often, but not always, the likely token
struct ToyDrafter {
    last: Option<u32>,
}

fn toy_draft(t: u32) -> u32 {
    (t * 2 + 1) % V as u32
}

impl Drafter<Toy> for ToyDrafter {
    fn update(&mut self, _: &Toy, next: &[u32], draft: bool) -> crate::device::gpu::Result<Option<u32>> {
        self.last = next.last().copied();
        Ok(if draft { Some(toy_draft(self.last.unwrap())) } else { None })
    }
    fn chain(&mut self, token: u32) -> crate::device::gpu::Result<u32> {
        Ok(toy_draft(token))
    }
    fn offset(&self) -> usize {
        0
    }
    fn rewind(&mut self, _: usize) {}
}

/// `n` tokens after `prompt`: plain decoding (k = 0) or MTP cycles with k drafts, as `gen` drives them.
fn toy_generate(s: &Sampling, k: usize, prompt: &[u32], n: usize, rng: &mut Rng) -> Vec<u32> {
    let rev: Vec<i32> = (0..V as i32).collect();
    let mut base = Toy {
        p: s.presence_penalty,
        gen: [false; V],
        rows: vec![],
        b: s.script_penalty,
        foreign: s.foreign,
        script: {
            let mut sc = Script::default();
            sc.allow(s.foreign.allow);
            sc
        },
        ban: s.ban.clone(),
        once_done: false,
        rep: s.repeat,
        hist: History::default(),
    };
    let greedy = s.temperature <= 0.0;
    if k == 0 {
        let mut out = Vec::new();
        let l = latin(penalized(*prompt.last().unwrap(), &base.gen, &[], base.p), false, base.b);
        let mut l = banned(l, &base.ban, false);
        loop {
            let t = if greedy { argmax(&l) } else { sample(&l, s, rng) as u32 };
            base.add(t);
            out.push(t);
            if out.len() == n {
                return out;
            }
            l = latin(penalized(t, &base.gen, &[], base.p), base.script.penalize(), base.b);
            l = foreign(l, base.script.foreign(), &base.foreign);
            l = banned(dry(l, &base.dry_list(&[])), &base.ban, base.once_done);
        }
    }
    let mut dr = ToyDrafter { last: None };
    let mut pol = Pick { s, rng, rev: &rev, greedy, probe: None };
    let (g0, mut d) =
        crate::qwen4::mtp::cycle::prefill(&mut base, &mut dr, prompt, &mut pol, &mut |_, _| {}, &|| false)
            .unwrap()
            .unwrap();
    base.add(g0);
    let mut out = vec![g0];
    let mut st = SpecStats::default();
    while out.len() < n {
        let c = crate::qwen4::mtp::cycle::cycle(
            &mut base,
            &mut dr,
            *out.last().unwrap(),
            d,
            k,
            n - out.len(),
            &mut pol,
            &mut st,
        )
        .unwrap();
        for &t in &c.emitted {
            base.add(t);
            out.push(t);
        }
        match c.next_draft {
            Some(x) => d = x,
            None => break,
        }
    }
    out
}

/// exact probability of every sequence of `n` tokens under plain penalized sampling
fn exact_seq_probs(s: &Sampling, prompt: u32, n: usize) -> HashMap<Vec<u32>, f64> {
    let mut cur: Vec<(Vec<u32>, f64)> = vec![(vec![], 1.0)];
    for _ in 0..n {
        let mut next = Vec::new();
        for (seq, pr) in cur {
            let mut gen = [false; V];
            seq.iter().for_each(|&t| gen[t as usize] = true);
            let last = seq.last().copied().unwrap_or(prompt);
            let l = penalized(last, &gen, &[], s.presence_penalty);
            let mut sc = script_of(&seq);
            sc.allow(s.foreign.allow);
            let l = latin(l, sc.penalize(), s.script_penalty);
            let l = foreign(l, sc.foreign(), &s.foreign);
            let l = dry(l, &history_of(&seq).penalties(&s.repeat, &[]));
            let (cand, p) = dist(&banned(l, &s.ban, s.ban.once.is_some_and(|o| seq.contains(&o))), s);
            for (c, q) in cand.iter().zip(&p) {
                let mut sq = seq.clone();
                sq.push(c.1 as u32);
                next.push((sq, pr * q));
            }
        }
        cur = next;
    }
    cur.into_iter().collect()
}

/// Samples 200 000 sequences of `n` tokens with MTP k = 0, 1, 2 (RNG seeds `seed + k`, prompt [3, 0]): every
/// sampled sequence passes `allowed`, and every sequence's frequency is within 5 standard deviations (+ 2e-4) of its
/// exact probability under plain decoding (`exact`).
fn assert_mtp_matches_exact(
    s: &Sampling,
    n: usize,
    seed: u64,
    exact: &HashMap<Vec<u32>, f64>,
    allowed: &dyn Fn(&[u32]) -> bool,
) {
    let trials = 200_000;
    for k in [0usize, 1, 2] {
        let mut rng = Rng::new(seed + k as u64);
        let mut hist: HashMap<Vec<u32>, usize> = HashMap::new();
        for _ in 0..trials {
            *hist.entry(toy_generate(s, k, &[3, 0], n, &mut rng)).or_default() += 1;
        }
        if let Some(q) = hist.keys().find(|q| !allowed(q)) {
            panic!("{s:?} k={k}: sequence {q:?} not allowed");
        }
        for (seq, &p) in exact {
            let emp = hist.get(seq).copied().unwrap_or(0) as f64 / trials as f64;
            let sd = (p * (1.0 - p) / trials as f64).sqrt();
            assert!((emp - p).abs() <= 5.0 * sd + 2e-4, "{s:?} k={k} {seq:?}: {emp} vs {p}");
        }
    }
}

#[test]
fn mtp_sampling_with_presence_penalty_matches_plain() {
    let n = 4;
    for s in [
        Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.5,
            script_penalty: 0.0,
            foreign: Default::default(),
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
        Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 2.0,
            script_penalty: 0.0,
            foreign: Default::default(),
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
    ] {
        let exact = exact_seq_probs(&s, 0, n);
        assert_mtp_matches_exact(&s, n, 42, &exact, &|q| exact.contains_key(q));
    }
}

#[test]
fn mtp_sampling_with_script_penalty_matches_plain() {
    let n = 4;
    for s in [
        Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 0.0,
            script_penalty: 2.0,
            foreign: Default::default(),
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
        Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 1.5,
            script_penalty: 1.0,
            foreign: Default::default(),
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
    ] {
        let exact = exact_seq_probs(&s, 0, n);
        assert_mtp_matches_exact(&s, n, 7, &exact, &|q| exact.contains_key(q));
        // and the penalty matters: Latin tokens where the flag is set are rarer than without it (the drafts
        // after "가" are " go": the flag changes inside verify passes)
        let s0 = Sampling { script_penalty: 0.0, foreign: Default::default(), ..s.clone() };
        let switch = |e: &HashMap<Vec<u32>, f64>| -> f64 {
            let hit = |q: &[u32]| {
                (1..q.len()).any(|i| {
                    script_of(&q[..i]).penalize() && crate::qwen4::run::script::latin_initial(text(q[i]).as_bytes())
                })
            };
            e.iter().filter(|(q, _)| hit(q)).map(|x| x.1).sum()
        };
        let (a, b) = (switch(&exact), switch(&exact_seq_probs(&s0, 0, n)));
        eprintln!("script {}: P(a switch to Latin) {a:.4} vs {b:.4} without the penalty", s.script_penalty);
        assert!(b > 0.01 && a < 0.75 * b);
    }
}

#[test]
fn mtp_greedy_with_script_penalty_matches_plain() {
    for b in [0.0f32, 0.5, 2.0, 3.0] {
        for p in [0.0f32, 0.5, 1.5, 2.0] {
            let s = Sampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: p,
                script_penalty: b,
                foreign: Default::default(),
                ban: Ban::default(),
                repeat: Repeat::default(),
                seed: None,
            };
            for prompt in [[1u32, 2], [3, 0], [2, 4]] {
                let want = toy_generate(&s, 0, &prompt, 12, &mut Rng::new(1));
                for k in [1, 2, 3] {
                    assert_eq!(toy_generate(&s, k, &prompt, 12, &mut Rng::new(1)), want, "b {b} p {p} k={k}");
                }
            }
        }
    }
}

/// Banned tokens (token 3 always, token 1 once: banned after it was emitted, also after a draft of it in a verify
/// pass): MTP sequence distributions equal plain decoding's, no sampled sequence contains a banned token (also in
/// the rounding fallbacks of `sample` / `spec_pick`), and greedy output is identical with and without MTP.
#[test]
fn mtp_with_banned_tokens_matches_plain() {
    let ban = Ban { ids: vec![3], once: Some(1) };
    let ok = |q: &[u32]| !q.contains(&3) && q.iter().filter(|&&t| t == 1).count() <= 1;
    let n = 4;
    for s in [
        Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 0.0,
            script_penalty: 0.0,
            foreign: Default::default(),
            ban: ban.clone(),
            repeat: Repeat::default(),
            seed: None,
        },
        Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 1.5,
            script_penalty: 1.0,
            foreign: Default::default(),
            ban: ban.clone(),
            repeat: Repeat::default(),
            seed: None,
        },
    ] {
        let exact = exact_seq_probs(&s, 0, n);
        assert!(exact.iter().all(|(q, &p)| p == 0.0 || ok(q)), "a banned token with probability > 0");
        assert_mtp_matches_exact(&s, n, 17, &exact, &ok);
        // without the ban the toy does produce these tokens (drafts of them too: 0 -> 1 -> 3)
        let free = exact_seq_probs(&Sampling { ban: Ban::default(), ..s.clone() }, 0, n);
        let bad: f64 = free.iter().filter(|(q, _)| !ok(q)).map(|x| x.1).sum();
        assert!(bad > 0.1, "{bad}");
    }
    for p in [0.0f32, 1.5] {
        let s = Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: p,
            script_penalty: 0.0,
            foreign: Default::default(),
            ban: ban.clone(),
            repeat: Repeat::default(),
            seed: None,
        };
        for prompt in [[1u32, 2], [3, 0], [2, 4], [0, 1]] {
            let want = toy_generate(&s, 0, &prompt, 12, &mut Rng::new(1));
            assert!(ok(&want), "{want:?}");
            for k in [1, 2, 3] {
                assert_eq!(toy_generate(&s, k, &prompt, 12, &mut Rng::new(1)), want, "p {p} k={k}");
            }
        }
    }
}

/// The DRY penalty (engine/repeat.rs): verify row m's list is computed from the response plus the drafts d1..dm,
/// so MTP sequence distributions (k = 1, 2) equal plain decoding's (k = 0) and greedy output is identical for
/// k = 1..3; the toy's peaked, last-token dependent logits repeat short patterns, which the penalty makes rarer.
#[test]
fn mtp_with_dry_penalty_matches_plain() {
    // the DRY penalty only acts on loops ("X X X"): make them likely
    SELF_BONUS.with(|b| b.set(3.0));
    let strong = Repeat { multiplier: 1.5, base: 2.0, allowed_len: 1, loop_stop: 0 };
    let dflt = Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };
    let two = Repeat { multiplier: 3.0, base: 2.0, allowed_len: 2, loop_stop: 0 };
    let mk = |t: f32, p: f32, b: f32, repeat: Repeat| Sampling {
        temperature: t,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: p,
        script_penalty: b,
        foreign: Default::default(),
        ban: Ban::default(),
        repeat,
        seed: None,
    };
    // (sampling, tokens, the penalty visibly changes the distribution)
    for (s, n, matters) in [
        (
            Sampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 0.0,
                script_penalty: 0.0,
                foreign: Default::default(),
                ban: Ban::default(),
                repeat: strong,
                seed: None,
            },
            5,
            true,
        ),
        (
            Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: 0.5,
                script_penalty: 1.0,
                foreign: Default::default(),
                ban: Ban { ids: vec![], once: Some(2) },
                repeat: dflt,
                seed: None,
            },
            5,
            false,
        ),
        (mk(1.0, 0.0, 0.0, two), 6, true),
    ] {
        let exact = exact_seq_probs(&s, 0, n);
        assert_mtp_matches_exact(&s, n, 27, &exact, &|q| exact.contains_key(q));
        // the penalty matters: sequences with a penalized continuation are rarer than without it
        let off = exact_seq_probs(&Sampling { repeat: Repeat::default(), ..s.clone() }, 0, n);
        let hit = |e: &HashMap<Vec<u32>, f64>| -> f64 {
            let pen = |q: &[u32]| {
                (1..q.len()).any(|i| history_of(&q[..i]).penalties(&s.repeat, &[]).iter().any(|x| x.0 == q[i]))
            };
            e.iter().filter(|(q, _)| pen(q)).map(|x| x.1).sum()
        };
        let (a, b) = (hit(&exact), hit(&off));
        eprintln!("dry {:?}: P(a penalized continuation) {a:.4} vs {b:.4} without", s.repeat);
        assert!(!matters || (b > 0.01 && a < 0.8 * b));
    }
    for r in [strong, Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 0 }] {
        for p in [0.0f32, 1.5] {
            let s = Sampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: p,
                script_penalty: 0.0,
                foreign: Default::default(),
                ban: Ban::default(),
                repeat: r,
                seed: None,
            };
            for prompt in [[1u32, 2], [3, 0], [2, 4], [0, 1]] {
                let want = toy_generate(&s, 0, &prompt, 16, &mut Rng::new(1));
                for k in [1, 2, 3] {
                    assert_eq!(toy_generate(&s, k, &prompt, 16, &mut Rng::new(1)), want, "{r:?} p {p} k={k}");
                }
            }
        }
    }
}

/// structured outputs: neither the DRY penalty nor the loop stop (`[true, true, ...]` is valid JSON)
/// The foreign-script penalty (tokens: Hangul, a Latin word, punctuation, Han, Cyrillic; Han allowed by the request:
/// the weak amount): greedy MTP output equals plain decoding's for every k, with and without P and B, and F changes
/// the output.
#[test]
fn mtp_greedy_with_foreign_penalty_matches_plain() {
    let _toy = ForeignToy::on();
    let han = 1u32 << crate::qwen4::run::script::Group::Cjk as u32;
    let mut changed = 0;
    for f in [0.0f32, 1.0, 4.0] {
        for allow in [0, han] {
            for (p, b) in [(0.0f32, 0.0f32), (0.5, 2.0), (1.5, 1.0)] {
                let s = Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    presence_penalty: p,
                    script_penalty: b,
                    foreign: Foreign { penalty: f, weak: f / 4.0, allow },
                    ban: Ban::default(),
                    repeat: Repeat::default(),
                    seed: None,
                };
                let off = Sampling { foreign: Foreign::OFF, ..s.clone() };
                for prompt in [[1u32, 2], [3, 0], [2, 4]] {
                    let want = toy_generate(&s, 0, &prompt, 12, &mut Rng::new(1));
                    for k in [1, 2, 3] {
                        assert_eq!(toy_generate(&s, k, &prompt, 12, &mut Rng::new(1)), want, "f {f} p {p} k={k}");
                    }
                    changed += (want != toy_generate(&off, 0, &prompt, 12, &mut Rng::new(1))) as usize;
                }
            }
        }
    }
    assert!(changed > 0, "F never changed an output");
}

/// MTP sequence distributions equal plain decoding's with the foreign-script penalty (the mask of a verify row
/// follows its drafts), and the penalty matters: fewer switches into a script the request does not allow.
#[test]
fn mtp_sampling_with_foreign_penalty_matches_plain() {
    let _toy = ForeignToy::on();
    let n = 4;
    for s in [
        Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 0.0,
            script_penalty: 0.0,
            foreign: Foreign { penalty: 2.0, weak: 0.5, allow: 0 },
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
        Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 1.5,
            script_penalty: 1.0,
            foreign: Foreign { penalty: 1.5, weak: 0.4, allow: 1 << crate::qwen4::run::script::Group::Cjk as u32 },
            ban: Ban::default(),
            repeat: Repeat::default(),
            seed: None,
        },
    ] {
        let exact = exact_seq_probs(&s, 0, n);
        assert_mtp_matches_exact(&s, n, 11, &exact, &|q| exact.contains_key(q));
        let s0 = Sampling { foreign: Foreign::OFF, ..s.clone() };
        // P(a token of a foreign group right after a letter of another one that is not allowed)
        let switch = |e: &HashMap<Vec<u32>, f64>| -> f64 {
            let hit = |q: &[u32]| {
                (1..q.len()).any(|i| {
                    let mut sc = script_of(&q[..i]);
                    sc.allow(s.foreign.allow);
                    let g = crate::qwen4::run::script::token_group(text(q[i]).as_bytes());
                    g != 0 && (sc.foreign() >> g) & 1 != 0 && (s.foreign.allow >> g) & 1 == 0
                })
            };
            e.iter().filter(|(q, _)| hit(q)).map(|x| x.1).sum()
        };
        let (a, b) = (switch(&exact), switch(&exact_seq_probs(&s0, 0, n)));
        eprintln!("foreign {}: P(a switch) {a:.4} vs {b:.4} without the penalty", s.foreign.penalty);
        assert!(b > 0.01 && a < 0.9 * b);
    }
}

#[test]
fn constrained_generations_have_no_repetition_guard() {
    let r = Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };
    assert_eq!(repeat_of(r, false), r);
    assert!(!repeat_of(r, true).on());
}

/// presence penalty 0: the sampled tokens are the unpenalized ones (seeded)
#[test]
fn presence_penalty_zero_is_identity() {
    let s0 = Sampling {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 3,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Ban::default(),
        repeat: Repeat::default(),
        seed: None,
    };
    let gen = [true; V];
    for last in 0..V as u32 {
        assert_eq!(penalized(last, &gen, &[1, 2], 0.0), toy_logits(last).to_vec());
    }
    let a = toy_generate(&s0, 0, &[4], 50, &mut Rng::new(9));
    let mut rng = Rng::new(9);
    let mut last = 4;
    let b: Vec<u32> = (0..50)
        .map(|_| {
            last = sample(&toy_logits(last), &s0, &mut rng) as u32;
            last
        })
        .collect();
    assert_eq!(a, b);
}
