//! The speculative-decoding cycle (src/mtp/cycle.rs `generate`) against mocks, no GPU: a toy base model whose next
//! token depends on a recurrent state (DeltaNet stand-in), the KV length, a PLE-like conv state and the n-gram context,
//! all rolled back through src/mtp/rollback.rs; drafters with controlled acceptance.
//! Checks: output == plain greedy decoding, accept counting, rollback of every state, MTP cache rows == base positions
//! after each update, chained drafts at the right offsets and rewound; a block drafter (DFlash2-style: a whole block
//! of drafts per update) with acceptance stopping at every position of the block.
//! Run: cargo test --release --test mtp_cycle
use micrinf_engine_metal::gpu::Result;
use micrinf_engine_metal::mtp::cycle::{accept_len, generate, BusView, Drafter, SpecBase};
use micrinf_engine_metal::mtp::rollback::{ngram_ctx_after, ple_conv_after, state_slot, SpecLog, StateSlots};

const V: u64 = 97;
const LC: usize = 9;

/// State of the toy model after consuming some tokens.
#[derive(Clone, Debug, PartialEq)]
struct ToyState {
    rec: u64,
    kv: Vec<u32>,
    ctx: Vec<i64>,
    ple: Vec<u64>,
}

impl ToyState {
    fn new() -> Self {
        ToyState { rec: 1, kv: vec![], ctx: vec![], ple: vec![0; LC] }
    }
    /// per-token values the "verify pass" produces
    fn rec_after(&self, tok: u32) -> u64 {
        self.rec
            .wrapping_mul(6364136223846793005)
            .wrapping_add((tok as u64).wrapping_mul(1442695040888963407).wrapping_add(1))
    }
    fn ple_row(tok: u32, rec: u64) -> u64 {
        (tok as u64 * 3 + 1) ^ (rec >> 40)
    }
    fn consume(&mut self, tok: u32) {
        let r = self.rec_after(tok);
        self.rec = r;
        self.kv.push(tok);
        self.ctx = ngram_ctx_after(&self.ctx, &[tok], 1, 2);
        self.ple = ple_conv_after(&self.ple, &[Self::ple_row(tok, r)], 1, LC, 1);
    }
    /// greedy next token
    fn next(&self, eos_at: Option<usize>) -> u32 {
        if let Some(n) = eos_at {
            if self.kv.len() == n {
                return 0;
            }
        }
        let c: i64 = self.ctx.iter().sum();
        let p: u64 = self.ple.iter().fold(0u64, |a, &v| a.wrapping_mul(31).wrapping_add(v));
        let h = self.rec ^ (c as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (self.kv.len() as u64 * 7919) ^ p;
        1 + ((h >> 17) % (V - 1)) as u32
    }
}

fn greedy(prompt: &[u32], max_new: usize, eos_at: Option<usize>) -> Vec<u32> {
    let mut s = ToyState::new();
    for &t in prompt {
        s.consume(t);
    }
    let mut out = vec![];
    loop {
        let t = s.next(eos_at);
        out.push(t);
        if out.len() >= max_new || t == 0 {
            return out;
        }
        s.consume(t);
    }
}

struct MockBase {
    st: ToyState,
    chunk: usize,
    eos_at: Option<usize>,
    // pending verify pass
    log: Option<SpecLog>,
    recs: Vec<u64>,
    ple_prev: Vec<u64>,
    ple_rows: Vec<u64>,
    slots: StateSlots,
    /// rows of the last prefill / verify pass (what bus() would expose)
    last_rows: usize,
    verifies: usize,
}

impl MockBase {
    fn new(chunk: usize, eos_at: Option<usize>) -> Self {
        MockBase {
            st: ToyState::new(),
            chunk,
            eos_at,
            log: None,
            recs: vec![],
            ple_prev: vec![],
            ple_rows: vec![],
            slots: StateSlots::new(9),
            last_rows: 0,
            verifies: 0,
        }
    }
}

impl SpecBase for MockBase {
    fn is_eos(&self, token: u32) -> bool {
        token == 0
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn prefill(&mut self, ids: &[u32], last: bool) -> Result<Option<u32>> {
        assert!(self.log.is_none(), "prefill during a verify pass");
        for &t in ids {
            self.st.consume(t);
        }
        self.last_rows = ids.len();
        Ok(if last { Some(self.st.next(self.eos_at)) } else { None })
    }
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        assert!(self.log.is_none(), "verify without commit");
        assert!(ids.len() <= 8, "verify S <= 8 (a block verify pass)");
        self.log = Some(SpecLog::begin(self.st.kv.len(), &self.st.ctx, 0, ids));
        self.ple_prev = self.st.ple.clone();
        self.recs.clear();
        self.ple_rows.clear();
        // as the engine: all S tokens consumed (states kept per token), KV appended
        let mut s = self.st.clone();
        let mut t = vec![];
        for (j, &id) in ids.iter().enumerate() {
            // the slot the engine would read / write for this token
            let _ = (self.slots.input(j), self.slots.scratch(j));
            let r = s.rec_after(id);
            s.consume(id);
            self.recs.push(r);
            self.ple_rows.push(ToyState::ple_row(id, r));
            t.push(s.next(self.eos_at));
        }
        self.st = s; // "speculative" state: consumed everything until commit
        self.last_rows = ids.len();
        self.verifies += 1;
        Ok(t)
    }
    fn commit(&mut self, ids: &[u32], keep: usize) -> Result<()> {
        let log = self.log.take().expect("commit without verify");
        assert_eq!(log.ids, ids);
        let (off, ctx, _) = log.commit(keep, 2, 4, 0);
        self.st.rec = self.recs[state_slot(keep)];
        self.slots.commit(keep);
        self.st.kv.truncate(off);
        self.st.ctx = ctx;
        self.st.ple = ple_conv_after(&self.ple_prev, &self.ple_rows, keep, LC, 1);
        Ok(())
    }
    fn bus(&self) -> Option<BusView<'_>> {
        None
    }
}

/// Draft quality modes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Quality {
    Perfect,
    Never,
    /// wrong when a hash of (context length, depth) hits 1 of `n`
    Sometimes(u64),
}

struct MockDrafter {
    first: u32,
    /// MTP cache rows: row t = the token that followed base position t
    rows: Vec<u32>,
    q: Quality,
    eos_at: Option<usize>,
    /// (offset before the call, depth) of every chain call
    chain_log: Vec<(usize, usize)>,
    depth: usize,
    updates: usize,
}

impl MockDrafter {
    fn oracle(&self, depth: usize) -> u32 {
        let mut s = ToyState::new();
        s.consume(self.first);
        for &t in &self.rows {
            s.consume(t);
        }
        let right = s.next(self.eos_at);
        let wrong = match self.q {
            Quality::Perfect => false,
            Quality::Never => true,
            Quality::Sometimes(n) => (s.kv.len() as u64 * 2654435761 + depth as u64 * 97).is_multiple_of(n),
        };
        if wrong {
            1 + (right % (V as u32 - 1))
        } else {
            right
        }
    }
}

impl Drafter<MockBase> for MockDrafter {
    fn update(&mut self, base: &MockBase, next: &[u32], draft: bool) -> Result<Option<u32>> {
        assert!(next.len() <= base.last_rows, "update over more rows than the base pass had");
        self.rows.extend_from_slice(next);
        // one MTP row per committed base position
        assert_eq!(self.rows.len(), base.st.kv.len(), "MTP rows != base positions after update");
        self.updates += 1;
        self.depth = 1;
        Ok(if draft { Some(self.oracle(1)) } else { None })
    }
    fn chain(&mut self, token: u32) -> Result<u32> {
        self.depth += 1;
        self.chain_log.push((self.rows.len(), self.depth));
        self.rows.push(token);
        Ok(self.oracle(self.depth))
    }
    fn offset(&self) -> usize {
        self.rows.len()
    }
    fn rewind(&mut self, offset: usize) {
        assert!(offset <= self.rows.len());
        self.rows.truncate(offset);
    }
}

fn run(
    prompt: &[u32],
    max_new: usize,
    k: usize,
    chunk: usize,
    q: Quality,
    eos_at: Option<usize>,
) -> (Vec<u32>, micrinf_engine_metal::mtp::SpecStats, MockBase, MockDrafter) {
    let mut base = MockBase::new(chunk, eos_at);
    let mut dr = MockDrafter { first: prompt[0], rows: vec![], q, eos_at, chain_log: vec![], depth: 0, updates: 0 };
    let mut streamed = vec![];
    let (out, st) = generate(&mut base, &mut dr, prompt, max_new, k, |t| streamed.push(t)).unwrap();
    assert_eq!(out, streamed, "on_token stream");
    (out, st, base, dr)
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1 + (i.wrapping_mul(2654435761).wrapping_add(seed * 40503) >> 7) % (V as u32 - 1)).collect()
}

#[test]
fn output_equals_greedy() {
    for (n, chunk) in [(1usize, 4usize), (5, 2), (13, 4), (13, 64)] {
        for k in 1..=3 {
            for q in [Quality::Perfect, Quality::Never, Quality::Sometimes(3), Quality::Sometimes(7)] {
                let p = prompt(n, (n * 10 + k) as u32);
                let want = greedy(&p, 40, None);
                let (out, st, base, dr) = run(&p, 40, k, chunk, q, None);
                assert_eq!(out, want, "n {n} chunk {chunk} k {k} {q:?}");
                // every committed base token = prompt + all emitted but the last (which is never consumed)
                let mut all = p.clone();
                all.extend_from_slice(&out[..out.len() - 1]);
                assert!(base.st.kv.len() >= all.len() - 1);
                // final state equals a sequential replay of what the base holds
                let mut s = ToyState::new();
                for &t in &base.st.kv {
                    s.consume(t);
                }
                assert_eq!(s, base.st, "rolled-back state != sequential replay");
                assert_eq!(&base.st.kv[..p.len()], &p[..]);
                // the drafter lags only when generation stopped right after a commit (no update followed)
                assert!(dr.rows.len() <= base.st.kv.len() && base.st.kv.len() - dr.rows.len() <= k + 1);
                assert_eq!(st.cycles, base.verifies);
                assert!(
                    st.drafted <= st.cycles * k && st.drafted + k >= st.cycles * k,
                    "drafts per cycle (capped by max_new)"
                );
            }
        }
    }
}

#[test]
fn accept_counting() {
    let p = prompt(9, 3);
    // perfect drafts: every full cycle accepts all k drafts and emits k + 1 tokens
    for k in 1..=3 {
        let (out, st, _, _) = run(&p, 31, k, 4, Quality::Perfect, None);
        assert_eq!(out.len(), 31);
        // 1 token from prefill, then k + 1 per cycle; the last cycle may be cut by max_new (it then drafts only as
        // many tokens as may still be emitted)
        assert_eq!(st.cycles, (30usize).div_ceil(k + 1));
        let cut = 30 % (k + 1) != 0;
        assert_eq!(st.accepted, st.drafted, "k {k}");
        assert_eq!(st.accept_hist[k], st.cycles - cut as usize);
    }
    // useless drafts: one token per cycle
    for k in 1..=3 {
        let (out, st, _, _) = run(&p, 31, k, 4, Quality::Never, None);
        assert_eq!(out.len(), 31);
        assert_eq!(st.accepted, 0);
        assert_eq!(st.cycles, 30);
        assert_eq!(st.accept_hist[0], 30);
        assert!((st.tokens_per_cycle() - 1.0).abs() < 1e-12);
    }
    assert_eq!(accept_len(&[5, 6, 7], &[5, 6, 9, 1]), 2);
    assert_eq!(accept_len(&[5, 6, 7], &[4, 6, 7, 1]), 0);
    assert_eq!(accept_len(&[5, 6, 7], &[5, 6, 7, 1]), 3);
}

#[test]
fn chained_drafts_and_rewind() {
    let p = prompt(7, 11);
    let k = 3;
    let mut base = MockBase::new(4, None);
    let mut dr = MockDrafter {
        first: p[0],
        rows: vec![],
        q: Quality::Sometimes(4),
        eos_at: None,
        chain_log: vec![],
        depth: 0,
        updates: 0,
    };
    let (out, st) = generate(&mut base, &mut dr, &p, 25, k, |_| {}).unwrap();
    assert_eq!(out, greedy(&p, 25, None));
    // k - 1 chain calls per cycle, depths 2..=k, the first at the committed position count and each one row later
    assert_eq!(dr.chain_log.len(), st.cycles * (k - 1));
    for c in dr.chain_log.chunks(k - 1) {
        let base_off = c[0].0;
        for (j, &(off, depth)) in c.iter().enumerate() {
            assert_eq!(depth, j + 2);
            assert_eq!(off, base_off + j, "chained row offsets");
        }
    }
    // chained rows never survive: after the run the MTP rows are exactly the committed positions (the last update
    // happened after the last commit unless generation ended right after a verify)
    assert!(dr.rows.len() <= base.st.kv.len());
    let common = dr.rows.len().min(base.st.kv.len() - 1);
    assert_eq!(&dr.rows[..common], &base.st.kv[1..=common], "MTP row t = token that followed position t");
}

#[test]
fn eos_stops_like_greedy() {
    for eos_at in [9usize, 12, 15] {
        let p = prompt(8, 5);
        let want = greedy(&p, 50, Some(eos_at));
        for k in 1..=3 {
            for q in [Quality::Perfect, Quality::Sometimes(3)] {
                let (out, _, _, _) = run(&p, 50, k, 3, q, Some(eos_at));
                assert_eq!(out, want, "eos_at {eos_at} k {k} {q:?}");
                assert_eq!(*out.last().unwrap(), 0);
            }
        }
    }
}

#[test]
fn ngram_and_ple_rollback_match_sequential() {
    // commit(keep) of a verify pass == consuming ids[..keep] sequentially, for every keep
    let p = prompt(6, 2);
    let ids = [7u32, 8, 9, 10];
    for keep in 1..=4 {
        let mut b = MockBase::new(8, None);
        b.prefill(&p, true).unwrap();
        b.verify(&ids).unwrap();
        b.commit(&ids, keep).unwrap();
        let mut s = ToyState::new();
        for &t in p.iter().chain(&ids[..keep]) {
            s.consume(t);
        }
        assert_eq!(b.st, s, "keep {keep}");
    }
}

/// A block drafter (as src/dflash): every update with a draft proposes a whole block of `block` drafts at once
/// (the greedy continuation, the draft at depth `wrong_at(cycle)` replaced by a wrong token), handed out by
/// `Drafter::drafts`; no chained steps.
struct BlockDrafter {
    first: u32,
    rows: Vec<u32>,
    eos_at: Option<usize>,
    block: Vec<u32>,
    block_size: usize,
    cycle: usize,
}

impl Drafter<MockBase> for BlockDrafter {
    fn update(&mut self, _base: &MockBase, next: &[u32], draft: bool) -> Result<Option<u32>> {
        self.rows.extend_from_slice(next);
        self.block.clear();
        if !draft {
            return Ok(None);
        }
        let mut s = ToyState::new();
        s.consume(self.first);
        for &t in &self.rows {
            s.consume(t);
        }
        // the first wrong draft at depth cycle % (block + 1) (block: none wrong)
        let wrong = self.cycle % (self.block_size + 1);
        self.cycle += 1;
        for j in 0..self.block_size {
            let right = s.next(self.eos_at);
            let d = if j == wrong { 1 + (right % (V as u32 - 1)) } else { right };
            self.block.push(d);
            s.consume(d);
        }
        Ok(Some(self.block[0]))
    }
    fn drafts(&mut self, first: u32, k: usize) -> Result<Vec<u32>> {
        assert_eq!(self.block.first(), Some(&first));
        Ok(self.block[..k.min(self.block.len())].to_vec())
    }
    fn chain(&mut self, _token: u32) -> Result<u32> {
        panic!("a block drafter is never chained")
    }
    fn offset(&self) -> usize {
        self.rows.len()
    }
    fn rewind(&mut self, _offset: usize) {}
}

#[test]
fn block_drafts_equal_greedy_at_every_acceptance() {
    for eos_at in [None, Some(40)] {
        let p = prompt(11, 5);
        let max_new = 70;
        let want = greedy(&p, max_new, eos_at);
        let mut base = MockBase::new(4, eos_at);
        let mut dr = BlockDrafter { first: p[0], rows: vec![], eos_at, block: vec![], block_size: 7, cycle: 0 };
        let (out, st) = generate(&mut base, &mut dr, &p, max_new, 7, |_| {}).unwrap();
        assert_eq!(out, want, "eos_at {eos_at:?}");
        // the state the base holds equals a sequential replay
        let mut s = ToyState::new();
        for &t in &base.st.kv {
            s.consume(t);
        }
        assert_eq!(s, base.st);
        if eos_at.is_none() {
            // every acceptance length 0..=7 occurred (the bonus token follows each)
            assert!(st.accept_hist.iter().all(|&n| n > 0), "{:?}", st.accept_hist);
            assert_eq!(out.len(), max_new, "max_new reached inside a block");
        }
    }
}
