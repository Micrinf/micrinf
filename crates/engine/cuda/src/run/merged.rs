// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Merged decode passes with MTP drafts over the engine's sequences (context/seq.rs; micrinf-engine-metal's
//! engine/multi.rs and backend `merged_unit` on CUDA): one batched pass of up to [`BM`] rows that belong to several
//! sequences, each contributing its next token and its drafts (at most `kmax + 1` rows, consecutive in the pass).
//!
//! The pass is [`Engine::multi_step`]'s batched pass with groups of rows per sequence:
//! - everything weight-bound runs over all rows at once with the R-row GEMV kernels (per row the one-row arithmetic),
//!   the routed experts one block per (row, expert) pair, the lm_head per row with the row's penalty words;
//! - attention: every row against its sequence's cache at its own position (one launch over all rows; a row sees the
//!   K / V its sequence's earlier rows appended in the same pass, as in the single-stream verify pass);
//! - DeltaNet: `delta_multi`, one block row per group running `delta_rows` over the group's rows in order (the
//!   single-stream verify kernel); PLE conv: one launch per row in row order;
//! - recurrent states: row t of a group uses its sequence's verify slots ([`Engine::slots`] of row t: row 0 in place,
//!   later rows into the sequence's own extra slots), so [`Engine::multi_commit`] is the verify commit per sequence;
//! - penalties: row t >= 1 of a group is penalized as verify row t (presence: the drafts 1..=t set in a copy of the
//!   sequence's presence bitmap; script-switch flag, once-token flag and DRY list of row t moved to row 0 of the row's
//!   words, which batched rows read).
//!
//! So a sequence's rows give the tokens its own single-stream verify pass would (same kernels, same summation order
//! per row), and greedy merged MTP decoding reproduces single-stream MTP greedy decoding, in passes of up to 4 rows.
//! Passes of 5 rows or more (`MICRINF_MERGED_GEMM_MIN`, default `MICRINF_BATCH_GEMM_MIN` = 5) run the dense
//! projections as cuBLAS GEMMs instead (faster; the prefill's arithmetic: tokens may change). A pass whose groups have one row each is
//! [`Engine::multi_step`]'s pass.
//!
//! MTP head: after the commit each stream's head step runs on its sequence's MTP cache (selected: context/seq.rs swaps
//! it in) over the stream's bus rows of the pass ([`Src::Row`]), as the single-stream cycle (draft/mtp.rs).
//! [`Engine::merged_cycle`] runs one k = 1 cycle of every stream of a pass: what a merged work unit calls.
use super::batch::*;
use super::*;
use crate::draft::mtp::Src;

/// A sequence's part of a pending merged pass.
pub(crate) struct MPend {
    pos0: usize,
    ctx0: Vec<i64>,
    ids: Vec<u32>,
}

/// `delta_multi` parameters (deltanet.cuh DeltaMultiP).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DeltaMultiP {
    d: DeltaP,
    prm: u64,
    tstride: i32,
}

/// GEMM threshold of merged passes with drafts (rows; usize::MAX: never): `MICRINF_MERGED_GEMM_MIN` (0 = never), by
/// default the one of passes without drafts (`MICRINF_BATCH_GEMM_MIN`, 5).
pub(crate) fn gemm_multi_from_env() -> usize {
    match std::env::var("MICRINF_MERGED_GEMM_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(m) => m,
        None => gemm_min(),
    }
}

impl Batch {
    /// Rows from which a batched pass runs its dense projections as GEMMs (`multi`: a merged pass with drafts).
    pub(crate) fn gemm_min(&self, multi: bool) -> usize {
        if multi {
            self.gemm_multi
        } else {
            self.gemm_from
        }
    }
}

/// A stream of a merged cycle ([`Engine::merged_cycle`]).
#[derive(Clone, Copy, Debug)]
pub struct MStream {
    /// its sequence (context/seq.rs)
    pub seq: usize,
    /// the last emitted token (consumed by this pass)
    pub cur: u32,
    /// its draft (the sequence's last MTP step's): verified in this pass when there is room for it
    pub draft: Option<u32>,
    /// the stream decodes with MTP: its MTP cache gets the kept positions and the cycle returns its next draft
    pub mtp: bool,
    /// tokens the cycle may emit (>= 1; the draft row is verified even when 1, as the single-stream k = 1 cycle)
    pub max_emit: usize,
}

/// What a merged cycle did for one stream.
#[derive(Clone, Debug, Default)]
pub struct MOut {
    /// emitted tokens (>= 1; each added to the stream's penalties)
    pub emitted: Vec<u32>,
    /// the next draft (MTP streams)
    pub draft: Option<u32>,
    /// the loop stop found a loop after one of the emitted tokens
    pub looped: bool,
    /// drafts verified / accepted
    pub drafted: usize,
    pub accepted: usize,
}

/// Per verify row of a merged cycle: (stream index, pass row, the base's greedy step after it, the draft the next
/// row of the stream consumed (None for its last row)); None accepts the draft, Some(t) emits t and ends the stream's
/// cycle. The pass row's distribution: [`Engine::candidates_row`] / [`Engine::logits_row`].
pub type MergedPolicy<'a> = dyn FnMut(&Engine, usize, usize, Step, Option<u32>) -> Result<Option<u32>> + 'a;

impl Engine {
    pub(crate) fn delta_multi(&self, d: DeltaP, n: usize) -> Result<()> {
        let p = DeltaMultiP { d, prm: self.prm_at(0), tstride: (TAB_ROW / 8) as i32 };
        self.k("delta_multi", [128, n as u32, 1], [256, 1, 1], 0, &p)
    }

    /// Merged pass: sequence `seqs[g]` consumes `ids[g]` (its next token, then its drafts; 1..=`kmax + 1` ids) at its
    /// positions; returns the greedy step after every row, per sequence (each with its penalties; row t >= 1 also
    /// penalizes the drafts ids[g][1..=t], as a verify row). At most [`BM`] rows in all, distinct sequences. No
    /// sequence moves until [`Engine::multi_commit`]; until the next pass, [`Engine::candidates_row`] /
    /// [`Engine::logits_row`] give each row's distribution (rows of [`Engine::multi_rows`]). The caller reserved each
    /// sequence's rows ([`Engine::reserve_region`]).
    pub fn multi_verify(&mut self, seqs: &[usize], ids: &[&[u32]]) -> Result<Vec<Vec<Step>>> {
        let t0 = Instant::now();
        let total: usize = ids.iter().map(|x| x.len()).sum();
        let extra: usize = ids.iter().map(|x| x.len().saturating_sub(1)).sum();
        let rmax = (self.kmax + 1).min(self.nds);
        if seqs.len() != ids.len()
            || seqs.is_empty()
            || total > BM
            || ids.iter().any(|x| x.is_empty() || x.len() > rmax)
        {
            return Err(Error(format!(
                "merged pass of {} sequences / {total} rows (1..={BM}, 1..={rmax} per sequence)",
                seqs.len()
            )));
        }
        if self.off.is_some() {
            return Err(Error("merged passes need the Resident strategy".into()));
        }
        if self.spec.is_some() {
            return Err(Error("merged pass during a pending verify".into()));
        }
        self.merged_scratch()?;
        let nseq = self.seqs();
        {
            let b = self.batch.as_mut().unwrap();
            if b.mpend.len() < nseq {
                b.mpend.resize_with(nseq, || None);
            }
            b.mlast.clear();
            b.mlast.resize(nseq, None);
        }
        for (j, (&q, x)) in seqs.iter().zip(ids).enumerate() {
            if q >= nseq || seqs[..j].contains(&q) {
                return Err(Error(format!("merged pass: sequence {q} invalid or twice")));
            }
            if self.batch.as_ref().unwrap().mpend[q].is_some() {
                return Err(Error(format!("sequence {q}: merged pass not committed")));
            }
            if self.pos_of(q) + x.len() > self.capacity {
                return Err(Error(format!("context full ({} tokens)", self.capacity)));
            }
            if let Some(&t) = x.iter().find(|&&t| t as usize >= self.cfg.vocab) {
                return Err(Error(format!("token {t} out of range")));
            }
        }
        if let Err(e) = self.multi_prep(seqs, ids) {
            self.multi_rollback(seqs);
            return Err(e);
        }
        let s = &self.cuda.stream;
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let up = (|| -> Result<()> {
            s.h2d(self.act.inp.ptr, self.inp_h.ptr, INP_EMB_ROW + total * H * 2)?;
            if ple {
                // SAFETY: INP_EMB and INP_TAB are offsets of regions inside inp_h (INP_BYTES)
                s.h2d(self.act.inp.at(INP_EMB), unsafe { self.inp_h.ptr.add(INP_EMB) }, total * H * 2)?;
            }
            s.h2d(self.act.inp.at(INP_TAB), unsafe { self.inp_h.ptr.add(INP_TAB) }, total * TAB_ROW)
        })();
        if let Err(e) = up.and_then(|_| self.words_upload(total)) {
            self.multi_rollback(seqs);
            return Err(e);
        }
        let v = Variant { rows: total, sparse_from: total, group: true, batch: true, smask: (extra > 0) as u32 };
        self.ev.0.record(&self.cuda.stream)?;
        self.run_pass(v)?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * total)?;
        s.sync()?;
        let gpu_s = self.ev.0.elapsed_ms(&self.ev.1)? as f64 / 1e3;
        self.prof_collect()?;
        let wall_s = t0.elapsed().as_secs_f64();
        let out = self.out_h.slice::<i32>(0, 2 * total);
        let mut r = 0;
        Ok(ids
            .iter()
            .map(|x| {
                let o = (r..r + x.len())
                    .map(|j| Step { token: out[2 * j + 1] as u32, index: out[2 * j] as u32, gpu_s, wall_s })
                    .collect();
                r += x.len();
                o
            })
            .collect())
    }

    /// A merged pass that did not run: the sequences' pending parts dropped, their n-gram contexts the committed ones.
    fn multi_rollback(&mut self, seqs: &[usize]) {
        let n1 = self.cfg.ngram - 1;
        for &q in seqs {
            let p = self.batch.as_mut().and_then(|b| b.mpend.get_mut(q)).and_then(|p| p.take());
            if let Some(p) = p {
                if self.select(q).is_ok() {
                    self.ngram.ctx = p.ctx0[p.ctx0.len() - n1..].to_vec();
                }
            }
            if let Some(b) = self.batch.as_mut() {
                b.mlast.fill(None);
            }
        }
    }

    /// Host inputs of a merged pass (rows grouped per sequence: embedding, n-gram row, parameters, state table and
    /// penalty words of each row) and the sequences' pending parts.
    fn multi_prep(&mut self, seqs: &[usize], ids: &[&[u32]]) -> Result<()> {
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let nl = self.layers.len();
        let n1 = self.cfg.ngram - 1;
        let mut r0 = 0;
        for (&q, &x) in seqs.iter().zip(ids) {
            let n = x.len();
            self.select(q)?;
            let pos0 = self.pos;
            // (paged KV pool: the rows' pages mapped, shared ones copied first)
            self.kv_rows(pos0, pos0 + n)?;
            self.slots_tick(n)?;
            if self.ngram.ctx.is_empty() {
                self.ngram.ctx = vec![self.cfg.eos; n1];
            }
            let ctx0 = self.ngram.ctx.clone();
            {
                let b = self.batch.as_mut().unwrap();
                b.mpend[q] = Some(MPend { pos0, ctx0, ids: x.to_vec() });
                b.mlast[q] = Some((r0, n));
            }
            for (t, &token) in x.iter().enumerate() {
                let r = r0 + t;
                read_embedding(&self.st, token as usize, self.inp_h.slice::<u16>(INP_EMB_ROW + r * H * 2, H))?;
                if ple {
                    // (the selected sequence's n-gram context, advanced by its rows; the commit sets it)
                    let e = self.ngram.embed(token as i64)?;
                    let dst = self.inp_h.slice::<u16>(INP_EMB + r * H * 2, H);
                    for (d, v) in dst.iter_mut().zip(e) {
                        *d = f32_to_f16(v);
                    }
                }
                let p = pos0 + t;
                let t_ = p + 1;
                let ng = t_ / RATIO;
                let n_attn = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
                let g = if t_.is_multiple_of(RATIO) { (t_ / RATIO) as i32 - 1 } else { -1 };
                // (row t of n: prm[5] = t, prm[6] = n, for delta_multi; prm[7]: the sequence's page table)
                let prm: [i32; 8] =
                    [p as i32, n_attn as i32, g, ng as i32, t_ as i32, t as i32, n as i32, self.kv_prm_pt()];
                self.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&prm);
                // the verify pass's row t: its recurrent state slots, the sequence's caches
                let (din, dout, cin, cout) = self.slots(t);
                let tab = self.inp_h.slice::<u64>(INP_TAB + r * TAB_ROW, TAB_ENTRIES * 4);
                tab.fill(0);
                for (li, s) in self.state.iter().enumerate() {
                    let e = &mut tab[li * 4..li * 4 + 4];
                    if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                        e.copy_from_slice(&[st[din].ptr, st[dout].ptr, c[cin].ptr, c[cout].ptr]);
                    } else if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                        e.copy_from_slice(&[kc.ptr, vc.ptr, ik.ptr, kg.ptr]);
                    }
                }
                tab[nl * 4] = self.act.ple[cin].ptr;
                tab[nl * 4 + 1] = self.act.ple[cout].ptr;
                self.words_from_selected(r);
            }
            if n > 1 {
                self.draft_words(x, r0);
            }
            r0 += n;
        }
        Ok(())
    }

    /// Penalty words of the draft rows of the selected sequence (rows r0 + 1 .. r0 + len, written by
    /// `words_from_selected`): the drafts before the row in the presence bitmap, and the row's script-switch flag,
    /// once-token flag and DRY list as row 0's.
    fn draft_words(&mut self, x: &[u32], r0: usize) {
        self.script_flags(&x[1..]);
        self.guard_rows(&x[1..]);
        let b = self.batch.as_ref().unwrap();
        let (rw, so, go) = (b.rw, b.scr_off(), b.gd_off());
        for t in 1..x.len() {
            let w = b.words_h.slice::<u32>((r0 + t) * rw * 4, rw);
            if self.pen_on {
                for &d in &x[1..=t] {
                    if let Some(i) = self.vocab_index(d) {
                        w[PEN_HEAD + i / 32] |= 1 << (i % 32);
                    }
                }
            }
            w[so + 1] = self.scr_h[(1 + t).min(SCR_ROWS)];
            w[so + SCR_MASKS] = self.scr_h[SCR_MASKS + t.min(SCR_ROWS - 1)];
            let h = self.guard.head_as_row0(t);
            w[go..go + h.len()].copy_from_slice(&h);
        }
        // back to the rows of plain decoding (row 0: the response so far)
        self.script_flags(&[]);
        self.guard_rows(&[]);
    }

    /// Rows (first, count) of sequence `q` in the last merged pass (None: not in it).
    pub fn multi_rows(&self, q: usize) -> Option<(usize, usize)> {
        self.batch.as_ref()?.mlast.get(q).copied().flatten()
    }

    /// Keeps the first `keeps[g]` tokens (1..=n) of sequence `seqs[g]`'s rows of the pending merged pass (the verify
    /// commit of each: its context becomes the context before the pass plus ids[..keep]). Every sequence of the pass
    /// must be committed (in one call or several) before its next pass.
    pub fn multi_commit(&mut self, seqs: &[usize], keeps: &[usize]) -> Result<()> {
        let n1 = self.cfg.ngram - 1;
        if seqs.len() != keeps.len() {
            return Err(Error("multi_commit: one keep per sequence".into()));
        }
        for (&q, &keep) in seqs.iter().zip(keeps) {
            let p = self
                .batch
                .as_ref()
                .and_then(|b| b.mpend.get(q))
                .and_then(|p| p.as_ref())
                .ok_or_else(|| Error(format!("sequence {q}: commit without a merged pass")))?;
            if keep == 0 || keep > p.ids.len() {
                return Err(Error(format!("commit: keep {keep} of {} rows", p.ids.len())));
            }
        }
        for (&q, &keep) in seqs.iter().zip(keeps) {
            self.select(q)?;
            let p = self.batch.as_mut().unwrap().mpend[q].take().unwrap();
            self.pos = p.pos0 + keep;
            self.commit_slots(keep);
            let mut hist = p.ctx0;
            hist.extend(p.ids[..keep].iter().map(|&t| t as i64));
            self.ngram.ctx = hist[hist.len() - n1..].to_vec();
        }
        Ok(())
    }

    /// After [`Engine::multi_commit`] (and the emitted tokens' penalties): the MTP rows of sequence `q`'s kept
    /// positions (its bus rows of the last merged pass + `emitted`, the tokens that followed them); returns the next
    /// draft. Selects `q`. An MTP cache behind the position (passes without drafts) continues from the position (the
    /// rows between stay as they are: drafts only).
    pub fn mtp_update_merged(&mut self, q: usize, emitted: &[u32]) -> Result<Step> {
        let (r0, n) = self.multi_rows(q).ok_or_else(|| Error(format!("sequence {q}: no rows in the last pass")))?;
        if self.batch.as_ref().unwrap().mpend[q].is_some() {
            return Err(Error(format!("sequence {q}: merged pass not committed")));
        }
        if emitted.is_empty() || emitted.len() > n {
            return Err(Error(format!("MTP update of {} tokens over {n} rows", emitted.len())));
        }
        self.select(q)?;
        let pos0 = self.pos - emitted.len();
        if let Some(m) = self.mtp.as_mut() {
            m.offset = pos0;
            m.pending = false;
        }
        self.mtp_step(emitted, Src::Row(r0))
    }

    /// One k = 1 speculative cycle of every stream in one merged pass (draft/mtp.rs `cycle` per stream): the pass verifies
    /// each stream's `cur` and its draft (when it has one and room for it), `policy` decides per row (the stream's rows
    /// in order, stopping at its first emitted token of its own), the kept tokens are committed and added to the
    /// stream's penalties, and each MTP stream's head gets the kept positions and yields its next draft. A stream stops
    /// at an EOS token in `eos` or after `max_emit` tokens. Greedy (`policy` = equality of the draft and the greedy
    /// token) gives every stream the tokens of its own single-stream MTP decoding.
    pub fn merged_cycle(&mut self, streams: &[MStream], eos: &[u32], policy: &mut MergedPolicy) -> Result<Vec<MOut>> {
        let t0 = Instant::now();
        let mtp_ok = self.mtp.is_some() && self.kmax >= 1;
        let ids: Vec<Vec<u32>> = streams
            .iter()
            .map(|m| {
                let mut v = vec![m.cur];
                // (as the single-stream loop: the draft row only with room for it)
                if let Some(d) = m.draft.filter(|_| m.mtp && mtp_ok && self.pos_of(m.seq) + 2 <= self.capacity) {
                    v.push(d);
                }
                v
            })
            .collect();
        let seqs: Vec<usize> = streams.iter().map(|m| m.seq).collect();
        let refs: Vec<&[u32]> = ids.iter().map(|x| &x[..]).collect();
        let steps = self.multi_verify(&seqs, &refs)?;
        let t1 = Instant::now();
        let mut outs: Vec<MOut> = Vec::with_capacity(streams.len());
        let mut r0 = 0;
        for (j, m) in streams.iter().enumerate() {
            let x = &ids[j];
            let mut o = MOut { drafted: x.len() - 1, ..MOut::default() };
            for (i, &st) in steps[j].iter().enumerate() {
                let draft = x.get(i + 1).copied();
                let (tok, stop) = match policy(self, j, r0 + i, st, draft)? {
                    None => {
                        o.accepted += 1;
                        (draft.ok_or_else(|| Error("policy accepted a draft past the last row".into()))?, false)
                    }
                    Some(t) => (t, true),
                };
                o.emitted.push(tok);
                if stop || eos.contains(&tok) || o.emitted.len() >= m.max_emit.max(1) {
                    break;
                }
            }
            r0 += x.len();
            outs.push(o);
        }
        let t2 = Instant::now();
        let keeps: Vec<usize> = outs.iter().map(|o| o.emitted.len()).collect();
        self.multi_commit(&seqs, &keeps)?;
        for (m, o) in streams.iter().zip(outs.iter_mut()) {
            self.select(m.seq)?;
            for &t in &o.emitted {
                self.penalty_add(t);
                o.looped |= self.repeat_on() && crate::backend::loop_found(self);
            }
        }
        let t3 = Instant::now();
        // MTP rows of the kept positions (always, so the cache covers every position also when the stream ends here)
        // and the next drafts
        if mtp_ok {
            for (m, o) in streams.iter().zip(outs.iter_mut()) {
                if m.mtp {
                    o.draft = Some(self.mtp_update_merged(m.seq, &o.emitted)?.token);
                }
            }
        }
        let rows: usize = ids.iter().map(|x| x.len()).sum();
        let emitted: usize = outs.iter().map(|o| o.emitted.len()).sum();
        let gpu = steps[0][0].gpu_s;
        let ts = [
            (t1 - t0).as_secs_f64(),
            gpu,
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
            t3.elapsed().as_secs_f64(),
        ];
        merged_prof(streams.len(), rows, emitted, ts);
        Ok(outs)
    }
}

/// Profile of merged cycles per (streams, rows) (`MICRINF_MERGED_PROF=1`): every 64 cycles a log line with the mean
/// times (ms) of the pass (host + GPU), its GPU part, the policy, commit + penalties, MTP updates; and tokens per pass.
fn merged_prof(streams: usize, rows: usize, emitted: usize, t: [f64; 5]) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("MICRINF_MERGED_PROF").is_ok_and(|v| v != "0")) {
        return;
    }
    type Acc = HashMap<(usize, usize), (usize, usize, [f64; 5])>;
    static P: Mutex<Option<Acc>> = Mutex::new(None);
    let mut g = P.lock().unwrap();
    let x = g.get_or_insert_with(HashMap::new).entry((streams, rows)).or_insert((0, 0, [0.0; 5]));
    x.0 += 1;
    x.1 += emitted;
    for (a, b) in x.2.iter_mut().zip(t) {
        *a += b;
    }
    if x.0 == 64 {
        let n = x.0 as f64;
        let ms: Vec<String> = x.2.iter().map(|v| format!("{:.2}", 1e3 * v / n)).collect();
        eprintln!(
            "merged cycles: {streams} streams {rows} rows x64: {:.2} tokens/pass; ms pass {} (gpu {}) pick {} commit {} mtp {}",
            x.1 as f64 / n,
            ms[0],
            ms[1],
            ms[2],
            ms[3],
            ms[4]
        );
        *x = (0, 0, [0.0; 5]);
    }
}
