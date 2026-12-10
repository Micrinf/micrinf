// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Speculative verify passes (micrinf-engine's engine/verify.rs and mtp/rollback.rs on CUDA).
//!
//! A verify pass consumes ids = [cur, d1..dk] (S = k + 1 <= RM) at positions pos .. pos + S in one pass: the weight
//! GEMVs read every weight once for all rows (R-row kernels, per row exactly the one-row arithmetic), the recurrent
//! and attention kernels run row by row exactly as in a decode step. So every row's greedy token equals the one a
//! decode step would produce in its place, and greedy speculative decoding reproduces plain greedy decoding.
//!
//! | state | during the pass | `commit(keep)` |
//! |---|---|---|
//! | DeltaNet state | row 0 in place in the current slot, row r >= 1 into slot scur + r | slot of row keep - 1 |
//! | conv / PLE conv state | row r: slot ccur + r -> ccur + r + 1 | slot of row keep - 1's output |
//! | KV, indexer keys | rows written at pos .. pos + S | position pos + keep (later rows are overwritten) |
//! | indexer group keys | a group completed by a row is computed | a rejected row's group is recomputed when its position is consumed again |
//! | n-gram context | advanced by all S ids | last n - 1 of [context before; ids[..keep]] |
//! | presence penalty | row r also penalizes d1..dr (pen[1 + e]) | the caller adds the emitted tokens |
//! | script-switch flags | row r: the text state after d1..dr (scr[1 + r]) | the caller adds the emitted tokens |
//! | banned once token, DRY lists | row r: after d1..dr (engine_guard.rs) | the caller adds the emitted tokens |
use super::*;

/// What `commit` needs from the last verify pass.
pub(super) struct Pending {
    pos0: usize,
    ctx0: Vec<i64>,
    ids: Vec<u32>,
}

impl Engine {
    /// Speculative verify: consumes `ids` = [cur, d1..dk] (1 <= len <= kmax + 1) in one pass and returns the greedy
    /// step after each row. Must be followed by [`Engine::commit`] before the next pass.
    pub fn verify(&mut self, ids: &[u32]) -> Result<Vec<Step>> {
        let t0 = Instant::now();
        let n = ids.len();
        if self.spec.is_some() {
            return Err(Error("verify: the previous verify pass is not committed".into()));
        }
        if n == 0 || n > self.kmax + 1 {
            return Err(Error(format!("verify: {n} rows (engine built for at most {} drafts)", self.kmax)));
        }
        let ctx0 =
            if self.ngram.ctx.is_empty() { vec![self.cfg.eos; self.cfg.ngram - 1] } else { self.ngram.ctx.clone() };
        let v = self.prep_rows(ids)?;
        if self.pen_on {
            // row m >= 1 also penalizes the drafts consumed by the rows before it (pen[1 + e], e < m)
            for e in 0..PEN_HEAD - 1 {
                let a = ids.get(e + 1).and_then(|&t| self.pen_rev.get(t as usize)).copied().unwrap_or(-1);
                self.pen_h[1 + e] = if a >= 0 { a as u32 } else { u32::MAX };
            }
            if !self.pen_dirty {
                self.act.pen.write(4, as_bytes(&self.pen_h[1..PEN_HEAD]))?;
            }
        }
        // row m's script-switch flag is the one plain decoding would have after d1..dm (uploaded with the inputs)
        self.script_flags(&ids[1..]);
        // the once-token flags and DRY lists of row m: those plain decoding would have after d1..dm
        self.guard_rows(&ids[1..]);
        self.upload(n)?;
        self.ev.0.record(&self.cuda.stream)?;
        self.run_pass(v)?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * n)?;
        s.sync()?;
        let gpu_s = self.ev.0.elapsed_ms(&self.ev.1)? as f64 / 1e3;
        self.prof_collect()?;
        let wall_s = t0.elapsed().as_secs_f64();
        let out = self.out_h.slice::<i32>(0, 2 * n).to_vec();
        self.spec = Some(Pending { pos0: self.pos, ctx0, ids: ids.to_vec() });
        // positions advance at the commit; the rows' bus (act.hx rows) stays valid for the MTP head until the next pass
        Ok((0..n).map(|r| Step { token: out[2 * r + 1] as u32, index: out[2 * r] as u32, gpu_s, wall_s }).collect())
    }

    /// Keeps the first `keep` (1..=S) tokens of the last verify pass: the context becomes the context before the pass
    /// plus ids[..keep].
    pub fn commit(&mut self, keep: usize) -> Result<()> {
        let p = self.spec.take().ok_or_else(|| Error("commit without a verify pass".into()))?;
        if keep == 0 || keep > p.ids.len() {
            return Err(Error(format!("commit: keep {keep} of {} rows", p.ids.len())));
        }
        self.pos = p.pos0 + keep;
        self.commit_slots(keep);
        let n1 = self.cfg.ngram - 1;
        let mut hist = p.ctx0;
        hist.extend(p.ids[..keep].iter().map(|&t| t as i64));
        self.ngram.ctx = hist[hist.len() - n1..].to_vec();
        Ok(())
    }

    /// The lm_head candidates of row `row` of the last pass (as [`Engine::candidates`]).
    pub fn candidates_row(&self, row: usize) -> Result<Vec<(f32, usize)>> {
        let nb = self.vocab_a.div_ceil(BLOCK);
        let m = nb * TOPK;
        let vals = &self.act.cand_vals;
        let p = GatherP {
            cand: self.act.cand.at(row * m * 4),
            logits: self.act.logits.at(row * self.vocab_a * 2),
            vals: vals.ptr,
            m: m as i32,
        };
        launch(
            self.cuda.func("gather_logits")?,
            [m.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &self.cuda.stream,
            &p,
        )?;
        self.cuda.stream.sync()?;
        let v: Vec<f32> = vals
            .bytes(0, m * 4)
            .map(|b| b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())?;
        let c: Vec<i32> = self
            .act
            .cand
            .bytes(row * m * 4, m * 4)
            .map(|b| b.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())?;
        let mut out: Vec<(f32, usize)> = c.iter().zip(v).map(|(&i, x)| (x, i as usize)).collect();
        out.sort_by_key(|x| x.1);
        out.dedup_by_key(|x| x.1);
        Ok(out)
    }

    /// Logits (vocabulary A, presence and script-switch penalty applied) of row `row` of the last pass.
    pub fn logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let v = self.vocab_a;
        let b = self.act.logits.bytes(row * v * 2, v * 2)?;
        Ok(b.chunks(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
}
