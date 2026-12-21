//! Logits, reset, and snapshots of the decoding state (save and restore).

use super::*;

impl Engine {
    /// The images of the first `pos` tokens of the selected sequence.
    pub(crate) fn rope_at(&self, pos: usize) -> ImageSpans {
        let mut r = self.rope.clone();
        r.truncate(pos);
        r
    }

    /// Logits (vocabulary A, fp16 -> f32) of the last step.
    pub fn logits(&self) -> Vec<f32> {
        let v = self.act.logits.to_vec::<u16>();
        v[..self.vocab_a].iter().map(|&h| crate::weights::npy::f16_to_f32(h)).collect()
    }

    /// Empty context (all states zero).
    pub fn reset(&mut self) {
        let _ = self.settle();
        self.drop_swap();
        for s in &self.state {
            // (the KV pool rows are not cleared: other sequences use the pool, and rows past a position are never
            // read before they are written)
            if let Some(b) = &s.st {
                zero(b);
            }
            if let Some(c) = &s.conv {
                zero(&c[0]);
                zero(&c[1]);
            }
        }
        zero(&self.act.ple[0]);
        zero(&self.act.ple[1]);
        self.pos = 0;
        self.par = 0;
        self.ngram.ctx.clear();
        self.rope.clear();
        self.vis.clear();
        self.clear_spec();
    }

    /// The result `r` of a pass; after an error the context is empty: a part of the pass may have advanced the states
    /// (Gpu::run_icb).
    pub(crate) fn or_lost<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.reset();
        }
        r
    }

    /// Forgets a pending verify pass and the bus rows (after reset / restore).
    pub(crate) fn clear_spec(&mut self) {
        if let Some(v) = self.vf.as_mut() {
            v.clear(self.slot);
        }
        self.bus_src = verify::BusSrc::None;
    }

    /// Copy of the whole decoding state (KV prefix only).
    pub fn snapshot(&self) -> Snapshot {
        let _ = self.settle();
        let pos = self.pos;
        let mut bufs = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                bufs.push(bytes(st, st.len()));
                bufs.push(bytes(&c[self.par], c[self.par].len()));
            }
            if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                let row = self.kv.row_bytes();
                let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
                for h in 0..2 {
                    bufs.push(seq::gather_rows(kc, h, cap, row, pt, p, 0, pos));
                    bufs.push(seq::gather_rows(vc, h, cap, row, pt, p, 0, pos));
                }
                bufs.push(ik_tail(ik, self.ik_offset(), pos));
                bufs.push(seq::gather_rows(kg, 0, cap / RATIO, ID_BYTES, pt, p / RATIO, 0, pos / RATIO));
            }
        }
        bufs.push(bytes(&self.act.ple[self.par], self.act.ple[self.par].len()));
        // locked while the snapshot lives (within the snapshot cap): restoring it must not page it in from swap
        let bufs = bufs
            .into_iter()
            .map(|b| crate::device::mlock::LockedBytes::new(b, crate::device::mlock::Kind::Snapshot))
            .collect();
        Snapshot { pos, ctx: self.ngram.ctx.clone(), bufs, kv: true, rope: self.rope_at(pos) }
    }

    /// Copy of the recurrent state only (DeltaNet + conv states, PLE conv state, n-gram context), without KV rows: a
    /// light checkpoint (~64 MB for Qwen4 whatever the position). Restoring it ([`Engine::restore_state`]) needs the
    /// KV rows [0, pos) from elsewhere: still in the KV buffers, or from a full snapshot of the same token prefix.
    pub fn snapshot_state(&self) -> Snapshot {
        let _ = self.settle();
        let mut bufs = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                bufs.push(bytes(st, st.len()));
                bufs.push(bytes(&c[self.par], c[self.par].len()));
            }
        }
        bufs.push(bytes(&self.act.ple[self.par], self.act.ple[self.par].len()));
        // the raw indexer keys of the incomplete group (the ring may have overwritten them by the time of a restore)
        let oi = self.ik_offset();
        for s in &self.state {
            if let Some(ik) = &s.ik {
                bufs.push(ik_tail(ik, oi, self.pos));
            }
        }
        let bufs = bufs
            .into_iter()
            .map(|b| crate::device::mlock::LockedBytes::new(b, crate::device::mlock::Kind::Snapshot))
            .collect();
        Snapshot { pos: self.pos, ctx: self.ngram.ctx.clone(), bufs, kv: false, rope: self.rope_at(self.pos) }
    }

    /// Checks that the light checkpoint `cp` has the buffers [`Engine::snapshot_state`] makes for this engine (a file
    /// read back, context/swap.rs, may be corrupt or from another configuration): the recurrent states and the PLE
    /// conv state at their exact sizes, then at most one indexer-key tail per attention layer of at most 3 rows.
    pub(crate) fn check_state(&self, cp: &Snapshot) -> Result<()> {
        let mut want: Vec<usize> = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                want.push(st.len());
                want.push(c[0].len());
            }
        }
        want.push(self.act.ple[0].len());
        let rings = self.state.iter().filter(|s| s.ik.is_some()).count();
        let bad = |what: String| Err(Error(format!("restore_state: the checkpoint does not fit this engine ({what})")));
        if cp.bufs.len() < want.len() || cp.bufs.len() > want.len() + rings {
            return bad(format!("{} buffers, {} to {} expected", cp.bufs.len(), want.len(), want.len() + rings));
        }
        if let Some(i) = (0..want.len()).find(|&i| cp.bufs[i].len() != want[i]) {
            return bad(format!("buffer {i}: {} bytes, {} expected", cp.bufs[i].len(), want[i]));
        }
        if cp.bufs[want.len()..].iter().any(|t| t.len() > (RATIO - 1) * ID_BYTES) {
            return bad("indexer key tail".into());
        }
        Ok(())
    }

    /// Restores the light checkpoint `cp` (from [`Engine::snapshot_state`]): the context becomes its token prefix.
    /// The KV rows [0, cp.pos) are copied from the full snapshot `kv` (whose first cp.pos tokens must be the same),
    /// or with None they must already be in the KV buffers (the caller tracks which tokens the rows hold; rows past
    /// a position are never read before they are written again, as after [`Engine::restore`]).
    pub fn restore_state(&mut self, cp: &Snapshot, kv: Option<&Snapshot>) -> Result<()> {
        if cp.kv {
            return Err(Error("restore_state: not a light checkpoint".into()));
        }
        self.check_state(cp)?;
        if let Some(k) = kv {
            if !k.kv || k.pos < cp.pos {
                return Err(Error(format!(
                    "restore_state: KV source holds {} rows, the checkpoint needs {}",
                    k.pos, cp.pos
                )));
            }
        }
        let _ = self.settle();
        let pos = cp.pos;
        let limit = match (&self.long, &self.tier) {
            (Some(_), Some(t)) => t.lcap,
            _ => self.mapped(self.slot),
        };
        if pos > limit {
            return Err(Error(format!("restore_state: {pos} rows do not fit the sequence's KV region")));
        }
        if kv.is_some() && !self.make_private(self.slot, 0, pos)? {
            return Err(Error("restore_state: no free KV page for a copy".into()));
        }
        let row = self.kv.row_bytes();
        let oi = self.ik_offset();
        let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
        let mut kit = kv.map(|k| k.bufs.iter());
        for st in &self.state {
            if st.st.is_some() {
                if let Some(it) = kit.as_mut() {
                    // the full snapshot's DeltaNet + conv states (not used)
                    it.next();
                    it.next();
                }
            }
            if let (Some(kc), Some(vc), Some(kg), Some(it)) = (&st.kc, &st.vc, &st.kg, kit.as_mut()) {
                for h in 0..2 {
                    seq::scatter_rows(kc, h, cap, row, pt, p, 0, &it.next().unwrap()[..pos * row]);
                    seq::scatter_rows(vc, h, cap, row, pt, p, 0, &it.next().unwrap()[..pos * row]);
                }
                it.next(); // raw indexer keys: from the checkpoint itself (below)
                seq::scatter_rows(
                    kg,
                    0,
                    cap / RATIO,
                    ID_BYTES,
                    pt,
                    p / RATIO,
                    0,
                    &it.next().unwrap()[..pos / RATIO * ID_BYTES],
                );
            }
        }
        self.par = 0;
        let mut it = cp.bufs.iter();
        for st in &self.state {
            if let (Some(b), Some(c)) = (&st.st, &st.conv) {
                put(b, 0, it.next().unwrap());
                put(&c[0], 0, it.next().unwrap());
            }
        }
        put(&self.act.ple[0], 0, it.next().unwrap());
        // (only the attention layers have a ring and a saved tail: do not consume a tail for the other layers)
        for ik in self.state.iter().filter_map(|st| st.ik.as_ref()) {
            if let Some(t) = it.next() {
                put_ik_tail(ik, oi, pos, t);
            }
        }
        self.pos = pos;
        self.ngram.ctx = cp.ctx.clone();
        self.rope = cp.rope.clone();
        self.rope.truncate(pos);
        self.clear_spec();
        self.long_restored(pos);
        Ok(())
    }

    /// Replaces the selected sequence's state with snapshot `s` (its KV region must hold `s.pos` rows:
    /// [`Engine::reserve`]).
    pub fn restore(&mut self, s: &Snapshot) {
        let _ = self.settle();
        assert!(s.pos <= self.mapped(self.slot), "restore: {} rows do not fit the KV region", s.pos);
        assert!(self.make_private(self.slot, 0, s.pos).unwrap_or(false), "restore: no free KV page for a copy");
        let oi = self.ik_offset();
        self.par = 0;
        let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
        let mut it = s.bufs.iter();
        for st in &self.state {
            if let (Some(b), Some(c)) = (&st.st, &st.conv) {
                put(b, 0, it.next().unwrap());
                put(&c[0], 0, it.next().unwrap());
            }
            if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&st.kc, &st.vc, &st.ik, &st.kg) {
                let row = self.kv.row_bytes();
                for h in 0..2 {
                    seq::scatter_rows(kc, h, cap, row, pt, p, 0, it.next().unwrap());
                    seq::scatter_rows(vc, h, cap, row, pt, p, 0, it.next().unwrap());
                }
                put_ik_tail(ik, oi, s.pos, it.next().unwrap());
                seq::scatter_rows(kg, 0, cap / RATIO, ID_BYTES, pt, p / RATIO, 0, it.next().unwrap());
            }
        }
        put(&self.act.ple[0], 0, it.next().unwrap());
        self.pos = s.pos;
        self.ngram.ctx = s.ctx.clone();
        self.rope = s.rope.clone();
        self.rope.truncate(s.pos);
        self.clear_spec();
    }
}

/// Saved decoding state (see [`Engine::snapshot`]).
#[derive(Clone)]
pub struct Snapshot {
    pub pos: usize,
    pub(crate) ctx: Vec<i64>,
    pub(crate) bufs: Vec<crate::device::mlock::LockedBytes>,
    /// holds the KV rows [0, pos) ([`Engine::snapshot`]); false: recurrent state only ([`Engine::snapshot_state`])
    pub(crate) kv: bool,
    /// the images of the sequence's first `pos` tokens (vision)
    pub(crate) rope: ImageSpans,
}

impl Snapshot {
    /// Recurrent state only ([`Engine::snapshot_state`]): no KV rows.
    pub fn is_light(&self) -> bool {
        !self.kv
    }

    /// Host bytes held.
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.len() as u64).sum::<u64>() + (self.ctx.len() * 8) as u64
    }
}

fn zero(b: &Buffer) {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_mut_slice::<u8>() };
    s.fill(0);
}
fn bytes(b: &Buffer, n: usize) -> Vec<u8> {
    bytes_at(b, 0, n)
}
/// The raw indexer keys of the incomplete group at `pos` (rows pos / 4 * 4 .. pos of the ring at byte offset `oi`).
fn ik_tail(ik: &Buffer, oi: usize, pos: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for t in pos / RATIO * RATIO..pos {
        out.extend(bytes_at(ik, oi + (t % crate::qwen4::context::IK_RING) * ID_BYTES, ID_BYTES));
    }
    out
}

/// Writes [`ik_tail`] rows back into the ring.
fn put_ik_tail(ik: &Buffer, oi: usize, pos: usize, tail: &[u8]) {
    for (k, t) in (pos / RATIO * RATIO..pos).enumerate() {
        if let Some(r) = tail.get(k * ID_BYTES..(k + 1) * ID_BYTES) {
            put(ik, oi + (t % crate::qwen4::context::IK_RING) * ID_BYTES, r);
        }
    }
}

fn bytes_at(b: &Buffer, off: usize, n: usize) -> Vec<u8> {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_slice::<u8>() };
    s[off..off + n].to_vec()
}
fn put(b: &Buffer, off: usize, v: &[u8]) {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_mut_slice::<u8>() };
    s[off..off + v.len()].copy_from_slice(v);
}
