//! A generation on top of the engine: the prefill of a prompt, decode cycles with and without the draft, and the end
//! of a cycle.
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use micrinf_engine_common::{Error, Result};

use crate::muse::draft::BLOCK;
use crate::muse::engine::{mark_bytes, room_for_drafts, DraftLength, Engine, Event, Reason, Stats, ADAPTIVE};
use crate::muse::model::{Inject, Want};
use crate::muse::sample::Sampler;

impl Engine {
    /// Runs `ids` through the model in passes; a checkpoint `(at, name)` of `stops` is saved once `ids[..at]` is in (the
    /// passes end there). None: cancelled (what was read stays consumed).
    fn prefill(
        &mut self,
        ids: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Option<Vec<f32>>> {
        let mut cuts: Vec<usize> = stops.iter().map(|s| s.0).filter(|&a| a > 0 && a < ids.len()).collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts.push(ids.len());
        let mut done = 0;
        for end in cuts {
            for n in self.model.passes(end - done) {
                let chunk = &ids[done..done + n];
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let pos0 = self.kv.len;
                // the pictures' rows inside this pass, with its own token numbers
                let here: Vec<Inject> = pictures
                    .iter()
                    .filter_map(|p| {
                        let (a, b) = (p.at.max(done), (p.at + p.count).min(done + n));
                        (a < b).then(|| Inject {
                            rows: p.rows.clone(),
                            at: a - done,
                            src: p.src + a - p.at,
                            count: b - a,
                        })
                    })
                    .collect();
                self.model.set_images(here);
                self.model.forward(&mut self.kv, chunk, Want::Rows(1), None)?;
                if let Some(d) = &mut self.draft {
                    let feats = self.model.features().expect("capture is on with a draft").clone();
                    d.push_context(&mut self.model, &feats, chunk.len(), pos0)?;
                }
                done += chunk.len();
                on_event(Event::Progress(done, ids.len()));
            }
            if end < ids.len() {
                for (_, name) in stops.iter().filter(|s| s.0 == end) {
                    let old = self.marks.remove(name).map(|s| s.1);
                    let m = self.mark(old)?;
                    on_event(Event::Checkpoint(name.clone(), mark_bytes(&m)));
                    self.marks.insert(name, self.kv.len, m);
                }
            }
        }
        Ok(Some(self.row_logits(0)))
    }

    /// The end of a cycle: the draft's context takes the `a + 1` rows kept from `pos`, and the accepted drafts `block[1..=a]` are
    /// emitted. The reason when the generation ends here.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        block: &[u32],
        a: usize,
        pos: usize,
        max_new: usize,
        eos: &[u32],
        sampler: &mut Sampler,
        st: &mut Stats,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Option<Reason>> {
        let t0 = Instant::now();
        let feats = self.model.features().expect("capture").clone();
        let d = self.draft.as_mut().expect("checked");
        d.push_context(&mut self.model, &feats, a + 1, pos)?;
        st.context_s += t0.elapsed().as_secs_f64();
        for (j, &tok) in block[1..=a].iter().enumerate() {
            st.generated += 1;
            sampler.note(tok);
            on_event(Event::Token(tok));
            let stop = eos.contains(&tok);
            // (a loop is looked for token by token on the accepted path, as plain decoding does: what follows is cut)
            let looped = !stop && sampler.looped();
            if stop || looped || st.generated >= max_new {
                // rows kept: the anchor and the drafts before this one; `tok` is the unconsumed last token
                self.kv.len = pos + j + 1;
                return Ok(Some(if stop {
                    Reason::Eos
                } else if looped {
                    Reason::Loop
                } else {
                    Reason::Length
                }));
            }
        }
        Ok(None)
    }

    /// Appends `ids` to the cache (after returning to the snapshot when `from_snap`), prefills them and generates up to
    /// `max_new` tokens, each passed to `on_event`. `drafts`: draft tokens per cycle (0: no draft; [`ADAPTIVE`]: chosen per cycle). After the call the
    /// cache holds the prompt and every generated token but the last.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        from_snap: bool,
        ids: &[u32],
        max_new: usize,
        drafts: usize,
        eos: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        sampler: &mut Sampler,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<(Reason, Stats)> {
        if ids.is_empty() {
            return Err(Error("generate needs at least one token".into()));
        }
        if from_snap {
            let (len, m) = self.marks.take_snap().ok_or_else(|| Error("the snapshot was overwritten".into()))?;
            let r = self.restore(len, &m);
            self.marks.set_snap(len, m);
            r?;
        }
        // (the pass writes the rows from here on: no mark above it is kept)
        self.marks.forget_after(self.kv.len);
        if self.kv.len + ids.len() + max_new > self.kv.capacity {
            return Err(Error(format!(
                "{} tokens do not fit the cache of {}",
                self.kv.len + ids.len() + max_new,
                self.kv.capacity
            )));
        }
        let mut st = Stats { prompt: ids.len(), ..Default::default() };
        let t = Instant::now();
        let Some(first) = self.prefill(ids, stops, pictures, cancel, on_event)? else {
            // (the caller goes on from the rows that were read)
            st.context = self.kv.len;
            return Ok((Reason::Cancelled, st));
        };
        st.prefill_s = t.elapsed().as_secs_f64();
        let old = self.marks.take_snap().map(|s| s.1);
        let m = self.mark(old)?;
        self.marks.set_snap(self.kv.len, m);
        let t = Instant::now();
        let eos: Vec<u32> = if eos.is_empty() { self.model.cfg.eos.clone() } else { eos.to_vec() };
        let mut anchor = sampler.pick(&first);
        let mut reason = Reason::Length;
        let mut length = DraftLength::default();
        'outer: while st.generated < max_new {
            st.generated += 1;
            sampler.note(anchor);
            on_event(Event::Token(anchor));
            if eos.contains(&anchor) {
                reason = Reason::Eos;
                break;
            }
            if sampler.looped() {
                reason = Reason::Loop;
                break;
            }
            if st.generated >= max_new {
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                reason = Reason::Cancelled;
                break;
            }
            let pos = self.kv.len;
            let k = if drafts == ADAPTIVE { length.next() } else { drafts.min(BLOCK - 1) };
            // (the block's rows must fit the cache: near its end a reply goes on in plain steps and ends as Length)
            let k = room_for_drafts(k, self.kv.capacity, pos);
            if k == 0 || self.draft.is_none() {
                self.model.forward(&mut self.kv, &[anchor], Want::Rows(1), None)?;
                if let Some(d) = &mut self.draft {
                    let feats = self.model.features().expect("capture").clone();
                    d.push_context(&mut self.model, &feats, 1, pos)?;
                }
                anchor = sampler.pick(&self.row_logits(0));
                continue;
            }
            let t0 = Instant::now();
            let tree = self.model.trees() && drafts == ADAPTIVE;
            let k = if tree { BLOCK - 1 } else { k };
            let d = self.draft.as_mut().expect("checked");
            let prop = d.propose(&mut self.model, anchor, pos, k)?;
            let mut block = vec![anchor];
            if tree {
                let t = self.grow(anchor, BLOCK.min(self.kv.capacity - pos), sampler)?;
                st.draft_s += t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let (path, next) = self.verify_tree(&t, pos, sampler)?;
                st.verify_s += t0.elapsed().as_secs_f64();
                block.extend(path[1..].iter().map(|&r| t.ids[r]));
                self.model.keep_path(&mut self.kv, pos, &path);
                let a = path.len() - 1;
                st.cycles += 1;
                st.accepted += a;
                if let Some(r) = self.emit(&block, a, pos, max_new, &eos, sampler, &mut st, on_event)? {
                    reason = r;
                    break 'outer;
                }
                anchor = next;
                continue;
            }
            st.draft_s += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            block.extend_from_slice(&prop.tokens[..k]);
            self.model.forward(&mut self.kv, &block, Want::Rows(block.len()), None)?;
            // accepted drafts, and the token after them
            let mut a = 0;
            let next;
            if sampler.greedy() {
                loop {
                    let tok = sampler.pick_after(&self.row_logits(a), &block[1..=a]);
                    if a < k && block[a + 1] == tok {
                        a += 1;
                    } else {
                        next = tok;
                        break;
                    }
                }
            } else {
                loop {
                    let dist = sampler.dist_after(&self.row_logits(a), &block[1..=a]);
                    if a == k {
                        next = sampler.draw(&dist);
                        break;
                    }
                    match sampler.verify(&dist, block[a + 1]) {
                        Ok(()) => a += 1,
                        Err(t) => {
                            next = t;
                            break;
                        }
                    }
                }
            }
            st.verify_s += t0.elapsed().as_secs_f64();
            st.cycles += 1;
            st.accepted += a;
            length.note(a);
            if a < k {
                st.rejected += 1;
                st.runner_up += usize::from(prop.alts[a] == next);
            }
            self.kv.len = pos + a + 1;
            if let Some(r) = self.emit(&block, a, pos, max_new, &eos, sampler, &mut st, on_event)? {
                reason = r;
                break 'outer;
            }
            anchor = next;
        }
        st.decode_s = t.elapsed().as_secs_f64();
        st.context = self.kv.len;
        Ok((reason, st))
    }
}
