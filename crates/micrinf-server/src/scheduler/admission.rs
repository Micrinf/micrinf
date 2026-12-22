//! Admission: which queued job takes which sequence, prefix sharing between sequences, freeing idle sequences, and
//! the saved conversations (persistent prefix cache).
use super::one_job::{finish_job, prepare_job};
use super::turns::{Active, Sched, ADMIT_MARGIN, LONG_PREFILL, PRE};
use super::*;

impl Sched {
    pub(super) fn n(&self) -> usize {
        self.acts.len()
    }

    pub(super) fn select(&mut self, slot: usize) -> anyhow::Result<()> {
        self.backend.select(slot)
    }

    /// Ends a queued job that was cancelled.
    fn skip(&mut self, q: Queued) {
        tracing::info!("req#{} [{}] cancelled while queued", q.job.req_id, q.job.label);
        let _ = q.job.events.send(WorkerEvent::End(End {
            reason: EndReason::Cancelled,
            n_prompt: 0,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            timing: None,
        }));
        self.shared.done.fetch_add(1, Ordering::Relaxed);
    }

    /// Saves the conversations for the next start (`SchedConfig::persist`): idle sequences, most recently used first.
    pub(super) fn persist_all(&mut self) -> String {
        let Some(pc) = self.cfg.persist.clone() else { return "off".into() };
        if let Some(l) = self.backend.pool().and_then(|p| p.long) {
            // not saved (its file goes with the process), and the other sequences cannot be selected beside it
            self.drop_long(l);
        }
        let _ = std::fs::remove_dir_all(&pc.dir);
        if let Err(e) = std::fs::create_dir_all(&pc.dir) {
            return format!("{}: {e}", pc.dir.display());
        }
        let mut order: Vec<usize> =
            (0..self.n()).filter(|&i| self.acts[i].is_none() && self.caches[i].live_len() >= pc.min_tokens).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.used[i]));
        let (mut total, mut index, mut notes) = (0u64, Vec::new(), Vec::new());
        for i in order {
            let ids = self.caches[i].live().unwrap_or_default().to_vec();
            // what it will take (about 13 KB per token with INT8 KV and MTP), against the cap and the free space
            let est = ids.len() as u64 * 13_000;
            if total + est > pc.max_bytes {
                notes.push(format!(
                    "sequence {i} ({} tokens) over the {} GB cap",
                    ids.len(),
                    pc.max_bytes as f64 / 1e9
                ));
                continue;
            }
            if free_bytes(&pc.dir).is_none_or(|f| f < est + pc.min_free) {
                notes.push(format!("sequence {i}: not enough free disk space"));
                break;
            }
            let path = pc.dir.join(format!("seq{i}"));
            match self.select(i).and_then(|_| self.backend.persist(&path)) {
                Ok(Some(bytes)) => {
                    total += bytes;
                    index.push(serde_json::json!({"file": format!("seq{i}"), "model": pc.model, "tokens": ids}));
                    notes.push(format!("sequence {i}: {} tokens, {:.2} GB", ids.len(), bytes as f64 / 1e9));
                }
                Ok(None) => {}
                Err(e) => notes.push(format!("sequence {i}: {e:#}")),
            }
        }
        if index.is_empty() {
            let _ = std::fs::remove_dir_all(&pc.dir);
            return format!("nothing saved {notes:?}");
        }
        let n = index.len();
        if let Err(e) = std::fs::write(pc.dir.join("index.json"), serde_json::Value::Array(index).to_string()) {
            return format!("index: {e}");
        }
        format!("{n} conversations saved to {} ({:.2} GB): {}", pc.dir.display(), total as f64 / 1e9, notes.join("; "))
    }

    /// Loads the conversations saved by `persist_all` (at start; the files are deleted afterwards).
    pub(super) fn load_persisted(&mut self) {
        let Some(pc) = self.cfg.persist.clone() else { return };
        let Ok(text) = std::fs::read_to_string(pc.dir.join("index.json")) else { return };
        let entries: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap_or_default();
        let mut loaded = 0;
        for (i, en) in entries.iter().take(self.n()).enumerate() {
            let (Some(file), Some(tokens)) = (en["file"].as_str(), en["tokens"].as_array()) else { continue };
            // computed by another model (or saved before the model was named): its KV does not fit this one; or with
            // another setting of the backend (Backend::arithmetic)
            if !pc.model.is_empty() && en["model"].as_str() != Some(pc.model.as_str()) {
                tracing::info!("sequence {i}: saved conversation is from another model or setting: not restored");
                continue;
            }
            let ids: Vec<u32> = tokens.iter().filter_map(|t| t.as_u64().map(|t| t as u32)).collect();
            let t = Instant::now();
            match self.select(i).and_then(|_| self.backend.load_persisted(&pc.dir.join(file))) {
                Ok(Some(pos)) if pos == ids.len() => {
                    self.caches[i].adopt(&ids);
                    self.tick += 1;
                    self.used[i] = self.tick;
                    loaded += 1;
                    tracing::info!(
                        "sequence {i}: conversation of {pos} tokens restored from disk in {:.2} s",
                        t.elapsed().as_secs_f64()
                    );
                }
                Ok(other) => {
                    tracing::warn!("sequence {i}: saved conversation not restored ({other:?} of {} tokens)", ids.len());
                    let _ = self.select(i).and_then(|_| self.backend.release());
                    self.caches[i].did_reset();
                }
                Err(e) => {
                    tracing::warn!("sequence {i}: saved conversation not restored: {e:#}");
                    let _ = self.select(i).and_then(|_| self.backend.release());
                    self.caches[i].did_reset();
                }
            }
        }
        let _ = std::fs::remove_dir_all(&pc.dir);
        if loaded > 0 {
            tracing::info!("persistent prefix cache: {loaded} conversations restored");
        }
    }

    /// Frees the KV of an idle sequence other than `keep` (least recently used first). The sequence's live state is
    /// lost (its checkpoints and slots stay). Returns whether one was freed.
    pub(super) fn evict_idle(&mut self, keep: usize) -> bool {
        let pool = self.backend.pool();
        let holds = |i: usize| match &pool {
            Some(p) => p.seqs.get(i).is_some_and(|s| s.0 > 0),
            // unknown occupancy: only sequences holding a conversation (a no-op release must not count)
            None => self.caches[i].live_len() > 0,
        };
        let mut cands: Vec<usize> =
            (0..self.n()).filter(|&i| i != keep && self.acts[i].is_none() && holds(i)).collect();
        cands.sort_by_key(|&i| self.used[i]);
        let Some(&j) = cands.first() else { return false };
        // SSD-tiered KV (track E) keeps the conversation; otherwise its KV is dropped
        match self.select(j).and_then(|_| self.backend.swap_out()) {
            Ok(true) => {
                tracing::info!("sequence {j}: KV swapped out (pool short)");
                return true;
            }
            Ok(false) => {}
            Err(e) => tracing::warn!("sequence {j}: swap out failed: {e:#}"),
        }
        let r = self.select(j).and_then(|_| self.backend.release());
        match r {
            Ok(()) => {
                self.caches[j].did_reset();
                tracing::info!("sequence {j}: KV released (pool short)");
            }
            Err(e) => {
                tracing::error!("sequence {j}: release failed: {e:#}");
                self.caches[j].invalidate();
            }
        }
        true
    }

    /// The free sequence for `ids`: most prompt tokens reused (its own cache, or a prefix another sequence holds:
    /// copied, see `borrow_prefix`), then a warm sequence before a cold one (`PoolStatus::cold`), then one whose
    /// conversation is not displaced (empty, or continued by `ids`), then the least recently used.
    ///
    /// Warm before kept, on purpose: with a backend that makes a sequence at its first use, requests one after another
    /// stay on the sequences that exist and wake none (about 0.26 GB each for Muse Glimmer). The price: a new
    /// conversation can displace the cached conversation of an idle warm sequence (A, then B, then A again reads A's
    /// prompt again, apart from what checkpoints and slots keep), where an empty cold sequence would have kept it.
    /// Without cold sequences (Qwen4, CUDA) the order is the one before.
    fn place(&self, ids: &[u32]) -> Option<usize> {
        let shared: Vec<usize> = (0..self.n()).map(|j| self.shared_from(j, ids).map_or(0, |c| c.1.len())).collect();
        // a cold sequence (no buffers of its own yet: the backend makes them at its first use) only when no warm one is
        // idle: one request at a time stays on the sequences that exist
        let cold = self.backend.pool().map(|p| p.cold).unwrap_or_default();
        (0..self.n()).filter(|&i| self.acts[i].is_none()).max_by_key(|&i| {
            let own = self.caches[i].reusable(ids);
            let other = (0..self.n()).filter(|&j| j != i).map(|j| shared[j]).max().unwrap_or(0);
            let live = self.caches[i].live_len();
            let keeps = live == 0 || own == live;
            let warm = !cold.get(i).copied().unwrap_or(false);
            (own.max(other), warm, keeps, std::cmp::Reverse(self.used[i]), std::cmp::Reverse(i))
        })
    }

    /// A checkpoint of sequence `j` whose KV rows it holds now and keeps until the copy: below its running job's
    /// reused prefix when it is busy (the job's prefill overwrites the rows past it).
    fn shared_from(&self, j: usize, ids: &[u32]) -> Option<(String, Vec<u32>)> {
        if self.long == Some(j) {
            // a beyond-RAM sequence's pool pages are its page cache, not its rows
            return None;
        }
        match &self.acts[j] {
            // rows [0, reused + prefilled) of the running job's prompt are written and stay
            Some(a) => {
                let job = &a.p.job.ids;
                let written = if a.p.generated.is_empty() { a.p.plan.reused + a.prefilled } else { job.len() };
                self.caches[j].checkpoint_where(ids, |cp| cp.len() <= written && job.starts_with(cp))
            }
            None => self.caches[j].shared_checkpoint(ids),
        }
    }

    /// `ids` shares a long prefix with a running job that is still prefilling it: better to wait for that job's
    /// checkpoint (the next admission copies the prefix) than to prefill the same tokens twice at once (agents'
    /// subagents: one ~20K system prompt + tools).
    fn waits_for_prefix(&self, ids: &[u32]) -> bool {
        self.acts.iter().flatten().any(|a| {
            let job = &a.p.job.ids;
            let shared = ids.iter().zip(job.iter()).take_while(|(x, y)| x == y).count();
            let written = a.p.plan.reused + a.prefilled;
            a.p.generated.is_empty() && shared >= LONG_PREFILL && written + LONG_PREFILL / 2 < shared
        })
    }

    /// `ids` continues the conversation of a running job (its prompt is a proper prefix of `ids`).
    fn continues_running(&self, ids: &[u32]) -> bool {
        self.acts.iter().flatten().any(|a| {
            let p = &a.p.job.ids;
            p.len() >= 64 && ids.len() > p.len() && ids[..p.len()] == p[..]
        })
    }

    /// The queued job to admit next: best priority first, FIFO within one; a job that continues a running job's
    /// conversation (its prompt starts with that job's whole prompt: the next turn, e.g. after a stop) waits for that
    /// sequence, and one that shares a long prefix still being prefilled waits for its checkpoint.
    fn next_queued(&self) -> Option<usize> {
        let mut order: Vec<usize> = (0..self.queue.len()).collect();
        order.sort_by_key(|&i| (self.queue[i].job.priority, self.queue[i].seq));
        order.into_iter().find(|&i| {
            let ids = &self.queue[i].job.ids;
            !self.continues_running(ids) && !self.waits_for_prefix(ids)
        })
    }

    /// The job will not fit the KV pool (prompt + max_new tokens: the backend's measure) and the backend serves it
    /// beyond RAM (`PoolStatus::long_max`): it runs alone.
    fn is_long(&self, job: &Job) -> bool {
        self.long_max > 0
            && self.capacity > 0
            && job.images.is_empty()
            && job.ids.len() + job.max_new as usize > self.capacity
    }

    /// The next job to admit is beyond RAM and waits for the running jobs to end.
    pub(super) fn long_waits(&self) -> bool {
        self.long_max > 0
            && self.acts.iter().any(|a| a.is_some())
            && self.next_queued().is_some_and(|i| self.is_long(&self.queue[i].job))
    }

    /// Ends the idle conversation beyond RAM on sequence `l` (its SSD file is deleted; its next turn reads it again):
    /// another conversation needs the KV pool, or the sequences.
    fn drop_long(&mut self, l: usize) {
        match self.select(l).and_then(|_| self.backend.release()) {
            Ok(()) => {
                tracing::info!(
                    "sequence {l}: conversation beyond RAM released (another conversation needs the memory)"
                );
                self.caches[l].did_reset();
            }
            Err(e) => {
                tracing::error!("sequence {l}: release of the conversation beyond RAM failed: {e:#}");
                self.caches[l].invalidate();
            }
        }
        self.long = None;
    }

    /// Starts queued jobs on free sequences while the KV pool has room (best priority first, FIFO within one).
    pub(super) fn admit(&mut self) {
        loop {
            let cancelled: Vec<usize> =
                (0..self.queue.len()).filter(|&i| self.queue[i].cancelled.load(Ordering::Relaxed)).collect();
            for i in cancelled.into_iter().rev() {
                let q = self.queue.remove(i);
                self.shared.queued.fetch_sub(1, Ordering::Relaxed);
                self.skip(q);
            }
            if self.queue.is_empty() {
                return;
            }
            if let Some(p) = self.backend.pool().filter(|_| self.long_max > 0) {
                (self.long, self.capacity) = (p.long, p.capacity);
            }
            if self.long.is_some_and(|l| self.acts[l].is_some()) {
                // a job beyond RAM runs alone: nothing else starts until it ends
                return;
            }
            let Some(qi) = self.next_queued() else { return };
            let long_job = self.is_long(&self.queue[qi].job);
            if long_job && self.acts.iter().any(|a| a.is_some()) {
                // it runs alone: it waits for the running jobs to end (and the jobs queued after it wait behind it)
                return;
            }
            let Some(slot) = self.place(&self.queue[qi].job.ids) else { return };
            if let Some(l) = self.long.filter(|&l| l != slot) {
                // an idle conversation beyond RAM holds the whole pool, and no other sequence can run beside it
                self.drop_long(l);
            }
            if long_job {
                // the pool becomes its page cache: every other sequence gives its KV up (swapped out or released)
                for _ in 0..self.n() {
                    if !self.evict_idle(slot) {
                        break;
                    }
                }
            }
            if let Err(e) = self.select(slot) {
                tracing::error!("sequence {slot}: select failed: {e:#}");
                return;
            }
            // a prefix another sequence holds is mapped first (paged KV: its pages are shared, not copied), so the
            // reservation below only needs the rows that are new
            let (ids, req_id) = (self.queue[qi].job.ids.clone(), self.queue[qi].job.req_id);
            self.borrow_prefix(slot, &ids, req_id);
            if self.select(slot).is_err() {
                return;
            }
            let mut need = self.queue[qi].job.ids.len().max(self.caches[slot].live_len()) + ADMIT_MARGIN;
            if let Some(p) = self.backend.pool().filter(|p| p.capacity > 0) {
                need = need.min(p.capacity);
            }
            let fits = loop {
                match self.backend.reserve(need) {
                    Ok(true) => break true,
                    Ok(false) => {
                        if !self.evict_idle(slot) {
                            break false;
                        }
                        if self.select(slot).is_err() {
                            break false;
                        }
                    }
                    Err(e) => {
                        tracing::error!("sequence {slot}: reserve failed: {e:#}");
                        break false;
                    }
                }
            };
            if !fits {
                if self.acts.iter().all(|a| a.is_none()) {
                    // nothing will free memory: the prompt does not fit the pool at all; let the backend refuse it
                    tracing::warn!("req#{}: {need} KV rows do not fit the pool", self.queue[qi].job.req_id);
                } else {
                    return;
                }
            }
            let q = self.queue.remove(qi);
            self.shared.queued.fetch_sub(1, Ordering::Relaxed);
            self.start(slot, q);
        }
    }

    /// A prefix of `ids` that another sequence holds (a checkpoint of its conversation over its KV rows, e.g. the
    /// system prompt and tools shared by an agent's subagents) and that reuses more than the sequence's own cache:
    /// the checkpoint is restored on `slot` over the other sequence's KV pages (shared, refcounted; the partial last
    /// page is copied when written).
    fn borrow_prefix(&mut self, slot: usize, ids: &[u32], req_id: u64) {
        const MIN_GAIN: usize = 64;
        let local = self.caches[slot].reusable(ids);
        let best = (0..self.n())
            .filter(|&j| j != slot)
            .filter_map(|j| self.shared_from(j, ids).map(|(name, cp)| (j, name, cp)))
            .max_by_key(|c| c.2.len());
        let Some((j, name, cp)) = best.filter(|c| c.2.len() >= local + MIN_GAIN) else { return };
        let marked = self.caches[j].is_marked(&name);
        if marked && !self.keep_displaced(slot, req_id) {
            return;
        }
        let r = self
            .select(slot)
            .and_then(|_| self.backend.load_checkpoint(&name, crate::scheduler::backend::KvSource::Seq(j)));
        match r {
            Ok(()) => {
                tracing::info!(
                    "req#{req_id} sequence {slot}: {} prompt tokens from sequence {j} (checkpoint {name}, KV pages shared)",
                    cp.len()
                );
                self.caches[slot].adopt(&cp);
                if marked {
                    self.caches[slot].note_marked(&cp);
                }
            }
            Err(e) => {
                tracing::warn!("req#{req_id} sequence {slot}: prefix copy from sequence {j} failed: {e:#}");
                self.caches[slot].invalidate();
            }
        }
    }

    /// A prefix is about to be put over the conversation sequence `slot` holds: keep that as a slot first (the plan of a
    /// request does the same when it switches). Only for a prefix at a client's mark: other prefix copies are served as
    /// before. False when the backend failed (the copy is not made then).
    fn keep_displaced(&mut self, slot: usize, req_id: u64) -> bool {
        let ops = self.caches[slot].keep_live(&[]);
        for op in ops {
            let r = self.select(slot).and_then(|_| match &op {
                Op::Save(n) => self.backend.save(n),
                Op::Drop(n) => self.backend.drop_slot(n),
                _ => Ok(()),
            });
            if let Err(e) = r {
                tracing::warn!(
                    "req#{req_id} sequence {slot}: keeping the conversation before the prefix copy failed: {e:#}"
                );
                if let Op::Save(n) = &op {
                    self.caches[slot].forget_slot(n);
                }
                return false;
            }
        }
        true
    }

    pub(super) fn start(&mut self, slot: usize, q: Queued) {
        self.borrow_prefix(slot, &q.job.ids, q.job.req_id);
        let Queued { mut job, seq, cancelled, answer } = q;
        let (events, req_id) = (job.events.clone(), job.req_id);
        let priority = job.priority;
        let mask = job.mask.take();
        let masked = mask.is_some();
        if masked {
            // the mask belongs to the first generation: no continuation after a thinking budget
            job.think = None;
        }
        let decoding = self.decoding_beside(slot);
        let (alone, interleave) = (self.cfg.alone_rows, self.cfg.interleave_rows);
        let backend = self.backend.as_mut();
        let cache = &mut self.caches[slot];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let rows = |left| if decoding && left > LONG_PREFILL { interleave } else { alone };
            let mut p = prepare_job(backend, cache, job, rows);
            if !masked {
                p.answer = answer;
            }
            let r = mask
                .map_or(Ok(()), |m| backend.set_mask(m))
                .and_then(|()| super::one_job::set_images(backend, &p.job))
                .and_then(|()| backend.start(p.plan.from, p.remainder(), p.job.max_new, &p.job.sampling));
            (p, r)
        }));
        self.tick += 1;
        self.used[slot] = self.tick;
        match r {
            Ok((p, Ok(()))) => {
                // it runs first anyway (`fresh`); afterwards it competes with the other prefilling jobs from their
                // smallest time (no credit for the time it did not exist)
                let vtime = self.class_min(PRE).unwrap_or(0.0);
                self.shared.running.fetch_add(1, Ordering::Relaxed);
                self.acts[slot] = Some(Active {
                    p,
                    seq,
                    cancelled,
                    priority,
                    vtime,
                    fresh: true,
                    blocked: false,
                    prefilled: 0,
                    busy_s: 0.0,
                    waited_s: 0.0,
                    masked,
                    merged: 0,
                });
            }
            Ok((p, Err(e))) => {
                finish_job(self.backend.as_mut(), &mut self.caches[slot], p, Err(e), "");
                self.shared.done.fetch_add(1, Ordering::Relaxed);
            }
            Err(p) => {
                let msg =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                let msg = format!("model worker panicked: {}", msg.unwrap_or_default());
                tracing::error!("req#{req_id} {msg}");
                recover(self.backend.as_mut(), &mut self.caches[slot]);
                let _ = events.send(WorkerEvent::Error(msg));
                self.shared.done.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
