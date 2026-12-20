//! The engine thread: its command loop, context resizes, the memory-lock retry and the GPU keep-warm.

use super::*;

pub(super) fn worker(mut e: Engine, mut m: Option<Mtp>, d: Option<Dfl>, rx: Receiver<Cmd>, cancel: Arc<AtomicBool>) {
    let mut slots: HashMap<String, Snap> = HashMap::new();
    // light checkpoints (recurrent state only; the MTP head has none)
    let mut cps: HashMap<String, Snapshot> = HashMap::new();
    let mut sq = Seqs::new(e.seqs());
    sq.dflash = d;
    let mut rng = Rng::new(0x5eed);
    let mut warm = KeepWarm::new();
    let mut pin = PinRetry::new();
    let idle = std::time::Duration::from_secs(crate::device::mlock::idle_minutes() * 60);
    let mut last_work = Instant::now();
    // a panic (a bug, or a failed allocation reported as one) fails this command, not the engine thread
    fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
        })
    }
    loop {
        // A paused worker blocks on its command channel. Neither keep-warm
        // nor a pending pin retry should wake it. Pool queries are read-only.
        let mut wait = match (warm.wait(), pin.wait(warm.until)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if crate::device::mlock::paused() {
            wait = None;
        } else if !idle.is_zero()
            && crate::device::mlock::mode() != crate::device::mlock::Mode::Off
            && sq.tasks.iter().all(Option::is_none)
        {
            let left = idle.saturating_sub(last_work.elapsed());
            if left.is_zero() {
                warm.until = None;
                e.drop_read_ahead();
                crate::device::mlock::pause();
                continue;
            }
            wait = Some(wait.map_or(left, |d| d.min(left)));
        }
        let cmd = match wait {
            Some(left) => match rx.recv_timeout(left) {
                Ok(c) => c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if warm.wait() == Some(std::time::Duration::ZERO) {
                        warm.beat(&e.gpu);
                    }
                    if pin.wait(warm.until) == Some(std::time::Duration::ZERO) {
                        pin.retry();
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };
        let work = !matches!(cmd, Cmd::Pool(_));
        if work && crate::device::mlock::paused() {
            crate::device::mlock::resume();
            pin = PinRetry::new();
        }
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, mask, checkpoints, images, events } => {
                warm.active();
                cancel.store(false, Ordering::SeqCst);
                let slot = e.selected();
                let r = guard(|| {
                    start_task(
                        &mut e,
                        &mut m,
                        &mut sq,
                        &mut rng,
                        from,
                        ids,
                        max_new,
                        sampling,
                        mask,
                        checkpoints,
                        images,
                    )?;
                    let cancelled = || cancel.swap(false, Ordering::SeqCst);
                    match run_task(&mut e, &mut m, &mut sq, &mut cps, slot, &Quota::default(), &events, &cancelled)? {
                        RunOut::Done(end) => Ok(end),
                        RunOut::Blocked { need } => {
                            sq.tasks[slot] = None;
                            Err(Error(format!("context full: the KV pool has no room for {need} tokens")))
                        }
                        RunOut::Yield => Err(Error("generation yielded without a quota".into())),
                    }
                });
                if r.is_err() {
                    sq.tasks[slot] = None;
                }
                e.mask_set(None);
                let _ = events.send(Ev::Done(r));
                warm.active();
            }
            Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, images, reply } => {
                warm.active();
                let r = guard(|| {
                    start_task(
                        &mut e,
                        &mut m,
                        &mut sq,
                        &mut rng,
                        from,
                        ids,
                        max_new,
                        sampling,
                        mask,
                        checkpoints,
                        images,
                    )
                });
                let _ = reply.send(r);
            }
            Cmd::PrefillSoon { before, ids, rows } => e.prefill_soon(&before, &ids, rows),
            Cmd::Run { seq, quota, events } => {
                warm.active();
                let r = guard(|| run_task(&mut e, &mut m, &mut sq, &mut cps, seq, &quota, &events, &|| false));
                if r.is_err() && seq < sq.tasks.len() {
                    sq.tasks[seq] = None;
                    e.mask_set(None);
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { seqs, events } => {
                warm.active();
                let r = guard(|| merged_unit(&mut e, &mut m, &mut sq, &seqs, &events));
                if r.is_err() {
                    for &q in &seqs {
                        if q < sq.tasks.len() {
                            sq.tasks[q] = None;
                        }
                    }
                }
                let _ = events.send(Ev::Merged(r));
            }
            Cmd::Select(seq, tx) => {
                let _ = tx.send(guard(|| select(&mut e, &mut m, &mut sq, seq)));
            }
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(guard(|| reserve(&mut e, &mut m, tokens)));
            }
            Cmd::Release(tx) => {
                let slot = e.selected();
                if e.long().is_some() {
                    // the beyond-RAM conversation ends (file deleted); with several sequences its pool pages are free
                    long_off(&mut e, &mut m, &mut sq);
                }
                e.release();
                sync_mtp(&e, &mut m);
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
                sq.snaps[slot] = None;
                sq.tasks[slot] = None;
                sq.draft_clear(slot);
                let _ = tx.send(Ok(()));
            }
            Cmd::SwapOut(tx) => {
                let r = guard(|| {
                    let t = std::time::Instant::now();
                    let ok = e.swap_out()?;
                    sync_mtp(&e, &mut m);
                    if ok {
                        eprintln!(
                            "sequence {}: KV swapped out ({:.0} MB on the SSD in total) in {:.0} ms",
                            e.selected(),
                            e.swapped_bytes() as f64 / 1e6,
                            t.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Ok(ok)
                });
                let _ = tx.send(r);
            }
            Cmd::Persist(path, tx) => {
                if e.long().is_some() {
                    let _ = tx.send(Ok(None)); // a long sequence is not persisted (its file goes with the process)
                    continue;
                }
                let r = guard(|| {
                    let n = e.persist(&path)?;
                    if n.is_some() {
                        let off = m.as_ref().map_or(0, |m| m.cache.offset);
                        std::fs::write(path.with_extension("mtp"), off.to_le_bytes())
                            .map_err(|er| Error(format!("persist: {er}")))?;
                    }
                    Ok(n)
                });
                let _ = tx.send(r);
            }
            Cmd::LoadPersisted(path, tx) => {
                let slot = e.selected();
                sq.draft_clear(slot);
                let r = guard(|| {
                    let p = e.load_persisted(&path)?;
                    sync_mtp(&e, &mut m);
                    sq.snaps[slot] = None;
                    sq.tasks[slot] = None;
                    if let (Some(pos), Some(m)) = (p, m.as_mut()) {
                        let off = std::fs::read(path.with_extension("mtp"))
                            .ok()
                            .and_then(|b| b.get(..8).map(|x| usize::from_le_bytes(x.try_into().unwrap())))
                            .unwrap_or(0);
                        m.cache.offset = off.min(pos);
                    }
                    Ok(p)
                });
                let _ = tx.send(r);
            }
            Cmd::Pool(tx) => {
                let _ = tx.send(e.pool());
            }
            Cmd::Save(n, tx) => {
                if e.long().is_some() {
                    // a long sequence's rows are on the SSD and not copied into a slot: the slot stays empty, so a
                    // later Load of it fails and the server re-prefills that conversation
                    slots.remove(&n);
                    let _ = tx.send(Ok(()));
                    continue;
                }
                // (a conversation swapped out comes back first: the slot copies its rows)
                let pos = e.pos;
                let here = !e.swapped(e.selected()) || reserve(&mut e, &mut m, pos + 1).unwrap_or(false);
                let _ = tx.send(if here {
                    slots.insert(n, snapshot(&e, &m));
                    Ok(())
                } else {
                    Err(Error("KV pool full: the swapped-out conversation does not fit".into()))
                });
            }
            Cmd::Load(n, tx) => {
                if e.long().is_some() {
                    long_off(&mut e, &mut m, &mut sq);
                }
                sq.draft_clear(e.selected());
                let r = match slots.get(&n) {
                    Some(s) => match reserve(&mut e, &mut m, s.e.pos + 1) {
                        Ok(true) => {
                            restore(&mut e, &mut m, s);
                            Ok(())
                        }
                        Ok(false) => Err(Error("KV pool full: the slot does not fit".into())),
                        Err(err) => Err(err),
                    },
                    None => Err(Error("no such slot".into())),
                };
                let _ = tx.send(r);
            }
            Cmd::Drop(n, tx) => {
                slots.remove(&n);
                cps.remove(&n);
                let _ = tx.send(Ok(()));
            }
            Cmd::LoadCheckpoint(n, kv, tx) => {
                let slot = e.selected();
                if kv != KvSource::Live {
                    // (the live rows are this conversation's: the draft's ring stays valid up to its position)
                    sq.draft_clear(slot);
                }
                if e.long().is_some() && kv != KvSource::Live {
                    long_off(&mut e, &mut m, &mut sq);
                }
                let r = match cps.get(&n) {
                    None => Err(Error(format!("no such checkpoint {n}"))),
                    Some(cp) => {
                        let src = match &kv {
                            KvSource::Live => Ok(None),
                            KvSource::Slot(s) => {
                                slots.get(s).map(Some).ok_or_else(|| Error(format!("no such slot {s}")))
                            }
                            KvSource::Snap => match sq.snaps[slot].as_ref() {
                                // a light snap's rows are the region's
                                Some(sn) if sn.e.is_light() => Ok(None),
                                Some(sn) => Ok(Some(sn)),
                                None => Err(Error("no snapshot".into())),
                            },
                            KvSource::Seq(_) => Ok(None),
                        };
                        // a prefix of another sequence: its pages are shared first (refcounted, no copy), so the
                        // reserve below only maps what is new
                        let shared = match kv {
                            KvSource::Seq(from) => {
                                let t = Instant::now();
                                let r = e.copy_prefix(from, cp.pos);
                                if r.is_ok() {
                                    if let Some(m) = m.as_mut() {
                                        // the source's MTP rows below the checkpoint came along
                                        let src_off = if from == slot { m.cache.offset } else { sq.mtp_off[from] };
                                        m.cache.offset = src_off.min(cp.pos);
                                    }
                                    eprintln!(
                                        "checkpoint {n}: {} KV rows shared with sequence {from} in {:.2} ms",
                                        cp.pos,
                                        1e3 * t.elapsed().as_secs_f64()
                                    );
                                }
                                r
                            }
                            _ => Ok(()),
                        };
                        let is_seq = matches!(kv, KvSource::Seq(_));
                        src.and_then(|src| shared.map(|_| src)).and_then(|src| {
                            if is_seq {
                                // the shared pages hold the rows: restore first, so that the reserve's
                                // copy-on-write sees the new position (only the partial last page is copied)
                                restore_checkpoint(&mut e, &mut m, cp, src)?;
                                return match reserve(&mut e, &mut m, cp.pos + 1)? {
                                    true => Ok(()),
                                    false => Err(Error("KV pool full: the checkpoint does not fit".into())),
                                };
                            }
                            match reserve(&mut e, &mut m, cp.pos + 1)? {
                                true => restore_checkpoint(&mut e, &mut m, cp, src),
                                false => Err(Error("KV pool full: the checkpoint does not fit".into())),
                            }
                        })
                    }
                };
                let _ = tx.send(r);
            }
            Cmd::Reset(tx) => {
                let slot = e.selected();
                if e.long().is_some() {
                    long_off(&mut e, &mut m, &mut sq);
                }
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
                sq.snaps[slot] = None;
                sq.draft_clear(slot);
                let _ = tx.send(Ok(()));
            }
            Cmd::Resize(cap, tx) => {
                let r = resize(&mut e, &mut m, cap).map(|(capacity, seconds)| {
                    let mut dropped: Vec<String> =
                        slots.iter().filter(|s| s.1.e.pos > capacity).map(|s| s.0.clone()).collect();
                    dropped.extend(cps.iter().filter(|c| c.1.pos > capacity).map(|c| c.0.clone()));
                    for n in &dropped {
                        slots.remove(n);
                        cps.remove(n);
                    }
                    for s in sq.snaps.iter_mut() {
                        if s.as_ref().is_some_and(|s| s.e.pos > capacity) {
                            *s = None;
                        }
                    }
                    dropped.sort();
                    Resized { capacity, kept: e.pos, dropped, seconds }
                });
                if let Ok(r) = &r {
                    eprintln!(
                        "context resized to {} tokens in {:.2} s, {} live tokens kept{}",
                        r.capacity,
                        r.seconds,
                        r.kept,
                        if r.dropped.is_empty() { String::new() } else { format!(", dropped {:?}", r.dropped) }
                    );
                }
                let _ = tx.send(r);
            }
        }
        if work {
            last_work = Instant::now();
            pin.gpu_used();
        }
    }
    if crate::device::mlock::paused() {
        crate::device::mlock::clear_pause();
    }
}

/// [`Engine::resize`] and the MTP head + cache; on an error both stay at the old capacity. Returns the new capacity
/// and the seconds taken.
pub(super) fn resize(e: &mut Engine, m: &mut Option<Mtp>, cap: usize) -> Result<(usize, f64)> {
    let t0 = Instant::now();
    let old = e.capacity;
    let cap = e.resize(cap)?;
    if let Some(mt) = m.as_mut() {
        // the MTP cache rows past live are drafts of rejected positions (the next generation trims them too)
        mt.cache.offset = mt.cache.offset.min(e.pos);
        // several sequences: the rows of every used page (the engine packed them below the new capacity)
        let keep = if e.seqs() > 1 { e.pool_end() } else { mt.cache.offset };
        let r = mt.head.set_capacity(&mt.gpu, cap).and_then(|_| mt.cache.resize_keep(&mt.gpu, cap, keep));
        if let Err(err) = r {
            let back = mt.head.set_capacity(&mt.gpu, old).and_then(|_| mt.cache.resize(&mt.gpu, old));
            if let Err(e2) = back.and_then(|_| e.resize(old).map(|_| ())) {
                panic!("context resize to {cap} failed ({err}) and could not be undone ({e2})");
            }
            return Err(err);
        }
        mt.gpu.sync_residency();
        e.attach_mtp_kv(&mt.cache.kc, &mt.cache.vc);
    }
    sync_mtp(e, m);
    Ok((cap, t0.elapsed().as_secs_f64()))
}

/// Locks the memory still pending in crate::device::mlock once the GPU has been idle long enough for Metal to have unwired the
/// residency set (while it holds it wired, the kernel's wiring limit refuses every lock): `idle` after the last GPU
/// work (after the keep-warm window; 45 s; Metal unwires after ~10-30 s), then
/// every [`PinRetry::EVERY`] while something is pending. Also [`PinRetry::EARLY`] after the load, between commands
/// whatever the keep-warm: right after a restart the lock at load can find no room (seen: 0 of 22.9 GB of GPU buffers
/// locked, the system's wiring just at the limit), and a chat that keeps the GPU warm would put the idle retry off for
/// the whole session.
pub(super) struct PinRetry {
    /// last GPU work (load, generation)
    pub(super) last: Instant,
    pub(super) next: Option<Instant>,
    pub(super) idle: std::time::Duration,
    /// the load, and the early attempts made so far
    pub(super) start: Instant,
    pub(super) early: usize,
}

impl PinRetry {
    pub(super) const EVERY: std::time::Duration = std::time::Duration::from_secs(120);
    /// seconds after the load of the early attempts
    pub(super) const EARLY: [u64; 4] = [5, 15, 30, 60];

    pub(super) fn new() -> PinRetry {
        let now = Instant::now();
        let mut p = PinRetry { last: now, next: None, idle: std::time::Duration::from_secs(45), start: now, early: 0 };
        p.gpu_used();
        p
    }

    /// The next early attempt, while something is pending.
    pub(super) fn early_at(&self) -> Option<Instant> {
        self.next?;
        Self::EARLY.get(self.early).map(|&s| self.start + std::time::Duration::from_secs(s))
    }

    pub(super) fn gpu_used(&mut self) {
        self.last = Instant::now();
        self.next = (crate::device::mlock::mode() != crate::device::mlock::Mode::Off
            && crate::device::mlock::pending() > 0)
            .then(|| self.last + self.idle);
    }

    /// Time until the next attempt (None: nothing pending); `warm_until`: keep-warm keeps the GPU busy until then.
    pub(super) fn wait(&self, warm_until: Option<Instant>) -> Option<std::time::Duration> {
        let mut t = self.next?;
        if let Some(u) = warm_until {
            t = t.max(u + self.idle);
        }
        if let Some(e) = self.early_at() {
            t = t.min(e);
        }
        Some(t.saturating_duration_since(Instant::now()))
    }

    pub(super) fn retry(&mut self) {
        while self.early_at().is_some_and(|t| t <= Instant::now()) {
            self.early += 1;
        }
        let new = crate::device::mlock::lock_pending();
        if new > 0 {
            eprintln!("{}", crate::device::mlock::describe());
        }
        self.next = (crate::device::mlock::pending() > 0).then(|| Instant::now() + Self::EVERY);
    }
}

/// Keep-warm while a conversation is active: after a few seconds without command buffers, macOS takes the GPU
/// mappings of the residency set down, and the next command buffer waits until all ~23 GB are mapped again (measured
/// with a 4 GB set: ~30 ms of start delay after >= 3 s idle, none after 2 s; for the engine ~0.1-0.3 s per request).
/// A one-thread dispatch every [`KeepWarm::INTERVAL`] keeps them up for 300 s after each
/// generation. Cost: one tiny GPU wake-up per second during that window. Off while a part of the experts is to stay
/// unlocked (crate::device::mlock::expert_share): every beat makes Metal hold all buffers wired, so nothing could leave memory.
pub(super) struct KeepWarm {
    window: std::time::Duration,
    until: Option<Instant>,
    next: Instant,
    k: Option<(crate::device::gpu::Pipeline, crate::device::gpu::Buffer)>,
    failed: bool,
}

impl KeepWarm {
    const INTERVAL: std::time::Duration = std::time::Duration::from_millis(1000);

    pub(super) fn new() -> KeepWarm {
        KeepWarm {
            window: std::time::Duration::from_secs(300),
            until: None,
            next: Instant::now(),
            k: None,
            failed: false,
        }
    }

    /// A generation ran: keep warm for the window from now.
    pub(super) fn active(&mut self) {
        if !self.window.is_zero() && !self.failed {
            let now = Instant::now();
            self.until = Some(now + self.window);
            self.next = now + Self::INTERVAL;
        }
    }

    /// Time until the next beat, or None when not keeping warm.
    pub(super) fn wait(&mut self) -> Option<std::time::Duration> {
        let now = Instant::now();
        match self.until {
            Some(u) if u > now && crate::device::mlock::expert_share() >= 100 => {
                Some(self.next.saturating_duration_since(now))
            }
            _ => {
                self.until = None;
                None
            }
        }
    }

    fn beat(&mut self, gpu: &Gpu) {
        self.next = Instant::now() + Self::INTERVAL;
        let r = (|| -> Result<()> {
            if self.k.is_none() {
                let lib = gpu.compile("kernel void keep_warm(device uint *a [[buffer(0)]]) { a[0] += 1u; }")?;
                self.k = Some((gpu.pipeline(&lib, "keep_warm")?, gpu.buffer(16)?));
            }
            let (p, b) = self.k.as_ref().unwrap();
            gpu.run(|enc| enc.dispatch(p, &[crate::device::gpu::Arg::from(b)], [1, 1, 1], [1, 1, 1]))?;
            Ok(())
        })();
        if let Err(err) = r {
            eprintln!("warning: keep-warm off: {err}");
            self.failed = true;
            self.until = None;
        }
    }
}
