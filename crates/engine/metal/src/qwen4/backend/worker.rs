//! Qwen4's part of the engine thread: the commands of [`crate::backend`] on the engine, the MTP head, the DFlash2
//! draft, the sequences and their slots.

use super::*;
use crate::backend::serve::Worker;

pub struct QwenWorker {
    e: Engine,
    m: Option<Mtp>,
    slots: HashMap<String, Snap>,
    /// light checkpoints (recurrent state only; the MTP head has none)
    cps: HashMap<String, Snapshot>,
    sq: Seqs,
    rng: Rng,
}

/// Loads the engine, its drafter and the machine's setting for the sums.
pub fn open(opts: &EngineOpts) -> Result<QwenWorker> {
    let (e, m, d) = open_engine(opts)?;
    let mut sq = Seqs::new(e.seqs());
    sq.dflash = d;
    Ok(QwenWorker { e, m, slots: HashMap::new(), cps: HashMap::new(), sq, rng: Rng::new(0x5eed) })
}

impl Worker for QwenWorker {
    fn gpu(&self) -> &Gpu {
        &self.e.gpu
    }

    fn is_idle(&self) -> bool {
        self.sq.tasks.iter().all(Option::is_none)
    }

    fn release_idle(&mut self) {
        self.e.drop_read_ahead();
    }

    fn command(&mut self, cmd: Cmd, warm: &mut KeepWarm, cancel: &AtomicBool) -> bool {
        let QwenWorker { e, m, slots, cps, sq, rng } = self;
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, mask, checkpoints, images, events, .. } => {
                warm.active();
                cancel.store(false, Ordering::SeqCst);
                let slot = e.selected();
                let r = guard(|| {
                    start_task(e, m, sq, rng, from, ids, max_new, sampling, mask, checkpoints, images)?;
                    let cancelled = || cancel.swap(false, Ordering::SeqCst);
                    match run_task(e, m, sq, cps, slot, &Quota::default(), &events, &cancelled)? {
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
            Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, images, reply, .. } => {
                warm.active();
                let r = guard(|| start_task(e, m, sq, rng, from, ids, max_new, sampling, mask, checkpoints, images));
                let _ = reply.send(r);
            }
            Cmd::PrefillSoon { before, ids, rows } => e.prefill_soon(&before, &ids, rows),
            Cmd::Run { seq, quota, events } => {
                warm.active();
                let r = guard(|| run_task(e, m, sq, cps, seq, &quota, &events, &|| false));
                if r.is_err() && seq < sq.tasks.len() {
                    sq.tasks[seq] = None;
                    e.mask_set(None);
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { seqs, events } => {
                warm.active();
                let r = guard(|| merged_unit(e, m, sq, &seqs, &events));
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
                let _ = tx.send(guard(|| select(e, m, sq, seq)));
            }
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(guard(|| reserve(e, m, tokens)));
            }
            Cmd::Release(tx) => {
                let slot = e.selected();
                if e.long().is_some() {
                    // the beyond-RAM conversation ends (file deleted); with several sequences its pool pages are free
                    long_off(e, m, sq);
                }
                e.release();
                sync_mtp(e, m);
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
                    sync_mtp(e, m);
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
                    return false;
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
                    sync_mtp(e, m);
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
                    return false;
                }
                // (a conversation swapped out comes back first: the slot copies its rows)
                let pos = e.pos;
                let here = !e.swapped(e.selected()) || reserve(e, m, pos + 1).unwrap_or(false);
                let _ = tx.send(if here {
                    slots.insert(n, snapshot(e, m));
                    Ok(())
                } else {
                    Err(Error("KV pool full: the swapped-out conversation does not fit".into()))
                });
            }
            Cmd::SlotBytes(_, tx) => {
                let _ = tx.send(Ok(None));
            }
            Cmd::Load(n, tx) => {
                if e.long().is_some() {
                    long_off(e, m, sq);
                }
                sq.draft_clear(e.selected());
                let r = match slots.get(&n) {
                    Some(s) => match reserve(e, m, s.e.pos + 1) {
                        Ok(true) => {
                            restore(e, m, s);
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
                    long_off(e, m, sq);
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
                                restore_checkpoint(e, m, cp, src)?;
                                return match reserve(e, m, cp.pos + 1)? {
                                    true => Ok(()),
                                    false => Err(Error("KV pool full: the checkpoint does not fit".into())),
                                };
                            }
                            match reserve(e, m, cp.pos + 1)? {
                                true => restore_checkpoint(e, m, cp, src),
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
                    long_off(e, m, sq);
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
                let r = resize(e, m, cap).map(|(capacity, seconds)| {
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
        true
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
