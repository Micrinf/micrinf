//! Sequence selection, the long-context (SSD KV) switch and KV reservations, with the MTP cache kept in step; snapshots
//! of the engine and the MTP cache (slots, sequence snaps and light checkpoints).

use super::*;

/// The MTP cache follows the selected sequence's KV pages (its page table).
pub(super) fn sync_mtp(e: &Engine, m: &mut Option<Mtp>) {
    if let Some(m) = m.as_mut() {
        let slot = e.selected();
        m.cache.base = 0;
        m.cache.limit = e.region().len;
        m.cache.pt = Some(e.page_table(slot).clone());
    }
}

pub(super) fn select(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs, slot: usize) -> Result<()> {
    let cur = e.selected();
    if cur != slot {
        e.select(slot)?;
        if let Some(m) = m.as_mut() {
            sq.mtp_off[cur] = m.cache.offset;
            m.cache.offset = sq.mtp_off[slot];
        }
    }
    sync_mtp(e, m);
    Ok(())
}

/// Ends the long sequence (file deleted, the sequence empty).
pub(super) fn long_off(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs) {
    let slot = e.selected();
    e.long_end();
    if let Some(m) = m.as_mut() {
        m.cache.reset();
    }
    // (several sequences: the sequence's pages went back to the pool)
    sync_mtp(e, m);
    sq.snaps[slot] = None;
}

/// Before a generation that needs `need` tokens of context: a long sequence when it does not fit the KV pool (and
/// the long context is enabled), a normal one otherwise. A live conversation that grows past the pool is moved to the
/// SSD; one that fits again (a new conversation) ends the long sequence.
pub(super) fn long_switch(e: &mut Engine, m: &mut Option<Mtp>, sq: &mut Seqs, need: usize) -> Result<()> {
    let Some(cfg) = e.long_cfg.clone() else { return Ok(()) };
    let long = e.long().is_some();
    if need <= e.capacity && !long {
        return Ok(());
    }
    if long && need <= e.capacity && e.pos == 0 {
        long_off(e, m, sq);
        return Ok(());
    }
    if long {
        return Ok(());
    }
    if need > cfg.max_tokens {
        return Err(Error(format!("context full: {need} > {} (long context limit)", cfg.max_tokens)));
    }
    let t = Instant::now();
    let from = e.pos;
    e.long_begin_from_live(crate::qwen4::context::longseq::LongOpts::new(cfg.dir.clone(), cfg.max_tokens))?;
    if let Some(m) = m.as_mut() {
        m.cache.reset();
    }
    // (several sequences: the sequence now maps the whole pool)
    sync_mtp(e, m);
    eprintln!(
        "long context: {} tokens ({} live moved to the SSD) beyond the {}-token KV pool, file in {} ({:.2} s)",
        need,
        from,
        e.capacity,
        cfg.dir.display(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

pub(super) fn reserve(e: &mut Engine, m: &mut Option<Mtp>, tokens: usize) -> Result<bool> {
    if e.long().is_some() {
        // nothing to map (the rows go to the SSD tier); asks past the limit are capped, as reserve_region caps them
        // at the pool: start_task admits only generations that fit, and the long-sequence calls refuse any row
        // past it. (Refusing them blocked the last UNIT_MARGIN tokens of a long sequence: "context full".)
        return Ok(true);
    }
    let mut ok = e.reserve(tokens)?;
    if ok {
        if let Some(m) = m.as_ref() {
            // the MTP layer rewrites its rows from its row count on: those pages must not be shared either
            ok = e.privatize(m.cache.offset.min(e.pos), tokens)?;
        }
    }
    sync_mtp(e, m);
    Ok(ok)
}

pub(super) fn snapshot(e: &Engine, m: &Option<Mtp>) -> Snap {
    Snap { e: e.snapshot(), mtp: m.as_ref().map(|m| snap_cache(&m.cache)) }
}

/// The snap of the selected sequence after its prompt: with several sequences only the recurrent state and the MTP
/// row count (the prompt's KV rows stay in the sequence's region until its next generation writes past them; the
/// server's per-sequence caches never ask for snap's rows elsewhere), else a full copy as in v0.1. Four full copies
/// of long prompts would hold GBs of host memory.
pub(super) fn take_snap(e: &Engine, m: &Option<Mtp>) -> Snap {
    if e.seqs() > 1 || e.long().is_some() {
        Snap { e: e.snapshot_state(), mtp: m.as_ref().map(|m| MtpSnap { offset: m.cache.offset, kv: Vec::new() }) }
    } else {
        snapshot(e, m)
    }
}

pub(super) fn restore(e: &mut Engine, m: &mut Option<Mtp>, s: &Snap) {
    if s.e.is_light() {
        // a light snap: the rows are still in the region
        if let Err(err) = e.restore_state(&s.e, None) {
            panic!("restoring the snap: {err}");
        }
        if let Some(m) = m.as_mut() {
            let o = s.mtp.as_ref().map_or(0, |ms| ms.offset);
            m.cache.offset = m.cache.offset.min(o).min(s.e.pos);
        }
        return;
    }
    e.restore(&s.e);
    if let Some(m) = m.as_mut() {
        let c = &mut m.cache;
        match &s.mtp {
            Some(ms) => {
                let mut it = ms.kv.iter();
                let row = c.kv.row_bytes();
                let pt = c.pages();
                for b in [&c.kc, &c.vc] {
                    for h in 0..MTP_NKV {
                        let v = it.next().unwrap();
                        crate::qwen4::context::seq::scatter_rows(
                            b,
                            h,
                            c.cap,
                            row,
                            &pt,
                            crate::qwen4::context::page_tokens(),
                            0,
                            v,
                        );
                    }
                }
                c.offset = ms.offset;
            }
            // a snapshot taken without MTP: no draft rows (drafts are poor until the cache refills; output unaffected)
            None => c.offset = 0,
        }
    }
}

/// Light checkpoint `cp` over the KV rows of `src` (None: the rows are in the KV buffers already). The MTP cache keeps
/// (or gets from `src`) its rows below the checkpoint's position.
pub(super) fn restore_checkpoint(e: &mut Engine, m: &mut Option<Mtp>, cp: &Snapshot, src: Option<&Snap>) -> Result<()> {
    e.restore_state(cp, src.map(|s| &s.e))?;
    let pos = cp.pos;
    if let Some(m) = m.as_mut() {
        let c = &mut m.cache;
        match src {
            None => c.offset = c.offset.min(pos),
            Some(Snap { mtp: Some(ms), .. }) => {
                let n = ms.offset.min(pos);
                let row = c.kv.row_bytes();
                let mut it = ms.kv.iter();
                let pt = c.pages();
                for b in [&c.kc, &c.vc] {
                    for h in 0..MTP_NKV {
                        let v = it.next().unwrap();
                        let p = crate::qwen4::context::page_tokens();
                        crate::qwen4::context::seq::scatter_rows(b, h, c.cap, row, &pt, p, 0, &v[..n * row]);
                    }
                }
                c.offset = n;
            }
            Some(Snap { mtp: None, .. }) => c.offset = 0,
        }
    }
    Ok(())
}

pub(super) fn snap_cache(c: &MtpCache) -> MtpSnap {
    let mut kv = Vec::new();
    let row = c.kv.row_bytes();
    let pt = c.pages();
    for b in [&c.kc, &c.vc] {
        for h in 0..MTP_NKV {
            let v = crate::qwen4::context::seq::gather_rows(
                b,
                h,
                c.cap,
                row,
                &pt,
                crate::qwen4::context::page_tokens(),
                0,
                c.offset,
            );
            kv.push(crate::device::mlock::LockedBytes::new(v, crate::device::mlock::Kind::Snapshot));
        }
    }
    MtpSnap { offset: c.offset, kv }
}
