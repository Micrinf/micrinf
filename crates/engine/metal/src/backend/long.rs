//! Sequence selection, the long-context (SSD KV) switch and KV reservations, with the MTP cache kept in step.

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
    e.long_begin_from_live(crate::engine::longseq::LongOpts::new(cfg.dir.clone(), cfg.max_tokens))?;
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
