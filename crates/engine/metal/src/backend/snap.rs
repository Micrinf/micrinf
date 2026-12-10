//! Snapshots of the engine and the MTP cache: slots, sequence snaps and light checkpoints.

use super::*;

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
                        crate::engine::seq::scatter_rows(b, h, c.cap, row, &pt, crate::kv::page_tokens(), 0, v);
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
                        let p = crate::kv::page_tokens();
                        crate::engine::seq::scatter_rows(b, h, c.cap, row, &pt, p, 0, &v[..n * row]);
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
            let v = crate::engine::seq::gather_rows(b, h, c.cap, row, &pt, crate::kv::page_tokens(), 0, c.offset);
            kv.push(crate::mlock::LockedBytes::new(v, crate::mlock::Kind::Snapshot));
        }
    }
    MtpSnap { offset: c.offset, kv }
}
