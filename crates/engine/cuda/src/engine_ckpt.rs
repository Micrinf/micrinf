// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Light checkpoints (micrinf-engine's `Engine::snapshot_state` / `restore_state`): the state of the selected sequence
//! that is not a KV row, at a prefix boundary, so that a sequence can start from a cached prefix whose KV rows come
//! from elsewhere (still in its own pages, another sequence's pages: engine_pages.rs, or a full snapshot).
//!
//! A light checkpoint holds, on the host: per linear-attention layer the DeltaNet state (the current slot) and the
//! conv state (the current parity); the PLE conv state (current parity); the raw indexer keys of the incomplete
//! group (rows pos / 4 * 4 .. pos of each attention layer: the group key of a group is pooled from its 4 raw keys when
//! it completes, so a restore at a position inside a group needs them; complete groups live in the pooled group
//! keys, which are KV rows); the n-gram context; and the MTP head's cache offset, pending flag and pending bus row
//! (after a prefill to `pos` the bus of position pos - 1 waits for token pos). ~64 MB for Qwen4 whatever the
//! position. The DeltaNet state cannot be truncated, so a prefix can be reused only where a checkpoint was taken
//! (the server plans them; the prefill must stop exactly there). Penalties belong to a response and are not saved.
//! The buffers are engine_swap.rs's light state (`light_bufs` / `put_light`: pinned staging, the state file's order),
//! so a persisted state and a checkpoint are the same bytes.
use super::*;

/// Where [`Engine::restore_state`] takes the KV rows `[0, pos)` of a light checkpoint from.
pub enum KvSrc<'a> {
    /// they are the selected sequence's rows already (the caller checked which tokens they hold)
    Live,
    /// from a full snapshot ([`Engine::snapshot`]) whose first `pos` tokens are the checkpoint's
    Snap(&'a Snapshot),
    /// from sequence `j` of the paged pool (its first `pos` tokens are the checkpoint's): its pages shared
    /// ([`Engine::copy_prefix`]; [`Engine::copy_rows`] copies them instead)
    Seq(usize),
}

impl Engine {
    /// Copy of the recurrent state of the selected sequence (DeltaNet + conv states, PLE conv state, raw indexer keys
    /// of the incomplete group, n-gram context, MTP offset and pending row), without KV rows: a light checkpoint.
    /// Restoring it ([`Engine::restore_state`]) needs the KV rows [0, pos) from elsewhere.
    pub fn snapshot_state(&mut self) -> Result<Snapshot> {
        self.cuda.stream.sync()?;
        if self.spec.is_some() {
            return Err(Error("snapshot_state during a speculative verify pass".into()));
        }
        let pos = self.pos;
        let bufs = self.light_bufs()?;
        let mtp = self.mtp.as_ref().map_or((0, false), |m| (m.offset.min(pos), m.pending));
        Ok(Snapshot { pos, ctx: self.ngram.ctx.clone(), bufs, mtp, light: true })
    }

    /// Restores the light checkpoint `cp` ([`Engine::snapshot_state`]) into the selected sequence: its context becomes
    /// the checkpoint's token prefix. The KV rows [0, cp.pos) (attention layers and the MTP layer) come from `src`:
    /// already the sequence's (`Live`: its own rows, or pages mapped with [`Engine::copy_prefix`] /
    /// [`Engine::copy_rows`] before), a full snapshot whose first cp.pos tokens are the same (`Snap`), or another
    /// sequence (`Seq`: its pages shared with the paged pool, its region's rows copied without). The MTP head keeps
    /// the rows the source holds below the checkpoint's. Rows past cp.pos are never read before they are written.
    pub fn restore_state(&mut self, cp: &Snapshot, src: KvSrc) -> Result<()> {
        if !cp.light {
            return Err(Error("restore_state: not a light checkpoint".into()));
        }
        let pos = cp.pos;
        if pos > self.capacity {
            return Err(Error(format!("restore_state: {pos} rows do not fit the capacity {}", self.capacity)));
        }
        // the MTP rows the KV source holds (the head continues from the fewer of these and the checkpoint's)
        let mtp_rows = match src {
            KvSrc::Live => self.mtp.as_ref().map_or(0, |m| m.offset),
            KvSrc::Snap(k) => k.mtp.0,
            KvSrc::Seq(j) => self
                .seqs
                .parked
                .get(j)
                .and_then(|p| p.as_ref())
                .and_then(|p| p.mtp.as_ref())
                .map_or(cp.mtp.0, |m| m.offset),
        };
        match src {
            KvSrc::Live => {}
            KvSrc::Snap(k) => {
                if k.light || k.pos < pos {
                    return Err(Error(format!(
                        "restore_state: KV source holds {} rows, the checkpoint needs {pos}",
                        k.pos
                    )));
                }
            }
            KvSrc::Seq(j) => self.copy_prefix(j, pos)?,
        }
        self.cuda.stream.sync()?;
        // the light state replaces the conversation (a swapped-out one included)
        self.drop_swap();
        if let KvSrc::Snap(k) = src {
            // the rows are written here: mapped and private
            self.kv_rows(0, pos.max(1))?;
            self.put_snapshot_rows(k, pos, cp.mtp.0)?;
        } else {
            if self.kv_mapped(self.kv_selected()) < pos {
                return Err(Error(format!("restore_state: the sequence does not hold {pos} KV rows")));
            }
        }
        let off = cp.mtp.0.min(mtp_rows);
        // (the pending row is valid only with every row below it)
        self.put_light(pos, cp.ctx.clone(), &cp.bufs, (off, cp.mtp.1 && off == cp.mtp.0))?;
        if let Some(m) = self.mtp.as_mut() {
            m.last_rows = 0;
        }
        Ok(())
    }

    /// Writes the KV rows [0, rows) of full snapshot `s` into the selected sequence's rows (and the MTP rows it holds
    /// below `mtp_rows`).
    fn put_snapshot_rows(&mut self, s: &Snapshot, rows: usize, mtp_rows: usize) -> Result<()> {
        let row = self.kv.row_bytes();
        let cap = self.kv_cap;
        let mut it = s.bufs.iter();
        let mut r: Vec<(Vec<(u64, usize)>, &[u8])> = Vec::new();
        for st in &self.state {
            if st.st.is_some() {
                // the full snapshot's DeltaNet + conv states (not used)
                it.next();
                it.next();
            }
            if let (Some(kc), Some(vc), Some(kg)) = (&st.kc, &st.vc, &st.kg) {
                for h in 0..2 {
                    r.push((self.kv_runs(kc.ptr, h, cap, row, KV_PAGE, 0, rows), it.next().unwrap()));
                    r.push((self.kv_runs(vc.ptr, h, cap, row, KV_PAGE, 0, rows), it.next().unwrap()));
                }
                it.next(); // raw indexer keys: the checkpoint's own tail
                r.push((self.kv_runs(kg.ptr, 0, 0, 256, KV_PAGE / 4, 0, rows / 4), it.next().unwrap()));
            }
        }
        it.next(); // PLE
        if let Some((kc, vc, _)) = self.mtp_bufs() {
            let n = s.mtp.0.min(mtp_rows);
            for h in 0..2 {
                r.push((self.kv_runs(kc, h, cap, row, KV_PAGE, 0, n), it.next().unwrap()));
                r.push((self.kv_runs(vc, h, cap, row, KV_PAGE, 0, n), it.next().unwrap()));
            }
        }
        self.h2d_items(&r)
    }
}
