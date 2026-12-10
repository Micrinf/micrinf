//! Live context resizing: [`Engine::resize`] changes the KV capacity without reloading the model.
//!
//! Everything sized by the capacity is replaced one buffer at a time while the GPU is idle: the K / V caches of the 10
//! attention layers, their indexer keys and pooled group keys (rows [0, pos) copied, see [`Gpu::regrow`]), and the
//! score scratch of decode, the verify pass and the prefill chunk (not copied). The kernels that take the capacity
//! as a template argument (`CAP`) are compiled for the new value (the old ones stay built, so going back costs
//! nothing), and the recorded decode / verify command lists are dropped (they hold the old buffers; re-recorded on
//! first use). DeltaNet, conv and PLE states do not depend on the capacity and are untouched. The MTP head and its
//! cache live in the backend: `MtpHead::set_capacity`, `MtpCache::resize`.
//!
//! Transient memory: the new size plus the one old buffer being copied (each old buffer is freed right after its
//! copy; the chunk score matrix, which holds no state, is freed before its replacement is allocated).
use super::*;

impl Engine {
    /// KV capacity `capacity` (rounded up to a multiple of 2048, as at load), keeping the context: rows [0, pos)
    /// of every cache are copied, recurrent states are untouched, so decoding continues exactly as if the engine had
    /// been loaded with the new capacity. Refused below the live length (`pos`). On an error the engine is back at
    /// its previous capacity. Returns the new capacity.
    pub fn resize(&mut self, capacity: usize) -> Result<usize> {
        if self.long.is_some() {
            return Err(Error("a long (SSD tier) conversation is active: resize after it ends".into()));
        }
        let cap = capacity.div_ceil(BLOCK) * BLOCK;
        let used = if self.seqs() == 1 { self.pos } else { self.kvp.used_pages() << self.kvp.lp };
        if cap == 0 || cap < used {
            return Err(Error(format!("capacity {cap} is below the {used} tokens of the live context")));
        }
        let old = self.capacity;
        if let Err(e) = self.set_capacity(cap) {
            // every step of set_capacity is per buffer and idempotent: redoing the old capacity restores it
            if let Err(e2) = self.set_capacity(old) {
                panic!("context resize to {cap} failed ({e}) and could not be undone ({e2})");
            }
            return Err(e);
        }
        Ok(cap)
    }

    fn set_capacity(&mut self, cap: usize) -> Result<()> {
        self.settle()?;
        // kernels first (nothing changed yet if a compile fails)
        let missing: Vec<(&'static str, TArgs)> =
            cap_kernels(cap, self.kv).into_iter().filter(|(src, t)| !self.pidx.contains_key(&pkey(src, t))).collect();
        if !missing.is_empty() {
            let insts: Vec<Instance> = missing.iter().map(|(src, t)| spec(src).instance(t, &[])).collect();
            for ((src, t), p) in missing.iter().zip(specs::build(&self.gpu, &insts)?) {
                self.pidx.insert(pkey(src, t), self.pipes.len());
                self.pipes.push(p);
            }
        }
        if let Some(pf) = self.pf.as_mut() {
            pf.pre.set_capacity(&self.gpu, cap)?;
        }
        self.verify_set_capacity(cap)?;
        // recorded lists retain the old buffers
        self.lists.clear();
        self.icbs.clear();
        // pages in use move below the new capacity first (shrinking), then rows [0, end of the highest used page)
        // are kept
        if self.seqs() == 1 {
            let np = cap >> self.kvp.lp;
            self.kvp.unmap_from(0, np.min(self.kvp.tabs[0].len()));
        } else {
            self.pack_pages(cap >> self.kvp.lp);
        }
        let gpu = &self.gpu;
        let state = crate::mlock::Prio::State;
        if let Some(n) = gpu.regrow(&self.act.sc, 1, cap / 4, 4, 0, crate::mlock::Prio::Hot)? {
            self.act.sc = n;
        }
        if let Some(pf) = self.pf.as_mut() {
            // [rows][cap / 4] f32, no state: freed before the new one is allocated
            let bytes = pf.c.rows * (cap / 4) * 4;
            if pf.c.lsc.len() != bytes {
                let old = std::mem::replace(&mut pf.c.lsc, gpu.buffer(4)?);
                gpu.unpin(&old);
                gpu.sync_residency();
                drop(old);
                pf.c.lsc = gpu.buffer_prio(bytes, state)?;
            }
        }
        let (pos, row) = (self.pool_end(), self.kv.row_bytes());
        for s in self.state.iter_mut() {
            // K, V: [2][cap][row]; pooled group keys [cap / 4][128] fp16 (the raw indexer key rings do not depend on
            // the capacity)
            for (b, blocks, rows, rb, keep) in
                [(&mut s.kc, 2, cap, row, pos), (&mut s.vc, 2, cap, row, pos), (&mut s.kg, 1, cap / 4, 256, pos / 4)]
            {
                if let Some(b) = b.as_mut() {
                    if let Some(n) = gpu.regrow(b, blocks, rows, rb, keep, state)? {
                        *b = n;
                    }
                }
            }
        }
        self.capacity = cap;
        self.kvp.set_pages(&self.gpu, cap >> self.kvp.lp)?;
        if self.seqs() == 1 {
            self.kvp.map(0, cap >> self.kvp.lp);
        }
        self.gpu.sync_residency();
        Ok(())
    }

    /// Rows of the pool in use: the end of the highest mapped page (the MTP cache keeps them too on a resize).
    pub fn pool_end(&self) -> usize {
        if self.seqs() == 1 {
            return self.pos;
        }
        let top = self.kvp.tabs.iter().flatten().map(|&p| p as usize + 1).max().unwrap_or(0);
        top << self.kvp.lp
    }

    /// Moves the used pages with ids >= `np` to free ids below it (every pool buffer; GPU idle), updating the tables.
    fn pack_pages(&mut self, np: usize) {
        let mut low_free: Vec<u32> = self.kvp.free.iter().copied().filter(|&p| (p as usize) < np).collect();
        low_free.sort_unstable_by(|a, b| b.cmp(a));
        let mut remap = std::collections::HashMap::new();
        for i in 0..self.seqs() {
            for l in 0..self.kvp.tabs[i].len() {
                let p = self.kvp.tabs[i][l];
                if (p as usize) < np {
                    continue;
                }
                let q = *remap.entry(p).or_insert_with(|| {
                    let q = low_free.pop().expect("pack_pages: fewer free pages than used ones");
                    self.copy_page(p as usize, q as usize);
                    q
                });
                self.kvp.tabs[i][l] = q;
                // SAFETY: GPU idle (settled)
                unsafe { self.kvp.bufs[i].as_mut_slice::<i32>()[l] = q as i32 };
            }
        }
        for (p, q) in remap {
            self.kvp.refc[q as usize] = self.kvp.refc[p as usize];
            self.kvp.refc[p as usize] = 0;
        }
    }
}
