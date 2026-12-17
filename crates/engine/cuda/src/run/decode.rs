// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The decode step: one token = one pass of the layers (one CUDA graph per step variant), the prompt as steps, the
//! outputs of the last pass, reset, and the eager profile of a step.
use super::*;

impl Engine {
    /// Prefill of `ids` with every kernel and GEMM timed (adds to the profile).
    pub fn profile_prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.prefill_chunked(ids, &mut |_, _| {}, &|| false)?;
        self.cuda.stream.sync()?;
        let mut pr = self.prof.borrow_mut();
        let pr = pr.as_mut().unwrap();
        for (i, n) in pr.names.clone().into_iter().enumerate() {
            let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
            let e = pr.total.entry(n).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        pr.steps += 1;
        pr.names.clear();
        Ok(())
    }

    /// A decode step launched eagerly with every kernel timed (adds to the profile; see [`Engine::profile_report`]).
    pub fn profile_step(&mut self, token: u32) -> Result<Step> {
        let v = self.prep_rows(&[token])?;
        self.upload(1)?;
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.encode(v, &mut |_, _| Ok(()))?;
        let s = &self.cuda.stream;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        {
            let mut pr = self.prof.borrow_mut();
            let pr = pr.as_mut().unwrap();
            for (i, n) in pr.names.clone().into_iter().enumerate() {
                let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
                let e = pr.total.entry(n).or_insert((0.0, 0));
                e.0 += ms;
                e.1 += 1;
            }
            pr.steps += 1;
            pr.names.clear();
        }
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: 0.0 })
    }

    /// Times every kernel of the following passes (eager launches) until [`Engine::profile_report`].
    pub fn profile_start(&mut self) {
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.use_graph = false;
    }

    /// Adds the timed kernels of the last pass to the profile (after a stream sync).
    pub(crate) fn prof_collect(&self) -> Result<()> {
        let mut pr = self.prof.borrow_mut();
        let Some(pr) = pr.as_mut() else { return Ok(()) };
        if pr.names.is_empty() {
            return Ok(());
        }
        for (i, n) in pr.names.clone().into_iter().enumerate() {
            let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
            let e = pr.total.entry(n).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        pr.names.clear();
        Ok(())
    }

    /// Counts one unit (token) for the per-step averages of the profile.
    pub fn profile_tick(&self, n: usize) {
        if let Some(pr) = self.prof.borrow_mut().as_mut() {
            pr.steps += n;
        }
    }

    /// Table of the profiled kernels: µs per step, launches per step, share; then stops profiling.
    pub fn profile_report(&mut self) -> String {
        let Some(pr) = self.prof.borrow_mut().take() else { return String::new() };
        let n = pr.steps.max(1) as f64;
        let mut rows: Vec<_> = pr.total.iter().collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let tot: f64 = rows.iter().map(|r| r.1 .0).sum::<f64>() / n;
        let mut s = format!(
            "kernel                        us/step  launches  share   (sum of isolated kernels {:.2} ms/step)\n",
            tot
        );
        for (k, (ms, c)) in rows {
            s += &format!("{:<28} {:>9.1} {:>9.1} {:>6.1}%\n", k, ms * 1e3 / n, *c as f64 / n, ms / n / tot * 100.0);
        }
        s
    }

    /// Encodes one pass of `v.rows` tokens; `hook(2 layer)` runs after the mixer, `hook(2 layer + 1)` after the MoE
    /// (eager debugging).
    pub(crate) fn encode(&self, v: Variant, hook: &mut dyn FnMut(&Engine, usize) -> Result<()>) -> Result<()> {
        let n = v.rows;
        self.gm.set(v.batch && self.batch.as_ref().is_some_and(|b| b.gemm_min(v.smask != 0) <= n) && self.pf.is_some());
        let r = self.encode_rows(v, hook);
        self.gm.set(false);
        r
    }

    pub(crate) fn encode_rows(&self, v: Variant, hook: &mut dyn FnMut(&Engine, usize) -> Result<()>) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        self.k(
            "embed",
            [(H / 256) as u32, n as u32, 1],
            [256, 1, 1],
            0,
            &EmbedP { row: a.inp.at(INP_EMB_ROW), hx: a.hx.ptr },
        )?;
        // (the n-gram row of a decode step is waited for once, before the first PLE layer: it stays in the inputs)
        let mut ng_wait = n == 1 && !self.gm.get();
        for (li, l) in self.layers.iter().enumerate() {
            let s = &self.state[li];
            if let Some(p) = &l.ple {
                if std::mem::take(&mut ng_wait) {
                    // (the n-gram row of a decode step may still be on its way: see Engine::step)
                    let ngp = NgWaitP {
                        ctl: self.ng_ctl.dev,
                        src: self.ng_row.dev,
                        dst: a.inp.at(INP_EMB),
                        n16: (H * 2 / 16) as i32,
                    };
                    self.k("ng_wait", [1, 1, 1], [256, 1, 1], 0, &ngp)?;
                }
                self.enc_ple(p, n)?;
            }
            self.enc_hyper(&l.attn_hc, n)?;
            match &l.mixer {
                Mixer::Lin(w) => self.enc_lin(li, w, v)?,
                Mixer::Attn(w) => self.enc_attn(li, s, w, v)?,
            }
            hook(self, 2 * li)?;
            self.enc_hyper(&l.mlp_hc, n)?;
            self.enc_moe(&l.moe, n, Some(li))?;
            hook(self, 2 * li + 1)?;
        }
        self.enc_hyper(&self.mixer, n)?;
        if v.batch {
            return self.enc_lm_batch(n);
        }
        self.enc_lm(n)
    }

    // ------------------------------------------------------------------------------------------------- steps
    /// Host inputs of a pass over `ids` at positions pos.. (embedding rows, n-gram rows, per-row parameters, state
    /// table); advances the n-gram context by the ids. Returns the pass variant.
    pub(crate) fn prep_rows(&mut self, ids: &[u32]) -> Result<Variant> {
        self.prep_rows_ex(ids, false)
    }

    /// `defer`: a decode step whose n-gram row is read after the launch (see [`Engine::step`]).
    pub(crate) fn prep_rows_ex(&mut self, ids: &[u32], defer: bool) -> Result<Variant> {
        let n = ids.len();
        // (sequence 0: no deferred row this pass: ng_wait returns at once)
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        unsafe {
            std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, 0);
            std::ptr::write_volatile((self.ng_ctl.ptr as *mut i32).add(2), 0);
        }
        if n == 0 || n > RM {
            return Err(Error(format!("pass of {n} rows (1..={RM})")));
        }
        let pos = self.pos;
        if pos + n > self.capacity {
            return Err(Error(format!("context full ({} tokens)", self.capacity)));
        }
        self.kv_rows(pos, pos + n)?;
        self.slots_tick(n)?;
        let pt = self.kv_prm_pt();
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let mut sparse_from = n;
        let mut group = false;
        for (r, &token) in ids.iter().enumerate() {
            if token as usize >= self.cfg.vocab {
                return Err(Error(format!("token {token} out of range")));
            }
            let row = self.inp_h.slice::<u16>(INP_EMB_ROW + r * H * 2, H);
            read_embedding(&self.st, token as usize, row)?;
            if ple && n == 1 && defer {
                self.ng_seq = self.ng_seq.wrapping_add(1).max(1);
                // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
                unsafe { std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, self.ng_seq) };
            } else if ple && n == 1 {
                let e = self.ngram.embed(token as i64)?;
                let dst = self.inp_h.slice::<u16>(INP_EMB + r * H * 2, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(v);
                }
            }
            let p = pos + r;
            let t_ = p + 1;
            let ng = t_ / RATIO;
            let n_attn = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
            let g = if t_.is_multiple_of(RATIO) { (t_ / RATIO) as i32 - 1 } else { -1 };
            let prm: [i32; 8] = [p as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, pt];
            self.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&prm);
            if ng > KG && sparse_from == n {
                sparse_from = r;
            }
            group |= t_.is_multiple_of(RATIO);
        }
        if ple && n > 1 {
            // the n-gram rows of a multi-row pass together (the rows missing from RAM read by a pool of threads, the
            // rows decoded on several): as embed per row, in order
            let dst = self.inp_h.slice::<u16>(INP_EMB, n * H);
            self.ngram.embed_batch_f16(ids, dst)?;
        }
        // state pointer table
        let nl = self.layers.len();
        for r in 0..n {
            let (din, dout, cin, cout) = self.slots(r);
            let mut row = vec![0u64; TAB_ENTRIES * 4];
            for (li, s) in self.state.iter().enumerate() {
                if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                    row[li * 4..li * 4 + 4].copy_from_slice(&[st[din].ptr, st[dout].ptr, c[cin].ptr, c[cout].ptr]);
                } else if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                    // the caches from the table too (context/seq.rs): the graphs serve every sequence
                    row[li * 4..li * 4 + 4].copy_from_slice(&[kc.ptr, vc.ptr, ik.ptr, kg.ptr]);
                }
            }
            row[nl * 4] = self.act.ple[cin].ptr;
            row[nl * 4 + 1] = self.act.ple[cout].ptr;
            self.inp_h.slice::<u64>(INP_TAB + r * TAB_ROW, TAB_ENTRIES * 4).copy_from_slice(&row);
        }
        // one-row passes launch the group-key kernel only when a group completes (multi-row passes: always, the
        // kernel skips rows without one)
        Ok(Variant { rows: n, sparse_from, group: if n == 1 { group } else { true }, batch: false, smask: 0 })
    }

    pub(crate) fn upload(&mut self, n: usize) -> Result<()> {
        let s = &self.cuda.stream;
        s.h2d(self.act.inp.ptr, self.inp_h.ptr, INP_EMB_ROW + n * H * 2)?;
        if self.layers.iter().any(|l| l.ple.is_some()) {
            // SAFETY: INP_EMB and INP_TAB are offsets of regions inside inp_h (INP_BYTES)
            s.h2d(self.act.inp.at(INP_EMB), unsafe { self.inp_h.ptr.add(INP_EMB) }, n * H * 2)?;
        }
        s.h2d(self.act.inp.at(INP_TAB), unsafe { self.inp_h.ptr.add(INP_TAB) }, n * TAB_ROW)?;
        self.pen_sync()
    }

    /// Runs the pass `v` (captured graph or eager launches).
    pub(crate) fn run_pass(&mut self, v: Variant) -> Result<()> {
        let s = &self.cuda.stream;
        if self.use_graph {
            if !self.graphs.contains_key(&v) {
                s.begin_capture()?;
                let r = self.encode(v, &mut |_, _| Ok(()));
                let g = s.end_capture();
                r?;
                self.graphs.insert(v, g?);
            }
            self.graphs[&v].launch(s)?;
        } else {
            self.encode(v, &mut |_, _| Ok(()))?;
        }
        Ok(())
    }

    /// The n-gram row can be read after the launch: PLE layers exist and `ng_wait` is in the graph.
    pub(crate) fn ngram_deferrable(&self) -> bool {
        self.layers.iter().any(|l| l.ple.is_some())
    }

    /// Consumes `token` at position `pos` and returns the greedy next token.
    pub fn step(&mut self, token: u32) -> Result<Step> {
        let r = self.step_inner(token);
        // the deferred-row sequence is only valid within its step: other passes must not see it in the graph
        self.ng_clear();
        r
    }

    pub(crate) fn ng_clear(&self) {
        // SAFETY: ng_ctl is a mapped page of 256 bytes; the step's stream has finished (or never launched ng_wait)
        unsafe { std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, 0) };
    }

    pub(crate) fn step_inner(&mut self, token: u32) -> Result<Step> {
        let t0 = Instant::now();
        let defer = self.ng_defer && self.ngram_deferrable();
        let v = self.prep_rows_ex(&[token], defer)?;
        self.upload(1)?;
        self.ev.0.record(&self.cuda.stream)?;
        let launched = self.run_pass(v);
        let mut row = Ok(());
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        if defer && self.ng_seq != 0 && unsafe { std::ptr::read_volatile(self.ng_ctl.ptr as *const i32) } != 0 {
            // the n-gram row while the GPU runs. The sequence is published whatever happens here (an error or a panic
            // of the read included), so that ng_wait never waits for a host that is gone.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.ngram.embed(token as i64)));
            if let Ok(Ok(e)) = &r {
                let dst = self.ng_row.slice::<u16>(0, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(*v);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
            unsafe { std::ptr::write_volatile((self.ng_ctl.ptr as *mut i32).add(1), self.ng_seq) };
            match r {
                Ok(r) => row = r.map(|_| ()),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        launched?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        row?;
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        if unsafe { std::ptr::read_volatile((self.ng_ctl.ptr as *const i32).add(2)) } != 0 {
            return Err(Error("n-gram row not published within 5 s (the device stopped waiting)".into()));
        }
        let gpu_ms = self.ev.0.elapsed_ms(&self.ev.1)? as f64;
        self.prof_collect()?;
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: gpu_ms / 1e3, wall_s: t0.elapsed().as_secs_f64() })
    }

    /// Prompt tokens as decode passes of up to RM rows (offload: the passes use the slots, PCIe reads and CPU experts
    /// like decode steps, which beats a chunked prefill that reads every routed expert once per chunk for short
    /// prompts). Returns the step of the last token.
    pub fn prefill_passes(&mut self, ids: &[u32]) -> Result<Option<Step>> {
        let mut last = None;
        for c in ids.chunks(RM.min(self.nds)) {
            let n = c.len();
            let v = self.prep_rows(c)?;
            self.upload(n)?;
            self.run_pass(v)?;
            let s = &self.cuda.stream;
            s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * n)?;
            s.sync()?;
            self.pos += n;
            self.commit_slots(n);
            let out = self.out_h.slice::<i32>(0, 2 * n);
            last = Some(Step { token: out[2 * n - 1] as u32, index: out[2 * n - 2] as u32, gpu_s: 0.0, wall_s: 0.0 });
        }
        Ok(last)
    }

    /// A prompt token as a decode step, keeping the MTP rows in step: the pending row gets its next token `token`,
    /// this position's bus becomes the pending row.
    pub fn step_mtp(&mut self, token: u32) -> Result<Step> {
        if self.mtp.is_none() {
            return self.step(token);
        }
        self.mtp_resolve(token)?;
        let st = self.step(token)?;
        self.mtp_pend(self.act.hx.ptr)?;
        Ok(st)
    }

    /// A decode step launched eagerly, returning the residual bus (4 x 2048, f32) after the mixer and the MoE of every layer (debugging and
    /// layer-by-layer comparison with a reference).
    pub fn step_dump(&mut self, token: u32) -> Result<(Step, Vec<Vec<f32>>)> {
        let v = self.prep_rows(&[token])?;
        self.upload(1)?;
        let mut dumps = Vec::new();
        self.encode(v, &mut |e, _li| {
            e.cuda.stream.sync()?;
            let h: Vec<u16> =
                e.act.hx.bytes(0, HC * 2).map(|b| b.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())?;
            dumps.push(h.iter().map(|&x| f16_to_f32(x)).collect());
            Ok(())
        })?;
        let s = &self.cuda.stream;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok((Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: 0.0 }, dumps))
    }

    /// Logits (vocabulary A, fp16 -> f32) of the last step (presence, script-switch and DRY penalty applied; banned
    /// tokens -inf).
    pub fn logits(&self) -> Vec<f32> {
        let v: Vec<u16> = self.act.logits.to_vec().unwrap_or_default();
        v[..self.vocab_a.min(v.len())].iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// The lm_head candidates of the last step: (logit, vocabulary-A index) of the per-2048-block top 64 (exact
    /// stage-2 logits, presence and script-switch penalty applied), deduplicated. Every top-k with k <= 64 of the full logits is among them.
    pub fn candidates(&self) -> Result<Vec<(f32, usize)>> {
        let m = self.vocab_a.div_ceil(BLOCK) * TOPK;
        let vals = &self.act.cand_vals;
        let p = GatherP { cand: self.act.cand.ptr, logits: self.act.logits.ptr, vals: vals.ptr, m: m as i32 };
        launch(
            self.cuda.func("gather_logits")?,
            [m.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &self.cuda.stream,
            &p,
        )?;
        self.cuda.stream.sync()?;
        let v: Vec<f32> = vals.to_vec()?;
        let c: Vec<i32> = self.act.cand.to_vec()?;
        let mut out: Vec<(f32, usize)> = c.iter().zip(v).map(|(&i, x)| (x, i as usize)).collect();
        out.sort_by_key(|x| x.1);
        out.dedup_by_key(|x| x.1);
        Ok(out)
    }

    /// The final mixed hidden state (fp16 -> f32) of the last step (input of lm_head).
    pub fn hidden(&self) -> Vec<f32> {
        let v: Vec<u16> = self.act.mixed.to_vec().unwrap_or_default();
        v.iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// Prompt prefill: chunked (run/prefill.rs) when available, else decode steps; returns the last step (None if
    /// `ids` is empty or cancelled before the first id) and how many ids were consumed.
    pub fn prefill_cancellable(
        &mut self,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        self.prefill_chunked(ids, progress, cancelled)
    }

    /// Prompt prefill as decode steps.
    pub fn prefill_steps(
        &mut self,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        let mut last = None;
        for (i, &t) in ids.iter().enumerate() {
            if i > 0 && i % 256 == 0 {
                if cancelled() {
                    return Ok((last, i));
                }
                progress(i, ids.len());
            }
            last = Some(self.step_mtp(t)?);
        }
        Ok((last, ids.len()))
    }

    // ------------------------------------------------------------------------------------------------- state
    /// Empty context (all states zero).
    pub fn reset(&mut self) {
        // (a pool shared with other sequences keeps its rows and its backing)
        let pooled = self.kv_pool_shared();
        for s in &self.state {
            // (elastic KV views are not cleared: rows past the context are never read)
            for b in [&s.kc, &s.vc, &s.ik, &s.kg].into_iter().flatten().filter(|b| !b.view && !pooled) {
                let _ = b.zero();
            }
            for b in [&s.st, &s.conv].into_iter().flatten().flatten() {
                let _ = b.zero();
            }
        }
        for b in &self.act.ple {
            let _ = b.zero();
        }
        self.pos = 0;
        self.scur = 0;
        self.ccur = 0;
        self.spec = None;
        self.ngram.ctx.clear();
        self.drop_swap();
        if self.kv_el.is_some() && self.kv_seqs() > 1 {
            // Offload, paged pool: the empty context's pages go back to the pool and the backing above the pages still
            // in use to the expert slots (pages shared with another sequence stay its; the next writes map pages again)
            self.kv_release();
        } else if !pooled {
            let _ = self.kv_reclaim();
        }
        if let Some(m) = self.mtp.as_mut() {
            m.offset = 0;
            m.pending = false;
        }
    }
}
