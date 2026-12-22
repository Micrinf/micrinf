//! The encoding of a Neural Engine pass (see the parent module): the products in the Neural Engine's order and the GPU's
//! command buffers around them, on the main queue, the decoding queue and (far into the context) the attention's queue.
use super::*;

/// A command buffer of the attention's queue submitted later, once the main queue's command it waits for is (its value of
/// `inputs`, the argument): so that no command ever waits for one that an error may leave unsubmitted.
type Later<'a> = Box<dyn FnOnce(u64) -> Result<Pending> + 'a>;

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ane_encode(
        &self,
        a: &mut AnePass,
        kv: &Kv,
        t: usize,
        embed: (usize, usize),
        lps: &[LayerParams],
        head: Option<crate::muse::model::HeadParams>,
        pending: &mut Vec<Pending>,
    ) -> Result<()> {
        let AnePass {
            runner,
            decode,
            weights,
            weights_xw,
            last_use,
            starts,
            sizes,
            halves,
            ffn_halves,
            attention,
            xs,
            sums,
            n,
            inputs,
            aux,
            pushed,
            fail_after,
            ..
        } = a;
        let (params, gpu) = (&self.params, &self.gpu);
        // (shared: the command buffers submitted later hold it too)
        let runner: &Runner = runner;
        let i = sizes.iter().position(|s| s.rows >= t).ok_or_else(|| Error(format!("{t} tokens in one pass")))?;
        if sizes[i].mem.is_none() {
            // (nothing is in flight: every pass is waited for)
            let mut held: Vec<usize> = (0..sizes.len()).filter(|&j| sizes[j].mem.is_some()).collect();
            held.sort_by_key(|&j| sizes[j].used);
            for j in held.into_iter().rev().skip(1) {
                sizes[j].mem = None;
            }
            sizes[i].mem = Some(Memory::new(gpu, sizes[i].rows)?);
        }
        sizes[i].used = *n + 1;
        // q / k / v / gate and o in two halves of rows, on the graphs of half the rows
        let rows = sizes[i].rows;
        let split = split_fits(rows, t);
        if let (false, Some(mem)) = (split, sizes[i].mem.as_mut()) {
            if mem.qkvg.is_none() {
                mem.qkvg = Some(results(gpu, rows, QKVG_WIDTH)?);
            }
        }
        let s = &sizes[i];
        // Every previous pass has drained. Only rectangular IOSurfaces change shape between layouts.
        if *weights_xw != xw(s.rows) {
            let mut next = [Vec::new(), Vec::new(), Vec::new()];
            for (j, shape) in Shape::ALL.into_iter().enumerate() {
                let (k, n) = shape.dims();
                if k != n {
                    let (h, w) = if xw(s.rows) { (k, n) } else { (n, k) };
                    for _ in 0..SLOTS[j] {
                        next[j].push(Surface::new(gpu, h, w, false)?);
                    }
                }
            }
            next[0] = std::mem::take(&mut weights[0]);
            *weights = next;
            *weights_xw = xw(s.rows);
        }
        let m = s.mem.as_ref().ok_or_else(|| Error("no surfaces".into()))?;
        // far into the context (from the pass's first position): a global layer's ffn in halves, and the attention on a queue
        // of its own (see `FFN_SPLIT_FROM`)
        let long = split && lps.first().is_some_and(|lp| lp.span.pos0 >= FFN_SPLIT_FROM);
        let half = if split { Some(&sizes[i - 1]) } else { None };
        if let Some(h) = half {
            if halves.as_ref().is_none_or(|(rows, _)| *rows != h.rows) {
                *halves = None;
                *halves = Some((h.rows, Box::new([Half::new(gpu, h.rows)?, Half::new(gpu, h.rows)?])));
            }
        }
        let hs = match (half, halves.as_ref().map(|(_, b)| &**b)) {
            (Some(h), Some(both)) => Some((h, both)),
            _ => None,
        };
        if let (true, Some(h)) = (long, half) {
            if ffn_halves.as_ref().is_none_or(|(rows, _)| *rows != h.rows) {
                *ffn_halves = None;
                *ffn_halves = Some((h.rows, Box::new([HalfFfn::new(gpu, h.rows)?, HalfFfn::new(gpu, h.rows)?])));
            }
        }
        let fh = if long { ffn_halves.as_ref().map(|(_, b)| &**b) } else { None };
        // the attention's queue: its own far into the context, where it runs beside the ffn (else the main one: there a queue of
        // its own measured the same)
        let aq: &Gpu = if long { attention } else { gpu };
        let cx = Ctx { params, s, m, xs, t, row0: 0 };
        // the parts of the rows: (context, its surfaces)
        let parts: Option<[(Ctx, &Half); 2]> = hs.map(|(h, both)| {
            let t1 = h.rows;
            [(cx.part(h, 0, t1), &both[0]), (cx.part(h, t1, t - t1), &both[1])]
        });
        // decodes the next product's weights into a free surface and queues the products that use them: (graph, input, the values
        // of `inputs` and `aux` from which it is ready, results); the last product's number
        let mut product = |shape: usize,
                           parts: &[Part],
                           uses: &[(&Graph, &Surface, (u64, u64), &[Surface; 2])],
                           pending: &mut Vec<Pending>|
         -> Result<u64> {
            let last = *n + uses.len() as u64;
            *n = last;
            let slot = (0..SLOTS[shape]).min_by_key(|&i| last_use[shape][i]).unwrap_or(0);
            let free = last_use[shape][slot];
            let (w, (take, width)) = (&weights[shape][slot], Shape::ALL[shape].dims());
            let (after_in, after_aux) = starts.after(free);
            let waits = [(&runner.done, free), (&runner.inputs, after_in), (&runner.aux, after_aux)];
            let p = decode.submit_between(&waits, Some((&runner.weights, last)), |enc| {
                let mut to = 0;
                for p in parts {
                    let (words, _, _, nbits) = trellis(p.w)?;
                    let d = params.u32s(&[
                        p.row as u32,
                        (p.first / 128) as u32,
                        (p.w.k / 128) as u32,
                        (take / 128) as u32,
                        width as u32,
                    ])?;
                    let pipe =
                        s.pipes.decode.get(&nbits).ok_or_else(|| Error(format!("no decoder for {nbits} bits")))?;
                    enc.dispatch(
                        pipe,
                        &[words, at(&w.buf, if xw(s.rows) { to } else { to * take }), params.at(d)],
                        [p.rows, take / 128, 1],
                        [32, 4, 1],
                    )?;
                    to += p.rows;
                }
                Ok(())
            })?;
            pending.push(p);
            if let Some(k) = fail_after.as_mut() {
                if *k == 0 {
                    *fail_after = None;
                    return Err(Error("an injected failure while the products are queued".into()));
                }
                *k -= 1;
            }
            for (j, &(graph, x, x_ready, y)) in uses.iter().enumerate() {
                let n = last + 1 + j as u64 - uses.len() as u64;
                runner.push_after(n, x_ready, graph, x, w, y)?;
                starts.record(n, x_ready);
                *pushed = n;
            }
            // Never leave a future decode waiting on a product that failed to queue.
            last_use[shape][slot] = last;
            Ok(last)
        };
        let whole = |w| Part { w, row: 0, rows: w_n(w), first: 0 };
        fn w_n(w: &Linear) -> usize {
            w.n
        }
        let sc = &self.s;
        // the last products the layer before waits for: of the rows of each half (the same when its ffn took all rows)
        let mut after = [0u64; 2];
        let mut prev_split = false;
        // a layer whose start (its residual and norms, q / k / v / gate and attention of each half) the layer before already
        // made, interleaved with its ffn: the inputs of its o products
        let mut carry: Option<([(u64, u64); 2], Later)> = None;
        for (i, l) in self.layers.iter().enumerate() {
            let lp = &lps[i];
            let prev = i.checked_sub(1).map(|j| (&self.layers[j], &lps[j], j));
            // The ffn of the rows of a context from its input (ready at a value of `inputs`): gate and up in 3 pieces, the activation
            // and the inputs of down, down, the first two pieces of down into the sum. Its surfaces: the input, those of down, the
            // results (gate 0..2 then down 0..2, up 0..2); `own`: they hold only these rows. The 3 pieces of down.
            macro_rules! ffn {
                ($c:expr, $ready:expr, $xin:expr, $xd:expr, $ys:expr, $gp:expr, $own:expr) => {{
                    let (c, ready, xin, xd, ys, gp, own): (
                        &Ctx,
                        u64,
                        &Surface,
                        [&Surface; 3],
                        &[[Surface; 2]; 6],
                        &Graph,
                        bool,
                    ) = ($c, $ready, $xin, $xd, $ys, $gp, $own);
                    let mut up = [0; 3];
                    for (j, up) in up.iter_mut().enumerate() {
                        let part = |w| [Part { w, row: j * HIDDEN, rows: HIDDEN, first: 0 }];
                        product(0, &part(&l.ffn_gate), &[(gp, xin, (ready, 0), &ys[j])], pending)?;
                        *up = product(0, &part(&l.ffn_up), &[(gp, xin, (ready, 0), &ys[3 + j])], pending)?;
                    }
                    // Submit every input producer before queueing the down products. An error
                    // can then never leave a runner waiting for an input that was not submitted.
                    let first = *inputs;
                    *inputs += 3;
                    for (j, up) in up.iter().enumerate() {
                        let signal = Some((&runner.inputs, first + 1 + j as u64));
                        let p = gpu.submit_between(&[(&runner.done, *up)], signal, |enc| {
                            let (_, gs, _, _) = trellis(&l.ffn_gate)?;
                            let (_, us, _, _) = trellis(&l.ffn_up)?;
                            let d = params.u32s(&[0, (j * HIDDEN) as u32, INNER as u32, HIDDEN as u32])?;
                            let (g, u) = (&ys[j], &ys[3 + j]);
                            let args = [
                                (&g[0].buf).into(),
                                (&g[1].buf).into(),
                                (&u[0].buf).into(),
                                (&u[1].buf).into(),
                                c.steps(2),
                                gs,
                                us,
                                c.rows(&sc.ff_a, INNER),
                                params.at(d),
                            ];
                            enc.dispatch(&c.s.pipes.gate, &args, c.grid(HIDDEN), [16, 16, 1])?;
                            c.rotate(enc, &sc.ff_a, &l.ffn_down, 3 + j, j * HIDDEN, (&xd[j].buf).into())
                        })?;
                        pending.push(p);
                    }
                    let mut down = [0; 3];
                    for (j, down) in down.iter_mut().enumerate() {
                        let parts = [Part { w: &l.ffn_down, row: 0, rows: HIDDEN, first: j * HIDDEN }];
                        *down = product(0, &parts, &[(gp, xd[j], (first + 1 + j as u64, 0), &ys[j])], pending)?;
                    }
                    for (j, d) in down[..2].iter().enumerate() {
                        let p = gpu.submit_between(&[(&runner.done, *d)], None, |enc| {
                            self.ane_add(enc, c, sums, l, j, &ys[j], own)
                        })?;
                        pending.push(p);
                    }
                    down
                }};
            }
            // The start of the next layer (global) for half `h` of the rows once this layer's ffn of those rows is done
            // (`d2`: its last piece of down): their residual and the next norm with the rotation, q / k / v / gate of the half,
            // and its attention (the attention's queue, in slices; after the main queue's next input, so that it does not hold
            // the GPU from it). The inputs of its o.
            macro_rules! begin_half {
                ($h:expr, $d2:expr) => {{
                    let (h, d2): (usize, u64) = ($h, $d2);
                    let (Some(ps), Some(f)) = (&parts, fh) else {
                        return Err(Error("an interleaved start without the halves".into()));
                    };
                    let (next, nlp) = (&self.layers[i + 1], &lps[i + 1]);
                    let (c, hh) = (&ps[h].0, ps[h].1);
                    *inputs += 1;
                    let xr = *inputs;
                    let p = gpu.submit_between(&[(&runner.done, d2)], Some((&runner.inputs, xr)), |enc| {
                        self.ane_add(enc, c, sums, l, 2, &f[h].y[2], true)?;
                        let (pn, n, to) = (&l.post_ffn_norm, &next.input_norm, (&hh.x[0].buf).into());
                        c.norm_add_rotate(enc, (&sc.proj, pn), &sc.h, n, nlp, &next.q, 0, to)?;
                        if h == 1 {
                            // (both halves' residuals of this layer are complete)
                            self.ane_capture(enc, lp, i, t)?;
                        }
                        Ok(())
                    })?;
                    pending.push(p);
                    let qp = [whole(&next.q), whole(&next.gate), whole(&next.k), whole(&next.v)];
                    let g = &c.s.graphs;
                    let q = product(1, &qp, &[(&g[1], &hh.x[0], (xr, 0), &hh.qkvg)], pending)?;
                    let pos = nlp.span.pos0 + c.row0;
                    let attn = params.put(&self.attn_dims(kv, i + 1, c.t, pos))?;
                    let slices = self.attention_slices(kv, i + 1, pos, c.t)?;
                    *aux += 1;
                    let (ready, signal) = ((*inputs, *aux), *aux);
                    // submitted once the main queue's command it waits for is (this layer's second half's norms for the first
                    // half, the next layer's first half's norms for the second): never a wait for a command that may not come
                    let later: Later = Box::new(move |gate| {
                        let waits = [(&runner.done, q), (&runner.inputs, gate)];
                        aq.submit_between(&waits, Some((&runner.aux, signal)), |enc| {
                            self.ane_qkvg(enc, c, &hh.qkvg, next)?;
                            self.ane_attention(enc, kv, i + 1, nlp, attn, c.row0, c.t, &slices)?;
                            c.rotate(enc, &sc.ao, &next.o, 1, 0, (&hh.x[1].buf).into())
                        })
                    });
                    (ready, later)
                }};
            }
            // the input of the first product: the layer before ends in the same command buffer. Split by rows, each half
            // of the rows in a command buffer of its own: q / k / v / gate of the first half starts while the GPU does the second.
            let by_rows: Vec<Option<usize>> = match &parts {
                Some(_) => vec![Some(0), Some(1)],
                _ => vec![None],
            };
            let mut x_ready = [0; 2];
            let started = carry.is_some();
            for (b, part) in by_rows.iter().enumerate().filter(|_| !started) {
                *inputs += 1;
                x_ready[b] = *inputs;
                let last = b + 1 == by_rows.len();
                let wait = after[if part.is_some() { b } else { 1 }];
                let p = gpu.submit_between(&[(&runner.done, wait)], Some((&runner.inputs, *inputs)), |enc| {
                    // the rows' parts, each into its own input (one kernel over all rows when not split)
                    let rotate = |f: &dyn Fn(&Ctx, Arg) -> Result<()>| match (&parts, part) {
                        (Some(ps), Some(h)) => f(&ps[*h].0, (&ps[*h].1.x[0].buf).into()),
                        (Some(ps), None) => ps.iter().try_for_each(|(c, h)| f(c, (&h.x[0].buf).into())),
                        (None, _) => f(&cx, (&m.x[X[0]].buf).into()),
                    };
                    // the last piece of down of these rows (on the whole pass's graphs: its results are theirs)
                    let add = match (&parts, part) {
                        (Some(ps), Some(h)) => cx.part(s, ps[*h].0.row0, ps[*h].0.t),
                        _ => cx.part(s, 0, t),
                    };
                    match prev {
                        // the end of the layer before and the start of this one: its last piece of down, its residual with this
                        // layer's norm and the rotation for q in one kernel, then its features
                        Some((pl, plp, j)) => {
                            match (&parts, part, prev_split.then_some(fh).flatten()) {
                                // the layer before split its ffn: these rows' last piece of down is in their own surfaces
                                (Some(ps), Some(h), Some(f)) => {
                                    self.ane_add(enc, &ps[*h].0, sums, pl, 2, &f[*h].y[2], true)?
                                }
                                _ => self.ane_add(enc, &add, sums, pl, 2, &m.ffn[2], false)?,
                            }
                            rotate(&|c, to| {
                                let (pn, n) = (&pl.post_ffn_norm, &l.input_norm);
                                c.norm_add_rotate(enc, (&sc.proj, pn), &sc.h, n, lp, &l.q, 0, to)
                            })?;
                            if last {
                                self.ane_capture(enc, plp, j, t)?;
                            }
                            Ok(())
                        }
                        None => {
                            if b == 0 {
                                self.encode_embed(enc, t, embed)?;
                            }
                            rotate(&|c, to| c.norm_rotate(enc, &sc.h, &l.input_norm, lp, &l.q, 0, to))
                        }
                    }
                })?;
                pending.push(p);
            }
            let ready = x_ready[by_rows.len() - 1];
            let ready = match &parts {
                None if started => return Err(Error("a layer started by the one before in a pass not split".into())),
                None => {
                    let qkvg = m.qkvg.as_ref().ok_or_else(|| Error("no surfaces for q / k / v / gate".into()))?;
                    let q = product(
                        1,
                        &[whole(&l.q), whole(&l.gate), whole(&l.k), whole(&l.v)],
                        &[(&s.graphs[1], &m.x[X[0]], (ready, 0), qkvg)],
                        pending,
                    )?;
                    // attention, then the input of o
                    *inputs += 1;
                    let ready = *inputs;
                    let p = gpu.submit_between(&[(&runner.done, q)], Some((&runner.inputs, ready)), |enc| {
                        self.ane_qkvg(enc, &cx, qkvg, l)?;
                        self.ane_attention(enc, kv, i, lp, lp.attn, 0, t, &[])?;
                        cx.rotate(enc, &sc.ao, &l.o, 1, 0, (&m.x[X[1]].buf).into())
                    })?;
                    pending.push(p);
                    let o = product(2, &[whole(&l.o)], &[(&s.graphs[2], &m.x[X[1]], (ready, 0), &m.ffn[3])], pending)?;
                    *inputs += 1;
                    let ready = *inputs;
                    let p = gpu.submit_between(&[(&runner.done, o)], Some((&runner.inputs, ready)), |enc| {
                        cx.store(enc, &m.ffn[3], 0, 1, &l.o, &sc.proj)?;
                        let (h, w) = (&l.pre_ffn_norm, &l.ffn_gate);
                        cx.norm_add_rotate(
                            enc,
                            (&sc.proj, &l.post_attn_norm),
                            &sc.h,
                            h,
                            lp,
                            w,
                            2,
                            (&m.x[X[2]].buf).into(),
                        )
                    })?;
                    pending.push(p);
                    ready
                }
                Some(ps) => {
                    let g = &ps[0].0.s.graphs;
                    let pos0 = lp.span.pos0;
                    // a global layer far into the context: its ffn in halves, and also the ffn of the
                    // layer before it, with its start interleaved
                    let ffn_at = |k: usize| fh.is_some() && !self.cfg.sliding[k] && pos0 >= FFN_SPLIT_FROM;
                    let interleave = i + 1 < self.layers.len() && ffn_at(i + 1);
                    // the second half's attention of a layer whose ffn is in halves: submitted after the first half's norms
                    let mut b2_later: Option<Later> = None;
                    let o_ready = match carry.take() {
                        Some((o, later)) => {
                            b2_later = Some(later);
                            o
                        }
                        None => {
                            // q / k / v / gate of the first half, of the second; the attention of the first beside the second's
                            let ready = x_ready;
                            let uses = [0, 1].map(|j| (&g[1], &ps[j].1.x[0], (ready[j], 0), &ps[j].1.qkvg));
                            let q =
                                product(1, &[whole(&l.q), whole(&l.gate), whole(&l.k), whole(&l.v)], &uses, pending)?;
                            // the inputs of o: on `inputs` from the main queue, or on `aux` from the attention's own queue (far into the context; two
                            // queues never raise one event)
                            let mut o_ready = [(0, 0); 2];
                            // this layer's ffn in halves: the second half's attention in slices of SLICE rows, after the first
                            // half's norms (they come right after o1 and would else wait behind it for the GPU)
                            let ffn_here = ffn_at(i);
                            for (j, (c, h)) in ps.iter().enumerate() {
                                let attn = params.put(&self.attn_dims(kv, i, c.t, pos0 + c.row0))?;
                                let slices = if ffn_here {
                                    self.attention_slices(kv, i, pos0 + c.row0, c.t)?
                                } else {
                                    Vec::new()
                                };
                                let signal = if long {
                                    *aux += 1;
                                    o_ready[j] = (*inputs, *aux);
                                    (&runner.aux, *aux)
                                } else {
                                    *inputs += 1;
                                    o_ready[j] = (*inputs, 0);
                                    (&runner.inputs, *inputs)
                                };
                                let later: Later = Box::new(move |gate| {
                                    let waits = [(&runner.done, q - 1 + j as u64), (&runner.inputs, gate)];
                                    aq.submit_between(&waits, Some(signal), |enc| {
                                        self.ane_qkvg(enc, c, &h.qkvg, l)?;
                                        self.ane_attention(enc, kv, i, lp, attn, c.row0, c.t, &slices)?;
                                        c.rotate(enc, &sc.ao, &l.o, 1, 0, (&h.x[1].buf).into())
                                    })
                                });
                                match ffn_here && j == 1 {
                                    true => b2_later = Some(later),
                                    false => pending.push(later(0)?),
                                }
                            }
                            o_ready
                        }
                    };
                    // the ffn of a global layer far into the context in halves: o1 and the first half's ffn beside the
                    // second half's attention (its own queue), then o2 and the second half's ffn. It also splits the ffn of
                    // the layer before a global one and starts the global layer's half as soon as this layer's half is done: its
                    // first half's attention runs beside this layer's second half's ffn.
                    if let (Some(f), true) = (fh, ffn_at(i) || interleave) {
                        let mut downs = [[0u64; 3]; 2];
                        let mut next = [(0u64, 0u64); 2];
                        let mut b1_next: Option<Later> = None;
                        for (h, (c, hh)) in ps.iter().enumerate() {
                            let o = product(2, &[whole(&l.o)], &[(&g[2], &hh.x[1], o_ready[h], &hh.o)], pending)?;
                            if h == 1 && interleave {
                                let (ready, later) = begin_half!(0, downs[0][2]);
                                next[0] = ready;
                                b1_next = Some(later);
                            }
                            *inputs += 1;
                            let ready = *inputs;
                            let p = gpu.submit_between(&[(&runner.done, o)], Some((&runner.inputs, ready)), |enc| {
                                c.store(enc, &hh.o, 0, 1, &l.o, &sc.proj)?;
                                let (hn, w, to) = (&l.pre_ffn_norm, &l.ffn_gate, (&f[h].x[0].buf).into());
                                c.norm_add_rotate(enc, (&sc.proj, &l.post_attn_norm), &sc.h, hn, lp, w, 2, to)
                            })?;
                            pending.push(p);
                            // the attention that runs after these norms: this layer's second half's, the next layer's first half's
                            if let Some(later) = if h == 0 { b2_later.take() } else { b1_next.take() } {
                                pending.push(later(ready)?);
                            }
                            let xd = [&f[h].x[1], &f[h].x[2], &f[h].x[3]];
                            downs[h] = ffn!(c, ready, &f[h].x[0], xd, &f[h].y, &g[0], true);
                        }
                        if interleave {
                            let (ready, later) = begin_half!(1, downs[1][2]);
                            next[1] = ready;
                            carry = Some((next, later));
                        }
                        after = [downs[0][2], downs[1][2]];
                        prev_split = true;
                        continue;
                    }
                    // o of the first half beside the attention of the second, then of the second beside the first's norms
                    let uses = [0, 1].map(|j| (&g[2], &ps[j].1.x[1], o_ready[j], &ps[j].1.o));
                    let o = product(2, &[whole(&l.o)], &uses, pending)?;
                    *inputs += 1;
                    let ready = *inputs;
                    for (j, (c, h)) in ps.iter().enumerate() {
                        // the ffn's input when both halves have theirs (one queue: the second after the first)
                        let signal = if j == 1 { Some((&runner.inputs, ready)) } else { None };
                        let p = gpu.submit_between(&[(&runner.done, o - 1 + j as u64)], signal, |enc| {
                            c.store(enc, &h.o, 0, 1, &l.o, &sc.proj)?;
                            let (hn, w) = (&l.pre_ffn_norm, &l.ffn_gate);
                            let to = c.codes(&m.x[X[2]], HIDDEN);
                            c.norm_add_rotate(enc, (&sc.proj, &l.post_attn_norm), &sc.h, hn, lp, w, 2, to)
                        })?;
                        pending.push(p);
                    }
                    ready
                }
            };
            let xd = [&m.x[X[3]], &m.x[X[4]], &m.x[X[5]]];
            let down = ffn!(&cx, ready, &m.x[X[2]], xd, &m.ffn, &s.graphs[0], false);
            after = [down[2]; 2];
            prev_split = false;
        }
        let (Some(l), Some(lp)) = (self.layers.last(), lps.last()) else { return Ok(()) };
        let p = gpu.submit_between(&[(&runner.done, after[1])], None, |enc| {
            // the last piece of down of each half's own surfaces when the last layer split its ffn, else of all rows
            let adds: Vec<(&Ctx, &[Surface; 2], bool)> = match (&parts, prev_split.then_some(fh).flatten()) {
                (Some(ps), Some(f)) => vec![(&ps[0].0, &f[0].y[2], true), (&ps[1].0, &f[1].y[2], true)],
                _ => vec![(&cx, &m.ffn[2], false)],
            };
            self.ane_finish(enc, &adds, sums, l, lp, self.layers.len() - 1, t)?;
            match head {
                Some(hp) => self.encode_head(enc, t, hp),
                None => Ok(()),
            }
        })?;
        pending.push(p);
        Ok(())
    }
}
