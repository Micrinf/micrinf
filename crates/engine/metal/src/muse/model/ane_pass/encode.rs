//! The encoding of a Neural Engine pass (see the parent module): the products in the Neural Engine's order and the GPU's
//! command buffers around them, on the main queue and the decoding queue.
use super::*;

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
            xs,
            sums,
            n,
            inputs,
            pushed,
            fail_after,
            ..
        } = a;
        let (params, gpu) = (&self.params, &self.gpu);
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
        let cx = Ctx { params, s, m, xs, t };
        // decodes the next product's weights into a free surface and queues the product
        let mut product = |shape: usize,
                           parts: &[Part],
                           x: usize,
                           x_ready: u64,
                           y: &[Surface; 2],
                           pending: &mut Vec<Pending>|
         -> Result<u64> {
            *n += 1;
            let slot = (0..SLOTS[shape]).min_by_key(|&i| last_use[shape][i]).unwrap_or(0);
            let free = last_use[shape][slot];
            let (w, (take, width)) = (&weights[shape][slot], Shape::ALL[shape].dims());
            let waits = [(&runner.done, free), (&runner.inputs, starts.after(free))];
            pending.push(decode.submit_between(&waits, Some((&runner.weights, *n)), |enc| {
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
            })?);
            if let Some(k) = fail_after.as_mut() {
                if *k == 0 {
                    *fail_after = None;
                    return Err(Error("an injected failure while the products are queued".into()));
                }
                *k -= 1;
            }
            runner.push(*n, x_ready, &s.graphs[shape], &m.x[X[x]], w, y)?;
            starts.record(*n, x_ready);
            // Never leave a future decode waiting on a product that failed to queue.
            last_use[shape][slot] = *n;
            *pushed = *n;
            Ok(*n)
        };
        let whole = |w| Part { w, row: 0, rows: w_n(w), first: 0 };
        fn w_n(w: &Linear) -> usize {
            w.n
        }
        let sc = &self.s;
        let mut after = 0; // the last product the layer before waits for
        for (i, l) in self.layers.iter().enumerate() {
            let lp = &lps[i];
            let prev = i.checked_sub(1).map(|j| (&self.layers[j], &lps[j], j));
            // the input of the first product: the layer before ends in the same command buffer
            *inputs += 1;
            let ready = *inputs;
            pending.push(gpu.submit_between(&[(&runner.done, after)], Some((&runner.inputs, ready)), |enc| {
                match prev {
                    // the end of the layer before and the start of this one: its last piece of down, its residual with this
                    // layer's norm and the rotation for q in one kernel, then its features
                    Some((pl, plp, j)) => {
                        self.ane_add(enc, &cx, sums, pl, 2)?;
                        cx.norm_add_rotate(enc, (&sc.proj, &pl.post_ffn_norm), &sc.h, &l.input_norm, lp, &l.q, 0)?;
                        self.ane_capture(enc, plp, j, t)
                    }
                    None => {
                        self.encode_embed(enc, t, embed)?;
                        cx.norm_rotate(enc, &sc.h, &l.input_norm, lp, &l.q, 0)
                    }
                }
            })?);
            let q = product(1, &[whole(&l.q), whole(&l.gate), whole(&l.k), whole(&l.v)], 0, ready, &m.qkvg, pending)?;
            // attention, then the input of o
            *inputs += 1;
            let ready = *inputs;
            pending.push(gpu.submit_between(&[(&runner.done, q)], Some((&runner.inputs, ready)), |enc| {
                cx.store(enc, &m.qkvg, 0, 0, &l.q, &sc.q)?;
                cx.store(enc, &m.qkvg, ATTENTION_WIDTH, 0, &l.gate, &sc.g)?;
                cx.store(enc, &m.qkvg, 2 * ATTENTION_WIDTH, 0, &l.k, &sc.k)?;
                cx.store(enc, &m.qkvg, 2 * ATTENTION_WIDTH + KV_WIDTH, 0, &l.v, &sc.v)?;
                self.ane_attention(enc, kv, i, lp, t)?;
                cx.rotate(enc, &sc.ao, &l.o, 1, 0)
            })?);
            let o = product(2, &[whole(&l.o)], 1, ready, &m.ffn[3], pending)?;
            *inputs += 1;
            let ready = *inputs;
            pending.push(gpu.submit_between(&[(&runner.done, o)], Some((&runner.inputs, ready)), |enc| {
                cx.store(enc, &m.ffn[3], 0, 1, &l.o, &sc.proj)?;
                cx.norm_add_rotate(enc, (&sc.proj, &l.post_attn_norm), &sc.h, &l.pre_ffn_norm, lp, &l.ffn_gate, 2)
            })?);
            let mut up = [0; 3];
            for (j, up) in up.iter_mut().enumerate() {
                let part = |w| [Part { w, row: j * HIDDEN, rows: HIDDEN, first: 0 }];
                product(0, &part(&l.ffn_gate), 2, ready, &m.ffn[j], pending)?;
                *up = product(0, &part(&l.ffn_up), 2, ready, &m.ffn[3 + j], pending)?;
            }
            // Submit every input producer before queueing the down products. An error
            // can then never leave a runner waiting for an input that was not submitted.
            let first = *inputs;
            *inputs += 3;
            for (j, up) in up.iter().enumerate() {
                pending.push(gpu.submit_between(
                    &[(&runner.done, *up)],
                    Some((&runner.inputs, first + 1 + j as u64)),
                    |enc| {
                        let (_, gs, _, _) = trellis(&l.ffn_gate)?;
                        let (_, us, _, _) = trellis(&l.ffn_up)?;
                        let d = params.u32s(&[0, (j * HIDDEN) as u32, INNER as u32, HIDDEN as u32])?;
                        let (g, u) = (&m.ffn[j], &m.ffn[3 + j]);
                        let args = [
                            (&g[0].buf).into(),
                            (&g[1].buf).into(),
                            (&u[0].buf).into(),
                            (&u[1].buf).into(),
                            (&xs[2]).into(),
                            gs,
                            us,
                            (&sc.ff_a).into(),
                            params.at(d),
                        ];
                        enc.dispatch(&s.pipes.gate, &args, cx.grid(HIDDEN), [16, 16, 1])?;
                        cx.rotate(enc, &sc.ff_a, &l.ffn_down, 3 + j, j * HIDDEN)
                    },
                )?);
            }
            let mut down = [0; 3];
            for (j, down) in down.iter_mut().enumerate() {
                let parts = [Part { w: &l.ffn_down, row: 0, rows: HIDDEN, first: j * HIDDEN }];
                *down = product(0, &parts, 3 + j, first + 1 + j as u64, &m.ffn[j], pending)?;
            }
            for (j, d) in down[..2].iter().enumerate() {
                pending
                    .push(gpu.submit_between(&[(&runner.done, *d)], None, |enc| self.ane_add(enc, &cx, sums, l, j))?);
            }
            after = down[2];
        }
        let (Some(l), Some(lp)) = (self.layers.last(), lps.last()) else { return Ok(()) };
        pending.push(gpu.submit_between(&[(&runner.done, after)], None, |enc| {
            self.ane_finish(enc, &cx, sums, l, lp, self.layers.len() - 1, t)?;
            match head {
                Some(hp) => self.encode_head(enc, t, hp),
                None => Ok(()),
            }
        })?);
        Ok(())
    }
}
