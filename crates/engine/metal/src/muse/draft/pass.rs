//! The draft's passes: the context rows of committed target positions, and the block pass that proposes drafts (with
//! the target's head and the selector's walk).
use super::*;

impl Draft {
    /// Appends the context rows of `rows` committed target positions (`pos0..`): their captured features are the
    /// first `rows` rows of `feats` (`model.features()`).
    pub fn push_context(&mut self, model: &mut Model, feats: &Buffer, rows: usize, pos0: usize) -> Result<()> {
        self.push_context_from(model, feats.into(), rows, pos0)
    }

    /// [`Draft::push_context`] with the features from `feats` on (a row of a merged pass: [`Model::feature_row`]).
    pub fn push_context_from(&mut self, model: &mut Model, feats: Arg, rows: usize, pos0: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (cfg, s) = (&self.cfg, &self.s);
        let (pipes, params) = (&model.pipes, &mut model.params);
        params.reset();
        let eps = params.f32s(&[cfg.eps])?;
        let dn = params.u32s(&[rows as u32, 0, cfg.hidden as u32, 0])?;
        let qk = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos0 as u32, self.slots as u32, 0, cfg.kv_heads as u32] {
                bytes.extend(x.to_le_bytes());
            }
            for x in [cfg.eps, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            params.put(&bytes)?
        };
        model
            .gpu
            .run_concurrent(|enc| {
                self.fc.apply(enc, pipes, params, feats, (&s.cx).into(), rows, false)?;
                enc.barrier();
                enc.dispatch(
                    &pipes.rms_norm,
                    &[(&s.cx).into(), (&self.hidden_norm).into(), (&s.cn).into(), params.at(dn), params.at(eps)],
                    [rows * 256, 1, 1],
                    [256, 1, 1],
                )
                .map_err(|e| Error(e.0))?;
                enc.barrier();
                for l in &self.layers {
                    l.k.apply(enc, pipes, params, (&s.cn).into(), (&s.ck).into(), rows, false)?;
                    l.v.apply(enc, pipes, params, (&s.cn).into(), (&s.cv).into(), rows, false)?;
                    enc.barrier();
                    enc.dispatch(
                        &pipes.draft_qk,
                        &[
                            (&s.ck).into(),
                            (&s.ck).into(),
                            (&s.cv).into(),
                            (&l.q_norm).into(),
                            (&l.k_norm).into(),
                            (&l.kcache).into(),
                            (&l.vcache).into(),
                            params.at(qk),
                        ],
                        [rows * 128, cfg.kv_heads, 1],
                        [128, 1, 1],
                    )
                    .map_err(|e| Error(e.0))?;
                    enc.barrier();
                }
                Ok(())
            })
            .map_err(|e| Error(e.0))?;
        self.restore(pos0);
        self.ctx_len = pos0 + rows;
        self.ctx_start = self.ctx_start.max(self.ctx_len.saturating_sub(self.slots));
        Ok(())
    }

    /// One block pass for `anchor` at position `pos` (the context must reach `pos - 1`): the first `drafts` drafted
    /// tokens.
    pub fn propose(&mut self, model: &mut Model, anchor: u32, pos: usize, drafts: usize) -> Result<Proposal> {
        let rows = drafts + 1;
        self.restore(pos);
        self.ctx_start = self.ctx_start.max((pos + rows).saturating_sub(self.slots));
        // Keep the original window on an intact prefix, including the first block.
        let window = if self.ctx_start == 0 { self.cfg.window } else { self.cfg.window.min(pos + 1 - self.ctx_start) };
        self.anchor = anchor;
        let (cfg, s) = (&self.cfg, &self.s);
        let h = cfg.hidden;
        let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let groups = h / cfg.conv_group;
        // SAFETY: the GPU is idle (every pass is waited for); no other view of the buffer
        unsafe {
            let t = s.tokens.as_mut_slice::<u32>();
            t[0] = anchor;
            t[1..rows].fill(cfg.mask_token);
        }
        let (pipes, params) = (&model.pipes, &mut model.params);
        params.reset();
        let eps = params.f32s(&[cfg.eps])?;
        let dh = params.u32s(&[rows as u32, 0, h as u32, 0])?;
        let draw = params.u32s(&[rows as u32, 0, h as u32, 1])?;
        let dconv = |p: &mut Params, side: u32, acc: u32| {
            p.u32s(&[
                rows as u32,
                h as u32,
                cfg.conv_group as u32,
                groups as u32,
                side,
                BLOCK as u32,
                acc,
                (2 * TAPS * groups) as u32,
            ])
        };
        let (c0, c1, c0a, c1a) =
            (dconv(params, 0, 0)?, dconv(params, 1, 1)?, dconv(params, 0, 0)?, dconv(params, 1, 1)?);
        let qk = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos as u32, self.slots as u32, cfg.heads as u32, cfg.kv_heads as u32] {
                bytes.extend(x.to_le_bytes());
            }
            for x in [cfg.eps, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            params.put(&bytes)?
        };
        let at = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos as u32, window as u32, self.slots as u32, cfg.heads as u32, cfg.kv_heads as u32]
            {
                bytes.extend(x.to_le_bytes());
            }
            for x in [(cfg.head_dim as f32).powf(-0.5), cfg.eps, 1.0f32, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(3u32.to_le_bytes());
            params.put(&bytes)?
        };
        let nff = params.u32s(&[(rows * cfg.inter) as u32])?;
        let model_gpu = &model.gpu;
        // the raw embedding rows (the table's three tensors in the order of the kernels' arguments)
        let (embed_pipe, [e0, e1, e2]) = match &model.embed.fmt {
            crate::muse::weights::Format::Trellis { words, scale, signs, .. } => {
                let t = pipes.trellis.as_ref().ok_or_else(|| Error("no trellis pipelines".into()))?;
                (&t.embed, [words.arg(), scale.arg(), signs.arg()])
            }
            _ => return Err(Error("the embedding must be trellis codes".into())),
        };
        let on = |st: &str| self.only.get().is_none_or(|o| o == st);
        let ran = model_gpu
            .run_concurrent(|enc| {
                let e = |x: Result<()>| x;
                if on("embed") {
                    e(enc.dispatch(
                        embed_pipe,
                        &[(&s.tokens).into(), e0, e1, e2, (&s.x).into(), params.at(draw), params.at(eps)],
                        [rows * 256, 1, 1],
                        [256, 1, 1],
                    ))?;
                }
                // concurrent encoding: a barrier before every kernel that reads what the one before it wrote (q, k, v and gate, up are independent)
                enc.barrier();
                let norm = |st: &str, w: &Buffer, x: &Buffer, out: &Buffer, params: &Params| -> Result<()> {
                    if !on(st) {
                        return Ok(());
                    }
                    e(enc.dispatch(
                        &pipes.rms_norm,
                        &[x.into(), w.into(), out.into(), params.at(dh), params.at(eps)],
                        [rows * 256, 1, 1],
                        [256, 1, 1],
                    ))?;
                    enc.barrier();
                    Ok(())
                };
                let conv = |x: &Buffer,
                            base: &crate::muse::weights::Slice,
                            out: &Buffer,
                            d: usize,
                            params: &Params|
                 -> Result<()> {
                    if !on("conv") {
                        return Ok(());
                    }
                    let args: [Arg; 5] = [x.into(), (&s.coef).into(), base.arg(), out.into(), params.at(d)];
                    e(enc.dispatch(&pipes.grouped_conv, &args, [(rows * h).next_multiple_of(256), 1, 1], [256, 1, 1]))?;
                    enc.barrier();
                    Ok(())
                };
                let _ = (qd, kd);
                for l in &self.layers {
                    // attention
                    norm("norm", &l.input_norm, &s.x, &s.xn, params)?;
                    if on("coef") {
                        l.attn_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.xn, &l.attn_base, &s.a, c0, params)?;
                    if on("qkv") {
                        l.q.apply(enc, pipes, params, (&s.a).into(), (&s.q).into(), rows, false)?;
                        l.k.apply(enc, pipes, params, (&s.a).into(), (&s.k).into(), rows, false)?;
                        l.v.apply(enc, pipes, params, (&s.a).into(), (&s.v).into(), rows, false)?;
                    }
                    enc.barrier();
                    if on("prep") {
                        e(enc.dispatch(
                            &pipes.draft_qk,
                            &[
                                (&s.q).into(),
                                (&s.k).into(),
                                (&s.v).into(),
                                (&l.q_norm).into(),
                                (&l.k_norm).into(),
                                (&l.kcache).into(),
                                (&l.vcache).into(),
                                params.at(qk),
                            ],
                            [rows * 128, cfg.heads + cfg.kv_heads, 1],
                            [128, 1, 1],
                        ))?;
                    }
                    enc.barrier();
                    if on("attn") {
                        e(crate::muse::attention::attention(
                            enc,
                            pipes,
                            params,
                            (
                                (&s.q).into(),
                                (&l.kcache).into(),
                                (&l.vcache).into(),
                                (&s.q).into(),
                                (&s.ao).into(),
                                &s.part,
                            ),
                            [(&l.kcache).into(), (&l.kcache).into(), (&l.vcache).into(), (&l.vcache).into()],
                            crate::muse::kv::KvMode::Bf16,
                            at,
                            rows,
                            cfg.heads,
                            cfg.kv_heads,
                        ))?;
                    }
                    enc.barrier();
                    if on("o") {
                        l.o.apply(enc, pipes, params, (&s.ao).into(), (&s.proj).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.proj, &l.attn_base.at(TAPS * h * 2), &s.x, c1, params)?;
                    // mlp
                    norm("norm", &l.post_norm, &s.x, &s.xn, params)?;
                    if on("coef") {
                        l.mlp_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.xn, &l.mlp_base, &s.a, c0a, params)?;
                    if on("gate_up") {
                        l.gate.apply(enc, pipes, params, (&s.a).into(), (&s.ff_g).into(), rows, false)?;
                        l.up.apply(enc, pipes, params, (&s.a).into(), (&s.ff_u).into(), rows, false)?;
                    }
                    enc.barrier();
                    if on("silu") {
                        e(enc.dispatch(
                            &pipes.silu_mul,
                            &[(&s.ff_g).into(), (&s.ff_u).into(), (&s.ff_a).into(), params.at(nff)],
                            [(rows * cfg.inter).next_multiple_of(256), 1, 1],
                            [256, 1, 1],
                        ))?;
                    }
                    enc.barrier();
                    if on("down") {
                        l.down.apply(enc, pipes, params, (&s.ff_a).into(), (&s.proj).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.proj, &l.mlp_base.at(TAPS * h * 2), &s.x, c1a, params)?;
                }
                norm("final_norm", &self.norm, &s.x, &s.xn, params)?;
                Ok(())
            })
            .map_err(|e| Error(e.0))?;
        self.gpu_s += ran.seconds;
        if self.only.get().is_some() {
            return Ok(Proposal { tokens: vec![], alts: vec![] });
        }
        self.select(model, rows)
    }

    /// The head over the drafted rows (rows 1.. of the block), their top candidates, and the selector's walk.
    fn select(&mut self, model: &mut Model, rows: usize) -> Result<Proposal> {
        let n = rows - 1;
        let (cfg, s) = (&self.cfg, &self.s);
        let (pipes, params) = (&model.pipes, &mut model.params);
        let first = Arg { buf: &s.xn, offset: cfg.hidden * 2 };
        let ran = model
            .gpu
            .run_concurrent(|enc| {
                model.head.apply(enc, pipes, params, first, (&s.logits).into(), n, true)?;
                self.hproj.apply(enc, pipes, params, first, (&s.sel).into(), n, false)
            })
            .map_err(|e| Error(e.0))?;
        self.head_s = ran.seconds;
        self.gpu_s += ran.seconds;
        let vocab = model.cfg.vocab;
        // SAFETY: the pass that wrote the buffers has completed
        let (logits, sel) = unsafe { (s.logits.as_slice::<f32>(), s.sel.as_slice::<u16>()) };
        let (k, r) = (cfg.top_k, cfg.rank);
        let mut lat = Lattice::default();
        for i in 0..n {
            let row = &logits[i * vocab..(i + 1) * vocab];
            // the k best (value, id), sorted descending
            let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
            let mut floor = f32::NEG_INFINITY;
            for (id, &v) in row.iter().enumerate() {
                if v > floor || best.len() < k {
                    let at = best.partition_point(|&(b, _)| b >= v);
                    best.insert(at, (v, id as u32));
                    if best.len() > k {
                        best.pop();
                    }
                    if best.len() == k {
                        floor = best[k - 1].0;
                    }
                }
            }
            lat.cands.push(best);
            lat.proj.push((0..r).map(|j| f32::from_bits((sel[i * r + j] as u32) << 16)).collect());
        }
        let (mut prev, mut out, mut alts) = (self.anchor, Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let best = &lat.cands[i];
            let (mut top, mut top_score) = (best[0].1, f32::NEG_INFINITY);
            let (mut second, mut second_score) = (best[0].1, f32::NEG_INFINITY);
            for (&(_, c), x) in best.iter().zip(self.scores(&lat, i, prev)?) {
                if x > top_score {
                    (second, second_score) = (top, top_score);
                    (top, top_score) = (c, x);
                } else if x > second_score {
                    (second, second_score) = (c, x);
                }
            }
            alts.push(second);
            out.push(top);
            prev = top;
        }
        self.lattice = lat;
        Ok(Proposal { tokens: out, alts })
    }
}
