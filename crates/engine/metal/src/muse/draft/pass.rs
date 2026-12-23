//! The draft's passes: the context rows of committed target positions, and the block pass that proposes drafts (with
//! the target's head and the selector's walk).
//!
//! Both take several conversations at once (merged passes of several sequences): the products, norms, embedding and
//! activation run over all rows in one pass (the draft's weights and the target's head are read once), the convolution
//! over a block's rows, the context writes and the attention per conversation, on its own rows and its own context.
//! A row gets the bits it gets in a pass of its own conversation: the products give a row the same result for any
//! number of rows up to a tile, the rest is per row or per conversation. One conversation is the case of one part.
//!
//! Each pass is planned (its parameter slots, the bookkeeping of the contexts) before it is encoded.
use super::*;
use crate::device::gpu::Encoder;

/// One conversation's block in [`Draft::propose_blocks`]: its context, its last token (`anchor`, at position `pos`;
/// the context must reach `pos - 1`) and how many tokens to draft after it.
pub struct Block<'a> {
    pub ctx: &'a mut Context,
    pub anchor: u32,
    pub pos: usize,
    pub drafts: usize,
}

/// One conversation's context rows in [`Draft::push_rows`]: rows `row0 .. row0 + rows` of the features, at positions
/// `pos0 ..` of its context.
pub struct ContextRows<'a> {
    pub ctx: &'a mut Context,
    pub row0: usize,
    pub rows: usize,
    pub pos0: usize,
}

/// The parameter slot of a context write or an attention: `[rows, pos, (window,) slots, heads, kv_heads]`, then floats,
/// then `flags`.
fn dims(params: &Params, ints: &[usize], floats: &[f32], flags: u32) -> Result<usize> {
    let mut bytes = Vec::new();
    for &x in ints {
        bytes.extend((x as u32).to_le_bytes());
    }
    for x in floats {
        bytes.extend(x.to_le_bytes());
    }
    bytes.extend(flags.to_le_bytes());
    params.put(&bytes)
}

/// Row `r` of a scratch buffer whose rows are `width` bytes.
fn row(b: &Buffer, r: usize, width: usize) -> Arg<'_> {
    Arg { buf: b, offset: r * width }
}

/// Where a context pass writes one part's rows: its context's rings, its first row of the features, its rows.
type Rows<'a> = (&'a [(Buffer, Buffer)], usize, usize);

/// The parameter slots of a context pass.
struct PushPlan {
    eps: usize,
    dn: usize,
    /// per part: its context write
    qk: Vec<usize>,
}

/// The parameter slots of a block pass, and each block's first row.
struct BlockPlan {
    row0: Vec<usize>,
    total: usize,
    eps: usize,
    dh: usize,
    draw: usize,
    nff: usize,
    /// per block: its convolutions (attention in, out; mlp in, out), context write and attention
    per: Vec<([usize; 4], usize, usize)>,
}

impl Draft {
    /// Appends the context rows of `rows` committed target positions (`pos0..`): their captured features are the
    /// first `rows` rows of `feats` (`model.features()`).
    pub fn push_context(&mut self, model: &mut Model, feats: &Buffer, rows: usize, pos0: usize) -> Result<()> {
        self.push_context_from(model, feats.into(), rows, pos0)
    }

    /// [`Draft::push_context`] with the features from `feats` on.
    pub fn push_context_from(&mut self, model: &mut Model, feats: Arg, rows: usize, pos0: usize) -> Result<()> {
        let mut own = self.take_context();
        let r = self.push_rows(model, feats, rows, &mut [ContextRows { ctx: &mut own, row0: 0, rows, pos0 }]);
        self.put_context(own);
        r
    }

    /// The context rows of several conversations from one pass's features: `feats` holds `total` rows, each of
    /// `parts` takes its own of them into its own context.
    pub fn push_rows(&mut self, model: &mut Model, feats: Arg, total: usize, parts: &mut [ContextRows]) -> Result<()> {
        let mut parts: Vec<&mut ContextRows> = parts.iter_mut().filter(|p| p.rows > 0).collect();
        if parts.is_empty() {
            return Ok(());
        }
        model.params.reset();
        let plan = self.plan_push(&model.params, total, &parts)?;
        let m: &Model = model;
        {
            let to: Vec<Rows> = parts.iter().map(|p| (&p.ctx.rings[..], p.row0, p.rows)).collect();
            m.gpu.run_concurrent(|enc| self.encode_push(enc, m, feats, total, &to, &plan)).map_err(|e| Error(e.0))?;
        }
        self.settle_push(&mut parts);
        Ok(())
    }

    fn plan_push(&self, params: &Params, total: usize, parts: &[&mut ContextRows]) -> Result<PushPlan> {
        if parts.iter().any(|p| p.row0 + p.rows > total) || total > CHUNK {
            return Err(Error(format!("context rows beyond the {total} rows of the features")));
        }
        let cfg = &self.cfg;
        let eps = params.f32s(&[cfg.eps])?;
        let dn = params.u32s(&[total as u32, 0, cfg.hidden as u32, 0])?;
        let mut qk = Vec::with_capacity(parts.len());
        for p in parts {
            qk.push(dims(params, &[p.rows, p.pos0, self.slots, 0, cfg.kv_heads], &[cfg.eps, cfg.theta], 0)?);
        }
        Ok(PushPlan { eps, dn, qk })
    }

    fn encode_push(
        &self,
        enc: &Encoder,
        model: &Model,
        feats: Arg,
        total: usize,
        parts: &[Rows],
        plan: &PushPlan,
    ) -> Result<()> {
        let (cfg, s) = (&self.cfg, &self.s);
        let kd = cfg.kv_heads * cfg.head_dim * 2;
        let (pipes, params) = (&model.pipes, &model.params);
        self.fc.apply(enc, pipes, params, feats, (&s.cx).into(), total, false)?;
        enc.barrier();
        enc.dispatch(
            &pipes.rms_norm,
            &[(&s.cx).into(), (&self.hidden_norm).into(), (&s.cn).into(), params.at(plan.dn), params.at(plan.eps)],
            [total * 256, 1, 1],
            [256, 1, 1],
        )
        .map_err(|e| Error(e.0))?;
        enc.barrier();
        for (li, l) in self.layers.iter().enumerate() {
            l.k.apply(enc, pipes, params, (&s.cn).into(), (&s.ck).into(), total, false)?;
            l.v.apply(enc, pipes, params, (&s.cn).into(), (&s.cv).into(), total, false)?;
            enc.barrier();
            for (&(rings, row0, rows), &d) in parts.iter().zip(&plan.qk) {
                let (kc, vc) = &rings[li];
                let k = Arg { buf: &s.ck, offset: row0 * kd };
                let v = Arg { buf: &s.cv, offset: row0 * kd };
                let args = [k, k, v, (&l.q_norm).into(), (&l.k_norm).into(), kc.into(), vc.into(), params.at(d)];
                enc.dispatch(&pipes.draft_qk, &args, [rows * 128, cfg.kv_heads, 1], [128, 1, 1])
                    .map_err(|e| Error(e.0))?;
            }
            enc.barrier();
        }
        Ok(())
    }

    /// The contexts hold the rows of a context pass.
    fn settle_push(&self, parts: &mut [&mut ContextRows]) {
        for p in parts {
            p.ctx.restore(p.pos0);
            p.ctx.len = p.pos0 + p.rows;
            p.ctx.start = p.ctx.start.max(p.ctx.len.saturating_sub(self.slots));
        }
    }

    /// One block pass for `anchor` at position `pos` (the context must reach `pos - 1`): the first `drafts` drafted
    /// tokens.
    pub fn propose(&mut self, model: &mut Model, anchor: u32, pos: usize, drafts: usize) -> Result<Proposal> {
        let mut own = self.take_context();
        let r = self.propose_blocks(model, &mut [Block { ctx: &mut own, anchor, pos, drafts }]);
        self.put_context(own);
        Ok(r?.pop().unwrap_or(Proposal { tokens: vec![], alts: vec![] }))
    }

    /// The block passes of several conversations in one pass (at most [`BLOCK`] rows in all: each block is its anchor
    /// and its drafts): per block its proposal, each block's candidates kept in its context.
    pub fn propose_blocks(&mut self, model: &mut Model, blocks: &mut [Block]) -> Result<Vec<Proposal>> {
        self.reserve_blocks(model, blocks.len())?;
        model.params.reset();
        let plan = self.plan_blocks(model, blocks)?;
        let m: &Model = model;
        let ran = m.gpu.run_concurrent(|enc| self.encode_blocks(enc, m, blocks, &plan)).map_err(|e| Error(e.0))?;
        self.gpu_s += ran.seconds;
        if self.only.get().is_some() {
            return Ok(blocks.iter().map(|_| Proposal { tokens: vec![], alts: vec![] }).collect());
        }
        self.select(model, blocks, &plan)
    }

    /// The bookkeeping of a block pass (the contexts forget their rows from each block's position on), its tokens and
    /// its parameter slots.
    fn plan_blocks(&self, model: &Model, blocks: &mut [Block]) -> Result<BlockPlan> {
        let total: usize = blocks.iter().map(|b| b.drafts + 1).sum();
        if blocks.is_empty() || total > BLOCK {
            return Err(Error(format!("a block pass of {total} rows in {} blocks", blocks.len())));
        }
        // per block: its first row, and the window its rows see
        let mut row0 = Vec::with_capacity(blocks.len());
        let mut windows = Vec::with_capacity(blocks.len());
        let mut at = 0;
        for b in blocks.iter_mut() {
            let rows = b.drafts + 1;
            b.ctx.restore(b.pos);
            b.ctx.start = b.ctx.start.max((b.pos + rows).saturating_sub(self.slots));
            // Keep the original window on an intact prefix, including the first block.
            let w = if b.ctx.start == 0 { self.cfg.window } else { self.cfg.window.min(b.pos + 1 - b.ctx.start) };
            windows.push(w);
            b.ctx.anchor = b.anchor;
            row0.push(at);
            at += rows;
        }
        let (cfg, s, params) = (&self.cfg, &self.s, &model.params);
        let h = cfg.hidden;
        let groups = h / cfg.conv_group;
        let coef = 2 * TAPS * groups;
        // SAFETY: the GPU is idle (every pass is waited for); no other view of the buffer
        unsafe {
            let t = s.tokens.as_mut_slice::<u32>();
            for (b, &r) in blocks.iter().zip(&row0) {
                t[r] = b.anchor;
                t[r + 1..r + 1 + b.drafts].fill(cfg.mask_token);
            }
        }
        let eps = params.f32s(&[cfg.eps])?;
        let dh = params.u32s(&[total as u32, 0, h as u32, 0])?;
        let draw = params.u32s(&[total as u32, 0, h as u32, 1])?;
        let mut per = Vec::with_capacity(blocks.len());
        for (b, &window) in blocks.iter().zip(&windows) {
            let rows = b.drafts + 1;
            let dconv = |p: &Params, side: u32, acc: u32| {
                let d = [rows, h, cfg.conv_group, groups, side as usize, BLOCK, acc as usize, coef];
                p.u32s(&d.map(|x| x as u32))
            };
            let conv = [dconv(params, 0, 0)?, dconv(params, 1, 1)?, dconv(params, 0, 0)?, dconv(params, 1, 1)?];
            let qk = dims(params, &[rows, b.pos, self.slots, cfg.heads, cfg.kv_heads], &[cfg.eps, cfg.theta], 0)?;
            let scale = (cfg.head_dim as f32).powf(-0.5);
            let ints = [rows, b.pos, window, self.slots, cfg.heads, cfg.kv_heads];
            let attn = dims(params, &ints, &[scale, cfg.eps, 1.0, cfg.theta], 3)?;
            per.push((conv, qk, attn));
        }
        let nff = params.u32s(&[(total * cfg.inter) as u32])?;
        Ok(BlockPlan { row0, total, eps, dh, draw, nff, per })
    }
}

impl Draft {
    /// The block pass as planned: the embedding, the layers and the final norm. With [`Draft::profile`]'s stage set, only
    /// that stage's kernels.
    fn encode_blocks(&self, enc: &Encoder, model: &Model, blocks: &[Block], plan: &BlockPlan) -> Result<()> {
        let (cfg, s) = (&self.cfg, &self.s);
        let (pipes, params) = (&model.pipes, &model.params);
        let (h, total) = (cfg.hidden, plan.total);
        let (qd, kd) = (cfg.heads * cfg.head_dim * 2, cfg.kv_heads * cfg.head_dim * 2);
        let coef = 2 * TAPS * (h / cfg.conv_group);
        // the raw embedding rows (the table's three tensors in the order of the kernels' arguments)
        let (embed_pipe, [e0, e1, e2]) = match &model.embed.fmt {
            crate::muse::weights::Format::Trellis { words, scale, signs, .. } => {
                let t = pipes.trellis.as_ref().ok_or_else(|| Error("no trellis pipelines".into()))?;
                (&t.embed, [words.arg(), scale.arg(), signs.arg()])
            }
            _ => return Err(Error("the embedding must be trellis codes".into())),
        };
        let on = |st: &str| self.only.get().is_none_or(|o| o == st);
        let e = |x: Result<()>| x;
        if on("embed") {
            e(enc.dispatch(
                embed_pipe,
                &[(&s.tokens).into(), e0, e1, e2, (&s.x).into(), params.at(plan.draw), params.at(plan.eps)],
                [total * 256, 1, 1],
                [256, 1, 1],
            ))?;
        }
        // concurrent encoding: a barrier before every kernel that reads what the one before it wrote (q, k, v and gate, up
        // are independent)
        enc.barrier();
        let norm = |st: &str, w: &Buffer, x: &Buffer, out: &Buffer| -> Result<()> {
            if !on(st) {
                return Ok(());
            }
            e(enc.dispatch(
                &pipes.rms_norm,
                &[x.into(), w.into(), out.into(), params.at(plan.dh), params.at(plan.eps)],
                [total * 256, 1, 1],
                [256, 1, 1],
            ))?;
            enc.barrier();
            Ok(())
        };
        // the convolution over each block's own rows (it mixes a row with the one before it in the block)
        let conv = |x: &Buffer, base: &crate::muse::weights::Slice, out: &Buffer, which: usize| -> Result<()> {
            if !on("conv") {
                return Ok(());
            }
            for ((b, &r), (d, _, _)) in blocks.iter().zip(&plan.row0).zip(&plan.per) {
                let args: [Arg; 5] =
                    [row(x, r, h * 2), row(&s.coef, r, coef * 2), base.arg(), row(out, r, h * 2), params.at(d[which])];
                let rows = b.drafts + 1;
                e(enc.dispatch(&pipes.grouped_conv, &args, [(rows * h).next_multiple_of(256), 1, 1], [256, 1, 1]))?;
            }
            enc.barrier();
            Ok(())
        };
        for (li, l) in self.layers.iter().enumerate() {
            // attention
            norm("norm", &l.input_norm, &s.x, &s.xn)?;
            if on("coef") {
                l.attn_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), total, false)?;
            }
            enc.barrier();
            conv(&s.xn, &l.attn_base, &s.a, 0)?;
            if on("qkv") {
                l.q.apply(enc, pipes, params, (&s.a).into(), (&s.q).into(), total, false)?;
                l.k.apply(enc, pipes, params, (&s.a).into(), (&s.k).into(), total, false)?;
                l.v.apply(enc, pipes, params, (&s.a).into(), (&s.v).into(), total, false)?;
            }
            enc.barrier();
            if on("prep") {
                for ((b, &r), (_, qk, _)) in blocks.iter().zip(&plan.row0).zip(&plan.per) {
                    let (kc, vc) = &b.ctx.rings[li];
                    let args = [
                        row(&s.q, r, qd),
                        row(&s.k, r, kd),
                        row(&s.v, r, kd),
                        (&l.q_norm).into(),
                        (&l.k_norm).into(),
                        kc.into(),
                        vc.into(),
                        params.at(*qk),
                    ];
                    let grid = [(b.drafts + 1) * 128, cfg.heads + cfg.kv_heads, 1];
                    e(enc.dispatch(&pipes.draft_qk, &args, grid, [128, 1, 1]))?;
                }
            }
            enc.barrier();
            if on("attn") {
                for (j, ((b, &r), (_, _, attn))) in blocks.iter().zip(&plan.row0).zip(&plan.per).enumerate() {
                    let (kc, vc) = &b.ctx.rings[li];
                    let part = if j == 0 { &s.part } else { &self.more_parts[j - 1] };
                    let q = row(&s.q, r, qd);
                    e(crate::muse::attention::attention(
                        enc,
                        pipes,
                        params,
                        (q, kc.into(), vc.into(), q, row(&s.ao, r, qd), part),
                        [kc.into(), kc.into(), vc.into(), vc.into()],
                        crate::muse::kv::KvMode::Bf16,
                        *attn,
                        b.drafts + 1,
                        cfg.heads,
                        cfg.kv_heads,
                    ))?;
                }
            }
            enc.barrier();
            if on("o") {
                l.o.apply(enc, pipes, params, (&s.ao).into(), (&s.proj).into(), total, false)?;
            }
            enc.barrier();
            conv(&s.proj, &l.attn_base.at(TAPS * h * 2), &s.x, 1)?;
            // mlp
            norm("norm", &l.post_norm, &s.x, &s.xn)?;
            if on("coef") {
                l.mlp_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), total, false)?;
            }
            enc.barrier();
            conv(&s.xn, &l.mlp_base, &s.a, 2)?;
            if on("gate_up") {
                l.gate.apply(enc, pipes, params, (&s.a).into(), (&s.ff_g).into(), total, false)?;
                l.up.apply(enc, pipes, params, (&s.a).into(), (&s.ff_u).into(), total, false)?;
            }
            enc.barrier();
            if on("silu") {
                e(enc.dispatch(
                    &pipes.silu_mul,
                    &[(&s.ff_g).into(), (&s.ff_u).into(), (&s.ff_a).into(), params.at(plan.nff)],
                    [(total * cfg.inter).next_multiple_of(256), 1, 1],
                    [256, 1, 1],
                ))?;
            }
            enc.barrier();
            if on("down") {
                l.down.apply(enc, pipes, params, (&s.ff_a).into(), (&s.proj).into(), total, false)?;
            }
            enc.barrier();
            conv(&s.proj, &l.mlp_base.at(TAPS * h * 2), &s.x, 3)?;
        }
        norm("final_norm", &self.norm, &s.x, &s.xn)?;
        Ok(())
    }

    /// The head over the rows of a block pass from row 1 on (the drafted rows of every block, and the anchors of the
    /// blocks after the first), their top candidates, and per block the selector's walk from its anchor.
    fn select(&mut self, model: &mut Model, blocks: &mut [Block], plan: &BlockPlan) -> Result<Vec<Proposal>> {
        let n = plan.total - 1;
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
        let mut out = Vec::with_capacity(blocks.len());
        for (b, &first) in blocks.iter_mut().zip(&plan.row0) {
            let mut lat = Lattice::default();
            // (row `first + 1 + i` of the pass is row `first + i` of the head's)
            for i in first..first + b.drafts {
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
            let (mut prev, mut toks, mut alts) = (b.anchor, Vec::with_capacity(b.drafts), Vec::with_capacity(b.drafts));
            for i in 0..b.drafts {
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
                toks.push(top);
                prev = top;
            }
            b.ctx.lattice = lat;
            out.push(Proposal { tokens: toks, alts });
        }
        Ok(out)
    }
}
