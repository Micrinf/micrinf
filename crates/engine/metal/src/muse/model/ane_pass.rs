//! A prompt pass whose weight products run on the Neural Engine (`crate::muse::ane`). The GPU decodes the trellis codes to INT8 a few
//! products ahead, rotates and quantizes the inputs, adds the results, and does everything that is not a product with weights
//! (attention, norms, activation). The whole pass is queued at once: events order the GPU's two queues and the Neural Engine.
//!
//! Products of one layer, in the order the Neural Engine takes them:
//!   q, gate, k, v together | o | ffn gate and up, 3 pieces of 6656 outputs each, alternately | ffn down, 3 pieces of 6656 inputs
//! A piece of `down` needs the same columns of gate and up only, so it can start while the last of them is still running.
use crate::device::gpu::{Arg, Buffer, Encoder, Gpu, Pending, Pipeline};
use crate::device::measured::Costs;
use micrinf_engine_common::{Error, Result};

use super::{Layer, LayerParams, Model, MAX_ROWS};
use crate::muse::ane::{xw, Graph, Runner, Shape, Surface, ATTENTION_WIDTH, HIDDEN, INNER, KV_WIDTH, QKVG_WIDTH, ROWS};
use crate::muse::kv::{Kv, KvMode, CHUNK};
use crate::muse::linear::Params;
use crate::muse::weights::{Format, Linear};

/// How long a failed pass waits for the products it had queued.
const PRODUCTS_END_MS: u64 = 60_000;
/// Called only after both GPU queues have drained. A failed command may have skipped its signal.
fn drain_products(runner: &Runner, failed: bool, inputs: u64, n: u64, pushed: u64, timeout_ms: u64) -> bool {
    if runner.done.value() >= pushed {
        return true;
    }
    if failed {
        runner.inputs.signal(inputs);
        runner.weights.signal(n);
    }
    runner.done.wait(pushed, timeout_ms)
}

/// Weight surfaces per graph shape: the GPU decodes that many products ahead.
const SLOTS: [usize; 3] = [4, 2, 2];

/// What a pass costs on the two paths, as measured on an M5 (32 GB, without a fan): seconds of a pass by the rows of its graph, what each
/// of its tokens adds, and of 16 tokens on the GPU. A Mac measures its own at the first start ([`Model::tune_ane`]); this is what
/// a Mac that was not measured (pressed, or a table that was nonsense) plans with, the GPU's seconds scaled by the chip's name.
pub(super) fn builtin_costs(chip: &str) -> Costs {
    Costs::builtin(&ROWS, &[0.85, 1.35, 2.2, 3.9], 0.0006, 0.094, chip)
}

struct Pipes {
    decode: std::collections::HashMap<usize, Pipeline>,
    rotate: Pipeline,
    store: Pipeline,
    gate: Pipeline,
    add: Pipeline,
}

/// Graphs, inputs and results of one number of rows.
struct Sized {
    rows: usize,
    graphs: [Graph; 3],
    pipes: Pipes,
    /// made when a pass first needs them; those of the two sizes used last are kept
    mem: Option<Memory>,
    used: u64,
}

/// Memory shared with the Neural Engine. A surface serves several products of a layer where the order allows it: each product waits for the
/// GPU to have read what it overwrites.
struct Memory {
    /// the rotated inputs: q / k / v / gate and later the ffn's gate and up, o, the three pieces of down
    x: [Surface; 5],
    qkvg: [Surface; 2],
    /// gate 0..2 and down 0..2 (a piece of down waits for the activation that reads the gate's piece), up 0..2 and o (in up 0, read before the
    /// ffn's input is there)
    ffn: [[Surface; 2]; 6],
}

/// Which surface of [`Memory::x`] holds input `i`: 0 q / k / v / gate, 1 o, 2 the ffn's gate and up, 3..5 down.
const X: [usize; 6] = [0, 1, 0, 2, 3, 4];

pub struct AnePass {
    runner: Runner,
    /// a queue of its own for the decoding: it runs ahead of the layers
    decode: Gpu,
    /// per shape, the decoded weights; and which product used each last
    weights: [Vec<Surface>; 3],
    weights_xw: bool,
    last_use: [Vec<u64>; 3],
    sizes: Vec<Sized>,
    /// one scale per row of each input
    xs: [Buffer; 6],
    sums: Buffer,
    /// products and inputs so far (the events' values)
    n: u64,
    inputs: u64,
    /// the last product the runner was given (`n` runs ahead of it when a pass failed to encode)
    pushed: u64,
    /// a test's failure: the product after this many more fails to be queued ([`Model::inject_ane_failure`])
    fail_after: Option<u64>,
    /// seconds of Neural Engine calls so far
    pub busy: f64,
    /// what a pass costs on each path: which prompts come here and how they are cut
    pub(super) costs: Costs,
}

fn at(buf: &Buffer, offset: usize) -> Arg<'_> {
    Arg { buf, offset }
}

impl Sized {
    fn new(gpu: &Gpu, rows: usize) -> Result<Sized> {
        let src = format!(
            "#define ROWS {rows}\n#define ANE_XW {}\n{}\n{}",
            u8::from(xw(rows)),
            crate::muse::kernels::TRELLIS_SRC,
            crate::muse::kernels::ANE_SRC
        );
        let lib = gpu.compile(&src)?;
        let mut decode = std::collections::HashMap::new();
        for nb in [192, 256, 320, 384, 448, 512, 640] {
            decode.insert(nb, gpu.pipeline(&lib, &format!("muse_ane_decode_{nb}"))?);
        }
        let p = |n: &str| gpu.pipeline(&lib, n);
        let pipes = Pipes {
            decode,
            rotate: p("muse_ane_rotate")?,
            store: p("muse_ane_store")?,
            gate: p("muse_ane_gate")?,
            add: p("muse_ane_add")?,
        };
        let graphs = [
            crate::muse::ane::load(Shape::P, rows)?,
            crate::muse::ane::load(Shape::Qkvg, rows)?,
            crate::muse::ane::load(Shape::O, rows)?,
        ];
        Ok(Sized { rows, graphs, pipes, mem: None, used: 0 })
    }
}

impl Memory {
    fn new(gpu: &Gpu, rows: usize) -> Result<Memory> {
        let x = |k: usize| Surface::new(gpu, rows, k, false);
        let y = |n: usize| -> Result<[Surface; 2]> {
            let (h, w) = if xw(rows) { (rows, n) } else { (n, rows) };
            Ok([Surface::new(gpu, h, w, true)?, Surface::new(gpu, h, w, true)?])
        };
        Ok(Memory {
            x: [x(HIDDEN)?, x(ATTENTION_WIDTH)?, x(HIDDEN)?, x(HIDDEN)?, x(HIDDEN)?],
            qkvg: y(QKVG_WIDTH)?,
            ffn: [y(HIDDEN)?, y(HIDDEN)?, y(HIDDEN)?, y(HIDDEN)?, y(HIDDEN)?, y(HIDDEN)?],
        })
    }
}

impl AnePass {
    /// Loads the graphs. An error when the model's shapes are not the graphs'.
    pub(super) fn new(m: &Model) -> Result<AnePass> {
        let c = &m.cfg;
        let shapes = (c.hidden, c.inter, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        if shapes != (HIDDEN, INNER, ATTENTION_WIDTH, KV_WIDTH) {
            return Err(Error(format!("no Neural Engine graphs for a model of shapes {shapes:?}")));
        }
        let gpu = &m.gpu;
        let f = |n: usize| gpu.buffer(n * 4);
        let mut weights = [Vec::new(), Vec::new(), Vec::new()];
        for (i, s) in Shape::ALL.into_iter().enumerate() {
            let (k, n) = s.dims();
            for _ in 0..SLOTS[i] {
                weights[i].push(Surface::new(gpu, n, k, false)?);
            }
        }
        Ok(AnePass {
            runner: Runner::new(gpu, "muse-ane")?,
            decode: gpu.share_new_queue()?,
            last_use: [0, 1, 2].map(|i| vec![0; SLOTS[i]]),
            weights,
            weights_xw: false,
            sizes: ROWS.iter().map(|&r| Sized::new(gpu, r)).collect::<Result<_>>()?,
            xs: [f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?],
            sums: f(CHUNK * HIDDEN)?,
            n: 0,
            inputs: 0,
            pushed: 0,
            fail_after: None,
            busy: 0.0,
            costs: builtin_costs(&gpu.name()),
        })
    }
}

/// Whether a pass over `t` tokens goes to the Neural Engine: a forced route says; else never a decode or verify pass (at most
/// [`MAX_ROWS`] rows, whatever a table says) and otherwise what the table plans.
fn ane_wanted(costs: &Costs, route: Option<bool>, t: usize) -> bool {
    route.unwrap_or_else(|| t > MAX_ROWS && costs.one_pass(t).0.is_some())
}

fn trellis(w: &Linear) -> Result<(Arg<'_>, Arg<'_>, Arg<'_>, usize)> {
    match &w.fmt {
        Format::Trellis { words, scale, signs, nbits, rows1: false } => {
            Ok((words.arg(), scale.arg(), signs.arg(), *nbits))
        }
        _ => Err(Error("the Neural Engine's pass needs trellis matrices".into())),
    }
}

/// The part of a matrix a product takes: its rows from `row` on, its columns from `first` on.
struct Part<'a> {
    w: &'a Linear,
    row: usize,
    rows: usize,
    first: usize,
}

/// What the passes's steps share.
struct Ctx<'a> {
    params: &'a Params,
    s: &'a Sized,
    m: &'a Memory,
    xs: &'a [Buffer; 6],
    t: usize,
}

impl Ctx<'_> {
    /// Input `i` (see [`Sized::x`]): columns `first`.. of `x [t][k]`, rotated for `w`.
    fn rotate(&self, enc: &Encoder, x: &Buffer, w: &Linear, i: usize, first: usize) -> Result<()> {
        let (_, _, signs, _) = trellis(w)?;
        let width = if i == 1 { ATTENTION_WIDTH } else { HIDDEN };
        let d = self.params.u32s(&[w.k as u32, first as u32, width as u32])?;
        let args = [x.into(), signs, (&self.xs[i]).into(), (&self.m.x[X[i]].buf).into(), self.params.at(d)];
        enc.dispatch(&self.s.pipes.rotate, &args, [256, self.t, 1], [256, 1, 1])
    }

    fn grid(&self, n: usize) -> [usize; 3] {
        [n / 4, self.t.div_ceil(4), 1]
    }

    /// The whole result of `w` from the outputs `from`.. of a product with input `i`.
    fn store(&self, enc: &Encoder, y: &[Surface; 2], from: usize, i: usize, w: &Linear, out: &Buffer) -> Result<()> {
        let (_, scale, _, _) = trellis(w)?;
        let width = if i == 0 { QKVG_WIDTH } else { HIDDEN };
        let d = self.params.u32s(&[from as u32, 0, w.n as u32, width as u32])?;
        let args = [(&y[0].buf).into(), (&y[1].buf).into(), (&self.xs[i]).into(), scale, out.into(), self.params.at(d)];
        enc.dispatch(&self.s.pipes.store, &args, self.grid(w.n), [16, 16, 1])
    }
}

impl Model {
    /// Seconds the Neural Engine's calls took so far (0 when its pass is off).
    pub fn ane_seconds(&self) -> f64 {
        self.ane.as_ref().map_or(0.0, |a| a.busy)
    }

    /// Turns the Neural Engine's pass on (graphs and shared memory: about 1.6 GB).
    pub fn enable_ane(&mut self) -> Result<()> {
        self.ane = Some(AnePass::new(self)?);
        Ok(())
    }

    /// Turns the Neural Engine's pass off: every product runs on the GPU (what `MICRINF_MUSE_ANE=0` does at load).
    /// A test's hook: the product after `after` more products of the next Neural Engine pass fails to be queued, as an encoding error
    /// would (the pass ends in an error and the next one must run as if nothing had happened).
    pub fn inject_ane_failure(&mut self, after: usize) {
        if let Some(a) = self.ane.as_mut() {
            a.fail_after = Some(after as u64);
        }
    }

    pub fn disable_ane(&mut self) {
        self.ane = None;
    }

    /// What a pass costs on the two paths, as planned with (None: the Neural Engine's pass is off).
    pub fn ane_costs(&self) -> Option<&Costs> {
        self.ane.as_ref().map(|a| &a.costs)
    }

    /// The passes of a prompt of `n` tokens.
    pub fn passes(&self, n: usize) -> Vec<usize> {
        if let Some(a) = &self.ane {
            return a.costs.cut(n, CHUNK);
        }
        (0..n).step_by(CHUNK).map(|i| CHUNK.min(n - i)).collect()
    }

    /// Whether the pass over `t` tokens goes to the Neural Engine: not a decode or verify pass (at most [`MAX_ROWS`] rows: always the
    /// GPU, whatever a table says), else as the table plans or as a forced route.
    pub(super) fn ane_fits(&self, t: usize) -> bool {
        let Some(a) = &self.ane else { return false };
        self.only.get().is_none() && ane_wanted(&a.costs, self.route.get(), t)
    }

    /// The pass over `t` tokens (already in `self.tokens`): the layers, and the head when `head` is given.
    pub(super) fn ane_chunk(
        &mut self,
        kv: &Kv,
        t: usize,
        embed: (usize, usize),
        lps: &[LayerParams],
        head: Option<super::HeadParams>,
    ) -> Result<()> {
        let mut a = self.ane.take().ok_or_else(|| Error("the Neural Engine's pass is off".into()))?;
        let mut pending = Vec::new();
        let r = self.ane_encode(&mut a, kv, t, embed, lps, head, &mut pending);
        let mut first = r.err();
        let steps = pending.len().max(1);
        for (i, p) in pending.into_iter().enumerate() {
            self.progress.store(t * i / steps, std::sync::atomic::Ordering::Relaxed);
            match p.wait() {
                Ok(time) => self.gpu_seconds += time.seconds,
                Err(e) => first = first.or(Some(Error(e.0))),
            }
        }
        self.progress.store(0, std::sync::atomic::Ordering::Relaxed);
        if !drain_products(&a.runner, first.is_some(), a.inputs, a.n, a.pushed, PRODUCTS_END_MS) {
            // Never reuse surfaces a stalled prediction might still write. Leave the model on the GPU.
            a.runner.detach();
            return Err(Error(format!("timed out draining Neural Engine product {}", a.pushed)));
        }
        let (failed, busy) = a.runner.take();
        a.busy += busy;
        self.ane = Some(a);
        match first.or(failed.map(Error)) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ane_encode(
        &self,
        a: &mut AnePass,
        kv: &Kv,
        t: usize,
        embed: (usize, usize),
        lps: &[LayerParams],
        head: Option<super::HeadParams>,
        pending: &mut Vec<Pending>,
    ) -> Result<()> {
        let AnePass {
            runner,
            decode,
            weights,
            weights_xw,
            last_use,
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
            pending.push(decode.submit_between(&[(&runner.done, free)], Some((&runner.weights, *n)), |enc| {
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
                    Some((pl, plp, j)) => self.ane_finish(enc, &cx, sums, pl, plp, j, t)?,
                    None => self.encode_embed(enc, t, embed)?,
                }
                self.ane_norm(enc, &l.input_norm, &sc.h, &sc.xn, lp, t)?;
                cx.rotate(enc, &sc.xn, &l.q, 0, 0)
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
                self.ane_norm_add(enc, &l.post_attn_norm, lp, t)?;
                self.ane_norm(enc, &l.pre_ffn_norm, &sc.h, &sc.xn, lp, t)?;
                cx.rotate(enc, &sc.xn, &l.ffn_gate, 2, 0)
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

    /// Piece `j` of `down` joins the sum.
    fn ane_add(&self, enc: &Encoder, cx: &Ctx, sums: &Buffer, l: &Layer, j: usize) -> Result<()> {
        let (_, scale, _, _) = trellis(&l.ffn_down)?;
        let d = cx.params.u32s(&[[1, 0, 2][j], 0, HIDDEN as u32, HIDDEN as u32])?;
        let y = &cx.m.ffn[j];
        let args = [
            (&y[0].buf).into(),
            (&y[1].buf).into(),
            (&cx.xs[3 + j]).into(),
            scale,
            (&self.s.proj).into(),
            cx.params.at(d),
            sums.into(),
        ];
        enc.dispatch(&cx.s.pipes.add, &args, cx.grid(HIDDEN), [16, 16, 1])
    }

    /// The end of layer `i`: the last piece of `down`, the residual, the draft's features.
    #[allow(clippy::too_many_arguments)]
    fn ane_finish(
        &self,
        enc: &Encoder,
        cx: &Ctx,
        sums: &Buffer,
        l: &Layer,
        lp: &LayerParams,
        i: usize,
        t: usize,
    ) -> Result<()> {
        self.ane_add(enc, cx, sums, l, 2)?;
        self.ane_norm_add(enc, &l.post_ffn_norm, lp, t)?;
        if let Some((ids, feats)) = &self.capture {
            if ids.contains(&i) {
                let args = [(&self.s.h).into(), feats.into(), self.params.at(lp.cap)];
                enc.dispatch(&self.pipes.copy_cols, &args, [(t * HIDDEN).next_multiple_of(256), 1, 1], [256, 1, 1])?;
            }
        }
        Ok(())
    }

    fn ane_norm(&self, enc: &Encoder, w: &Buffer, x: &Buffer, out: &Buffer, lp: &LayerParams, t: usize) -> Result<()> {
        let args = [x.into(), w.into(), out.into(), self.params.at(lp.dh), self.params.at(lp.eps)];
        enc.dispatch(&self.pipes.rms_norm, &args, [t * 256, 1, 1], [256, 1, 1])
    }

    /// `h += norm(proj)`
    fn ane_norm_add(&self, enc: &Encoder, w: &Buffer, lp: &LayerParams, t: usize) -> Result<()> {
        let args =
            [(&self.s.proj).into(), w.into(), (&self.s.h).into(), self.params.at(lp.dh), self.params.at(lp.peps)];
        enc.dispatch(&self.pipes.norm_add, &args, [t * 256, 1, 1], [256, 1, 1])
    }

    /// Cache rows and attention of layer `i` from q, k, v and the gate.
    fn ane_attention(&self, enc: &Encoder, kv: &Kv, i: usize, lp: &LayerParams, t: usize) -> Result<()> {
        let (cfg, s, lk, params) = (&self.cfg, &self.s, &kv.layers[i], &self.params);
        let sc: [Arg; 4] = match &lk.scales {
            Some(b) => [(&b[0]).into(), (&b[1]).into(), (&b[2]).into(), (&b[3]).into()],
            None => [(&lk.k).into(), (&lk.k).into(), (&lk.v).into(), (&lk.v).into()],
        };
        let (q, k, v) = ((&s.q).into(), (&s.k).into(), (&s.v).into());
        let tree = params.at(lp.span.tree);
        let args = [q, k, v, (&lk.k).into(), (&lk.v).into(), params.at(lp.attn), sc[0], sc[1], sc[2], sc[3], tree];
        enc.dispatch(&self.pipes.qk_prepare, &args, [t * 128, cfg.heads + cfg.kv_heads, 1], [128, 1, 1])?;
        crate::muse::attention::causal(
            enc,
            &self.pipes,
            params,
            (q, (&lk.k).into(), (&lk.v).into(), (&s.g).into(), (&s.ao).into(), &s.part),
            sc,
            if lk.scales.is_some() { self.kv_mode() } else { KvMode::Bf16 },
            lp.attn,
            t,
            cfg.heads,
            cfg.kv_heads,
            lp.span,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_pass_unblocks_both_producers_and_bounds_the_wait() -> Result<()> {
        if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
            eprintln!("skipped: MICRINF_GPU_TESTS=0");
            return Ok(());
        }
        let runner = Runner::new(&Gpu::new()?, "muse-drain-test")?;
        // No job will signal completion. The drain must time out without faking it.
        assert!(!drain_products(&runner, true, 4, 8, 7, 1));
        assert_eq!((runner.inputs.value(), runner.weights.value(), runner.done.value()), (4, 8, 0));
        runner.done.signal(7);
        assert!(drain_products(&runner, true, 5, 9, 7, 1));
        assert_eq!((runner.inputs.value(), runner.weights.value()), (4, 8));
        Ok(())
    }

    /// A decode or verify pass (16 rows or fewer) is the GPU's, whatever a table says (a table with an inflated GPU time must not
    /// send it to a graph of seconds); a forced route is kept.
    #[test]
    fn small_passes_always_go_to_the_gpu() {
        let mut costs = builtin_costs("Apple M5");
        costs.gpu_16_s = 100.0;
        assert!(costs.one_pass(1).0.is_some(), "the table alone would send one token to the graph");
        for t in [1, 2, 8, MAX_ROWS] {
            assert!(!ane_wanted(&costs, None, t), "{t}");
        }
        assert!(ane_wanted(&costs, None, MAX_ROWS + 1));
        assert!(ane_wanted(&costs, Some(true), 1) && !ane_wanted(&costs, Some(false), 500));
    }

    #[test]
    fn prompts_are_cut_into_graphs() {
        let costs = builtin_costs("Apple M5");
        let cut = |n| costs.cut(n, CHUNK);
        for n in [1, 16, 100, 170, 256, 257, 700, 1100, 2048, 2049, 2160, 3000, 4096, 7900, 20_000] {
            let c = cut(n);
            assert_eq!(c.iter().sum::<usize>(), n, "{n}: {c:?}");
            // only the last pass may leave rows of its graph empty
            for &t in &c[..c.len() - 1] {
                assert!(ROWS.contains(&t), "{n}: {c:?}");
            }
        }
        assert_eq!(cut(700), [700]);
        assert_eq!(cut(1900), [1900]);
        assert_eq!(cut(6144), [2048, 2048, 2048]);
        // a few tokens over a graph go to the GPU
        assert_eq!(cut(2060), [2048, 12]);
        assert_eq!(costs.one_pass(12).0, None);
    }

    // The unchanged 1024-row graph runs two 512-row blocks with W @ Xᵀ. Compare its prefix with the
    // 256-row X @ W graph, including the raw halves before BF16 rounding can hide a difference.
    #[test]
    fn short_products_match_long_layout() -> Result<()> {
        if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
            eprintln!("skipped: MICRINF_GPU_TESTS=0");
            return Ok(());
        }
        let gpu = Gpu::new()?;
        if !crate::device::choose::matrix_units(&gpu) {
            eprintln!("skipped: requires M5 or later");
            return Ok(());
        }
        assert!(xw(256));
        assert!(!xw(512) && !xw(1024) && !xw(2048));
        let runner = Runner::new(&gpu, "muse-products-test")?;
        let mut job = 0;
        let mut run = |rows: usize| -> Result<Vec<Vec<u16>>> {
            let size = Sized::new(&gpu, rows)?;
            let mut results = Vec::new();
            let mut seed = 42u32;
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            };
            for (index, shape) in Shape::ALL.into_iter().enumerate() {
                let (k, n) = shape.dims();
                let w = if xw(rows) { Surface::new(&gpu, k, n, false)? } else { Surface::new(&gpu, n, k, false)? };
                let y = || if xw(rows) { Surface::new(&gpu, rows, n, true) } else { Surface::new(&gpu, n, rows, true) };
                let y = [y()?, y()?];
                let x = Surface::new(&gpu, rows, k, false)?;
                let packed = gpu.buffer_from(&(0..n * k / 128 * 10).map(|_| next()).collect::<Vec<_>>())?;
                let dims = gpu.buffer_from(&[0u32, 0, (k / 128) as u32, (k / 128) as u32, n as u32])?;
                gpu.run(|e| {
                    e.dispatch(
                        &size.pipes.decode[&320],
                        &[(&packed).into(), (&w.buf).into(), (&dims).into()],
                        [n, k / 128, 1],
                        [32, 4, 1],
                    )
                })?;
                // SAFETY: this fresh surface has no other view in use and has not been submitted.
                for v in unsafe { x.buf.as_mut_slice::<u8>() } {
                    *v = (next() >> 24) as u8;
                }
                // Consume the same random stream for each shape regardless of graph padding.
                for _ in rows * k..1024 * k {
                    next();
                }
                job += 1;
                runner.weights.signal(job);
                runner.push(job, 0, &size.graphs[index], &x, &w, &y)?;
                assert!(runner.done.wait(job, PRODUCTS_END_MS));
                assert_eq!(runner.take().0, None);
                let t = rows.min(256);
                for half in &y {
                    let bits = half.buf.to_vec::<u16>();
                    results.push((0..t * n).map(|i| bits[if xw(rows) { i } else { (i % n) * rows + i / n }]).collect());
                }
                let xs = gpu.buffer_from(&vec![0.001f32; t])?;
                let scale = gpu.buffer_from(&vec![0.01f32; n])?;
                let out = gpu.buffer(t * n * 2)?;
                let acc = gpu.buffer(t * n * 4)?;
                let (a, b) = ((&y[0].buf).into(), (&y[1].buf).into());
                let (x, s, o) = ((&xs).into(), (&scale).into(), (&out).into());
                let grid = [n / 4, t / 4, 1];
                for mode in [0u32, 1, 2] {
                    let d = gpu.buffer_from(&[mode, 0, n as u32, n as u32])?;
                    gpu.run(|e| {
                        if mode == 0 {
                            e.dispatch(&size.pipes.store, &[a, b, x, s, o, (&d).into()], grid, [16, 16, 1])
                        } else {
                            e.dispatch(&size.pipes.add, &[a, b, x, s, o, (&d).into(), (&acc).into()], grid, [16, 16, 1])
                        }
                    })?;
                    if mode != 1 {
                        results.push(out.to_vec());
                    }
                    if mode == 0 {
                        gpu.run(|e| {
                            e.dispatch(&size.pipes.gate, &[a, b, b, a, x, s, s, o, (&d).into()], grid, [16, 16, 1])
                        })?;
                        results.push(out.to_vec());
                    }
                }
            }
            Ok(results)
        };
        let reference = run(1024)?;
        for (i, actual) in run(256)?.iter().enumerate() {
            assert!(actual.iter().any(|&v| v != 0));
            let differences = actual.iter().zip(&reference[i]).filter(|(a, b)| a != b).count();
            assert_eq!(differences, 0, "rows 256, result {i}");
        }
        Ok(())
    }
}
