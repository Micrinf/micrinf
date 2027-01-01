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
use crate::muse::attention::FEW_ROWS;
use crate::muse::kv::{Kv, KvMode, CHUNK};
use crate::muse::linear::Params;
use crate::muse::weights::{BcqKind, Linear, TcqKind};

/// How long a failed pass waits for the products it had queued.
const PRODUCTS_END_MS: u64 = 60_000;
/// Called only after both GPU queues have drained. A failed command may have skipped its signal.
fn drain_products(
    runner: &Runner,
    failed: bool,
    (inputs, aux): (u64, u64),
    n: u64,
    pushed: u64,
    timeout_ms: u64,
) -> bool {
    if runner.done.value() >= pushed {
        return true;
    }
    if failed {
        runner.inputs.signal(inputs);
        runner.weights.signal(n);
        runner.aux.signal(aux);
    }
    runner.done.wait(pushed, timeout_ms)
}

/// The first position of a pass from which a global layer's ffn runs in halves (`encode.rs`): the second half's attention, long
/// there, runs beside the first half's ffn (in slices of [`SLICE`] rows, on a queue of its own, after the first half's norms, so
/// that the main queue's work for the Neural Engine gets the GPU); the layer before such a global layer runs its ffn in halves
/// too and starts the global layer's half as soon as it is done with its rows, so that the first half's attention runs beside
/// its second half's ffn. Before it, the attention is shorter than what the ffn loses on graphs of half the rows (about 1 ms
/// a piece of 9). Measured at 16K: 365.8 to 377-380 tok/s; at 32K about even. (A constant of the model's layers and of the Neural
/// Engine, whose speed is the same on every M5 chip; where the GPU is faster than the pass, the measured costs turn it off.)
const FFN_SPLIT_FROM: usize = 8192;

/// Rows of a slice of the attention where the ffn is in halves: a multiple of the attention kernel's 32.
const SLICE: usize = 256;

/// The slices of an attention of `t` rows: (first row, rows), [`SLICE`] rows each but the last. A remainder of at most
/// [`FEW_ROWS`] joins the slice before it: a call of that few rows takes the attention's other kernel (runs of keys joined),
/// while the rows must take the kernel of the whole pass.
fn slice_rows(t: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < t {
        let n = if t - at <= SLICE + FEW_ROWS { t - at } else { SLICE };
        out.push((at, n));
        at += n;
    }
    out
}

/// Whether a pass of `t` rows on graphs of `rows` runs q / k / v / gate and o in two halves of rows, each on the graphs of half
/// the rows: the GPU's attention of one half then runs beside a product of the other, where the Neural Engine waited for it.
/// Only where both sizes take the same weights' layout (W @ Xᵀ: one decoding serves both halves), and the second half is
/// worth it (the first is `rows / 2`).
fn split_fits(rows: usize, t: usize) -> bool {
    rows >= 1024 && !xw(rows / 2) && 4 * t >= 3 * rows && t <= rows
}

/// Where the rows from `row0` on begin for `muse_ane_add` (bytes): in the two results (W @ Xᵀ: a row is a column, `[n][rows]`;
/// X @ W: a row, `[rows][n]`), in the steps, in the bf16 result and in the f32 running sum (`[rows][width]` each).
fn add_offsets(xw: bool, row0: usize, width: usize) -> [usize; 4] {
    [if xw { row0 * width * 2 } else { row0 * 2 }, row0 * 4, row0 * width * 2, row0 * width * 4]
}

/// The inputs and results of the q / k / v / gate and o products of one half of a split pass (W @ Xᵀ layout).
struct Half {
    /// the inputs of q / k / v / gate and of o
    x: [Surface; 2],
    qkvg: [Surface; 2],
    o: [Surface; 2],
}

impl Half {
    fn new(gpu: &Gpu, rows: usize) -> Result<Half> {
        let y = |n: usize| -> Result<[Surface; 2]> {
            Ok([Surface::new(gpu, n, rows, true)?, Surface::new(gpu, n, rows, true)?])
        };
        let x = [Surface::new(gpu, rows, HIDDEN, false)?, Surface::new(gpu, rows, ATTENTION_WIDTH, false)?];
        Ok(Half { x, qkvg: y(QKVG_WIDTH)?, o: y(HIDDEN)? })
    }
}

/// The ffn's inputs and results of one half of a split pass whose ffn is split too ([`FFN_SPLIT_FROM`]): as [`Memory`]'s
/// (the input of gate and up, the three of down; gate 0..2 then down 0..2, up 0..2), for half the rows.
struct HalfFfn {
    x: [Surface; 4],
    y: [[Surface; 2]; 6],
}

impl HalfFfn {
    fn new(gpu: &Gpu, rows: usize) -> Result<HalfFfn> {
        let x = || Surface::new(gpu, rows, HIDDEN, false);
        let y = || -> Result<[Surface; 2]> {
            Ok([Surface::new(gpu, HIDDEN, rows, true)?, Surface::new(gpu, HIDDEN, rows, true)?])
        };
        Ok(HalfFfn { x: [x()?, x()?, x()?, x()?], y: [y()?, y()?, y()?, y()?, y()?, y()?] })
    }
}

/// Weight surfaces per graph shape: the GPU decodes that many products ahead.
const SLOTS: [usize; 3] = [4, 2, 2];

/// The inputs of the last products: when the Neural Engine can take each. The decoding into a surface waits for the product
/// that used it last and also until the Neural Engine can go on with the product after that one: so it runs beside a product,
/// never in a gap where the Neural Engine waits for the GPU (the attention, the norms), which it would make longer. (With
/// [`SLOTS`] it is still far ahead of its own product.)
#[derive(Default)]
struct Starts {
    /// (product, the values of the events `inputs` and `aux` from which its input is ready), the last [`Starts::KEEP`]
    recent: std::collections::VecDeque<(u64, (u64, u64))>,
}

impl Starts {
    /// More than the products between a surface's two uses, including the long-context interleaved mode (up to ~28 products per
    /// layer, so a 2-slot qkvg/o surface can be reused ~56 products later).
    const KEEP: usize = 128;

    fn record(&mut self, n: u64, x_ready: (u64, u64)) {
        self.recent.push_back((n, x_ready));
        if self.recent.len() > Self::KEEP {
            self.recent.pop_front();
        }
    }

    /// What the decoding into a surface last used by product `free` waits for on the events `inputs` and `aux` (0: nothing; a
    /// fresh surface, or a product of an earlier pass, whose inputs were all signalled).
    fn after(&self, free: u64) -> (u64, u64) {
        if free == 0 {
            return (0, 0);
        }
        self.recent.iter().find(|&&(n, _)| n == free + 1).map_or((0, 0), |&(_, ready)| ready)
    }
}

/// What a pass costs on the two paths, as measured on an M5 (32 GB, without a fan): seconds of a pass by the rows of its graph, what each
/// of its tokens adds, and of 16 tokens on the GPU. A Mac measures its own at the first start ([`Model::tune_ane`]); this is what
/// a Mac that was not measured (pressed, or a table that was nonsense) plans with, the GPU's seconds scaled by the chip's name.
pub(super) fn builtin_costs(chip: &str) -> Costs {
    // GPU: 16 tokens 47 ms, from the M5 (fanless, v5-balanced) with the products of the 16-, 32- and 64-token loops as of
    // the 64-bit window and half-swap decode: prompt passes of 256 / 320 / 384 / 448 / 512 tokens took 0.72 / 0.93 / 1.14 /
    // 1.39 / 1.68 s on the GPU and 0.89 / 1.08 / 1.56 / 1.58 / 1.61 s on the Neural Engine (the crossover near 490 tokens);
    // with GPU_MARGIN the first prompt read on the Neural Engine is then 481 tokens, in one pass (it was 129 with 94 ms)
    Costs::builtin(&ROWS, &[0.85, 1.35, 2.2, 3.9], 0.0006, 0.047, chip)
}

struct Pipes {
    decode: std::collections::HashMap<usize, Pipeline>,
    rotate: Pipeline,
    norm_rotate: Pipeline,
    norm_add_rotate: Pipeline,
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
    /// the results of q / k / v / gate: made by the first pass of these rows that is not split ([`split_fits`]; a split pass has
    /// its halves' own, 71 MB of 2048 rows not needed)
    qkvg: Option<[Surface; 2]>,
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
    starts: Starts,
    sizes: Vec<Sized>,
    /// the inputs and results of the two halves of a split pass ([`split_fits`]): their rows, the two
    halves: Option<(usize, Box<[Half; 2]>)>,
    /// their ffn's surfaces, when it is split too
    ffn_halves: Option<(usize, Box<[HalfFfn; 2]>)>,
    /// a queue for the attention far into the context ([`FFN_SPLIT_FROM`]): it runs beside the main queue
    attention: Gpu,
    /// one scale per row of each input
    xs: [Buffer; 6],
    sums: Buffer,
    /// products and inputs so far (the events' values)
    n: u64,
    inputs: u64,
    /// the values of the runner's event `aux` so far: the attention's queue's inputs
    aux: u64,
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
        // trellis segment bits, then BCQ segment words, then TCQ formats
        let keys = [192, 256, 320, 384, 448, 512, 640].into_iter().chain(BcqKind::ALL.map(|kind| kind as usize));
        for key in keys.chain(TcqKind::ALL.map(|kind| kind as usize)) {
            let name = crate::muse::kernels::segment_name(key).1;
            decode.insert(key, gpu.pipeline(&lib, &format!("muse_ane_decode_{name}"))?);
        }
        let p = |n: &str| gpu.pipeline(&lib, n);
        let pipes = Pipes {
            decode,
            rotate: p("muse_ane_rotate")?,
            norm_rotate: p("muse_ane_norm_rotate")?,
            norm_add_rotate: p("muse_ane_norm_add_rotate")?,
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

/// The two halves of a result of `n` outputs for `rows` rows.
fn results(gpu: &Gpu, rows: usize, n: usize) -> Result<[Surface; 2]> {
    let (h, w) = if xw(rows) { (rows, n) } else { (n, rows) };
    Ok([Surface::new(gpu, h, w, true)?, Surface::new(gpu, h, w, true)?])
}

impl Memory {
    fn new(gpu: &Gpu, rows: usize) -> Result<Memory> {
        let x = |k: usize| Surface::new(gpu, rows, k, false);
        let y = |n: usize| results(gpu, rows, n);
        Ok(Memory {
            x: [x(HIDDEN)?, x(ATTENTION_WIDTH)?, x(HIDDEN)?, x(HIDDEN)?, x(HIDDEN)?],
            qkvg: None,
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
            starts: Starts::default(),
            halves: None,
            ffn_halves: None,
            attention: gpu.share_new_queue()?,
            weights,
            weights_xw: false,
            sizes: ROWS.iter().map(|&r| Sized::new(gpu, r)).collect::<Result<_>>()?,
            xs: [f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?, f(CHUNK)?],
            sums: f(CHUNK * HIDDEN)?,
            n: 0,
            inputs: 0,
            aux: 0,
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

impl Linear {
    fn decode_int8(
        &self,
        enc: &Encoder,
        decode: &std::collections::HashMap<usize, Pipeline>,
        out: Arg,
        dims: Arg,
        rows: usize,
        segments: usize,
    ) -> Result<()> {
        let (words, _, _, key) = self.quantized()?;
        let pipe = decode.get(&key).ok_or_else(|| Error(format!("no decoder for format {key}")))?;
        enc.dispatch(pipe, &[words, out, dims], [rows, segments, 1], [32, 4, 1])
    }
}

/// The part of a matrix a product takes: its rows from `row` on, its columns from `first` on.
struct Part<'a> {
    w: &'a Linear,
    row: usize,
    rows: usize,
    first: usize,
}

/// What the passes's steps share: the rows `row0 .. row0 + t` of the pass, on the graphs (and kernels) of `s`.
struct Ctx<'a> {
    params: &'a Params,
    s: &'a Sized,
    m: &'a Memory,
    xs: &'a [Buffer; 6],
    t: usize,
    row0: usize,
}

impl<'a> Ctx<'a> {
    /// The rows `row0 ..` of `t` rows of `rows` (in [`Ctx::rows`]) on the graphs of `s`.
    fn part(&self, s: &'a Sized, row0: usize, t: usize) -> Ctx<'a> {
        Ctx { params: self.params, s, m: self.m, xs: self.xs, t, row0 }
    }

    /// This part of `b`, bf16 rows of `width` values.
    fn rows<'b>(&self, b: &'b Buffer, width: usize) -> Arg<'b> {
        Arg { buf: b, offset: self.row0 * width * 2 }
    }

    /// This part of an input surface of all rows, INT8 rows of `width` codes.
    fn codes<'b>(&self, s: &'b Surface, width: usize) -> Arg<'b> {
        Arg { buf: &s.buf, offset: self.row0 * width }
    }

    /// The steps of input `i` of this part.
    fn steps(&self, i: usize) -> Arg<'a> {
        Arg { buf: &self.xs[i], offset: self.row0 * 4 }
    }

    /// Input `i` (see [`Sized::x`]) into `to`: columns `first`.. of `x [t][k]`, rotated for `w`.
    fn rotate(&self, enc: &Encoder, x: &Buffer, w: &Linear, i: usize, first: usize, to: Arg) -> Result<()> {
        let (_, _, signs, _) = w.quantized()?;
        let width = if i == 1 { ATTENTION_WIDTH } else { HIDDEN };
        let d = self.params.u32s(&[w.k as u32, first as u32, width as u32])?;
        let args = [self.rows(x, w.k), signs, self.steps(i), to, self.params.at(d)];
        enc.dispatch(&self.s.pipes.rotate, &args, [256, self.t, 1], [256, 1, 1])
    }

    /// As `rms_norm` of `x` with `w` into a row, then [`Ctx::rotate`] of that row for input `i` (a whole hidden row): the same
    /// bits in one kernel.
    #[allow(clippy::too_many_arguments)]
    fn norm_rotate(
        &self,
        enc: &Encoder,
        x: &Buffer,
        w: &Buffer,
        lp: &LayerParams,
        lin: &Linear,
        i: usize,
        to: Arg,
    ) -> Result<()> {
        let (_, _, signs, _) = lin.quantized()?;
        let p = self.params;
        let args = [self.rows(x, HIDDEN), w.into(), signs, self.steps(i), to, p.at(lp.dh), p.at(lp.eps)];
        enc.dispatch(&self.s.pipes.norm_rotate, &args, [256, self.t, 1], [256, 1, 1])
    }

    /// `h += norm(a) * wa` (`norm_add`), then [`Ctx::norm_rotate`] of the new `h` with `w` for input `i`: the same bits in one kernel.
    #[allow(clippy::too_many_arguments)]
    fn norm_add_rotate(
        &self,
        enc: &Encoder,
        (a, wa): (&Buffer, &Buffer),
        h: &Buffer,
        w: &Buffer,
        lp: &LayerParams,
        lin: &Linear,
        i: usize,
        to: Arg,
    ) -> Result<()> {
        let (_, _, signs, _) = lin.quantized()?;
        let p = self.params;
        let args = [
            self.rows(a, HIDDEN),
            wa.into(),
            self.rows(h, HIDDEN),
            w.into(),
            signs,
            self.steps(i),
            to,
            p.at(lp.dh),
            p.at(lp.peps),
            p.at(lp.eps),
        ];
        enc.dispatch(&self.s.pipes.norm_add_rotate, &args, [256, self.t, 1], [256, 1, 1])
    }

    fn grid(&self, n: usize) -> [usize; 3] {
        [n / 4, self.t.div_ceil(4), 1]
    }

    /// The whole result of `w` from the outputs `from`.. of a product with input `i`.
    fn store(&self, enc: &Encoder, y: &[Surface; 2], from: usize, i: usize, w: &Linear, out: &Buffer) -> Result<()> {
        let (_, scale, _, _) = w.quantized()?;
        let width = if i == 0 { QKVG_WIDTH } else { HIDDEN };
        let d = self.params.u32s(&[from as u32, 0, w.n as u32, width as u32])?;
        let args =
            [(&y[0].buf).into(), (&y[1].buf).into(), self.steps(i), scale, self.rows(out, w.n), self.params.at(d)];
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

    /// A test's hook: the product after `after` more products of the next Neural Engine pass fails to be queued, as an encoding error
    /// would (the pass ends in an error and the next one must run as if nothing had happened).
    pub fn inject_ane_failure(&mut self, after: usize) {
        if let Some(a) = self.ane.as_mut() {
            a.fail_after = Some(after as u64);
        }
    }

    /// Turns the Neural Engine's pass off: every product runs on the GPU (what `MICRINF_MUSE_ANE=0` does at load).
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

    /// The shortest prompt of at least `from` tokens of which the plan reads a pass on the Neural Engine (as
    /// [`Self::passes`] cuts it; None: no such prompt up to a chunk). For the tests: the route table decides which
    /// lengths go to the Neural Engine, so a test asks for a length here instead of a fixed one.
    pub fn first_ane_length(&self, from: usize) -> Option<usize> {
        (from.max(MAX_ROWS + 1)..=CHUNK).find(|&n| self.passes(n).iter().any(|&t| self.ane_fits(t)))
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
        if !drain_products(&a.runner, first.is_some(), (a.inputs, a.aux), a.n, a.pushed, PRODUCTS_END_MS) {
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

    /// Piece `j` of `down` joins the sum.
    /// `y`: its results; `own`: they hold the rows of `cx` only (else they are the whole pass's, the rows from `cx.row0` on).
    #[allow(clippy::too_many_arguments)]
    fn ane_add(
        &self,
        enc: &Encoder,
        cx: &Ctx,
        sums: &Buffer,
        l: &Layer,
        j: usize,
        y: &[Surface; 2],
        own: bool,
    ) -> Result<()> {
        let (_, scale, _, _) = l.ffn_down.quantized()?;
        let d = cx.params.u32s(&[[1, 0, 2][j], 0, HIDDEN as u32, HIDDEN as u32])?;
        let [y_at, xs_at, out_at, acc_at] = add_offsets(xw(cx.s.rows), cx.row0, HIDDEN);
        let y_at = if own { 0 } else { y_at };
        let args = [
            Arg { buf: &y[0].buf, offset: y_at },
            Arg { buf: &y[1].buf, offset: y_at },
            Arg { buf: &cx.xs[3 + j], offset: xs_at },
            scale,
            Arg { buf: &self.s.proj, offset: out_at },
            cx.params.at(d),
            Arg { buf: sums, offset: acc_at },
        ];
        enc.dispatch(&cx.s.pipes.add, &args, cx.grid(HIDDEN), [16, 16, 1])
    }

    /// The end of the last layer `i`: the last piece of `down`, the residual, the draft's features (the end of another layer is
    /// joined with the start of the next).
    #[allow(clippy::too_many_arguments)]
    fn ane_finish(
        &self,
        enc: &Encoder,
        adds: &[(&Ctx, &[Surface; 2], bool)],
        sums: &Buffer,
        l: &Layer,
        lp: &LayerParams,
        i: usize,
        t: usize,
    ) -> Result<()> {
        for &(cx, y, own) in adds {
            self.ane_add(enc, cx, sums, l, 2, y, own)?;
        }
        self.ane_norm_add(enc, &l.post_ffn_norm, lp, t)?;
        self.ane_capture(enc, lp, i, t)
    }

    /// The draft's features of layer `i` (its residual is complete).
    fn ane_capture(&self, enc: &Encoder, lp: &LayerParams, i: usize, t: usize) -> Result<()> {
        if let Some((ids, feats)) = &self.capture {
            if ids.contains(&i) {
                let args = [(&self.s.h).into(), feats.into(), self.params.at(lp.cap)];
                enc.dispatch(&self.pipes.copy_cols, &args, [(t * HIDDEN).next_multiple_of(256), 1, 1], [256, 1, 1])?;
            }
        }
        Ok(())
    }

    /// `h += norm(proj)`
    fn ane_norm_add(&self, enc: &Encoder, w: &Buffer, lp: &LayerParams, t: usize) -> Result<()> {
        let args =
            [(&self.s.proj).into(), w.into(), (&self.s.h).into(), self.params.at(lp.dh), self.params.at(lp.peps)];
        enc.dispatch(&self.pipes.norm_add, &args, [t * 256, 1, 1], [256, 1, 1])
    }

    /// q, gate, k and v of the rows of `cx` from the results `y` of their product.
    fn ane_qkvg(&self, enc: &Encoder, cx: &Ctx, y: &[Surface; 2], l: &Layer) -> Result<()> {
        let sc = &self.s;
        cx.store(enc, y, 0, 0, &l.q, &sc.q)?;
        cx.store(enc, y, ATTENTION_WIDTH, 0, &l.gate, &sc.g)?;
        cx.store(enc, y, 2 * ATTENTION_WIDTH, 0, &l.k, &sc.k)?;
        cx.store(enc, y, 2 * ATTENTION_WIDTH + KV_WIDTH, 0, &l.v, &sc.v)
    }

    /// The slices of an attention of `t` rows of layer `i` from position `pos` on ([`slice_rows`]): first row, rows, their dims.
    fn attention_slices(&self, kv: &Kv, i: usize, pos: usize, t: usize) -> Result<Vec<(usize, usize, usize)>> {
        slice_rows(t)
            .into_iter()
            .map(|(at, n)| Ok((at, n, self.params.put(&self.attn_dims(kv, i, n, pos + at))?)))
            .collect()
    }

    /// Cache rows and attention of layer `i` from q, k, v and the gate: the `t` rows from `row0` on, with the dims `attn`.
    #[allow(clippy::too_many_arguments)]
    fn ane_attention(
        &self,
        enc: &Encoder,
        kv: &Kv,
        i: usize,
        lp: &LayerParams,
        attn: usize,
        row0: usize,
        t: usize,
        slices: &[(usize, usize, usize)],
    ) -> Result<()> {
        let (cfg, s, lk, params) = (&self.cfg, &self.s, &kv.layers[i], &self.params);
        fn part(buf: &Buffer, row0: usize, width: usize) -> Arg<'_> {
            Arg { buf, offset: row0 * width * 2 }
        }
        let rows = |buf, width| part(buf, row0, width);
        let sc: [Arg; 4] = match &lk.scales {
            Some(b) => [(&b[0]).into(), (&b[1]).into(), (&b[2]).into(), (&b[3]).into()],
            None => [(&lk.k).into(), (&lk.k).into(), (&lk.v).into(), (&lk.v).into()],
        };
        let (q, k, v) = (rows(&s.q, ATTENTION_WIDTH), rows(&s.k, KV_WIDTH), rows(&s.v, KV_WIDTH));
        let tree = params.at(lp.span.tree);
        let args = [q, k, v, (&lk.k).into(), (&lk.v).into(), params.at(attn), sc[0], sc[1], sc[2], sc[3], tree];
        enc.dispatch(&self.pipes.qk_prepare, &args, [t * 128, cfg.heads + cfg.kv_heads, 1], [128, 1, 1])?;
        // the attention of all rows at once, or slice by slice (rows from the part's first, their rows, their dims): a row's
        // result does not depend on the call's other rows, and between the dispatches the GPU can take another queue's work
        let whole = [(0, t, attn)];
        for &(at, n, dims) in if slices.is_empty() { &whole[..] } else { slices } {
            let rows = |buf, width| part(buf, row0 + at, width);
            crate::muse::attention::causal(
                enc,
                &self.pipes,
                params,
                (
                    rows(&s.q, ATTENTION_WIDTH),
                    (&lk.k).into(),
                    (&lk.v).into(),
                    rows(&s.g, ATTENTION_WIDTH),
                    rows(&s.ao, ATTENTION_WIDTH),
                    &s.part,
                ),
                sc,
                if lk.scales.is_some() { self.kv_mode() } else { KvMode::Bf16 },
                dims,
                n,
                cfg.heads,
                cfg.kv_heads,
                // (the position of the call's first row: what a call of few rows counts its runs of keys from)
                crate::muse::attention::Span { pos0: lp.span.pos0 + row0 + at, ..lp.span },
            )?;
        }
        Ok(())
    }
}

mod encode;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod bcq;

#[cfg(test)]
mod tcq;
