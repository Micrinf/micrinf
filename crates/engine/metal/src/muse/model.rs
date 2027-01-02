//! The forward pass: embedding, 52 layers, head. One `Model` owns the GPU, the weights, the pipelines and the scratch
//! buffers of one pass; the caches are a separate `Kv` (one per conversation).
use std::path::Path;

use crate::device::gpu::{Arg, Buffer, Encoder, Gpu};
use micrinf_engine_common::{Error, Result};

use crate::muse::config::MuseConfig;
use crate::muse::kernels::Pipes;
use crate::muse::kv::{Kv, KvMode, CHUNK};
use crate::muse::linear::Params;
use crate::muse::weights::{Format, Linear, Weights};

mod ane_pass;
mod measure;
mod merged;
pub use ane_pass::AnePass;

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    o: Linear,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
    /// `1 + weight` of the four centered norms
    input_norm: Buffer,
    post_attn_norm: Buffer,
    pre_ffn_norm: Buffer,
    post_ffn_norm: Buffer,
}

struct Scratch {
    h: Buffer,
    xn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    g: Buffer,
    ao: Buffer,
    proj: Buffer,
    ff_g: Buffer,
    ff_u: Buffer,
    ff_a: Buffer,
    /// the runs of the attention of a few rows before they are joined
    part: Buffer,
}

/// An image's rows to put over the embeddings of `count` tokens from token `at` of the ids of a [`Model::forward`]: rows
/// `src ..` of `rows` (fp16, hidden values per row).
#[derive(Clone)]
pub struct Inject {
    pub rows: Buffer,
    pub at: usize,
    pub src: usize,
    pub count: usize,
}

pub struct Model {
    pub cfg: MuseConfig,
    kv_mode: KvMode,
    pub gpu: Gpu,
    pub(crate) pipes: Pipes,
    pub(crate) embed: Linear,
    pub(crate) head: Linear,
    layers: Vec<Layer>,
    final_norm: Buffer,
    s: Scratch,
    pub(crate) params: Params,
    tokens: Buffer,
    /// logits of the last `n` rows of the last pass, `[n][vocab]` f32 (n <= MAX_ROWS)
    pub logits: Buffer,
    /// layer outputs the draft model reads (`enable_capture`), rows `[CHUNK][layers.len() * hidden]`
    capture: Option<(Vec<usize>, Buffer)>,
    /// the prompt pass with its weight products on the Neural Engine (`enable_ane`)
    ane: Option<AnePass>,
    /// the images' rows to put over the embeddings in the next [`Model::forward`] ([`Model::set_images`]); then, of the pass being
    /// run, each as its buffer, first row of the pass, first row of the image's rows and number of rows; then their parameter slots
    images: Vec<Inject>,
    inject_pass: Vec<(Buffer, usize, usize, usize)>,
    inject_now: Vec<(Buffer, usize, usize)>,
    /// the rows of the pass being run when they are a tree of drafts: position and a bit for every row of the pass it sees
    tree: Option<Vec<[u32; 2]>>,
    /// tokens of the prompt pass that runs which are through, about (by the layers done): a status shows them
    pub progress: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// GPU seconds of the passes so far (the command buffers' own timestamps), for the benchmarks
    pub gpu_seconds: f64,
    /// Profiling: when set, a pass encodes only the kernels of this stage (see [`STAGES`]); the other stages' results are garbage.
    only: std::cell::Cell<Option<&'static str>>,
    /// Forces the route of a pass (Some(true): the Neural Engine, Some(false): the GPU) while the first start measures them
    route: std::cell::Cell<Option<bool>>,
    /// the attention scratch of the second and later sequences of a merged pass (made at the first such pass)
    merged_parts: Vec<Buffer>,
    // Held only to keep the mappings alive; declared last so Metal no-copy buffers drop and unpin before munmap.
    _weights: Weights,
}

/// The stages [`Model::profile`] times one by one: every kernel of a pass belongs to one.
pub const STAGES: [&str; 13] = [
    "embed",
    "norm",
    "quant",
    "qkvg",
    "prep",
    "attn_sliding",
    "attn_global",
    "o",
    "gate_up",
    "silu",
    "down",
    "capture",
    "head",
];

/// Command buffers one pass is split into (the GPU runs the first while the next is encoded).
const LAUNCHES: usize = 4;

/// The parameter slots (see [`Params`]) of one layer's kernels.
struct LayerParams {
    span: crate::muse::attention::Span,
    dh: usize,
    eps: usize,
    peps: usize,
    attn: usize,
    cap: usize,
    act: usize,
}

#[derive(Clone, Copy)]
struct HeadParams {
    n: usize,
    first: usize,
    d1: usize,
    eps: usize,
    cap: usize,
    count: usize,
}

/// The scales and offsets of a layer's quantized KV rows; for bf16 rows any buffers (never read).
fn scales(lk: &crate::muse::kv::LayerKv) -> [Arg<'_>; 4] {
    match &lk.scales {
        Some(b) => [(&b[0]).into(), (&b[1]).into(), (&b[2]).into(), (&b[3]).into()],
        None => [(&lk.k).into(), (&lk.k).into(), (&lk.v).into(), (&lk.v).into()],
    }
}

/// Row `row` of a scratch buffer whose rows are `width` bytes.
fn at(b: &Buffer, row: usize, width: usize) -> Arg<'_> {
    Arg { buf: b, offset: row * width }
}

/// The rows of one sequence in a layer's pass: rows `row .. row + rows` of the scratch, written to `kv`, attending with the
/// parameters of `lp` (its `attn` and `span`) and the attention scratch `part`.
struct SeqRows<'a> {
    kv: &'a Kv,
    lp: &'a LayerParams,
    row: usize,
    rows: usize,
    part: &'a Buffer,
}

/// What a pass computes at its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// nothing (a prefill chunk that is not the last)
    Nothing,
    /// the logits of the last `n` rows (1 <= n <= [`MAX_ROWS`])
    Rows(usize),
}

/// Most rows whose logits one pass returns (the verify block).
pub const MAX_ROWS: usize = 16;

/// Target layers a draft model may read: the rotation buffer's rows hold this many layers of `hidden` values.
pub const TARGET_TAPS: usize = 5;

fn f32_buffer(gpu: &Gpu, v: &[f32]) -> Result<Buffer> {
    gpu.buffer_from(v).map_err(|e| Error(e.0))
}

/// MICRINF_MUSE_NO_FUSE set: the RMS norm and the rotation run as two kernels (read once per process).
fn no_fuse() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("MICRINF_MUSE_NO_FUSE").is_some())
}

impl Model {
    /// Loads the text model of the folder `dir` (the vision shard, if present, is mapped but never read).
    pub fn load(dir: &Path) -> Result<Model> {
        Self::load_with_kv(dir, KvMode::Int8)
    }

    pub(super) fn load_with_kv(dir: &Path, kv_mode: KvMode) -> Result<Model> {
        let cfg = MuseConfig::load(dir)?;
        let gpu = Gpu::new()?;
        let weights = Weights::open(dir)?;
        // (a slim folder of a v5 edition may keep few trellis matrices of its own: its pack has the others)
        if weights.trellis_bits().is_empty() && weights.pack_matrices().is_empty() {
            return Err(Error(format!(
                "{}: no trellis matrices: this is not a Muse Glimmer model of this engine",
                dir.display()
            )));
        }
        crate::muse::codes::Book::C5.check_int8_range()?;
        crate::muse::codes::Book::C8.check_int8_range()?;
        let mut pipes = Pipes::new(&gpu)?;
        // every segment size of the edition (the quantized draft model has 8-bit matrices the target does not)
        pipes.enable_trellis(&gpu, &[192, 256, 320, 384, 448, 512, 640, 1024])?;
        let (h, qd, kd, ff) = (cfg.hidden, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.inter);
        let lm = "model.language_model.";
        let norm = |name: &str, centered: bool| -> Result<Buffer> {
            let mut w = weights.floats(name)?;
            if centered {
                w.iter_mut().for_each(|x| *x += 1.0);
            }
            f32_buffer(&gpu, &w)
        };
        let mut layers = Vec::new();
        for i in 0..cfg.layers {
            let p = format!("{lm}layers.{i}.");
            layers.push(Layer {
                q: weights.linear(&gpu, &format!("{p}self_attn.q_proj"), qd, h)?,
                k: weights.linear(&gpu, &format!("{p}self_attn.k_proj"), kd, h)?,
                v: weights.linear(&gpu, &format!("{p}self_attn.v_proj"), kd, h)?,
                gate: weights.linear(&gpu, &format!("{p}self_attn.gate_proj"), qd, h)?,
                o: weights.linear(&gpu, &format!("{p}self_attn.o_proj"), h, qd)?,
                ffn_gate: weights.linear(&gpu, &format!("{p}mlp.gate_proj"), ff, h)?,
                ffn_up: weights.linear(&gpu, &format!("{p}mlp.up_proj"), ff, h)?,
                ffn_down: weights.linear(&gpu, &format!("{p}mlp.down_proj"), h, ff)?,
                input_norm: norm(&format!("{p}input_layernorm.weight"), true)?,
                post_attn_norm: norm(&format!("{p}post_attention_layernorm.weight"), true)?,
                pre_ffn_norm: norm(&format!("{p}pre_feedforward_layernorm.weight"), true)?,
                post_ffn_norm: norm(&format!("{p}post_feedforward_layernorm.weight"), true)?,
            });
        }
        let b = |n: usize| gpu.buffer(n * 2).map_err(|e| Error(e.0));
        let s = Scratch {
            h: b(CHUNK * h)?,
            xn: b(CHUNK * h)?,
            q: b(CHUNK * qd)?,
            k: b(CHUNK * kd)?,
            v: b(CHUNK * kd)?,
            g: b(CHUNK * qd)?,
            ao: b(CHUNK * qd)?,
            proj: b(CHUNK * h)?,
            ff_g: b(CHUNK * ff)?,
            ff_u: b(CHUNK * ff)?,
            ff_a: b(CHUNK * ff)?,
            part: crate::muse::attention::partial_buffer(&gpu, cfg.heads)?,
        };
        let mut params = Params::new(&gpu)?;
        // the draft's fc reads the tapped layers ([`TARGET_TAPS`] x hidden values per row; a draft with more is refused when it loads)
        params.enable_rotation(&gpu, CHUNK, ff.max(TARGET_TAPS * h))?;
        // (MICRINF_MUSE_ANE=0: every product on the GPU)
        let ane = std::env::var("MICRINF_MUSE_ANE").as_deref() != Ok("0");
        let mut model = Model {
            kv_mode,
            ane: None,
            images: Vec::new(),
            inject_pass: Vec::new(),
            inject_now: Vec::new(),
            progress: Default::default(),
            tree: None,
            embed: weights.linear(&gpu, &format!("{lm}embed_tokens"), cfg.vocab, h)?,
            head: weights.linear(&gpu, "lm_head", cfg.vocab, h)?,
            final_norm: norm(&format!("{lm}norm.weight"), false)?,
            tokens: gpu.buffer(CHUNK * 4)?,
            logits: gpu.buffer(MAX_ROWS * cfg.vocab * 4)?,
            capture: None,
            gpu_seconds: 0.0,
            only: std::cell::Cell::new(None),
            route: std::cell::Cell::new(None),
            merged_parts: Vec::new(),
            params,
            layers,
            s,
            _weights: weights,
            pipes,
            gpu,
            cfg,
        };
        if ane {
            if let Err(e) = model.enable_ane() {
                eprintln!(
                    "warning: the Neural Engine cannot be used ({}): prompts are read on the GPU, more slowly",
                    e.0
                );
            }
        }
        Ok(model)
    }

    /// How the global layers store their K / V rows: INT8 by default, BF16 for the 16-bit cache.
    pub fn kv_mode(&self) -> KvMode {
        self.kv_mode
    }

    pub fn new_kv(&self, capacity: usize) -> Result<Kv> {
        Kv::new(&self.gpu, &self.cfg, capacity, self.kv_mode())
    }

    /// The residual stream after the embedding (`layer` 0) or after layer `layer - 1`, as raw bf16, for `t` tokens.
    fn read_h(&self, t: usize) -> Vec<u16> {
        let mut v = self.s.h.to_vec::<u16>();
        v.truncate(t * self.cfg.hidden);
        v
    }

    /// Whether [`Model::forward_tree`] works with this model's cache rows and GPU.
    pub fn trees(&self) -> bool {
        self.pipes.attention_rows.is_some() && self.cfg.heads == 16 * self.cfg.kv_heads
    }

    /// A pass over a tree of drafts (at most [`MAX_ROWS`] rows, parents before children): row i is the token `ids[i]` at position
    /// `rows[i][0]`, and sees the cache and the rows of the bits of `rows[i][1]` (its ancestors and itself). Leaves the logits of every row;
    /// the cache and the features hold the rows in the order given: [`Model::keep_path`] afterwards.
    pub fn forward_tree(&mut self, kv: &mut Kv, ids: &[u32], rows: &[[u32; 2]]) -> Result<()> {
        if ids.len() != rows.len() || ids.len() > MAX_ROWS || !self.trees() {
            return Err(Error(format!("a tree of {} rows", ids.len())));
        }
        self.tree = Some(rows.to_vec());
        let r = self.forward(kv, ids, Want::Rows(ids.len()), None);
        self.tree = None;
        r
    }

    /// After a pass over a tree from position `pos0`: the rows `path` (ascending, the first is row 0) stay, in consecutive slots, the others
    /// are forgotten; the captured features likewise.
    pub fn keep_path(&self, kv: &mut Kv, pos0: usize, path: &[usize]) {
        self.keep_path_at(kv, pos0, path, 0);
    }

    /// [`Model::keep_path`] for a tree whose rows are the pass's from row `row0` on (its features likewise).
    pub fn keep_path_at(&self, kv: &mut Kv, pos0: usize, path: &[usize], row0: usize) {
        kv.keep_path(pos0, path, self.cfg.kv_heads);
        if let Some((ids, f)) = &self.capture {
            // SAFETY: the pass has completed (`forward` waits); no other view of the buffer
            let b = unsafe { f.as_mut_slice::<u8>() };
            let w = ids.len() * self.cfg.hidden * 2;
            for (d, &r) in path.iter().enumerate().filter(|(d, r)| d != *r) {
                b.copy_within((row0 + r) * w..(row0 + r + 1) * w, (row0 + d) * w);
            }
        }
        kv.len = pos0 + path.len();
    }

    /// Runs `ids` through the model at positions `kv.len..`, appends their K/V to `kv`, and leaves the logits of the
    /// last token in `self.logits`. With `trace`, the residual stream after the embedding and after every layer is
    /// passed to it (each layer is then its own command buffer).
    pub fn forward(
        &mut self,
        kv: &mut Kv,
        ids: &[u32],
        want: Want,
        mut trace: Option<&mut dyn FnMut(usize, Vec<u16>)>,
    ) -> Result<()> {
        let mut done = 0;
        let final_want = want;
        let mut passes = self.passes(ids.len()).into_iter();
        let images = std::mem::take(&mut self.images);
        while done < ids.len() {
            let n = passes.next().unwrap_or(ids.len() - done);
            let want = if done + n == ids.len() { final_want } else { Want::Nothing };
            // the images' rows that fall inside this pass, with the pass's own token numbers
            self.inject_pass.clear();
            for im in &images {
                let (a, b) = (im.at.max(done), (im.at + im.count).min(done + n));
                if a < b {
                    self.inject_pass.push((im.rows.clone(), a - done, im.src + a - im.at, b - a));
                }
            }
            self.chunk(kv, &ids[done..done + n], want, &mut trace)?;
            done += n;
        }
        self.inject_pass.clear();
        self.inject_now.clear();
        Ok(())
    }

    /// The rows of images to put over the embeddings of the tokens of the next [`Model::forward`] (consumed by it).
    pub fn set_images(&mut self, images: Vec<Inject>) {
        self.images = images;
    }

    fn chunk(
        &mut self,
        kv: &mut Kv,
        ids: &[u32],
        want: Want,
        trace: &mut Option<&mut dyn FnMut(usize, Vec<u16>)>,
    ) -> Result<()> {
        let t = ids.len();
        if kv.len + t > kv.capacity {
            return Err(Error(format!("context of {} tokens exceeds the capacity {}", kv.len + t, kv.capacity)));
        }
        // SAFETY: the GPU is idle (every pass is waited for before `forward` returns); no other view of the buffer
        unsafe { self.tokens.as_mut_slice::<u32>()[..t].copy_from_slice(ids) };
        let pos0 = kv.len;
        self.params.reset();
        let h = self.cfg.hidden;
        let embed = {
            let d = self.params.u32s(&[t as u32, 0, h as u32, 0])?;
            let e = self.params.f32s(&[self.cfg.rms_eps])?;
            (d, e)
        };
        self.inject_now.clear();
        for (rows, dest, src, count) in std::mem::take(&mut self.inject_pass) {
            let slot = self.params.u32s(&[dest as u32, src as u32, h as u32, 0])?;
            self.inject_now.push((rows, slot, count));
        }
        let mut lps = Vec::with_capacity(self.cfg.layers);
        for i in 0..self.cfg.layers {
            lps.push(self.layer_params(kv, i, t, pos0)?);
        }
        let head = match want {
            Want::Rows(n) => Some(self.head_params(t, n.min(t))?),
            Want::Nothing => None,
        };
        if trace.is_some() {
            // each step of the pass on its own, the residual stream read after it
            self.gpu.run(|enc| self.encode_embed(enc, t, embed)).map_err(|e| Error(e.0))?;
            if let Some(f) = trace.as_mut() {
                f(0, self.read_h(t));
            }
            for (i, lp) in lps.iter().enumerate() {
                self.gpu.run(|enc| self.encode_layer(enc, kv, i, t, lp)).map_err(|e| Error(e.0))?;
                if let Some(f) = trace.as_mut() {
                    f(i + 1, self.read_h(t));
                }
            }
            if let Some(hp) = head {
                self.gpu.run(|enc| self.encode_head(enc, t, hp)).map_err(|e| Error(e.0))?;
            }
        } else if self.ane_fits(t) {
            self.ane_chunk(kv, t, embed, &lps, head)?;
        } else {
            // the layers in a few command buffers, submitted at once: the GPU runs one while the CPU encodes the next
            let per = self.cfg.layers.div_ceil(LAUNCHES);
            let mut pending = Vec::new();
            for (b, group) in lps.chunks(per).enumerate() {
                let first = b * per;
                pending.push(
                    self.gpu
                        .submit_concurrent(|enc| {
                            if first == 0 {
                                self.encode_embed(enc, t, embed)?;
                            }
                            for (j, lp) in group.iter().enumerate() {
                                self.encode_layer(enc, kv, first + j, t, lp)?;
                            }
                            if first + group.len() == lps.len() {
                                if let Some(hp) = head {
                                    self.encode_head(enc, t, hp)?;
                                }
                            }
                            Ok(())
                        })
                        .map_err(|e| Error(e.0))?,
                );
            }
            for p in pending {
                self.gpu_seconds += p.wait().map_err(|e| Error(e.0))?.seconds;
            }
        }
        kv.len += t;
        Ok(())
    }

    /// Whether the kernels of `stage` are encoded (always, unless a profile run selected one stage).
    fn on(&self, stage: &str) -> bool {
        self.only.get().is_none_or(|o| o == stage)
    }

    /// GPU seconds of one pass over `ids` per stage ([`STAGES`]) and in one piece: the kernels of one stage alone are run
    /// back to back (all layers), so the sum is the time of the kernels and the rest of the whole pass is what the stages
    /// leave out (gaps between kernels, overlap). The cache grows as in a normal pass; the outputs are garbage.
    pub fn profile(&mut self, kv: &mut Kv, ids: &[u32], want: Want) -> Result<(Vec<(&'static str, f64)>, f64)> {
        let (len, t) = (kv.len, ids.len());
        let before = self.gpu_seconds;
        self.chunk(kv, ids, want, &mut None)?;
        let whole = self.gpu_seconds - before;
        let mut out = Vec::new();
        for st in STAGES {
            kv.len = len;
            self.only.set(Some(st));
            let b = self.gpu_seconds;
            let r = self.chunk(kv, ids, want, &mut None);
            self.only.set(None);
            r?;
            out.push((st, self.gpu_seconds - b));
        }
        kv.len = len + t;
        Ok((out, whole))
    }

    fn encode_embed(&self, enc: &Encoder, t: usize, (d, e): (usize, usize)) -> Result<()> {
        if !self.on("embed") {
            return Ok(());
        }
        let (pipes, s, params) = (&self.pipes, &self.s, &self.params);
        if let Format::Trellis { words, scale, signs, .. } = &self.embed.fmt {
            let t_pipes = pipes.trellis.as_ref().ok_or_else(|| Error("no trellis pipelines".into()))?;
            enc.dispatch(
                &t_pipes.embed,
                &[
                    (&self.tokens).into(),
                    words.arg(),
                    scale.arg(),
                    signs.arg(),
                    (&s.h).into(),
                    params.at(d),
                    params.at(e),
                ],
                [t * 256, 1, 1],
                [256, 1, 1],
            )
            .map_err(|e| Error(e.0))?;
            enc.barrier();
            // the pads' rows: the image's, not the token's
            for (rows, slot, count) in &self.inject_now {
                let args = [rows.into(), (&s.h).into(), params.at(*slot)];
                enc.dispatch(&pipes.inject_rows, &args, [self.cfg.hidden, *count, 1], [256, 1, 1])
                    .map_err(|e| Error(e.0))?;
            }
            if !self.inject_now.is_empty() {
                enc.barrier();
            }
            return Ok(());
        }
        Err(Error("the embedding must be trellis codes".into()))
    }

    /// The parameter slots of layer `i`'s kernels.
    fn layer_params(&mut self, kv: &Kv, i: usize, t: usize, pos0: usize) -> Result<LayerParams> {
        let attn = self.attn_dims(kv, i, t, pos0);
        let (cfg, params) = (&self.cfg, &mut self.params);
        let h = cfg.hidden;
        let lk = &kv.layers[i];
        let dh = params.u32s(&[t as u32, 0, h as u32, 0])?;
        let eps = params.f32s(&[cfg.rms_eps])?;
        let peps = params.f32s(&[cfg.post_eps])?;
        let attn = params.put(&attn)?;
        let cap = {
            let col = self.capture.as_ref().and_then(|(ids, _)| ids.iter().position(|&x| x == i)).unwrap_or(0);
            let stride = self.capture.as_ref().map(|(ids, _)| ids.len() * h).unwrap_or(0);
            params.u32s(&[t as u32, h as u32, stride as u32, (col * h) as u32])?
        };
        let act = params.u32s(&[(t * cfg.inter) as u32])?;
        let tree = match &self.tree {
            Some(rows) => params.u32s(rows.as_flattened())?,
            None => dh,
        };
        let window = if cfg.sliding[i] { cfg.window } else { 0 };
        let branches = match &self.tree {
            Some(rows) => {
                let off: Vec<u32> =
                    (0u32..).zip(rows).filter(|(i, r)| r[0] != pos0 as u32 + i).map(|(i, _)| i).collect();
                (if off.is_empty() { dh } else { params.u32s(&off)? }, off.len())
            }
            None => (dh, 0),
        };
        let span = crate::muse::attention::Span { pos0, window, slots: lk.slots, tree, branches };
        Ok(LayerParams { span, dh, eps, peps, attn, cap, act })
    }

    /// The `AttnDims` (muse_ops.metal) of `t` rows of layer `i` from position `pos0` on.
    fn attn_dims(&self, kv: &Kv, i: usize, t: usize, pos0: usize) -> Vec<u8> {
        let (cfg, lk) = (&self.cfg, &kv.layers[i]);
        let window = if cfg.sliding[i] { cfg.window as u32 } else { 0 };
        let mut b = Vec::new();
        for x in [t as u32, pos0 as u32, window, lk.slots as u32, cfg.heads as u32, cfg.kv_heads as u32] {
            b.extend(x.to_le_bytes());
        }
        for x in [(cfg.head_dim as f32).powf(-0.5), cfg.rms_eps, cfg.qk_scale, cfg.rope_theta[i]] {
            b.extend(x.to_le_bytes());
        }
        // the cache says how its rows are stored (a layer's rows are quantized when it has scales)
        let tree = if self.tree.is_some() { 16 } else { 0 };
        let flags = tree | if lk.scales.is_some() { self.kv_mode().flags() } else { 0 };
        b.extend(flags.to_le_bytes());
        b
    }

    fn encode_layer(&self, enc: &Encoder, kv: &Kv, i: usize, t: usize, lp: &LayerParams) -> Result<()> {
        self.encode_layer_of(enc, i, t, lp, &[SeqRows { kv, lp, row: 0, rows: t, part: &self.s.part }])
    }

    /// Layer `i` over `t` rows that belong to the sequences of `seqs` (one, or several in a merged pass): the products,
    /// norms and the activation take all rows at once (`lp`), the cache writes and the attention each sequence's own rows
    /// against its own cache.
    fn encode_layer_of(&self, enc: &Encoder, i: usize, t: usize, lp: &LayerParams, seqs: &[SeqRows]) -> Result<()> {
        let (cfg, pipes, s, l, params) = (&self.cfg, &self.pipes, &self.s, &self.layers[i], &self.params);
        let (h, ff) = (cfg.hidden, cfg.inter);
        let (qd, kd) = (cfg.heads * cfg.head_dim * 2, cfg.kv_heads * cfg.head_dim * 2);
        let (xn, hh): (Arg, Arg) = ((&s.xn).into(), (&s.h).into());
        let t_rows = t;
        // the trellis format: the input is rotated once for the products that read it (`w`: the first of them)
        let quant = |x: &Buffer, k: usize, w: &Linear| -> Result<()> {
            // a new group of products, also when the rotation is left out (a profile of one stage)
            params.begin_group();
            if !self.on("quant") {
                return Ok(());
            }
            let _ = k;
            w.rotate(enc, pipes, params, x.into(), t)
        };
        let lin = |st: &str, w: &Linear, x: &Buffer, out: &Buffer| -> Result<()> {
            if !self.on(st) {
                return Ok(());
            }
            let _ = x;
            w.apply_rotated(enc, pipes, params, out.into(), t, false)
        };
        // products that read one rotated input, side by side (their joins after one barrier)
        let group = |st: &str, ws: &[(&Linear, &Buffer)]| -> Result<()> {
            if !self.on(st) {
                return Ok(());
            }
            let ws: Vec<(&Linear, Arg)> = ws.iter().map(|(w, out)| (*w, Arg::from(*out))).collect();
            Linear::apply_rotated_group(enc, pipes, params, &ws, t, false)
        };
        let e = |r: Result<()>| r;
        let norm = |w: &Buffer, x: Arg, out: Arg| {
            if !self.on("norm") {
                return Ok(());
            }
            e(enc.dispatch(
                &pipes.rms_norm,
                &[x, w.into(), out, params.at(lp.dh), params.at(lp.eps)],
                [t * 256, 1, 1],
                [256, 1, 1],
            ))
        };
        let norm_add = |w: &Buffer, a: &Buffer| {
            if !self.on("norm") {
                return Ok(());
            }
            e(enc.dispatch(
                &pipes.norm_add,
                &[a.into(), w.into(), hh, params.at(lp.dh), params.at(lp.peps)],
                [t * 256, 1, 1],
                [256, 1, 1],
            ))
        };
        // the RMS norm joined with the rotation for an input of one piece (the bits of norm, then quant), unless switched off
        let t_pipes = pipes.trellis.as_ref();
        let joined = h == crate::muse::linear::PIECE && !no_fuse();
        // `x` normalized with `w` (after `h += norm(add.0) * add.1` when `add` is given), rotated for `lin`
        let norm_rotate = |add: Option<(&Buffer, &Buffer)>, w: &Buffer, lin: &Linear| -> Result<()> {
            params.begin_group();
            if !self.on("quant") {
                return Ok(());
            }
            let t = t_pipes.ok_or_else(|| Error("missing rotation pipeline".into()))?;
            let (_, _, signs, _) = lin.quantized()?;
            let (codes, steps) = params.rotation()?;
            match add {
                None => e(enc.dispatch(
                    &t.norm_rotate[0],
                    &[hh, w.into(), signs, steps.into(), codes.into(), params.at(lp.dh), params.at(lp.eps)],
                    [256, t_rows, 1],
                    [256, 1, 1],
                )),
                Some((a, wa)) => e(enc.dispatch(
                    &t.norm_rotate[1],
                    &[
                        a.into(),
                        wa.into(),
                        hh,
                        w.into(),
                        signs,
                        steps.into(),
                        codes.into(),
                        params.at(lp.dh),
                        params.at(lp.peps),
                        params.at(lp.eps),
                    ],
                    [256, t_rows, 1],
                    [256, 1, 1],
                )),
            }
        };
        // the command buffers are encoded concurrent: a barrier before every kernel that reads what the one before it wrote;
        // independent products (q, k, v, gate; ffn gate, up) have none between them
        let bar = || enc.barrier();
        if joined {
            norm_rotate(None, &l.input_norm, &l.q)?;
        } else {
            norm(&l.input_norm, hh, xn)?;
            bar();
            quant(&s.xn, h, &l.q)?;
        }
        bar();
        group("qkvg", &[(&l.q, &s.q), (&l.k, &s.k), (&l.v, &s.v), (&l.gate, &s.g)])?;
        bar();
        if self.on("prep") {
            for sr in seqs {
                let (lk, sp) = (&sr.kv.layers[i], sr.lp);
                let sc = scales(lk);
                e(enc.dispatch(
                    &pipes.qk_prepare,
                    &[
                        at(&s.q, sr.row, qd),
                        at(&s.k, sr.row, kd),
                        at(&s.v, sr.row, kd),
                        (&lk.k).into(),
                        (&lk.v).into(),
                        params.at(sp.attn),
                        sc[0],
                        sc[1],
                        sc[2],
                        sc[3],
                        params.at(sp.span.tree),
                    ],
                    [sr.rows * 128, cfg.heads + cfg.kv_heads, 1],
                    [128, 1, 1],
                ))?;
            }
        }
        bar();
        if self.on(if cfg.sliding[i] { "attn_sliding" } else { "attn_global" }) {
            for sr in seqs {
                let (lk, sp) = (&sr.kv.layers[i], sr.lp);
                crate::muse::attention::causal(
                    enc,
                    pipes,
                    params,
                    (
                        at(&s.q, sr.row, qd),
                        (&lk.k).into(),
                        (&lk.v).into(),
                        at(&s.g, sr.row, qd),
                        at(&s.ao, sr.row, qd),
                        sr.part,
                    ),
                    scales(lk),
                    if lk.scales.is_some() { self.kv_mode() } else { KvMode::Bf16 },
                    sp.attn,
                    sr.rows,
                    cfg.heads,
                    cfg.kv_heads,
                    sp.span,
                )?;
            }
        }
        bar();
        quant(&s.ao, cfg.heads * cfg.head_dim, &l.o)?;
        bar();
        lin("o", &l.o, &s.ao, &s.proj)?;
        bar();
        if joined {
            norm_rotate(Some((&s.proj, &l.post_attn_norm)), &l.pre_ffn_norm, &l.ffn_gate)?;
        } else {
            norm_add(&l.post_attn_norm, &s.proj)?;
            bar();
            norm(&l.pre_ffn_norm, hh, xn)?;
            bar();
            quant(&s.xn, h, &l.ffn_gate)?;
        }
        bar();
        group("gate_up", &[(&l.ffn_gate, &s.ff_g), (&l.ffn_up, &s.ff_u)])?;
        bar();
        if self.on("silu") {
            e(enc.dispatch(
                &pipes.silu_mul,
                &[(&s.ff_g).into(), (&s.ff_u).into(), (&s.ff_a).into(), params.at(lp.act)],
                [(t * ff).next_multiple_of(256), 1, 1],
                [256, 1, 1],
            ))?;
        }
        bar();
        quant(&s.ff_a, ff, &l.ffn_down)?;
        bar();
        lin("down", &l.ffn_down, &s.ff_a, &s.proj)?;
        bar();
        norm_add(&l.post_ffn_norm, &s.proj)?;
        bar();
        if let Some((ids, feats)) = &self.capture {
            if ids.contains(&i) && self.on("capture") {
                e(enc.dispatch(
                    &pipes.copy_cols,
                    &[hh, feats.into(), params.at(lp.cap)],
                    [(t * h).next_multiple_of(256), 1, 1],
                    [256, 1, 1],
                ))?;
            }
        }
        bar();
        Ok(())
    }

    /// The parameter slots of the head over the last `n` of `t` rows.
    fn head_params(&mut self, t: usize, n: usize) -> Result<HeadParams> {
        let (cfg, params) = (&self.cfg, &mut self.params);
        Ok(HeadParams {
            n,
            first: (t - n) * cfg.hidden * 2,
            d1: params.u32s(&[n as u32, 0, cfg.hidden as u32, 0])?,
            eps: params.f32s(&[cfg.rms_eps])?,
            cap: params.f32s(&[cfg.out_mult, cfg.softcap])?,
            count: params.u32s(&[(n * cfg.vocab) as u32])?,
        })
    }

    /// The logits of the rows `first .. first + n` (n <= [`MAX_ROWS`]) of the last pass (see [`Model::passes`]: a prompt can take several), left in `self.logits`: the
    /// quality checks read every position of a document this way.
    pub fn head_rows(&mut self, first: usize, n: usize) -> Result<()> {
        assert!(first + n <= CHUNK && n <= MAX_ROWS);
        self.params.reset();
        let hp = self.head_params(first + n, n)?;
        self.gpu.run(|enc| self.encode_head(enc, first + n, hp)).map_err(|e| Error(e.0))?;
        Ok(())
    }

    /// Final norm of the last `n` rows, lm_head, softcap -> `self.logits` (f32, `[n][vocab]`).
    fn encode_head(&self, enc: &Encoder, _t: usize, hp: HeadParams) -> Result<()> {
        if !self.on("head") {
            return Ok(());
        }
        let (cfg, pipes, s, params) = (&self.cfg, &self.pipes, &self.s, &self.params);
        let n = hp.n;
        let first = Arg { buf: &s.h, offset: hp.first };
        enc.dispatch(
            &pipes.rms_norm,
            &[first, (&self.final_norm).into(), (&s.xn).into(), params.at(hp.d1), params.at(hp.eps)],
            [n * 256, 1, 1],
            [256, 1, 1],
        )
        .map_err(|e| Error(e.0))?;
        enc.barrier();
        self.head.apply(enc, pipes, params, (&s.xn).into(), (&self.logits).into(), n, true)?;
        enc.barrier();
        enc.dispatch(
            &pipes.softcap,
            &[(&self.logits).into(), params.at(hp.cap), params.at(hp.count)],
            [(n * cfg.vocab).next_multiple_of(256), 1, 1],
            [256, 1, 1],
        )
        .map_err(|e| Error(e.0))
    }

    /// Makes later passes copy the outputs of layers `layers` (after each layer, as the draft model's features) into
    /// `[row][layers.len() * hidden]` rows, read with [`Model::features`].
    pub fn enable_capture(&mut self, layers: &[usize]) -> Result<()> {
        let b = self.gpu.buffer(CHUNK * layers.len() * self.cfg.hidden * 2)?;
        self.capture = Some((layers.to_vec(), b));
        Ok(())
    }

    /// The captured feature rows of the last pass (`None`: capture is off).
    pub fn features(&self) -> Option<&Buffer> {
        self.capture.as_ref().map(|(_, b)| b)
    }

    /// The logits of row `i` of the last pass's `Want::Rows(n)` (the last token for n = 1).
    pub fn logits_vec(&self, i: usize) -> Vec<f32> {
        // SAFETY: the pass that wrote the buffer has completed (every pass is waited for before `forward` returns)
        let all = unsafe { self.logits.as_slice::<f32>() };
        all[i * self.cfg.vocab..(i + 1) * self.cfg.vocab].to_vec()
    }
}
