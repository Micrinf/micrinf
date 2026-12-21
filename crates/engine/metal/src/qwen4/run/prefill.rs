//! Chunked prefill of the engine: [`PrefillHost`] over the engine's weights and state, [`Engine::prefill`] and the SSD
//! reads of a chunk's CPU inputs on their own thread.
use std::time::Instant;

use super::*;
use crate::device::gpu::{Arg, Cmd, Encoder};
use crate::device::gpu::{Error, Result};
use crate::qwen4::mtp::cycle::ngram_ctx_after;
use crate::qwen4::mtp::Embeddings;
use crate::qwen4::run::chunk::{
    AttnLayer, BankArgs, ChunkBuffers, HyperArgs, LinLayer, MixerLayer, MoeArgs, PleArgs, Prefill, PrefillHost, FW, QW,
};
use crate::qwen4::run::verify::EmbTable;
use crate::qwen4::run::H;
use crate::qwen4::weights::ngram::NGramTable;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Prefill pipelines and chunk buffers of an engine.
pub(crate) struct Pf {
    pub(crate) pre: Prefill,
    pub(crate) c: ChunkBuffers,
    /// decode head (two-stage lm_head on act.mixed -> act.logits, argmax -> act.out), recorded once per sequence (it
    /// binds the sequence's penalty buffer)
    pub(crate) head: HashMap<usize, Vec<Cmd>>,
    /// tokens the caller expects to prefill right after the next prefill call ([`Engine::prefill_hint`])
    hint: Vec<u32>,
    /// chunks being read for later calls (the hint's, and those of [`Engine::prefill_soon`]), oldest first
    ahead: Vec<Reading>,
    /// the tables the chunks' inputs are read from
    src: Source,
}

/// Chunks read ahead for later calls: the next one of a running prompt, and the first one of a new one that
/// interrupts it (16 MB each at 2048 rows).
const AHEAD: usize = 2;

/// Whether [`Engine::prefill_hint`] and [`Engine::prefill_soon`] are honoured (a knob for benchmarks; default on).
pub static READ_AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Result of [`Engine::prefill`].
#[derive(Clone, Copy, Debug)]
pub struct PrefillStats {
    /// greedy next token / logit index after the last prompt token
    pub step: Step,
    /// GPU time of the chunk command buffers (s) and time spent waiting for embeddings + n-gram rows (s)
    pub gpu_s: f64,
    pub cpu_s: f64,
    pub chunks: usize,
}

pub(crate) struct Host<'a> {
    pub(crate) e: &'a Engine,
    pub(crate) par: usize,
}

impl Engine {
    pub(crate) fn new_prefill(&self, rows: usize) -> Result<Pf> {
        let t = Instant::now();
        let mut pre = Prefill::new(&self.gpu, self.capacity, rows, self.kv, &self.codecs)?;
        pre.enable_c8(&self.gpu, &self.trellis_dense())?;
        let mut c = ChunkBuffers::new(&self.gpu, rows, self.capacity)?;
        if self.idx_stride > 0 {
            c = c.with_layer_idx(&self.gpu, self.layers.len())?;
        }
        let rec = Recorder::default();
        self.enc_lm(&rec)?;
        let head = HashMap::from([(self.slot, rec.finish())]);
        eprintln!("prefill pipelines + chunk buffers ({rows} rows) in {:.1} s", t.elapsed().as_secs_f64());
        let ngram = self.layers.iter().any(|l| l.ple.is_some()).then(|| self.ngram.table());
        let src = Source { emb: std::sync::Arc::new(self.embedding_table()?), ngram };
        Ok(Pf { pre, c, head, hint: Vec::new(), ahead: Vec::new(), src })
    }

    fn q<'a>(&'a self, l: &QLin) -> QW<'a> {
        let c = l.c8;
        QW {
            w: [self.wa(l.w), self.wa(l.s), self.wa(c.sg)],
            k: l.k,
            n: l.n,
            // (a fused pair of two rates: the second's bits shifted left by 4, as kernels/dense.metal's CK)
            bits: l.ck(),
            c8: c.n0,
            one_x: c.one_x,
        }
    }
    fn f<'a>(&'a self, l: &HLin) -> FW<'a> {
        FW { w: self.wa(l.w), k: l.k, n: l.n }
    }
    fn hyper_args<'a>(&'a self, h: &HyperW) -> HyperArgs<'a> {
        HyperArgs {
            norm: self.wa(h.norm),
            down: self.q(&h.down),
            up: self.q(&h.up),
            inject: h.inject.as_ref().map(|i| self.f(i)),
        }
    }

    /// The inputs of `tokens`, the next chunk of the selected sequence: the ones read ahead, else read from now.
    pub(crate) fn chunk_inputs(&mut self, tokens: &[u32]) -> Result<Reading> {
        let ctx = self.ngram.ctx0();
        let pf = self.pf.as_mut().expect("prefill buffers");
        if let Some(i) = pf.ahead.iter().position(|r| r.serves(tokens, &ctx)) {
            return Ok(pf.ahead.remove(i));
        }
        Reading::start(pf.src.clone(), tokens, &ctx)
    }

    /// Reads the inputs of `tokens` after the n-gram context `ctx` for a later call.
    fn read_ahead(&mut self, tokens: &[u32], ctx: &[i64]) {
        let Some(pf) = self.pf.as_mut() else { return };
        let on = READ_AHEAD.load(std::sync::atomic::Ordering::Relaxed);
        if !on || tokens.len() <= 4 || tokens.len() > pf.c.rows || pf.ahead.iter().any(|r| r.serves(tokens, ctx)) {
            return;
        }
        while pf.ahead.len() >= AHEAD {
            pf.ahead.remove(0);
        }
        // (no thread: that call reads its inputs itself)
        pf.ahead.extend(Reading::start(pf.src.clone(), tokens, ctx).ok());
    }

    /// Hint: a generation is about to start on a sequence that will hold `before` (its last tokens are enough) and
    /// prefill `next` in chunks of `rows` rows (0: the engine's). The inputs of its first chunk are read from now,
    /// while the caller switches conversations, and used if that is the chunk that comes. Outputs are unchanged either
    /// way.
    pub fn prefill_soon(&mut self, before: &[u32], next: &[u32], rows: usize) {
        let max = self.spec_chunk();
        let rows = if rows > 0 { rows.min(max) } else { max };
        let (n1, eos) = (self.cfg.ngram - 1, self.cfg.eos);
        let ctx = ngram_ctx_after(&vec![eos; n1], before, before.len(), n1);
        self.read_ahead(&next[..next.len().min(rows)], &ctx);
    }

    /// Hint: `next` are the tokens the caller will prefill right after the next prefill call (one chunk, as the
    /// scheduler's prefill units). Their CPU inputs (embedding rows, n-gram rows: uncached SSD reads) are then read
    /// while that call's last chunk runs on the GPU, and the following call uses them if its first chunk is these tokens
    /// after the same n-gram context. Outputs are unchanged either way.
    pub fn prefill_hint(&mut self, next: &[u32]) {
        if let Some(pf) = self.pf.as_mut() {
            pf.hint.clear();
            if next.len() > 4 && next.len() <= pf.c.rows {
                pf.hint.extend_from_slice(next);
            }
        }
    }

    /// Drops the inputs read ahead (16 MB a chunk) that no call has used.
    pub fn drop_read_ahead(&mut self) {
        if let Some(pf) = self.pf.as_mut() {
            pf.ahead.clear();
        }
    }

    /// A prompt of > 4 tokens runs in chunks of `EngineOpts::prefill_rows` rows (2048 default), each chunk as two command buffers (run/chunk.rs): A = the layers before the first PLE layer (they need
    /// only the token embeddings), B = the rest; the last chunk's B adds the final mixer and the decode engine's two-stage
    /// lm_head on the last row. A remainder of <= 4 tokens and prompts of <= 4 tokens take decode steps. CPU inputs (SSD reads, run/prefill.rs) overlap the GPU: a chunk's
    /// rows are read while the chunk before it runs (across calls too: [`Engine::prefill_hint`] names the next call's chunk,
    /// as the scheduler's one-chunk prefill units), the first chunk's from the moment the generation is about to start
    /// ([`Engine::prefill_soon`]), else while its A runs. The decode state (KV + indexer keys incl.
    /// every completed group key, DeltaNet + conv states, PLE conv state and n-gram context, conv ping-pong parity) is left
    /// exactly as decode steps would leave it, so decoding, snapshots and slots work unchanged after a prefill.
    ///
    /// Validation: apart from the routed-expert GEMM (experts_grouped_prefill_nax applies the trellis row scale after
    /// the MMA, so it rounds differently from a dequantize-then-matmul reference: same quality, chaotic divergence)
    /// every stage is bit-identical to the MLX reference op sequence; chunks at > 2051 tokens of context use the gather
    /// QSA path (identical to MLX's dense masked form until the first top-512 near-tie).
    ///
    /// Runs `tokens` (appended at position `pos`) through the model and returns the greedy next token, with the logits
    /// of the last token in [`Engine::logits`]. Chunks of `EngineOpts::prefill_rows` rows; <= 4 tokens (and a tail
    /// of <= 4) as decode steps.
    pub fn prefill(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<PrefillStats> {
        Ok(self.prefill_impl(tokens, progress, None)?.0)
    }

    /// As [`Engine::prefill`], polling `cancel` before every chunk and every tail decode step. Returns the stats and
    /// the number of tokens consumed (< tokens.len() when cancelled; the state is then exactly that of the consumed
    /// prefix, n-gram context included).
    pub fn prefill_cancellable(
        &mut self,
        tokens: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: &dyn Fn() -> bool,
    ) -> Result<(PrefillStats, usize)> {
        self.prefill_impl(tokens, progress, Some(cancel))
    }

    fn prefill_impl(
        &mut self,
        tokens: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<(PrefillStats, usize)> {
        if tokens.is_empty() {
            return Err(Error("prefill: no tokens".into()));
        }
        if self.long.is_some() {
            return self.long_prefill_cancellable(tokens, progress, cancel.unwrap_or(&|| false));
        }
        if self.pos + tokens.len() > self.region().len {
            return Err(Error(format!("context full ({} + {} > {})", self.pos, tokens.len(), self.region().len)));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(Error(format!("token {t} out of range")));
        }
        // (stats off: the process-wide phase is left alone, as in draft/mtp/cycle.rs)
        let _phase = crate::stats::on().then(crate::stats::prefill_scope);
        let rows = self.pf.as_ref().map(|p| p.c.rows).unwrap_or(0);
        // chunks of `rows` rows; a remainder of <= 4 tokens (or everything when prefill is off) runs as decode steps
        let (chunks, done) =
            micrinf_engine_common::vision::plan_chunks(tokens.len(), rows, self.last_image_row(self.pos, tokens.len()));
        let tail = &tokens[done..];
        let mut stats = PrefillStats {
            step: Step { token: 0, index: 0, gpu_s: 0.0, wall_s: 0.0 },
            gpu_s: 0.0,
            cpu_s: 0.0,
            chunks: 0,
        };
        let t0 = Instant::now();
        if self.ngram.ctx.is_empty() {
            self.ngram.ctx = self.ngram.ctx0();
        }
        let hint = self.pf.as_mut().map(|p| std::mem::take(&mut p.hint)).unwrap_or_default();
        let mut next: Option<Reading> = None;
        for (ci, &(c0, n)) in chunks.iter().enumerate() {
            if let Some(c) = cancel {
                if c() {
                    stats.step.wall_s = t0.elapsed().as_secs_f64();
                    return Ok((stats, c0));
                }
            }
            let last = c0 + n == tokens.len();
            let inp = match next.take() {
                Some(r) => r,
                None => self.chunk_inputs(&tokens[c0..c0 + n])?,
            };
            let following = chunks.get(ci + 1).map(|&(d, m)| &tokens[d..d + m]);
            let hint = if following.is_none() && tail.is_empty() { &hint[..] } else { &[] };
            let (gpu_s, cpu_s) = self.prefill_chunk(&tokens[c0..c0 + n], inp, last, &mut |e| {
                // B runs: the SSD is free for the next chunk's rows
                match following {
                    Some(f) => next = e.chunk_inputs(f).ok(),
                    None => e.read_ahead(hint, &e.ngram.ctx0()),
                }
            })?;
            stats.gpu_s += gpu_s;
            stats.cpu_s += cpu_s;
            stats.chunks += 1;
            progress(c0 + n, tokens.len());
        }
        if tail.is_empty() {
            let out = self.act.out.to_vec::<i32>();
            stats.step.token = out[1] as u32;
            stats.step.index = out[0] as u32;
        }
        // decode steps (the reference's last chunk of 1 token is a decode step; 2-4 rows take MLX's small-M routes there)
        if self.images_in(self.pos, tail.len()) {
            return Err(Error("prefill: image rows fall into the last tokens, which run as decode steps".into()));
        }
        for (j, &t) in tail.iter().enumerate() {
            if let Some(c) = cancel {
                if c() {
                    stats.step.wall_s = t0.elapsed().as_secs_f64();
                    return Ok((stats, done + j));
                }
            }
            let st = self.step(t)?;
            stats.gpu_s += st.gpu_s;
            stats.step = st;
        }
        stats.step.wall_s = t0.elapsed().as_secs_f64();
        Ok((stats, tokens.len()))
    }

    /// One chunk at position `self.pos` with the inputs `inp` (maybe still being read). GPU work: command buffer A
    /// (layers before the first PLE layer, which need only the embeddings) and B (the rest, final mixer [+ lm_head of
    /// the last row when `head`]), encoded while A runs and the n-gram rows arrive. `running` is called once B runs.
    /// Returns (GPU seconds, seconds spent waiting for inputs).
    fn prefill_chunk(
        &mut self,
        chunk: &[u32],
        inp: Reading,
        head: bool,
        running: &mut dyn FnMut(&mut Engine),
    ) -> Result<(f64, f64)> {
        let s = chunk.len();
        let pos = self.pos;
        if head && !self.pf.as_ref().unwrap().head.contains_key(&self.slot) {
            let rec = Recorder::default();
            self.enc_lm(&rec)?;
            let cmds = rec.finish();
            self.pf.as_mut().unwrap().head.insert(self.slot, cmds);
        }
        let tc = Instant::now();
        let new_groups = (pos / RATIO, (pos + s) / RATIO);
        let nl = self.layers.len();
        let first_ple = self.layers.iter().position(|l| l.ple.is_some()).unwrap_or(nl);
        let encode = |e: &Engine, lo: usize, hi: usize, fin: bool| -> Result<crate::device::gpu::Encoded> {
            let pf = e.pf.as_ref().unwrap();
            let host = Host { e, par: e.par };
            e.gpu.encode_concurrent(|enc: &Encoder| {
                for i in lo..hi {
                    match e.capture_slot(i) {
                        None => pf.pre.encode_layer(enc, &host, i, s, pos, new_groups, &pf.c)?,
                        Some(j) => {
                            // DFlash2 target features: the layer's attention input rows (c.m after part 0)
                            pf.pre.encode_layer_part(enc, &host, i, 0, s, pos, new_groups, &pf.c)?;
                            enc.barrier();
                            e.capture_rows(enc, Arg::from(&pf.c.m), j, s)?;
                            for part in 1..4 {
                                pf.pre.encode_layer_part(enc, &host, i, part, s, pos, new_groups, &pf.c)?;
                            }
                        }
                    }
                }
                // the final mixer only feeds the lm_head of the last row: skipped unless this chunk ends the prompt
                if fin && head {
                    pf.pre.encode_final(enc, &host, s, &pf.c)?;
                    pf.pre.copy_last_row(enc, &pf.c, Arg::from(&e.act.mixed))?;
                    enc.barrier();
                    enc.replay(&pf.head[&e.slot]);
                }
                Ok(())
            })
        };
        let width = self.ngram.width();
        let mut emb = inp.embeddings()?;
        self.patch_image_rows(&mut emb, pos, s);
        let mut wait_s = tc.elapsed().as_secs_f64();
        {
            let pf = self.pf.as_ref().unwrap();
            // SAFETY: the GPU is idle between chunks (every command buffer is waited for before returning)
            unsafe { pf.c.write_bus(&emb[..s * H]) };
            pf.pre.set_params(&pf.c, s, pos, new_groups);
            if !self.rope.is_empty() {
                pf.c.set_rope(&self.rope, s, pos, new_groups);
            }
        }
        // A also when the n-gram rows are ready: the GPU starts on A while B is encoded
        let pa = if first_ple > 0 { Some(encode(self, 0, first_ple, false)?.commit()) } else { None };
        let pb = encode(self, first_ple, nl, true);
        let tn = Instant::now();
        let ng = inp.ngram();
        wait_s += tn.elapsed().as_secs_f64();
        let pb = match ng {
            Ok(ng) => {
                if let Some(v) = ng {
                    // SAFETY: only command buffer A runs, and it does not use c.emb (B is not committed yet)
                    let out = unsafe { self.pf.as_ref().unwrap().c.emb.as_mut_slice::<u16>() };
                    out[..s * width].copy_from_slice(&v[..s * width]);
                }
                pb.map(|b| b.commit())
            }
            Err(e) => {
                if let Some(p) = pa {
                    let _ = p.wait();
                }
                return Err(e);
            }
        };
        drop(inp);
        let ctx = self.ngram.ctx0();
        self.ngram.count(&ctx, chunk);
        self.ngram.ctx = ngram_ctx_after(&ctx, chunk, s, self.cfg.ngram - 1);
        if pb.is_ok() {
            running(self);
        }
        // wait for both command buffers before reporting an error (e.g. out of memory): the next command must not
        // touch buffers the GPU still uses
        let ga = pa.map(|p| p.wait()).transpose();
        let gb = pb.and_then(|p| p.wait());
        let (ga, gb) = (ga?.map(|t| t.seconds).unwrap_or(0.0), gb?.seconds);
        self.pos += s;
        self.par ^= 1;
        let c = &self.pf.as_ref().unwrap().c;
        if c.idx_stride > 0 {
            crate::stats::experts(&c.idx.to_vec::<i32>(), nl, c.idx_stride / 4, s);
        }
        Ok((ga + gb, wait_s))
    }
}

impl PrefillHost for Host<'_> {
    fn layers(&self) -> usize {
        self.e.layers.len()
    }

    fn mixer(&self, li: usize) -> MixerLayer<'_> {
        let e = self.e;
        let s = &e.state[li];
        match &e.layers[li].mixer {
            Mixer::Lin(w) => {
                let conv = s.conv.as_ref().unwrap();
                MixerLayer::Lin(LinLayer {
                    qkvz: e.q(&w.qkvz),
                    ba: e.f(&w.ba),
                    conv_w: e.wa(w.conv_w),
                    alog: e.wa(w.alog),
                    dtb: e.wa(w.dtb),
                    nw: e.wa(w.nw),
                    out: e.q(&w.out),
                    state: s.st.as_ref().unwrap(),
                    conv_in: &conv[self.par],
                    conv_out: &conv[1 - self.par],
                })
            }
            Mixer::Attn(w) => {
                let [mut kc, mut vc, ik, mut kg, mut pt] = e.kv_args(s);
                if let Some(lw) = &e.long_pf {
                    // beyond-RAM prefill (context/longseq.rs): the layer's whole K / V in the window, own group keys
                    // (contiguous buffers: the identity page table)
                    let ai = e.layers[..li].iter().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count();
                    kc = Arg::from(&lw.kc);
                    vc = Arg::from(&lw.vc);
                    kg = Arg::from(e.tier_kg(ai).expect("long sequence: own group keys"));
                    pt = Arg::from(e.tier_ident().expect("long sequence: identity page table"));
                }
                MixerLayer::Attn(AttnLayer {
                    q: e.q(&w.q),
                    kv: e.f(&w.kv),
                    iqk: e.f(&w.iqk),
                    qn: e.wa(w.qn),
                    kn: e.wa(w.kn),
                    iqn: e.wa(w.iqn),
                    ikn: e.wa(w.ikn),
                    o: e.q(&w.o),
                    kc,
                    vc,
                    ik,
                    kg,
                    pt,
                })
            }
        }
    }

    fn ple(&self, li: usize) -> Option<PleArgs<'_>> {
        let e = self.e;
        e.layers[li].ple.as_ref().map(|p| PleArgs {
            key: e.f(&p.key),
            val: e.f(&p.val),
            norm_key: e.wa(p.norm_key),
            norm_query: e.wa(p.norm_query),
            norm_conv: e.wa(p.norm_conv),
            conv_w: e.wa(p.conv_w),
            st_in: &e.act.ple[self.par],
            st_out: &e.act.ple[1 - self.par],
        })
    }

    fn attn_hyper(&self, li: usize) -> HyperArgs<'_> {
        self.e.hyper_args(&self.e.layers[li].attn_hc)
    }

    fn mlp_hyper(&self, li: usize) -> HyperArgs<'_> {
        self.e.hyper_args(&self.e.layers[li].mlp_hc)
    }

    fn moe(&self, li: usize) -> MoeArgs<'_> {
        let e = self.e;
        let m = &e.layers[li].moe;
        let b = &m.bank;
        MoeArgs {
            router: e.f(&m.router),
            sgu: e.q(&m.sgu),
            sdown: e.q(&m.sdown),
            sgate: e.wa(m.sgate),
            bank: BankArgs {
                gv: &b.gv,
                gs: &b.gs,
                dv: &b.dv,
                ds: &b.ds,
                sin: &b.sin,
                sdn: &b.sdn,
                emap: &b.emap,
                dmap: &b.dmap,
                codecs: b.codecs,
            },
            special: m.special.as_ref().map(|sp| {
                (FW { w: Arg::from(&sp.gu), k: H, n: 2 * INTER }, FW { w: Arg::from(&sp.dn), k: INTER, n: H })
            }),
            spe: Arg { buf: &e.act.spprm, offset: li * 8 },
        }
    }

    fn final_mixer(&self) -> HyperArgs<'_> {
        self.e.hyper_args(&self.e.mixer)
    }
}

/// Where the rows are read from.
#[derive(Clone)]
pub(crate) struct Source {
    pub(crate) emb: Arc<EmbTable>,
    /// None: no layer takes n-gram rows
    pub(crate) ngram: Option<Arc<NGramTable>>,
}

impl Source {
    fn embeddings(&self, tokens: &[u32]) -> Result<Vec<u16>> {
        let mut v = vec![0u16; tokens.len() * H];
        self.emb.embed_rows(tokens, &mut v)?;
        Ok(v)
    }
}

/// The CPU inputs of a prefill chunk (its tokens' embedding rows and n-gram rows) read from the SSD on their own thread,
/// so that the GPU does not wait for them: the chunk after the running one, and the first chunk of a generation that is
/// about to start ([`Engine::prefill_soon`]).
///
/// The embedding rows come first and alone (a few hundred reads, ~3 ms): the first layers need only them. The n-gram
/// rows (~15,000 reads, ~60 ms for 2,048 tokens) are planned meanwhile and read after them.
/// The inputs of the chunk `tokens` that follows the n-gram context `ctx`, being read. They depend on nothing else, so
/// a reading serves exactly that chunk (or a shorter one) at any time. Dropped, it stops reading.
pub(crate) struct Reading {
    src: Source,
    tokens: Vec<u32>,
    ctx: Vec<i64>,
    emb: Receiver<Result<Vec<u16>>>,
    ng: Receiver<Result<Vec<u16>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Reading {
    pub(crate) fn start(src: Source, tokens: &[u32], ctx: &[i64]) -> Result<Reading> {
        let (etx, emb) = channel();
        let (ntx, ng) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (s, t, c, st) = (src.clone(), tokens.to_vec(), ctx.to_vec(), stop.clone());
        // (a closed channel: the reading was dropped, or its user has had enough of it)
        let work = move || {
            let Some(g) = &s.ngram else {
                let _ = etx.send(s.embeddings(&t));
                return;
            };
            let mut out = vec![0u16; t.len() * g.width()];
            let miss = std::thread::scope(|sc| {
                let plan = sc.spawn(|| g.plan(&c, &t, &mut out));
                let _ = etx.send(s.embeddings(&t));
                plan.join()
            });
            if let Ok(miss) = miss {
                let r = g.fill_misses(&miss, &mut out, &st);
                let _ = ntx.send(r.map(|()| out));
            }
        };
        let thread = std::thread::Builder::new()
            .name("micrinf-inputs".into())
            .spawn(work)
            .map_err(|e| Error(format!("chunk input thread: {e}")))?;
        Ok(Reading { src, tokens: tokens.to_vec(), ctx: ctx.to_vec(), emb, ng, stop, thread: Some(thread) })
    }

    /// Whether these are the inputs of the chunk `tokens` (or of a longer one that starts with it) after `ctx`.
    pub(crate) fn serves(&self, tokens: &[u32], ctx: &[i64]) -> bool {
        self.ctx == ctx && self.tokens.starts_with(tokens)
    }

    /// The embedding rows (fp16 bits [tokens, H]), waited for; once. A failed read is tried again here.
    pub(crate) fn embeddings(&self) -> Result<Vec<u16>> {
        match self.emb.recv() {
            Ok(Ok(v)) => Ok(v),
            _ => self.src.embeddings(&self.tokens),
        }
    }

    /// The n-gram rows (fp16 bits [tokens, width]), waited for; once. None: the model takes none.
    pub(crate) fn ngram(&self) -> Result<Option<Vec<u16>>> {
        let Some(g) = &self.src.ngram else { return Ok(None) };
        match self.ng.recv() {
            Ok(Ok(v)) => Ok(Some(v)),
            _ => {
                let mut v = vec![0u16; self.tokens.len() * g.width()];
                let miss = g.plan(&self.ctx, &self.tokens, &mut v);
                g.fill_misses(&miss, &mut v, &AtomicBool::new(false))?;
                Ok(Some(v))
            }
        }
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
