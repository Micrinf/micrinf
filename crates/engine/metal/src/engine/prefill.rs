//! Chunked prefill of the engine: [`PrefillHost`] over the engine's weights and state, and [`Engine::prefill`].
//!
//! A prompt of > 4 tokens runs in chunks of `EngineOpts::prefill_rows` rows (2048 default), each chunk as two command buffers (src/prefill): A = the layers before the first PLE layer (they need
//! only the token embeddings), B = the rest; the last chunk's B adds the final mixer and the decode engine's two-stage
//! lm_head on the last row. A remainder of <= 4 tokens and prompts of <= 4 tokens take decode steps. CPU inputs overlap the GPU: the first chunk's n-gram rows are looked
//! up on a helper thread while its embeddings are read and A runs, the next chunk's embeddings + n-gram rows while B runs
//! (across calls too: [`Engine::prefill_hint`] names the next call's chunk, as the scheduler's one-chunk prefill units). The decode state (KV + indexer keys incl.
//! every completed group key, DeltaNet + conv states, PLE conv state and n-gram context, conv ping-pong parity) is left
//! exactly as decode steps would leave it, so decoding, snapshots and slots work unchanged after a prefill.
//!
//! Validation: apart from the routed-expert GEMM (kGroupedNax2 applies the trellis row scale after the
//! MMA, so it rounds differently from a dequantize-then-matmul reference: same quality, chaotic divergence) every
//! stage is bit-identical to the MLX reference op sequence; chunks at > 2051 tokens of context use the gather QSA path
//! (identical to MLX's dense masked form until the first top-512 near-tie).
use std::time::Instant;

use super::*;
use crate::gpu::{Arg, Cmd, Encoder};
use crate::prefill::{
    AttnLayer, BankArgs, ChunkBuffers, HyperArgs, LinLayer, MixerLayer, MoeArgs, PleArgs, Prefill, PrefillHost, FW, QW,
};

/// Prefill pipelines and chunk buffers of an engine.
pub(crate) struct Pf {
    pub(crate) pre: Prefill,
    pub(crate) c: ChunkBuffers,
    /// decode head (two-stage lm_head on act.mixed -> act.logits, argmax -> act.out), recorded once per sequence (it
    /// binds the sequence's penalty buffer)
    pub(crate) head: HashMap<usize, Vec<Cmd>>,
    /// tokens the caller expects to prefill right after the next prefill call ([`Engine::prefill_hint`])
    hint: Vec<u32>,
    /// CPU inputs of those tokens, read while the previous call's last chunk ran on the GPU
    ahead: Option<Ahead>,
}

/// CPU inputs of a chunk read ahead without touching the n-gram context: valid for exactly `tokens` after exactly
/// the n-gram context `ctx` (the embeddings depend on the tokens only, the n-gram rows on the context and the tokens;
/// neither on the model state).
struct Ahead {
    tokens: Vec<u32>,
    ctx: Vec<i64>,
    emb: Vec<u16>,
    ng: Option<super::ngram::Lookup<u16>>,
}

/// Whether [`Engine::prefill_hint`] is honoured (a knob for benchmarks; default on).
pub static READ_AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Result of [`Engine::prefill`].
#[derive(Clone, Copy, Debug)]
pub struct PrefillStats {
    /// greedy next token / logit index after the last prompt token
    pub step: Step,
    /// GPU time of the chunk command buffers (s) and CPU time spent on embeddings + n-gram rows (s)
    pub gpu_s: f64,
    pub cpu_s: f64,
    pub chunks: usize,
}

/// CPU-side inputs of one chunk (see `Engine::chunk_inputs`).
pub(super) struct ChunkInputs {
    pub(super) emb: Vec<u16>,
    pub(super) ng: Option<Vec<u16>>,
}

pub(super) struct Host<'a> {
    pub(super) e: &'a Engine,
    pub(super) par: usize,
}

impl Engine {
    pub(crate) fn new_prefill(&self, rows: usize) -> Result<Pf> {
        let t = Instant::now();
        let pre = Prefill::new(&self.gpu, self.capacity, rows, self.kv)?;
        let mut c = ChunkBuffers::new(&self.gpu, rows, self.capacity)?;
        if self.idx_stride > 0 {
            c = c.with_layer_idx(&self.gpu, self.layers.len())?;
        }
        let rec = Recorder::default();
        self.enc_lm(&rec)?;
        let head = HashMap::from([(self.slot, rec.finish())]);
        eprintln!("prefill pipelines + chunk buffers ({rows} rows) in {:.1} s", t.elapsed().as_secs_f64());
        Ok(Pf { pre, c, head, hint: Vec::new(), ahead: None })
    }

    fn q<'a>(&'a self, l: &QLin) -> QW<'a> {
        QW { w: [self.wa(l.w), self.wa(l.s), self.wa(l.b)], k: l.k, n: l.n }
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

    /// Embedding rows of `tokens` (fp16 bits [n, H]), read with parallel preads.
    fn read_embeddings(&self, tokens: &[u32]) -> Result<Vec<u16>> {
        let mut out = vec![0u16; tokens.len() * H];
        // uncached 4 KB preads (~75 us each, latency-bound): up to 32 in flight
        let nt = tokens.len().div_ceil(4).clamp(1, 32);
        let per = tokens.len().div_ceil(nt);
        let st = &self.st;
        let errs: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = out
                .chunks_mut(per * H)
                .zip(tokens.chunks(per))
                .map(|(o, t)| {
                    s.spawn(move || -> Result<()> {
                        for (row, &tok) in o.chunks_mut(H).zip(t) {
                            weights::read_embedding(st, tok as usize, H, row)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("embedding thread".into())))).collect()
        });
        for r in errs {
            r?;
        }
        Ok(out)
    }

    /// Hint: `next` are the tokens the caller will prefill right after the next prefill call (one chunk, as the
    /// scheduler's prefill units). Their CPU inputs (embedding rows, n-gram rows: uncached SSD reads) are then read
    /// while that call's last chunk runs on the GPU, and the following call uses them if it starts with exactly these
    /// tokens after the same n-gram context (else they are dropped). Outputs are unchanged either way.
    pub fn prefill_hint(&mut self, next: &[u32]) {
        if let Some(pf) = self.pf.as_mut() {
            pf.hint.clear();
            if next.len() > 4 && next.len() <= pf.c.rows {
                pf.hint.extend_from_slice(next);
            }
        }
    }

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
        // (stats off: the process-wide phase is left alone, as in mtp/cycle.rs)
        let _phase = crate::stats::on().then(crate::stats::prefill_scope);
        let rows = self.pf.as_ref().map(|p| p.c.rows).unwrap_or(0);
        // chunks of `rows` rows; a remainder of <= 4 tokens (or everything when prefill is off) runs as decode steps
        let mut chunks: Vec<(usize, usize)> = Vec::new();
        let mut done = 0;
        while rows > 0 && tokens.len() - done > 4 {
            let n = (tokens.len() - done).min(rows);
            chunks.push((done, n));
            done += n;
        }
        let tail = &tokens[done..];
        let mut stats = PrefillStats {
            step: Step { token: 0, index: 0, gpu_s: 0.0, wall_s: 0.0 },
            gpu_s: 0.0,
            cpu_s: 0.0,
            chunks: 0,
        };
        let t0 = Instant::now();
        let mut next: Option<ChunkInputs> = None;
        if self.ngram.ctx.is_empty() {
            self.ngram.ctx = vec![self.cfg.eos; self.cfg.ngram - 1];
        }
        let ctx0 = self.ngram.ctx.clone();
        // inputs of the first chunk read ahead by the previous call (only if they are exactly this chunk's)
        let (hint, ahead) = match self.pf.as_mut() {
            Some(p) => (std::mem::take(&mut p.hint), p.ahead.take()),
            None => (Vec::new(), None),
        };
        if let (Some(a), Some(&(c0, n))) = (ahead, chunks.first()) {
            if a.tokens == tokens[c0..c0 + n] && a.ctx == ctx0 {
                let ng = a.ng.map(|l| self.ngram.commit(l));
                next = Some(ChunkInputs { emb: a.emb, ng });
            }
        }
        let read_ahead = tail.is_empty() && !hint.is_empty() && READ_AHEAD.load(std::sync::atomic::Ordering::Relaxed);
        let cancelled = |e: &mut Engine, done: usize| {
            // the following chunk's n-gram rows may have been looked up already: rewind the context
            e.ngram.ctx = crate::mtp::rollback::ngram_ctx_after(&ctx0, tokens, done, e.cfg.ngram - 1);
        };
        for (ci, &(c0, n)) in chunks.iter().enumerate() {
            if let Some(c) = cancel {
                if c() {
                    cancelled(self, c0);
                    stats.step.wall_s = t0.elapsed().as_secs_f64();
                    return Ok((stats, c0));
                }
            }
            let last = c0 + n == tokens.len();
            let following = chunks.get(ci + 1).map(|&(d, m)| &tokens[d..d + m]);
            let ahead = (following.is_none() && read_ahead).then_some(&hint[..]);
            let (gpu_s, cpu_s) =
                self.prefill_chunk(&tokens[c0..c0 + n], next.take(), following, ahead, last, &mut next)?;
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
        for (j, &t) in tail.iter().enumerate() {
            if let Some(c) = cancel {
                if c() {
                    cancelled(self, done + j);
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

    /// CPU inputs of a chunk: embedding rows (fp16 bits [n, H]) and, with a PLE layer, the n-gram rows (fp16 bits).
    /// The n-gram lookup advances the n-gram context, so chunks must be prepared in order.
    pub(super) fn chunk_inputs(&mut self, chunk: &[u32], ngram: bool) -> Result<ChunkInputs> {
        let emb = self.read_embeddings(chunk)?;
        let ng =
            if ngram && self.layers.iter().any(|l| l.ple.is_some()) { Some(self.ngram_rows(chunk)?) } else { None };
        Ok(ChunkInputs { emb, ng })
    }

    /// [`Ahead`] inputs of `chunk` following the current n-gram context (not advanced).
    fn read_ahead(&self, chunk: &[u32]) -> Result<Ahead> {
        let ctx = self.ngram.ctx0();
        let emb = self.read_embeddings(chunk)?;
        let ng =
            if self.layers.iter().any(|l| l.ple.is_some()) { Some(self.ngram.lookup_f16(&ctx, chunk)?) } else { None };
        Ok(Ahead { tokens: chunk.to_vec(), ctx, emb, ng })
    }

    fn ngram_rows(&mut self, chunk: &[u32]) -> Result<Vec<u16>> {
        self.ngram.embed_batch_f16(chunk)
    }

    /// One chunk at position `self.pos`. GPU work: command buffer A (layers before the first PLE layer, which need only
    /// the embeddings) and B (the rest, final mixer [+ lm_head of the last row when `head`]). CPU work overlapped with
    /// the GPU: unless `inp` has them, this chunk's n-gram rows on a helper thread from the start (while the embeddings
    /// are read and A is encoded and runs), the next chunk's inputs
    /// (`following`, into `next_out`; or `ahead`, the next call's chunk, into `Pf::ahead`) while B runs. Returns (GPU
    /// seconds, CPU seconds not overlapped).
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(
        &mut self,
        chunk: &[u32],
        inp: Option<ChunkInputs>,
        following: Option<&[u32]>,
        ahead: Option<&[u32]>,
        head: bool,
        next_out: &mut Option<ChunkInputs>,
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
        let new_groups = (pos / 4, (pos + s) / 4);
        let nl = self.layers.len();
        let first_ple = self.layers.iter().position(|l| l.ple.is_some()).unwrap_or(nl);
        let encode = |e: &Engine, lo: usize, hi: usize, fin: bool| -> Result<crate::gpu::Pending> {
            let pf = e.pf.as_ref().unwrap();
            let host = Host { e, par: e.par };
            if profiling() {
                profile_chunk(e, pf, &host, lo, hi, fin, head, s, pos, new_groups)?;
                return e.gpu.submit_concurrent(|_| Ok(()));
            }
            e.gpu.submit_concurrent(|enc: &Encoder| {
                for i in lo..hi {
                    pf.pre.encode_layer(enc, &host, i, s, pos, new_groups, &pf.c)?;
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
        // first chunk (no inputs prepared during a previous chunk): its n-gram rows on a helper thread started once the
        // embeddings are read (both are uncached SSD reads: A must not wait for the n-gram ones), overlapping the
        // encoding and GPU run of command buffer A (layers before the first PLE layer, which do not read c.emb);
        // later chunks have theirs from the previous chunk (looked up while its command buffer B ran)
        let helper = inp.is_none() && first_ple < nl;
        let ctx = self.ngram.ctx0();
        let me: &Engine = self;
        let (mut pa, ng, t_in, t_join) = std::thread::scope(|sc| -> Result<_> {
            let ngr = &me.ngram;
            let mut h = None;
            let r = (|| -> Result<_> {
                let inp = match inp {
                    Some(i) => i,
                    None => ChunkInputs { emb: me.read_embeddings(chunk)?, ng: None },
                };
                if helper {
                    h = Some(sc.spawn(move || ngr.lookup_f16(&ctx, chunk)));
                }
                let c = &me.pf.as_ref().unwrap().c;
                // SAFETY: the GPU is idle between chunks (every command buffer is waited for before returning)
                unsafe {
                    c.write_bus(&inp.emb);
                    if let Some(v) = &inp.ng {
                        c.emb.as_mut_slice::<u16>()[..v.len()].copy_from_slice(v);
                    }
                }
                me.pf.as_ref().unwrap().pre.set_params(c, s, pos, new_groups);
                let t_in = tc.elapsed().as_secs_f64();
                // A = the layers before the first PLE layer, also when the n-gram rows are ready: the GPU starts on A
                // while B is encoded
                let split = first_ple;
                let pa = if split > 0 { Some(encode(me, 0, split, false)?) } else { None };
                Ok((pa, t_in))
            })();
            let tj = Instant::now();
            let ng = h.map(|h| h.join().unwrap_or_else(|_| Err(Error("n-gram thread".into()))));
            let t_join = tj.elapsed().as_secs_f64();
            let (pa, t_in) = r?;
            Ok((pa, ng, t_in, t_join))
        })?;
        let split = first_ple;
        let cpu_s = t_in + t_join;
        if let Some(ng) = ng {
            let ng = match ng {
                Ok(v) => v,
                Err(e) => {
                    if let Some(p) = pa.take() {
                        let _ = p.wait();
                    }
                    return Err(e);
                }
            };
            let v = self.ngram.commit(ng);
            // SAFETY: only command buffer A runs, and it does not use c.emb
            unsafe { self.pf.as_ref().unwrap().c.emb.as_mut_slice::<u16>()[..v.len()].copy_from_slice(&v) };
        }
        let pb = encode(self, split, nl, true);
        let mut prep = Ok(());
        if pb.is_ok() {
            if let Some(f) = following {
                match self.chunk_inputs(f, true) {
                    Ok(i) => *next_out = Some(i),
                    Err(e) => prep = Err(e),
                }
            } else if let Some(f) = ahead {
                // the next call's chunk (a hint): a failed read is dropped, that call reads its inputs itself
                self.pf.as_mut().unwrap().ahead = self.read_ahead(f).ok();
            }
        }
        // wait for both command buffers before reporting an error (e.g. out of memory): the next command must not
        // touch buffers the GPU still uses
        let ga = pa.map(|p| p.wait()).transpose();
        let gb = pb.and_then(|p| p.wait());
        let (ga, gb) = (ga?.map(|t| t.seconds).unwrap_or(0.0), gb?.seconds);
        prep?;
        self.pos += s;
        self.par ^= 1;
        let c = &self.pf.as_ref().unwrap().c;
        if c.idx_stride > 0 {
            crate::stats::experts(&c.idx.to_vec::<i32>(), nl, c.idx_stride / 4, s);
        }
        Ok((ga + gb, cpu_s))
    }
}

// ===== stage profile (opt-in: env MICRINF_PF_PROFILE=1; benchmarks only) =====

/// Whether prefill chunks run in stage-profile mode (every dispatch replayed in a command buffer of its own: isolated
/// GPU times, no overlap; the state advances exactly as in the normal path).
fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MICRINF_PF_PROFILE").is_some_and(|v| v != "0"))
}

/// (stage, pipeline name) -> (GPU seconds, dispatches), summed over the profiled chunks.
type ProfMap = std::collections::BTreeMap<(&'static str, String), (f64, usize)>;
static PROF: std::sync::Mutex<ProfMap> = std::sync::Mutex::new(ProfMap::new());

/// Takes the stage profile accumulated since the last call: (stage, pipeline, GPU seconds, dispatches).
pub fn take_prefill_profile() -> Vec<(&'static str, String, f64, usize)> {
    let m = std::mem::take(&mut *PROF.lock().unwrap());
    m.into_iter().map(|((st, n), (t, k))| (st, n, t, k)).collect()
}

/// Profile mode of one command buffer of a chunk: records layers lo..hi (+ final mixer / head), then replays every
/// dispatch in a command buffer of its own.
#[allow(clippy::too_many_arguments)]
fn profile_chunk(
    e: &Engine,
    pf: &Pf,
    host: &Host,
    lo: usize,
    hi: usize,
    fin: bool,
    head: bool,
    s: usize,
    pos: usize,
    new_groups: (usize, usize),
) -> Result<()> {
    let r = crate::prefill::kernels::ProfRecorder::default();
    for i in lo..hi {
        pf.pre.encode_layer(&r, host, i, s, pos, new_groups, &pf.c)?;
    }
    if fin && head {
        pf.pre.encode_final(&r, host, s, &pf.c)?;
        pf.pre.copy_last_row(&r, &pf.c, Arg::from(&e.act.mixed))?;
    }
    let names = r.names.take();
    let cmds: Vec<Cmd> = r.rec.finish().into_iter().filter(|c| matches!(c, Cmd::Dispatch { .. })).collect();
    let mut rows: Vec<((&'static str, String), f64)> = Vec::with_capacity(cmds.len() + 1);
    for (c, (stage, name)) in cmds.iter().zip(names) {
        let t = e.gpu.run(|enc| {
            enc.replay(std::slice::from_ref(c));
            Ok(())
        })?;
        rows.push(((stage, name), t.seconds));
    }
    if fin && head {
        let t = e.gpu.run(|enc| {
            enc.replay(&pf.head[&e.slot]);
            Ok(())
        })?;
        rows.push((("head", "two-stage lm_head".into()), t.seconds));
    }
    let mut m = PROF.lock().unwrap();
    for (k, t) in rows {
        let v = m.entry(k).or_default();
        v.0 += t;
        v.1 += 1;
    }
    Ok(())
}
// ===== end stage profile =====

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
                    // beyond-RAM prefill (engine/longseq.rs): the layer's whole K / V in the window, own group keys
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
                gv3: &b.gv3,
                gs3: &b.gs3,
                dv3: &b.dv3,
                ds3: &b.ds3,
                gv5: &b.gv5,
                gs5: &b.gs5,
                dv5: &b.dv5,
                ds5: &b.ds5,
                gv6: &b.gv6,
                gs6: &b.gs6,
                dv6: &b.dv6,
                ds6: &b.ds6,
                sin: &b.sin,
                sdn: &b.sdn,
                tslot: &b.tslot,
                t3slot: &b.t3slot,
                t5slot: &b.t5slot,
                t6slot: &b.t6slot,
            },
            special: m
                .special
                .as_ref()
                .map(|sp| (FW { w: Arg::from(&sp.gu), k: H, n: 2 * 512 }, FW { w: Arg::from(&sp.dn), k: 512, n: H })),
            spe: Arg { buf: &e.act.spprm, offset: li * 8 },
        }
    }

    fn final_mixer(&self) -> HyperArgs<'_> {
        self.e.hyper_args(&self.e.mixer)
    }
}
