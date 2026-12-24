// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Chunked prefill: the prompt runs in chunks of up to `rows` tokens; every dense projection is one cuBLAS FP16 GEMM
//! over the chunk (on an FP16 copy of the INT8 weights, made at load), the routed experts one grouped GEMM per
//! projection, the Gated DeltaNet a sequential scan over the chunk, attention causal (dense, or per row over its QSA
//! selection beyond 2051 tokens). The state left behind (KV, indexer keys, DeltaNet / conv / PLE states with the
//! ping-pong parity, n-gram context, position) is what as many decode steps would leave; the last row then runs the
//! decode head (final hyper-connection, two-stage lm_head, penalty, argmax).
use std::collections::HashMap;
use std::time::Instant;

use super::*;
use crate::device::cublas::Cublas;

pub(crate) struct Pf {
    pub(crate) blas: Cublas,
    pub rows: usize,
    /// fp16 copies of the INT8 projections, by INT8 weight address
    pub(crate) f16: HashMap<u64, DevBuf>,
    /// dequantization target when there are no fp16 copies
    scratch: DevBuf,
    pub(crate) b: PfBufs,
    pub(crate) inp_h: HostBuf,
    /// offload: the buffers are views into this VMM arena, backed for `rows`; long prompts borrow VRAM from the expert
    /// slots for chunks of up to `max_rows` (MICRINF_OFFLOAD_PF_MAX_ROWS, 4096) and give it back afterwards
    arena: Option<crate::device::cuda::VmmArena>,
    base_rows: usize,
    pub(crate) max_rows: usize,
}

pub(crate) struct PfBufs {
    pub(crate) emb_rows: DevBuf,
    pub(crate) emb_ng: DevBuf,
    pub(crate) hx: DevBuf,
    pub(crate) hn: DevBuf,
    pub(crate) bip: DevBuf,
    pub(crate) dn: DevBuf,
    pub(crate) t: DevBuf,
    pub(crate) up: DevBuf,
    pub(crate) mixed: DevBuf,
    pub(crate) inj: DevBuf,
    pub(crate) qkvz: DevBuf,
    pub(crate) ba: DevBuf,
    pub(crate) cv: DevBuf,
    pub(crate) dq: DevBuf,
    pub(crate) dk: DevBuf,
    pub(crate) bg: DevBuf,
    pub(crate) o: DevBuf,
    pub(crate) xg: DevBuf,
    pub(crate) y: DevBuf,
    pub(crate) qg: DevBuf,
    pub(crate) kv: DevBuf,
    pub(crate) qk: DevBuf,
    pub(crate) q: DevBuf,
    pub(crate) og: DevBuf,
    pub(crate) iq: DevBuf,
    pub(crate) sc4: DevBuf,
    pub(crate) toks: DevBuf,
    pub(crate) rl: DevBuf,
    pub(crate) idx: DevBuf,
    pub(crate) w: DevBuf,
    pub(crate) xr: DevBuf,
    pub(crate) counts: DevBuf,
    pub(crate) cursor: DevBuf,
    pub(crate) offsets: DevBuf,
    pub(crate) tiles: DevBuf,
    pub(crate) sorted: DevBuf,
    pub(crate) gu: DevBuf,
    pub(crate) act: DevBuf,
    pub(crate) ydn: DevBuf,
    pub(crate) sgu: DevBuf,
    pub(crate) sa: DevBuf,
    pub(crate) sh: DevBuf,
    pub(crate) knr: DevBuf,
    pub(crate) kn: DevBuf,
    pub(crate) qn: DevBuf,
    pub(crate) val: DevBuf,
    pub(crate) gv: DevBuf,
    pub(crate) ext: DevBuf,
}

/// rows of the indexer score matrix per GEMM (bounds sc4 at SC_ROWS * 4 * capacity / 4 floats)
pub(crate) const SC_ROWS: usize = 256;

impl Engine {
    /// Sets up chunked prefill with chunks of `rows` tokens: cuBLAS and the FP16 weight copies (None: no cuBLAS).
    pub(crate) fn new_prefill(&mut self, rows: usize) -> Result<Option<Pf>> {
        let Some(blas) = Cublas::new(&self.cuda.stream)? else {
            eprintln!("cuBLAS not found: prompts run as decode steps");
            return Ok(None);
        };
        let t0 = Instant::now();
        let mut f16 = HashMap::new();
        let mut lins: Vec<QLin> = Vec::new();
        for l in &self.layers {
            for h in [&l.attn_hc, &l.mlp_hc] {
                lins.push(h.down);
                lins.push(h.up);
            }
            match &l.mixer {
                Mixer::Lin(w) => {
                    lins.push(w.qkvz);
                    lins.push(w.out);
                }
                Mixer::Attn(w) => {
                    lins.push(w.q);
                    lins.push(w.o);
                }
            }
            lins.push(l.moe.sgu);
            lins.push(l.moe.sdown);
        }
        // the final mixer (batched decode passes run it as GEMMs too)
        lins.push(self.mixer.down);
        lins.push(self.mixer.up);
        if let Some(m) = &self.mtp {
            lins.extend(m.gemm_lins());
        }
        // FP16 projections (trellis-coded tensors decoded at load) are used as they are; trellis codes run directly
        // are decoded one tensor at a time into the scratch buffer before each GEMM (tr_dec_f16)
        let tr_max = lins.iter().filter(|l| l.tn != 0).map(|l| l.n * l.k * 2).max().unwrap_or(0);
        lins.retain(|l| !l.f16 && l.tn == 0);
        let mut bytes = 0usize;
        // without copies (offload, MICRINF_PF_F16COPIES=0): each GEMM dequantizes its weights into one scratch buffer
        let copies = std::env::var("MICRINF_PF_F16COPIES")
            .map(|v| v != "0")
            .unwrap_or(self.off.is_none() && self.plan.f16_copies);
        let scratch = DevBuf::new(tr_max.max(if copies {
            256
        } else {
            lins.iter().map(|l| l.n * l.k * 2).max().unwrap_or(256)
        }))?;
        for l in lins.into_iter().filter(|_| copies) {
            let n = l.n * l.k;
            let out = DevBuf::new(n * 2)?;
            let p = Deq8P { w: l.w, s: l.s, b: l.b, out: out.ptr, n: n as i64, k: l.k as i32 };
            launch(
                self.cuda.func("deq8_f16")?,
                [(n / 8).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &self.cuda.stream,
                &p,
            )?;
            bytes += n * 2;
            f16.insert(l.w, out);
        }
        self.cuda.stream.sync()?;
        let cap = self.capacity;
        let max_rows = match self.off {
            Some(_) => std::env::var("MICRINF_OFFLOAD_PF_MAX_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(self.plan.pf_max_rows)
                .max(rows),
            None => rows,
        };
        // a chunk's group keys read its raw indexer keys back from the ring (up to 3 rows before the chunk)
        if max_rows > crate::context::pages::max_prefill_rows() {
            return Err(Error(format!(
                "prefill chunks of {max_rows} rows > {} (indexer key ring of {} rows; MICRINF_PREFILL_ROWS / \
                 MICRINF_OFFLOAD_PF_MAX_ROWS)",
                crate::context::pages::max_prefill_rows(),
                crate::context::pages::IK_RING
            )));
        }
        let (arena, b) = if max_rows > rows && rows >= SC_ROWS {
            let (_, full) = pf_bufs(max_rows, cap, Some(0))?;
            let mut a = crate::device::cuda::VmmArena::reserve(self.cuda.dev, full)?;
            let (b, n) = pf_bufs(rows, cap, Some(a.ptr))?;
            a.back(0, n)?;
            (Some(a), b)
        } else {
            (None, pf_bufs(rows, cap, None)?.0)
        };
        eprintln!(
            "prefill: chunks of {rows} rows, FP16 weight copies {:.2} GB made in {:.2} s",
            bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        Ok(Some(Pf {
            blas,
            rows,
            f16,
            scratch,
            b,
            inp_h: HostBuf::new(2 * max_rows * H * 2)?,
            arena,
            base_rows: rows,
            max_rows,
        }))
    }

    /// Prompt prefill: chunks of `rows` tokens (a remainder of <= 4 tokens runs as decode steps); returns the step of
    /// the last token and how many ids were consumed (fewer when cancelled between chunks).
    pub fn prefill_chunked(
        &mut self,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        let Some(mut pf) = self.pf.take() else { return self.prefill_steps(ids, progress, cancelled) };
        // offload, long prompts: larger chunks in VRAM borrowed from the expert slots (each chunk reads the missed
        // expert records over PCIe once, so fewer chunks cross the bus fewer times)
        let mut grown = false;
        if pf.arena.is_some() && ids.len() > pf.base_rows + 4 {
            let r = self.kv_rows(self.pos, self.pos + ids.len()).and_then(|_| self.pf_grow(&mut pf, ids.len()));
            match r {
                Ok(g) => grown = g,
                Err(e) => {
                    self.pf = Some(pf);
                    return Err(e);
                }
            }
        }
        let r = self.prefill_with(&pf, ids, progress, cancelled);
        if grown {
            let s = self.pf_shrink(&mut pf);
            if r.is_ok() {
                if let Err(e) = s {
                    self.pf = Some(pf);
                    return Err(e);
                }
            }
        }
        self.pf = Some(pf);
        r
    }

    /// Chunk rows for a prompt of `n` tokens: up to `max_rows` (a multiple of the base rows), backed in the arena with
    /// VRAM taken from the expert slots when the free memory does not cover it (at most half of the slots).
    fn pf_grow(&mut self, pf: &mut Pf, n: usize) -> Result<bool> {
        let cap = self.capacity;
        let base = pf.base_rows;
        let want = n.div_ceil(base).saturating_mul(base).min(pf.max_rows);
        let (_, have) = pf_bufs(pf.rows, cap, Some(0))?;
        let (free, _) = self.cuda.mem_info()?;
        let margin = 192usize << 20;
        let slot_bytes = self
            .off
            .as_ref()
            .map(|o| {
                o.layers
                    .iter()
                    .map(|l| {
                        (1..crate::weights::store::NFMT)
                            .map(|f| l.active[f] as usize * l.param.slot_bytes[f] as usize)
                            .sum::<usize>()
                    })
                    .sum::<usize>()
            })
            .unwrap_or(0);
        let mut rows = want;
        while rows > base {
            let (_, need) = pf_bufs(rows, cap, Some(0))?;
            let extra = (need - have.min(need)) + margin;
            if extra <= free || extra - free <= slot_bytes / 2 {
                break;
            }
            rows -= base;
        }
        if rows <= pf.rows {
            return Ok(false);
        }
        self.cuda.stream.sync()?;
        let (_, need) = pf_bufs(rows, cap, Some(0))?;
        let extra = need - have.min(need) + margin;
        if extra > free {
            self.slots_yield(extra - free)?;
        }
        let a = pf.arena.as_mut().unwrap();
        a.back(0, need)?;
        pf.b = pf_bufs(rows, cap, Some(a.ptr))?.0;
        pf.rows = rows;
        eprintln!("prefill: chunks of {rows} rows for {n} tokens ({:.2} GB of prefill buffers)", need as f64 / 1e9);
        Ok(true)
    }

    /// Base chunk rows of the prefill buffers (0: no chunked prefill).
    pub(crate) fn pf_rows(&self) -> usize {
        self.pf.as_ref().map_or(0, |p| p.base_rows)
    }

    /// The prefill buffers for KV capacity `cap` (live context resizing, context/resize.rs): the indexer score matrix
    /// grows with the capacity. They hold no state between prompts, so they are rebuilt, the old ones freed first.
    pub(crate) fn pf_set_capacity(&mut self, cap: usize) -> Result<()> {
        let Some(mut pf) = self.pf.take() else { return Ok(()) };
        let r = self.pf_rebuild(&mut pf, cap);
        self.pf = Some(pf);
        r
    }

    fn pf_rebuild(&mut self, pf: &mut Pf, cap: usize) -> Result<()> {
        let rows = pf.base_rows;
        // views at address 0 allocate nothing: the old buffers (or the arena's backing) are freed here
        pf.b = pf_bufs(1, BLOCK, Some(0))?.0;
        pf.rows = rows;
        if pf.arena.take().is_some() {
            let (_, full) = pf_bufs(pf.max_rows, cap, Some(0))?;
            let mut a = crate::device::cuda::VmmArena::reserve(self.cuda.dev, full)?;
            let (_, n) = pf_bufs(rows, cap, Some(a.ptr))?;
            let want = n + (64 << 20);
            let (free, _) = self.cuda.mem_info()?;
            if free < want {
                self.slots_yield(want - free)?;
            }
            a.back(0, n)?;
            pf.b = pf_bufs(rows, cap, Some(a.ptr))?.0;
            pf.arena = Some(a);
        } else {
            pf.b = pf_bufs(rows, cap, None)?.0;
        }
        Ok(())
    }

    /// Back to the base chunk rows: the arena tail is released and the expert slots take the VRAM again.
    fn pf_shrink(&mut self, pf: &mut Pf) -> Result<()> {
        self.cuda.stream.sync()?;
        let cap = self.capacity;
        let a = pf.arena.as_mut().unwrap();
        let (b, n) = pf_bufs(pf.base_rows, cap, Some(a.ptr))?;
        a.trim_range(n, a.len)?;
        pf.b = b;
        pf.rows = pf.base_rows;
        self.slots_regrow()
    }

    fn prefill_with(
        &mut self,
        pf: &Pf,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        // offload: prompts of up to MICRINF_OFFLOAD_PASS_MAX tokens as multi-row decode passes (default 0: the
        // chunked prefill with expert rounds was faster even for 31-51-token prompts)
        let pass_max = offload_pass_max();
        if self.off.is_some() && self.mtp.is_none() && ids.len() <= pass_max {
            let last = self.prefill_passes(ids)?;
            return Ok((last, ids.len()));
        }
        let mut done = 0;
        let mut last = None;
        while done < ids.len() {
            let rest = ids.len() - done;
            if rest <= 4 {
                for &t in &ids[done..] {
                    last = Some(self.step_mtp(t)?);
                }
                done = ids.len();
                break;
            }
            if done > 0 {
                if cancelled() {
                    return Ok((last, done));
                }
                progress(done, ids.len());
            }
            // leave a tail of > 4 tokens for the next chunk (or let the last chunk take everything)
            let size = |rest: usize| {
                let s = rest.min(pf.rows);
                if rest - s > 0 && rest - s <= 4 {
                    s - 5
                } else {
                    s
                }
            };
            let s = size(rest);
            let is_last = done + s == ids.len();
            // the next chunk's ids (their n-gram rows are read from the SSD while this chunk computes)
            let next = match ids.len() - done - s {
                r if r > 4 => &ids[done + s..done + s + size(r)],
                _ => &[][..],
            };
            self.mtp_resolve(ids[done])?;
            last = self.prefill_chunk(pf, &ids[done..done + s], next, is_last)?;
            done += s;
        }
        Ok((last, done))
    }

    /// y [rows][n] = x [rows][k] W^T: a trellis-coded W with few rows on the matrix units straight from its codes
    /// (qmv_mma, tr_mma_rows), else its FP16 weights (w16) and a cuBLAS GEMM.
    pub(crate) fn g(&self, pf: &Pf, x: u64, l: &QLin, y: u64, rows: usize) -> Result<()> {
        if l.tn != 0 && crate::ops::dense::tr_mma_rows(l, rows) {
            let p = QmvP { x, y, xrs: l.k as i32, yrs: l.n as i32, ..Default::default() };
            return self.qmv_mma("plain", l, p, rows);
        }
        let w = self.w16(pf, l)?;
        self.timed(gemm_name(l.n, l.k), &|| pf.blas.gemm(x, w, y, rows, l.n, l.k, l.n, false))
    }
    /// FP16 weights of `l`: its copy, or (no copies: offload) dequantized into the scratch buffer.
    pub(crate) fn w16(&self, pf: &Pf, l: &QLin) -> Result<u64> {
        if l.f16 {
            return Ok(l.w);
        }
        if l.tn != 0 {
            let n = l.n * l.k;
            if pf.scratch.len < n * 2 {
                return Err(Error(format!(
                    "no scratch for a {}x{} trellis projection ({} bytes)",
                    l.n, l.k, pf.scratch.len
                )));
            }
            let p = TrDecP {
                w: l.w,
                sc: l.s,
                sg: l.b,
                out: pf.scratch.ptr,
                k: l.k as i32,
                n: l.n as i32,
                tn: l.tn as i32,
                rows1: l.r1 as i32,
            };
            self.k("tr_dec_f16", [l.n as u32, 1, 1], [256, 1, 1], (4 * (l.k + 256)) as u32, &p)?;
            return Ok(pf.scratch.ptr);
        }
        Ok(match pf.f16.get(&l.w) {
            Some(w) => w.ptr,
            None => {
                let n = l.n * l.k;
                if pf.scratch.len < n * 2 {
                    return Err(Error(format!(
                        "no fp16 copy of a {}x{} projection (scratch {} bytes)",
                        l.n, l.k, pf.scratch.len
                    )));
                }
                let p = Deq8P { w: l.w, s: l.s, b: l.b, out: pf.scratch.ptr, n: n as i64, k: l.k as i32 };
                self.k("deq8_f16", [(n / 8).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                pf.scratch.ptr
            }
        })
    }
    pub(crate) fn gh(&self, pf: &Pf, x: u64, l: &HLin, y: u64, rows: usize, ldy: usize) -> Result<()> {
        self.timed(gemm_name(l.n, l.k), &|| pf.blas.gemm(x, l.w, y, rows, l.n, l.k, ldy, false))
    }

    /// One chunk of `ids` at positions pos .. pos + S; returns the step of its last token when `last`.
    pub(crate) fn prefill_chunk(&mut self, pf: &Pf, ids: &[u32], next: &[u32], last: bool) -> Result<Option<Step>> {
        let tq = Instant::now();
        let s = ids.len();
        let p0 = self.pos;
        if p0 + s > self.capacity {
            return Err(Error(format!("context full ({} tokens)", self.capacity)));
        }
        self.kv_rows(p0, p0 + s)?;
        self.slots_tick(s)?;
        let b = &pf.b;
        let su = s as u32;
        // ---- inputs: embedding rows and n-gram rows (fp16) for the chunk
        {
            let rows = pf.inp_h.slice::<u16>(0, s * H);
            read_embeddings(&self.st, self.cfg.vocab, ids, rows)?;
            if self.layers.iter().any(|l| l.ple.is_some()) {
                let ng = pf.inp_h.slice::<u16>(s * H * 2, s * H);
                self.ngram.embed_batch_f16(ids, ng)?;
                if !next.is_empty() {
                    self.ngram.prefetch(next);
                }
            }
            let st = &self.cuda.stream;
            st.h2d(b.emb_rows.ptr, pf.inp_h.ptr, s * H * 2)?;
            // SAFETY: inp_h holds the embedding rows and then the n-gram rows of a chunk of s rows
            st.h2d(b.emb_ng.ptr, unsafe { pf.inp_h.ptr.add(s * H * 2) }, s * H * 2)?;
        }
        self.pen_sync()?;
        // conv / PLE states: current slot -> the next one; DeltaNet state in place
        let (par0, par1) = (self.ccur, (self.ccur + 1) % self.ncs);
        let scur = self.scur;
        let eps = self.cfg.eps;
        self.k(
            "pf_embed",
            [(H / 256) as u32, su, 1],
            [256, 1, 1],
            0,
            &PfEmbedP { rows: b.emb_rows.ptr, hx: b.hx.ptr },
        )?;
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            let st = &self.state[li];
            if let Some(p) = &l.ple {
                self.gh(pf, b.emb_ng.ptr, &p.key, b.knr.ptr, s, p.key.n)?;
                self.gh(pf, b.emb_ng.ptr, &p.val, b.val.ptr, s, p.val.n)?;
                self.rms(b.hx.ptr, p.norm_query, b.qn.ptr, 4 * s, H, 4)?;
                self.rms(b.knr.ptr, p.norm_key, b.kn.ptr, 4 * s, H, 4)?;
                let g = PfPleGateP { kn: b.kn.ptr, qn: b.qn.ptr, val: b.val.ptr, gv: b.gv.ptr, sq: (H as f32).sqrt() };
                self.k("pf_ple_gate", [4, su, 1], [512, 1, 1], 0, &g)?;
                self.cuda.stream.d2d(b.ext.ptr, self.act.ple[par0].ptr, 9 * HC * 2)?;
                self.rms(b.gv.ptr, p.norm_conv, b.ext.at(9 * HC * 2), 4 * s, H, 4)?;
                let c = PfPleConvP { ext: b.ext.ptr, gv: b.gv.ptr, cw: p.conv_w, hx: b.hx.ptr };
                self.k("pf_ple_conv", [(HC / 256) as u32, su, 1], [256, 1, 1], 0, &c)?;
                self.cuda.stream.d2d(self.act.ple[par1].ptr, b.ext.at(s * HC * 2), 9 * HC * 2)?;
            }
            self.pf_hyper(pf, &l.attn_hc, s)?;
            match &l.mixer {
                Mixer::Lin(w) => {
                    self.g(pf, b.mixed.ptr, &w.qkvz, b.qkvz.ptr, s)?;
                    self.gh(pf, b.mixed.ptr, &w.ba, b.ba.ptr, s, DN_BA)?;
                    let conv = st.conv.as_ref().unwrap();
                    let p = PfDeltaConvP { qkvz: b.qkvz.ptr, cst: conv[par0].ptr, cw: w.conv_w, cv: b.cv.ptr };
                    self.k("pf_delta_conv", [(DN_CONV / 256) as u32, su, 1], [256, 1, 1], 0, &p)?;
                    let p = PfConvStateP { qkvz: b.qkvz.ptr, cst: conv[par0].ptr, nst: conv[par1].ptr, s: s as i32 };
                    self.k("pf_conv_state", [(DN_CONV / 256) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                    let p = PfDeltaQkP {
                        cv: b.cv.ptr,
                        ba: b.ba.ptr,
                        alog: w.alog,
                        dtb: w.dtb,
                        q: b.dq.ptr,
                        k: b.dk.ptr,
                        bg: b.bg.ptr,
                        eps,
                    };
                    self.k("pf_delta_qk", [su, 1, 1], [1024, 1, 1], 0, &p)?;
                    let p = PfDeltaScanP {
                        q: b.dq.ptr,
                        k: b.dk.ptr,
                        cv: b.cv.ptr,
                        bg: b.bg.ptr,
                        st: st.st.as_ref().unwrap()[scur].ptr,
                        o: b.o.ptr,
                        s: s as i32,
                    };
                    // state rows per block (MICRINF_PF_SCAN_ROWS 64 / 32 / 16): smaller blocks, more of them in flight
                    let rb: usize = std::env::var("MICRINF_PF_SCAN_ROWS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .filter(|r| [16, 32, 64].contains(r))
                        .unwrap_or(32);
                    // (a register-chunked WY form, 4-8 tokens per state update, was slower: 200 registers per thread)
                    let name = match rb {
                        16 => "pf_delta_scan16",
                        32 => "pf_delta_scan32",
                        _ => "pf_delta_scan",
                    };
                    self.k(name, [(NV * DV / rb) as u32, 1, 1], [(4 * rb) as u32, 1, 1], 0, &p)?;
                    let p = PfGatedNormP { o: b.o.ptr, qkvz: b.qkvz.ptr, nw: w.nw, xg: b.xg.ptr, eps };
                    self.k("pf_gated_norm", [su, 1, 1], [256, 1, 1], 0, &p)?;
                    self.g(pf, b.xg.ptr, &w.out, b.y.ptr, s)?;
                    self.k(
                        "pf_inject",
                        [(H / 256) as u32, su, 1],
                        [256, 1, 1],
                        0,
                        &PfInjectP { y: b.y.ptr, inj: b.inj.ptr, hx: b.hx.ptr },
                    )?;
                }
                Mixer::Attn(w) => self.pf_attn(pf, st, w, s, p0)?,
            }
            self.pf_hyper(pf, &l.mlp_hc, s)?;
            self.pf_moe(pf, &l.moe, s, li)?;
        }
        self.pos += s;
        self.ccur = par1;
        if self.mtp.is_some() {
            // MTP K/V of the chunk's positions whose next token is in the chunk; the last one waits for its token
            if let Some(m) = self.mtp.as_mut() {
                m.offset = p0;
            }
            self.mtp_prefill_rows(pf, p0, s - 1)?;
            if let Some(m) = self.mtp.as_mut() {
                m.offset = p0 + s - 1;
            }
            self.mtp_pend(b.hx.at((s - 1) * HC * 2))?;
        }
        if std::env::var("MICRINF_PF_TIMING").is_ok() {
            let enq = tq.elapsed().as_secs_f64();
            self.cuda.stream.sync()?;
            eprintln!(
                "prefill chunk {s} rows: enqueued in {:.1} ms, done after {:.1} ms",
                enq * 1e3,
                tq.elapsed().as_secs_f64() * 1e3
            );
        }
        if !last {
            self.cuda.stream.sync()?;
            return Ok(None);
        }
        // the last row through the decode head
        self.cuda.stream.d2d(self.act.hx.ptr, b.hx.at((s - 1) * HC * 2), HC * 2)?;
        self.enc_hyper(&self.mixer, 1)?;
        self.enc_lm(1)?;
        let stream = &self.cuda.stream;
        stream.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        stream.sync()?;
        let out = self.out_h.slice::<i32>(0, 2);
        Ok(Some(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: 0.0 }))
    }

    pub(crate) fn pf_hyper(&self, pf: &Pf, h: &HyperW, s: usize) -> Result<()> {
        self.pf_hyper_on(pf, h, pf.b.hx.ptr, s)
    }
    /// Hyper-connection of `s` bus rows at `hx` -> b.mixed (+ b.inj).
    pub(crate) fn pf_hyper_on(&self, pf: &Pf, h: &HyperW, hx: u64, s: usize) -> Result<()> {
        let b = &pf.b;
        let bw = h.inject.map(|i| i.w).unwrap_or(0);
        let p = HnP { hx, nw: h.norm, bw, hn: b.hn.ptr, bip: b.bip.ptr, eps: self.cfg.eps };
        self.k("pf_hyper_norm", [4, s as u32, 1], [256, 1, 1], 0, &p)?;
        self.g(pf, b.hn.ptr, &h.down, b.dn.ptr, s)?;
        let n = (s * HL) as i64;
        self.k(
            "pf_elt",
            [(n as usize).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &PfEltP { x: b.dn.ptr, out: b.t.ptr, n, i: 0 },
        )?;
        self.g(pf, b.t.ptr, &h.up, b.up.ptr, s)?;
        let p = PfMixP {
            up: b.up.ptr,
            hn: b.hn.ptr,
            bip: if bw != 0 { b.bip.ptr } else { 0 },
            mixed: b.mixed.ptr,
            inj: b.inj.ptr,
        };
        self.k("pf_hyper_mix", [(H / 256) as u32, s as u32, 1], [256, 1, 1], 0, &p)
    }

    fn pf_attn(&self, pf: &Pf, st: &LayerState, w: &AttnW, s: usize, p0: usize) -> Result<()> {
        let b = &pf.b;
        let cap = self.kv_cap;
        let ctx = self.capacity;
        let q8 = self.kv.kq() != 0;
        self.g(pf, b.mixed.ptr, &w.q, b.qg.ptr, s)?;
        self.gh(pf, b.mixed.ptr, &w.kv, b.kv.ptr, s, w.kv.n)?;
        self.gh(pf, b.mixed.ptr, &w.iqk, b.qk.ptr, s, w.iqk.n)?;
        let (kc, vc, ik, kg) =
            (st.kc.as_ref().unwrap(), st.vc.as_ref().unwrap(), st.ik.as_ref().unwrap(), st.kg.as_ref().unwrap());
        let rb = self.cfg.rope_theta.log2();
        let a = AttnPrepP {
            qg: b.qg.ptr,
            kv: b.kv.ptr,
            qk: b.qk.ptr,
            qn: w.qn,
            kn: w.kn,
            prm: 0,
            q: b.q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb,
            eps: self.cfg.eps,
            cap: cap as i32,
            tab: 0,
        };
        let pt = self.kv_pt();
        let p = PfAttnPrepP { a, p0: p0 as i32, pt };
        self.k(if q8 { "pf_attn_prep_q8" } else { "pf_attn_prep_f16" }, [18, s as u32, 1], [64, 1, 1], 0, &p)?;
        // indexer group keys of the groups completed in this chunk: from the group holding row p0 (a chunk that starts
        // inside a group completes it; its earlier rows are in the indexer key ring), as Metal's prefill (pos / 4)
        let g0 = p0 / RATIO;
        let g1 = (p0 + s) / RATIO;
        if g1 > g0 {
            let a = IdxGroupP {
                ik: ik.ptr,
                w: w.ikn,
                prm: 0,
                kg: kg.ptr,
                theta: self.cfg.rope_theta,
                eps: self.cfg.eps,
                tab: 0,
            };
            self.k("pf_group_key", [(g1 - g0) as u32, 1, 1], [32, 1, 1], 0, &PfGroupP { a, g0: g0 as i32, pt })?;
        }
        // QSA selection of the rows past 2051 tokens of context
        let ng_last = (p0 + s) / RATIO;
        if ng_last > KG {
            let a = IdxQP { qk: b.qk.ptr, w: w.iqn, prm: 0, iq: b.iq.ptr, rb, eps: self.cfg.eps };
            self.k("pf_idx_q", [IDX_HEADS as u32, s as u32, 1], [32, 1, 1], 0, &PfIdxQP { a, p0: p0 as i32 })?;
            // the group keys in logical order (paged pool: gathered once per layer and chunk)
            let kgl = self.kv_groups_logical(kg.ptr, ng_last)?;
            let mut r0 = 0;
            while r0 < s {
                let rn = SC_ROWS.min(s - r0);
                let ngr = (p0 + r0 + rn) / RATIO; // groups any row of this block can use
                if ngr > KG {
                    let ldg = ngr;
                    self.timed("gemm_indexer", &|| {
                        pf.blas.gemm(b.iq.at(r0 * IQ_DIM * 2), kgl, b.sc4.ptr, rn * IDX_HEADS, ngr, ID, ldg, true)
                    })?;
                    let p = PfSelectP {
                        sc4: b.sc4.ptr,
                        toks: b.toks.at(r0 * (KG * RATIO + 4) * 4),
                        sc: b.sc4.ptr,
                        ldg: ldg as i32,
                        p0: (p0 + r0) as i32,
                        isq: (ID as f32).sqrt(),
                    };
                    self.k("pf_idx_select", [rn as u32, 1, 1], [1024, 1, 1], 0, &p)?;
                }
                r0 += rn;
            }
        }
        let p = PfAttnP {
            q: b.q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            toks: b.toks.ptr,
            qg: b.qg.ptr,
            og: b.og.ptr,
            scale: 1.0 / (HD as f32).sqrt(),
            cap: cap as i32,
            p0: p0 as i32,
            s: s as i32,
            pt,
            ctx: ctx as i32,
        };
        if std::env::var("MICRINF_PF_ATTN_SIMT").map(|v| v == "1").unwrap_or(false) {
            self.k(if q8 { "pf_attn_q8" } else { "pf_attn_f16" }, [2, s.div_ceil(8) as u32, 1], [256, 1, 1], 0, &p)?;
        } else {
            // tensor-core attention (shared memory: Q, K and V tiles, scores, P, O)
            let smem = (16 * 264 * 2 + 2 * 64 * 264 * 2 + 16 * 64 * 4 + 16 * 72 * 2 + 16 * 256 * 4 + 3 * 16 * 4) as u32;
            if std::env::var("MICRINF_PF_ATTN1").map(|v| v == "1").unwrap_or(false) {
                self.k(if q8 { "pf_attn_tc_q8" } else { "pf_attn_tc_f16" }, [2, s as u32, 1], [128, 1, 1], smem, &p)?;
            } else {
                // R rows per block (MICRINF_PF_ATTN_ROWS 2 or 4): TaSmemR<R> + R group bitmaps + one extra-key list
                let r: usize = std::env::var("MICRINF_PF_ATTN_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&r| r == 2 || r == 4)
                    .unwrap_or(2);
                let small = self.cuda.max_smem < 160 * 1024;
                // (the group bitmaps cover a sequence's context, not the pool)
                let smem_r = pf_attn_smem(ctx, r, small) as u32;
                let name = match (r, q8) {
                    (2, true) if small => "pf_attn_tc2s_q8",
                    (2, false) if small => "pf_attn_tc2s_f16",
                    (2, true) => "pf_attn_tc2_q8",
                    (2, false) => "pf_attn_tc2_f16",
                    (_, true) => "pf_attn_tc4_q8",
                    (_, false) => "pf_attn_tc4_f16",
                };
                self.k(name, [2, s.div_ceil(r) as u32, 1], [(32 * r * 2).max(128) as u32, 1, 1], smem_r, &p)?;
            }
        }
        self.g(pf, b.og.ptr, &w.o, b.y.ptr, s)?;
        self.k(
            "pf_inject",
            [(H / 256) as u32, s as u32, 1],
            [256, 1, 1],
            0,
            &PfInjectP { y: b.y.ptr, inj: b.inj.ptr, hx: b.hx.ptr },
        )
    }

    pub(crate) fn pf_moe(&self, pf: &Pf, m: &MoeW, s: usize, li: usize) -> Result<()> {
        let b = &pf.b;
        let su = s as u32;
        let pairs = s * PER_TOKEN;
        // router (rows 0..256) + shared expert gate (row 256) in one GEMM, row stride 260
        self.gh(pf, b.mixed.ptr, &HLin { n: ROUTER_ROWS, ..m.router }, b.rl.ptr, s, ROUTER_ROWS)?;
        self.k(
            "pf_router_topk",
            [su, 1, 1],
            [256, 1, 1],
            0,
            &PfRouterP { logits: b.rl.ptr, idx: b.idx.ptr, w: b.w.ptr },
        )?;
        self.k("pf_had", [su, 1, 1], [256, 1, 1], 0, &HadP { x: b.mixed.ptr, sign: m.ex.sign.ptr, xr: b.xr.ptr })?;
        let per = pairs / EXPERTS;
        let tile = match std::env::var("MICRINF_PF_TILE").ok().and_then(|v| v.parse::<i32>().ok()) {
            // 128-pair tiles (MICRINF_PF_TILE=128) halve the weight decoding of long prompts, but the down projection
            // loses more to occupancy than it gains (16K prompt: gate/up -5 %, down +45 %)
            Some(t @ (16 | 32 | 64 | 128)) => t,
            _ if per >= 20 => 64,
            _ if per >= 16 => 32,
            _ => 16,
        };
        let plan = PfPlanP {
            idx: b.idx.ptr,
            counts: b.counts.ptr,
            cursor: b.cursor.ptr,
            offsets: b.offsets.ptr,
            tiles: b.tiles.ptr,
            sorted: b.sorted.ptr,
            pairs: pairs as i32,
            tile,
        };
        let pb = pairs.div_ceil(256) as u32;
        self.k("pf_plan_count", [pb, 1, 1], [256, 1, 1], 0, &plan)?;
        self.k("pf_plan_scan", [1, 1, 1], [32, 1, 1], 0, &plan)?;
        self.k("pf_plan_scatter", [pb, 1, 1], [256, 1, 1], 0, &plan)?;
        let max_tiles = (pairs / tile as usize + pairs.min(EXPERTS)) as u32;
        let (rec, fmt) = (m.ex.rec_ptr(), m.ex.fmt_ptr());
        let gp = PfGroupedP {
            rec,
            fmt,
            x: b.mixed.ptr,
            xr: b.xr.ptr,
            offsets: b.offsets.ptr,
            tiles: b.tiles.ptr,
            sorted: b.sorted.ptr,
            w: b.w.ptr,
            gu: b.gu.ptr,
            y: b.ydn.ptr,
        };
        let smem = |kmt: usize| pf_grouped_smem(kmt) as u32;
        let (gu_k, dn_k) = match tile {
            128 => ("pf_grouped_gu_128", "pf_grouped_dn_128"),
            64 => ("pf_grouped_gu_64", "pf_grouped_dn_64"),
            32 => ("pf_grouped_gu_32", "pf_grouped_dn_32"),
            _ => ("pf_grouped_gu_16", "pf_grouped_dn_16"),
        };
        // long prompts: 128-pair tiles for gate/up (half the weight decoding), 64 for down (occupancy)
        let split = tile == 64 && per >= 48 && std::env::var("MICRINF_PF_TILE").is_err();
        let routed = |rec: u64| -> Result<()> {
            let gp = PfGroupedP { rec, ..gp };
            if split {
                let p128 = PfPlanP { tile: 128, ..plan };
                self.k("pf_plan_tiles", [1, 1, 1], [32, 1, 1], 0, &p128)?;
                let mt = (pairs / 128 + pairs.min(EXPERTS)) as u32;
                self.k("pf_grouped_gu_128", [mt, (2 * INTER / 128) as u32, 1], [256, 1, 1], smem(128), &gp)?;
                self.k("pf_plan_tiles", [1, 1, 1], [32, 1, 1], 0, &plan)?;
            } else {
                self.k(gu_k, [max_tiles, (2 * INTER / 128) as u32, 1], [256, 1, 1], smem(tile as usize), &gp)?;
            }
            self.k(
                "pf_exp_act",
                [pairs as u32, 1, 1],
                [256, 1, 1],
                0,
                &PfActP { rec, fmt, idx: b.idx.ptr, gu: b.gu.ptr, act: b.act.ptr },
            )?;
            self.k(
                dn_k,
                [max_tiles, (H / 128) as u32, 1],
                [256, 1, 1],
                smem(tile as usize),
                &PfGroupedP { x: b.act.ptr, ..gp },
            )
        };
        match &self.off {
            None => routed(rec)?,
            Some(off) => {
                // offload: the chunk's routed experts in rounds. Round 0 runs the experts with a VRAM slot; then the
                // misses are copied (DMA, full PCIe bandwidth) into the staging buffer, as many per round as fit, and
                // run from there. A round's table holds only its experts (the kernels skip the others).
                self.cuda.stream.sync()?;
                let offs: Vec<i32> = b
                    .offsets
                    .bytes(0, (EXPERTS + 1) * 4)?
                    .chunks(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let st = &off.layers[li];
                let slot: Vec<i32> = crate::device::cuda::DevBuf::read_at(st.param.slot, EXPERTS * 4)?
                    .chunks(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let base: Vec<u64> =
                    m.ex.table
                        .bytes(0, EXPERTS * 8)?
                        .chunks(8)
                        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                let used: Vec<usize> = (0..EXPERTS).filter(|&e| offs[e + 1] > offs[e]).collect();
                {
                    // routing counts for the slot pools (Engine::slots_rebalance)
                    let mut pf = off.pf_freq.borrow_mut();
                    for &e in &used {
                        let c = &mut pf[li * EXPERTS + e];
                        *c = c.saturating_add((offs[e + 1] - offs[e]) as u32);
                    }
                }
                let (res, mut miss): (Vec<usize>, Vec<usize>) =
                    used.iter().partition(|&&e| slot[e] >= 0 || slot[e] == -2);
                // CPU share of the misses (cost model): experts with few tokens go to the CPU workers while the GPU
                // runs the resident experts and copies the other misses; the CPU takes an expert while its total time
                // stays below the remaining copy time
                let rb =
                    |e: usize| crate::weights::store::record_bytes(off._host.fmt[li * EXPERTS + e]).unwrap() as f64;
                let toks = |e: usize| (offs[e + 1] - offs[e]) as usize;
                let mut cpu_e: Vec<usize> = Vec::new();
                if let (Some(_), Some(_)) = (&off._cpu, &off.pf_cpu) {
                    let max_t = pf_cpu_tokens();
                    let pcie = off.opts.pcie_gbps as f64 * 1e9;
                    let rate = |e: usize| {
                        off.opts.cpu_gbps as f64
                            * 1e9
                            * st.param.cpu_rate[off._host.cls[li * EXPERTS + e] as usize].max(0.05) as f64
                    };
                    // cold records (memory-mapped file, not pinned) are copied through pageable memory: slower, so
                    // the CPU takes them with more tokens
                    let cold = |e: usize| off._host.rec[li * EXPERTS + e].1 == 0;
                    let dma = |e: usize| rb(e) / if cold(e) { pcie / 4.0 } else { pcie };
                    let tmax = |e: usize| if cold(e) { 4 * max_t } else { max_t };
                    let mut t_dma: f64 = miss.iter().map(|&e| dma(e)).sum();
                    let mut t_cpu = 60e-6;
                    let mut pairs_cpu = 0;
                    // trellis records only with the CPU trellis kernels (AVX2; not with MICRINF_CPU_NO_AVX2=1)
                    let cpu_trellis = crate::offload::cpu_experts::trellis_supported();
                    let cpu_ok =
                        |e: usize| cpu_trellis || !crate::weights::store::is_trellis(off._host.fmt[li * EXPERTS + e]);
                    let mut cand: Vec<usize> =
                        miss.iter().copied().filter(|&e| toks(e) <= tmax(e) && cpu_ok(e)).collect();
                    cand.sort_by(|&a, &b| {
                        (toks(a) as f64 * rb(a) / rate(a)).partial_cmp(&(toks(b) as f64 * rb(b) / rate(b))).unwrap()
                    });
                    for e in cand {
                        let c = toks(e) as f64 * rb(e) / rate(e);
                        let d = dma(e);
                        if t_cpu + c > t_dma - d || pairs_cpu + toks(e) > crate::run::PF_CPU_MAX {
                            continue;
                        }
                        t_cpu += c;
                        t_dma -= d;
                        pairs_cpu += toks(e);
                        cpu_e.push(e);
                    }
                    miss.retain(|e| !cpu_e.contains(e));
                }
                // misses that find a free slot of their class (a cold start, or slots freed since) are copied into
                // it instead of the staging buffer and stay resident: later chunks and the decode passes read them
                // from VRAM (without this a prompt on fresh slots left them empty, and the first answer's decode
                // read every expert over PCIe). The most routed first; no slot is evicted.
                let mut admit: HashMap<usize, u64> = HashMap::new();
                if !miss.is_empty() && pf_admit() {
                    let mut free: Vec<Vec<i32>> = vec![Vec::new(); crate::weights::store::NFMT];
                    for f in 1..crate::weights::store::NFMT {
                        if st.active[f] > 0 {
                            let o = crate::device::cuda::DevBuf::read_at(st.param.owner[f], st.active[f] as usize * 4)?;
                            free[f] = (0..st.active[f])
                                .rev()
                                .filter(|&s| {
                                    i32::from_le_bytes(o[s as usize * 4..s as usize * 4 + 4].try_into().unwrap()) < 0
                                })
                                .collect();
                        }
                    }
                    let mut cand = miss.clone();
                    cand.sort_by_key(|&e| std::cmp::Reverse(toks(e)));
                    let clock = crate::device::cuda::DevBuf::read_at(st.param.clock, 4)?;
                    for e in cand {
                        let f = off._host.cls[li * EXPERTS + e] as usize;
                        let Some(sl) = free[f].pop() else { continue };
                        let dst = st.param.pool[f] + sl as u64 * st.param.slot_bytes[f] as u64;
                        crate::device::cuda::copy_h2d(st.param.owner[f] + sl as u64 * 4, &(e as i32).to_le_bytes())?;
                        crate::device::cuda::copy_h2d(st.param.stamp[f] + sl as u64 * 4, &clock)?;
                        crate::device::cuda::copy_h2d(st.param.slot + e as u64 * 4, &sl.to_le_bytes())?;
                        crate::device::cuda::copy_h2d(st.param.base + e as u64 * 8, &dst.to_le_bytes())?;
                        admit.insert(e, dst);
                    }
                }
                // routing tables: round 0 (resident), then one per staging chunk
                // staging in two halves (copy stream): the next round's records cross PCIe while this round computes
                let dbl = off.pf_copy.is_some() && off.staging_slots >= 2;
                let half = if dbl { off.staging_slots / 2 } else { off.staging_slots.max(1) };
                let chunks: Vec<&[usize]> = miss.chunks(half).collect();
                let slot_of = |r: usize, j: usize| match admit.get(&chunks[r][j]) {
                    Some(&d) => d,
                    None => off.staging.at(((if dbl { r % 2 } else { 0 }) * half + j) * off.staging_rec),
                };
                let mut tables = vec![0u64; (1 + chunks.len()) * EXPERTS];
                for &e in &res {
                    tables[e] = base[e];
                }
                for (r, chunk) in chunks.iter().enumerate() {
                    for (j, &e) in chunk.iter().enumerate() {
                        tables[(1 + r) * EXPERTS + e] = slot_of(r, j);
                    }
                }
                let tb = &off.round_table;
                tb.write(0, crate::util::as_bytes(&tables))?;
                // CPU inputs (read before the GPU rounds are queued: the stream is idle here)
                let mut cpu_items: Vec<(u64, i32, usize, usize)> = Vec::new();
                let (mut cpu_x, mut cpu_w) = (Vec::new(), Vec::new());
                if !cpu_e.is_empty() {
                    let sorted: Vec<i32> = b
                        .sorted
                        .bytes(0, pairs * 4)?
                        .chunks(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let wv: Vec<f32> =
                        b.w.bytes(0, pairs * 4)?.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let mut tok_map: Vec<i32> = vec![-1; s];
                    let mut rows: Vec<usize> = Vec::new();
                    for &e in &cpu_e {
                        let (h, _) = off._host.rec[li * EXPERTS + e];
                        for &pr in &sorted[offs[e] as usize..offs[e + 1] as usize] {
                            let t = pr as usize / 8;
                            if tok_map[t] < 0 {
                                tok_map[t] = rows.len() as i32;
                                rows.push(t);
                            }
                            cpu_items.push((h, off._host.fmt[li * EXPERTS + e], tok_map[t] as usize, cpu_items.len()));
                            cpu_w.push(wv[pr as usize]);
                        }
                    }
                    let hp = off.pf_cpu.as_ref().unwrap();
                    // SAFETY: the pair-index area of the mapped buffer (PF_CPU_MAX entries)
                    let idx = unsafe {
                        std::slice::from_raw_parts_mut(
                            hp.ptr.add(crate::run::PF_CPU_MAX * H * 2) as *mut i32,
                            crate::run::PF_CPU_MAX,
                        )
                    };
                    let mut k = 0;
                    for &e in &cpu_e {
                        for &pr in &sorted[offs[e] as usize..offs[e + 1] as usize] {
                            idx[k] = pr;
                            k += 1;
                        }
                    }
                    let lo = *rows.iter().min().unwrap();
                    let hi = *rows.iter().max().unwrap() + 1;
                    let raw = b.mixed.bytes(lo * H * 2, (hi - lo) * H * 2)?;
                    cpu_x = vec![0u16; rows.len() * H];
                    for (j, &t) in rows.iter().enumerate() {
                        for c in 0..H {
                            let o = ((t - lo) * H + c) * 2;
                            cpu_x[j * H + c] = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        }
                    }
                }
                let copy = |r: usize, st: &crate::device::cuda::Stream| -> Result<()> {
                    for (j, &e) in chunks[r].iter().enumerate() {
                        let (h, _) = off._host.rec[li * EXPERTS + e];
                        st.h2d(slot_of(r, j), h as *const u8, rb(e) as usize)?;
                    }
                    Ok(())
                };
                match (&off.pf_copy, dbl) {
                    (Some((cs, copied, freed)), true) => {
                        // copies of rounds 0 and 1 start at once (overlapping the resident round); round r + 2 is
                        // queued after round r released its half
                        for r in 0..chunks.len().min(2) {
                            cs.wait(&freed[r % 2])?;
                            copy(r, cs)?;
                            copied[r % 2].record(cs)?;
                        }
                        if !res.is_empty() {
                            routed(tb.ptr)?;
                        }
                        for r in 0..chunks.len() {
                            self.cuda.stream.wait(&copied[r % 2])?;
                            routed(tb.at((1 + r) * 256 * 8))?;
                            freed[r % 2].record(&self.cuda.stream)?;
                            if r + 2 < chunks.len() {
                                cs.wait(&freed[r % 2])?;
                                copy(r + 2, cs)?;
                                copied[r % 2].record(cs)?;
                            }
                        }
                    }
                    _ => {
                        if !res.is_empty() {
                            routed(tb.ptr)?;
                        }
                        for r in 0..chunks.len() {
                            copy(r, &self.cuda.stream)?;
                            routed(tb.at((1 + r) * 256 * 8))?;
                        }
                    }
                }
                if !cpu_items.is_empty() {
                    let hp = off.pf_cpu.as_ref().unwrap();
                    // SAFETY: hp is the pinned output buffer of the prefill's CPU rows
                    unsafe { off._cpu.as_ref().unwrap().run_batch(&cpu_items, &cpu_x, &cpu_w, hp.ptr as *mut u16) };
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let p =
                        PfScatterP { src: hp.dev, idx: hp.dev + (crate::run::PF_CPU_MAX * H * 2) as u64, y: b.ydn.ptr };
                    self.k("pf_scatter_rows", [cpu_items.len() as u32, 1, 1], [256, 1, 1], 0, &p)?;
                }
                if off.opts.stats {
                    let mut c = PF_CPU_STATS.lock().unwrap();
                    c.0 += cpu_items.len();
                    c.1 += cpu_e.len();
                    c.2 += miss.len();
                    PF_ADMITTED.fetch_add(admit.len(), std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        self.g(pf, b.mixed.ptr, &m.sgu, b.sgu.ptr, s)?;
        let n = (s * INTER) as i64;
        self.k(
            "pf_elt",
            [(n as usize).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &PfEltP { x: b.sgu.ptr, out: b.sa.ptr, n, i: INTER as i32 },
        )?;
        self.g(pf, b.sa.ptr, &m.sdown, b.sh.ptr, s)?;
        let p = PfCombineP { y: b.ydn.ptr, rl: b.rl.ptr, sh: b.sh.ptr, inj: b.inj.ptr, hx: b.hx.ptr };
        self.k("pf_combine", [(H / 256) as u32, su, 1], [256, 1, 1], 0, &p)
    }
}

fn gemm_name(n: usize, k: usize) -> &'static str {
    match (n, k) {
        (256, 8192) => "gemm_hyper_down",
        (8192, 256) => "gemm_hyper_up",
        (12288, 2048) => "gemm_qkvz",
        (64, 2048) => "gemm_ba",
        (2048, 4096) => "gemm_out_o",
        (8192, 2048) => "gemm_q_or_plekey",
        (1024, 2048) => "gemm_kv_or_sgu",
        (640, 2048) => "gemm_iqk",
        (260, 2048) => "gemm_router",
        (2048, 512) => "gemm_sdown",
        (2048, 2048) => "gemm_pleval",
        _ => "gemm_other",
    }
}

/// Prefill misses copied into free slots, since the start (MICRINF_OFFLOAD_STATS=1).
pub(crate) static PF_ADMITTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prefill misses go into free slots (MICRINF_OFFLOAD_PF_ADMIT=0: staging only, as v0.2.4, for exact-digest tests).
fn pf_admit() -> bool {
    std::env::var("MICRINF_OFFLOAD_PF_ADMIT").map(|v| v != "0").unwrap_or(true)
}

/// Prefill CPU experts: (pairs, experts) on the CPU and misses copied, since the start (MICRINF_OFFLOAD_STATS=1).
pub(crate) static PF_CPU_STATS: std::sync::Mutex<(usize, usize, usize)> = std::sync::Mutex::new((0, 0, 0));

/// Most tokens a missed expert may have to be computed on the CPU in a prefill (MICRINF_OFFLOAD_PF_CPU_TOKENS,
/// default 2; 0 disables the CPU share).
fn pf_cpu_tokens() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("MICRINF_OFFLOAD_PF_CPU_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// Bump allocator for the prefill buffers: separate allocations, or views into one VMM arena (offload: the prefill
/// borrows VRAM for larger chunks). The fixed-size buffers come first so their addresses do not depend on the rows.
struct PfAlloc {
    base: Option<u64>,
    off: usize,
}
impl PfAlloc {
    fn take(&mut self, n: usize, zero: bool) -> Result<DevBuf> {
        let n = n.max(1).div_ceil(256) * 256;
        match self.base {
            None if zero => DevBuf::zeroed(n),
            None => DevBuf::new(n),
            Some(b) => {
                let d = DevBuf { ptr: b + self.off as u64, len: n, view: true };
                self.off += n;
                Ok(d)
            }
        }
    }
}

/// Dynamic shared memory of pf_grouped_{gu,dn}_<kmt> (kernels/experts_prefill.cuh): the X and weight tiles (one
/// buffer at 16 pairs, two above), at least the [kmt][128] float accumulators of the epilogue.
pub(crate) fn pf_grouped_smem(kmt: usize) -> usize {
    let buffers = if kmt == 16 { 1 } else { 2 };
    (buffers * (kmt + 128) * 72 * 2).max(kmt * 128 * 4)
}

/// Dynamic shared memory of the tensor-core prefill attention with `r` rows per block at KV capacity `cap`: the tiles
/// (64-key tiles need ~110 KB: 32-key tiles on `small` GPUs (sm_86: 99 KB) and with 4 rows), a QSA group bitmap per
/// row (cap / 4 bits: grows with the context) and one extra-key list.
pub(crate) fn pf_attn_smem(cap: usize, r: usize, small: bool) -> usize {
    let tk = if r == 4 || small { 32 } else { 64 };
    let ta =
        8 * r * 264 * 2 + 2 * tk * 264 * 2 + 8 * r * tk * 4 + 8 * r * (tk + 8) * 2 + 8 * r * 256 * 4 + 3 * 8 * r * 4;
    let gw = (cap / RATIO).div_ceil(32);
    ta + r * gw * 4 + (KG * RATIO + 4) * 4
}

/// Largest KV capacity (a multiple of 2048) whose prefill attention fits in `max_smem` bytes of shared memory per block
/// (device/cuda.rs leaves 8 KB of the opt-in maximum): Thor (227 KB) above 1M, sm_86 (99 KB) about 352K.
pub(crate) fn max_capacity_for_smem(max_smem: usize) -> usize {
    let small = max_smem < 160 * 1024;
    let avail = max_smem.saturating_sub(8 * 1024);
    let base = pf_attn_smem(0, 2, small);
    // each 2048 positions add 2 rows x 512 bits = 128 bytes
    avail.saturating_sub(base) / 128 * BLOCK
}

/// The prefill buffers for chunks of `s` rows (`base`: views from that address; returns the bytes used).
pub(crate) fn pf_bufs(s: usize, cap: usize, base: Option<u64>) -> Result<(PfBufs, usize)> {
    let mut a = PfAlloc { base, off: 0 };
    let b = PfBufs {
        sc4: a.take((SC_ROWS.min(s) * IDX_HEADS * (cap / RATIO)) * 4, false)?,
        counts: a.take(EXPERTS * 4, true)?,
        cursor: a.take(EXPERTS * 4, false)?,
        offsets: a.take((EXPERTS + 1) * 4, false)?,
        tiles: a.take((EXPERTS + 1) * 4, false)?,
        emb_rows: a.take((s * H) * 2, false)?,
        emb_ng: a.take((s * H) * 2, false)?,
        hx: a.take((s * HC) * 2, false)?,
        hn: a.take((s * HC) * 2, false)?,
        bip: a.take((s * 16) * 4, false)?,
        dn: a.take((s * HL) * 2, false)?,
        t: a.take((s * HL) * 2, false)?,
        up: a.take((s * HC) * 2, false)?,
        mixed: a.take((s * H) * 2, false)?,
        inj: a.take((s * 4) * 2, false)?,
        qkvz: a.take((s * DN_QKVZ) * 2, false)?,
        ba: a.take((s * DN_BA) * 2, false)?,
        cv: a.take((s * DN_CONV) * 2, false)?,
        dq: a.take((s * DN_QK) * 4, false)?,
        dk: a.take((s * DN_QK) * 4, false)?,
        bg: a.take((s * DN_BA) * 4, false)?,
        o: a.take((s * DN_V) * 4, false)?,
        xg: a.take((s * DN_V) * 2, false)?,
        y: a.take((s * H) * 2, false)?,
        qg: a.take((s * QG_DIM) * 2, false)?,
        kv: a.take((s * KV_DIM) * 2, false)?,
        qk: a.take((s * IQK_DIM) * 2, false)?,
        q: a.take((s * Q_DIM) * 2, false)?,
        og: a.take((s * Q_DIM) * 2, false)?,
        iq: a.take((s * IQ_DIM) * 2, false)?,
        toks: a.take(s * (KG * RATIO + 4) * 4, false)?,
        rl: a.take((s * ROUTER_ROWS) * 2, false)?,
        idx: a.take(s * PER_TOKEN * 4, false)?,
        w: a.take((s * PER_TOKEN) * 4, false)?,
        xr: a.take((s * H) * 2, false)?,
        sorted: a.take(s * PER_TOKEN * 4, false)?,
        gu: a.take((s * PER_TOKEN * 2 * INTER) * 4, false)?,
        act: a.take((s * PER_TOKEN * INTER) * 2, false)?,
        ydn: a.take((s * 8 * H) * 2, false)?,
        sgu: a.take((s * 2 * INTER) * 2, false)?,
        sa: a.take((s * INTER) * 2, false)?,
        sh: a.take((s * H) * 2, false)?,
        knr: a.take((s * HC) * 2, false)?,
        kn: a.take((s * HC) * 2, false)?,
        qn: a.take((s * HC) * 2, false)?,
        val: a.take((s * H) * 2, false)?,
        gv: a.take((s * HC) * 2, false)?,
        ext: a.take(((s + 9) * HC) * 2, false)?,
    };
    Ok((b, a.off))
}

/// The embedding rows of a chunk: every different token once (a 2,048-token chunk has about 440 of them), read and
/// decoded on several threads (the trellis table on the SSD costs a pread and a 2,048-point transform per row).
fn read_embeddings(st: &SafeTensors, vocab: usize, ids: &[u32], rows: &mut [u16]) -> Result<()> {
    if let Some(&id) = ids.iter().find(|&&i| i as usize >= vocab) {
        return Err(Error(format!("token {id} out of range")));
    }
    let mut uniq: Vec<u32> = ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let mut buf = vec![0u16; uniq.len() * H];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(uniq.len().max(1));
    let per = uniq.len().div_ceil(threads).max(1);
    let res: Vec<Result<()>> = std::thread::scope(|sc| {
        let hs: Vec<_> = buf
            .chunks_mut(per * H)
            .zip(uniq.chunks(per))
            .map(|(out, toks)| {
                sc.spawn(move || -> Result<()> {
                    for (o, &t) in out.chunks_mut(H).zip(toks) {
                        read_embedding(st, t as usize, o)?;
                    }
                    Ok(())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in res {
        r?;
    }
    for (r, &id) in ids.iter().enumerate() {
        let k = uniq.binary_search(&id).unwrap();
        rows[r * H..(r + 1) * H].copy_from_slice(&buf[k * H..(k + 1) * H]);
    }
    Ok(())
}

/// Bytes of the prefill buffers for chunks of `rows` with KV capacity `cap` (offload/policy.rs).
pub(crate) fn prefill_buffer_bytes(rows: usize, cap: usize) -> usize {
    prefill::pf_bufs(rows, cap, Some(0)).map(|(_, n)| n).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The context limit of the prefill attention's shared memory: Thor (227 KB opt-in) takes 1M, an sm_86 GPU
    /// (99 KB) about 356K, and every capacity up to the limit fits.
    #[test]
    fn prefill_attention_smem_limit() {
        let thor = max_capacity_for_smem(232_448);
        assert!(thor >= crate::offload::policy::MAX_CONTEXT, "{thor}");
        let sm86 = max_capacity_for_smem(101_376);
        assert!((327_680..=393_216).contains(&sm86), "{sm86}");
        assert!(pf_attn_smem(sm86, 2, true) <= 101_376 - 8 * 1024);
        assert!(pf_attn_smem(sm86 + 2048, 2, true) > 101_376 - 8 * 1024);
        assert!(pf_attn_smem(crate::offload::policy::MAX_CONTEXT, 2, false) <= 232_448 - 8 * 1024);
    }
}
