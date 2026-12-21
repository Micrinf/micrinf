//! Speculative verify pass of the engine: S <= 4 tokens through all 40 layers in one command buffer, every row's
//! arithmetic identical to a decode step of that token (so greedy decoding with MTP equals greedy decoding without),
//! plus the per-token state slots the commit of a prefix needs (draft/mtp/cycle.rs), and [`SpecBase`] for
//! `mtp::cycle`.
use super::*;
use crate::qwen4::mtp::cycle::{BusView, SpecBase};

use crate::qwen4::mtp::cycle;
use crate::qwen4::specs::mtp::{self as ms, Kernels};

/// Max rows of an MTP verify pass, of one sequence in a merged pass, and of one multi-row kernel chunk.
pub const SMAX: usize = 4;
/// Max rows of a block verify pass (one sequence: a DFlash2 block, the anchor + 7 drafts; [`Engine::set_verify_rows`]).
/// Its multi-row kernels run in chunks of at most [`SMAX`] rows (every row's arithmetic is a decode step's as before).
pub const VMAX: usize = crate::qwen4::dflash2::MAX_BLOCK;
/// Max rows of a merged decode pass (run/merged.rs: rows of up to SMAX sequences, each at most SMAX rows).
pub const MMAX: usize = 8;
/// Max rows of a tree verify pass (run/tree.rs); the per-row buffers of the verify pass have TMAX rows. At most the
/// rows the lm_head penalty kernels keep per-row guards for (ops/head.rs FLAGS: script switch, the once token,
/// DRY, the drafts' presence penalty); the tree kernels also take up to 64 (deltanet_step_tree: device tape past 16).
pub const TMAX: usize = 16;

/// DeltaNet state / conv scratch slots (a verify pass of S rows uses S - 1; a merged pass sum(n - 1) over its groups);
/// block verify passes of up to [`VMAX`] rows allocate VMAX - 1
pub const SCR: usize = 4;
/// per-row int parameter stride (bytes)
pub(crate) const PRM_STRIDE: usize = 256;
/// experts_tiles_verify tiles of a pass (uint4 each, staged and column lists): an expert with n of the 8 TMAX picks has
/// ceil(n / c) <= 1 + (n - 1) / 8 tiles (c = CAP or 8, both >= 8), so all 256 experts have at most 256 + 8 TMAX / 8
const XTILES: usize = EXPERTS + PER_TOKEN * TMAX / 8;

/// What differs between recorded verify command lists.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct VKey {
    /// sequence (context/seq.rs)
    pub(crate) slot: usize,
    pub(crate) s: usize,
    pub(crate) par: usize,
    /// position of row 0 mod 4 (which rows complete an indexer group)
    pub(crate) pmod: usize,
    /// first row with sparse attention (s: none)
    pub(crate) sparse_from: usize,
    /// run on the merged multi-row kernels
    pub(crate) block: bool,
    /// routed experts grouped by expert (experts_up_grouped_verify / experts_down_grouped_verify)
    pub(crate) grouped: bool,
}

/// Per layer the weight-heavy parts run multi-row (weights read once for the S rows): the trellis linears through
/// the kC8* kernels (dense_trellis_rotate, dense_trellis_matvec_rows, dense_trellis_matvec_rows_nax,
/// dense_trellis_matvec_rows_inject), the hyper-connections through hyper_down_rotate / dense_trellis_matvec_rows +
/// hyper_inject_matvec per row + hyper_mix_rows, the fp16 linears through `dense_fp16_matvec_rows` / `draft_mtp_matvec`
/// (MLX gemv per row; the router per row with the decode dense_fp16_matvec), the DeltaNet steps of the S rows through
/// `deltanet_step_verify`, routed experts through `experts_up_verify` / `experts_down_verify` for S = 2 (one trellis
/// decode per distinct expert for both rows) or the decode kernels experts_up / experts_down over the 8 S (row, expert)
/// pairs, the two-stage lm_head through the trellis kernels + `head_penalty_topk` + `head_penalty_argmax` (with the
/// presence penalty, ops/head.rs). Everything else per token (attention, indexer, PLE conv, MoE combine, FP16 expert)
/// uses the decode kernels row by row with per-row parameters.
///
/// State slots: the DeltaNet recurrent state of the last row S - 1 is written in place (the committed state when every
/// row is kept, the common case: no copy), row t < S - 1 writes scratch slot t; conv and PLE states: row 0 like a
/// decode step (ping-pong to parity 1 - par), rows r >= 1 scratch slot r - 1. `commit(keep)` copies (GPU blit) the
/// DeltaNet scratch slot keep - 1 when keep < S (~60 MB) and the conv / PLE scratch slot keep - 2 when keep >= 2
/// (~1.6 MB), sets the position / parity, and rewinds the n-gram context. KV / indexer rows past the kept prefix are
/// stale and overwritten later; indexer group keys completed by rejected tokens are recomputed when their 4th token is
/// consumed again.
///
/// Buffers and pipelines of the verify pass.
pub(crate) struct Verify {
    pub(crate) k: Kernels,
    pub(crate) emb: Buffer,
    pub(crate) ng: Buffer,
    pub(crate) prm: Buffer,
    pub(crate) ntab: Buffer,
    pub(crate) dummy: Buffer,
    /// trellis projections (ops/dense.rs): x' of the rows [MMAX][2][8192] and the hyper up rows
    /// [MMAX][8192] (fp16)
    pub(crate) c8x: Buffer,
    pub(crate) c8y: Buffer,
    pub(crate) hx: Buffer,
    pub(crate) bi: Buffer,
    pub(crate) mixed: Buffer,
    pub(crate) inj: Buffer,
    /// hyper up input rows silu(dn / 4) and per-row stream 1/rms (kVQmvSplitHn)
    pub(crate) hact: Buffer,
    pub(crate) hinv: Buffer,
    // PLE
    pub(crate) knr: Buffer,
    pub(crate) kn: Buffer,
    pub(crate) qn: Buffer,
    pub(crate) val: Buffer,
    pub(crate) gv: Buffer,
    pub(crate) gvn: Buffer,
    pub(crate) ple_scr: Buffer,
    // DeltaNet
    pub(crate) qkvz: Buffer,
    pub(crate) ba: Buffer,
    pub(crate) hout: Buffer,
    /// per linear layer: [SCR] state slots, [SCR] conv slots (None for attention layers)
    pub(crate) st_scr: Vec<Option<(Buffer, Buffer)>>,
    // attention
    pub(crate) qg: Buffer,
    pub(crate) kv: Buffer,
    pub(crate) qk: Buffer,
    pub(crate) q: Buffer,
    pub(crate) og: Buffer,
    /// the parts of the attention sums (attention_keys_nax) per row
    pub(crate) part: Buffer,
    pub(crate) iq: Buffer,
    pub(crate) sc: Buffer,
    pub(crate) toks: Buffer,
    // MoE
    pub(crate) rl: Buffer,
    pub(crate) idx: Buffer,
    pub(crate) w: Buffer,
    pub(crate) xh: Buffer,
    pub(crate) h: Buffer,
    /// down-projection inputs of the grouped expert kernels (experts_down_input_verify)
    pub(crate) hs: Buffer,
    pub(crate) y: Buffer,
    pub(crate) sgu: Buffer,
    pub(crate) sh: Buffer,
    pub(crate) sg: Buffer,
    pub(crate) spgu: Buffer,
    pub(crate) spa: Buffer,
    pub(crate) spy: Buffer,
    // lm_head
    pub(crate) logits: Buffer,
    pub(crate) cand: Buffer,
    pub(crate) exact: Buffer,
    pub(crate) out: Buffer,
    pub(crate) mpr: usize,
    icbs: HashMap<VKey, crate::device::gpu::Icb>,
    /// merged passes (rows of several sequences, run/merged.rs)
    pub(crate) mlists: HashMap<merged::MKey, crate::device::gpu::Icb>,
    /// tree passes (run/tree.rs)
    pub(crate) tlists: HashMap<tree::TKey, crate::device::gpu::Icb>,
    /// pending merged pass per sequence (run/merged.rs)
    pub(crate) mpend: Vec<Option<merged::MPending>>,
    /// rows (r0, n) of each sequence in the last merged pass (its logits / bus rows stay until the next pass)
    pub(crate) mlast: Vec<Option<(usize, usize)>>,
    /// embedding rows read for merged passes and their MTP head pass (token -> fp16 row)
    pub(crate) memb: weights::EmbCache,
    /// a merged pass is being recorded (run/merged.rs): the multi-row kernels for up to MMAX rows
    /// (dense_fp16_matvec_rows_merged, routed experts per sequence)
    pub(crate) merged: std::cell::Cell<bool>,
    /// expert tiles (experts_tiles_verify): grouped picks, staged / column tiles, their counts, grouped input rows
    /// (gate/up, down; 32 rows of padding)
    pub(crate) xgp: Buffer,
    pub(crate) xst: Buffer,
    pub(crate) xct: Buffer,
    pub(crate) xcnt: Buffer,
    /// groups (first row, rows) of the merged pass being recorded (per-sequence routed-expert kernels)
    pub(crate) mgrp: std::cell::RefCell<Vec<(usize, usize)>>,
    /// merged-pass kernel instances built
    pub(crate) mq_built: bool,
    /// rows a verify pass may have (SMAX, or up to VMAX: [`Engine::set_verify_rows`]; max(SCR, rows - 1) scratch
    /// slots are allocated)
    rows: usize,
    /// target feature rows captured by verify passes (DFlash2: [`Engine::set_capture`]), fp16 [TMAX][5][H]
    pub(crate) feat: Option<Buffer>,
    /// the pending pass (between verify and commit)
    pub(crate) log: Option<Pending>,
    /// rows of the last verify pass (its bus rows stay valid until the next pass)
    pub(crate) last_rows: usize,
    pub(crate) last_key: Option<VKey>,
    /// tree verify buffers and the pending tree pass (run/tree.rs; None until [`Engine::enable_tree`])
    pub(crate) tree: Option<tree::Tree>,
}

#[derive(Clone, Debug)]
pub(crate) struct Pending {
    spec: cycle::SpecLog,
    par0: usize,
}

/// Where the bus rows of the last prefill / verify call live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BusSrc {
    None,
    Chunk(usize),
    Verify(usize),
}

pub(crate) type TA = Vec<(&'static str, TArg)>;
impl Engine {
    /// Allocates the verify buffers and compiles its kernels (idempotent).
    pub fn enable_verify(&mut self) -> Result<()> {
        if self.vf.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        let v = self.vocab_a;
        let nb = v.div_ceil(BLOCK);
        let mpr = nb * TOPK;
        let sp = ms::spec;
        let mut insts: Vec<ms::Instance> = Vec::new();
        let gemv = |l: &HLin, insts: &mut Vec<ms::Instance>| {
            if a1f16_fits(l.k, l.n) {
                for mb in A1_MBS {
                    insts.push(sp("dense_int8_matvec_rows_nax").instance(&t_a1q8_kn(l.k, l.n, 0, 0, mb)));
                }
                if a1f16_alu(1) {
                    insts.push(sp("dense_int8_matvec_rows").instance(&t_a1q8a_kn(l.k, l.n, 0, 0, 1)));
                }
            }
            insts.push(sp("draft_mtp_matvec").instance(&ms::t_gemv(l.n, l.k)));
            for m in 1..=SMAX {
                if let Some(t) = t_vgemv(l.n, l.k, m) {
                    insts.push(sp("dense_fp16_matvec_rows").instance(&t));
                }
            }
        };
        for l in &self.layers {
            if let Some(p) = &l.ple {
                gemv(&p.key, &mut insts);
                gemv(&p.val, &mut insts);
            }
            match &l.mixer {
                Mixer::Lin(w) => gemv(&w.ba, &mut insts),
                Mixer::Attn(w) => {
                    gemv(&w.kv, &mut insts);
                    gemv(&w.iqk, &mut insts);
                }
            }
            gemv(&l.moe.router, &mut insts);
        }
        insts.push(sp("draft_mtp_router_topk").instance(&[("E", i(EXPERTS as i64)), ("K", i(PER_TOKEN as i64))]));
        let rows = self.verify_rows.clamp(SMAX, VMAX);
        let scr = SCR.max(rows - 1);
        insts.push(sp("head_block_topk").instance(&[
            ("V", i(v as i64)),
            ("BLOCK", i(BLOCK as i64)),
            ("TOPK", i(TOPK as i64)),
        ]));
        insts.push(sp("draft_mtp_scatter").instance(&[("MPR", i(mpr as i64)), ("VP", i(v as i64))]));
        insts.push(sp("draft_mtp_argmax").instance(&[("V", i(v as i64)), ("VP", i(v as i64))]));
        insts.push(sp("head_penalty_topk").instance(&[
            ("V", i(v as i64)),
            ("BLOCK", i(BLOCK as i64)),
            ("TOPK", i(TOPK as i64)),
        ]));
        insts.push(sp("head_penalty_argmax").instance(&[("V", i(v as i64)), ("VP", i(v as i64))]));
        for nt in 1..=rows {
            insts.push(sp("deltanet_step_verify").instance(&t_vdelta(nt)));
        }
        if self.capture.is_some() {
            insts.push(sp("draft_dflash2_capture").instance(&t_capture()));
        }
        // MTP prefill rows through GEMMs (mtp_kv_rows)
        insts.push(sp("draft_mtp_rms").instance(&[
            ("AXIS", i(H as i64)),
            ("XS", i(H as i64)),
            ("YS", i(H as i64)),
            ("WR", i(1)),
        ]));
        insts.push(sp("draft_mtp_rms").instance(&[
            ("AXIS", i(HC as i64)),
            ("XS", i(HC as i64)),
            ("YS", i(HC as i64)),
            ("WR", i(1)),
        ]));
        insts.push(self.mtp_kv_prep(self.capacity));
        insts.push(sp("dense_add_streams").instance(&[("H", i(H as i64)), ("NS", i(NS as i64))]));
        let k = Kernels::build(&self.gpu, &insts)?;
        let g = &self.gpu;
        let f16b = |n: usize| g.buffer(n * 2);
        let cap = self.capacity;
        let cd = 2 * self.cfg.lin_nk * self.cfg.lin_dk + self.cfg.lin_nv * self.cfg.lin_dv;
        let mut st_scr = Vec::new();
        for li in 0..self.cfg.layers {
            st_scr.push(if self.cfg.linear[li] {
                let stb = self.cfg.lin_nv * self.cfg.lin_dv * self.cfg.lin_dk * 4;
                let cb = (self.cfg.conv_k - 1) * cd * 2;
                Some((g.buffer(scr * stb)?, g.buffer(scr * cb)?))
            } else {
                None
            });
        }
        let ntab: Vec<i32> = (0..=TMAX as i32).collect();
        let vf = Verify {
            emb: f16b(TMAX * H)?,
            ng: f16b(TMAX * H)?,
            prm: g.buffer(TMAX * PRM_STRIDE)?,
            ntab: g.buffer_from(&ntab)?,
            dummy: g.buffer(256)?,
            c8x: f16b(TMAX * 2 * HC)?,
            c8y: f16b(TMAX * HC)?,
            hx: f16b(TMAX * HC)?,
            hact: f16b(TMAX * HL)?,
            hinv: g.buffer(TMAX * 4 * 4)?,
            bi: f16b(TMAX * 8)?,
            mixed: f16b(TMAX * H)?,
            inj: f16b(TMAX * 8)?,
            knr: f16b(TMAX * HC)?,
            kn: f16b(TMAX * HC)?,
            qn: f16b(TMAX * HC)?,
            val: f16b(TMAX * H)?,
            gv: f16b(TMAX * HC)?,
            gvn: f16b(TMAX * HC)?,
            ple_scr: f16b(TMAX * PLE_STATE_ROWS * HC)?,
            qkvz: f16b(TMAX * QZ)?,
            ba: f16b(TMAX * 2 * NV)?,
            hout: f16b(TMAX * NV * DV)?,
            st_scr,
            qg: f16b(TMAX * QG_ROW)?,
            kv: f16b(TMAX * KV_ROW)?,
            qk: f16b(TMAX * QK_ROW)?,
            q: f16b(TMAX * Q_ROW)?,
            og: f16b(TMAX * Q_ROW)?,
            part: g.buffer(TMAX * ATTN_PART_BYTES)?,
            // (a score dispatch reads whole groups of rows)
            iq: f16b((TMAX + SCORE_ROWS) * IQ_ROW)?,
            sc: g.buffer(TMAX * (cap / RATIO) * 4)?,
            toks: g.buffer(TMAX * RATIO * (KG + 1) * 4)?,
            rl: f16b(TMAX * EXPERTS)?,
            idx: g.buffer(TMAX * PER_TOKEN * 4 * if self.idx_stride > 0 { self.cfg.layers } else { 1 })?,
            w: f16b(TMAX * PER_TOKEN)?,
            xh: f16b(TMAX * H)?,
            h: f16b(TMAX * PER_TOKEN * INTER)?,
            hs: f16b(TMAX * PER_TOKEN * INTER)?,
            y: f16b(TMAX * PER_TOKEN * H)?,
            sgu: f16b(TMAX * 2 * INTER)?,
            sh: f16b(TMAX * H)?,
            sg: f16b(TMAX * 8)?,
            spgu: f16b(TMAX * 2 * INTER)?,
            spa: f16b(TMAX * INTER)?,
            spy: f16b(TMAX * H)?,
            logits: f16b(TMAX * v)?,
            cand: g.buffer(TMAX * mpr * 4)?,
            exact: f16b(TMAX * mpr)?,
            out: g.buffer(TMAX * 2 * 4)?,
            mpr,
            k,
            icbs: HashMap::new(),
            mlists: HashMap::new(),
            tlists: HashMap::new(),
            mpend: Vec::new(),
            mlast: Vec::new(),
            memb: Default::default(),
            merged: std::cell::Cell::new(false),
            xgp: g.buffer(PER_TOKEN * TMAX * 4)?,
            xst: g.buffer(XTILES * 16)?,
            xct: g.buffer(XTILES * 16)?,
            xcnt: g.buffer(16)?,
            mgrp: Default::default(),
            mq_built: false,
            rows,
            feat: match self.capture {
                Some(_) => Some(f16b(TMAX * crate::qwen4::dflash2::FEAT)?),
                None => None,
            },
            log: None,
            last_rows: 0,
            last_key: None,
            tree: None,
        };
        self.vf = Some(vf);
        eprintln!(
            "verify pass: {} pipelines + buffers in {:.1} s",
            self.vf.as_ref().unwrap().k.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    // ------------------------------------------------------------------ encoding
    pub(crate) fn vd(
        &self,
        enc: &Recorder,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.vf.as_ref().unwrap().k.get(src, targs)?, args, grid, tg)
    }

    /// The row-count argument (one i32 = `s`) of a pass of `s` rows.
    pub(crate) fn vrows(&self, s: usize) -> Arg<'_> {
        Arg { buf: &self.vf.as_ref().unwrap().ntab, offset: 4 * s }
    }

    pub(crate) fn vprm(&self, r: usize) -> Arg<'_> {
        Arg { buf: &self.vf.as_ref().unwrap().prm, offset: r * PRM_STRIDE }
    }

    fn encode_verify(&self, enc: &Recorder, k: VKey) -> Result<()> {
        self.encode_rows(enc, k, &[(0, k.s, &self.pen)], &|p| self.vple(enc, p, k), &|li, m| match m {
            Mixer::Lin(w) => self.vlin(enc, li, w, k),
            Mixer::Attn(w) => self.vattn(enc, li, w, k),
        })
    }

    /// A pass of `k.s` rows with the stages that depend on the rows' sequences and paths given: the PLE, the mixer of
    /// a layer, the guards (`pens`, as [`Engine::vlm`]).
    pub(crate) fn encode_rows(
        &self,
        enc: &Recorder,
        k: VKey,
        pens: &[(usize, usize, &head::Penalty)],
        ple: &dyn Fn(&PleW) -> Result<()>,
        mixer: &dyn Fn(usize, &Mixer) -> Result<()>,
    ) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        for r in 0..s {
            self.d(
                enc,
                "hyper_embed",
                &[("H", i(H as i64)), ("NS", i(NS as i64))],
                &[at(&v.emb, r * H * 2), at(&v.hx, r * HC * 2)],
                [H, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                // (the first reader of the n-gram rows, which the pass's caller may still be reading)
                enc.cut();
                ple(p)?;
            }
            self.vhyper(enc, &l.attn_hc, s)?;
            if let Some(j) = self.capture_slot(li) {
                // the layer's attention input rows (DFlash2 target features), read beside the mixer's reads
                let dst = Arg { buf: v.feat.as_ref().unwrap(), offset: j * H * 2 };
                self.vd(
                    enc,
                    "draft_dflash2_capture",
                    &t_capture(),
                    &[Arg::from(&v.mixed), dst],
                    [H, s, 1],
                    [256, 1, 1],
                )?;
            }
            mixer(li, &l.mixer)?;
            self.vhyper(enc, &l.mlp_hc, s)?;
            // routed experts of GROUPED_MIN+ rows grouped by expert (experts_up_grouped_verify /
            // experts_down_input_verify / experts_down_grouped_verify: one decode per chunk of up to 8 rows that picked
            // an expert, inputs read from device memory, so the occupancy of the pairs kernels); consecutive tokens
            // share many experts (17.8 distinct of 32 pairs at 4 rows, 28.6 of 64 at 8 on an English answer). M5 Air,
            // 3.8bit, interleaved medians vs pairs: 3 rows 35.8 -> 34.1, 4 rows 42.7 -> 39.5, 6 rows 68.7 -> 58.6, 8
            // rows 87.8 -> 74.1 ms; 2 rows unchanged (experts_up_verify stays).
            let dedupe = (3..=SMAX).contains(&k.s);
            self.vmoe(enc, li, &l.moe, k, if dedupe { Some(true) } else { None })?;
        }
        self.vhyper(enc, &self.mixer, s)?;
        self.vlm(enc, pens, s)
    }

    // ------------------------------------------------------------------ verify / commit
    /// Speculative verify: consumes `ids` (1..=4 tokens, up to [`VMAX`] after [`Engine::set_verify_rows`]) at
    /// positions pos.. in one pass; returns the greedy token after each row. The engine position does not move until
    /// [`Engine::spec_commit`].
    pub fn spec_verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        self.enable_verify()?;
        let s = ids.len();
        let max = self.vf.as_ref().unwrap().rows;
        if s == 0 || s > max {
            return Err(Error(format!("verify of {s} rows (1..={max})")));
        }
        if self.vf.as_ref().unwrap().log.is_some() {
            return Err(Error("verify without commit".into()));
        }
        let pos0 = self.pos;
        if pos0 + s > self.mapped(self.slot) {
            return Err(Error(format!("context full ({} tokens)", self.mapped(self.slot))));
        }
        if let Some(&t) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(Error(format!("token {t} out of range")));
        }
        if self.ngram.ctx.is_empty() {
            self.ngram.ctx = vec![self.cfg.eos; self.cfg.ngram - 1];
        }
        let ctx0 = self.ngram.ctx.clone();
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: the GPU is idle between passes
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            v.memb.rows(ids, H, emb, |m, o| weights::read_embeddings(&self.st, m, H, o))?;
        }
        let mut sparse_from = s;
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: GPU idle
            let prm = unsafe { v.prm.as_mut_slice::<i32>() };
            for r in 0..s {
                let pos = pos0 + r;
                let t_ = pos + 1;
                let ng = t_ / RATIO;
                let n_attn = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
                let g = if t_.is_multiple_of(RATIO) { (t_ / RATIO) as i32 - 1 } else { -1 };
                let o = r * PRM_STRIDE / 4;
                prm[o..o + 8].copy_from_slice(&[pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0]);
                prm[o + PRM_DELTA] = self.rope.delta(pos);
                if ng > KG && sparse_from == s {
                    sparse_from = r;
                }
            }
        }
        let block = s > SMAX || s >= self.block_min;
        let grouped = s >= GROUPED_MIN;
        let key = VKey { slot: self.selected(), s, par: self.par, pmod: pos0 % RATIO, sparse_from, block, grouped };
        if !self.vf.as_ref().unwrap().icbs.contains_key(&key) {
            // a block verify pass (3+ rows, `Engine::set_block_min`) runs the merged passes' multi-row kernels
            // (run/merged.rs: the INT8 linears over up to MMAX rows per weight pass, per row bit-identical to a
            // decode step): beyond SMAX rows instead of SMAX-row chunks that read every weight twice, at 3-4 rows
            // because they scale better than the kMtpQmv / kVQmv* kernels (M5 Air, 3.8bit, interleaved medians:
            // 3 rows 38.8 -> 37.2 ms, 4 rows 51.6 -> 45.1 ms; 2 rows unchanged)
            if block {
                self.build_mqmv()?;
            }
            let rec = Recorder::default();
            let v = self.vf.as_ref().unwrap();
            v.merged.set(block);
            let r = self.encode_verify(&rec, key);
            self.vf.as_ref().unwrap().merged.set(false);
            r?;
            let icb = self.gpu.make_icb(&rec.finish())?;
            self.vf.as_mut().unwrap().icbs.insert(key, icb);
        }
        let v = self.vf.as_ref().unwrap();
        let (has_ple, ngram) = (self.has_ple(), &mut self.ngram);
        let r = self.gpu.run_icb(&v.icbs[&key], || {
            if has_ple {
                ngram_rows(&v.ng, ngram.embed_batch(ids)?);
            }
            Ok(())
        });
        self.or_lost(r)?;
        let v = self.vf.as_ref().unwrap();
        let out = v.out.to_vec::<i32>();
        let toks: Vec<u32> = (0..s).map(|r| out[2 * r + 1] as u32).collect();
        let v = self.vf.as_mut().unwrap();
        v.last_rows = s;
        v.last_key = Some(key);
        v.log = Some(Pending { spec: cycle::SpecLog::begin(pos0, &ctx0, 0, ids), par0: self.par });
        self.bus_src = BusSrc::Verify(s);
        self.bus_pos = pos0;
        Ok(toks)
    }

    /// Keeps the first `keep` tokens of the pending verify pass (1..=S).
    pub fn spec_commit(&mut self, ids: &[u32], keep: usize) -> Result<()> {
        let p = self.vf.as_mut().and_then(|v| v.log.take()).ok_or_else(|| Error("commit without verify".into()))?;
        if p.spec.ids != ids || keep == 0 || keep > ids.len() {
            return Err(Error(format!("commit: ids mismatch or keep {keep} out of 1..={}", p.spec.ids.len())));
        }
        let (off, ctx, _) = p.spec.commit(keep, self.cfg.ngram - 1, 4, 0);
        if self.idx_stride > 0 {
            // routing of the rows kept (the pass ran: its slots are final)
            let ix = self.vf.as_ref().unwrap().idx.to_vec::<i32>();
            crate::stats::experts(&ix, self.layers.len(), TMAX * self.idx_stride / 4, keep);
        }
        let par = p.par0 ^ (keep & 1);
        let s = ids.len();
        if keep >= 2 || keep < s {
            let v = self.vf.as_ref().unwrap();
            let mut copies: Vec<(Arg, Arg, usize)> = Vec::new();
            for (li, ls) in self.state.iter().enumerate() {
                if let (Some(st), Some(conv), Some((sscr, cscr))) = (&ls.st, &ls.conv, &v.st_scr[li]) {
                    // deltanet_step_verify wrote the last token's state in place and token t's to scratch slot t
                    if keep < s {
                        copies.push((at(sscr, (keep - 1) * st.len()), Arg::from(st), st.len()));
                    }
                    if keep >= 2 {
                        copies.push((at(cscr, (keep - 2) * conv[0].len()), Arg::from(&conv[par]), conv[0].len()));
                    }
                }
            }
            let j = keep.max(2) - 2;
            if keep >= 2 && self.layers.iter().any(|l| l.ple.is_some()) {
                let n = PLE_STATE_ROWS * HC * 2;
                copies.push((at(&v.ple_scr, j * n), Arg::from(&self.act.ple[par]), n));
            }
            // not waited for: the queue orders it before the next pass; CPU readers call settle()
            let p = self.gpu.copy_submit(&copies)?;
            self.settle()?;
            self.pending_copy.borrow_mut().push(p);
        }
        self.pos = off;
        self.par = par;
        self.ngram.ctx = ctx;
        Ok(())
    }

    /// Waits for an outstanding commit copy (before the CPU reads or writes state buffers).
    pub fn settle(&self) -> Result<()> {
        self.forest_commit_states()?;
        let ps: Vec<crate::device::gpu::Pending> = self.pending_copy.borrow_mut().drain(..).collect();
        for p in ps {
            p.wait()?;
        }
        Ok(())
    }

    /// Logits (vocabulary A, f32) of row `row` of the last verify pass, or of the last prefill row after a chunked
    /// prefill / decode step.
    pub fn spec_logits(&self, row: usize) -> Vec<f32> {
        match self.bus_src {
            BusSrc::Verify(_) => {
                let v = self.vf.as_ref().unwrap();
                let n = self.vocab_a;
                // SAFETY: GPU idle between passes
                let l = unsafe { v.logits.as_slice::<u16>() };
                l[row * n..(row + 1) * n].iter().map(|&h| crate::weights::npy::f16_to_f32(h)).collect()
            }
            _ => self.logits(),
        }
    }

    /// Prefill for speculative decoding (<= one chunk): chunked prefill for > 4 tokens, otherwise a verify pass kept
    /// whole. Keeps the pre-mixer bus of every row ([`SpecBase::bus`]). Returns the greedy token after the last id.
    pub fn spec_prefill(&mut self, ids: &[u32]) -> Result<u32> {
        let rows = self.pf.as_ref().map(|p| p.c.rows).unwrap_or(0);
        if ids.len() > SMAX && rows >= ids.len() {
            let pos0 = self.pos;
            let st = self.prefill(ids, &mut |_, _| {})?;
            self.bus_src = BusSrc::Chunk(ids.len());
            self.bus_pos = pos0;
            Ok(st.step.token)
        } else if ids.len() <= SMAX {
            // prompt rows: no drafts to penalize
            self.penalty_drafts(&[]);
            let t = self.spec_verify(ids)?;
            self.spec_commit(ids, ids.len())?;
            Ok(*t.last().unwrap())
        } else {
            Err(Error(format!("spec prefill of {} tokens (chunk {})", ids.len(), self.spec_chunk())))
        }
    }

    /// Rows per [`Engine::spec_prefill`] call.
    pub fn spec_chunk(&self) -> usize {
        self.pf.as_ref().map(|p| p.c.rows).unwrap_or(SMAX).max(SMAX)
    }

    /// Captured target features (DFlash2) of the last prefill / verify call's rows (None: capture off, or the last call
    /// was another kind of pass).
    pub fn spec_features(&self) -> Option<crate::qwen4::mtp::Features<'_>> {
        let (buf, rows) = match self.bus_src {
            BusSrc::Chunk(n) => (self.capture.as_ref()?.prefill.as_ref()?, n),
            BusSrc::Verify(n) => (self.vf.as_ref()?.feat.as_ref()?, n),
            BusSrc::None => return None,
        };
        Some(crate::qwen4::mtp::Features { buf, offset: 0, rows, pos0: self.bus_pos })
    }

    /// Copies `rows` rows of H (fp16, at `src`) into feature slot `j` of the prefill feature buffer.
    pub(crate) fn capture_rows(
        &self,
        enc: &crate::device::gpu::Encoder,
        src: Arg,
        j: usize,
        rows: usize,
    ) -> Result<()> {
        let (Some(c), Some(v)) = (self.capture.as_ref(), self.vf.as_ref()) else {
            return Err(Error("capture: verify pass not built".into()));
        };
        let dst = Arg {
            buf: c.prefill.as_ref().ok_or_else(|| Error("capture: no prefill buffer".into()))?,
            offset: j * H * 2,
        };
        enc.dispatch(v.k.get("draft_dflash2_capture", &t_capture())?, &[src, dst], [H, rows, 1], [256, 1, 1])
    }

    /// The feature slot (0..5) of layer `li` when its attention input is captured.
    pub(crate) fn capture_slot(&self, li: usize) -> Option<usize> {
        self.capture.as_ref()?.layers.iter().position(|&l| l == li)
    }

    /// Bus rows of the last prefill / verify call.
    pub fn spec_bus(&self) -> Option<BusView<'_>> {
        match self.bus_src {
            BusSrc::None => None,
            BusSrc::Chunk(n) => Some(BusView { buf: &self.pf.as_ref().unwrap().c.hx, offset: 0, rows: n }),
            BusSrc::Verify(n) => Some(BusView { buf: &self.vf.as_ref().unwrap().hx, offset: 0, rows: n }),
        }
    }
}

impl Verify {
    /// Forgets the pending passes of sequence `slot` (the selected one): a verify (`log`), a tree pass and its row of a
    /// merged pass. (A pass left without its commit by an error would otherwise refuse every later verify pass of the
    /// sequence: "verify without commit".)
    pub(crate) fn clear(&mut self, slot: usize) {
        self.log = None;
        self.last_rows = 0;
        if let Some(t) = self.tree.as_mut() {
            t.forget();
        }
        if let Some(p) = self.mpend.get_mut(slot) {
            *p = None;
        }
    }
}

impl Engine {
    /// `draft_mtp_kv_prep_prefill` for KV capacity `cap`
    fn mtp_kv_prep(&self, cap: usize) -> ms::Instance {
        ms::spec("draft_mtp_kv_prep_prefill").instance(&[
            ("NKV", i(NKV as i64)),
            ("HD", i(HD as i64)),
            ("RD", i(RD as i64)),
            ("CAP", i(cap as i64)),
            self.kq(),
            super::t_lp(),
        ])
    }

    /// Drops the recorded verify and merged passes (they bind the KV buffers); re-recorded on first use.
    pub(crate) fn forget_lists(&mut self) {
        if let Some(v) = self.vf.as_mut() {
            v.icbs.clear();
            v.mlists.clear();
            v.tlists.clear();
        }
    }

    /// The verify pass at KV capacity `cap` (context/seq.rs): the capacity's kernel, the score rows; the recorded
    /// passes are dropped.
    pub(crate) fn verify_set_capacity(&mut self, cap: usize) -> Result<()> {
        let mut insts = vec![self.mtp_kv_prep(cap)];
        if self.vf.as_ref().is_some_and(|v| v.tree.is_some()) {
            insts.push(ms::spec("attention_prep_tree").instance(&self.t_tprep(cap)));
        }
        let Some(v) = self.vf.as_mut() else { return Ok(()) };
        v.k.extend(&self.gpu, &insts)?;
        self.forget_lists();
        let v = self.vf.as_mut().unwrap();
        if let Some(n) = self.gpu.regrow(&v.sc, TMAX, cap / RATIO, 4, 0, crate::device::mlock::Prio::Hot)? {
            v.sc = n;
        }
        Ok(())
    }
}

/// draft_dflash2_capture template arguments (rows of H into a [rows][5][H] feature buffer)
pub(crate) fn t_capture() -> TA {
    vec![("H", i(H as i64)), ("STRIDE", i(crate::qwen4::dflash2::FEAT as i64))]
}

pub(crate) fn at(buf: &Buffer, offset: usize) -> Arg<'_> {
    Arg { buf, offset }
}

impl SpecBase for Engine {
    fn is_eos(&self, token: u32) -> bool {
        token == self.cfg.eos as u32 || token == 248046
    }
    fn chunk(&self) -> usize {
        self.spec_chunk()
    }
    fn prefill(&mut self, ids: &[u32], last: bool) -> Result<Option<u32>> {
        let t = self.spec_prefill(ids)?;
        Ok(last.then_some(t))
    }
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        // row m is conditioned on the drafts ids[1..=m] (generated tokens not yet emitted): presence penalty
        self.penalty_drafts(ids.get(1..).unwrap_or(&[]));
        self.spec_verify(ids)
    }
    fn commit(&mut self, ids: &[u32], keep: usize) -> Result<()> {
        self.spec_commit(ids, keep)
    }
    fn bus(&self) -> Option<BusView<'_>> {
        self.spec_bus()
    }
    fn features(&self) -> Option<crate::qwen4::mtp::Features<'_>> {
        self.spec_features()
    }
    fn mtp_kv_rows(
        &self,
        head: &crate::qwen4::mtp::MtpHead,
        cache: &mut crate::qwen4::mtp::MtpCache,
        emb: &dyn crate::qwen4::mtp::Embeddings,
        ids: &[u32],
    ) -> Result<bool> {
        self.mtp_kv_rows_gemm(head, cache, emb, ids)
    }
}

impl Engine {
    /// K/V rows of the MTP cache for the first `ids.len()` rows of the last prefill chunk through the prefill GEMMs
    /// (the chunk buffers are idle after the chunk; c.hx rows are overwritten with the MTP layer's bus, rows past
    /// ids.len() stay). Same op sequence as `MtpHead::step`'s K/V part, with GEMM instead of GEMV rounding.
    fn mtp_kv_rows_gemm(
        &self,
        head: &crate::qwen4::mtp::MtpHead,
        cache: &mut crate::qwen4::mtp::MtpCache,
        emb: &dyn crate::qwen4::mtp::Embeddings,
        ids: &[u32],
    ) -> Result<bool> {
        use crate::qwen4::run::chunk::{HyperArgs, FW as PFW, QW as PQW};
        let n = match self.bus_src {
            BusSrc::Chunk(n) => n,
            _ => return Ok(false),
        };
        let s = ids.len();
        let (Some(pf), Some(vf)) = (self.pf.as_ref(), self.vf.as_ref()) else { return Ok(false) };
        if s == 0 || s > n || cache.cap != self.capacity || cache.kv != self.kv {
            return Ok(false);
        }
        if cache.offset + s > cache.limit {
            return Err(Error("MTP cache full".into()));
        }
        let (c, pre) = (&pf.c, &pf.pre);
        // SAFETY: the GPU is idle (the chunk's command buffers were waited for)
        unsafe {
            emb.embed_rows(ids, &mut c.emb.as_mut_slice::<u16>()[..s * H])?;
            let p = c.prm.as_mut_slice::<i32>();
            p[0] = s as i32;
            p[32] = (NS * s) as i32;
            p[36] = cache.offset as i32;
        }
        let w = &head.w;
        let q = |l: &crate::qwen4::mtp::weights::QLin| PQW {
            w: [w.arg(l.w), w.arg(l.s), w.arg(l.c8.sg)],
            k: l.k,
            n: l.n,
            bits: 8,
            c8: l.c8.n0,
            one_x: l.c8.one_x,
        };
        let pa = |i: usize| Arg { buf: &c.prm, offset: 4 * i };
        let rms = |enc: &crate::device::gpu::Encoder, axis: usize, x: &Buffer, wo: usize, y: &Buffer| -> Result<()> {
            let tg = ms::rms_tg(axis);
            let t: TA = vec![("AXIS", i(axis as i64)), ("XS", i(axis as i64)), ("YS", i(axis as i64)), ("WR", i(1))];
            enc.dispatch(
                vf.k.get("draft_mtp_rms", &t)?,
                &[Arg::from(x), w.arg(wo), Arg::from(y)],
                [tg * s, 1, 1],
                [tg, 1, 1],
            )
        };
        let ah = &w.attn_hc;
        let hyper = HyperArgs {
            norm: w.arg(ah.norm),
            down: q(&ah.down),
            up: q(&ah.up),
            inject: ah.inject.map(|o| PFW { w: w.arg(o), k: HC, n: NS }),
        };
        self.gpu.run_concurrent(|enc| {
            rms(enc, H, &c.emb, w.pre_fc_norm_embedding, &c.y)?;
            rms(enc, HC, &c.hx, w.pre_fc_norm_hidden, &c.hn)?;
            enc.barrier();
            pre.linear_q8_rows(enc, s, pa(0), Arg::from(&c.y), q(&w.fc_embedding), Arg::from(&c.m))?;
            pre.linear_q8_rows(enc, NS * s, pa(32), Arg::from(&c.hn), q(&w.fc_hidden), Arg::from(&c.hx))?;
            enc.barrier();
            let ta: TA = vec![("H", i(H as i64)), ("NS", i(NS as i64))];
            enc.dispatch(
                vf.k.get("dense_add_streams", &ta)?,
                &[Arg::from(&c.m), Arg::from(&c.hx)],
                [H, NS * s, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            pre.hyper(enc, c, s, &hyper, Arg::from(&c.m))?;
            pre.linear_q8_rows(enc, s, pa(0), Arg::from(&c.m), q(&w.kv_proj), Arg::from(&c.kv))?;
            enc.barrier();
            let tk: TA = vec![
                ("NKV", i(NKV as i64)),
                ("HD", i(HD as i64)),
                ("RD", i(RD as i64)),
                ("CAP", i(self.capacity as i64)),
                self.kq(),
                super::t_lp(),
            ];
            let args =
                [Arg::from(&c.kv), w.arg(w.k_norm), pa(36), self.fc(0), cache.pt_arg(), cache.k_arg(), cache.v_arg()];
            enc.dispatch(vf.k.get("draft_mtp_kv_prep_prefill", &tk)?, &args, [NKV * 64, s, 1], [64, 1, 1])
        })?;
        cache.offset += s;
        Ok(true)
    }
}

/// The engine's lm_head and the vocabulary map as shared buffer handles: the MTP head uses them without a second copy.
pub struct SharedHead {
    arena: Buffer,
    lm8: QLin,
    lm_s1: QLin,
    lm_share: bool,
    vmap: Buffer,
    vocab_a: usize,
}

impl SharedHead {
    pub fn lm_head(&self) -> crate::qwen4::mtp::LmHead<'_> {
        let a = |o: usize| Arg { buf: &self.arena, offset: o };
        let tr = |l: &QLin| [a(l.w), a(l.s), a(l.c8.sg)];
        crate::qwen4::mtp::LmHead {
            s1: tr(&self.lm_s1),
            c8: tr(&self.lm8),
            rescore_bits: self.lm8.bits,
            s1_bits: self.lm_s1.bits,
            share: self.lm_share,
            vmap: Arg::from(&self.vmap),
            vocab_a: self.vocab_a,
        }
    }
}

/// Rows of the embedding table read from dense-remote.safetensors (an independent file handle; F16 or trellis rows,
/// [`weights::EmbedTable`]).
pub struct EmbTable {
    file: std::fs::File,
    table: weights::EmbedTable,
}

impl EmbTable {
    pub(crate) fn of(st: &weights::DenseFile) -> Result<EmbTable> {
        Ok(EmbTable { file: st.file.try_clone()?, table: weights::embed_table(st, H)? })
    }
}

impl crate::qwen4::mtp::Embeddings for EmbTable {
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        if out.len() < ids.len() * H {
            return Err(Error("embed_rows: output too small".into()));
        }
        weights::read_rows(&self.table, &self.file, ids, out)
    }
}

impl Engine {
    /// Shared handles of the lm_head buffers (see [`SharedHead`]).
    pub fn shared_head(&self) -> SharedHead {
        SharedHead {
            arena: self.arena.buf.clone(),
            lm8: self.lm8,
            lm_s1: self.lm_s1,
            lm_share: self.lm_share,
            vmap: self.act.vmap.clone(),
            vocab_a: self.vocab_a,
        }
    }

    /// The embedding table behind its own file handle.
    pub fn embedding_table(&self) -> Result<EmbTable> {
        EmbTable::of(&self.st)
    }
}

/// The n-gram rows `e` into the buffer `ng` of a pass as fp16.
pub(crate) fn ngram_rows(ng: &Buffer, e: Vec<f32>) {
    // SAFETY: no GPU work that reads the buffer is submitted (Gpu::run_icb hands over its readers afterwards, and the
    // pending commit command buffers do not touch it); the only view
    let dst = unsafe { ng.as_mut_slice::<u16>() };
    for (d, x) in dst.iter_mut().zip(e) {
        *d = f32_to_f16(x);
    }
}
