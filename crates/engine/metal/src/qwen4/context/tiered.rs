//! Tiered KV decode (v0.3 long context): the selected sequence's attention K / V rows live in pages of `p` tokens
//! that are either resident in its KV region (a slot pool: page -> slot, row = slot * p + t % p) or not (on the SSD,
//! context/longseq.rs). One ordinary command buffer per token, no GPU -> CPU hand-off ("relaxed" mode):
use crate::qwen4::run::*;

/// Attention layers; i32 entries per layer of the selection buffer (selected tokens + tail).
pub use micrinf_engine_common::model::ATTN_LAYERS;
pub const TOKS_STRIDE: usize = RATIO * (KG + 1);

/// - `attention_indexer_scores_nax`, as on the normal path, scores every complete group (the group keys stay in RAM,
///   all of them) per attention layer (`raw`, read after the step to find the pages the exact selection wanted);
///   `attention_indexer_resident_mask` copies the scores for `attention_indexer_select` with -inf for the groups whose
///   page is not resident: the top-512 is taken among resident ones;
/// - `attention_page_map` maps the selected positions (and the tail of the incomplete group) to slot rows;
/// - `attention_keys_nax` (SPARSE) reads them; `attention_prep` (WR) writes the new token's K / V at slot row prm[5].
///
/// With every page resident and the identity table (slot = page) the step computes exactly what [`Engine::step`]
/// computes (logits bit for bit), so a simulated residency on an in-RAM context measures what the
/// relaxed mode costs in quality (the long-context eval, outside the repo). The page table is owned by the caller (context/longseq.rs or
/// a simulation) and written between steps ([`Engine::tier_ptab`]).
///
/// GPU state of a tiered sequence.
pub struct TierGpu {
    /// tokens per page
    pub p: usize,
    /// logical capacity (tokens): the page table, the group keys and the scores cover it
    pub lcap: usize,
    /// [ATTN_LAYERS][lcap / p] i32: page -> slot, or -1 (not resident)
    ptab: Buffer,
    /// [ATTN_LAYERS][lcap / 4] f32: raw indexer scores of the last step
    raw: Buffer,
    /// [lcap / 4] f32: masked scores (attention_indexer_select input, shared by the layers)
    sc: Buffer,
    /// [ATTN_LAYERS][TOKS_STRIDE] i32: the logical selection (+ tail) of the last step
    toks: Buffer,
    /// [TOKS_STRIDE] i32: the same as slot rows (attention_keys_nax input)
    ptoks: Buffer,
    /// own pooled group keys per attention layer ([lcap / 4][128] fp16), when the logical context exceeds the
    /// region (None: the region's group keys)
    kg: Option<Vec<Buffer>>,
    /// the identity KV page table over `lcap` (paged KV, context/seq.rs): what the kernels bind for the contiguous
    /// buffers of the tier (own group keys, the prefill window) and for the logical selection of
    /// attention_indexer_select
    ident: Buffer,
}

impl TierGpu {
    pub fn pages(&self) -> usize {
        self.lcap.div_ceil(self.p)
    }
}

fn t_attn_prep_wr(cap: usize, kv: KvCache) -> TArgs {
    let mut t = t_attn_prep(cap, kv);
    t.last_mut().unwrap().1 = b(true);
    t
}

impl Engine {
    /// Tiered decode for the selected sequence: pages of `p` tokens (a power of two), logical capacity `lcap` tokens;
    /// `own_kg`: the group keys of the logical context in their own buffers (needed when `lcap` exceeds the region).
    /// The page table starts all -1 (nothing resident); the caller fills it ([`Engine::tier_ptab`]).
    pub fn enable_tier(&mut self, p: usize, lcap: usize, own_kg: bool) -> Result<()> {
        if !p.is_power_of_two() || p < 4 {
            return Err(Error(format!("tier page {p}: a power of two >= 4")));
        }
        self.settle()?;
        // (paged KV: the slot rows are the sequence's rows through its page table, which must be the identity,
        // as with a single sequence; the host side addresses slots directly)
        let lp = crate::qwen4::context::page_log();
        if self.kvp.tabs[self.slot].iter().enumerate().any(|(l, &p)| p as usize != l) {
            return Err(Error(
                "tier: the sequence's KV pages are not in order (needs a single-sequence engine)".into(),
            ));
        }
        let lcap = lcap.div_ceil(BLOCK) * BLOCK;
        let want: Vec<(&'static str, TArgs)> = vec![
            ("attention_prep", t_attn_prep_wr(self.capacity, self.kv)),
            ("attention_indexer_scores_nax", t_idx_scores(lcap, 8, false)),
            ("attention_indexer_resident_mask", vec![("P", i(p as i64))]),
            ("attention_indexer_select", t_idx_sel(false)),
            ("attention_page_map", vec![("P", i(p as i64)), ("SR", i(p as i64))]),
        ];
        let missing: Vec<(&'static str, TArgs)> =
            want.into_iter().filter(|(src, t)| !self.pidx.contains_key(&pkey(src, t))).collect();
        if !missing.is_empty() {
            let insts: Vec<Instance> = missing.iter().map(|(src, t)| spec(src).instance(t, &[])).collect();
            for ((src, t), pl) in missing.iter().zip(specs::build(&self.gpu, &insts)?) {
                self.pidx.insert(pkey(src, t), self.pipes.len());
                self.pipes.push(pl);
            }
        }
        let g = &self.gpu;
        let pages = lcap.div_ceil(p);
        let ptab = g.buffer(ATTN_LAYERS * pages * 4)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        unsafe { ptab.as_mut_slice::<i32>() }.fill(-1);
        let kg = if own_kg {
            let mut v = Vec::with_capacity(ATTN_LAYERS);
            for _ in 0..ATTN_LAYERS {
                v.push(g.buffer_prio(lcap / RATIO * ID_BYTES, crate::device::mlock::Prio::State)?);
            }
            Some(v)
        } else {
            None
        };
        let t = TierGpu {
            p,
            lcap,
            ptab,
            raw: g.buffer(ATTN_LAYERS * lcap / RATIO * 4)?,
            sc: g.buffer(lcap / RATIO * 4)?,
            toks: g.buffer(ATTN_LAYERS * TOKS_STRIDE * 4)?,
            ptoks: g.buffer(TOKS_STRIDE * 4)?,
            kg,
            ident: g.buffer_from(&(0..lcap.div_ceil(1 << lp).max(1) as i32).collect::<Vec<i32>>())?,
        };
        self.drop_tier_lists();
        self.tier = Some(t);
        Ok(())
    }

    /// Back to the normal decode path (the tier's buffers are freed).
    pub fn disable_tier(&mut self) {
        let _ = self.settle();
        self.drop_tier_lists();
        self.tier = None;
    }

    pub fn tier(&self) -> Option<&TierGpu> {
        self.tier.as_ref()
    }

    fn drop_tier_lists(&mut self) {
        self.icbs.retain(|v, _| !v.tier);
    }

    /// The page table ([attention layer][page] -> slot or -1), written by the caller between steps.
    ///
    /// # Safety
    /// The GPU must be idle (between steps).
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn tier_ptab(&self) -> &mut [i32] {
        // SAFETY: the GPU is idle (this function's contract); the caller holds no other view of the table
        unsafe { self.tier.as_ref().expect("tier on").ptab.as_mut_slice::<i32>() }
    }

    /// The identity page table over the tier's logical capacity.
    pub fn tier_ident(&self) -> Option<&Buffer> {
        self.tier.as_ref().map(|t| &t.ident)
    }

    /// The own group keys of attention layer `l` (when enabled with `own_kg`).
    pub fn tier_kg(&self, l: usize) -> Option<&Buffer> {
        self.tier.as_ref().and_then(|t| t.kg.as_ref()).map(|k| &k[l])
    }

    /// After a tiered step: attention layer `l`'s selected positions (+ the tail of the incomplete group) and the raw
    /// indexer scores of all complete groups.
    pub fn tier_layer(&self, l: usize) -> (&[i32], &[f32]) {
        let t = self.tier.as_ref().expect("tier on");
        let t_ = self.pos; // tokens after the step
        let ng = t_ / RATIO;
        let nsel = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
        // SAFETY: GPU idle between steps; shared views only (callers hold the slices of several layers at once:
        // `as_mut_slice` here made a new `&mut` over the whole buffer while earlier results were alive)
        let toks = unsafe { t.toks.as_slice::<i32>() };
        // SAFETY: as above
        let raw = unsafe { t.raw.as_slice::<f32>() };
        let c4 = t.lcap / RATIO;
        (&toks[l * TOKS_STRIDE..l * TOKS_STRIDE + nsel], &raw[l * c4..l * c4 + ng])
    }

    /// As [`Engine::step`] through the tiered variant: the new token's K / V go to slot row `write_row` of the region
    /// (its page must be mapped in every layer's table); `overlap` runs on the CPU while the GPU computes. Steps whose
    /// context is still dense (<= 2051 tokens) are refused.
    pub fn step_tiered(&mut self, token: u32, write_row: usize, overlap: &mut dyn FnMut()) -> Result<Step> {
        let t0 = Instant::now();
        if self.tier.is_none() {
            return Err(Error("step_tiered: tier off".into()));
        }
        let v = self.prep_step_v(token, true)?;
        if self.has_ple() {
            ngram_row(&mut self.ngram, token, &self.act.emb)?;
        }
        if !v.tier {
            return Err(Error("step_tiered: the context is not sparse yet".into()));
        }
        if write_row >= self.mapped(self.slot) {
            return Err(Error(format!("step_tiered: row {write_row} outside the region")));
        }
        // SAFETY: GPU idle between steps (every step is waited for; the pending commit copy does not touch prm); prm
        // slot 5 is the write row of attention_prep (WR)
        unsafe { self.act.prm.as_mut_slice::<i32>()[5] = write_row as i32 };
        let icb = &self.icbs[&v];
        let pending = self.gpu.submit_concurrent(|enc| {
            enc.execute_icb(icb);
            Ok(())
        })?;
        overlap();
        let tm = pending.wait()?;
        self.pos += 1;
        self.par ^= 1;
        let out = self.act.out.to_vec::<i32>();
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: tm.seconds, wall_s: t0.elapsed().as_secs_f64() })
    }

    pub(crate) fn enc_attn_tier(&self, enc: &Recorder, s: &LayerState, w: &AttnW, v: Variant, ai: usize) -> Result<()> {
        let a = &self.act;
        let t = self.tier.as_ref().expect("tier on");
        let cap = self.capacity;
        let c4 = t.lcap / RATIO;
        let toks = Arg { buf: &t.toks, offset: ai * TOKS_STRIDE * 4 };
        self.qmv(enc, &w.q, &a.mixed, Arg::from(&a.qg))?;
        self.hl(enc, &w.kv, &a.mixed, &a.kv)?;
        self.hl(enc, &w.iqk, &a.mixed, &a.qk)?;
        enc.barrier();
        let [kc, vc, ik, kg_region, pt] = self.kv_args(s);
        let ident = Arg::from(&t.ident);
        // own group keys: contiguous (identity table); the region's: through the sequence's table
        let (kg, ptg) = match &t.kg {
            Some(k) => (Arg::from(&k[ai]), ident),
            None => (kg_region, pt),
        };
        let args = [
            Arg::from(&a.qg),
            Arg::from(&a.kv),
            Arg::from(&a.qk),
            self.wa(w.qn),
            self.wa(w.kn),
            Arg::from(&a.prm),
            self.fc(0),
            pt,
            Arg::from(&a.q),
            kc,
            vc,
            ik,
        ];
        self.d(enc, "attention_prep", &t_attn_prep_wr(cap, self.kv), &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
        let args = [Arg::from(&a.qk), self.wa(w.iqn), Arg::from(&a.prm), self.fc(0), Arg::from(&a.iq)];
        self.d(
            enc,
            "attention_indexer_query",
            &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
            &args,
            [4 * 32, 1, 1],
            [32, 1, 1],
        )?;
        enc.barrier();
        if v.group_done {
            let args = [ik, self.wa(w.ikn), Arg::from(&a.prm), self.fc(4), ptg, kg];
            self.d(enc, "attention_indexer_group_key", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
            enc.barrier();
        }
        let pages = t.pages();
        let raw = Arg { buf: &t.raw, offset: ai * c4 * 4 };
        self.idx_scores(enc, t.lcap, 1, Arg::from(&a.iq), [kg, ptg], None, (Arg::from(&a.prm), 8), raw)?;
        enc.barrier();
        let args = [raw, Arg::from(&a.prm), Arg { buf: &t.ptab, offset: ai * pages * 4 }, Arg::from(&t.sc)];
        self.d(enc, "attention_indexer_resident_mask", &[("P", i(t.p as i64))], &args, [c4, 1, 1], [256, 1, 1])?;
        enc.barrier();
        self.d(
            enc,
            "attention_indexer_select",
            &t_idx_sel(false),
            // (the identity table: logical positions, for attention_page_map)
            &[Arg::from(&t.sc), Arg::from(&a.prm), ident, toks],
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        enc.barrier();
        let args = [toks, Arg { buf: &t.ptab, offset: ai * pages * 4 }, Arg::from(&a.prm), Arg::from(&t.ptoks)];
        let tp = [("P", i(t.p as i64)), ("SR", i(t.p as i64))];
        self.d(enc, "attention_page_map", &tp, &args, [TOKS_STRIDE.div_ceil(256) * 256, 1, 1], [256, 1, 1])?;
        enc.barrier();
        let row = AttnRow {
            q: Arg::from(&a.q),
            kv: [kc, vc],
            pt,
            sparse: true,
            toks: Arg::from(&t.ptoks),
            prm: Arg::from(&a.prm),
            qg: Arg::from(&a.qg),
            part: Arg::from(&a.part),
            og: Arg::from(&a.og),
        };
        self.attn_rows(enc, &[row])?;
        self.qmv_inject(enc, &w.o, Arg::from(&a.og))?;
        enc.barrier();
        Ok(())
    }
}
