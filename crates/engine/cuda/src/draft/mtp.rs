// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The MTP draft head on CUDA (micrinf-engine's mtp/head.rs): one decoder layer with its own dense KV cache over the
//! base model's pre-mixer residual bus.
//!
//! ```text
//! e    = fc_embedding(rms(embed(next id), pre_fc_norm_embedding))                       [2048]
//! h    = fc_hidden(rms(bus, pre_fc_norm_hidden)) per 2048 stream + e                     [4 x 2048] (one RMS over 8192)
//! h    = h + attn(attn_hyper(h)) * inj        full attention over the MTP cache (row t = base position t)
//! h    = h + moe(mlp_hyper(h)) * inj2         256 experts, top 8, + shared expert: the one-layer expert store in
//!                                              mtp/experts/ (any record format, fmt2 included) run by the
//!                                              routed-expert kernels
//! bus' = h;  draft = argmax lm_head(mixer(h)) (the base two-stage lm_head with the presence penalty)
//! ```
//! A step of n rows appends the K/V of every row (cache rows offset .. offset + n) and runs the attention, MoE and
//! lm_head for the last row only (its output bus row feeds chained drafts). Each step is one CUDA graph per
//! (rows, input bus). Prompt rows go through cuBLAS GEMMs (K/V only, [`Engine::mtp_prefill_rows`]); the last row of a
//! chunk (whose next token is not known yet) stays pending until it is.
use crate::run::*;

/// Where the input bus rows of an MTP step come from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Src {
    /// the base pass's bus rows (act.hx row 0 ..)
    Base,
    /// the base pass's bus rows from row `r` (a sequence's rows of a merged pass, run/merged.rs)
    Row(usize),
    /// row `r` of the head's previous step output
    Out(usize),
    /// the pending prompt row
    Pend,
}

struct MtpW {
    fc_e: QLin,
    fc_h: QLin,
    pre_e: u64,
    pre_h: u64,
    attn_hc: HyperW,
    mlp_hc: HyperW,
    mixer: HyperW,
    q: QLin,
    kv: QLin,
    o: QLin,
    qn: u64,
    kn: u64,
    router: HLin,
    sgu: QLin,
    sdown: QLin,
    experts: MtpExperts,
}

/// The head's routed experts.
enum MtpExperts {
    /// a one-layer expert store (mtp/experts/: store.json, index.npy, experts.bin), resident
    Store(LayerExperts),
}

pub struct Mtp {
    _arena: DevBuf,
    _router_buf: DevBuf,
    w: MtpW,
    pub(crate) kc: DevBuf,
    pub(crate) vc: DevBuf,
    /// cache rows filled (= base positions with an MTP row)
    pub offset: usize,
    /// the bus of base position `offset` waits for its next token (prompt rows)
    pub pending: bool,
    /// per step row r: prm i32 x 8 at 32 r; embedding rows fp16 [H] at 256
    inp: DevBuf,
    inp_h: HostBuf,
    en: DevBuf,
    e: DevBuf,
    hb: DevBuf,
    bus: DevBuf,
    pub(crate) pend: DevBuf,
    ye: DevBuf,
    graphs: HashMap<(usize, Src), Graph>,
    /// rows of the last step (its last row's output bus is row rows - 1)
    pub last_rows: usize,
    /// draft vocabulary: the first `vocab` rows of vocabulary A (MICRINF_MTP_VOCAB; default all)
    pub vocab: usize,
}

/// Byte offset in `Mtp::inp` of the head's cache table `[kc, vc, 0, 0]` (after the RM rows' parameters): the
/// captured steps read the cache pointers from it, so they serve every sequence (context/seq.rs).
const MTP_TAB: usize = 128;

/// Loading plan of mtp/mtp-int8.safetensors (read with the dense weights).
pub struct MtpLoad {
    arena: DevBuf,
    map: HashMap<String, (usize, Vec<usize>)>,
    /// trellis-coded tensors (fmt2_c8): decoded to FP16 into the arena after the reads (fill_c8)
    c8: Vec<(String, String, usize, crate::weights::c8::Coded)>,
    path: std::path::PathBuf,
    /// the 3INST table serving both expert stores when it differs from the main store's (store::merge_inst3)
    pub inst3: Option<crate::weights::store::Inst3>,
    /// the routed experts as a store (mtp/experts/ next to the file)
    store: LayerExperts,
}

impl MtpLoad {
    /// `main`: the record formats of the main expert store (one 3INST table must serve both stores).
    pub fn plan(plan: &mut crate::weights::store::Plan, path: &std::path::Path, main: &[i32]) -> Result<MtpLoad> {
        let st = SafeTensors::open(path)?;
        crate::run::reject_affine_int8(&st, path)?;
        let f = plan.open(path)?;
        let c8t = crate::weights::c8::Table::of(&st)?;
        // coded tensors: one FP16 "<base>.weight" entry each (their coded parts are not loaded)
        let mut names: Vec<String> = st
            .tensors
            .keys()
            .filter(|n| n.as_str() != "__metadata__" && !c8t.is_part(n))
            .cloned()
            .chain(c8t.dense_bases().into_iter().map(|b| format!("{b}.weight")))
            .collect();
        names.sort();
        // fused pairs contiguous: k | v, shared gate | up
        let pairs = [
            ("layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj"),
            ("layers.0.mlp.shared_expert.gate_proj", "layers.0.mlp.shared_expert.up_proj"),
        ];
        let mut groups: Vec<Vec<String>> = Vec::new();
        let mut used = std::collections::HashSet::new();
        for (a, b) in pairs {
            let mut g = Vec::new();
            let coded = c8t.is_c8(a) && c8t.is_c8(b);
            for suf in ["weight"].into_iter().filter(|s| !coded || *s == "weight") {
                g.push(format!("{a}.{suf}"));
                g.push(format!("{b}.{suf}"));
            }
            used.extend(g.iter().cloned());
            groups.push(g);
        }
        for n in names {
            if !used.contains(&n) {
                groups.push(vec![n]);
            }
        }
        let mut map = HashMap::new();
        let mut off = 0usize;
        let mut jobs = Vec::new();
        let mut c8 = Vec::new();
        for g in &groups {
            off = off.div_ceil(256) * 256;
            for n in g {
                if let Some((tag, c)) = n.strip_suffix(".weight").and_then(|b| c8t.dense(b)) {
                    let base = n.strip_suffix(".weight").unwrap();
                    let (r, k) = crate::weights::c8::dense_shape(&st, &c8t, base)?;
                    map.insert(n.clone(), (off, vec![r, k, 2]));
                    c8.push((base.to_string(), tag, off, c));
                    off += r * k * 2;
                    continue;
                }
                let t = st.info(n)?;
                let len = (t.end - t.begin) as usize;
                map.insert(n.clone(), (off, t.shape.clone()));
                jobs.push((t.begin, off, len));
                off += len;
            }
        }
        let arena = DevBuf::new(off.div_ceil(256) * 256)?;
        for (fo, ao, len) in jobs {
            plan.add_dev(f, fo, arena.at(ao), len);
        }
        // the routed experts as a one-layer store (the quantized head): read with the dense weights, resident
        let sd = path.parent().map(|d| d.join("experts")).filter(|d| d.join("store.json").exists());
        let mut inst3 = None;
        let store = match sd {
            Some(sd) => {
                crate::weights::store::check_store(&sd)?;
                let index = crate::weights::store::read_index(&sd.join("index.npy"))?;
                // one 3INST table for both stores (the kernels' c_inst3): every part of either store's records must
                // decode as under its own table (merged; the engine installs it when it differs from the main one)
                let (own, cur) = (crate::weights::store::Inst3::of_store(&sd)?, crate::weights::store::inst3());
                let fmts: Vec<i32> = index.iter().map(|e| e.format).collect();
                let m = crate::weights::store::merge_inst3(&cur, main, &own, &fmts).ok_or_else(|| {
                    Error(format!(
                        "{}: its 3INST table and the main expert store's cannot be served by one table",
                        sd.display()
                    ))
                })?;
                if m != cur {
                    inst3 = Some(m);
                }
                let ep = sd.join("experts.bin");
                let file = std::fs::File::open(&ep).map_err(|e| Error(format!("{}: {e}", ep.display())))?;
                let fi = plan.open(&ep)?;
                crate::weights::store::plan_layer(&index, &file, plan, fi, 0, EXPERTS)?
            }
            None => {
                return Err(Error(format!(
                    "{}: no routed-expert store (mtp/experts/store.json): this model edition is no longer supported",
                    path.display()
                )))
            }
        };
        Ok(MtpLoad { arena, map, store, c8, path: path.to_path_buf(), inst3 })
    }

    /// Decodes the trellis-coded tensors into the arena (after the plan's reads).
    pub fn fill_c8(&self) -> Result<()> {
        if self.c8.is_empty() {
            return Ok(());
        }
        let st = SafeTensors::open(&self.path)?;
        for (base, tag, off, c) in &self.c8 {
            let (_, _, v) = crate::weights::c8::decode_f16(&st, base, tag, *c)?;
            crate::device::cuda::copy_h2d(self.arena.at(*off), crate::util::as_bytes(&v))?;
        }
        eprintln!("MTP: {} trellis-coded tensors decoded to fp16", self.c8.len());
        Ok(())
    }
}

impl Mtp {
    /// The head over the loaded weights; cache of `cap` rows in the base KV format.
    pub fn new(l: MtpLoad, cap: usize, kv: KvCache, vocab_a: usize) -> Result<Mtp> {
        let arena = l.arena;
        let map = l.map;
        let store = l.store;
        let q = |p: &str| ql(&arena, &map, p);
        let q2 = |a: &str, b: &str| -> Result<QLin> {
            let x = q(a)?;
            let y = q(b)?;
            if x.f16 != y.f16 || x.tn != y.tn {
                return Err(Error(format!("MTP {a} and {b}: one trellis-coded, one INT8")));
            }
            Ok(QLin { n: x.n + y.n, ..x })
        };
        let off = |n: &str| -> Result<u64> {
            map.get(n).map(|e| arena.at(e.0)).ok_or_else(|| Error(format!("MTP weight {n} missing")))
        };
        let hyper = |p: &str, comb: bool| -> Result<HyperW> {
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down: q(&format!("{p}input_mix_weight_down"))?,
                up: q(&format!("{p}input_mix_weight_up"))?,
                inject: if comb {
                    Some(HLin { w: off(&format!("{p}block_inject_weight.weight"))?, n: 4, k: HC })
                } else {
                    None
                },
            })
        };
        let p = "layers.0.";
        let rb = DevBuf::zeroed(ROUTER_ROWS * H * 2)?;
        crate::device::cuda::copy_d2d(rb.ptr, off(&format!("{p}mlp.gate.weight"))?, EXPERTS * H * 2)?;
        crate::device::cuda::copy_d2d(
            rb.at(EXPERTS * H * 2),
            off(&format!("{p}mlp.shared_expert_gate.weight"))?,
            H * 2,
        )?;
        let w = MtpW {
            fc_e: q("fc_embedding")?,
            fc_h: q("fc_hidden")?,
            pre_e: off("pre_fc_norm_embedding.weight")?,
            pre_h: off("pre_fc_norm_hidden.weight")?,
            attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
            mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
            mixer: hyper("hyper_connection_mixer.", false)?,
            q: q(&format!("{p}self_attn.q_proj"))?,
            kv: q2(&format!("{p}self_attn.k_proj"), &format!("{p}self_attn.v_proj"))?,
            o: q(&format!("{p}self_attn.o_proj"))?,
            qn: off(&format!("{p}self_attn.q_norm.weight"))?,
            kn: off(&format!("{p}self_attn.k_norm.weight"))?,
            router: HLin { w: rb.ptr, n: EXPERTS + 1, k: H },
            sgu: q2(&format!("{p}mlp.shared_expert.gate_proj"), &format!("{p}mlp.shared_expert.up_proj"))?,
            sdown: q(&format!("{p}mlp.shared_expert.down_proj"))?,
            experts: MtpExperts::Store(store),
        };
        if w.kv.n != KV_DIM || w.q.n != QG_DIM {
            return Err(Error("unexpected MTP weight shapes".into()));
        }
        let f16b = |n: usize| DevBuf::zeroed(n * 2);
        let n = 2 * cap * kv.row_bytes();
        Ok(Mtp {
            kc: DevBuf::zeroed(n)?,
            vc: DevBuf::zeroed(n)?,
            offset: 0,
            pending: false,
            inp: DevBuf::zeroed(256 + RM * H * 2)?,
            inp_h: HostBuf::new(256 + RM * H * 2)?,
            en: f16b(RM * H)?,
            e: f16b(RM * H)?,
            hb: f16b(RM * HC)?,
            bus: f16b(RM * HC)?,
            pend: f16b(HC)?,
            ye: f16b(PER_TOKEN * H)?,
            graphs: HashMap::new(),
            last_rows: 0,
            vocab: std::env::var("MICRINF_MTP_VOCAB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| (v.div_ceil(32) * 32).clamp(2048, vocab_a))
                .unwrap_or(vocab_a),
            _arena: arena,
            _router_buf: rb,
            w,
        })
    }

    /// INT8 projections with FP16 copies for the prompt GEMMs.
    pub(crate) fn gemm_lins(&self) -> Vec<QLin> {
        vec![self.w.fc_e, self.w.fc_h, self.w.attn_hc.down, self.w.attn_hc.up, self.w.kv]
    }

    pub fn bytes(&self) -> usize {
        let ex = match &self.w.experts {
            MtpExperts::Store(e) => e.buf.len,
        };
        self._arena.len + self.kc.len * 2 + ex
    }
}

impl Engine {
    fn mtp_src(&self, m: &Mtp, src: Src) -> u64 {
        match src {
            Src::Base => self.act.hx.ptr,
            Src::Row(r) => self.act.hx.at(r * HC * 2),
            Src::Out(r) => m.bus.at(r * HC * 2),
            Src::Pend => m.pend.ptr,
        }
    }

    /// Encodes an MTP step of `n` rows (inputs in m.inp, bus rows at `bin`).
    fn mtp_encode(&self, m: &Mtp, n: usize, bin: u64) -> Result<()> {
        let a = &self.act;
        let w = &m.w;
        let last = n - 1;
        let lbus = m.bus.at(last * HC * 2);
        self.rms(m.inp.at(256), w.pre_e, m.en.ptr, n, H, 1)?;
        self.rms(bin, w.pre_h, m.hb.ptr, n, HC, 1)?;
        self.qmv(
            "plain",
            &w.fc_e,
            QmvP { x: m.en.ptr, y: m.e.ptr, xrs: H as i32, yrs: H as i32, ..Default::default() },
            n,
        )?;
        for t in 0..n {
            // 4 stream rows of token t: fc_hidden + e
            let p = QmvP {
                x: m.hb.at(t * HC * 2),
                hx: m.e.at(t * H * 2),
                y: m.bus.at(t * HC * 2),
                xrs: H as i32,
                yrs: H as i32,
                ers: 0,
                ..Default::default()
            };
            self.qmv("adde", &w.fc_h, p, 4)?;
        }
        // attention: K/V of every row, the query of the last
        self.hyper(&w.attn_hc, m.bus.ptr, n)?;
        self.qmv(
            "plain",
            &w.kv,
            QmvP { x: a.mixed.ptr, y: a.kv.ptr, xrs: H as i32, yrs: KV_DIM as i32, ..Default::default() },
            n,
        )?;
        self.qmv("plain", &w.q, QmvP { x: a.mixed.at(last * H * 2), y: a.qg.ptr, ..Default::default() }, 1)?;
        let cap = self.kv_cap;
        let rb = self.cfg.rope_theta.log2();
        let q8 = self.kv.kq() != 0;
        let tab = if table_kv() { m.inp.at(MTP_TAB) } else { 0 };
        for r in 0..n {
            let p = AttnPrepP {
                qg: a.qg.ptr,
                kv: a.kv.at(r * KV_DIM * 2),
                qk: 0,
                qn: w.qn,
                kn: w.kn,
                prm: m.inp.at(r * 32),
                q: a.q.ptr,
                kc: m.kc.ptr,
                vc: m.vc.ptr,
                ik: 0,
                rb,
                eps: self.cfg.eps,
                cap: cap as i32,
                tab,
            };
            self.k(if q8 { "attn_prep_q8" } else { "attn_prep_f16" }, [18, 1, 1], [64, 1, 1], 0, &p)?;
        }
        self.sdpa_t(a.q.ptr, m.kc.ptr, m.vc.ptr, m.inp.at(last * 32), false, a.qg.ptr, a.og.ptr, cap, tab)?;
        let p = QmvP { x: a.og.ptr, inj: a.inj.at(last * 4 * 2), y: lbus, ..Default::default() };
        self.qmv("inject", &w.o, p, 1)?;
        // MoE of the last row
        self.hyper(&w.mlp_hc, lbus, 1)?;
        self.gemv(&w.router, a.mixed.ptr, a.rl.ptr, Some(EXPERTS), 1, H, ROUTER_ROWS)?;
        self.k("router_topk", [1, 1, 1], [256, 1, 1], 0, &RouterP { logits: a.rl.ptr, idx: a.idx.ptr, w: a.w.ptr })?;
        match &w.experts {
            MtpExperts::Store(ex) => {
                // the base layers' routed-expert kernels on the head's resident records (one row): gate_up from the
                // rotated input, SwiGLU (+ down rotation), down into the head's y rows
                let (rec, fmt) = (ex.rec_ptr(), ex.fmt_ptr());
                self.k("had_in", [1, 1, 1], [256, 1, 1], 0, &HadP { x: a.mixed.ptr, sign: ex.sign.ptr, xr: a.xr.ptr })?;
                let p = ExpAP {
                    rec,
                    fmt,
                    idx: a.idx.ptr,
                    x: a.mixed.ptr,
                    xr: a.xr.ptr,
                    gu: a.gu.ptr,
                    ..Default::default()
                };
                self.k("exp_gate_up", [32, PER_TOKEN as u32, 1], [256, 1, 1], 0, &p)?;
                let p = ExpActP { rec, fmt, idx: a.idx.ptr, gu: a.gu.ptr, act: a.act.ptr, ..Default::default() };
                self.k("exp_act", [PER_TOKEN as u32, 1, 1], [256, 1, 1], 0, &p)?;
                let p = ExpBP { rec, fmt, idx: a.idx.ptr, act: a.act.ptr, y: m.ye.ptr, ..Default::default() };
                self.k("exp_down", [64, PER_TOKEN as u32, 1], [256, 1, 1], 0, &p)?;
            }
        }
        self.qmv("plain", &w.sgu, QmvP { x: a.mixed.ptr, y: a.sgu.ptr, ..Default::default() }, 1)?;
        self.qmv("swiglu", &w.sdown, QmvP { x: a.sgu.ptr, y: a.sh.ptr, ..Default::default() }, 1)?;
        let p = CombineP {
            y: m.ye.ptr,
            w: a.w.ptr,
            sh: a.sh.ptr,
            sg: a.rl.at(EXPERTS * 2),
            inj: a.inj.ptr,
            hx: lbus,
            ..Default::default()
        };
        self.k("moe_combine", [(H / 256) as u32, 1, 1], [256, 1, 1], 0, &p)?;
        // draft
        self.hyper(&w.mixer, lbus, 1)?;
        self.enc_lm_v(1, m.vocab)
    }

    /// One MTP step: row r takes bus row r of `src` and `ids[r]`, the token that followed it, and appends cache row
    /// offset + r; returns the draft after the last row (its greedy pick with the base lm_head).
    pub fn mtp_step(&mut self, ids: &[u32], src: Src) -> Result<Step> {
        let t0 = Instant::now();
        let n = ids.len();
        // the rows this step writes: mapped and private (paged KV pool)
        let off = self.mtp.as_ref().map_or(0, |m| m.offset);
        if n > 0 && off + n <= self.capacity {
            self.kv_rows(off, off + n)?;
        }
        let pt = self.kv_prm_pt();
        let mut m = self.mtp.take().ok_or_else(|| Error("no MTP head".into()))?;
        let r = (|| -> Result<Step> {
            if n == 0 || n > RM || m.offset + n > self.capacity {
                return Err(Error(format!("MTP step of {n} rows at {} (capacity {})", m.offset, self.capacity)));
            }
            for (r, &id) in ids.iter().enumerate() {
                if id as usize >= self.cfg.vocab {
                    return Err(Error(format!("token {id} out of range")));
                }
                let p = (m.offset + r) as i32;
                m.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&[p, p + 1, -1, 0, p + 1, 0, 0, pt]);
                read_embedding(&self.st, id as usize, m.inp_h.slice::<u16>(256 + r * H * 2, H))?;
            }
            m.inp_h.slice::<u64>(MTP_TAB, 4).copy_from_slice(&[m.kc.ptr, m.vc.ptr, 0, 0]);
            self.cuda.stream.h2d(m.inp.ptr, m.inp_h.ptr, 256 + n * H * 2)?;
            self.pen_sync()?;
            let s = &self.cuda.stream;
            let bin = self.mtp_src(&m, src);
            let key = (n, src);
            if self.use_graph {
                if !m.graphs.contains_key(&key) {
                    s.begin_capture()?;
                    let r = self.mtp_encode(&m, n, bin);
                    let g = s.end_capture();
                    r?;
                    m.graphs.insert(key, g?);
                }
                m.graphs[&key].launch(s)?;
            } else {
                self.mtp_encode(&m, n, bin)?;
            }
            s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
            s.sync()?;
            self.prof_collect()?;
            m.offset += n;
            m.last_rows = n;
            let out = self.out_h.slice::<i32>(0, 2);
            Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: t0.elapsed().as_secs_f64() })
        })();
        self.mtp = Some(m);
        r
    }

    /// Chained draft: an MTP step on the last step's last output row with `token`.
    pub fn mtp_chain(&mut self, token: u32) -> Result<Step> {
        let r = self.mtp.as_ref().map(|m| m.last_rows).unwrap_or(0);
        if r == 0 {
            return Err(Error("MTP chain without a previous step".into()));
        }
        self.mtp_step(&[token], Src::Out(r - 1))
    }

    pub fn mtp_offset(&self) -> usize {
        self.mtp.as_ref().map(|m| m.offset).unwrap_or(0)
    }

    /// Drops MTP cache rows >= `offset`.
    pub fn mtp_rewind(&mut self, offset: usize) {
        if let Some(m) = self.mtp.as_mut() {
            m.offset = m.offset.min(offset);
        }
    }

    /// The pending prompt row with its next token `next` (the first generated token after the prompt, or the first
    /// id of the next prompt piece): returns the draft.
    pub fn mtp_resolve(&mut self, next: u32) -> Result<Option<Step>> {
        match self.mtp.as_ref() {
            Some(m) if m.pending => {}
            _ => return Ok(None),
        }
        let st = self.mtp_step(&[next], Src::Pend)?;
        self.mtp.as_mut().unwrap().pending = false;
        Ok(Some(st))
    }

    /// Keeps bus row `row` of the last base pass (decode step: 0) as the pending row of the current last position.
    pub(crate) fn mtp_pend(&mut self, bus: u64) -> Result<()> {
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        if m.offset + 1 != self.pos {
            // rows missing (e.g. the MTP head was off for part of the context): drafts start from here
            m.offset = self.pos - 1;
        }
        self.cuda.stream.d2d(m.pend.ptr, bus, HC * 2)?;
        m.pending = true;
        Ok(())
    }

    /// MTP K/V rows of prompt positions p0 .. p0 + rows through the prefill GEMMs: bus rows from b.hx, next tokens'
    /// embeddings from b.emb_rows rows 1 ..= rows (positions inside the chunk).
    pub(crate) fn mtp_prefill_rows(&self, pf: &prefill::Pf, p0: usize, rows: usize) -> Result<()> {
        let Some(m) = self.mtp.as_ref() else { return Ok(()) };
        if rows == 0 {
            return Ok(());
        }
        let b = &pf.b;
        let w = &m.w;
        let su = rows as u32;
        // scratch: en -> b.sh, e -> b.val, hb -> b.kn, MTP bus -> b.qn
        self.rms(b.emb_rows.at(H * 2), w.pre_e, b.sh.ptr, rows, H, 1)?;
        self.g(pf, b.sh.ptr, &w.fc_e, b.val.ptr, rows)?;
        self.rms(b.hx.ptr, w.pre_h, b.kn.ptr, rows, HC, 1)?;
        self.k("pf_embed", [(H / 256) as u32, su, 1], [256, 1, 1], 0, &PfEmbedP { rows: b.val.ptr, hx: b.qn.ptr })?;
        let wf = self.w16(pf, &w.fc_h)?;
        self.timed("mtp_fc_hidden", &|| pf.blas.gemm_beta(b.kn.ptr, wf, b.qn.ptr, 4 * rows, H, H, H, false, 1.0))?;
        self.pf_hyper_on(pf, &w.attn_hc, b.qn.ptr, rows)?;
        self.g(pf, b.mixed.ptr, &w.kv, b.kv.ptr, rows)?;
        let a = AttnPrepP {
            qg: b.qg.ptr,
            kv: b.kv.ptr,
            qk: 0,
            qn: w.qn,
            kn: w.kn,
            prm: 0,
            q: b.q.ptr,
            kc: m.kc.ptr,
            vc: m.vc.ptr,
            ik: 0,
            rb: self.cfg.rope_theta.log2(),
            eps: self.cfg.eps,
            cap: self.kv_cap as i32,
            tab: 0,
        };
        let q8 = self.kv.kq() != 0;
        self.k(
            if q8 { "pf_attn_prep_q8" } else { "pf_attn_prep_f16" },
            [18, su, 1],
            [64, 1, 1],
            0,
            &PfAttnPrepP { a, p0: p0 as i32, pt: self.kv_pt() },
        )
    }

    /// The MTP layer's K / V buffers (pool buffers, paged with the base layers' tables).
    pub(crate) fn mtp_kv(&self) -> Option<(u64, u64)> {
        self.mtp.as_ref().map(|m| (m.kc.ptr, m.vc.ptr))
    }

    /// The MTP cache at capacity `to` (live context resizing, context/resize.rs): rows [0, offset) of each KV head kept;
    /// the captured steps are dropped.
    pub(crate) fn mtp_set_capacity(&mut self, from: usize, to: usize) -> Result<()> {
        let row = self.kv.row_bytes();
        // (paged KV pool: the physical rows in use)
        let keep = self.kv_keep_rows();
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        if m.offset > to {
            return Err(Error(format!("MTP cache holds {} rows, more than {to}", m.offset)));
        }
        let keep = keep.max(m.offset);
        m.graphs.clear();
        m.kc = crate::context::resize::regrow(&m.kc, 2, from, to, row, keep)?;
        m.vc = crate::context::resize::regrow(&m.vc, 2, from, to, row, keep)?;
        Ok(())
    }

    /// Drops the captured MTP steps (they hold the capacity and the base buffers).
    pub(crate) fn mtp_clear_graphs(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.graphs.clear();
        }
    }

    /// Device addresses of the MTP K cache, V cache and pending bus (context/swap.rs), None without the head.
    pub(crate) fn mtp_bufs(&self) -> Option<(u64, u64, u64)> {
        self.mtp.as_ref().map(|m| (m.kc.ptr, m.vc.ptr, m.pend.ptr))
    }
}

// ---- speculative decoding with the MTP head (the cycle)
// Speculative decoding with the MTP head (micrinf-engine's mtp/cycle.rs on the CUDA engine):
//
// ```text
// drafts  d1 = the last MTP step's draft, d2..dk chained MTP steps (their cache rows dropped again)
// verify  base over [cur, d1..dk] in one pass (rows penalize the drafts before them)
// accept  per row: the policy accepts the draft or emits its own token and ends the cycle
// commit  base keeps the consumed prefix
// update  MTP rows of the kept positions (verify bus rows + the emitted tokens) -> the next d1
// ```
// Greedy policy: a draft is accepted iff it equals the base's greedy token, so the output is exactly plain greedy
// decoding. Sampling: [`spec_pick`] (accept the draft with its target probability, else sample the residual), which
// keeps the plain sampling distribution.

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// accepted drafts per cycle (index = count)
    pub hist: Vec<usize>,
    /// time in chained drafts, verify passes, MTP updates (s)
    pub draft_s: f64,
    pub verify_s: f64,
    pub update_s: f64,
}

impl SpecStats {
    /// mean tokens emitted per verify pass
    pub fn tokens_per_cycle(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            1.0 + self.accepted as f64 / self.cycles as f64
        }
    }
}

/// Per verify row `row`: `greedy` = the base's greedy token after it, `draft` = the draft the next row consumed (None
/// for the last row). None accepts the draft; Some(t) emits t and ends the cycle.
pub type RowPolicy<'a> = dyn FnMut(&Engine, usize, Step, Option<u32>) -> Result<Option<u32>> + 'a;

/// Greedy policy.
pub fn greedy(_: &Engine, _: usize, st: Step, draft: Option<u32>) -> Result<Option<u32>> {
    Ok(if draft == Some(st.token) { None } else { Some(st.token) })
}

/// One cycle after `cur` (the last emitted token, not yet consumed by the base) with first draft `d1`: returns the
/// emitted tokens (>= 1; each also added to the presence penalty), the next first draft, and whether the loop stop
/// (engine/repeat.rs) found a loop after one of the emitted tokens.
#[allow(clippy::too_many_arguments)]
pub fn cycle(
    e: &mut Engine,
    cur: u32,
    d1: u32,
    k: usize,
    max_emit: usize,
    eos: &[u32],
    policy: &mut RowPolicy,
    st: &mut SpecStats,
) -> Result<(Vec<u32>, u32, bool)> {
    if k == 0 || max_emit == 0 || k > e.kmax {
        return Err(Error(format!("cycle: k {k} (engine max {}), max_emit {max_emit}", e.kmax)));
    }
    let k = k.min(max_emit);
    let t0 = std::time::Instant::now();
    let mut d = vec![d1];
    if k > 1 {
        let off0 = e.mtp_offset();
        for _ in 1..k {
            let nd = e.mtp_chain(*d.last().unwrap())?.token;
            d.push(nd);
        }
        e.mtp_rewind(off0);
    }
    let t1 = std::time::Instant::now();
    let mut v = Vec::with_capacity(k + 1);
    v.push(cur);
    v.extend_from_slice(&d);
    let rows = e.verify(&v)?;
    let t2 = std::time::Instant::now();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0;
    for (i, &row) in rows.iter().enumerate() {
        let draft = d.get(i).copied();
        let (tok, stop) = match policy(e, i, row, draft)? {
            None => {
                accepted += 1;
                (draft.ok_or_else(|| Error("policy accepted a draft past the last row".into()))?, false)
            }
            Some(x) => (x, true),
        };
        emitted.push(tok);
        if stop || eos.contains(&tok) || emitted.len() >= max_emit {
            break;
        }
    }
    let keep = emitted.len();
    e.commit(keep)?;
    let mut looped = false;
    for &t in &emitted {
        e.penalty_add(t);
        looped = looped || (e.repeat_on() && crate::backend::loop_found(e));
    }
    // MTP rows of the consumed positions: verify bus row i + the token that followed it (always, so the MTP cache
    // covers every base position also when the generation ends here)
    let t3 = std::time::Instant::now();
    let nd = e.mtp_step(&emitted, Src::Base)?.token;
    st.cycles += 1;
    st.drafted += d.len();
    st.accepted += accepted;
    if st.hist.len() <= k {
        st.hist.resize(k + 1, 0);
    }
    st.hist[accepted] += 1;
    st.draft_s += (t1 - t0).as_secs_f64();
    st.verify_s += (t2 - t1).as_secs_f64();
    st.update_s += t3.elapsed().as_secs_f64();
    Ok((emitted, nd, looped))
}

/// Speculative-sampling decision for one row: `cand` / `p` the target distribution (vocabulary-A indices), `draft`
/// the draft's vocabulary-A index. None accepts the draft (probability p(draft)); otherwise a token sampled from the
/// residual (p without the draft, renormalized).
pub fn spec_pick(cand: &[(f32, usize)], p: &[f64], draft: Option<usize>, u1: f64, u2: f64) -> Option<usize> {
    let pd = draft.and_then(|x| cand.iter().position(|c| c.1 == x)).map(|j| p[j]).unwrap_or(0.0);
    if draft.is_some() && u1 < pd {
        return None;
    }
    let mut u = u2 * (1.0 - pd);
    let mut last = None;
    for (j, &x) in p.iter().enumerate() {
        // probability 0 (banned: -inf logits) is never picked, not even by the rounding fallback
        if Some(cand[j].1) == draft || x == 0.0 {
            continue;
        }
        last = Some(cand[j].1);
        if u < x {
            return last;
        }
        u -= x;
    }
    last.or(Some(cand[0].1))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_pick_keeps_the_distribution() {
        let cand = vec![(0.0f32, 3usize), (0.0, 1), (0.0, 7), (0.0, 2)];
        let p = [0.5f64, 0.25, 0.15, 0.10];
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        for draft in [3usize, 7, 5] {
            let n = 400_000;
            let mut hist = std::collections::HashMap::new();
            for _ in 0..n {
                let (a, b) = (rnd(), rnd());
                let t = spec_pick(&cand, &p, Some(draft), a, b).unwrap_or(draft);
                *hist.entry(t).or_insert(0usize) += 1;
            }
            for (j, c) in cand.iter().enumerate() {
                let emp = *hist.get(&c.1).unwrap_or(&0) as f64 / n as f64;
                assert!((emp - p[j]).abs() < 4e-3, "draft {draft} token {}: {emp} vs {}", c.1, p[j]);
            }
        }
    }
}
