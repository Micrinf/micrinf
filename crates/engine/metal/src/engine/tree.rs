//! Tree verify pass: the rows of one verify pass form a tree of draft tokens (row 0 the root = the last emitted
//! token, every other row's parent an earlier row), and every row is a decode step of its token on its own path
//! (root .. row): its greedy token equals plain decoding's after that path, bit for bit. [`Engine::spec_verify_tree`]
//! runs the pass, [`Engine::spec_commit_tree`] keeps one root path. Kernels: kernels/tree.metal.
//!
//! Row r has depth d(r) (root 0) and the logical position pos0 + d(r) (RoPE, indexer, attention length); it writes
//! its K / V and raw indexer key at the slot pos0 + r, so rows at the same depth never collide.
//! - Attention: every row runs the SPARSE kAttnKeys over a token list of physical cache rows (kIdxSel TREE): logical
//!   positions before pos0 as themselves, positions pos0 + d as the slot of the row's ancestor at depth d. Dense
//!   rows list every key, sparse rows the indexer's selection (plain decoding's: same scores, same order) expanded
//!   the same way; the attention loop and its arithmetic are the dense one's.
//! - Indexer group keys completed inside the tree go to a per-row tree slot (kTIdxGroupKey); kIdxScores reads them
//!   along the row's path. The commit writes the accepted path's into the group-key cache.
//! - DeltaNet: kTDeltaStep (rows in order, a row that does not continue the previous one refolds its path from the
//!   committed state through the per-row "tape" of k, v, beta, g); the commit folds the accepted path into the
//!   state (kTDeltaFold). Conv states per row (window from the path), PLE conv from the parent's state, n-gram
//!   context = the path's last tokens, presence / script / ban / DRY guards per path (engine/penalty.rs).
//! - Commit of the path rows p_0 = 0, p_1, .., p_{k-1} (p_d at depth d): K / V and indexer key rows of slot
//!   pos0 + p_d move to pos0 + d (ascending d: p_d >= d, so no source is overwritten before it is read; a chain of
//!   rows 0.. moves nothing), the DeltaNet fold, conv / PLE state of the last row, captured features and bus rows
//!   gathered to rows 0..k, then position, parity and n-gram context as after k decode steps.
//!
//! Several sequences at once ([`Engine::forest_verify`], [`Engine::forest_commit`]): one tree per sequence, the trees'
//! rows one after another in the same pass. Everything weight-bound runs over all rows as for one tree; the
//! path-dependent kernels run once per tree on its sequence's state, with the row numbers in the parameters counted
//! from the tree's first row and every row buffer bound from there. No kernel sums across rows, so every row is still
//! a decode step of its own sequence.
use super::multi::SeqView;
use super::*;

/// ints per row in the verify pass's parameter table (PRM_STRIDE bytes)
const PI: usize = PRM_STRIDE / 4;

/// Buffers of the tree verify pass ([`Engine::enable_tree`]) and the pass awaiting its commit.
pub(crate) struct Tree {
    /// per linear layer: the rows' tape [TMAX][NV][DK + DV + 2] f32 and conv states [TMAX][3][CD] f16
    tape: Vec<Option<Buffer>>,
    conv: Vec<Option<Buffer>>,
    /// per attention layer: the rows' indexer group keys [TMAX][ID] f16
    kgt: Vec<Option<Buffer>>,
    /// PLE conv states of the rows [TMAX][9][HC] f16
    ple: Buffer,
    /// the commit's paths for kTDeltaFold: per tree [n, rows...] (TMAX + 1 ints)
    pr: Buffer,
    /// staging rows of the commit's moves (a path row's slot can be another path row's destination)
    stage: Buffer,
    /// the trees of the pass awaiting its commit (empty: none)
    pend: Vec<TPend>,
    /// the part of the last commit that is not submitted yet ([`Engine::forest_commit_states`]): its trees and paths
    rest: std::cell::RefCell<Option<(Vec<TPend>, Vec<Vec<usize>>)>>,
    /// (sequence, first row, rows, position before the pass) of the last pass's trees
    last: Vec<(usize, usize, usize, usize)>,
    /// GPU time of the last pass
    gpu_ms: f64,
}

impl Tree {
    /// Forgets the pass awaiting its commit (`Verify::clear`).
    pub(super) fn forget(&mut self) {
        self.pend.clear();
        self.rest.take();
        self.last.clear();
    }
}

/// A tree pass between verify and commit.
#[derive(Clone, Debug)]
struct TPend {
    /// sequence (engine/seq.rs) and the tree's first row in the pass
    slot: usize,
    r0: usize,
    pos0: usize,
    ctx0: Vec<i64>,
    ids: Vec<u32>,
    shape: TreeShape,
    par0: usize,
}

/// One tree of a pass: rows r0 .. r0 + n of sequence `seq`.
pub(super) struct TreeG<'a> {
    r0: usize,
    n: usize,
    /// parity of its conv / PLE states
    par: usize,
    seq: SeqView<'a>,
}

/// What differs between recorded tree passes: the expert and block kernels by row count, and per tree its sequence,
/// rows and parity.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct TKey {
    block: bool,
    grouped: bool,
    trees: Vec<(u8, u8, u8)>,
}

/// Recorded tree passes kept (trees of several sequences come in many sizes; a record takes a few ms).
const LISTS: usize = 256;

/// The shape of a tree of rows: parent (-1 for the root, row 0; otherwise an earlier row), depth and the path
/// (root .. row) of every row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeShape {
    pub parent: Vec<i32>,
    pub depth: Vec<usize>,
    pub path: Vec<Vec<usize>>,
}

impl TreeShape {
    /// Validates `parent` (len 1..=TMAX, parent[0] = -1, 0 <= parent[r] < r, depth <= 15).
    pub fn new(parent: &[i32]) -> Result<TreeShape> {
        let s = parent.len();
        if s == 0 || s > TMAX {
            return Err(Error(format!("tree of {s} rows (1..={TMAX})")));
        }
        if parent[0] != -1 {
            return Err(Error("tree: row 0 must be the root (parent -1)".into()));
        }
        let mut depth = vec![0usize; s];
        let mut path: Vec<Vec<usize>> = vec![vec![0]];
        for r in 1..s {
            let p = parent[r];
            if p < 0 || p as usize >= r {
                return Err(Error(format!("tree: row {r} has parent {p} (0..{r})")));
            }
            let p = p as usize;
            depth[r] = depth[p] + 1;
            if depth[r] > 15 {
                return Err(Error(format!("tree: row {r} at depth {} (at most 15)", depth[r])));
            }
            let mut a = path[p].clone();
            a.push(r);
            path.push(a);
        }
        Ok(TreeShape { parent: parent.to_vec(), depth, path })
    }

    /// A chain of `s` rows.
    pub fn chain(s: usize) -> Result<TreeShape> {
        TreeShape::new(&(0..s as i32).map(|r| r - 1).collect::<Vec<_>>())
    }

    pub fn rows(&self) -> usize {
        self.parent.len()
    }

    /// Whether `path` (rows from the root) is a root path of this tree.
    pub fn is_path(&self, path: &[usize]) -> bool {
        !path.is_empty()
            && path[0] == 0
            && path.iter().all(|&r| r < self.rows())
            && self.path[*path.last().unwrap()] == path
    }
}

impl Engine {
    /// Builds the tree verify pass (kernels, ~40 MB of buffers); idempotent. Needs the verify pass.
    pub fn enable_tree(&mut self) -> Result<()> {
        self.enable_verify()?;
        if self.vf.as_ref().unwrap().tree.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        self.build_mqmv()?;
        let sp = ms::spec;
        let mut insts = Vec::new();
        for nt in 1..=TMAX {
            insts.push(sp("kTDeltaStep").instance(&t_vdelta(nt)));
        }
        insts.push(sp("kTDeltaFold").instance(&t_fold()));
        insts.push(sp("kTAttnPrep").instance(&self.t_tprep(self.capacity)));
        insts.push(sp("kTIdxGroupKey").instance(&[("ID", i(128)), ("RD", i(64))]));
        insts.push(sp("kTPleConv").instance(&[("HC", i(HC as i64))]));
        let mpr = self.vf.as_ref().unwrap().mpr;
        for s in 1..=TMAX {
            insts.push(sp("kQ8Rows").instance(&[
                ("K", i(H as i64)),
                ("M", i((s * mpr) as i64)),
                ("MPR", i(mpr as i64)),
                ("OutT", t(Dtype::F16)),
            ]));
        }
        let c = &self.cfg;
        let cd = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        let tw = c.lin_dk + c.lin_dv + 2;
        let g = &self.gpu;
        let (mut tape, mut conv, mut kgt) = (Vec::new(), Vec::new(), Vec::new());
        for li in 0..c.layers {
            if c.linear[li] {
                tape.push(Some(g.buffer(TMAX * c.lin_nv * tw * 4)?));
                conv.push(Some(g.buffer(TMAX * (c.conv_k - 1) * cd * 2)?));
                kgt.push(None);
            } else {
                tape.push(None);
                conv.push(None);
                kgt.push(Some(g.buffer(TMAX * 128 * 2)?));
            }
        }
        // moved rows: K / V of 2 heads (at most 512 bytes each) + an indexer key per attention layer, a feature and a
        // bus row
        let na = c.linear.iter().filter(|&&l| !l).count();
        let stage = g.buffer(TMAX * (na * (4 * 512 + 256) + crate::dflash::FEAT * 2 + HC * 2))?;
        let ple = g.buffer(TMAX * 9 * HC * 2)?;
        let tr = Tree {
            tape,
            conv,
            kgt,
            ple,
            pr: g.buffer(TMAX * (TMAX + 1) * 4)?,
            stage,
            pend: vec![],
            rest: Default::default(),
            last: vec![],
            gpu_ms: 0.0,
        };
        let v = self.vf.as_mut().unwrap();
        v.k.extend(&self.gpu, &insts)?;
        v.tree = Some(tr);
        eprintln!("tree verify pass: kernels + buffers in {:.1} s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    pub(in crate::engine) fn tree_gpu_ms(&self) -> f64 {
        self.vf.as_ref().and_then(|v| v.tree.as_ref()).map_or(0.0, |t| t.gpu_ms)
    }

    /// kTAttnPrep template arguments at KV capacity `cap`
    pub(super) fn t_tprep(&self, cap: usize) -> TA {
        vec![
            ("NH", i(16)),
            ("NKV", i(2)),
            ("HD", i(256)),
            ("RD", i(64)),
            ("CAP", i(cap as i64)),
            ("ID", i(128)),
            ("IH", i(4)),
            self.kq(),
            super::super::t_lp(),
        ]
    }

    /// PLE of the tree rows: as `vple` with kTPleConv (input state = the parent's output state)
    fn tple(&self, enc: &Recorder, p: &PleW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), 4 * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), 4 * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(enc, "kPleGate", &[("H", i(H as i64)), ("NS", i(4))], &args, [4 * 512, 1, 1], [512, 1, 1])?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), 4 * s)?;
        enc.barrier();
        let st = 9 * HC * 2;
        for t in 0..gs.iter().map(|g| g.n).max().unwrap_or(0) {
            for g in gs.iter().filter(|g| t < g.n) {
                let (r, scr) = (g.r0 + t, g.r0 * st);
                let o = r * HC * 2;
                let args = [
                    Arg::from(&g.seq.ple[g.par]),
                    at(&tr.ple, scr),
                    at(&v.gvn, o),
                    at(&v.gv, o),
                    self.wa(p.conv_w),
                    at(&v.hx, o),
                    self.vprm(r),
                    at(&v.hx, o),
                    at(&tr.ple, r * st),
                ];
                self.vd(enc, "kTPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
        }
        Ok(())
    }

    /// DeltaNet layer `li` of the tree rows (kTDeltaStep)
    fn tlin(&self, enc: &Recorder, li: usize, w: &LinW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        self.vqmv(enc, &w.qkvz, self.qw(&w.qkvz), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let c = &self.cfg;
        let nvdv = c.lin_nv * c.lin_dv;
        let cd = 2 * c.lin_nk * c.lin_dk + nvdv;
        let (tape, conv_t) = (tr.tape[li].as_ref().unwrap(), tr.conv[li].as_ref().unwrap());
        for g in gs {
            let ls = &g.seq.state[li];
            let r0 = g.r0;
            let args = [
                at(&v.qkvz, r0 * (cd + nvdv) * 2),
                at(&v.ba, r0 * 2 * c.lin_nv * 2),
                Arg::from(&ls.conv.as_ref().unwrap()[g.par]),
                self.wa(w.conv_w),
                self.wa(w.alog),
                self.wa(w.dtb),
                self.wa(w.nw),
                Arg::from(ls.st.as_ref().unwrap()),
                Arg::from(&self.act.dprm),
                self.vprm(r0),
                at(&v.hout, r0 * nvdv * 2),
                at(tape, r0 * c.lin_nv * (c.lin_dk + c.lin_dv + 2) * 4),
                at(conv_t, r0 * (c.conv_k - 1) * cd * 2),
            ];
            self.vd(enc, "kTDeltaStep", &t_vdelta(g.n), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.out, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    /// Attention layer `li` of the tree rows: every row's keys through its token list (kIdxSel, SPARSE kAttnKeys)
    fn tattn(&self, enc: &Recorder, li: usize, w: &AttnW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let cap = self.capacity;
        self.vqmv(enc, &w.q, self.qw(&w.q), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        let kgt = tr.kgt[li].as_ref().unwrap();
        // (row, its tree)
        let rows = || gs.iter().flat_map(|g| (g.r0..g.r0 + g.n).map(move |r| (r, g)));
        let tprep = self.t_tprep(cap);
        for (r, g) in rows() {
            let [kc, vc, ik, _, pt] = self.kv_at(li, g.seq.slot);
            let args = [
                at(&v.qg, r * 8192 * 2),
                at(&v.kv, r * 1024 * 2),
                at(&v.qk, r * 640 * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                ik,
            ];
            self.vd(enc, "kTAttnPrep", &tprep, &args, [18 * 64, 1, 1], [64, 1, 1])?;
            let args = [at(&v.qk, r * 640 * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * 512 * 2)];
            self.d(enc, "kIdxQ", &[("ID", i(128)), ("RD", i(64))], &args, [4 * 32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        for (r, g) in rows() {
            let [_, _, ik, _, _] = self.kv_at(li, g.seq.slot);
            let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), at(kgt, g.r0 * 256)];
            self.vd(enc, "kTIdxGroupKey", &[("ID", i(128)), ("RD", i(64))], &args, [32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        let scs = (cap / 4) * 4;
        let tks = (KG * 4 + 4) * 4;
        for g in gs {
            let [_, _, _, kg, pt] = self.kv_at(li, g.seq.slot);
            let (iq, sc) = (at(&v.iq, g.r0 * 512 * 2), at(&v.sc, g.r0 * scs));
            self.idx_scores(enc, cap, g.n, iq, [kg, pt], Some(at(kgt, g.r0 * 256)), (self.vprm(g.r0), PI), sc)?;
        }
        enc.barrier();
        for (r, g) in rows() {
            let [_, _, _, _, pt] = self.kv_at(li, g.seq.slot);
            let args = [at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)];
            self.d(enc, "kIdxSel", &super::super::t_idx_sel(true), &args, [1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        let rows: Vec<AttnRow> = rows()
            .map(|(r, g)| {
                let [kc, vc, _, _, pt] = self.kv_at(li, g.seq.slot);
                AttnRow {
                    q: at(&v.q, r * 4096 * 2),
                    kv: [kc, vc],
                    pt,
                    sparse: true,
                    toks: at(&v.toks, r * tks),
                    prm: self.vprm(r),
                    qg: at(&v.qg, r * 8192 * 2),
                    part: at(&v.part, r * ATTN_PART_BYTES),
                    og: at(&v.og, r * 4096 * 2),
                }
            })
            .collect();
        self.attn_rows(enc, &rows)?;
        self.vinject(enc, &w.o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    /// Tree verify: row r consumes `ids[r]` after its path's tokens (`parents[r]`: the row's parent, -1 for row 0 =
    /// the root, the last emitted token); returns the greedy token after every row (the engine's guards applied as
    /// in plain decoding after that path). The engine position does not move until [`Engine::spec_commit_tree`].
    pub fn spec_verify_tree(&mut self, ids: &[u32], parents: &[i32]) -> Result<Vec<u32>> {
        let slot = self.selected();
        let toks = self.forest_verify(&[(slot, ids, parents)])?.remove(0);
        self.bus_pos = self.pos;
        Ok(toks)
    }

    /// Keeps the root path `path` (rows 0 = root, then one row per depth, each the child of the one before) of the
    /// pending tree pass: the context becomes the context before the pass + the path's tokens. Afterwards the
    /// captured features and bus rows of the path are rows 0..path.len() ([`Engine::spec_features`]).
    pub fn spec_commit_tree(&mut self, path: &[usize]) -> Result<()> {
        self.forest_commit(&[path])
    }

    /// Tree verify of several sequences in one pass: `trees[g]` = (sequence, ids, parents) as
    /// [`Engine::spec_verify_tree`] takes them, at most [`TREE_MAX_ROWS`] rows in all, distinct sequences (the selected
    /// one or parked ones). Every row's result is the one of its sequence's own tree pass. No sequence moves until
    /// [`Engine::forest_commit`].
    pub fn forest_verify(&mut self, trees: &[(usize, &[u32], &[i32])]) -> Result<Vec<Vec<u32>>> {
        self.enable_tree()?;
        self.forest_commit_states()?;
        let s: usize = trees.iter().map(|t| t.1.len()).sum();
        if trees.is_empty() || s > TMAX {
            return Err(Error(format!("tree pass of {} sequences / {s} rows (1..={TMAX})", trees.len())));
        }
        if self.tier.is_some() || self.long.is_some() {
            return Err(Error("tree verify: not for tiered / beyond-RAM sequences".into()));
        }
        {
            let v = self.vf.as_ref().unwrap();
            if v.log.is_some() || !v.tree.as_ref().unwrap().pend.is_empty() {
                return Err(Error("verify without commit".into()));
            }
        }
        let mut pend: Vec<TPend> = Vec::with_capacity(trees.len());
        let mut r0 = 0;
        for &(slot, ids, parents) in trees {
            let shape = TreeShape::new(parents)?;
            let n = ids.len();
            if n != shape.rows() {
                return Err(Error(format!("tree verify: {n} ids, {} parents", shape.rows())));
            }
            if slot >= self.seqs() || pend.iter().any(|p| p.slot == slot) {
                return Err(Error(format!("tree verify: sequence {slot} invalid or repeated")));
            }
            let pos0 = self.slot_pos(slot);
            if pos0 + n > self.mapped(slot) {
                return Err(Error(format!("context full ({} tokens)", self.mapped(slot))));
            }
            if let Some(&t) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
                return Err(Error(format!("token {t} out of range")));
            }
            let (eos, n1, par0) = (self.cfg.eos, self.cfg.ngram - 1, self.slot_par(slot));
            let ctx = self.slot_ctx_mut(slot);
            if ctx.is_empty() {
                *ctx = vec![eos; n1];
            }
            let ctx0 = ctx.clone();
            // the guards of every row after its path's drafts (rows >= 1 on it)
            let paths: Vec<Vec<usize>> = shape.path.iter().map(|p| p[1..].to_vec()).collect();
            self.with_slot_pen(slot, |e| e.penalty_tree(ids, &paths));
            pend.push(TPend { slot, r0, pos0, ctx0, ids: ids.to_vec(), shape, par0 });
            r0 += n;
        }
        {
            let v = self.vf.as_ref().unwrap();
            let ids: Vec<u32> = trees.iter().flat_map(|t| t.1).copied().collect();
            // SAFETY: no pass is running; the pending commit command buffers (Engine::pending_copy) do not touch emb
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            v.memb.rows(&ids, H, emb, |m, o| weights::read_embeddings(&self.st, m, H, o))?;
            // SAFETY: no pass is running; the pending commit command buffers do not touch prm
            let prm = unsafe { v.prm.as_mut_slice::<i32>() };
            for p in &pend {
                p.params(&mut prm[p.r0 * PI..(p.r0 + p.ids.len()) * PI]);
            }
        }
        let block = s > SMAX || s >= self.block_min;
        let grouped = s >= self.grouped_min.max(2);
        let key = TKey {
            block,
            grouped,
            trees: pend.iter().map(|p| (p.slot as u8, p.ids.len() as u8, p.par0 as u8)).collect(),
        };
        if !self.vf.as_ref().unwrap().tlists.contains_key(&key) {
            let mut gs = Vec::with_capacity(pend.len());
            for p in &pend {
                gs.push(TreeG { r0: p.r0, n: p.ids.len(), par: p.par0, seq: self.seq_view(p.slot)? });
            }
            let k = VKey { slot: 0, s, par: 0, pmod: 0, sparse_from: 0, block, grouped };
            let rec = Recorder::default();
            let v = self.vf.as_ref().unwrap();
            v.merged.set(block);
            let pens: Vec<_> = gs.iter().map(|g| (g.r0, g.n, g.seq.pen)).collect();
            let r = self.encode_rows(&rec, k, &pens, &|p| self.tple(&rec, p, &gs, s), &|li, m| match m {
                Mixer::Lin(w) => self.tlin(&rec, li, w, &gs, s),
                Mixer::Attn(w) => self.tattn(&rec, li, w, &gs, s),
            });
            v.merged.set(false);
            r?;
            let icb = self.gpu.make_icb(&rec.finish())?;
            drop(pens);
            drop(gs);
            let l = &mut self.vf.as_mut().unwrap().tlists;
            if l.len() >= LISTS {
                l.clear();
            }
            l.insert(key.clone(), icb);
        }
        let v = self.vf.as_ref().unwrap();
        let n1 = self.cfg.ngram - 1;
        let ngram = || {
            // n-gram context of a row: the last n - 1 tokens before it on its path
            let mut rows: Vec<(Vec<i64>, u32)> = Vec::with_capacity(s);
            for p in &pend {
                for (r, &id) in p.ids.iter().enumerate() {
                    let mut h = p.ctx0.clone();
                    h.extend(p.shape.path[r][..p.shape.depth[r]].iter().map(|&a| p.ids[a] as i64));
                    rows.push((h[h.len() - n1..].to_vec(), id));
                }
            }
            verify::ngram_rows(&v.ng, self.ngram.lookup_rows::<f32>(&rows)?);
            Ok(())
        };
        let r = self.gpu.run_icb(&v.tlists[&key], || if self.has_ple() { ngram() } else { Ok(()) });
        let gpu = self.or_lost(r)?;
        let v = self.vf.as_mut().unwrap();
        let out = v.out.to_vec::<i32>();
        let toks = pend.iter().map(|p| (p.r0..p.r0 + p.ids.len()).map(|r| out[2 * r + 1] as u32).collect()).collect();
        v.last_rows = s;
        v.last_key = None;
        let tr = v.tree.as_mut().unwrap();
        tr.gpu_ms = gpu.seconds * 1e3;
        tr.last = pend.iter().map(|p| (p.slot, p.r0, p.ids.len(), p.pos0)).collect();
        tr.pend = pend;
        self.bus_src = BusSrc::Verify(s);
        Ok(toks)
    }

    /// Features of the rows of sequence `slot` in the last tree pass (after the commit: of its path, row d at
    /// position pos0 + d). None: not in it.
    pub fn forest_features(&self, slot: usize) -> Option<crate::mtp::Features<'_>> {
        let v = self.vf.as_ref()?;
        let &(_, r0, rows, pos0) = v.tree.as_ref()?.last.iter().find(|l| l.0 == slot)?;
        Some(crate::mtp::Features { buf: v.feat.as_ref()?, offset: r0 * crate::dflash::FEAT * 2, rows, pos0 })
    }

    /// First row of sequence `slot` in the last tree pass (its logits: [`Engine::spec_logits`] of that row + r).
    pub fn forest_row(&self, slot: usize) -> Option<usize> {
        self.vf.as_ref()?.tree.as_ref()?.last.iter().find(|l| l.0 == slot).map(|l| l.1)
    }

    /// Commits the pending tree pass: `paths[g]` is the root path kept of its tree g, as
    /// [`Engine::spec_commit_tree`] takes it.
    pub fn forest_commit(&mut self, paths: &[&[usize]]) -> Result<()> {
        self.forest_commit_rows(paths)?;
        self.forest_commit_states()
    }

    /// The first part of [`Engine::forest_commit`]: the features and bus rows of the paths, which a draft waits for, and
    /// the sequences' positions. [`Engine::forest_commit_states`] (or any wait for the engine) has to follow before
    /// the sequences are used again.
    pub fn forest_commit_rows(&mut self, paths: &[&[usize]]) -> Result<()> {
        let pend = {
            let tr =
                self.vf.as_mut().and_then(|v| v.tree.as_mut()).ok_or_else(|| Error("commit without verify".into()))?;
            std::mem::take(&mut tr.pend)
        };
        if pend.is_empty() || pend.len() != paths.len() {
            return Err(Error("commit without verify".into()));
        }
        if let Some((_, path)) = pend.iter().zip(paths).find(|(p, path)| !p.shape.is_path(path)) {
            return Err(Error(format!("tree commit: {path:?} is not a root path of the pass")));
        }
        self.settle()?;
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let mut moves: Vec<(Arg, Arg, usize)> = Vec::new();
        for (p, path) in pend.iter().zip(paths) {
            // features and bus rows of the path to the tree's first rows
            for (d, &r) in path.iter().enumerate() {
                if r == d {
                    continue;
                }
                let (r, d) = (p.r0 + r, p.r0 + d);
                if let Some(f) = &v.feat {
                    let n = crate::dflash::FEAT * 2;
                    moves.push((at(f, r * n), at(f, d * n), n));
                }
                moves.push((at(&v.hx, r * HC * 2), at(&v.hx, d * HC * 2), HC * 2));
            }
        }
        self.move_rows(&tr.stage, vec![], moves)?;
        let n1 = self.cfg.ngram - 1;
        let done: Vec<_> = pend
            .iter()
            .zip(paths)
            .map(|(p, path)| {
                let mut h = p.ctx0.clone();
                h.extend(path.iter().map(|&r| p.ids[r] as i64));
                (p.slot, p.pos0 + path.len(), par(&pend, p, path.len()), h[h.len().saturating_sub(n1)..].to_vec())
            })
            .collect();
        for (slot, pos, par, ctx) in done {
            *self.slot_ctx_mut(slot) = ctx;
            self.set_slot_pos(slot, pos, par);
        }
        let paths = paths.iter().map(|p| p.to_vec()).collect();
        self.vf.as_ref().unwrap().tree.as_ref().unwrap().rest.replace(Some((pend, paths)));
        Ok(())
    }

    /// The second part of [`Engine::forest_commit`], if one waits: the recurrent, conv and PLE states and the cache rows
    /// of the paths.
    pub fn forest_commit_states(&self) -> Result<()> {
        let Some(tr) = self.vf.as_ref().and_then(|v| v.tree.as_ref()) else { return Ok(()) };
        let Some((pend, paths)) = tr.rest.take() else { return Ok(()) };
        let v = self.vf.as_ref().unwrap();
        let mut seqs = Vec::with_capacity(pend.len());
        for p in &pend {
            seqs.push(self.seq_view(p.slot)?);
        }
        // DeltaNet: fold the paths' tape rows into the committed states
        let prow = TMAX + 1;
        {
            // SAFETY: GPU idle: settled above, and the tree pass itself was waited for
            let pr = unsafe { tr.pr.as_mut_slice::<i32>() };
            for (g, path) in paths.iter().enumerate() {
                pr[g * prow] = path.len() as i32;
                for (d, &r) in path.iter().enumerate() {
                    pr[g * prow + 1 + d] = r as i32;
                }
            }
        }
        let c = &self.cfg;
        let tape_row = c.lin_nv * (c.lin_dk + c.lin_dv + 2) * 4;
        let fold = v.k.get("kTDeltaFold", &t_fold())?;
        let pf = self.gpu.submit_concurrent(|enc| {
            for (g, (p, sv)) in pend.iter().zip(&seqs).enumerate() {
                for (li, ls) in sv.state.iter().enumerate() {
                    if let (Some(st), Some(tape)) = (&ls.st, &tr.tape[li]) {
                        enc.dispatch(
                            fold,
                            &[at(tape, p.r0 * tape_row), at(&tr.pr, g * prow * 4), Arg::from(st)],
                            [32 * 1024, 1, 1],
                            [1024, 1, 1],
                        )?;
                    }
                }
            }
            Ok(())
        })?;
        self.pending_copy.borrow_mut().push(pf);
        let mut copies: Vec<(Arg, Arg, usize)> = Vec::new();
        // moves within a buffer, through the stage (one row's source can be another's destination)
        let mut moves: Vec<(Arg, Arg, usize)> = Vec::new();
        let kq = self.kv.kq();
        let row = if kq == 0 { 2 * 256 } else { 256 + 2 * (256 / kq) };
        let cap = self.capacity;
        let ring = crate::kv::IK_RING;
        let lp = self.kvp.lp;
        for ((p, path), sv) in pend.iter().zip(&paths).zip(&seqs) {
            let (keep, last, par) = (path.len(), p.r0 + path[path.len() - 1], par(&pend, p, path.len()));
            for (li, ls) in sv.state.iter().enumerate() {
                if let (Some(conv), Some(cs)) = (&ls.conv, &tr.conv[li]) {
                    let n = conv[0].len();
                    copies.push((at(cs, last * n), Arg::from(&conv[par]), n));
                }
            }
            if self.has_ple() {
                let n = 9 * HC * 2;
                copies.push((at(&tr.ple, last * n), Arg::from(&sv.ple[par]), n));
            }
            // K / V and raw indexer key rows of the path rows that are not at their depth's slot
            let tab = &self.kvp.tabs[p.slot];
            let page = |q: usize, b: usize| -> usize {
                if lp == 0 {
                    q
                } else {
                    ((tab[q >> b] as usize) << b) | (q & ((1 << b) - 1))
                }
            };
            let (krow, kgrp) = (|q| page(q, lp), |g| page(g, lp.saturating_sub(2)));
            let gc = p.pos0 / 4;
            for li in 0..self.state.len() {
                let Some(kgt) = &tr.kgt[li] else { continue };
                let [kc, vc, ik, kg, _] = self.kv_at(li, p.slot);
                for (d, &r) in path.iter().enumerate() {
                    if r == d {
                        continue;
                    }
                    let (src, dst) = (krow(p.pos0 + r), krow(p.pos0 + d));
                    for j in 0..2 {
                        for c in [kc, vc] {
                            moves.push((at(c.buf, (j * cap + src) * row), at(c.buf, (j * cap + dst) * row), row));
                        }
                    }
                    let (rs, rd) = ((p.pos0 + r) & (ring - 1), (p.pos0 + d) & (ring - 1));
                    moves.push((at(ik.buf, ik.offset + rs * 256), at(ik.buf, ik.offset + rd * 256), 256));
                }
                // group keys completed on the path
                for j in 0..4 {
                    let dd = 4 * (gc + j) + 3 - p.pos0;
                    if dd < keep {
                        copies.push((at(kgt, (p.r0 + path[dd]) * 256), at(kg.buf, kgrp(gc + j) * 256), 256));
                    }
                }
            }
        }
        self.move_rows(&tr.stage, copies, moves)
    }

    /// Submits `copies` and the `moves` within buffers, through the stage (one row's source can be another's
    /// destination): the sources go to the stage with the copies, then the stage to the destinations (the queue runs
    /// the second command buffer after the first).
    fn move_rows<'a>(
        &self,
        stage: &'a Buffer,
        mut copies: Vec<(Arg<'a>, Arg<'a>, usize)>,
        moves: Vec<(Arg<'a>, Arg<'a>, usize)>,
    ) -> Result<()> {
        let mut back = Vec::with_capacity(moves.len());
        let mut o = 0;
        for &(src, dst, n) in &moves {
            copies.push((src, at(stage, o), n));
            back.push((at(stage, o), dst, n));
            o += n;
        }
        for c in [copies, back] {
            if !c.is_empty() {
                let p = self.gpu.copy_submit(&c)?;
                self.pending_copy.borrow_mut().push(p);
            }
        }
        Ok(())
    }
}

/// The parity of a sequence's conv / PLE states after the commit of `keep` rows. Several sequences: always 0, so that
/// the recorded passes do not multiply with their parities.
fn par(pend: &[TPend], p: &TPend, keep: usize) -> usize {
    if pend.len() > 1 {
        0
    } else {
        p.par0 ^ (keep & 1)
    }
}

impl TPend {
    /// The rows' parameters (`PI` ints each; row numbers count from the tree's first row).
    fn params(&self, prm: &mut [i32]) {
        let (pos0, gc) = (self.pos0, self.pos0 / 4);
        for (r, p) in prm.chunks_exact_mut(PI).enumerate() {
            let d = self.shape.depth[r];
            let path = &self.shape.path[r];
            let pos = pos0 + d;
            let t_ = pos + 1;
            let ng = t_ / 4;
            let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
            let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
            // logical position q -> the slot (ring row) that holds it on this path
            let slot = |q: usize| if q < pos0 { q } else { pos0 + path[q - pos0] };
            p.fill(-1);
            p[..12].copy_from_slice(&[
                pos as i32,
                n_attn as i32,
                g,
                ng as i32,
                t_ as i32,
                (pos0 + r) as i32,
                (pos0 + r) as i32,
                r as i32,
                pos0 as i32,
                gc as i32,
                self.shape.parent[r],
                d as i32,
            ]);
            // conv window: path index w = d + q (0..3: the committed conv rows, 3 + e: the row at depth e)
            for q in 0..3 {
                let w = d + q;
                p[12 + q] = if w < 3 { -1 - w as i32 } else { path[w - 3] as i32 };
            }
            // groups gc.. completed on the path (by the row at depth 4 g + 3 - pos0)
            for j in 0..4 {
                let dd = 4 * (gc + j) + 3 - pos0;
                if dd <= d {
                    p[16 + j] = path[dd] as i32;
                }
            }
            if g >= 0 {
                for m in 0..4 {
                    p[20 + m] = slot(4 * g as usize + m) as i32;
                }
            }
            for (e, &a) in path.iter().enumerate() {
                p[24 + e] = a as i32;
            }
        }
    }
}

fn t_fold() -> TA {
    vec![("NV", i(32)), ("DK", i(128)), ("DV", i(128))]
}
