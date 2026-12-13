//! Tree verify pass: the rows of one verify pass form a tree of draft tokens (row 0 the root = the last emitted
//! token, every other row's parent an earlier row), and every row is a decode step of its token on its own path
//! (root .. row): its greedy token equals plain decoding's after that path, bit for bit. [`Engine::spec_verify_tree`]
//! runs the pass, [`Engine::spec_commit_tree`] keeps one root path. Kernels: kernels/tree.metal.
//!
//! Row r has depth d(r) (root 0) and the logical position pos0 + d(r) (RoPE, indexer, attention length); it writes
//! its K / V and raw indexer key at the slot pos0 + r, so rows at the same depth never collide.
//! - Attention: every row runs the SPARSE kSdpa over a token list of physical cache rows (kTIdxTopk): logical
//!   positions before pos0 as themselves, positions pos0 + d as the slot of the row's ancestor at depth d. Dense
//!   rows list every key, sparse rows the indexer's selection (plain decoding's: same scores, same order) expanded
//!   the same way; the attention loop and its arithmetic are the dense one's.
//! - Indexer group keys completed inside the tree go to a per-row tree slot (kTIdxGroupKey); kTIdxScore reads them
//!   along the row's path. The commit writes the accepted path's into the group-key cache.
//! - DeltaNet: kTDeltaStep (rows in order, a row that does not continue the previous one refolds its path from the
//!   committed state through the per-row "tape" of k, v, beta, g); the commit folds the accepted path into the
//!   state (kTDeltaFold). Conv states per row (window from the path), PLE conv from the parent's state, n-gram
//!   context = the path's last tokens, presence / script / ban / DRY guards per path (engine/penalty.rs).
//! - Commit of the path rows p_0 = 0, p_1, .., p_{k-1} (p_d at depth d): K / V and indexer key rows of slot
//!   pos0 + p_d move to pos0 + d (ascending d: p_d >= d, so no source is overwritten before it is read; a chain of
//!   rows 0.. moves nothing), the DeltaNet fold, conv / PLE state of the last row, captured features and bus rows
//!   gathered to rows 0..k, then position, parity and n-gram context as after k decode steps.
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
    /// the commit's path for kTDeltaFold: [n, rows...]
    pr: Buffer,
    /// staging rows of the commit's moves (a path row's slot can be another path row's destination)
    stage: Buffer,
    pend: Option<TPend>,
}

impl Tree {
    /// Forgets the pass awaiting its commit (`Verify::clear`).
    pub(super) fn forget(&mut self) {
        self.pend = None;
    }
}

/// A tree pass between verify and commit.
#[derive(Clone, Debug)]
struct TPend {
    pos0: usize,
    ctx0: Vec<i64>,
    ids: Vec<u32>,
    shape: TreeShape,
    par0: usize,
}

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
        insts.push(sp("kTIdxScore").instance(&t_tscore()));
        insts.push(sp("kTIdxTopk").instance(&t_ttopk()));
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
        let tr = Tree { tape, conv, kgt, ple, pr: g.buffer((TMAX + 1) * 4)?, stage, pend: None };
        let v = self.vf.as_mut().unwrap();
        v.k.extend(&self.gpu, &insts)?;
        v.tree = Some(tr);
        eprintln!("tree verify pass: kernels + buffers in {:.1} s", t0.elapsed().as_secs_f64());
        Ok(())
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
    pub(super) fn tple(&self, enc: &Recorder, p: &PleW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let a = &self.act;
        let s = k.s;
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
        for r in 0..s {
            let o = r * HC * 2;
            let args = [
                Arg::from(&a.ple[k.par]),
                Arg::from(&tr.ple),
                at(&v.gvn, o),
                at(&v.gv, o),
                self.wa(p.conv_w),
                at(&v.hx, o),
                self.vprm(r),
                at(&v.hx, o),
                at(&tr.ple, r * st),
            ];
            self.vd(enc, "kTPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            enc.barrier();
        }
        Ok(())
    }

    /// DeltaNet layer `li` of the tree rows (kTDeltaStep)
    pub(super) fn tlin(&self, enc: &Recorder, li: usize, w: &LinW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let s = k.s;
        self.vqmv(enc, &w.qkvz, self.qw(&w.qkvz), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let conv = ls.conv.as_ref().unwrap();
        let st = ls.st.as_ref().unwrap();
        let args = [
            Arg::from(&v.qkvz),
            Arg::from(&v.ba),
            Arg::from(&conv[k.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&self.act.dprm),
            Arg::from(&v.prm),
            Arg::from(&v.hout),
            Arg::from(tr.tape[li].as_ref().unwrap()),
            Arg::from(tr.conv[li].as_ref().unwrap()),
        ];
        self.vd(enc, "kTDeltaStep", &t_vdelta(s), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        self.vinject(enc, &w.out, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    /// Attention layer `li` of the tree rows: every row's keys through its token list (kTIdxTopk), SPARSE kSdpa
    pub(super) fn tattn(&self, enc: &Recorder, li: usize, w: &AttnW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let s = k.s;
        let cap = self.capacity;
        self.vqmv(enc, &w.q, self.qw(&w.q), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let [kc, vc, ik, kg, pt] = self.kv_args(ls);
        let kgt = Arg::from(tr.kgt[li].as_ref().unwrap());
        let tprep = self.t_tprep(cap);
        for r in 0..s {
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
        for r in 0..s {
            let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), kgt];
            self.vd(enc, "kTIdxGroupKey", &[("ID", i(128)), ("RD", i(64))], &args, [32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        let scs = (cap / 4) * 4;
        let tks = (KG * 4 + 4) * 4;
        for r in 0..s {
            let args = [at(&v.iq, r * 512 * 2), kg, kgt, self.vprm(r), self.fc(3), pt, at(&v.sc, r * scs)];
            let grid = [(cap / 4).div_ceil(8) * 256, 1, 1];
            self.vd(enc, "kTIdxScore", &t_tscore(), &args, grid, [256, 1, 1])?;
        }
        enc.barrier();
        for r in 0..s {
            let args = [at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)];
            self.vd(enc, "kTIdxTopk", &t_ttopk(), &args, [1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        let tsd = super::super::t_sdpa(cap, true, self.kv);
        for r in 0..s {
            let args = [
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                at(&v.qg, r * 8192 * 2),
                at(&v.toks, r * tks),
                self.vprm(r),
                self.fc(1),
                pt,
                at(&v.og, r * 4096 * 2),
            ];
            self.d(enc, "kSdpa", &tsd, &args, [16 * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    /// Tree verify: row r consumes `ids[r]` after its path's tokens (`parents[r]`: the row's parent, -1 for row 0 =
    /// the root, the last emitted token); returns the greedy token after every row (the engine's guards applied as
    /// in plain decoding after that path). The engine position does not move until [`Engine::spec_commit_tree`].
    pub fn spec_verify_tree(&mut self, ids: &[u32], parents: &[i32]) -> Result<Vec<u32>> {
        self.enable_tree()?;
        let shape = TreeShape::new(parents)?;
        let s = ids.len();
        if s != shape.rows() {
            return Err(Error(format!("tree verify: {s} ids, {} parents", shape.rows())));
        }
        if self.tier.is_some() || self.long.is_some() {
            return Err(Error("tree verify: not for tiered / beyond-RAM sequences".into()));
        }
        {
            let v = self.vf.as_ref().unwrap();
            if v.log.is_some() || v.tree.as_ref().unwrap().pend.is_some() {
                return Err(Error("verify without commit".into()));
            }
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
        let n1 = self.cfg.ngram - 1;
        // the guards of every row after its path's drafts (rows >= 1 on it)
        let paths: Vec<Vec<usize>> = shape.path.iter().map(|p| p[1..].to_vec()).collect();
        self.penalty_tree(ids, &paths);
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: no pass is running; the pending commit command buffers (Engine::pending_copy) do not touch emb
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            v.memb.rows(ids, H, emb, |m, o| weights::read_embeddings(&self.st, m, H, o))?;
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            // n-gram context of row r: the last n - 1 tokens before it on its path
            let rows: Vec<(Vec<i64>, u32)> = (0..s)
                .map(|r| {
                    let mut h: Vec<i64> = ctx0.clone();
                    h.extend(shape.path[r][..shape.depth[r]].iter().map(|&a| ids[a] as i64));
                    (h[h.len() - n1..].to_vec(), ids[r])
                })
                .collect();
            let e = self.ngram.lookup_rows::<f32>(&rows)?;
            let v = self.vf.as_ref().unwrap();
            // SAFETY: no pass is running; the pending commit command buffers do not touch ng
            let dst = unsafe { v.ng.as_mut_slice::<u16>() };
            for (d, x) in dst.iter_mut().zip(e) {
                *d = f32_to_f16(x);
            }
        }
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: no pass is running; the pending commit command buffers do not touch prm
            let prm = unsafe { v.prm.as_mut_slice::<i32>() };
            let gc = pos0 / 4;
            for r in 0..s {
                let d = shape.depth[r];
                let path = &shape.path[r];
                let pos = pos0 + d;
                let t_ = pos + 1;
                let ng = t_ / 4;
                let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
                let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
                // logical position q -> the slot (ring row) that holds it on this path
                let slot = |q: usize| if q < pos0 { q } else { pos0 + path[q - pos0] };
                let o = r * PI;
                let p = &mut prm[o..o + PI];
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
                    shape.parent[r],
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
        let block = s > SMAX || s >= self.block_min;
        let grouped = s >= self.grouped_min.max(2);
        let key = VKey { slot: self.selected(), s, par: self.par, pmod: 0, sparse_from: 0, block, grouped, tree: true };
        if !self.vf.as_ref().unwrap().lists.contains_key(&key) {
            let rec = Recorder::default();
            let v = self.vf.as_ref().unwrap();
            v.merged.set(block);
            let r = self.encode_verify(&rec, key);
            self.vf.as_ref().unwrap().merged.set(false);
            r?;
            let cmds = rec.finish();
            let icb = self.gpu.make_icb(&cmds)?;
            let v = self.vf.as_mut().unwrap();
            v.icbs.insert(key, icb);
            v.lists.insert(key, cmds);
        }
        let v = self.vf.as_ref().unwrap();
        let list = &v.lists[&key];
        let icb = v.icbs.get(&key);
        self.gpu.run_concurrent(|enc| {
            match icb {
                Some(i) => enc.execute_icb(i),
                None => enc.replay(list),
            }
            Ok(())
        })?;
        let v = self.vf.as_ref().unwrap();
        let out = v.out.to_vec::<i32>();
        let toks: Vec<u32> = (0..s).map(|r| out[2 * r + 1] as u32).collect();
        let par0 = self.par;
        let v = self.vf.as_mut().unwrap();
        v.last_rows = s;
        v.last_key = Some(key);
        v.tree.as_mut().unwrap().pend = Some(TPend { pos0, ctx0, ids: ids.to_vec(), shape, par0 });
        self.bus_src = BusSrc::Verify(s);
        self.bus_pos = pos0;
        Ok(toks)
    }

    /// Keeps the root path `path` (rows 0 = root, then one row per depth, each the child of the one before) of the
    /// pending tree pass: the context becomes the context before the pass + the path's tokens. Afterwards the
    /// captured features and bus rows of the path are rows 0..path.len() ([`Engine::spec_features`]).
    pub fn spec_commit_tree(&mut self, path: &[usize]) -> Result<()> {
        let p = {
            let tr =
                self.vf.as_mut().and_then(|v| v.tree.as_mut()).ok_or_else(|| Error("commit without verify".into()))?;
            tr.pend.take().ok_or_else(|| Error("commit without verify".into()))?
        };
        if !p.shape.is_path(path) {
            return Err(Error(format!("tree commit: {path:?} is not a root path of the pass")));
        }
        self.settle()?;
        let keep = path.len();
        let pos0 = p.pos0;
        let last = *path.last().unwrap();
        let par = p.par0 ^ (keep & 1);
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        // DeltaNet: fold the path's tape rows into the committed states
        {
            // SAFETY: GPU idle: settled above, and the tree pass itself was waited for
            let pr = unsafe { tr.pr.as_mut_slice::<i32>() };
            pr[0] = keep as i32;
            for (d, &r) in path.iter().enumerate() {
                pr[1 + d] = r as i32;
            }
        }
        let fold = v.k.get("kTDeltaFold", &t_fold())?;
        let pf = self.gpu.submit_concurrent(|enc| {
            for (li, ls) in self.state.iter().enumerate() {
                if let (Some(st), Some(tape)) = (&ls.st, &tr.tape[li]) {
                    enc.dispatch(
                        fold,
                        &[Arg::from(tape), Arg::from(&tr.pr), Arg::from(st)],
                        [32 * 1024, 1, 1],
                        [1024, 1, 1],
                    )?;
                }
            }
            Ok(())
        })?;
        self.pending_copy.borrow_mut().push(pf);
        let mut copies: Vec<(Arg, Arg, usize)> = Vec::new();
        // moves within a buffer, through the stage (one row's source can be another's destination)
        let mut moves: Vec<(Arg, Arg, usize)> = Vec::new();
        for (li, ls) in self.state.iter().enumerate() {
            if let (Some(conv), Some(cs)) = (&ls.conv, &tr.conv[li]) {
                let n = conv[0].len();
                copies.push((at(cs, last * n), Arg::from(&conv[par]), n));
            }
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            let n = 9 * HC * 2;
            copies.push((at(&tr.ple, last * n), Arg::from(&self.act.ple[par]), n));
        }
        // K / V and raw indexer key rows of the path rows that are not at their depth's slot
        let tab = &self.kvp.tabs[self.slot];
        let lp = self.kvp.lp;
        let krow = |q: usize| -> usize {
            if lp == 0 {
                q
            } else {
                ((tab[q >> lp] as usize) << lp) | (q & ((1 << lp) - 1))
            }
        };
        let kgrp = |g: usize| -> usize {
            if lp == 0 {
                g
            } else {
                ((tab[g >> (lp - 2)] as usize) << (lp - 2)) | (g & ((1 << (lp - 2)) - 1))
            }
        };
        let kq = self.kv.kq();
        let row = if kq == 0 { 2 * 256 } else { 256 + 2 * (256 / kq) };
        let cap = self.capacity;
        let ring = crate::kv::IK_RING;
        let iko = self.ik_offset();
        let gc = pos0 / 4;
        for (li, ls) in self.state.iter().enumerate() {
            let (Some(kc), Some(vc), Some(ik), Some(kg), Some(kgt)) = (&ls.kc, &ls.vc, &ls.ik, &ls.kg, &tr.kgt[li])
            else {
                continue;
            };
            for (d, &r) in path.iter().enumerate() {
                if r == d {
                    continue;
                }
                let (src, dst) = (krow(pos0 + r), krow(pos0 + d));
                for j in 0..2 {
                    for c in [kc, vc] {
                        moves.push((at(c, (j * cap + src) * row), at(c, (j * cap + dst) * row), row));
                    }
                }
                let (rs, rd) = ((pos0 + r) & (ring - 1), (pos0 + d) & (ring - 1));
                moves.push((at(ik, iko + rs * 256), at(ik, iko + rd * 256), 256));
            }
            // group keys completed on the path
            for j in 0..4 {
                let dd = 4 * (gc + j) + 3 - pos0;
                if dd < keep {
                    copies.push((at(kgt, path[dd] * 256), at(kg, kgrp(gc + j) * 256), 256));
                }
            }
        }
        // features and bus rows of the path to rows 0..keep
        for (d, &r) in path.iter().enumerate() {
            if r == d {
                continue;
            }
            if let Some(f) = &v.feat {
                let n = crate::dflash::FEAT * 2;
                moves.push((at(f, r * n), at(f, d * n), n));
            }
            moves.push((at(&v.hx, r * HC * 2), at(&v.hx, d * HC * 2), HC * 2));
        }
        // sources to the stage first (with the other copies), then the stage to the destinations: the queue runs
        // the second command buffer after the first
        let mut back = Vec::with_capacity(moves.len());
        let mut o = 0;
        for &(src, dst, n) in &moves {
            copies.push((src, at(&tr.stage, o), n));
            back.push((at(&tr.stage, o), dst, n));
            o += n;
        }
        if !copies.is_empty() {
            let pc = self.gpu.copy_submit(&copies)?;
            self.pending_copy.borrow_mut().push(pc);
        }
        if !back.is_empty() {
            let pc = self.gpu.copy_submit(&back)?;
            self.pending_copy.borrow_mut().push(pc);
        }
        let mut h: Vec<i64> = p.ctx0.clone();
        h.extend(path.iter().map(|&r| p.ids[r] as i64));
        let n1 = self.cfg.ngram - 1;
        self.ngram.ctx = h[h.len().saturating_sub(n1)..].to_vec();
        self.pos = pos0 + keep;
        self.par = par;
        Ok(())
    }
}

fn t_fold() -> TA {
    vec![("NV", i(32)), ("DK", i(128)), ("DV", i(128))]
}
fn t_tscore() -> TA {
    vec![("ID", i(128)), ("IH", i(4)), ("KG", i(KG as i64)), super::super::t_lp()]
}
fn t_ttopk() -> TA {
    vec![("KG", i(KG as i64)), super::super::t_lp()]
}
