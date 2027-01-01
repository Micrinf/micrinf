//! Muse Glimmer on one NVIDIA GPU: opening (the memory fit decides the context), prefill in chunks, plain decode steps
//! (one CUDA graph), and speculative cycles with the DFlash2 draft: a tree of up to 16 rows (and prompt lookup chains)
//! verified in one pass (a CUDA graph per row count, within a memory budget), the greedy walk, the kept rows moved into
//! place. The output is the target's own: greedy cycles emit exactly the tokens plain greedy decoding would, sampled
//! cycles (speculative sampling) tokens distributed as plain sampling draws them.
use std::path::{Path, PathBuf};
use std::time::Instant;

use micrinf_engine_common::model::muse as m;

use crate::cuda::{Graph, Stream};
use crate::muse::draft::{self, Draft};
use crate::muse::gpu::Gpu;
use crate::muse::model::{Bufs, Model, Scalars, GLOBAL_TOKEN_BYTES, HEAD_ROWS, TREE_W};
use crate::muse::params::HeadP;
use crate::muse::sample::{Sampler, BANS};
use crate::muse::state::Saved;
use crate::muse::tree::{self, AcceptModel, Cost, Lookup, Rows};
use crate::muse::weights::{check_config, Arena, Weights, CUDA_DIR};
use crate::util::{Error, Result};

/// Device memory kept free beyond the arena (the driver, graphs, cuBLAS-free kernels' launches).
const MARGIN: usize = 64 << 20;
/// Verify graphs are captured while this much device memory stays free after the capture.
const GRAPH_SAFE: usize = 32 << 20;

/// What to open.
pub struct Opts {
    pub dir: PathBuf,
    /// the context (global KV slots)
    pub capacity: usize,
    /// `capacity` is a default: take less when the GPU holds less
    pub capacity_auto: bool,
    /// the DFlash2 draft's folder (speculative decoding; None: off)
    pub draft: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Eos,
    Length,
    Cancelled,
    Loop,
}

/// Speculative decoding of a generation: verify cycles, drafted rows, accepted rows, seconds of each stage.
#[derive(Debug, Clone, Default)]
pub struct Spec {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_s: f64,
    pub verify_s: f64,
}

pub struct Engine {
    pub md: Model,
    pub draft: Option<Draft>,
    /// the tokens in the cache (positions 0 .. len)
    pub tokens: Vec<u32>,
    pub eos: Vec<u32>,
    decode: Option<Graph>,
    verify: Vec<Option<Graph>>,
    verify_uses: [u32; HEAD_ROWS + 1],
    verify_off: [bool; HEAD_ROWS + 1],
    graph_bytes: usize,
    pub acc: AcceptModel,
    cost: Cost,
    ban: u64,
    ban_n: u64,
    logits: Vec<f32>,
    /// the device allocation every address above points into (freed with the engine)
    _arena: Arena,
}

fn eos_of(dir: &Path) -> Vec<u32> {
    let read = |f: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(dir.join(f)).ok()?).ok()
    };
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        match v {
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            v => v.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        }
    };
    let gen = read("generation_config.json").map(|g| ids(&g["eos_token_id"])).unwrap_or_default();
    if !gen.is_empty() {
        return gen;
    }
    read("config.json").map(|c| ids(&c["text_config"]["eos_token_id"])).unwrap_or_default()
}

impl Engine {
    /// Loads the model of `o.dir`; the context is `o.capacity` tokens (less with `capacity_auto` when the GPU holds less).
    pub fn open(o: &Opts) -> Result<Engine> {
        let t0 = Instant::now();
        check_config(&o.dir)?;
        let sc = Scalars::load(&o.dir)?;
        let gpu = Gpu::open()?;
        let (free, total) = gpu.cuda.mem_info()?;
        let plan = Plan::new(&o.dir, o.draft.as_deref(), free, total)?;
        let cap = if o.capacity_auto { o.capacity.min(plan.room) } else { o.capacity };
        if cap < 256 || cap > plan.room {
            return Err(Error(plan.short(o.capacity)));
        }
        let used = plan.size(cap)?;
        let mut ar = Arena::filling(used)?;
        let (w, b, kv, mut draft, ban, ban_n) = plan.place(&mut ar, cap)?;
        let chunk = plan.chunk;
        eprintln!(
            "Muse Glimmer on {}: {} matrices from the CUDA pack, {} from the base model; context {cap} tokens; {:.2} GB on the \
             GPU ({:.2} GB free before); loaded in {:.1} s",
            gpu.cuda.name,
            w.from_pack,
            w.from_base,
            used as f64 / 1e9,
            free as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        if let Some(d) = &draft {
            eprintln!("DFlash2 draft resident ({} matrices re-encoded for CUDA)", d.mapped);
        }
        let mut md = Model::new(gpu, w, b, kv, cap, chunk, sc);
        md.feat = draft.as_mut().map(|d| d.feat);
        Ok(Engine {
            md,
            draft,
            tokens: Vec::new(),
            eos: eos_of(&o.dir),
            decode: None,
            verify: (0..=HEAD_ROWS).map(|_| None).collect(),
            verify_uses: [0; HEAD_ROWS + 1],
            verify_off: [false; HEAD_ROWS + 1],
            graph_bytes: 8 << 20,
            acc: AcceptModel::default(),
            cost: Cost::default(),
            ban,
            ban_n,
            logits: Vec::new(),
            _arena: ar,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.md.cap
    }
    fn stream(&self) -> &Stream {
        self.md.gpu.stream(0)
    }

    /// Uploads the sampler's banned tokens when they changed.
    fn bans(&self, s: &mut Sampler) -> Result<()> {
        if s.ban_changed {
            // (ids past the vocabulary are nothing to ban; the kernel writes at the ids it gets)
            let ids: Vec<i32> =
                s.banned().iter().filter(|&&t| (t as usize) < m::VOCAB).take(BANS).map(|&t| t as i32).collect();
            crate::cuda::copy_h2d(self.ban, crate::util::as_bytes(&ids))?;
            crate::cuda::copy_h2d(self.ban_n, &(ids.len() as i32).to_le_bytes())?;
            s.ban_changed = false;
        }
        Ok(())
    }

    /// The head of rows `first ..` of the last pass, the bans, the greedy picks -> b.next.
    fn head_pick(&mut self, first: usize, n: usize) -> Result<()> {
        self.md.head(first, n)?;
        let p = HeadP {
            logits: self.md.b.logits,
            out: self.ban,
            step: self.ban_n,
            vocab: m::VOCAB as i32,
            ..Default::default()
        };
        self.md.gpu.run("muse_head_ban", [n as u32, 1, 1], 256, 0, 0, &p)?;
        self.md.argmax(n, self.md.b.next)
    }

    /// The token of row `row` of the last head call: the GPU's pick, or the sampler's from the row's logits.
    fn pick(&mut self, row: usize, s: &mut Sampler) -> Result<u32> {
        let st = self.md.gpu.stream(0);
        if s.on_gpu() {
            let mut t = 0i32;
            st.d2h(&mut t as *mut i32 as *mut u8, self.md.b.next + (row * 4) as u64, 4)?;
            st.sync()?;
            return Ok(t as u32);
        }
        self.logits.resize(m::VOCAB, 0.0);
        st.d2h(self.logits.as_mut_ptr() as *mut u8, self.md.b.logits + (row * m::VOCAB * 4) as u64, m::VOCAB * 4)?;
        st.sync()?;
        Ok(s.pick(&self.logits))
    }

    /// One prefill pass of `ids` (at most `chunk`) at the cache's end; with the draft, its context rows too.
    pub fn prefill_chunk(&mut self, ids: &[u32]) -> Result<()> {
        let n = ids.len();
        if n == 0 || n > self.md.chunk {
            return Err(Error(format!("prefill pass of {n} rows")));
        }
        let pos = self.len();
        let v: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        self.stream().h2d(self.md.b.ids, v.as_ptr() as *const u8, n * 4)?;
        self.md.set_pos(pos)?;
        self.md.capture = self.draft.is_some();
        self.md.tree = false;
        let r = self.md.forward(n);
        self.md.capture = false;
        r?;
        if let Some(d) = &self.draft {
            d.push_context(&self.md, n, pos)?;
        }
        // (the copy of `v` must land before it is dropped)
        self.stream().sync()?;
        self.tokens.extend_from_slice(ids);
        Ok(())
    }

    /// The first token after a prefill whose last pass had `rows` rows.
    pub fn first_token(&mut self, rows: usize, s: &mut Sampler) -> Result<u32> {
        self.bans(s)?;
        self.head_pick(rows - 1, 1)?;
        self.pick(0, s)
    }

    /// One plain decode step: `tok` enters the cache, the next token comes out.
    pub fn step(&mut self, tok: u32, s: &mut Sampler) -> Result<u32> {
        if self.len() + 1 > self.md.cap {
            return Err(Error("the context is full".into()));
        }
        self.bans(s)?;
        let st = self.md.gpu.stream(0);
        let t = tok as i32;
        st.h2d(self.md.b.ids, &t as *const i32 as *const u8, 4)?;
        self.md.set_pos(self.len())?;
        if self.decode.is_none() {
            st.begin_capture()?;
            self.md.capture = self.draft.is_some();
            self.md.tree = false;
            let r = self.md.forward(1).and_then(|_| self.head_pick(0, 1));
            self.md.capture = false;
            let g = self.md.gpu.stream(0).end_capture();
            r?;
            self.decode = Some(g?);
        }
        self.decode.as_ref().expect("captured above").launch(self.md.gpu.stream(0))?;
        if let Some(d) = &self.draft {
            d.push_context(&self.md, 1, self.len())?;
        }
        let next = self.pick(0, s)?;
        self.tokens.push(tok);
        Ok(next)
    }

    /// The verify pass of `rows` (a tree; its table in b.tree) at the cache's end: the target's token after each row.
    fn verify_pass(&mut self, rows: &Rows, s: &mut Sampler) -> Result<Vec<u32>> {
        let n = rows.len();
        self.bans(s)?;
        let st = self.md.gpu.stream(0);
        let table = rows.table(TREE_W);
        let ids: Vec<i32> = rows.tok.iter().map(|&t| t as i32).collect();
        st.h2d(self.md.b.tree, table.as_ptr() as *const u8, table.len() * 4)?;
        st.h2d(self.md.b.ids, ids.as_ptr() as *const u8, n * 4)?;
        self.md.set_pos(self.len())?;
        let use_graph = self.verify_graph(n)?;
        if use_graph {
            self.verify[n].as_ref().expect("captured").launch(self.md.gpu.stream(0))?;
        } else {
            self.verify_kernels(n)?;
        }
        let mut out = vec![0i32; n];
        let st = self.md.gpu.stream(0);
        st.d2h(out.as_mut_ptr() as *mut u8, self.md.b.next, n * 4)?;
        st.sync()?;
        Ok(out.into_iter().map(|t| t as u32).collect())
    }

    fn verify_kernels(&mut self, n: usize) -> Result<()> {
        self.md.capture = self.draft.is_some();
        self.md.tree = true;
        let r = self.md.forward(n).and_then(|_| self.head_pick(0, n));
        self.md.capture = false;
        self.md.tree = false;
        r
    }

    /// Whether the verify pass of `n` rows runs as a graph: captured at its second use, while GRAPH_SAFE bytes stay free.
    fn verify_graph(&mut self, n: usize) -> Result<bool> {
        if self.verify[n].is_some() {
            return Ok(true);
        }
        if self.verify_off[n] {
            return Ok(false);
        }
        self.verify_uses[n] += 1;
        if self.verify_uses[n] < 2 {
            return Ok(false);
        }
        let (free0, _) = self.md.gpu.cuda.mem_info()?;
        if free0.saturating_sub(self.graph_bytes) < GRAPH_SAFE {
            self.verify_off[n] = true;
            return Ok(false);
        }
        let st = self.md.gpu.stream(0);
        st.begin_capture()?;
        let r = self.verify_kernels(n);
        let g = self.md.gpu.stream(0).end_capture();
        r?;
        match g {
            Ok(g) => {
                let (free1, _) = self.md.gpu.cuda.mem_info()?;
                self.graph_bytes = self.graph_bytes.max(free0.saturating_sub(free1));
                self.verify[n] = Some(g);
                Ok(true)
            }
            // (no memory left for the graph: the same kernels on the stream)
            Err(_) => {
                self.verify_off[n] = true;
                Ok(false)
            }
        }
    }

    /// One speculative cycle after `anchor` (the last emitted token, not yet in the cache): the tokens it emits, in order
    /// (the accepted drafts, then the target's next token); None when the context has no room left.
    pub fn cycle(
        &mut self,
        anchor: u32,
        s: &mut Sampler,
        lookup: &mut Lookup,
        spec: &mut Spec,
    ) -> Result<Option<Vec<u32>>> {
        let pos = self.len();
        let maxr = tree::MAX_ROWS.min(self.md.cap.saturating_sub(pos));
        if maxr < 1 {
            return Ok(None);
        }
        let t0 = Instant::now();
        let chain = if maxr > 1 { lookup.chain(tree::CHAIN_DEPTH.min(maxr - 1)) } else { Vec::new() };
        // a lookup chain that would fill three quarters of the pass alone is taken without the draft's proposal
        let fills = chain.len() + 1 >= (3 * maxr).div_ceil(4) && self.acc.p_chain() >= 0.75;
        let rows = match self.draft.as_mut() {
            Some(d) if maxr > 1 && !fills => {
                let kd = crate::muse::draft::MAX_DRAFTS.min(maxr - 1);
                d.propose(&self.md, anchor, pos, kd)?;
                let mut scores = |prev: u32, depth: usize| -> Option<(Vec<u32>, Vec<f32>)> {
                    if depth >= kd {
                        return None;
                    }
                    let mut o = [0f32; 16];
                    d.edge_scores(prev, depth, &mut o);
                    let toks = d.cand_i[depth * 16..depth * 16 + 16].iter().map(|&t| t as u32).collect();
                    Some((toks, o.to_vec()))
                };
                let nodes = tree::grow(&mut scores, anchor, &self.acc, maxr, &chain);
                tree::rows_of(&nodes, tree::choose_rows(&nodes, &self.cost, true))
            }
            _ => tree::chain_rows(anchor, &chain),
        };
        let t1 = Instant::now();
        let greedy = self.verify_pass(&rows, s)?;
        // the target's token after each row of the path: the GPU's argmax, or the sampler's from the rows' logits (their
        // branch's history; sampled: speculative sampling's walk)
        let (path, target) = if s.on_gpu_rows(&rows.tok[1..]) {
            (tree::walk(&rows, &greedy), greedy)
        } else {
            let mut target = vec![u32::MAX; rows.len()];
            let mut logits = vec![0f32; m::VOCAB];
            let st = self.md.gpu.stream(0);
            let base = self.md.b.logits;
            let row_logits = |r: usize, l: &mut Vec<f32>| -> Result<()> {
                st.d2h(l.as_mut_ptr() as *mut u8, base + (r * m::VOCAB * 4) as u64, m::VOCAB * 4)?;
                st.sync()
            };
            let path = if s.greedy() {
                let mut path = vec![0usize];
                loop {
                    let row = *path.last().expect("the root");
                    row_logits(row, &mut logits)?;
                    let tok = s.pick_after(&logits, &rows.branch(row));
                    target[row] = tok;
                    match rows.children(row).find(|&c| rows.tok[c] == tok) {
                        Some(c) => path.push(c),
                        None => break path,
                    }
                }
            } else {
                // (the walk takes one number per child tried and one for the last token: drawn first)
                let us: Vec<f64> = (0..2 * HEAD_ROWS + 2).map(|_| s.uniform()).collect();
                let mut err = None;
                let sampler: &Sampler = s;
                let mut dist = |r: usize| {
                    if let Err(e) = row_logits(r, &mut logits) {
                        err = Some(e);
                    }
                    sampler.dist_after(&logits, &rows.branch(r))
                };
                let mut k = 0;
                let mut u = || {
                    k += 1;
                    us.get(k - 1).copied().unwrap_or(0.5)
                };
                let (path, out) = tree::walk_sampled(&rows, &mut dist, &mut u);
                if let Some(e) = err {
                    return Err(e);
                }
                for (&r, &t) in path.iter().zip(&out) {
                    target[r] = t;
                }
                path
            };
            (path, target)
        };
        let a = path.len() - 1;
        let next = target[*path.last().expect("the root")];
        for &row in &path {
            for &(t, q) in &rows.kids[row] {
                self.acc.observe(rows.depth[row] + 1, q, t == target[row]);
            }
            if rows.chain_tok[row] >= 0 {
                self.acc.observe_chain(rows.chain_tok[row] == target[row] as i64);
            }
        }
        if path.iter().enumerate().any(|(j, &r)| r != j) {
            // moves[0] = kept rows, moves[j] = the row kept at depth j
            let mut mv = [0i32; HEAD_ROWS + 1];
            mv[0] = (a + 1) as i32;
            for j in 1..=a {
                mv[j] = path[j] as i32;
            }
            let st = self.md.gpu.stream(0);
            st.h2d(self.md.b.moves, mv.as_ptr() as *const u8, (a + 1) * 4)?;
            self.md.commit_tree()?;
            st.sync()?;
        }
        if let Some(d) = &self.draft {
            d.push_context(&self.md, a + 1, pos)?;
        }
        self.stream().sync()?;
        spec.cycles += 1;
        spec.drafted += rows.len() - 1;
        spec.accepted += a;
        spec.draft_s += (t1 - t0).as_secs_f64();
        spec.verify_s += t1.elapsed().as_secs_f64();
        self.tokens.extend(path.iter().map(|&r| rows.tok[r]));
        let mut out: Vec<u32> = path[1..].iter().map(|&r| rows.tok[r]).collect();
        out.push(next);
        Ok(Some(out))
    }

    /// Drops the cache's tokens after the first `n` (their rows stay, unread, until written again).
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
    }

    /// The sliding layers' rings and the draft's context ring, and the tokens (the state a snapshot keeps; the global
    /// rows of the kept positions stay in the cache while nothing overwrites them).
    pub fn save(&self, globals: bool) -> Result<Saved> {
        Saved::take(self, globals)
    }

    pub fn restore(&mut self, s: &Saved) -> Result<()> {
        s.put(self)
    }

    /// A fresh conversation: nothing in the cache, the draft's acceptance learned anew.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.acc = AcceptModel::default();
    }
}

impl Drop for Engine {
    /// The queued work ends first, then the graphs go (before the kernels' module with the device, `md`), the device
    /// allocation last (`_arena`, declared last).
    fn drop(&mut self) {
        let _ = self.md.gpu.sync();
        self.decode = None;
        self.verify.clear();
        self.draft = None;
    }
}

/// How the model fits a GPU: the rows of a prefill pass, the draft, the bytes without the global KV, the context the
/// free memory leaves room for.
pub struct Plan {
    dir: PathBuf,
    pub chunk: usize,
    draft: Option<PathBuf>,
    map: Option<PathBuf>,
    pub fixed: usize,
    pub room: usize,
    free: usize,
}

type Placed = (Weights, Bufs, Vec<crate::muse::model::KvLayer>, Option<Draft>, u64, u64);

impl Plan {
    /// The plan for `dir` on a GPU with `free` of `total` bytes, with the DFlash2 draft of folder `draft` (checked: an
    /// unusable folder is an error). The CUDA edition's re-encodes (`cuda/draft/`) are those of the model's own draft.
    pub fn new(dir: &Path, draft: Option<&Path>, free: usize, total: usize) -> Result<Plan> {
        if let Some(d) = draft {
            draft::check_dir(d)?;
        }
        let own = |d: &Path| d.canonicalize().ok().is_some_and(|c| Some(c) == dir.join("dflash2").canonicalize().ok());
        let map = dir.join(CUDA_DIR).join("draft");
        let map = (map.is_dir() && draft.is_some_and(own)).then_some(map);
        let draft = draft.map(Path::to_path_buf);
        // rows of a prefill pass: 128 beside the draft on GPUs of less than 12 GiB (the activations and the rings), else 256
        let chunk = if draft.is_some() && total < 12 << 30 { 128 } else { 256 };
        let mut p = Plan { dir: dir.to_path_buf(), chunk, draft, map, fixed: 0, room: 0, free };
        p.fixed = p.size(0)?;
        p.room = free.saturating_sub(MARGIN + p.fixed) / GLOBAL_TOKEN_BYTES / 256 * 256;
        Ok(p)
    }

    /// Places everything for a context of `cap` tokens (a counting arena only sizes it).
    fn place(&self, ar: &mut Arena, cap: usize) -> Result<Placed> {
        let w = Weights::load(ar, &self.dir)?;
        let (b, kv) = Bufs::place(ar, self.chunk, cap, self.draft.is_some(), &w)?;
        let d = match &self.draft {
            Some(dd) => Some(Draft::load(ar, dd, self.map.as_deref(), self.chunk)?),
            None => None,
        };
        let ban = ar.zeroed(BANS * 4)?;
        let ban_n = ar.zeroed(4)?;
        Ok((w, b, kv, d, ban, ban_n))
    }

    /// Device bytes at a context of `cap` tokens.
    pub fn size(&self, cap: usize) -> Result<usize> {
        let mut ar = Arena::counting();
        self.place(&mut ar, cap)?;
        Ok(ar.used)
    }

    /// Why a context of `cap` tokens does not fit.
    pub fn short(&self, cap: usize) -> String {
        format!(
            "Muse Glimmer does not fit this GPU with a context of {cap} tokens: the weights and buffers take {:.2} GB of {:.2} \
             GB free, which leaves room for {} tokens{}",
            self.fixed as f64 / 1e9,
            self.free as f64 / 1e9,
            self.room,
            if self.draft.is_some() { " (with the DFlash2 draft; --speculate off frees its memory)" } else { "" }
        )
    }
}

/// The default context on this GPU (the server without --max-context): the family's default, or what fits beside the
/// draft of folder `draft` (None: no draft).
pub fn default_context(dir: &Path, draft: Option<&Path>, default: usize) -> (usize, String) {
    let Ok((free, total)) = crate::cuda::device_memory() else { return (default, "no CUDA device".into()) };
    match Plan::new(dir, draft, free, total) {
        Ok(p) if p.room >= 256 => (
            default.min(p.room),
            format!(
                "Muse Glimmer: {:.2} GB of weights and buffers, room for {} tokens of context",
                p.fixed as f64 / 1e9,
                p.room
            ),
        ),
        Ok(p) => (default, p.short(default)),
        Err(e) => (default, e.0),
    }
}

/// The server's start-up check of a context of `cap` tokens beside the draft of folder `draft`: Err(why) when it does not
/// fit (or the draft folder is unusable).
pub fn preflight(dir: &Path, draft: Option<&Path>, cap: usize) -> std::result::Result<Option<String>, String> {
    let Ok((free, total)) = crate::cuda::device_memory() else { return Ok(None) };
    let p = Plan::new(dir, draft, free, total).map_err(|e| e.0)?;
    if cap > p.room {
        return Err(p.short(cap));
    }
    Ok(Some(format!(
        "Muse Glimmer: context {cap} of the {} that fit; {:.2} GB of weights and buffers",
        p.room,
        p.fixed as f64 / 1e9
    )))
}
