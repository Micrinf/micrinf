//! The target's forward pass on the GPU: the KV cache (bf16 rings of `WINDOW + chunk` slots for the sliding layers, INT8
//! rows with fp16 scales for the global layers), the activation buffers of a pass of up to `chunk` rows, and the kernels of
//! one pass in order. A pass is a prefill chunk, a decode step, or the verify pass of a draft (consecutive rows or a tree).
//! Everything the kernels read that changes between passes (the row ids, the position, a tree's table) is a device input,
//! so a pass can be captured once as a CUDA graph and replayed.
use micrinf_engine_common::model::muse as m;

use crate::muse::gpu::Gpu;
use crate::muse::linear;
use crate::muse::params::{AttnP, EmbedP, HeadP, KvLayerP, NormP, RotP, RowsP};
use crate::muse::weights::{Arena, Lin, Weights};
use crate::util::{Error, Result};

/// Most rows of logits per head call (the largest verify pass).
pub const HEAD_ROWS: usize = 16;
/// Ints per row of a tree's table (depth, then the rows of its ancestors at depth 0 .. depth).
pub const TREE_W: usize = 17;
/// Key runs of the attention of passes of up to 16 rows (one count for all of them: a row gets the same sums in a decode
/// step and in a verify pass), and the runs the partial buffer holds per row.
const SPLITS_FEW: usize = 8;
const SPLITS: usize = 16;
/// Bytes of one token of global KV: 13 layers, K and V, 2 heads, 128 INT8 values and an fp16 scale.
pub const GLOBAL_TOKEN_BYTES: usize = (m::LAYERS / m::GLOBAL_EVERY) * 2 * m::NKV * (m::HD + 2);

/// The scalars of `config.json` the passes use.
#[derive(Clone, Copy, Debug)]
pub struct Scalars {
    pub eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub theta: f32,
}

impl Scalars {
    pub fn load(dir: &std::path::Path) -> Result<Scalars> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let t = &v["text_config"];
        let f = |k: &str| t[k].as_f64().map(|x| x as f32).ok_or_else(|| Error(format!("{}: {k} missing", p.display())));
        let theta = t["layer_rope_theta"].as_array().and_then(|a| a.first()).and_then(|x| x.as_f64()).unwrap_or(0.0);
        Ok(Scalars {
            eps: f("rms_norm_eps")?,
            post_eps: f("post_norm_eps")?,
            qk_scale: f("qk_scale_factor")?,
            out_mult: f("output_multiplier")?,
            softcap: f("final_logit_softcapping")?,
            theta: theta as f32,
        })
    }
}

/// One layer's KV.
#[derive(Clone, Copy, Debug)]
pub struct KvLayer {
    pub k: u64,
    pub v: u64,
    pub ks: u64,
    pub vs: u64,
    pub slots: usize,
    pub int8: bool,
}

impl KvLayer {
    /// Bytes of one slot's K (or V) row and of its scale.
    pub fn row_bytes(&self) -> (usize, usize) {
        if self.int8 {
            (m::HD, 2)
        } else {
            (2 * m::HD, 0)
        }
    }
}

/// The activation buffers (device addresses) of passes of up to `chunk` rows.
pub struct Bufs {
    pub h: [u64; 2],
    pub xr: u64,
    pub amax: u64,
    pub cnt: u64,
    pub proj: u64,
    pub q: u64,
    pub g: u64,
    pub ao: u64,
    pub k: u64,
    pub v: u64,
    pub ffg: u64,
    pub ffu: u64,
    pub xq: u64,
    pub steps: u64,
    pub part: u64,
    pub part_rows: usize,
    pub logits: u64,
    pub ids: u64,
    pub dpos: u64,
    pub next: u64,
    pub tree: u64,
    pub moves: u64,
    /// the layers' KV (the table the tree commit reads)
    pub kvtab: u64,
}

pub struct Model {
    pub gpu: Gpu,
    pub w: Weights,
    pub kv: Vec<KvLayer>,
    pub b: Bufs,
    /// global KV slots (the context)
    pub cap: usize,
    /// most rows of one pass (a prefill chunk)
    pub chunk: usize,
    pub sc: Scalars,
    /// the current residual rows: b.h[hcur]
    hcur: usize,
    /// the rows of the next passes are a tree (its table in b.tree)
    pub tree: bool,
    /// feature rows the passes write the draft's tapped layers to (None: no draft)
    pub feat: Option<u64>,
    /// copy the tapped layers to `feat` in the next passes
    pub capture: bool,
}

/// Bytes of the largest input of a rotation: the MLP's width, or the draft's fc (5 tapped layers).
pub fn widest(draft: bool) -> usize {
    if draft {
        m::FF.max(m::DRAFT_LAYERS * m::H)
    } else {
        m::FF
    }
}

impl Bufs {
    /// Places the buffers and the KV of `cap` global slots; returns the buffers and the layers' KV.
    pub fn place(ar: &mut Arena, chunk: usize, cap: usize, draft: bool, w: &Weights) -> Result<(Bufs, Vec<KvLayer>)> {
        let (qd, kd) = (m::NH * m::HD, m::NKV * m::HD);
        let xw = widest(draft);
        let bf = |ar: &mut Arena, n: usize| ar.take(n * 2);
        let part_rows = chunk.max(HEAD_ROWS * SPLITS);
        let b = Bufs {
            h: [bf(ar, chunk * m::H), bf(ar, chunk * m::H)],
            // (the split rotations run one-row passes only)
            xr: ar.take(xw * 4),
            amax: ar.zeroed(6 * chunk * 4)?,
            cnt: ar.zeroed(6 * chunk * 4)?,
            proj: bf(ar, chunk * m::H),
            q: bf(ar, chunk * qd),
            g: bf(ar, chunk * qd),
            ao: bf(ar, chunk * qd),
            k: bf(ar, chunk * kd),
            v: bf(ar, chunk * kd),
            ffg: bf(ar, chunk * m::FF),
            ffu: bf(ar, chunk * m::FF),
            // (padded slices of the mma kernels read whole n8 tiles: zeroed once, never garbage)
            xq: ar.zeroed(chunk * xw)?,
            steps: ar.zeroed(6 * chunk * 4)?,
            part: ar.take(part_rows * m::NH * (m::HD + 2) * 4),
            part_rows,
            logits: ar.take(HEAD_ROWS * m::VOCAB * 4),
            ids: ar.zeroed(chunk * 4)?,
            dpos: ar.zeroed(4)?,
            next: ar.take(HEAD_ROWS * 4),
            tree: ar.zeroed(HEAD_ROWS * TREE_W * 4)?,
            moves: ar.zeroed((HEAD_ROWS + 1) * 4)?,
            kvtab: ar.take(m::LAYERS * std::mem::size_of::<KvLayerP>()),
        };
        let mut kv = Vec::with_capacity(m::LAYERS);
        for l in &w.layers {
            let (slots, int8) = if l.sliding { (m::WINDOW + chunk, false) } else { (cap, true) };
            let rows = m::NKV * slots;
            let eb = if int8 { 1 } else { 2 };
            let (k, v) = (ar.take(rows * m::HD * eb), ar.take(rows * m::HD * eb));
            let (ks, vs) = if int8 { (ar.take(rows * 2), ar.take(rows * 2)) } else { (0, 0) };
            kv.push(KvLayer { k, v, ks, vs, slots, int8 });
        }
        if ar.fill() {
            let tab: Vec<KvLayerP> = kv
                .iter()
                .map(|l| KvLayerP { k: l.k, v: l.v, ks: l.ks, vs: l.vs, slots: l.slots as i32, int8: l.int8 as i32 })
                .collect();
            crate::cuda::copy_h2d(b.kvtab, crate::util::as_bytes(&tab))?;
        }
        Ok((b, kv))
    }
}

impl Model {
    pub fn new(gpu: Gpu, w: Weights, b: Bufs, kv: Vec<KvLayer>, cap: usize, chunk: usize, sc: Scalars) -> Model {
        Model { gpu, w, kv, b, cap, chunk, sc, hcur: 0, tree: false, feat: None, capture: false }
    }

    fn lin(&self, l: &Lin, out: u64, rows: usize, s: usize) -> Result<()> {
        linear::run(&self.gpu, l, out, false, self.b.xq, self.b.steps, self.chunk, rows, s)
    }

    /// `[h' = h + norm(a) * wpost]` (a given: h' becomes the current rows), then the rotated rms_norm(h') * w -> xq.
    fn norm_rotate(&mut self, a: Option<(u64, u64)>, h: u64, w: u64, signs: u64, rows: usize) -> Result<()> {
        let out = self.b.h[1 - self.hcur];
        let (a, wpost) = a.unwrap_or((0, 0));
        let p = RotP {
            x: h,
            a,
            wpost,
            hout: out,
            w,
            signs,
            xq: self.b.xq,
            steps: self.b.steps,
            xr: self.b.xr,
            amax: self.b.amax,
            cnt: self.b.cnt,
            k: m::H as i32,
            ld: self.chunk as i32,
            mode: 2,
            peps: self.sc.post_eps,
            eps: self.sc.eps,
            ..Default::default()
        };
        // (one row: the 512-column split kernel is faster for the norm; several rows: the warp kernel)
        if rows > 1 {
            self.gpu.run("muse_rotate_warps", [1, rows as u32, 1], 13 * 32, 0, 0, &p)?;
        } else {
            self.gpu.run("muse_rotate_norm_split", [(m::H / 512) as u32, 1, 1], 256, 0, 0, &p)?;
        }
        if a != 0 {
            self.hcur = 1 - self.hcur;
        }
        Ok(())
    }

    /// x' of `x` (or of silu(g) * x) over `k` columns -> xq.
    pub fn rotate(&self, x: u64, g: Option<u64>, signs: u64, k: usize, rows: usize) -> Result<()> {
        let p = RotP {
            x,
            g: g.unwrap_or(0),
            signs,
            xq: self.b.xq,
            steps: self.b.steps,
            xr: self.b.xr,
            amax: self.b.amax,
            cnt: self.b.cnt,
            k: k as i32,
            ld: self.chunk as i32,
            mode: g.is_some() as i32,
            ..Default::default()
        };
        // (one row with silu: the split kernel is faster)
        if rows > 1 || g.is_none() {
            let per = k.min(m::PIECE) / 512;
            self.gpu.run(
                "muse_rotate_warps",
                [k.div_ceil(m::PIECE) as u32, rows as u32, 1],
                (per * 32) as u32,
                0,
                0,
                &p,
            )
        } else {
            self.gpu.run("muse_rotate_split", [(k / 512) as u32, rows as u32, 1], 256, 0, 0, &p)
        }
    }

    /// The attention of layer `i` over the pass's `rows` rows (q / k / v / gate in b.q, b.k, b.v, b.g) -> b.ao.
    fn attention(&self, i: usize, rows: usize) -> Result<()> {
        let kv = &self.kv[i];
        let sliding = self.w.layers[i].sliding;
        let b = &self.b;
        let mut a = AttnP {
            q: b.q,
            k: b.k,
            v: b.v,
            kc: kv.k,
            vc: kv.v,
            ks: kv.ks,
            vs: kv.vs,
            gate: b.g,
            out: b.ao,
            part: b.part,
            dpos: b.dpos,
            tree: if self.tree { b.tree } else { 0 },
            heads: m::NH as i32,
            kv_heads: m::NKV as i32,
            slots: kv.slots as i32,
            window: if sliding { m::WINDOW as i32 } else { 0 },
            int8: kv.int8 as i32,
            block: 0,
            splits: 0,
            rows: rows as i32,
            t0: 0,
            scale: 1.0 / (m::HD as f32).sqrt(),
            eps: self.sc.eps,
            qscale: self.sc.qk_scale,
            theta: if sliding { self.sc.theta } else { 0.0 },
        };
        let g = &self.gpu;
        g.run("muse_attention_prepare", [rows as u32, (m::NH + m::NKV) as u32, 1], 128, 0, 0, &a)?;
        let (qrow, grow) = ((m::NH * m::HD * 2) as u64, (m::NH * m::HD * 2) as u64);
        if rows > HEAD_ROWS && !self.tree {
            // prefill: 4 rows per block share the converted K/V; key runs 2 (sliding) or 8 (global), in launches of as many
            // rows as the partial buffer holds
            let rs = if sliding { 2 } else { 8 };
            let per = rows.min(b.part_rows / rs / 4 * 4);
            let mut t0 = 0;
            while t0 < rows {
                let n = per.min(rows - t0);
                let mut p = a;
                p.q = b.q + t0 as u64 * qrow;
                p.t0 = t0 as i32;
                p.rows = n as i32;
                p.splits = rs as i32;
                g.run("muse_attention_prefill", [n.div_ceil(4) as u32, m::NKV as u32, rs as u32], 128, 0, 0, &p)?;
                p.gate = b.g + t0 as u64 * grow;
                p.out = b.ao + t0 as u64 * grow;
                g.run("muse_attention_merge", [n as u32, m::NH as u32, 1], 128, 0, 0, &p)?;
                t0 += n;
            }
            return Ok(());
        }
        a.splits = if rows <= HEAD_ROWS { SPLITS_FEW } else { 1 } as i32;
        g.run("muse_attention_tensor", [rows as u32, m::NKV as u32, a.splits as u32], 128, 0, 0, &a)?;
        g.run("muse_attention_merge", [rows as u32, m::NH as u32, 1], 128, 0, 0, &a)
    }

    /// Layer `i` over `rows` rows; on entry xq holds the rotated input norm of the current rows.
    fn layer(&mut self, i: usize, rows: usize) -> Result<()> {
        let (qd, b) = (m::NH * m::HD, &self.b);
        let l = &self.w.layers[i];
        self.gpu.fork(3)?;
        self.lin(&l.q, b.q, rows, 0)?;
        self.lin(&l.k, b.k, rows, 1)?;
        self.lin(&l.v, b.v, rows, 2)?;
        self.lin(&l.gate, b.g, rows, 3)?;
        self.gpu.join(3)?;
        self.attention(i, rows)?;
        let (b, l) = (&self.b, &self.w.layers[i]);
        self.rotate(b.ao, None, l.o.signs, qd, rows)?;
        self.lin(&l.o, b.proj, rows, 0)?;
        let (proj, post_attn, pre_ffn, gate_signs) = (b.proj, l.post_attn, l.pre_ffn, l.up_gate.signs);
        self.norm_rotate(Some((proj, post_attn)), self.b.h[self.hcur], pre_ffn, gate_signs, rows)?;
        let (b, l) = (&self.b, &self.w.layers[i]);
        self.gpu.fork(1)?;
        self.lin(&l.up_gate, b.ffg, rows, 0)?;
        self.lin(&l.up, b.ffu, rows, 1)?;
        self.gpu.join(1)?;
        self.rotate(b.ffu, Some(b.ffg), l.down.signs, m::FF, rows)?;
        self.lin(&l.down, b.proj, rows, 0)?;
        let post_ffn = l.post_ffn;
        if i + 1 < m::LAYERS {
            let (norm, signs) = (self.w.layers[i + 1].in_norm, self.w.layers[i + 1].q.signs);
            self.norm_rotate(Some((self.b.proj, post_ffn)), self.b.h[self.hcur], norm, signs, rows)?;
        } else {
            let p =
                NormP { x: self.b.proj, w: post_ffn, out: self.b.h[self.hcur], k: m::H as i32, eps: self.sc.post_eps };
            self.gpu.run("muse_norm_add", [rows as u32, 1, 1], 256, 0, 0, &p)?;
        }
        if let (true, Some(feat)) = (self.capture, self.feat) {
            if let Some(j) = m::DRAFT_TAPS.iter().position(|&t| t == i) {
                let n = rows * m::H;
                let p = RowsP {
                    x: feat,
                    src: self.b.h[self.hcur],
                    rows: rows as i32,
                    width: m::H as i32,
                    stride: (m::DRAFT_LAYERS * m::H) as i32,
                    col0: (j * m::H) as i32,
                    ..Default::default()
                };
                self.gpu.run("muse_draft_copy_cols", [n.div_ceil(256) as u32, 1, 1], 256, 0, 0, &p)?;
            }
        }
        Ok(())
    }

    /// One pass over `rows` rows (ids in b.ids, positions *b.dpos ..): leaves the last layer's rows current.
    pub fn forward(&mut self, rows: usize) -> Result<()> {
        self.hcur = 0;
        let embed = self.w.embed.as_ref().map_or(0, |e| e.dev);
        let p = EmbedP {
            ids: self.b.ids,
            words: embed,
            scale: self.w.embed_scale,
            signs: self.w.embed_signs,
            out: self.b.h[0],
            k: m::H as i32,
            raw: 0,
            eps: self.sc.eps,
        };
        self.gpu.run("muse_embed_rows", [rows as u32, 1, 1], 256, 0, 0, &p)?;
        let (norm, signs) = (self.w.layers[0].in_norm, self.w.layers[0].q.signs);
        self.norm_rotate(None, self.b.h[0], norm, signs, rows)?;
        for i in 0..m::LAYERS {
            self.layer(i, rows)?;
        }
        Ok(())
    }

    /// The current rows (after a pass).
    pub fn rows(&self) -> u64 {
        self.b.h[self.hcur]
    }

    /// Logits of rows `first .. first + n` (n <= HEAD_ROWS) of the last pass -> b.logits (soft-capped).
    pub fn head(&mut self, first: usize, n: usize) -> Result<()> {
        let h = self.rows() + (first * m::H * 2) as u64;
        self.norm_rotate(None, h, self.w.final_norm, self.w.head.signs, n)?;
        linear::run(&self.gpu, &self.w.head, self.b.logits, true, self.b.xq, self.b.steps, self.chunk, n, 0)?;
        let cnt = n * m::VOCAB;
        let p = HeadP {
            logits: self.b.logits,
            n: cnt as i32,
            vocab: m::VOCAB as i32,
            mult: self.sc.out_mult,
            cap: self.sc.softcap,
            ..Default::default()
        };
        self.gpu.run("muse_head_softcap", [cnt.div_ceil(256) as u32, 1, 1], 256, 0, 0, &p)
    }

    /// The greedy token of each of the first `n` rows of b.logits -> `out` (device ints).
    pub fn argmax(&self, n: usize, out: u64) -> Result<()> {
        let p = HeadP { logits: self.b.logits, out, vocab: m::VOCAB as i32, ..Default::default() };
        self.gpu.run("muse_head_argmax", [n as u32, 1, 1], 1024, 0, 0, &p)
    }

    /// *b.dpos = pos, on the stream.
    pub fn set_pos(&self, pos: usize) -> Result<()> {
        self.count("muse_count_set", self.b.dpos, pos as i32)
    }

    pub fn count(&self, name: &str, at: u64, v: i32) -> Result<()> {
        self.gpu.run(name, [1, 1, 1], 32, 0, 0, &crate::muse::params::CountP { p: at, v })
    }

    /// After a tree's greedy walk: the kept rows' KV of every layer (and the draft's feature rows) moved into place;
    /// `moves` = [kept rows, then the row kept at depth 1, 2, ...] (uploaded to b.moves by the caller).
    pub fn commit_tree(&self) -> Result<()> {
        let p = RowsP { layers: self.b.kvtab, moves: self.b.moves, dpos: self.b.dpos, ..Default::default() };
        self.gpu.run("muse_tree_commit", [m::LAYERS as u32, m::NKV as u32, 1], 128, 0, 0, &p)?;
        if let Some(feat) = self.feat {
            let width = m::DRAFT_LAYERS * m::H;
            let p = RowsP { x: feat, moves: self.b.moves, width: width as i32, ..Default::default() };
            self.gpu.run("muse_tree_rows_keep", [width.div_ceil(256) as u32, 1, 1], 256, 0, 0, &p)?;
        }
        Ok(())
    }
}
