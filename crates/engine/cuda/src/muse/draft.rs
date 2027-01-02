//! The DFlash2 draft (`<model>/dflash2/`): a 5-layer block model that reads the target's rows of layers 1, 13, 25, 37, 49
//! and proposes the next 15 positions at once. Port of the Metal engine's muse/draft.rs and draft/pass.rs (the runner of
//! the muse-cuda-3080 branch on CUDA):
//! - context rows: fc over the 5 tapped rows -> hidden norm -> per layer k / v with k norm and rope, into a ring of
//!   `WINDOW + chunk` slots;
//! - the block pass: `[anchor, MASK x kd]` raw embeddings, per layer norm -> conv kernel projection -> two-tap grouped
//!   convolution -> q / k / v with q / k norms and rope -> non-causal attention over the ring and the block -> o ->
//!   convolution, the same for the MLP;
//! - candidates: the target's head over the drafted rows (no multiplier, no soft cap) -> top 16 per row; the selector
//!   (codebooks in host RAM, walked on the CPU) scores a candidate after its predecessor.
//!
//! Its matrices are the shipped 3INST ones, or the re-encodes of the pack (`cuda/draft/` or `pack/draft/`: T4 2.5 for
//! attention and MLP, N3F 3.0 for fc, N3F2 4.0 for the convolution projections); signs, selector and bf16 tensors are the
//! shipped ones.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use micrinf_engine_common::model::muse as m;

use crate::muse::model::{Model, HEAD_ROWS};
use crate::muse::params::{ConvP, DraftQkP, EmbedP, NormP, TopP};
use crate::muse::weights::{self, open, read, Arena, Lin};
use crate::safetensors::SafeTensors;
use crate::util::{Error, Result};

/// KV heads x head dim of the draft (its k / v rows), its query width, the convolution's coefficients per row.
const DKD: usize = m::DRAFT_NKV * m::HD;
const DQD: usize = m::DRAFT_NH * m::HD;
const COEF: usize = 4 * (m::H / m::DRAFT_CONV_GROUP);

pub struct DraftLayer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    gate: Lin,
    up: Lin,
    down: Lin,
    attn_conv: Lin,
    mlp_conv: Lin,
    /// [side][tap][hidden] bf16
    attn_base: u64,
    mlp_base: u64,
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    kv_same: bool,
    up_same: bool,
}

/// A selector codebook: 8-bit C8 trellis rows [vocab][2 segments][32 words], a scale per row, the signs of its 256 columns.
struct Book {
    words: Vec<u32>,
    scale: Vec<f32>,
    signs: Vec<i8>,
}

impl Book {
    fn load(st: &SafeTensors, name: &str) -> Result<Book> {
        let w = read(st, &format!("{name}.weight_trellis"))?;
        let s = read(st, &format!("{name}.weight_tscale"))?;
        Ok(Book {
            words: w.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            scale: s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            signs: read(st, &format!("{name}.weight_tsigns"))?.into_iter().map(|b| b as i8).collect(),
        })
    }

    /// Row r: values, H256, signs, rounded to bf16 (muse/codes.rs weight_row of the Metal engine).
    fn row(&self, r: usize, out: &mut [f32; 256]) {
        let mut h = [0f64; 256];
        for (c, x) in h.iter_mut().enumerate() {
            let seg = &self.words[(r * 2 + c / 128) * 32..(r * 2 + c / 128 + 1) * 32];
            let t = c % 128;
            let p = (t + 1) * 1024 / 128 - 1024 / 128;
            let (wi, sh) = (p >> 5, p & 31);
            let s = if sh <= 16 { seg[wi] >> sh } else { (seg[wi] >> sh) | (seg[(wi + 1) % 32] << (32 - sh)) };
            let v = ((s & 0xFFFF).wrapping_mul(293839371).wrapping_add(3955853116) & 0x9FFF9FFF) ^ 0x2085234E;
            let f = |u: u32| crate::util::f16_to_f32(u as u16);
            let cb = crate::util::f16_to_f32(crate::util::f32_to_f16(f(v & 0xFFFF) + f(v >> 16)));
            *x = (cb * self.scale[r]) as f64;
        }
        let mut len = 1;
        while len < 256 {
            for i in (0..256).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (h[j], h[j + len]);
                    h[j] = a + c;
                    h[j + len] = a - c;
                }
            }
            len <<= 1;
        }
        for c in 0..256 {
            out[c] = bf16_round((h[c] * self.signs[c] as f64) as f32);
        }
    }
}

fn bf16_round(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) & 0xFFFF_0000)
}

/// The draft's weights and its buffers on the GPU, its host tables, and the last block's candidates.
pub struct Draft {
    layers: Vec<DraftLayer>,
    fc: Lin,
    hidden_norm: u64,
    norm: u64,
    hproj: u64,
    eps: f32,
    theta: f32,
    pred: Book,
    succ: Book,
    succ_rows: HashMap<u32, Box<[f32; 256]>>,
    /// per layer: the context ring's K and V (8 kv heads x slots x 128 bf16)
    dk: Vec<u64>,
    dv: Vec<u64>,
    slots: usize,
    /// the tapped target rows of a pass ([chunk][5 H] bf16): Model::feat
    pub feat: u64,
    x: u64,
    xn: u64,
    a: u64,
    proj: u64,
    q: u64,
    ao: u64,
    kb: u64,
    vb: u64,
    coef: u64,
    fg: u64,
    fu: u64,
    cx: u64,
    cn: u64,
    ck: u64,
    cv: u64,
    sel: u64,
    tsv: u64,
    tsi: u64,
    tov: u64,
    toi: u64,
    ids: u64,
    dpos: u64,
    /// the last block pass: top-16 values and ids per drafted row, and its selector projections (bf16 bits)
    pub cand_v: Vec<f32>,
    pub cand_i: Vec<i32>,
    sel_rows: Vec<u16>,
    /// matrices from the re-encodes
    pub mapped: usize,
}

/// Checks that `dir` holds a DFlash2 draft: its config, its bf16 tensors, fc, the selector and its layer files.
pub fn check_dir(dir: &Path) -> Result<()> {
    let mut files: Vec<String> = ["config.json", "bf16_tensors.safetensors", "fc.safetensors", "selector.safetensors"]
        .map(String::from)
        .to_vec();
    files.extend((0..m::DRAFT_LAYERS).map(|i| format!("L{i}.safetensors")));
    match files.iter().find(|f| !dir.join(f).is_file()) {
        Some(f) => Err(Error(format!("{}: not a DFlash2 draft of Muse Glimmer ({f} missing)", dir.display()))),
        None => Ok(()),
    }
}

/// The re-encode of draft matrix `name` in `map` (`cuda/draft/` or `pack/draft/`), and its pack format: in the CUDA
/// edition's folders of one re-encode each (`t4_25/D<l>/`, `kp_n3f24/D<l>/`, `fc_n3f3/top/`), else in a part folder of
/// the map itself (`D<l>/`, `top/`, as the Metal engine reads them) in any format.
fn mapped(map: &Path, name: &str) -> Result<(PathBuf, String)> {
    let (own, part, short) = if name == "fc" {
        (map.join("fc_n3f3/top/fc.n3f_3.safetensors"), "top".to_string(), "fc")
    } else {
        let mut parts = name.splitn(3, '.');
        let (_, layer, rest) = (parts.next(), parts.next().unwrap_or("0"), parts.next().unwrap_or(""));
        if rest.contains("kernel_projection") {
            (map.join(format!("kp_n3f24/D{layer}/{rest}.n3f2_4.safetensors")), format!("D{layer}"), rest)
        } else {
            let short = rest.split_once('.').map_or(rest, |x| x.1);
            (map.join(format!("t4_25/D{layer}/{short}.t4_2.5.safetensors")), format!("D{layer}"), short)
        }
    };
    if own.is_file() {
        let fmt = own.file_name().and_then(|f| f.to_str()).and_then(|f| f.strip_suffix(".safetensors"));
        let fmt = fmt.and_then(|f| f.strip_prefix(&format!("{short}."))).unwrap_or_default().to_string();
        return Ok((own, fmt));
    }
    weights::file_in(&map.join(part), short)?
        .ok_or_else(|| Error(format!("draft re-encode of {name} missing in {}", map.display())))
}

impl Draft {
    /// Loads the draft of `dir` (with the re-encodes of `map` when given) and places its buffers for passes of `chunk` rows.
    pub fn load(ar: &mut Arena, dir: &Path, map: Option<&Path>, chunk: usize) -> Result<Draft> {
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
            .map_err(|e| Error(format!("{}/config.json: {e}", dir.display())))?;
        let layers_n = cfg["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
        let block = cfg["dflash_config"]["block_size"].as_u64().unwrap_or(0) as usize;
        if layers_n != m::DRAFT_LAYERS || block != m::DRAFT_BLOCK || cfg["num_key_value_heads"].as_u64() != Some(8) {
            return Err(Error(format!("{}: not the DFlash2 draft the CUDA engine is built for", dir.display())));
        }
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        let theta = cfg["rope_parameters"]["rope_theta"].as_f64().unwrap_or(5e5) as f32;
        let mut n_mapped = 0;
        let mut lin = |ar: &mut Arena, st: &SafeTensors, name: &str| -> Result<Lin> {
            let mut l = match map {
                Some(md) => {
                    let (path, fmt) = mapped(md, name)?;
                    // (the sizes from the signs and the row scales: a slim folder keeps no codes of a re-encoded matrix)
                    let signs = format!("{name}.weight_tsigns");
                    let k = st.info(&signs)?.shape.iter().product();
                    let n = open(&path)?.info("rscale")?.shape.iter().product();
                    let signs = weights::raw(ar, st, &signs)?;
                    n_mapped += 1;
                    weights::pack_lin(ar, &path, &fmt, n, k, signs)?
                }
                None => weights::base_lin(ar, st, name)?,
            };
            l.split16 = true;
            Ok(l)
        };
        let bt = open(&dir.join("bf16_tensors.safetensors"))?;
        let mut layers = Vec::with_capacity(m::DRAFT_LAYERS);
        for i in 0..m::DRAFT_LAYERS {
            let st = open(&dir.join(format!("L{i}.safetensors")))?;
            let p = format!("layers.{i}.");
            let sg = |n: &str| weights::signs_of(&st, &format!("{p}{n}"));
            let kv_same = sg("self_attn.k_proj")? == sg("self_attn.q_proj")?
                && sg("self_attn.v_proj")? == sg("self_attn.q_proj")?;
            let up_same = sg("mlp.up_proj")? == sg("mlp.gate_proj")?;
            let mut l = |n: &str| lin(ar, &st, &format!("{p}{n}"));
            let (q, k, v, o) =
                (l("self_attn.q_proj")?, l("self_attn.k_proj")?, l("self_attn.v_proj")?, l("self_attn.o_proj")?);
            let (gate, up, down) = (l("mlp.gate_proj")?, l("mlp.up_proj")?, l("mlp.down_proj")?);
            let (attn_conv, mlp_conv) = (l("attention_conv.kernel_projection")?, l("mlp_conv.kernel_projection")?);
            let nrm = |ar: &mut Arena, n: &str| weights::norm(ar, &bt, &format!("{p}{n}.weight"), false);
            layers.push(DraftLayer {
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                attn_conv,
                mlp_conv,
                attn_base: weights::raw(ar, &bt, &format!("{p}attention_conv.base_kernel"))?,
                mlp_base: weights::raw(ar, &bt, &format!("{p}mlp_conv.base_kernel"))?,
                in_norm: nrm(ar, "input_layernorm")?,
                post_norm: nrm(ar, "post_attention_layernorm")?,
                q_norm: nrm(ar, "self_attn.q_norm")?,
                k_norm: nrm(ar, "self_attn.k_norm")?,
                kv_same,
                up_same,
            });
        }
        let fc = lin(ar, &open(&dir.join("fc.safetensors"))?, "fc")?;
        let hidden_norm = weights::norm(ar, &bt, "hidden_norm.weight", false)?;
        let norm = weights::norm(ar, &bt, "norm.weight", false)?;
        let hp = "candidate_selector.hidden_projection.weight";
        if bt.info(hp)?.shape != [m::DRAFT_RANK, m::H] {
            return Err(Error(format!("{hp}: shape {:?}", bt.info(hp)?.shape)));
        }
        let hproj = weights::raw(ar, &bt, hp)?;
        let (pred, succ) = if ar.fill() {
            let st = open(&dir.join("selector.safetensors"))?;
            (
                Book::load(&st, "candidate_selector.predecessor_codebook")?,
                Book::load(&st, "candidate_selector.successor_codebook")?,
            )
        } else {
            let e = || Book { words: vec![], scale: vec![], signs: vec![] };
            (e(), e())
        };
        let slots = m::WINDOW + chunk;
        let ring = m::DRAFT_NKV * slots * m::HD * 2;
        let (mut dk, mut dv) = (Vec::new(), Vec::new());
        for _ in 0..m::DRAFT_LAYERS {
            dk.push(ar.take(ring));
            dv.push(ar.take(ring));
        }
        let bf = |ar: &mut Arena, n: usize| ar.take(n * 2);
        let b = m::DRAFT_BLOCK;
        Ok(Draft {
            layers,
            fc,
            hidden_norm,
            norm,
            hproj,
            eps,
            theta,
            pred,
            succ,
            succ_rows: HashMap::new(),
            dk,
            dv,
            slots,
            feat: bf(ar, chunk * m::DRAFT_LAYERS * m::H),
            x: bf(ar, b * m::H),
            xn: bf(ar, b * m::H),
            a: bf(ar, b * m::H),
            proj: bf(ar, b * m::H),
            q: bf(ar, b * DQD),
            ao: bf(ar, b * DQD),
            kb: bf(ar, b * DKD),
            vb: bf(ar, b * DKD),
            coef: bf(ar, b * COEF),
            fg: bf(ar, b * m::FF),
            fu: bf(ar, b * m::FF),
            cx: bf(ar, chunk * m::H),
            cn: bf(ar, chunk * m::H),
            ck: bf(ar, chunk * DKD),
            cv: bf(ar, chunk * DKD),
            sel: bf(ar, b * m::DRAFT_RANK),
            tsv: ar.take(b * 1024 * m::DRAFT_TOP * 4),
            tsi: ar.take(b * 1024 * m::DRAFT_TOP * 4),
            tov: ar.take(b * m::DRAFT_TOP * 4),
            toi: ar.take(b * m::DRAFT_TOP * 4),
            ids: ar.zeroed(b * 4)?,
            dpos: ar.zeroed(4)?,
            cand_v: Vec::new(),
            cand_i: Vec::new(),
            sel_rows: Vec::new(),
            mapped: n_mapped,
        })
    }

    /// The context ring's device ranges (address, bytes): K and V of every layer.
    pub fn rings(&self) -> Vec<(u64, usize)> {
        let n = m::DRAFT_NKV * self.slots * m::HD * 2;
        self.dk.iter().zip(&self.dv).flat_map(|(&k, &v)| [(k, n), (v, n)]).collect()
    }

    fn norm_rows(&self, md: &Model, x: u64, w: u64, out: u64, rows: usize) -> Result<()> {
        let p = NormP { x, w, out, k: m::H as i32, eps: self.eps };
        md.gpu.run("muse_norm_rows", [rows as u32, 1, 1], 256, 0, 0, &p)
    }

    fn lin(&self, md: &Model, l: &Lin, out: u64, rows: usize) -> Result<()> {
        crate::muse::linear::run(&md.gpu, l, out, false, md.b.xq, md.b.steps, md.chunk, rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, md: &Model, x: u64, base: u64, out: u64, rows: usize, side: i32, acc: i32) -> Result<()> {
        let p = ConvP {
            x,
            coef: self.coef,
            base,
            out,
            rows: rows as i32,
            width: m::H as i32,
            group: m::DRAFT_CONV_GROUP as i32,
            groups: (m::H / m::DRAFT_CONV_GROUP) as i32,
            side,
            accumulate: acc,
            coef_stride: COEF as i32,
        };
        md.gpu.run("muse_draft_conv", [(rows * m::H).div_ceil(256) as u32, 1, 1], 256, 0, 0, &p)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        md: &Model,
        q: u64,
        k: u64,
        v: u64,
        l: &DraftLayer,
        li: usize,
        heads: usize,
        rows: usize,
        pos0: usize,
    ) -> Result<()> {
        let p = DraftQkP {
            q,
            k,
            v,
            qw: l.q_norm,
            kw: l.k_norm,
            kc: self.dk[li],
            vc: self.dv[li],
            heads: heads as i32,
            kv_heads: m::DRAFT_NKV as i32,
            slots: self.slots as i32,
            pos0: pos0 as i32,
            eps: self.eps,
            theta: self.theta,
        };
        md.gpu.run("muse_draft_prepare", [rows as u32, (heads + m::DRAFT_NKV) as u32, 1], 128, 0, 0, &p)
    }

    /// Context rows of the pass's feature rows 0 .. rows (positions pos0 ..) into the ring.
    pub fn push_context(&self, md: &Model, rows: usize, pos0: usize) -> Result<()> {
        md.rotate(self.feat, None, self.fc.signs, m::DRAFT_LAYERS * m::H, rows)?;
        self.lin(md, &self.fc, self.cx, rows)?;
        self.norm_rows(md, self.cx, self.hidden_norm, self.cn, rows)?;
        for (li, l) in self.layers.iter().enumerate() {
            md.rotate(self.cn, None, l.k.signs, m::H, rows)?;
            self.lin(md, &l.k, self.ck, rows)?;
            if !l.kv_same {
                md.rotate(self.cn, None, l.v.signs, m::H, rows)?;
            }
            self.lin(md, &l.v, self.cv, rows)?;
            self.prepare(md, 0, self.ck, self.cv, l, li, 0, rows, pos0)?;
        }
        Ok(())
    }

    /// One block pass for `anchor` at position `pos` (the ring holds the context rows of the positions before): the top 16
    /// candidates of `kd` drafted positions and their selector projections (in `cand_v`, `cand_i`).
    pub fn propose(&mut self, md: &Model, anchor: u32, pos: usize, kd: usize) -> Result<()> {
        let rows = kd + 1;
        let mut toks = vec![m::DRAFT_MASK as i32; rows];
        toks[0] = anchor as i32;
        let s = md.gpu.stream(0);
        s.h2d(self.ids, toks.as_ptr() as *const u8, rows * 4)?;
        md.count("muse_count_set", self.dpos, pos as i32)?;
        let embed = md.w.embed.as_ref().map_or(0, |e| e.dev);
        let p = EmbedP {
            ids: self.ids,
            words: embed,
            scale: md.w.embed_scale,
            signs: md.w.embed_signs,
            out: self.x,
            k: m::H as i32,
            raw: 1,
            eps: self.eps,
        };
        md.gpu.run("muse_embed_rows", [rows as u32, 1, 1], 256, 0, 0, &p)?;
        for (li, l) in self.layers.iter().enumerate() {
            self.norm_rows(md, self.x, l.in_norm, self.xn, rows)?;
            md.rotate(self.xn, None, l.attn_conv.signs, m::H, rows)?;
            self.lin(md, &l.attn_conv, self.coef, rows)?;
            self.conv(md, self.xn, l.attn_base, self.a, rows, 0, 0)?;
            md.rotate(self.a, None, l.q.signs, m::H, rows)?;
            self.lin(md, &l.q, self.q, rows)?;
            if !l.kv_same {
                md.rotate(self.a, None, l.k.signs, m::H, rows)?;
            }
            self.lin(md, &l.k, self.kb, rows)?;
            if !l.kv_same {
                md.rotate(self.a, None, l.v.signs, m::H, rows)?;
            }
            self.lin(md, &l.v, self.vb, rows)?;
            self.prepare(md, self.q, self.kb, self.vb, l, li, m::DRAFT_NH, rows, pos)?;
            // non-causal attention over the ring and the block: 4 rows x 4 heads per 16-row tensor-core tile
            let a = crate::muse::params::AttnP {
                q: self.q,
                kc: self.dk[li],
                vc: self.dv[li],
                out: self.ao,
                part: md.b.part,
                dpos: self.dpos,
                heads: m::DRAFT_NH as i32,
                kv_heads: m::DRAFT_NKV as i32,
                slots: self.slots as i32,
                window: m::WINDOW as i32,
                block: 1,
                splits: 8,
                rows: rows as i32,
                scale: 1.0 / (m::HD as f32).sqrt(),
                eps: self.eps,
                qscale: 1.0,
                theta: self.theta,
                ..Default::default()
            };
            md.gpu.run(
                "muse_attention_tensor_draft",
                [rows.div_ceil(4) as u32, m::DRAFT_NKV as u32, 8],
                128,
                0,
                0,
                &a,
            )?;
            md.gpu.run("muse_attention_merge", [rows as u32, m::DRAFT_NH as u32, 1], 128, 0, 0, &a)?;
            md.rotate(self.ao, None, l.o.signs, DQD, rows)?;
            self.lin(md, &l.o, self.proj, rows)?;
            self.conv(md, self.proj, l.attn_base + (2 * m::H * 2) as u64, self.x, rows, 1, 1)?;
            self.norm_rows(md, self.x, l.post_norm, self.xn, rows)?;
            md.rotate(self.xn, None, l.mlp_conv.signs, m::H, rows)?;
            self.lin(md, &l.mlp_conv, self.coef, rows)?;
            self.conv(md, self.xn, l.mlp_base, self.a, rows, 0, 0)?;
            md.rotate(self.a, None, l.gate.signs, m::H, rows)?;
            self.lin(md, &l.gate, self.fg, rows)?;
            if !l.up_same {
                md.rotate(self.a, None, l.up.signs, m::H, rows)?;
            }
            self.lin(md, &l.up, self.fu, rows)?;
            md.rotate(self.fu, Some(self.fg), l.down.signs, m::FF, rows)?;
            self.lin(md, &l.down, self.proj, rows)?;
            self.conv(md, self.proj, l.mlp_base + (2 * m::H * 2) as u64, self.x, rows, 1, 1)?;
        }
        self.norm_rows(md, self.x, self.norm, self.xn, rows)?;
        // the target's head over the drafted rows (no multiplier, no soft cap), their top 16, the hidden projection
        md.rotate(self.xn + (m::H * 2) as u64, None, md.w.head.signs, m::H, kd)?;
        crate::muse::linear::run(&md.gpu, &md.w.head, md.b.logits, true, md.b.xq, md.b.steps, md.chunk, kd, 0)?;
        let t = TopP {
            x: md.b.logits,
            w: self.hproj,
            xb: self.xn + (m::H * 2) as u64,
            outb: self.sel,
            sv: self.tsv,
            si: self.tsi,
            ov: self.tov,
            oi: self.toi,
            n: m::DRAFT_RANK as i32,
            k: m::H as i32,
            rows: kd as i32,
            vocab: m::VOCAB as i32,
        };
        md.gpu.run("muse_draft_top_local", [kd as u32, 1, 1], 1024, 0, 0, &t)?;
        md.gpu.run("muse_draft_top_merge", [kd as u32, 1, 1], 1024, 0, 0, &t)?;
        md.gpu.run("muse_draft_projection", [m::DRAFT_RANK as u32, 1, 1], 256, 0, 0, &t)?;
        let top = m::DRAFT_TOP;
        self.cand_v.resize(kd * top, 0.0);
        self.cand_i.resize(kd * top, 0);
        self.sel_rows.resize(kd * m::DRAFT_RANK, 0);
        s.d2h(self.cand_v.as_mut_ptr() as *mut u8, self.tov, kd * top * 4)?;
        s.d2h(self.cand_i.as_mut_ptr() as *mut u8, self.toi, kd * top * 4)?;
        s.d2h(self.sel_rows.as_mut_ptr() as *mut u8, self.sel, kd * m::DRAFT_RANK * 2)?;
        s.sync()
    }

    /// The selector's scores of drafted position `i`'s 16 candidates after token `prev`: logit + <pred[prev] * proj_i,
    /// succ[c]>. The candidates are `cand_i[16 i ..]`.
    pub fn edge_scores(&mut self, prev: u32, i: usize, out: &mut [f32; 16]) {
        let mut p = [0f32; 256];
        self.pred.row(prev as usize, &mut p);
        let mut w = [0f32; 256];
        for (j, x) in w.iter_mut().enumerate() {
            *x = p[j] * f32::from_bits((self.sel_rows[i * m::DRAFT_RANK + j] as u32) << 16);
        }
        if self.succ_rows.len() > 8192 {
            self.succ_rows.clear();
        }
        for (c, o) in out.iter_mut().enumerate() {
            let id = self.cand_i[i * 16 + c] as u32;
            let succ = &self.succ;
            let row = self.succ_rows.entry(id).or_insert_with(|| {
                let mut r = Box::new([0f32; 256]);
                succ.row(id as usize, &mut r);
                r
            });
            let mut sc = 0f32;
            for j in 0..256 {
                sc += w[j] * row[j];
            }
            *o = self.cand_v[i * 16 + c] + sc;
        }
    }
}

/// The verify passes' rows: at most `HEAD_ROWS`, the drafted positions one less.
pub const MAX_DRAFTS: usize = HEAD_ROWS - 1;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse::weights::tests::folder;

    /// The CUDA edition's folders of one re-encode each, and the part folders of a pack's `draft/` (the Metal engine's).
    #[test]
    fn re_encodes_of_both_layouts() {
        let d = folder(
            "draft-map",
            &[
                "cuda/t4_25/D1/o_proj.t4_2.5.safetensors",
                "cuda/kp_n3f24/D1/attention_conv.kernel_projection.n3f2_4.safetensors",
                "cuda/fc_n3f3/top/fc.n3f_3.safetensors",
                "pack/D1/o_proj.t4_2.25.safetensors",
                "pack/D1/attention_conv.kernel_projection.n3f2_4.safetensors",
                "pack/top/fc.n3f_3.safetensors",
            ],
        );
        for (map, o_fmt) in [("cuda", "t4_2.5"), ("pack", "t4_2.25")] {
            let got = |name: &str| mapped(&d.join(map), name).map(|(p, f)| (p.is_file(), f)).unwrap();
            assert_eq!(got("layers.1.self_attn.o_proj"), (true, o_fmt.to_string()), "{map}");
            assert_eq!(got("layers.1.attention_conv.kernel_projection"), (true, "n3f2_4".to_string()), "{map}");
            assert_eq!(got("fc"), (true, "n3f_3".to_string()), "{map}");
            assert!(
                mapped(&d.join(map), "layers.2.self_attn.o_proj").is_err(),
                "{map}: a missing re-encode is an error"
            );
        }
        std::fs::remove_dir_all(d).unwrap();
    }
}
