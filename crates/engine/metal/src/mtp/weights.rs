//! MTP head weights (mtp/mtp-int8.safetensors of the model directory) in one GPU arena, and the base-model parts the head shares
//! (lm_head INT8 + its 4-bit copy lm4, vocab_map, embedding rows) for standalone use.
//!
//! The routed experts of the MTP layer ([`MtpExperts`]): the INT8 tensors `layers.0.mlp.experts.{gate_up,down}` of the
//! safetensors file, or, when `mtp/experts/store.json` exists, a one-layer trellis expert store `mtp/experts/`
//! (store.json, index.npy, experts.bin; layer 0, experts 0..255; fmt2 spec 6) read into a [`LayerBank`] and run on the
//! routed-expert kernels (kExpA / kExpB); the file's INT8 expert tensors are then not needed (nor read).
//!
//! Dense tensors may be trellis-coded (src/c8.rs: `<base>.c8_words / c8_scales / c8_signs`, the file's `fmt2_c8`
//! table) instead of INT8; such a tensor's INT8 keys are not read. A fused pair (k + v, shared gate + up) must be one
//! kind, as must a hyper-connection's down and up.
//!
//! The safetensors data section starts at an offset = 3 mod 16, so tensors cannot be mapped in place: every tensor is
//! read into the arena at a 256-byte aligned offset (as the engine's dense arena). Projections the reference
//! `Model::load_mtp` fuses are placed back to back, which is exactly their row concatenation: k_proj + v_proj -> kv
//! (weights, scales, biases each contiguous), shared gate_proj + up_proj -> gate_up.
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::gpu::{Arg, Buffer, Error, Gpu, Result};
use crate::loader::Plan;
use crate::safetensors::SafeTensors;
use crate::store::{check_store_json, codecs_of, plan_layer_bank, read_index, BankSigns, Format, LayerBank};

use super::specs::{self, Kernels};

const ALIGN: usize = 256;

/// An MLX affine-quantized linear (g128) in the arena: byte offsets of weight / scales / biases, out rows, in columns;
/// or (`c8`) a trellis tensor (src/c8.rs, rows4): `w` its words, `s` its f32 row scales (`b` unused).
#[derive(Clone, Copy, Debug)]
pub struct QLin {
    pub w: usize,
    pub s: usize,
    pub b: usize,
    pub n: usize,
    pub k: usize,
    pub c8: Option<C8Lin>,
}

/// The trellis part of a [`QLin`]: byte offset of the i8 signs of the input rotation (a fused pair: the second
/// tensor's K further on) and the rows of the first tensor (`n` for one tensor).
#[derive(Clone, Copy, Debug)]
pub struct C8Lin {
    pub sg: usize,
    pub n0: usize,
    /// a fused pair whose tensors share their signs (`signs_shared_with`): one x' serves both
    pub one_x: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct HyperW {
    pub norm: usize,
    pub down: QLin,
    pub up: QLin,
    /// block_inject_weight fp16 [4, 8192] (None for the final mixer)
    pub inject: Option<usize>,
}

pub struct MtpWeights {
    pub arena: Buffer,
    pub pre_fc_norm_embedding: usize,
    pub pre_fc_norm_hidden: usize,
    pub fc_embedding: QLin,
    pub fc_hidden: QLin,
    pub attn_hc: HyperW,
    pub mlp_hc: HyperW,
    pub mixer: HyperW,
    pub q_proj: QLin,
    /// k_proj + v_proj rows (1024 = 512 + 512)
    pub kv_proj: QLin,
    pub o_proj: QLin,
    pub q_norm: usize,
    pub k_norm: usize,
    /// router fp16 [256, 2048]
    pub router: usize,
    /// shared expert gate_proj + up_proj rows (1024)
    pub shared_gate_up: QLin,
    pub shared_down: QLin,
    /// shared_expert_gate fp16 [1, 2048]
    pub shared_gate: usize,
    pub experts: MtpExperts,
}

/// The routed experts of the MTP layer.
pub enum MtpExperts {
    /// INT8 in the arena: gate_up [256, 1024, 2048/4] u32 (+ scales / biases [256, 1024, 16]), down [256, 2048, 512/4]
    /// (kMtpExpA / kMtpExpB)
    Int8 { gate_up: QLin, down: QLin },
    /// the one-layer trellis store mtp/experts/ (kHadamardSin + kExpA / kExpB)
    Store(MtpStore),
}

/// The MTP layer's trellis experts (mtp/experts/): the bank, its part codecs (the kernels are compiled for these) and
/// the size of experts.bin.
pub struct MtpStore {
    pub bank: LayerBank,
    pub codecs: Vec<crate::codec::Codec>,
    pub bytes: u64,
    /// sign check, pending until the reads ran ([`MtpWeights::finish`])
    signs: Option<BankSigns>,
}

/// The MTP expert store directory next to the MTP weights file `path` (`mtp/experts/`), if it has a store.json.
pub fn expert_store_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = path.parent()?.join("experts");
    dir.join("store.json").exists().then_some(dir)
}

impl MtpStore {
    /// Plans the reads of the one-layer expert store `dir` (checked: store.json, layer 0 only, 256 experts, trellis
    /// records only: the MTP MoE has no FP16 / INT8 / INT4 expert path on this engine); [`MtpStore::finish`] after the
    /// plan ran.
    pub fn plan(gpu: &Gpu, dir: &Path, plan: &mut Plan) -> Result<MtpStore> {
        let bad = |m: String| Error(format!("{}: {m}", dir.display()));
        let index = read_index(&dir.join("index.npy"))?;
        let inst3 = check_store_json(&std::fs::read(dir.join("store.json"))?, &index).map_err(|e| bad(e.0))?;
        let mut experts: Vec<i32> = index.iter().map(|e| e.expert).collect();
        experts.sort();
        if index.iter().any(|e| e.layer != 0) || experts != (0..256).collect::<Vec<i32>>() {
            return Err(bad("expected layer 0 with experts 0..255, one record each".into()));
        }
        if let Some(e) = index.iter().find(|e| Format::of_table(e.format, &inst3).and_then(Format::codecs).is_none()) {
            return Err(bad(format!(
                "E{}: format {} records are not supported for the MTP experts (trellis only)",
                e.expert, e.format
            )));
        }
        let bin = dir.join("experts.bin");
        let file = plan.open(&bin)?;
        let (bank, signs) = plan_layer_bank(gpu, &index, &inst3, plan, file, 0)?;
        Ok(MtpStore {
            bank,
            codecs: codecs_of(&index, &inst3),
            bytes: std::fs::metadata(&bin)?.len(),
            signs: Some(signs),
        })
    }

    /// Checks the bank's signs once the plan ran (one sign vector per layer).
    pub fn finish(&mut self) -> Result<()> {
        match self.signs.take() {
            Some(sg) => sg.finish(&self.bank).map_err(|e| Error(format!("MTP expert store: {}", e.0))),
            None => Ok(()),
        }
    }
}

/// Places `groups` (each group contiguous, groups 256-aligned) in a new arena and adds their reads to `plan`.
fn plan_arena(
    gpu: &Gpu,
    st: &SafeTensors,
    groups: &[Vec<String>],
    plan: &mut Plan,
    file: usize,
) -> Result<(Buffer, std::collections::HashMap<String, usize>)> {
    let mut map = std::collections::HashMap::new();
    let mut jobs: Vec<(u64, usize, usize)> = Vec::new();
    let mut off = 0usize;
    // Legacy INT8 MTP places experts in the same allocation as its fixed tensors.
    // Group them at a page boundary so the fixed prefix can still be locked.
    let mut groups: Vec<_> = groups.iter().collect();
    let mut prefix = None;
    let split = crate::mlock::mode() == crate::mlock::Mode::NonExperts;
    let expert = |g: &Vec<String>| g[0].starts_with("layers.0.mlp.experts.");
    if split {
        groups.sort_by_key(|g| expert(g));
    }
    for g in groups {
        if split && prefix.is_none() && expert(g) {
            let page = crate::mlock::page();
            off = off.div_ceil(page) * page;
            prefix = Some(off);
        }
        off = off.div_ceil(ALIGN) * ALIGN;
        for n in g {
            let t = st.info(n)?;
            let len = (t.end - t.begin) as usize;
            map.insert(n.clone(), off);
            jobs.push((t.begin, off, len));
            off += len;
        }
    }
    let size = off.div_ceil(ALIGN) * ALIGN;
    let buf = gpu.buffer_with_lock_prefix(size, crate::mlock::Prio::Hot, prefix.unwrap_or(size))?;
    for (fo, ao, len) in jobs {
        // SAFETY: disjoint ranges of a fresh buffer the GPU does not use before the plan ran
        unsafe { plan.add(file, fo, buf.raw_ptr().add(ao), len)? };
    }
    Ok((buf, map))
}

impl MtpWeights {
    /// Loads the weights (see [`MtpWeights::plan`]).
    pub fn load(gpu: &Gpu, path: &Path) -> Result<MtpWeights> {
        let mut plan = Plan::new();
        let mut w = MtpWeights::plan(gpu, path, &mut plan)?;
        plan.run()?;
        w.finish()?;
        Ok(w)
    }

    /// Allocates the arena (and with an expert store next to `path` its bank) and adds the reads of the weights to
    /// `plan`: the weights must not be used before the plan ran and [`MtpWeights::finish`] checked them.
    pub fn plan(gpu: &Gpu, path: &Path, plan: &mut Plan) -> Result<MtpWeights> {
        let st = SafeTensors::open(path)?;
        let store = match expert_store_dir(path) {
            Some(dir) => Some(MtpStore::plan(gpu, &dir, plan)?),
            None => None,
        };
        let c8t = crate::c8::C8Table::parse(&st)?.unwrap_or_default();
        let file = plan.open(path)?;
        let p = "layers.0.";
        // not read: the file's INT8 expert tensors (if any) with the expert store, a trellis tensor's INT8 keys
        let skip = |n: &str| {
            let int8_of_c8 = ["weight", "scales", "biases"].iter().any(|f| {
                n.strip_suffix(f)
                    .and_then(|b| b.strip_suffix('.'))
                    .is_some_and(|b| c8t.get(b, crate::c8::Tag::C8).is_some())
            });
            int8_of_c8 || (store.is_some() && n.starts_with(&format!("{p}mlp.experts.")))
        };
        let q3 = ["weight", "scales", "biases"];
        let mut groups: Vec<Vec<String>> = Vec::new();
        let mut used = std::collections::HashSet::new();
        for (a, b2) in [
            (format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")),
            (format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")),
        ] {
            let fields: &[&str] = match c8t.get(&a, crate::c8::Tag::C8) {
                Some(_) => &["c8_words", "c8_scales", "c8_signs"],
                None => &q3,
            };
            for f in fields {
                let g = vec![format!("{a}.{f}"), format!("{b2}.{f}")];
                for n in &g {
                    used.insert(n.clone());
                }
                groups.push(g);
            }
        }
        for n in st.tensors.keys() {
            if !used.contains(n) && !skip(n) {
                groups.push(vec![n.clone()]);
            }
        }
        let (arena, map) = plan_arena(gpu, &st, &groups, plan, file)?;
        let off = |n: &str| map.get(n).copied().ok_or_else(|| Error(format!("MTP tensor {n} missing")));
        let shape = |n: &str| st.info(n).map(|t| t.shape.clone());
        let ql = |n: &str| -> Result<QLin> {
            if let Some(t) = c8t.get(n, crate::c8::Tag::C8) {
                if t.layout != crate::c8::Layout::Rows4 {
                    return Err(Error(format!("MTP {n}: a trellis projection must be in the rows4 layout")));
                }
                return Ok(QLin {
                    w: off(&t.key("words"))?,
                    s: off(&t.key("scales"))?,
                    b: 0,
                    n: t.rows,
                    k: t.cols,
                    c8: Some(C8Lin { sg: off(&t.key("signs"))?, n0: t.rows, one_x: false }),
                });
            }
            let w = format!("{n}.weight");
            let shp = shape(&w)?;
            if st.info(&w)?.dtype != "U32" {
                return Err(Error(format!("{w}: expected an 8-bit quantized weight")));
            }
            let (rows, cols) = (shp[shp.len() - 2], shp[shp.len() - 1] * 4);
            Ok(QLin {
                w: off(&w)?,
                s: off(&format!("{n}.scales"))?,
                b: off(&format!("{n}.biases"))?,
                n: rows,
                k: cols,
                c8: None,
            })
        };
        // fused (rows concatenated): first part's offsets, summed rows; a trellis pair keeps both sign vectors
        let ql2 = |a: &str, b2: &str| -> Result<QLin> {
            let x = ql(a)?;
            let y = ql(b2)?;
            match (x.c8, y.c8) {
                (None, None) => Ok(QLin { n: x.n + y.n, ..x }),
                (Some(cx), Some(cy)) => {
                    let together = y.w == x.w + x.n * x.k && y.s == x.s + x.n * 4 && cy.sg == cx.sg + x.k;
                    if !together || x.k != y.k {
                        return Err(Error(format!("MTP {a} / {b2}: trellis pair not placed back to back")));
                    }
                    let one_x = c8t.signs_shared(a, b2, crate::c8::Tag::C8);
                    Ok(QLin { n: x.n + y.n, c8: Some(C8Lin { n0: x.n, one_x, ..cx }), ..x })
                }
                _ => Err(Error(format!(
                    "MTP {a} / {b2}: one INT8 and one trellis tensor (a fused pair must be one kind)"
                ))),
            }
        };
        let hyper = |h: &str, comb: bool| -> Result<HyperW> {
            let (down, up) = (ql(&format!("{h}input_mix_weight_down"))?, ql(&format!("{h}input_mix_weight_up"))?);
            if down.c8.is_some() != up.c8.is_some() {
                return Err(Error(format!("MTP {h}: down and up must both be trellis or both INT8")));
            }
            Ok(HyperW {
                norm: off(&format!("{h}hc_norm.weight"))?,
                down,
                up,
                inject: if comb { Some(off(&format!("{h}block_inject_weight.weight"))?) } else { None },
            })
        };
        let w = MtpWeights {
            pre_fc_norm_embedding: off("pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: off("pre_fc_norm_hidden.weight")?,
            fc_embedding: ql("fc_embedding")?,
            fc_hidden: ql("fc_hidden")?,
            attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
            mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
            mixer: hyper("hyper_connection_mixer.", false)?,
            q_proj: ql(&format!("{p}self_attn.q_proj"))?,
            kv_proj: ql2(&format!("{p}self_attn.k_proj"), &format!("{p}self_attn.v_proj"))?,
            o_proj: ql(&format!("{p}self_attn.o_proj"))?,
            q_norm: off(&format!("{p}self_attn.q_norm.weight"))?,
            k_norm: off(&format!("{p}self_attn.k_norm.weight"))?,
            router: off(&format!("{p}mlp.gate.weight"))?,
            shared_gate_up: ql2(&format!("{p}mlp.shared_expert.gate_proj"), &format!("{p}mlp.shared_expert.up_proj"))?,
            shared_down: ql(&format!("{p}mlp.shared_expert.down_proj"))?,
            shared_gate: off(&format!("{p}mlp.shared_expert_gate.weight"))?,
            experts: match store {
                Some(s) => MtpExperts::Store(s),
                None => MtpExperts::Int8 {
                    gate_up: ql(&format!("{p}mlp.experts.gate_up"))?,
                    down: ql(&format!("{p}mlp.experts.down"))?,
                },
            },
            arena,
        };
        // shapes the kernels are specialised for
        let chk = |what: &str, l: &QLin, n: usize, k: usize| {
            if l.n != n || l.k != k {
                Err(Error(format!("MTP {what}: shape {}x{} (expected {n}x{k})", l.n, l.k)))
            } else {
                Ok(())
            }
        };
        chk("fc_embedding", &w.fc_embedding, 2048, 2048)?;
        chk("fc_hidden", &w.fc_hidden, 2048, 2048)?;
        chk("q_proj", &w.q_proj, 8192, 2048)?;
        chk("kv_proj", &w.kv_proj, 1024, 2048)?;
        chk("o_proj", &w.o_proj, 2048, 4096)?;
        chk("shared gate_up", &w.shared_gate_up, 1024, 2048)?;
        chk("shared down", &w.shared_down, 2048, 512)?;
        if let MtpExperts::Int8 { gate_up, down } = &w.experts {
            chk("experts gate_up", gate_up, 1024, 2048)?;
            chk("experts down", down, 2048, 512)?;
        }
        for h in [&w.attn_hc, &w.mlp_hc, &w.mixer] {
            chk("hyper down", &h.down, 256, 8192)?;
            chk("hyper up", &h.up, 8192, 256)?;
        }
        Ok(w)
    }

    /// Checks what needs the read weights (the expert store's signs: one sign vector per layer) once the plan ran.
    pub fn finish(&mut self) -> Result<()> {
        match &mut self.experts {
            MtpExperts::Store(s) => s.finish(),
            MtpExperts::Int8 { .. } => Ok(()),
        }
    }

    /// Whether any projection is a trellis tensor.
    pub fn has_c8(&self) -> bool {
        self.lins().iter().any(|l| l.c8.is_some())
    }

    /// The dense projections (fc, hyper-connections, attention, shared expert).
    pub fn lins(&self) -> Vec<QLin> {
        let mut v = vec![self.fc_embedding, self.fc_hidden, self.q_proj, self.kv_proj, self.o_proj];
        v.extend([self.shared_gate_up, self.shared_down]);
        for h in [&self.attn_hc, &self.mlp_hc, &self.mixer] {
            v.extend([h.down, h.up]);
        }
        v
    }

    /// Bytes of the weights on the GPU (arena and expert bank).
    pub fn bytes(&self) -> u64 {
        self.arena.len() as u64 + if let MtpExperts::Store(s) = &self.experts { s.bytes } else { 0 }
    }

    pub fn arg(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena, offset: off }
    }
}

/// The base model's lm_head (INT8 g128 over vocabulary A) and its 4-bit copy (two-stage decode lm_head), as buffer
/// bindings: from the engine's arena or from a [`BaseHead`]. A trellis lm_head (src/c8.rs) replaces stage 1 by its
/// `s1` tensor and / or stage 2 by its rows1 `c8` tensor.
#[derive(Clone, Copy)]
pub struct LmHead<'a> {
    /// trellis stage 1 (rows4, stage-1 codec): words, f32 scales, signs (then w4 / s4 / b4 are not used)
    pub s1: Option<[Arg<'a>; 3]>,
    /// trellis stage 2 (rows1, C8): words, f32 scales, signs (then w8 / s8 / b8 are not used)
    pub c8: Option<[Arg<'a>; 3]>,
    pub rescore_bits: usize,
    /// bits per weight of the trellis stage 1 (4: the 512-bit stage-1 codec, 3: 384 bits)
    pub s1_bits: usize,
    /// both trellis stages rotate with the same signs (one x' serves both)
    pub share: bool,
    pub w8: Arg<'a>,
    pub s8: Arg<'a>,
    pub b8: Arg<'a>,
    pub w4: Arg<'a>,
    pub s4: Arg<'a>,
    pub b4: Arg<'a>,
    /// int32 [vocab_a]: vocabulary-A index -> token id
    pub vmap: Arg<'a>,
    pub vocab_a: usize,
}

/// Rows of the base embedding table (fp16 [vocab, 2048]).
pub trait Embeddings {
    /// Writes the embedding rows of `ids` to `out` (len = ids.len() * 2048, fp16 bits).
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()>;
}

/// Standalone base-model parts for the MTP head (what the engine already holds): lm_head INT8 (pread from
/// dense-remote.safetensors), lm4 = MLX quantize(dequantize(lm_head), 128, 4) built on the GPU (kMtpDeq8 + kMtpQuant4,
/// bit-exact with MLX, as the engine's build_lm4), vocab_map, and the embedding rows read on demand.
pub struct BaseHead {
    st: SafeTensors,
    pub lm8: [Buffer; 3],
    pub lm4: [Buffer; 3],
    pub vmap: Buffer,
    pub vocab_map: Vec<i32>,
    pub vocab_a: usize,
}

impl BaseHead {
    pub fn load(gpu: &Gpu, dense: &Path) -> Result<BaseHead> {
        let st = SafeTensors::open(dense)?;
        let lm8 = [
            st.buffer(gpu, "lm_head.weight", None)?,
            st.buffer(gpu, "lm_head.scales", None)?,
            st.buffer(gpu, "lm_head.biases", None)?,
        ];
        let vocab_a = st.info("lm_head.weight")?.shape[0];
        let k = st.info("lm_head.weight")?.shape[1] * 4;
        if k != 2048 {
            return Err(Error(format!("lm_head: {k} input columns (expected 2048)")));
        }
        let vocab_map = {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            st.file.read_exact_at(crate::gpu::bytes_of_mut(&mut v), tv.begin)?;
            v
        };
        crate::engine::check_vocab_a(vocab_map.len(), vocab_a)?;
        let ks =
            Kernels::build(gpu, &[specs::spec("kMtpDeq8").instance(&[]), specs::spec("kMtpQuant4").instance(&[])])?;
        let lm4 =
            [gpu.buffer(vocab_a * k / 2)?, gpu.buffer(vocab_a * k / 128 * 2)?, gpu.buffer(vocab_a * k / 128 * 2)?];
        let rows = 8192;
        let tmp = gpu.buffer(rows * k * 2)?;
        let (deq, qnt) = (ks.get("kMtpDeq8", &[])?, ks.get("kMtpQuant4", &[])?);
        let mut r0 = 0;
        while r0 < vocab_a {
            let r = rows.min(vocab_a - r0);
            gpu.run(|enc| {
                let a = [
                    Arg { buf: &lm8[0], offset: r0 * k },
                    Arg { buf: &lm8[1], offset: r0 * (k / 128) * 2 },
                    Arg { buf: &lm8[2], offset: r0 * (k / 128) * 2 },
                    Arg::from(&tmp),
                ];
                enc.dispatch(deq, &a, [r * k, 1, 1], [256, 1, 1])?;
                let q = [
                    Arg::from(&tmp),
                    Arg { buf: &lm4[0], offset: r0 * k / 2 },
                    Arg { buf: &lm4[1], offset: r0 * (k / 128) * 2 },
                    Arg { buf: &lm4[2], offset: r0 * (k / 128) * 2 },
                ];
                enc.dispatch(qnt, &q, [r * k / 4, 1, 1], [1024, 1, 1])
            })?;
            r0 += r;
        }
        gpu.unpin(&tmp);
        let vmap = gpu.buffer_from(&vocab_map)?;
        Ok(BaseHead { st, lm8, lm4, vmap, vocab_map, vocab_a })
    }

    pub fn lm_head(&self) -> LmHead<'_> {
        LmHead {
            s1: None,
            c8: None,
            rescore_bits: 8,
            s1_bits: 4,
            share: false,
            w8: Arg::from(&self.lm8[0]),
            s8: Arg::from(&self.lm8[1]),
            b8: Arg::from(&self.lm8[2]),
            w4: Arg::from(&self.lm4[0]),
            s4: Arg::from(&self.lm4[1]),
            b4: Arg::from(&self.lm4[2]),
            vmap: Arg::from(&self.vmap),
            vocab_a: self.vocab_a,
        }
    }
}

impl Embeddings for BaseHead {
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        let t = crate::engine::weights::embed_table(&self.st, 2048)?;
        let h = t.hidden;
        if out.len() < ids.len() * h {
            return Err(Error("embed_rows: output too small".into()));
        }
        for (j, &id) in ids.iter().enumerate() {
            t.read_row(&self.st.file, id as usize, &mut out[j * h..(j + 1) * h])?;
        }
        Ok(())
    }
}
