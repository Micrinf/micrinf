//! MTP head weights (mtp/mtp-int8.safetensors of the model directory) in one GPU arena, and the base model's lm_head as
//! the head uses it ([`LmHead`]).
use std::path::Path;

use crate::device::gpu::{Arg, Buffer, Error, Gpu, Result};
use crate::qwen4::weights::loader::Plan;
use crate::qwen4::weights::store::{
    check_store_json, codecs_of, plan_layer_bank, read_index, BankSigns, Format, LayerBank,
};
use micrinf_engine_common::format::safetensors::SafeTensors;
use micrinf_engine_common::model::{EXPERTS, H, HC, HD, HL, INTER, NH, NKV};

const ALIGN: usize = 256;

/// A trellis-coded linear (weights/trellis.rs, rows4) in the arena: byte offsets of its words `w` and f32 row scales `s`, out
/// rows, in columns.
#[derive(Clone, Copy, Debug)]
pub struct QLin {
    pub w: usize,
    pub s: usize,
    pub n: usize,
    pub k: usize,
    pub c8: C8Lin,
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

/// The routed experts of the MTP layer ([`MtpExperts`]): a one-layer trellis expert store `mtp/experts/` (store.json,
/// index.npy, experts.bin; layer 0, experts 0..255; fmt2 spec 6) read into a [`LayerBank`] and run on the routed-expert
/// kernels (experts_up / experts_down); the file's INT8 expert tensors, if it still has them, are not read.
///
/// Dense tensors are trellis-coded (weights/trellis.rs: `<base>.c8_words / c8_scales / c8_signs`, the file's `fmt2_c8` table);
/// such a tensor's INT8 keys are not read.
///
/// The safetensors data section starts at an offset = 3 mod 16, so tensors cannot be mapped in place: every tensor is
/// read into the arena at a 256-byte aligned offset (as the engine's dense arena). Projections the reference
/// `Model::load_mtp` fuses are placed back to back, which is exactly their row concatenation: k_proj + v_proj -> kv
/// (weights, scales, biases each contiguous), shared gate_proj + up_proj -> gate_up.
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
    /// the one-layer trellis store mtp/experts/ (experts_hadamard_sin + experts_up / experts_down)
    Store(MtpStore),
}

/// The MTP layer's trellis experts (mtp/experts/): the bank, its part codecs (the kernels are compiled for these) and
/// the size of experts.bin.
pub struct MtpStore {
    pub bank: LayerBank,
    pub codecs: Vec<crate::qwen4::weights::codec::Codec>,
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
        if index.iter().any(|e| e.layer != 0) || experts != (0..EXPERTS as i32).collect::<Vec<i32>>() {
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
    for g in groups {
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
    let buf = gpu.buffer_with_lock_prefix(size, crate::device::mlock::Prio::Hot, size)?;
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
        let Some(dir) = expert_store_dir(path) else {
            return Err(Error(
                "this model has no MTP expert store (mtp/experts/): it is an earlier edition, which this version no \
                 longer reads; download the model again"
                    .into(),
            ));
        };
        let store = MtpStore::plan(gpu, &dir, plan)?;
        let c8t = crate::qwen4::weights::trellis::C8Table::parse(&st)?.unwrap_or_default();
        let file = plan.open(path)?;
        let p = "layers.0.";
        // not read: the file's INT8 expert tensors (if any), a trellis tensor's INT8 keys
        let skip = |n: &str| {
            let int8_of_c8 = ["weight", "scales", "biases"].iter().any(|f| {
                n.strip_suffix(f)
                    .and_then(|b| b.strip_suffix('.'))
                    .is_some_and(|b| c8t.get(b, crate::qwen4::weights::trellis::Tag::C8).is_some())
            });
            int8_of_c8 || n.starts_with(&format!("{p}mlp.experts."))
        };
        let mut groups: Vec<Vec<String>> = Vec::new();
        let mut used = std::collections::HashSet::new();
        for (a, b2) in [
            (format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")),
            (format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")),
        ] {
            for f in ["c8_words", "c8_scales", "c8_signs"] {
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
        let earlier = |n: &str| {
            Error(format!(
                "MTP {n}: not a trellis tensor: this model is an earlier edition, which this version no longer reads; \
                 download the model again"
            ))
        };
        let ql = |n: &str| -> Result<QLin> {
            let Some(t) = c8t.get(n, crate::qwen4::weights::trellis::Tag::C8) else { return Err(earlier(n)) };
            if t.layout != crate::qwen4::weights::trellis::Layout::Rows4 {
                return Err(Error(format!("MTP {n}: a trellis projection must be in the rows4 layout")));
            }
            Ok(QLin {
                w: off(&t.key("words"))?,
                s: off(&t.key("scales"))?,
                n: t.rows,
                k: t.cols,
                c8: C8Lin { sg: off(&t.key("signs"))?, n0: t.rows, one_x: false },
            })
        };
        // fused (rows concatenated): first part's offsets, summed rows; a trellis pair keeps both sign vectors
        let ql2 = |a: &str, b2: &str| -> Result<QLin> {
            let x = ql(a)?;
            let y = ql(b2)?;
            let (cx, cy) = (x.c8, y.c8);
            let together = y.w == x.w + x.n * x.k && y.s == x.s + x.n * 4 && cy.sg == cx.sg + x.k;
            if !together || x.k != y.k {
                return Err(Error(format!("MTP {a} / {b2}: trellis pair not placed back to back")));
            }
            let one_x = c8t.signs_shared(a, b2, crate::qwen4::weights::trellis::Tag::C8);
            Ok(QLin { n: x.n + y.n, c8: C8Lin { n0: x.n, one_x, ..cx }, ..x })
        };
        let hyper = |h: &str, comb: bool| -> Result<HyperW> {
            let (down, up) = (ql(&format!("{h}input_mix_weight_down"))?, ql(&format!("{h}input_mix_weight_up"))?);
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
            experts: MtpExperts::Store(store),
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
        chk("fc_embedding", &w.fc_embedding, H, H)?;
        chk("fc_hidden", &w.fc_hidden, H, H)?;
        chk("q_proj", &w.q_proj, NH * 2 * HD, H)?;
        chk("kv_proj", &w.kv_proj, 2 * NKV * HD, H)?;
        chk("o_proj", &w.o_proj, H, NH * HD)?;
        chk("shared gate_up", &w.shared_gate_up, 2 * INTER, H)?;
        chk("shared down", &w.shared_down, H, INTER)?;
        for h in [&w.attn_hc, &w.mlp_hc, &w.mixer] {
            chk("hyper down", &h.down, HL, HC)?;
            chk("hyper up", &h.up, HC, HL)?;
        }
        Ok(w)
    }

    /// Checks what needs the read weights (the expert store's signs: one sign vector per layer) once the plan ran.
    pub fn finish(&mut self) -> Result<()> {
        match &mut self.experts {
            MtpExperts::Store(s) => s.finish(),
        }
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
        let MtpExperts::Store(s) = &self.experts;
        self.arena.len() as u64 + s.bytes
    }

    pub fn arg(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena, offset: off }
    }
}

/// The base model's two-stage decode lm_head over vocabulary A, as buffer bindings from the engine's arena: stage 1 is
/// the trellis `s1` tensor (weights/trellis.rs), stage 2 its rows1 `c8` tensor.
#[derive(Clone, Copy)]
pub struct LmHead<'a> {
    /// trellis stage 1 (rows4, stage-1 codec): words, f32 scales, signs
    pub s1: [Arg<'a>; 3],
    /// trellis stage 2 (rows1, C8): words, f32 scales, signs
    pub c8: [Arg<'a>; 3],
    pub rescore_bits: usize,
    /// bits per weight of the trellis stage 1 (4: the 512-bit stage-1 codec, 3: 384 bits)
    pub s1_bits: usize,
    /// both trellis stages rotate with the same signs (one x' serves both)
    pub share: bool,
    /// int32 [vocab_a]: vocabulary-A index -> token id
    pub vmap: Arg<'a>,
    pub vocab_a: usize,
}

/// Rows of the base embedding table (fp16 [vocab, 2048]).
pub trait Embeddings {
    /// Writes the embedding rows of `ids` to `out` (len = ids.len() * 2048, fp16 bits).
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()>;
}
