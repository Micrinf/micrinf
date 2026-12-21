//! Dense weights (`dense-remote.safetensors`) in one GPU arena (read through a [`Plan`]), the per-layer weight views,
//! state and activations the passes use, the check of the output vocabulary, and the block reads (`blockio`) of the
//! embedding and n-gram rows.
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

use crate::qwen4::weights::loader::Plan;
use blockio::BlockBuf;

use crate::device::gpu::{Buffer, Error, Gpu, Result};
use crate::qwen4::run::*;
use micrinf_engine_common::format::safetensors::{SafeTensors, TensorInfo};

/// Dense weights (`dense-remote.safetensors`) in one GPU arena. The file's tensors start at unaligned offsets
/// (= 14 mod 16), so they cannot be mapped in place: every tensor is read (through a [`Plan`]) into the arena at a
/// 256-byte aligned offset. Projections the MLX reference fuses at load (qkv + z, b + a, k + v, shared gate + up) are
/// placed back to back, which is exactly their row concatenation.
pub struct Arena {
    pub buf: Buffer,
    /// tensor name -> (byte offset in the arena, byte length, shape)
    pub map: HashMap<String, (usize, usize, Vec<usize>)>,
}

/// A group of tensors placed contiguously (in order) in the arena.
pub struct Group {
    pub names: Vec<String>,
}

const ALIGN: usize = 256;

impl Arena {
    /// Places `groups` (each contiguous, group starts 256-aligned) in a new arena and adds the reads of their
    /// tensors (from file `file` of `plan`, the open dense file) to `plan`.
    pub fn plan(gpu: &Gpu, st: &SafeTensors, groups: &[Group], plan: &mut Plan, file: usize) -> Result<Arena> {
        let mut map = HashMap::new();
        let mut off = 0usize;
        let mut jobs: Vec<(u64, usize, usize)> = Vec::new(); // (file offset, arena offset, len)
        for g in groups {
            off = off.div_ceil(ALIGN) * ALIGN;
            for n in &g.names {
                let t: &TensorInfo = st.info(n)?;
                let len = (t.end - t.begin) as usize;
                map.insert(n.clone(), (off, len, t.shape.clone()));
                jobs.push((t.begin, off, len));
                off += len;
            }
        }
        let buf = gpu.buffer(off.div_ceil(ALIGN) * ALIGN)?;
        for (fo, ao, len) in jobs {
            // SAFETY: disjoint ranges of a fresh buffer the GPU does not use before the plan ran
            unsafe { plan.add(file, fo, buf.raw_ptr().add(ao), len)? };
        }
        Ok(Arena { buf, map })
    }

    pub fn off(&self, name: &str) -> Result<usize> {
        self.map.get(name).map(|e| e.0).ok_or_else(|| Error(format!("weight {name} not loaded")))
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.map.get(name).map(|e| e.2.as_slice()).ok_or_else(|| Error(format!("weight {name} not loaded")))
    }
}

/// Every tensor of the dense file except the embedding table (read per token) and vocab_map, grouped so that the
/// fused projections are contiguous.
pub fn dense_groups(st: &SafeTensors, layers: usize) -> Vec<Group> {
    let mut used = std::collections::HashSet::new();
    let mut groups = Vec::new();
    let fuse =
        |parts: &[String], suffixes: &[&str], groups: &mut Vec<Group>, used: &mut std::collections::HashSet<String>| {
            for suf in suffixes {
                let names: Vec<String> = parts.iter().map(|p| format!("{p}.{suf}")).collect();
                if names.iter().all(|n| st.tensors.contains_key(n)) {
                    for n in &names {
                        used.insert(n.clone());
                    }
                    groups.push(Group { names });
                }
            }
        };
    for i in 0..layers {
        let p = format!("model.layers.{i}.");
        // trellis (words, scales, signs) pairs
        let q = ["c8_words", "c8_scales", "c8_signs", "c5_words", "c5_scales", "c5_signs"];
        fuse(&[format!("{p}linear_attn.in_proj_qkv"), format!("{p}linear_attn.in_proj_z")], &q, &mut groups, &mut used);
        fuse(
            &[format!("{p}linear_attn.in_proj_b"), format!("{p}linear_attn.in_proj_a")],
            &["weight"],
            &mut groups,
            &mut used,
        );
        fuse(&[format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")], &["weight"], &mut groups, &mut used);
        fuse(
            &[format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")],
            &q,
            &mut groups,
            &mut used,
        );
    }
    for name in st.tensors.keys() {
        // (the embedding table stays in the file: rows are read per token, EmbedTable)
        if used.contains(name) || name.starts_with("model.embed_tokens.") || name == "vocab_map" {
            continue;
        }
        groups.push(Group { names: vec![name.clone()] });
    }
    groups
}

/// The embedding table `model.embed_tokens` of dense-remote.safetensors, read per looked-up row from the file:
/// * F16: `.weight` F16 [vocab, hidden];
/// * trellis (`model.embed_tokens.c8_*`, rows1, weights/trellis.rs): a row's words and scale are read and decoded, e = signs *
///   H (value * scale) in f32 (one FWHT per token), then rounded to fp16.
#[derive(Clone, Debug)]
pub struct EmbedTable {
    ssd: Option<std::sync::Arc<std::fs::File>>,
    pub vocab: usize,
    pub hidden: usize,
    /// file offset of row 0 of the values
    w: u64,
    /// trellis: the tensor, the row scales (4 bytes per token kept in RAM: they lie far from the words, one more read
    /// per row), the signs
    c8: Option<(crate::qwen4::weights::trellis::TTensor, std::sync::Arc<[f32]>, Vec<i8>)>,
}

impl EmbedTable {
    /// The table of `st` for rows of `hidden` values (dtype and shapes checked).
    pub fn locate(st: &SafeTensors, hidden: usize) -> Result<EmbedTable> {
        let table = crate::qwen4::weights::trellis::C8Table::parse(st)?.unwrap_or_default();
        if let Some(t) = table.get("model.embed_tokens", crate::qwen4::weights::trellis::Tag::C8).cloned() {
            if t.layout != crate::qwen4::weights::trellis::Layout::Rows1 || t.cols != hidden {
                return Err(Error(format!("model.embed_tokens.c8: expected rows1 [vocab, {hidden}]")));
            }
            let (s, g) = (st.info(&t.key("scales"))?, st.info(&t.key("signs"))?);
            let (ssd, w) = if table.ssd_embed {
                use micrinf_engine_common::format::safetensors::{parse_json, Json};
                let f = std::fs::File::open(st.dir.join("embed-c8b/embed-c8b.bin"))?;
                let mut header = [0; 4096];
                f.read_exact_at(&mut header, 0)?;
                let j = parse_json(header.split(|&b| b == 0).next().unwrap(), "SSD embedding")?;
                if !matches!(j.get("format"),Some(Json::Str(v)) if v=="fmt2-embed-c8-v1")
                    || !matches!(j.get("layout"),Some(Json::Str(v)) if v=="rows1")
                    || !matches!(j.get("tail_biting"), Some(Json::Bool(true)))
                    || !j.get("consts").is_some_and(|v| {
                        crate::qwen4::weights::store::inst3_consts(v).ok()
                            == Some(crate::qwen4::weights::codec::Inst3Consts::C8)
                    })
                    || [
                        ("rows", t.rows),
                        ("cols", hidden),
                        ("data_offset", 4096),
                        ("row_bytes", hidden),
                        ("segment", 128),
                        ("rate_bits", 1024),
                    ]
                    .iter()
                    .any(|(key, value)| !matches!(j.get(key),Some(Json::Num(n)) if *n as usize==*value))
                    || f.metadata()?.len() != 4096 + t.word_bytes() as u64
                {
                    return Err(Error("invalid SSD embedding header or file size".into()));
                }
                (Some(std::sync::Arc::new(f)), 4096)
            } else {
                (None, st.info(&t.key("words"))?.begin)
            };
            let mut signs = vec![0u8; hidden];
            st.file.read_exact_at(&mut signs, g.begin)?;
            let signs = signs.into_iter().map(|b| b as i8).collect();
            if s.dtype != "F32" || s.end - s.begin != t.rows as u64 * 4 {
                return Err(Error(format!("model.embed_tokens.c8: scales must be F32 [{}]", t.rows)));
            }
            let mut scales = vec![0f32; t.rows];
            st.file.read_exact_at(crate::device::gpu::bytes_of_mut(&mut scales), s.begin)?;
            let s = scales.into();
            return Ok(EmbedTable { ssd, vocab: t.rows, hidden, w, c8: Some((t, s, signs)) });
        }
        let t = st.info("model.embed_tokens.weight")?;
        let bad = |m: String| Err(Error(format!("model.embed_tokens: {m}")));
        let vocab = t.shape.first().copied().unwrap_or(0);
        let fits = |t: &TensorInfo, cols: usize, el: u64| {
            t.shape == [vocab, cols] && t.end - t.begin == (vocab * cols) as u64 * el
        };
        match t.dtype.as_str() {
            "F16" if fits(t, hidden, 2) => Ok(EmbedTable { ssd: None, vocab, hidden, w: t.begin, c8: None }),
            d => bad(format!("weight {d} {:?}: expected F16 [vocab, {hidden}]", t.shape)),
        }
    }

    /// Row `token` (fp16 bits) into `out[..hidden]`, read from `file` (the safetensors file of [`Self::locate`]).
    pub fn read_row(&self, file: &std::fs::File, token: usize, out: &mut [u16]) -> Result<()> {
        self.read_row_with(file, token, &mut BlockBuf::default(), out)
    }

    fn read_row_with(&self, file: &std::fs::File, token: usize, buf: &mut BlockBuf, out: &mut [u16]) -> Result<()> {
        let h = self.hidden;
        if token >= self.vocab {
            return Err(Error(format!("token {token} out of the embedding table")));
        }
        // (the row's length is checked: an output shorter than `hidden` was written past its end before)
        let n = out.len();
        let out = out.get_mut(..h).ok_or_else(|| Error(format!("embedding row: output of {n} < {h}")))?;
        if let Some((t, scales, signs)) = &self.c8 {
            let row = t.word_bytes() / t.rows;
            let mut w = vec![0u32; row / 4];
            let f = self.ssd.as_deref().unwrap_or(file);
            crate::device::gpu::bytes_of_mut(&mut w).copy_from_slice(buf.read(
                f,
                self.w + (token * row) as u64,
                row,
            )?);
            crate::qwen4::weights::trellis::embed_row(&t.row_values(&w, 0), scales[token], signs, out);
            return Ok(());
        }
        crate::device::gpu::bytes_of_mut(out).copy_from_slice(buf.read(
            file,
            self.w + (token * h * 2) as u64,
            h * 2,
        )?);
        Ok(())
    }
}

/// The dense safetensors file with its embedding table, which is located on first use (once per file; another width:
/// located again). Dereferences to the file.
pub struct DenseFile {
    st: SafeTensors,
    embed: std::sync::OnceLock<std::result::Result<EmbedTable, String>>,
}

impl DenseFile {
    pub fn new(st: SafeTensors) -> DenseFile {
        DenseFile { st, embed: std::sync::OnceLock::new() }
    }
}

impl std::ops::Deref for DenseFile {
    type Target = SafeTensors;
    fn deref(&self) -> &SafeTensors {
        &self.st
    }
}

fn with_table<R>(st: &DenseFile, hidden: usize, f: impl FnOnce(&EmbedTable) -> Result<R>) -> Result<R> {
    match st.embed.get_or_init(|| EmbedTable::locate(st, hidden).map_err(|e| e.0)) {
        Ok(t) if t.hidden == hidden => f(t),
        Ok(_) => f(&EmbedTable::locate(st, hidden)?),
        Err(e) => Err(Error(e.clone())),
    }
}

/// The embedding table of `st` (a handle: the row scales are shared).
pub fn embed_table(st: &DenseFile, hidden: usize) -> Result<EmbedTable> {
    with_table(st, hidden, |t| Ok(t.clone()))
}

/// One row of the embedding table (fp16 bits), read from the file ([`EmbedTable`], located once per file and width).
pub fn read_embedding(st: &DenseFile, token: usize, hidden: usize, out: &mut [u16]) -> Result<()> {
    with_table(st, hidden, |t| t.read_row(&st.file, token, out))
}

/// Embedding rows of `tokens` into `out` ([n][hidden] fp16 bits) from table `t` of `file`: every different token's row is
/// read once (a 2,048-token chunk of real text has 200-700 of them), with up to 32 reads in flight (~75 us each,
/// latency-bound), and copied to its repeats.
pub fn read_rows(t: &EmbedTable, file: &std::fs::File, tokens: &[u32], out: &mut [u16]) -> Result<()> {
    let h = t.hidden;
    if out.len() < tokens.len() * h {
        return Err(Error(format!("embedding rows: output of {} < {} rows", out.len(), tokens.len())));
    }
    let d = blockio::distinct(tokens.iter().copied().enumerate());
    let mut rows: Vec<Option<&mut [u16]>> = out.chunks_mut(h).map(Some).collect();
    let reads = d.first.iter().map(|&(j, tok)| (tok as usize, rows[j].take().expect("one read per row"))).collect();
    blockio::each(reads, 32, |(tok, o), b| t.read_row_with(file, tok, b, o))?;
    for (j, src) in d.again {
        out.copy_within(src * h..(src + 1) * h, j * h);
    }
    Ok(())
}

/// [`read_rows`] from the table of `st` (located once, as [`read_embedding`]: locating a trellis table parses the
/// file's C8 metadata and reads its signs: ~10 ms per tree pass of the 3.8-bit trellis model when done per call).
pub fn read_embeddings(st: &DenseFile, tokens: &[u32], hidden: usize, out: &mut [u16]) -> Result<()> {
    with_table(st, hidden, |t| read_rows(t, &st.file, tokens, out))
}

/// Embedding rows by token kept in memory (fp16, 4 KB each at hidden 2048; cleared when full), so the rows of recent
/// tokens (verify inputs, drafts, a stream's next token) are read from the SSD once.
#[derive(Default)]
pub struct EmbCache(std::sync::RwLock<std::collections::HashMap<u32, Box<[u16]>>>);

impl EmbCache {
    /// Rows kept (32 MB at hidden 2048).
    pub const ROWS: usize = 8192;

    /// Rows of `ids` (`hidden` values each) into `out`: cached ones copied, the others read in one call
    /// `read(missing ids, their rows)` and kept.
    pub fn rows(
        &self,
        ids: &[u32],
        hidden: usize,
        out: &mut [u16],
        read: impl FnOnce(&[u32], &mut [u16]) -> Result<()>,
    ) -> Result<()> {
        if out.len() < ids.len() * hidden {
            return Err(Error(format!("embedding rows: output of {} < {} rows", out.len(), ids.len())));
        }
        let mut miss = Vec::new();
        {
            let c = self.0.read().unwrap();
            for (j, t) in ids.iter().enumerate() {
                match c.get(t) {
                    Some(r) => out[j * hidden..(j + 1) * hidden].copy_from_slice(r),
                    None => miss.push(j),
                }
            }
        }
        if miss.is_empty() {
            return Ok(());
        }
        let mid: Vec<u32> = miss.iter().map(|&j| ids[j]).collect();
        let mut rows = vec![0u16; mid.len() * hidden];
        read(&mid, &mut rows)?;
        let mut c = self.0.write().unwrap();
        if c.len() + mid.len() > Self::ROWS {
            c.clear();
        }
        for (k, &j) in miss.iter().enumerate() {
            let r = &rows[k * hidden..(k + 1) * hidden];
            out[j * hidden..(j + 1) * hidden].copy_from_slice(r);
            c.insert(ids[j], r.to_vec().into_boxed_slice());
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ weights
/// A trellis-coded linear in the arena: `w` the words (rows4 or rows1), `s` the f32 row scales, the signs in [`C8Lin`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct QLin {
    pub(crate) w: usize,
    pub(crate) s: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) bits: usize,
    pub(crate) c8: C8Lin,
}
/// The trellis part of a [`QLin`] (weights/trellis.rs).
#[derive(Clone, Copy, Debug)]
pub(crate) struct C8Lin {
    /// i8 signs of the input rotation (a second tensor's right after, K further on)
    pub(crate) sg: usize,
    /// rows of the first tensor (fused pairs: rows n0.. read the second tensor's x'); n for one tensor
    pub(crate) n0: usize,
    /// bits per weight of the second tensor of a fused pair whose tensors have different rates (0: the same as the
    /// first's `QLin::bits`)
    pub(crate) bits2: usize,
    /// a fused pair whose tensors share their signs (`signs_shared_with`): one x' serves both
    pub(crate) one_x: bool,
}
impl QLin {
    /// The `CK` of the trellis dense kernels (kernels/dense.metal DenseCodec): the bits per weight of the tensor; a fused
    /// pair of two rates: the first tensor's, and the second's shifted left by 4.
    pub(crate) fn ck(&self) -> usize {
        self.bits | self.c8.bits2 << 4
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct HLin {
    pub(crate) w: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

pub(crate) struct HyperW {
    pub(crate) norm: usize,
    pub(crate) down: QLin,
    pub(crate) up: QLin,
    pub(crate) inject: Option<HLin>,
}
pub(crate) struct LinW {
    pub(crate) qkvz: QLin,
    pub(crate) ba: HLin,
    pub(crate) conv_w: usize,
    pub(crate) alog: usize,
    pub(crate) dtb: usize,
    pub(crate) nw: usize,
    pub(crate) out: QLin,
}
pub(crate) struct AttnW {
    pub(crate) q: QLin,
    pub(crate) kv: HLin,
    pub(crate) iqk: HLin,
    pub(crate) qn: usize,
    pub(crate) kn: usize,
    pub(crate) iqn: usize,
    pub(crate) ikn: usize,
    pub(crate) o: QLin,
}
pub(crate) struct PleW {
    pub(crate) key: HLin,
    pub(crate) val: HLin,
    pub(crate) norm_key: usize,
    pub(crate) norm_query: usize,
    pub(crate) norm_conv: usize,
    pub(crate) conv_w: usize,
}
pub(crate) struct SpecialExpert {
    pub(crate) e: i32,
    pub(crate) gu: Buffer,
    pub(crate) dn: Buffer,
}
pub(crate) struct MoeW {
    pub(crate) router: HLin,
    pub(crate) sgu: QLin,
    pub(crate) sdown: QLin,
    pub(crate) sgate: usize,
    pub(crate) bank: LayerBank,
    pub(crate) special: Option<SpecialExpert>,
}
pub(crate) enum Mixer {
    Lin(LinW),
    Attn(AttnW),
}
pub(crate) struct LayerW {
    pub(crate) ple: Option<PleW>,
    pub(crate) attn_hc: HyperW,
    pub(crate) mixer: Mixer,
    pub(crate) mlp_hc: HyperW,
    pub(crate) moe: MoeW,
}

// ------------------------------------------------------------------ state
pub(crate) struct LayerState {
    /// DeltaNet: state [NV][DV][DK] f32 (in place), conv state ping-pong [2][3][CD] fp16
    pub(crate) st: Option<Buffer>,
    pub(crate) conv: Option<[Buffer; 2]>,
    /// attention: K, V [NKV][CAP][HD], indexer keys [CAP][128], group keys [CAP/4][128]
    pub(crate) kc: Option<Buffer>,
    pub(crate) vc: Option<Buffer>,
    pub(crate) ik: Option<Buffer>,
    pub(crate) kg: Option<Buffer>,
}

/// Activations and small per-token buffers (shared by all layers; stages are separated by barriers).
pub(crate) struct Act {
    pub(crate) hx: Buffer,
    pub(crate) inv: Buffer,
    pub(crate) dn: Buffer,
    pub(crate) bi: Buffer,
    pub(crate) mixed: Buffer,
    pub(crate) inj: Buffer,
    pub(crate) qkvz: Buffer,
    pub(crate) ba: Buffer,
    pub(crate) hout: Buffer,
    pub(crate) qg: Buffer,
    pub(crate) kv: Buffer,
    pub(crate) qk: Buffer,
    pub(crate) q: Buffer,
    pub(crate) og: Buffer,
    /// the parts of the attention sums (attention_keys_nax)
    pub(crate) part: Buffer,
    pub(crate) iq: Buffer,
    pub(crate) sc: Buffer,
    pub(crate) toks: Buffer,
    pub(crate) rl: Buffer,
    pub(crate) idx: Buffer,
    pub(crate) w: Buffer,
    pub(crate) xh: Buffer,
    pub(crate) h: Buffer,
    pub(crate) y: Buffer,
    pub(crate) sgu: Buffer,
    pub(crate) sh: Buffer,
    pub(crate) sg: Buffer,
    pub(crate) spgu: Buffer,
    pub(crate) spa: Buffer,
    pub(crate) spy: Buffer,
    pub(crate) emb: Buffer,
    pub(crate) emb_row: Buffer,
    pub(crate) knr: Buffer,
    pub(crate) kn: Buffer,
    pub(crate) qn: Buffer,
    pub(crate) val: Buffer,
    pub(crate) gv: Buffer,
    pub(crate) gvn: Buffer,
    pub(crate) ple: [Buffer; 2],
    pub(crate) logits: Buffer,
    /// x' of the final hidden state for a trellis lm_head (stage 1, then stage 2 when its signs differ) [2][H]
    pub(crate) xlm: Buffer,
    /// x' of a trellis hyper down (hyper_down_rotate) [8192] fp16
    pub(crate) c8h: Buffer,
    pub(crate) cand: Buffer,
    pub(crate) out: Buffer,
    /// per-token int params: [pos, attention keys, group to finish, groups, T, 0, 0, 0]
    pub(crate) prm: Buffer,
    /// float constants: [log2(theta), 1/sqrt(hd), sqrt(hidden), sqrt(128), theta]
    pub(crate) fc: Buffer,
    /// deltanet [eps, eps / dk, 1 / sqrt(dk)]
    pub(crate) dprm: Buffer,
    /// per layer [special expert id or -1, 0]
    pub(crate) spprm: Buffer,
    pub(crate) dh: Buffer,
    /// the row count 1 (dense_int8_matvec_rows_nax's nr in decode steps)
    pub(crate) one: Buffer,
    /// 0 ..= SCORE_ROWS (the row counts of attention_indexer_scores_nax)
    pub(crate) counts: Buffer,
    pub(crate) vmap: Buffer,
}

/// What differs between the recorded command lists of two decode steps: everything else (position, KV length,
/// group count, token, n-gram row, experts) lives in GPU buffers, so a variant's list is recorded once and replayed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Variant {
    /// sequence (context/seq.rs: its state buffers and KV offsets are bound)
    pub(crate) slot: usize,
    /// conv-state ping-pong parity
    pub(crate) par: usize,
    /// sparse attention (context > 2051 tokens): indexer scoring + top-k
    pub(crate) sparse: bool,
    /// this token completes an indexer group (its pooled key is computed)
    pub(crate) group_done: bool,
    /// tiered KV (context/tiered.rs): the selection among resident pages, mapped to slot rows
    pub(crate) tier: bool,
}

/// The output vocabulary ("vocabulary A") is whatever the dense file holds: `vocab_map` [V] (logits index -> token id)
/// and lm_head [V, ...]. The lm_head kernels compute 4 rows per simdgroup without a tail,
/// so V must be a multiple of 4; the block top-k kernels need TOPK real rows in a partial last block; the penalty
/// bitmap and argmax take any V.
pub(crate) fn check_vocab_a(vocab_a: usize, lm_rows: usize) -> Result<()> {
    if vocab_a != lm_rows {
        return Err(Error(format!("vocab_map has {vocab_a} entries but lm_head has {lm_rows} rows")));
    }
    if vocab_a == 0 || !vocab_a.is_multiple_of(4) {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: must be a positive multiple of 4 (lm_head GEMV)"
        )));
    }
    // the stage-1 top-k (head_block_topk / head_penalty_topk) takes TOPK candidates per block of BLOCK rows: a last
    // block with fewer real rows would rank its padding among them
    let tail = vocab_a % BLOCK;
    if tail != 0 && tail < TOPK {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: its last block of {tail} rows is below {TOPK} (lm_head top-k)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_vocabularies() {
        // the model's heads: a (148,104 rows; last block 648) and full (248,320; last block 512)
        assert!(check_vocab_a(148_104, 148_104).is_ok());
        assert!(check_vocab_a(248_320, 248_320).is_ok());
        assert!(check_vocab_a(4096, 4096).is_ok());
        assert!(check_vocab_a(148_104, 148_100).is_err());
        assert!(check_vocab_a(4098, 4098).is_err(), "not a multiple of 4");
        assert!(check_vocab_a(4096 + 60, 4096 + 60).is_err(), "a last block of 60 rows");
        assert!(check_vocab_a(4096 + 64, 4096 + 64).is_ok());
    }

    /// An output shorter than the row is refused (it was written past its end)
    #[test]
    fn embedding_row_output_checked() {
        let dir = std::env::temp_dir().join(format!("micrinf-emb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        // 3 rows of hidden 4 (fp16)
        let hdr = r#"{"model.embed_tokens.weight":{"dtype":"F16","shape":[3,4],"data_offsets":[0,24]}}"#;
        let mut f = (hdr.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(hdr.as_bytes());
        f.extend((0..12u16).flat_map(|v| v.to_le_bytes()));
        std::fs::write(&path, &f).unwrap();
        let st = DenseFile::new(SafeTensors::open(&path).unwrap());
        let mut out = vec![0u16; 4];
        read_embedding(&st, 1, 4, &mut out).unwrap();
        assert_eq!(out, [4, 5, 6, 7]);
        let mut short = vec![0u16; 3];
        assert!(read_embedding(&st, 1, 4, &mut short).is_err());
        // several rows: repeats get the same values, the rest of the output is left alone
        let mut rows = vec![7u16; 6 * 4];
        read_embeddings(&st, &[2, 0, 2, 2, 1], 4, &mut rows).unwrap();
        assert_eq!(rows, [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11, 4, 5, 6, 7, 7, 7, 7, 7]);
        read_embeddings(&st, &[], 4, &mut rows).unwrap();
        assert!(read_embeddings(&st, &[2, 3], 4, &mut rows).is_err());
        assert!(read_embeddings(&st, &[0, 0, 0, 0, 0, 0, 0], 4, &mut rows).is_err());
        assert!(read_embedding(&st, 3, 4, &mut out).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Small random reads of table rows (embedding rows, n-gram rows) from the SSD.
pub(crate) mod blockio {
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    use crate::device::gpu::{Error, Result};

    /// The unit of the reads (the SSD's block size; also the blocks of the C8 n-gram table).
    const BLOCK: usize = 4096;
    const PAGE: usize = 16384;

    #[derive(Clone)]
    #[repr(C, align(16384))]
    struct Page([u8; PAGE]);

    /// A row is read as the whole 4 KB blocks around it into a 16 KB aligned buffer: an `F_NOCACHE` read that is aligned on
    /// both sides goes straight from the SSD to the buffer, an unaligned one is served through page cache pages that are
    /// allocated and thrown away (M5 MacBook Air, 64 threads, real prompts: 255 K against 190 K reads/s for the 132-byte
    /// n-gram rows).
    ///
    /// A page-aligned read buffer, reused from row to row (it grows to the largest row).
    #[derive(Default)]
    pub struct BlockBuf(Vec<Page>);

    impl BlockBuf {
        /// The `len` bytes of `file` at `off`.
        pub fn read(&mut self, file: &File, off: u64, len: usize) -> std::io::Result<&[u8]> {
            let head = (off % BLOCK as u64) as usize;
            let (start, need) = (off - head as u64, head + len);
            let want = need.next_multiple_of(BLOCK);
            if self.0.len() * PAGE < want {
                self.0.resize(want.div_ceil(PAGE), Page([0; PAGE]));
            }
            // SAFETY: at least `want` initialized bytes (`Page` is PAGE bytes without padding), borrowed mutably with self
            let buf = unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u8>(), want) };
            let mut got = 0;
            // (the last block of a file may be short: only the row itself must be there)
            while got < need {
                match file.read_at(&mut buf[got..], start + got as u64) {
                    Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
            Ok(&buf[head..need])
        }
    }

    /// Runs `f` on every job, on up to `threads` threads with a read buffer each (one job: on the calling thread). The
    /// first error ends that thread's jobs and is returned.
    pub fn each<J: Send>(
        jobs: Vec<J>,
        threads: usize,
        f: impl Fn(J, &mut BlockBuf) -> Result<()> + Sync,
    ) -> Result<()> {
        let n = threads.min(jobs.len());
        if n <= 1 {
            let mut b = BlockBuf::default();
            return jobs.into_iter().try_for_each(|j| f(j, &mut b));
        }
        let mut parts: Vec<Vec<J>> = (0..n).map(|_| Vec::with_capacity(jobs.len().div_ceil(n))).collect();
        jobs.into_iter().enumerate().for_each(|(i, j)| parts[i % n].push(j));
        let f = &f;
        std::thread::scope(|s| {
            let hs: Vec<_> = parts
                .into_iter()
                .map(|p| {
                    s.spawn(move || {
                        let mut b = BlockBuf::default();
                        p.into_iter().try_for_each(|j| f(j, &mut b))
                    })
                })
                .collect();
            let rs: Vec<Result<()>> =
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("row read thread".into())))).collect();
            rs.into_iter().collect()
        })
    }

    /// Splits `rows` (the table row of each output row) into the first output row of every different one and the repeats
    /// as (output row, output row that has the same values).
    pub fn distinct<K: Copy + Eq + std::hash::Hash>(rows: impl Iterator<Item = (usize, K)>) -> Distinct<K> {
        let mut at = std::collections::HashMap::<K, usize>::new();
        let mut d = Distinct { first: Vec::new(), again: Vec::new() };
        for (o, k) in rows {
            match at.entry(k) {
                std::collections::hash_map::Entry::Occupied(e) => d.again.push((o, *e.get())),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(o);
                    d.first.push((o, k));
                }
            }
        }
        d
    }

    /// Result of [`distinct`].
    pub struct Distinct<K> {
        pub first: Vec<(usize, K)>,
        pub again: Vec<(usize, usize)>,
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn reads_rows_at_any_offset() {
            let p = std::env::temp_dir().join(format!("micrinf-blockio-{}", std::process::id()));
            let data: Vec<u8> = (0..3 * PAGE + 777).map(|i| (i * 31 + i / 251) as u8).collect();
            std::fs::write(&p, &data).unwrap();
            for nocache in [false, true] {
                let f = File::open(&p).unwrap();
                if nocache {
                    crate::qwen4::weights::ngram::set_nocache(&f);
                }
                let mut b = BlockBuf::default();
                for (off, len) in [
                    (0, 1),
                    (4095, 2),
                    (100, 132),
                    (4096, 4096),
                    (5000, PAGE + 1),
                    (data.len() - 5, 5),
                    (data.len(), 0),
                ] {
                    assert_eq!(b.read(&f, off as u64, len).unwrap(), &data[off..off + len], "{off} {len}");
                }
                // past the end: an error, not stale bytes of the buffer
                assert!(b.read(&f, data.len() as u64 - 5, 6).is_err());
                assert!(b.read(&f, 1 << 20, 1).is_err());
            }
            let _ = std::fs::remove_file(&p);
        }

        #[test]
        fn each_runs_every_job_once_and_reports_errors() {
            for n in [0usize, 1, 5, 200] {
                let mut out = vec![0u32; n];
                each(out.iter_mut().enumerate().collect(), 8, |(i, o), _| {
                    *o += i as u32 + 1;
                    Ok(())
                })
                .unwrap();
                assert!(out.iter().enumerate().all(|(i, &o)| o == i as u32 + 1));
            }
            let r = each((0..100).collect(), 8, |i, _| if i == 63 { Err(Error("63".into())) } else { Ok(()) });
            assert_eq!(r.unwrap_err().0, "63");
            let r = each((0..100).collect(), 8, |i, _| if i == 63 { panic!("job") } else { Ok(()) });
            assert!(r.is_err());
        }

        #[test]
        fn distinct_rows() {
            let d = distinct([7, 3, 7, 7, 9, 3].into_iter().enumerate());
            assert_eq!(d.first, [(0, 7), (1, 3), (4, 9)]);
            assert_eq!(d.again, [(2, 0), (3, 0), (5, 1)]);
        }
    }
}
