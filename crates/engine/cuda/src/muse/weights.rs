//! Loading Muse Glimmer: the folder of the Mac edition (per-layer 3INST trellis files, head, embedding, norms, the DFlash2
//! draft) plus, when present, its v5 pack: the CUDA edition's `cuda/` folder, else the Mac edition's `pack/` ([`pack_dir`];
//! `manifest.json`, `L<ll>/<matrix>.<fmt>.safetensors`, smaller codes for most layer matrices) and the draft's re-encodes
//! (`draft/` in it, [`crate::muse::draft`]). A matrix the pack has replaces the base one, whose codes a slim folder does not
//! have; the rotation signs are always the base's.
//!
//! Everything on the GPU lives in one allocation ([`Arena`]): a first pass over the file headers counts it, a second
//! fills it (separate allocations of ~1,500 tensors lose about 220 MiB to rounding, too much on a 10 GB GPU). The
//! embedding stays in page-locked host memory mapped into the GPU (one row per token is read).
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use micrinf_engine_common::model::muse as m;

use crate::cuda::{copy_h2d, DevBuf, HostBuf};
use crate::muse::codes::{self, Format};
use crate::safetensors::SafeTensors;
use crate::util::{as_bytes, Error, Result};

/// The folders of a model folder that hold its v5 pack, in the order they are looked for: the CUDA edition's `cuda/`, then
/// the Mac edition's `pack/`.
pub const PACK_DIRS: [&str; 2] = ["cuda", "pack"];

/// The formats of a v5 pack's files (`<matrix>.<fmt>.safetensors`), whether or not the kernels are built for them.
const PACK_FORMATS: [&str; 13] = [
    "t4_1.5",
    "t4_1.75",
    "t4_2",
    "t4_2.25",
    "t4_2.5",
    "t4_2.75",
    "n3f_3",
    "n3f2_3.5",
    "n3f2_4",
    "r16_1_u",
    "bw16_1_x1",
    "r16_2_x1",
    "h8_3_x1",
];

/// The pack of the model folder `dir`: the first of [`PACK_DIRS`] with a `manifest.json`, if any.
pub fn pack_dir(dir: &Path) -> Option<PathBuf> {
    PACK_DIRS.iter().map(|d| dir.join(d)).find(|p| p.join("manifest.json").is_file())
}

/// The draft's re-encodes in the model folder `dir`: `draft/` of the first of [`PACK_DIRS`] that has one.
pub fn draft_map(dir: &Path) -> Option<PathBuf> {
    PACK_DIRS.iter().map(|d| dir.join(d).join("draft")).find(|p| p.is_dir())
}

/// The single device allocation of the model: weights, KV, activations. `counting`: only sizes (no data is read).
pub struct Arena {
    buf: Option<DevBuf>,
    pub used: usize,
}

impl Arena {
    pub fn counting() -> Arena {
        Arena { buf: None, used: 0 }
    }
    pub fn filling(total: usize) -> Result<Arena> {
        Ok(Arena { buf: Some(DevBuf::new(total)?), used: 0 })
    }
    pub fn fill(&self) -> bool {
        self.buf.is_some()
    }
    /// `n` bytes (256-aligned): their device address (in a counting pass an address past 0 that is never used).
    pub fn take(&mut self, n: usize) -> u64 {
        let at = self.used.div_ceil(256) * 256;
        self.used = at + n;
        match &self.buf {
            Some(b) => {
                assert!(self.used <= b.len, "arena: {} of {} bytes", self.used, b.len);
                b.at(at)
            }
            None => 256 + at as u64,
        }
    }
    /// `n` bytes holding `data()` (called only when filling; it must give `n` bytes).
    pub fn put(&mut self, n: usize, data: impl FnOnce() -> Result<Vec<u8>>) -> Result<u64> {
        let at = self.take(n);
        if self.fill() {
            let d = data()?;
            if d.len() != n {
                return Err(Error(format!("arena: {} bytes given for {n}", d.len())));
            }
            copy_h2d(at, &d)?;
        }
        Ok(at)
    }
    /// `n` zeroed bytes.
    pub fn zeroed(&mut self, n: usize) -> Result<u64> {
        let at = self.take(n);
        if self.fill() {
            crate::cuda::zero_at(at, n)?;
        }
        Ok(at)
    }
}

/// One matrix on the GPU: n rows of k columns in `format`, its row scales (`code * scale / 32`) and the rotation signs of
/// its input.
#[derive(Clone, Debug)]
pub struct Lin {
    pub format: Format,
    pub n: usize,
    pub k: usize,
    pub w: u64,
    pub scale: u64,
    pub signs: u64,
    /// split-K across warps also for n >= 16384 at up to 16 rows (the draft's big matrices: measured faster there)
    pub split16: bool,
}

/// The bytes of a tensor.
pub fn read(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let t = st.info(name)?;
    let mut v = vec![0u8; (t.end - t.begin) as usize];
    st.file.read_exact_at(&mut v, t.begin).map_err(|e| Error(format!("{}: {name}: {e}", st.dir.display())))?;
    Ok(v)
}
fn words_of(b: Vec<u8>) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn floats_of(b: Vec<u8>) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn bytes_of_words(w: Vec<u32>) -> Vec<u8> {
    as_bytes(&w).to_vec()
}

pub fn open(path: &Path) -> Result<SafeTensors> {
    SafeTensors::open(path).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))
}

/// A BF16 norm weight as f32 (`centered`: stored as weight - 1, the target's layer norms).
pub fn norm(ar: &mut Arena, st: &SafeTensors, name: &str, centered: bool) -> Result<u64> {
    let n = st.info(name)?.shape.iter().product::<usize>();
    ar.put(n * 4, || {
        let b = read(st, name)?;
        let add = if centered { 1.0 } else { 0.0 };
        let f: Vec<f32> =
            b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) + add).collect();
        Ok(as_bytes(&f).to_vec())
    })
}

/// A plain tensor (bf16 rows, signs, scales) as stored.
pub fn raw(ar: &mut Arena, st: &SafeTensors, name: &str) -> Result<u64> {
    let t = st.info(name)?;
    ar.put((t.end - t.begin) as usize, || read(st, name))
}

/// A matrix of the base model (`<name>.weight_trellis` [n / 4][nw][4][segs], `.weight_tscale`, `.weight_tsigns`).
pub fn base_lin(ar: &mut Arena, st: &SafeTensors, name: &str) -> Result<Lin> {
    let key = format!("{name}.weight_trellis");
    let s = st.info(&key)?.shape.clone();
    let [q, nw, four, segs] = s[..] else { return Err(Error(format!("{key}: shape {s:?}"))) };
    if four != 4 {
        return Err(Error(format!("{key}: shape {s:?}")));
    }
    let (n, k) = (q * 4, segs * 128);
    let format = if nw == 32 { Format::C8 } else { Format::Trellis(nw * 32) };
    if !format.built() || n % 32 != 0 {
        return Err(Error(format!("{key}: {} bits per segment: not supported by the CUDA kernels", nw * 32)));
    }
    let w = ar
        .put(n * segs * nw * 4, || Ok(bytes_of_words(codes::stage_trellis(&words_of(read(st, &key)?), n, segs, nw))))?;
    let scale = raw(ar, st, &format!("{name}.weight_tscale"))?;
    let signs = raw(ar, st, &format!("{name}.weight_tsigns"))?;
    Ok(Lin { format, n, k, w, scale, signs, split16: false })
}

/// The signs of a base matrix (to check which rotations are shared).
pub fn signs_of(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    read(st, &format!("{name}.weight_tsigns"))
}

/// A matrix of the v5 pack (or of the draft's re-encodes) in file `path` of format `fmt`: `words` [n][segs][nw] and
/// `rscale` [n] with the metadata `step` (T4, TF), or the level indices `z` [n][k] with `cal_s` (*x1). The signs are the
/// base matrix's (`signs`, already on the GPU).
pub fn pack_lin(ar: &mut Arena, path: &Path, fmt: &str, n: usize, k: usize, signs: u64) -> Result<Lin> {
    let st = open(path)?;
    let segs = k / 128;
    let rs = st.info("rscale")?;
    if rs.shape != [n] {
        return Err(Error(format!("{}: rscale of shape {:?}, expected [{n}]", path.display(), rs.shape)));
    }
    let x1 = fmt.ends_with("_x1");
    let (format, meta) = if x1 {
        (Format::of_pack(fmt, 0)?, "cal_s")
    } else {
        let s = st.info("words")?.shape.clone();
        if s.len() != 3 || s[0] != n || s[1] != segs {
            return Err(Error(format!("{}: words of shape {s:?} for {n} x {k}", path.display())));
        }
        (Format::of_pack(fmt, s[2])?, "step")
    };
    let step: f64 = st
        .metadata
        .get(meta)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Error(format!("{}: metadata {meta} missing", path.display())))?;
    let nw = format.words();
    let w = ar.put(n * segs * nw * 4, || {
        let out = if x1 {
            codes::stage_x1(&read(&st, "z")?, n, k, nw)
        } else {
            let w = words_of(read(&st, "words")?);
            if format.fm() {
                codes::fm_permute(&w, n, segs, format)
            } else {
                codes::stage_rows(&w, n, segs, nw)
            }
        };
        Ok(bytes_of_words(out))
    })?;
    // the row scale of the products: step * rscale * 32 / sqrt(512) (the pack's codes are in units of step / 32 of the
    // rotated domain of a 512-column block)
    let scale = ar.put(n * 4, || {
        let rs = floats_of(read(&st, "rscale")?);
        let f: Vec<f32> = rs.iter().map(|&r| (step * r as f64 * (32.0 / 512f64.sqrt())) as f32).collect();
        Ok(as_bytes(&f).to_vec())
    })?;
    Ok(Lin { format, n, k, w, scale, signs, split16: false })
}

/// The pack's file of matrix `name` of layer `layer` (`L<ll>/<name>.<fmt>.safetensors`) and its format, if it has one.
pub fn pack_file(pack: &Path, layer: usize, name: &str) -> Result<Option<(PathBuf, String)>> {
    file_in(&pack.join(format!("L{layer:02}")), name)
}

/// The file `<name>.<fmt>.safetensors` of the folder `dir` and its format (one of [`PACK_FORMATS`]), if it has one (none
/// without the folder). A format the kernels are not built for is refused when the file is read ([`Format::of_pack`]),
/// never passed over: a slim folder has no other codes of the matrix.
pub fn file_in(dir: &Path, name: &str) -> Result<Option<(PathBuf, String)>> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error(format!("{}: {e}", dir.display()))),
    };
    let pre = format!("{name}.");
    for e in rd.flatten() {
        let f = e.file_name().to_string_lossy().into_owned();
        if let Some(fmt) = f.strip_prefix(&pre).and_then(|r| r.strip_suffix(".safetensors")) {
            if PACK_FORMATS.contains(&fmt) {
                return Ok(Some((e.path(), fmt.to_string())));
            }
        }
    }
    Ok(None)
}

/// One layer of the target.
pub struct Layer {
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub gate: Lin,
    pub o: Lin,
    pub up_gate: Lin,
    pub up: Lin,
    pub down: Lin,
    pub in_norm: u64,
    pub post_attn: u64,
    pub pre_ffn: u64,
    pub post_ffn: u64,
    pub sliding: bool,
}

/// The target's weights.
pub struct Weights {
    pub layers: Vec<Layer>,
    pub head: Lin,
    pub final_norm: u64,
    /// the embedding's 8-bit trellis rows in mapped host memory (None in a counting pass)
    pub embed: Option<HostBuf>,
    pub embed_scale: u64,
    pub embed_signs: u64,
    /// matrices from the pack / from the base model
    pub from_pack: usize,
    pub from_base: usize,
}

const LM: &str = "model.language_model.";

/// The target's matrices: (name in the base files, name in the pack, n, k).
fn matrices() -> [(&'static str, &'static str, usize, usize); 8] {
    let (qd, kd) = (m::NH * m::HD, m::NKV * m::HD);
    [
        ("self_attn.q_proj", "q_proj", qd, m::H),
        ("self_attn.k_proj", "k_proj", kd, m::H),
        ("self_attn.v_proj", "v_proj", kd, m::H),
        ("self_attn.gate_proj", "agate", qd, m::H),
        ("self_attn.o_proj", "o_proj", m::H, qd),
        ("mlp.gate_proj", "gate_proj", m::FF, m::H),
        ("mlp.up_proj", "up_proj", m::FF, m::H),
        ("mlp.down_proj", "down_proj", m::H, m::FF),
    ]
}

impl Weights {
    /// The target of the model folder `dir` (with its pack when present, [`pack_dir`]).
    pub fn load(ar: &mut Arena, dir: &Path) -> Result<Weights> {
        let pack = pack_dir(dir);
        let norms = open(&dir.join("norms.safetensors"))?;
        let (mut from_pack, mut from_base) = (0, 0);
        let mut layers = Vec::with_capacity(m::LAYERS);
        for i in 0..m::LAYERS {
            let base = open(&dir.join(format!("L{i:02}.safetensors")))?;
            let p = format!("{LM}layers.{i}.");
            let mut lins = Vec::with_capacity(8);
            let mut signs = Vec::with_capacity(8);
            for (sub, short, n, k) in matrices() {
                let name = format!("{p}{sub}");
                signs.push(signs_of(&base, &name)?);
                let file = match &pack {
                    Some(pk) => pack_file(pk, i, short)?,
                    None => None,
                };
                let lin = match file {
                    Some((path, fmt)) => {
                        from_pack += 1;
                        let sg = raw(ar, &base, &format!("{name}.weight_tsigns"))?;
                        pack_lin(ar, &path, &fmt, n, k, sg)?
                    }
                    None => {
                        from_base += 1;
                        base_lin(ar, &base, &name)?
                    }
                };
                if lin.n != n || lin.k != k {
                    return Err(Error(format!("{name}: {} x {}, expected {n} x {k}", lin.n, lin.k)));
                }
                lins.push(lin);
            }
            // one rotation feeds q, k, v and the gate, one feeds the MLP's gate and up
            if signs[1] != signs[0] || signs[2] != signs[0] || signs[3] != signs[0] || signs[6] != signs[5] {
                return Err(Error(format!(
                    "layer {i}: q / k / v / gate or gate / up do not share their rotation: not supported"
                )));
            }
            let mut it = lins.into_iter();
            let mut next = || it.next().expect("8 matrices");
            let (q, k, v, gate, o, up_gate, up, down) =
                (next(), next(), next(), next(), next(), next(), next(), next());
            let nrm = |ar: &mut Arena, what: &str| norm(ar, &norms, &format!("{p}{what}.weight"), true);
            layers.push(Layer {
                q,
                k,
                v,
                gate,
                o,
                up_gate,
                up,
                down,
                in_norm: nrm(ar, "input_layernorm")?,
                post_attn: nrm(ar, "post_attention_layernorm")?,
                pre_ffn: nrm(ar, "pre_feedforward_layernorm")?,
                post_ffn: nrm(ar, "post_feedforward_layernorm")?,
                sliding: (i + 1) % m::GLOBAL_EVERY != 0,
            });
        }
        let final_norm = norm(ar, &norms, &format!("{LM}norm.weight"), false)?;
        let head = base_lin(ar, &open(&dir.join("head.safetensors"))?, "lm_head")?;
        if head.format != Format::Trellis(640) || head.n != m::VOCAB {
            return Err(Error(format!(
                "lm_head: {:?} with {} rows: not supported by the CUDA kernels",
                head.format, head.n
            )));
        }
        let es = open(&dir.join("embed.safetensors"))?;
        let e = format!("{LM}embed_tokens");
        let words = es.info(&format!("{e}.weight_trellis"))?;
        if words.shape != [m::VOCAB, m::H / 128, 32] {
            return Err(Error(format!("{e}: shape {:?}", words.shape)));
        }
        let embed = if ar.fill() {
            let len = (words.end - words.begin) as usize;
            let hb = HostBuf::mapped(len, false)?;
            es.file.read_exact_at(hb.slice::<u8>(0, len), words.begin)?;
            Some(hb)
        } else {
            None
        };
        let embed_scale = raw(ar, &es, &format!("{e}.weight_tscale"))?;
        let embed_signs = raw(ar, &es, &format!("{e}.weight_tsigns"))?;
        Ok(Weights { layers, head, final_norm, embed, embed_scale, embed_signs, from_pack, from_base })
    }
}

/// Checks that `config.json` describes the model the kernels are built for.
pub fn check_config(dir: &Path) -> Result<()> {
    let p = dir.join("config.json");
    let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let t = &v["text_config"];
    let want: [(&str, usize); 8] = [
        ("num_hidden_layers", m::LAYERS),
        ("hidden_size", m::H),
        ("intermediate_size", m::FF),
        ("num_attention_heads", m::NH),
        ("num_key_value_heads", m::NKV),
        ("head_dim", m::HD),
        ("vocab_size", m::VOCAB),
        ("sliding_window", m::WINDOW),
    ];
    for (k, n) in want {
        if t[k].as_u64() != Some(n as u64) {
            return Err(Error(format!("{}: {k} is {}, the CUDA kernels are built for {n}", p.display(), t[k])));
        }
    }
    let kinds = t["layer_types"].as_array().map(|a| a.len()).unwrap_or(0);
    let global = |i: usize| t["layer_types"][i].as_str() == Some("full_attention");
    if kinds != m::LAYERS || (0..m::LAYERS).any(|i| global(i) != ((i + 1) % m::GLOBAL_EVERY == 0)) {
        return Err(Error(format!("{}: layer_types are not those the CUDA engine is built for", p.display())));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An empty folder of its own under the temporary folder, with the (empty) files `files`.
    pub(crate) fn folder(name: &str, files: &[&str]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("micrinf-cuda-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for f in files {
            std::fs::create_dir_all(root.join(f).parent().unwrap()).unwrap();
            std::fs::write(root.join(f), b"").unwrap();
        }
        root
    }

    /// `cuda/` first, `pack/` when `cuda/` has no manifest; none for a folder without a pack (the 0.6 Mac edition).
    #[test]
    fn the_pack_is_cuda_then_pack() {
        let d = folder("pack-dir", &["L00.safetensors", "pack/L00/q_proj.t4_2.5.safetensors"]);
        assert_eq!((pack_dir(&d), draft_map(&d)), (None, None));
        std::fs::write(d.join("pack/manifest.json"), b"{}").unwrap();
        std::fs::create_dir_all(d.join("pack/draft/D0")).unwrap();
        assert_eq!((pack_dir(&d), draft_map(&d)), (Some(d.join("pack")), Some(d.join("pack/draft"))));
        for f in ["cuda/manifest.json", "cuda/draft/t4_25/D0/q_proj.t4_2.5.safetensors"] {
            std::fs::create_dir_all(d.join(f).parent().unwrap()).unwrap();
            std::fs::write(d.join(f), b"").unwrap();
        }
        assert_eq!((pack_dir(&d), draft_map(&d)), (Some(d.join("cuda")), Some(d.join("cuda/draft"))));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Every format of a pack is found by its file name (dots in it too), so a slim folder never falls back to codes it
    /// does not have; a layer without a folder has no file.
    #[test]
    fn pack_files_of_every_format_are_found() {
        let d = folder(
            "pack-files",
            &[
                "L00/q_proj.n3f2_3.5.safetensors",
                "L00/agate.t4_2.25.safetensors",
                "L00/o_proj.h8_3_x1.safetensors",
                "L00/gate_proj.t4_9.safetensors",
                "L00/DONE",
            ],
        );
        let fmt = |name: &str| pack_file(&d, 0, name).unwrap().map(|(_, f)| f);
        assert_eq!(fmt("q_proj").as_deref(), Some("n3f2_3.5"));
        assert_eq!(fmt("agate").as_deref(), Some("t4_2.25"));
        assert_eq!(fmt("o_proj").as_deref(), Some("h8_3_x1"));
        assert_eq!(fmt("gate_proj"), None, "not a format of a pack");
        assert_eq!(fmt("k_proj"), None);
        assert_eq!(pack_file(&d, 7, "q_proj").unwrap(), None);
        // (the kernels are not built for every format: those are refused when the file is read)
        assert_eq!(Format::of_pack("n3f2_3.5", 14).unwrap(), Format::FmN3f2At35);
        assert_eq!(Format::of_pack("h8_3_x1", 0).unwrap(), Format::X1(14));
        assert!(Format::of_pack("r16_1_u", 0).is_err() && Format::of_pack("t4_1.5", 6).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }
}
