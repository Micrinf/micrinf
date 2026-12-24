//! A pack folder of Muse v5 as the overlay (`MICRINF_BCQ_OVERLAY_DIR`, and `MICRINF_DRAFT_OVERLAY_DIR` for the draft model):
//! `L<ll>/<matrix>.<format>.safetensors` (`D<l>/` and `top/` for the draft model), one file per matrix it replaces.
//! - TCQ files ([`TcqKind`]) hold `words` u32 `[rows][segments][words]` (row-major), `rscale` f32 `[rows]` and the metadata
//!   `step`: a weight's code times `step * rscale` is its value after the normalized blockwise H512 of the input rotation.
//! - BCQ files (the `*_x1` exceptions, [`BcqKind`]) hold the level indices `z` u8 `[rows][cols]`, `rscale`, and the metadata
//!   `cal_s` and `table` (the levels, which must be the format's): a weight's level times `cal_s * rscale` is its value.
//!
//! The input rotation (the signs) is the base matrix's. At load both kinds are put in the LANE order of the kernels (BCQ
//! level indices are packed into the format's words), and the scale becomes the kernels' (code times scale / 32 before the
//! unnormalized H512).
use std::path::PathBuf;

use super::*;
use crate::muse::{bcq, tcq};

/// Which matrices a folder of a pack names: `L<ll>` a layer of the model, `D<l>` a layer of the draft model, `top` the
/// draft model's matrices outside its layers.
#[derive(Clone, Copy)]
enum Part {
    Layer(usize),
    DraftLayer(usize),
    DraftTop,
}

impl Part {
    fn of(folder: &str) -> Option<Part> {
        if folder == "top" {
            return Some(Part::DraftTop);
        }
        let number = |p: char| folder.strip_prefix(p).and_then(|s| s.parse().ok());
        number('L').map(Part::Layer).or_else(|| number('D').map(Part::DraftLayer))
    }

    /// The model's name of matrix `matrix` of this part in a pack's file names.
    fn matrix_name(self, matrix: &str) -> Option<String> {
        let layer_part = |m: &str| match m {
            "q_proj" => Some("self_attn.q_proj"),
            "k_proj" => Some("self_attn.k_proj"),
            "v_proj" => Some("self_attn.v_proj"),
            "agate" => Some("self_attn.gate_proj"),
            "o_proj" => Some("self_attn.o_proj"),
            "gate_proj" => Some("mlp.gate_proj"),
            "up_proj" => Some("mlp.up_proj"),
            "down_proj" => Some("mlp.down_proj"),
            _ => None,
        };
        match self {
            Part::Layer(l) => Some(format!("model.language_model.layers.{l}.{}", layer_part(matrix)?)),
            Part::DraftLayer(l) => match matrix {
                "attention_conv.kernel_projection" | "mlp_conv.kernel_projection" => {
                    Some(format!("layers.{l}.{matrix}"))
                }
                m => Some(format!("layers.{l}.{}", layer_part(m)?)),
            },
            Part::DraftTop => (matrix == "fc").then(|| matrix.to_string()),
        }
    }
}

/// The files of the pack folder `dir`, sorted: (path, the matrix's name, format). Empty when `dir` has no `L<ll>`, `D<l>`
/// or `top` folders. The format is the end of the file name (`<matrix>.<format>.safetensors`; both may hold dots).
pub(super) fn files(dir: &Path) -> Result<Vec<(PathBuf, String, String)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let sub = entry?.path();
        let part = sub.file_name().and_then(|s| s.to_str()).and_then(Part::of);
        let Some(part) = part.filter(|_| sub.is_dir()) else { continue };
        for file in std::fs::read_dir(&sub)? {
            let path = file?.path();
            let Some(stem) = path.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_suffix(".safetensors"))
            else {
                continue;
            };
            let formats = TcqKind::ALL.map(TcqKind::name).into_iter().chain(BcqKind::ALL.map(BcqKind::name));
            let Some((matrix, fmt)) =
                formats.filter_map(|f| Some((stem.strip_suffix(f)?.strip_suffix('.')?, f))).next()
            else {
                return Err(Error(format!("{}: unknown format", path.display())));
            };
            let name =
                part.matrix_name(matrix).ok_or_else(|| Error(format!("{}: not a known matrix", path.display())))?;
            out.push((path.clone(), name, fmt.to_string()));
        }
    }
    out.sort();
    Ok(out)
}

/// The kernels' scales of rows whose code times `unit * rscale` is the value after the normalized H512.
fn kernel_scale(unit: f64, rscale: &[f32]) -> Vec<f32> {
    rscale.iter().map(|&r| (unit * f64::from(r) * 32.0 / 512f64.sqrt()) as f32).collect()
}

impl Weights {
    /// Matrix `name` (`n` x `k`) from file `i` of a pack folder.
    pub(super) fn pack_linear(&self, gpu: &Gpu, name: &str, i: usize, n: usize, k: usize) -> Result<Linear> {
        let st = &self.files[i];
        let meta = |key: &str| st.metadata.get(key).ok_or_else(|| Error(format!("{name}: no {key} in the pack file")));
        let number = |key: &str| meta(key)?.parse::<f64>().map_err(|e| Error(format!("{name}: {key}: {e}")));
        let fmt = meta("fmt")?;
        if !n.is_multiple_of(32) || !k.is_multiple_of(512) {
            return Err(Error(format!("{name}: {n}x{k} is no matrix of 32-row slabs and 512-column blocks")));
        }
        let segs = k / 128;
        let rscale = self.floats(&format!("{name}.pack_rscale"))?;
        let signs = format!("{name}.weight_tsigns");
        if rscale.len() != n || self.shape(&signs)? != [k] {
            return Err(Error(format!(
                "{name}: {} row scales, signs {:?}; expected {n} and [{k}]",
                rscale.len(),
                self.shape(&signs)?
            )));
        }
        let signs = self.slice(gpu, &signs)?;
        let tensor = |suffix: &str, dtype: &str, shape: &[usize]| -> Result<(usize, u64)> {
            let key = format!("{name}.{suffix}");
            let (file, begin, _, dt, sh) = self.tensors.get(&key).ok_or_else(|| Error(format!("{key} missing")))?;
            if dt != dtype || sh != shape {
                return Err(Error(format!("{key}: {dt} {sh:?}, expected {dtype} {shape:?}")));
            }
            Ok((*file, *begin))
        };
        if let Some(kind) = TcqKind::from_name(fmt) {
            let nw = kind.words();
            let (file, begin) = tensor("pack_words", "U32", &[n, segs, nw])?;
            let (slab, fd) = (32 * segs * nw, &self.fds[file]);
            let words = self.fill_slabs(gpu, n / 32, slab, slab * 4, |raw, out, t| {
                fd.read_exact_at(raw, begin + (t * slab * 4) as u64)?;
                let rows: Vec<u32> =
                    raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                tcq::lane_order(&rows, segs, nw, 0, out);
                Ok(())
            })?;
            let scale = self.upload_floats(gpu, &kernel_scale(number("step")?, &rscale))?;
            return Ok(Linear { fmt: Format::Tcq { words, scale, signs, kind }, n, k });
        }
        let kind = BcqKind::from_name(fmt).ok_or_else(|| Error(format!("{name}: unknown format {fmt}")))?;
        let table: Vec<i32> = meta("table")?
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|v| v.trim().parse().map_err(|e| Error(format!("{name}: table: {e}"))))
            .collect::<Result<_>>()?;
        if table != bcq::levels(kind) {
            return Err(Error(format!("{name}: the levels {table:?} are not those of {}", kind.name())));
        }
        let (file, begin) = tensor("pack_z", "U8", &[n, k])?;
        let (nw, fd) = (kind as usize, &self.fds[file]);
        let words = self.fill_slabs(gpu, n / 32, 32 * segs * nw, 32 * k, |raw, out, t| {
            fd.read_exact_at(raw, begin + (t * 32 * k) as u64)?;
            for r in 0..32 {
                for g in 0..segs {
                    if !bcq::pack(kind, &raw[r * k + g * 128..][..128], &mut out[(g * 32 + r) * nw..][..nw]) {
                        let row = t * 32 + r;
                        return Err(std::io::Error::other(format!(
                            "{name}: row {row} segment {g} is no {fmt} codeword"
                        )));
                    }
                }
            }
            Ok(())
        })?;
        let scale = self.upload_floats(gpu, &kernel_scale(number("cal_s")?, &rscale))?;
        Ok(Linear { fmt: Format::Bcq { words, scale, signs, kind }, n, k })
    }

    /// A buffer of `slabs` slabs of `words` u32 each, slab t written by `f(scratch of `bytes`, slab, t)` on all cores.
    fn fill_slabs(
        &self,
        gpu: &Gpu,
        slabs: usize,
        words: usize,
        bytes: usize,
        f: impl Fn(&mut [u8], &mut [u32], usize) -> std::io::Result<()> + Sync,
    ) -> Result<Slice> {
        let len = slabs * words * 4;
        let buf = gpu.buffer(len)?;
        let dst = Dst(buf.raw_ptr());
        par_for_with(
            slabs,
            || (vec![0u8; bytes], vec![0u32; words]),
            |(raw, out), t| {
                f(raw, out, t)?;
                // SAFETY: slab `t` of the buffer (`slabs` slabs of `words` u32) is this call's alone
                unsafe { std::ptr::copy_nonoverlapping(out.as_ptr().cast::<u8>(), dst.at(t * words * 4), words * 4) };
                Ok(())
            },
        )?;
        self.packed_bytes.set(self.packed_bytes.get() + len);
        Ok(Slice { buf, off: 0, len })
    }

    /// The f32 values `v` in a buffer of their own.
    fn upload_floats(&self, gpu: &Gpu, v: &[f32]) -> Result<Slice> {
        let buf = gpu.buffer_from(v)?;
        self.packed_bytes.set(self.packed_bytes.get() + v.len() * 4);
        Ok(Slice { buf, off: 0, len: v.len() * 4 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// File names give the model's (and the draft model's) matrix names and the format, dots in both included.
    #[test]
    fn pack_file_names_give_matrices_and_formats() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let names = [
            "L03/agate.t4_2.25.safetensors",
            "L03/o_proj.r16_2_x1.safetensors",
            "D1/attention_conv.kernel_projection.n3f2_4.safetensors",
            "D1/down_proj.t4_2.5.safetensors",
            "top/fc.n3f_3.safetensors",
            "top/DONE",
        ];
        for f in names {
            std::fs::create_dir_all(dir.path().join(f).parent().unwrap())?;
            std::fs::write(dir.path().join(f), b"")?;
        }
        let got: Vec<(String, String)> = files(dir.path())?.into_iter().map(|(_, n, f)| (n, f)).collect();
        let want = [
            ("layers.1.attention_conv.kernel_projection", "n3f2_4"),
            ("layers.1.mlp.down_proj", "t4_2.5"),
            ("model.language_model.layers.3.self_attn.gate_proj", "t4_2.25"),
            ("model.language_model.layers.3.self_attn.o_proj", "r16_2_x1"),
            ("fc", "n3f_3"),
        ];
        assert_eq!(got, want.map(|(n, f)| (n.to_string(), f.to_string())));
        std::fs::write(dir.path().join("top/fc.t4_9.safetensors"), b"")?;
        assert!(files(dir.path()).is_err(), "an unknown format must be refused");
        Ok(())
    }
}
