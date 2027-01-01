//! The converter of the 2.5-bit edition's released trellis codes to the Mac layout, one layer (or the head, or the
//! embedding) per call so that the whole set never lies on the disk twice:
//!
//!   muse_convert layer <folder with the 8 files of the layer> <layer> <out.safetensors> [sha256 list]
//!   muse_convert head  <folder with head.part0of2, head.part1of2> <out.safetensors> [sha256 list]
//!   muse_convert embed <folder with embed.part0of4 .. 3of4> <out.safetensors> [sha256 list]
//!   muse_convert drafter <folder of the drafter's codes> <part: L0 .. L4, fc or selector> <out folder> [sha256 list]
//!   muse_convert vision <folder of the image part's codes> <out file> [sha256 list]  (one file: codes and small tensors)
//!   muse_convert vision-pack <converted file> <pack folder: L<i>/<matrix>.n3f2_4.safetensors> <out file>  (the pack's matrices
//!   replace the converted file's; everything else, the signs included, is copied)
//!   muse_convert dump  <converted file> <base name> <first row> <rows> <out file>  (f64 weights of the rows, little endian)
//!
//! Every input is checked against the list (`<sha256>  ./<path>` lines, paths relative to the folder's parent; for the drafter
//! `<sha256>  <path>` relative to its folder) before it is read; the signs of the matrices that share a rotation must be equal.
#[cfg(target_os = "macos")]
fn main() {
    use micrinf_engine_metal::muse::codes::{convert, write_matrices, Layout, Trellis, SEG};
    use sha2::{Digest, Sha256};
    use std::path::{Path, PathBuf};
    let a: Vec<String> = std::env::args().collect();
    let fail = |m: String| -> ! {
        eprintln!("muse_convert: {m}");
        std::process::exit(1)
    };
    let check = |files: &[PathBuf], list: Option<&String>, root: &Path| {
        let Some(list) = list else { return };
        let text = std::fs::read_to_string(list).unwrap_or_else(|e| fail(format!("{list}: {e}")));
        for f in files {
            let rel = format!("./{}", f.strip_prefix(root).unwrap().display());
            let want = text
                .lines()
                .find_map(|l| {
                    l.split_once("  ")
                        .filter(|(_, p)| p.trim_start_matches("./") == rel.trim_start_matches("./"))
                        .map(|(h, _)| h)
                })
                .unwrap_or_else(|| fail(format!("{rel}: not in the list")));
            let mut h = Sha256::new();
            let mut file = std::fs::File::open(f).unwrap_or_else(|e| fail(format!("{rel}: {e}")));
            std::io::copy(&mut file, &mut h).unwrap();
            let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            if got != want {
                fail(format!("{rel}: sha256 {got}, expected {want}"));
            }
            println!("sha256 ok {rel}");
        }
    };
    let conv = |files: &[PathBuf], layout| -> Trellis {
        let refs: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
        convert(&refs, layout).unwrap_or_else(|e| fail(e.0))
    };
    match a.get(1).map(String::as_str) {
        Some("layer") => {
            let (dir, l, out) = (PathBuf::from(&a[2]), &a[3], &a[4]);
            let ln: usize = l.parse().unwrap();
            let names = ["q_proj", "k_proj", "v_proj", "agate", "o_proj", "gate_proj", "up_proj", "down_proj"];
            let files: Vec<PathBuf> = names.iter().map(|n| dir.join(format!("{n}.safetensors"))).collect();
            check(&files, a.get(5), dir.parent().unwrap());
            let base = |n: &str| match n {
                "agate" => format!("model.language_model.layers.{ln}.self_attn.gate_proj"),
                "gate_proj" | "up_proj" | "down_proj" => format!("model.language_model.layers.{ln}.mlp.{n}"),
                _ => format!("model.language_model.layers.{ln}.self_attn.{n}"),
            };
            let mats: Vec<Trellis> = files.iter().map(|f| conv(std::slice::from_ref(f), Layout::Rows4)).collect();
            // q, k, v and the attention gate share one rotation, gate and up another
            for (g, who) in [(&[0usize, 1, 2, 3][..], "attention"), (&[5, 6][..], "mlp")] {
                if g.iter().any(|&i| mats[i].signs != mats[g[0]].signs) {
                    fail(format!("layer {ln}: the signs of the {who} inputs differ"));
                }
            }
            let bases: Vec<String> = names.iter().map(|n| base(n)).collect();
            let set: Vec<(&str, &Trellis)> = bases.iter().map(String::as_str).zip(mats.iter()).collect();
            write_matrices(Path::new(out), &set).unwrap_or_else(|e| fail(e.0));
            println!("layer {ln}: {} matrices -> {out}", mats.len());
        }
        Some(which @ ("head" | "embed")) => {
            let (dir, out) = (PathBuf::from(&a[2]), &a[3]);
            let (stem, n, base, layout) = if which == "head" {
                ("head", 2, "lm_head", Layout::Rows4)
            } else {
                ("embed", 4, "model.language_model.embed_tokens", Layout::Rows1)
            };
            let files: Vec<PathBuf> = (0..n).map(|p| dir.join(format!("{stem}.part{p}of{n}.safetensors"))).collect();
            check(&files, a.get(4), dir.parent().unwrap());
            let t = conv(&files, layout);
            if t.rows != 202048 || t.cols != 6656 {
                fail(format!("{which}: {} x {}", t.rows, t.cols));
            }
            write_matrices(Path::new(out), &[(base, &t)]).unwrap_or_else(|e| fail(e.0));
            println!("{which}: {} rows, {} bits -> {out}", t.rows, t.nbits / SEG);
        }
        Some("vision") => {
            use micrinf_engine_metal::muse::vision::convert::convert_folder;
            let (dir, out) = (PathBuf::from(&a[2]), PathBuf::from(&a[3]));
            let list = a.get(4);
            let check = |f: &Path| -> Result<(), micrinf_engine_metal::device::gpu::Error> {
                check(&[f.to_path_buf()], list, &dir);
                Ok(())
            };
            convert_folder(&dir, &out, &check).unwrap_or_else(|e| fail(e.0));
            println!("image part -> {}", out.display());
        }
        Some("vision-pack") => {
            use micrinf_engine_metal::muse::vision::convert::replace_from_pack;
            let (codes, pack, out) = (PathBuf::from(&a[2]), PathBuf::from(&a[3]), PathBuf::from(&a[4]));
            let n = replace_from_pack(&codes, &pack, &out).unwrap_or_else(|e| fail(e.0));
            println!("{n} matrices of {} -> {}", pack.display(), out.display());
        }
        Some("drafter") => {
            // the matrices of one part of the quantized drafter (the manifest names every tensor and its file)
            let (root, part, out) = (PathBuf::from(&a[2]), &a[3], PathBuf::from(&a[4]));
            let text = std::fs::read_to_string(root.join("MANIFEST.json"))
                .unwrap_or_else(|e| fail(format!("MANIFEST.json: {e}")));
            let man: serde_json::Value =
                serde_json::from_str(&text).unwrap_or_else(|e| fail(format!("MANIFEST.json: {e}")));
            let mut mats: Vec<(String, PathBuf, bool)> = vec![];
            for (name, t) in man["tensors"].as_object().unwrap_or_else(|| fail("MANIFEST.json: no tensors".into())) {
                let file = t["file"].as_str().unwrap_or_default();
                let p = file.split('/').next().unwrap_or("");
                let stem = p.trim_end_matches(".safetensors");
                if stem != part.as_str() {
                    continue;
                }
                let base = name.strip_suffix(".weight").unwrap_or(name).to_string();
                mats.push((base, root.join(file), name.starts_with("candidate_selector")));
            }
            if mats.is_empty() {
                fail(format!("no tensor of part {part} in the manifest"));
            }
            let files: Vec<PathBuf> = mats.iter().map(|m| m.1.clone()).collect();
            check(&files, a.get(5), &root);
            let conv_all: Vec<(String, Trellis)> = mats
                .iter()
                .map(|(b, f, rows1)| {
                    (b.clone(), conv(std::slice::from_ref(f), if *rows1 { Layout::Rows1 } else { Layout::Rows4 }))
                })
                .collect();
            let set: Vec<(&str, &Trellis)> = conv_all.iter().map(|(b, t)| (b.as_str(), t)).collect();
            std::fs::create_dir_all(&out).unwrap();
            let path = out.join(format!("{part}.safetensors"));
            write_matrices(&path, &set).unwrap_or_else(|e| fail(e.0));
            println!("drafter {part}: {} matrices -> {}", set.len(), path.display());
        }
        Some("dump") => {
            let (file, base, r0, nr, out) =
                (&a[2], &a[3], a[4].parse::<usize>().unwrap(), a[5].parse::<usize>().unwrap(), &a[6]);
            let t =
                micrinf_engine_metal::muse::codes::read_converted(Path::new(file), base).unwrap_or_else(|e| fail(e.0));
            let mut bytes = vec![];
            for r in r0..r0 + nr {
                for v in t.weight_row(r) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(out, bytes).unwrap();
            println!("dump: {nr} rows of {} x {} ({} bits) -> {out}", t.rows, t.cols, t.nbits / SEG);
        }
        _ => fail("usage: muse_convert layer|head|embed|dump ... (see the file's header)".into()),
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
