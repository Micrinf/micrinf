//! Test tool: writes a copy of a model's `dense-remote.safetensors` with chosen INT8 tensors turned into trellis
//! tensors (src/c8.rs) by a GREEDY encoder (not the real encoder: a synthetic test model, coarser than the remote
//! team's Viterbi / LDLQ encodes). Each INT8 tensor is dequantized, rotated (rows: x' = H (signs * w) / cols, signs
//! from a hash of the name) and coded segment by segment: the first state best of all 65,536, then each next state
//! best of the 2^k continuations, the wrapped last states jointly; one least-squares row scale. The output carries
//! the `fmt2_c8` table and drops the INT8 keys of every converted tensor.
//!
//!   cargo run --release -p micrinf-engine-metal --example c8_synth -- <src dense> <out dense> [--layers 30,31]
//!     [--mixer] [--embed] [--lm] [--all] [--mtp]
//!
//! `--lm` writes `lm_head.c8` (rows1) and the 4-bit stage-1 copy `lm_head.s1` (rows4, same signs); `--all` converts
//! every INT8 tensor; `--mtp` (source: an MTP head file, mtp/mtp-int8.safetensors) every INT8 projection except the
//! routed experts.
//!
//!   c8_synth --requant <trellis dense> <out dense>
//!
//! writes the reference of a trellis file: every `c8` tensor decoded (W = (value * scale) H diag(signs), f32) and
//! stored as INT8 g128 again (MLX affine, as the engine's INT8 tensors; the embedding as F16), the `s1` copies
//! dropped. An engine on the reference computes the decoded weights up to INT8 rounding (tests/model/end_to_end.rs).
use std::io::{Read, Seek, Write};

use micrinf_engine_common::format::safetensors::{SafeTensors, TensorInfo};
use micrinf_engine_metal::{
    qwen4::weights::codec::Codec,
    qwen4::weights::trellis::{fwht, Tag},
    weights::npy::{f16_to_f32, f32_to_f16},
};

/// Greedy code of one 128-value segment `v` (target codebook values) with codec `c` (k = 4 or 8 bits per step) ->
/// the segment's words.
fn encode_segment(c: Codec, cb: &[f32], v: &[f32]) -> Vec<u32> {
    let k = c.nb / 128;
    let sym = 1usize << k;
    // symbols y_t (k bits each): state_t = y_t | y_{t+1} << k | ... (16 / k symbols), indices mod 128
    let per = 16 / k;
    let mut y = vec![0usize; 128];
    let state = |y: &[usize], t: usize| (0..per).fold(0usize, |s, j| s | y[(t + j) % 128] << (k * j));
    let err = |s: usize, x: f32| (cb[s] - x) * (cb[s] - x);
    // state 0: best of all
    let s0 = (0..1usize << 16).min_by(|&a, &b| err(a, v[0]).total_cmp(&err(b, v[0]))).unwrap();
    for j in 0..per {
        y[j] = (s0 >> (k * j)) & (sym - 1);
    }
    // states 1 .. 128 - per: one new symbol each
    for t in 1..=128 - per {
        let base = state(&y, t) & !((sym - 1) << (k * (per - 1)));
        let best = (0..sym)
            .min_by(|&a, &b| err(base | a << (k * (per - 1)), v[t]).total_cmp(&err(base | b << (k * (per - 1)), v[t])))
            .unwrap();
        y[t + per - 1] = best;
    }
    // the last symbol again, jointly over every state it takes part in (the wrapped ones included)
    let cost = |cand: usize, y: &mut Vec<usize>| {
        y[127] = cand;
        (128 - per..128).map(|t| err(state(y, t), v[t])).sum::<f32>()
    };
    let mut yy = y.clone();
    y[127] = (0..sym).min_by(|&a, &b| cost(a, &mut yy).total_cmp(&cost(b, &mut yy))).unwrap();
    let mut w = vec![0u32; c.nw];
    for (t, &s) in y.iter().enumerate() {
        let bit = k * t;
        w[bit / 32] |= (s as u32) << (bit % 32);
    }
    w
}

struct Out {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// A tensor of `rows` x `cols` (f32 rows, original domain) coded with `tag` in `layout` (rows4: true).
fn encode_tensor(base: &str, tag: Tag, w: &[f32], rows: usize, cols: usize, rows4: bool) -> Vec<Out> {
    let c = tag.codec();
    let cb: Vec<f32> = (0..1u32 << 16).map(|s| f16_to_f32(c.value(s))).collect();
    let rms_cb = (cb.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / cb.len() as f64).sqrt() as f32;
    // signs: a hash of the name (the lm_head stages share them)
    let key = base.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let signs: Vec<i8> = (0..cols)
        .map(|j| {
            let mut z = key.wrapping_add((j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            if (z >> 17) & 1 == 0 {
                1
            } else {
                -1
            }
        })
        .collect();
    let segs = cols / 128;
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let chunk = rows.div_ceil(nthreads);
    let results: Vec<(Vec<Vec<u32>>, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..rows)
            .step_by(chunk)
            .map(|r0| {
                let (cb, signs) = (&cb, &signs);
                sc.spawn(move || {
                    let mut words = Vec::new();
                    let mut scales = Vec::new();
                    for r in r0..(r0 + chunk).min(rows) {
                        let mut x: Vec<f32> = (0..cols).map(|j| w[r * cols + j] * signs[j] as f32).collect();
                        fwht(&mut x);
                        x.iter_mut().for_each(|v| *v /= cols as f32);
                        let rms = (x.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt().max(1e-12);
                        let mut scale = rms / rms_cb;
                        let mut seg_words = Vec::new();
                        for pass in 0..2 {
                            seg_words = (0..segs)
                                .map(|g| {
                                    let t: Vec<f32> = x[g * 128..(g + 1) * 128].iter().map(|v| v / scale).collect();
                                    encode_segment(c, cb, &t)
                                })
                                .collect::<Vec<_>>();
                            // least-squares scale of the chosen codes
                            let (mut num, mut den) = (0f64, 0f64);
                            for (g, ws) in seg_words.iter().enumerate() {
                                for (t, s) in c.states(ws).iter().enumerate() {
                                    let q = cb[*s as usize] as f64;
                                    num += q * x[g * 128 + t] as f64;
                                    den += q * q;
                                }
                            }
                            let ls = if den > 0.0 { (num / den) as f32 } else { scale };
                            if pass == 0 && (ls / scale - 1.0).abs() > 0.02 {
                                scale = ls;
                                continue;
                            }
                            scale = ls;
                            break;
                        }
                        words.push(seg_words.concat());
                        scales.push(scale);
                    }
                    (words, scales)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let rows_words: Vec<Vec<u32>> = results.iter().flat_map(|r| r.0.clone()).collect();
    let scales: Vec<f32> = results.iter().flat_map(|r| r.1.clone()).collect();
    let nw = c.nw;
    let mut words = vec![0u32; rows * segs * nw];
    for r in 0..rows {
        for g in 0..segs {
            for k in 0..nw {
                let v = rows_words[r][g * nw + k];
                let at = if rows4 { ((r / 4 * nw + k) * 4 + r % 4) * segs + g } else { (r * segs + g) * nw + k };
                words[at] = v;
            }
        }
    }
    let tg = tag.name();
    let shape = if rows4 { vec![rows / 4, nw, 4, segs] } else { vec![rows, segs, nw] };
    vec![
        Out {
            name: format!("{base}.{tg}_words"),
            dtype: "U32",
            shape,
            data: words.iter().flat_map(|x| x.to_le_bytes()).collect(),
        },
        Out {
            name: format!("{base}.{tg}_scales"),
            dtype: "F32",
            shape: vec![rows],
            data: scales.iter().flat_map(|x| x.to_le_bytes()).collect(),
        },
        Out {
            name: format!("{base}.{tg}_signs"),
            dtype: "I8",
            shape: vec![cols],
            data: signs.iter().map(|&s| s as u8).collect(),
        },
    ]
}

/// The f32 rows of INT8 tensor `base` (MLX affine 8-bit g128: w = s q + b).
fn dequant(st: &SafeTensors, base: &str) -> (Vec<f32>, usize, usize) {
    use std::os::unix::fs::FileExt;
    let read = |n: &str| {
        let t = st.info(n).unwrap();
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin).unwrap();
        (v, t.shape.clone())
    };
    let (q, shp) = read(&format!("{base}.weight"));
    if st.info(&format!("{base}.weight")).unwrap().dtype == "F16" {
        let w = q.chunks(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        return (w, shp[0], shp[1]);
    }
    let (s, _) = read(&format!("{base}.scales"));
    let (b, _) = read(&format!("{base}.biases"));
    let (rows, cols) = (shp[0], shp[1] * 4);
    let h = |v: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([v[2 * i], v[2 * i + 1]]));
    let w = (0..rows * cols).map(|i| q[i] as f32 * h(&s, i / 128) + h(&b, i / 128)).collect();
    (w, rows, cols)
}

/// INT8 g128 (MLX affine 8-bit: s = (max - min) / 255, b = min, q = round((x - b) / s)) of f32 rows -> (q bytes,
/// scales, biases fp16 bytes)
fn quant8(w: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (mut q, mut sc, mut bi) = (Vec::new(), Vec::new(), Vec::new());
    for g in w.chunks(128) {
        let (mn, mx) = g.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let s = f16_to_f32(f32_to_f16((mx - mn) / 255.0));
        let b = f16_to_f32(f32_to_f16(mn));
        q.extend(g.iter().map(|&x| if s > 0.0 { ((x - b) / s).round().clamp(0.0, 255.0) as u8 } else { 0 }));
        sc.extend(f32_to_f16(s).to_le_bytes());
        bi.extend(f32_to_f16(b).to_le_bytes());
    }
    (q, sc, bi)
}

/// `--requant`: see the module doc.
fn requant(src: &str, out: &str) {
    use micrinf_engine_metal::qwen4::weights::trellis::{embed_row, C8Table};
    use std::os::unix::fs::FileExt;
    let st = SafeTensors::open(std::path::Path::new(src)).unwrap();
    let table = C8Table::parse(&st).unwrap().expect("no trellis tensors");
    let read = |n: &str| {
        let t = st.info(n).unwrap();
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin).unwrap();
        v
    };
    let mut outs = Vec::new();
    let mut drop: Vec<String> = Vec::new();
    for t in table.tensors.values() {
        for w in ["words", "scales", "signs"] {
            drop.push(t.key(w));
        }
        if t.tag == Tag::S1 {
            continue;
        }
        let words: Vec<u32> =
            read(&t.key("words")).chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let scales: Vec<f32> =
            read(&t.key("scales")).chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let signs: Vec<i8> = read(&t.key("signs")).iter().map(|&b| b as i8).collect();
        let mut w = vec![0f32; t.rows * t.cols];
        let mut row = vec![0u16; t.cols];
        for r in 0..t.rows {
            let mut v: Vec<f32> = t.row_values(&words, r).iter().map(|&h| f16_to_f32(h) * scales[r]).collect();
            if t.base == "model.embed_tokens" {
                // the engine's embedding decode (fp16 rows)
                embed_row(&t.row_values(&words, r), scales[r], &signs, &mut row);
                w[r * t.cols..(r + 1) * t.cols].iter_mut().zip(&row).for_each(|(o, &h)| *o = f16_to_f32(h));
                continue;
            }
            fwht(&mut v);
            for (j, x) in v.iter().enumerate() {
                w[r * t.cols + j] = x * signs[j] as f32;
            }
        }
        if t.base == "model.embed_tokens" {
            let data = w.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect();
            outs.push(Out { name: format!("{}.weight", t.base), dtype: "F16", shape: vec![t.rows, t.cols], data });
        } else {
            let (q, sc, bi) = quant8(&w);
            let g = t.cols / 128;
            outs.push(Out {
                name: format!("{}.weight", t.base),
                dtype: "U32",
                shape: vec![t.rows, t.cols / 4],
                data: q,
            });
            outs.push(Out { name: format!("{}.scales", t.base), dtype: "F16", shape: vec![t.rows, g], data: sc });
            outs.push(Out { name: format!("{}.biases", t.base), dtype: "F16", shape: vec![t.rows, g], data: bi });
        }
        eprintln!("{}: decoded and requantized", t.base);
    }
    write_file(&st, src, out, &drop, &outs, None);
}

/// Writes `out`: the tensors of `st` (file `src`) except `drop`, then `outs`; `meta`: the fmt2_c8 table.
fn write_file(st: &SafeTensors, src: &str, out: &str, drop: &[String], outs: &[Out], meta: Option<&str>) {
    let kept: Vec<(&String, &TensorInfo)> = st.tensors.iter().filter(|(n, _)| !drop.contains(n)).collect();
    let mut hdr = Vec::new();
    if let Some(m) = meta {
        hdr.push(format!(r#""__metadata__":{{"fmt2_c8":"{}"}}"#, m.replace('"', "\\\"")));
    }
    let mut off = 0u64;
    for (n, t) in &kept {
        let len = t.end - t.begin;
        let sh: Vec<String> = t.shape.iter().map(|v| v.to_string()).collect();
        hdr.push(format!(
            r#""{n}":{{"dtype":"{}","shape":[{}],"data_offsets":[{off},{}]}}"#,
            t.dtype,
            sh.join(","),
            off + len
        ));
        off += len;
    }
    for o in outs {
        let sh: Vec<String> = o.shape.iter().map(|v| v.to_string()).collect();
        let end = off + o.data.len() as u64;
        hdr.push(format!(
            r#""{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{off},{end}]}}"#,
            o.name,
            o.dtype,
            sh.join(",")
        ));
        off = end;
    }
    let hdr = format!("{{{}}}", hdr.join(","));
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hdr.as_bytes()).unwrap();
    let mut srcf = std::fs::File::open(src).unwrap();
    for (_, t) in &kept {
        srcf.seek(std::io::SeekFrom::Start(t.begin)).unwrap();
        std::io::copy(&mut (&mut srcf).take(t.end - t.begin), &mut f).unwrap();
    }
    for o in outs {
        f.write_all(&o.data).unwrap();
    }
    f.flush().unwrap();
    eprintln!("wrote {out}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if args.iter().any(|a| a == "--requant") && pos.len() == 2 {
        return requant(pos[0], pos[1]);
    }
    if pos.len() < 2 {
        eprintln!(
            "usage: c8_synth <src dense> <out dense> [--layers 30,31] [--mixer] [--embed] [--lm] [--all] [--mtp]"
        );
        std::process::exit(2);
    }
    let flag = |f: &str| args.iter().any(|a| a == f);
    let layers: Vec<usize> = args
        .iter()
        .position(|a| a == "--layers")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let st = SafeTensors::open(std::path::Path::new(pos[0])).unwrap();
    // INT8 tensors to convert: bases with .weight U32 + .scales + .biases (not the embedding / lm_head unless asked)
    let int8: Vec<String> = st
        .tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".weight"))
        .filter(|b| {
            let int8 = st.tensors.get(&format!("{b}.weight")).is_some_and(|t| t.dtype == "U32");
            (int8 && st.tensors.contains_key(&format!("{b}.biases"))) || *b == "model.embed_tokens"
        })
        .map(String::from)
        .collect();
    let want = |b: &str| -> bool {
        if flag("--mtp") {
            return !b.contains(".mlp.experts.");
        }
        if b == "model.embed_tokens" {
            return flag("--embed") || flag("--all");
        }
        if b == "lm_head" {
            return flag("--lm") || flag("--all");
        }
        if flag("--all") {
            return true;
        }
        if b.starts_with("model.hyper_connection_mixer.") {
            return flag("--mixer");
        }
        layers.iter().any(|l| b.starts_with(&format!("model.layers.{l}.")))
    };
    let mut outs: Vec<Out> = Vec::new();
    let mut table: Vec<String> = Vec::new();
    let mut converted: Vec<String> = Vec::new();
    for b in int8.iter().filter(|b| want(b)) {
        let t0 = std::time::Instant::now();
        let (w, rows, cols) = dequant(&st, b);
        let rows1 = b == "model.embed_tokens" || b == "lm_head";
        outs.extend(encode_tensor(b, Tag::C8, &w, rows, cols, !rows1));
        table
            .push(format!(r#""{b}.c8": {{"rate_bits": 1024, "layout": "{}"}}"#, if rows1 { "rows1" } else { "rows4" }));
        if b == "lm_head" {
            outs.extend(encode_tensor(b, Tag::S1, &w, rows, cols, true));
            table.push(r#""lm_head.s1": {"rate_bits": 512, "layout": "rows4", "consts": [936265119, 888060807, 2415894527, 820322888]}"#.into());
        }
        converted.push(b.clone());
        eprintln!("{b}: {rows} x {cols} in {:.1} s", t0.elapsed().as_secs_f64());
    }
    let meta = format!(
        r#"{{"version": 2, "consts": [293839371, 3955853116, 2684329983, 545596238], "segment": 128, "tail_biting": true, "tensors": {{{}}}}}"#,
        table.join(", ")
    );
    // header: kept tensors (copied), then the new ones
    let dropped =
        |n: &str| converted.iter().any(|b| [".weight", ".scales", ".biases"].iter().any(|s| n == format!("{b}{s}")));
    let kept: Vec<(&String, &TensorInfo)> = st.tensors.iter().filter(|(n, _)| !dropped(n)).collect();
    let mut hdr = vec![format!(r#""__metadata__":{{"fmt2_c8":"{}"}}"#, meta.replace('"', "\\\""))];
    let mut off = 0u64;
    for (n, t) in &kept {
        let len = t.end - t.begin;
        let sh: Vec<String> = t.shape.iter().map(|v| v.to_string()).collect();
        hdr.push(format!(
            r#""{n}":{{"dtype":"{}","shape":[{}],"data_offsets":[{off},{}]}}"#,
            t.dtype,
            sh.join(","),
            off + len
        ));
        off += len;
    }
    for o in &outs {
        let sh: Vec<String> = o.shape.iter().map(|v| v.to_string()).collect();
        hdr.push(format!(
            r#""{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{off},{}]}}"#,
            o.name,
            o.dtype,
            sh.join(","),
            off + o.data.len() as u64
        ));
        off += o.data.len() as u64;
    }
    let hdr = format!("{{{}}}", hdr.join(","));
    let mut f = std::io::BufWriter::new(std::fs::File::create(pos[1]).unwrap());
    f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hdr.as_bytes()).unwrap();
    let mut src = std::fs::File::open(pos[0]).unwrap();
    for (_, t) in &kept {
        src.seek(std::io::SeekFrom::Start(t.begin)).unwrap();
        std::io::copy(&mut (&mut src).take(t.end - t.begin), &mut f).unwrap();
    }
    for o in &outs {
        f.write_all(&o.data).unwrap();
    }
    f.flush().unwrap();
    eprintln!("wrote {} ({} trellis tensors)", pos[1], table.len());
}
