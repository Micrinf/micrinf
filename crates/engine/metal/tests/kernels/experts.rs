//! Routed experts: the trellis records of the model, then the expert store of the MTP head.
//!
//! Routed-expert trellis kernels on records of the trellis formats of store::FORMATS against the CPU reference decode
//! (store::TrellisMat::decode, src/codec.rs; bit-exact with the reference encoder's vectors, formats/reference_vectors.rs):
//! fmt2 records (tail-biting, per-part rates; 3INST ids 192..255 with QTIP's constants up to rate code 4 and with
//! the C5 table up to 7; extended ids 256..443 with the C5 / C8 table, and the 1- and 1.25-bit parts of the rate
//! codes 10 and 11) covering every part codec in both parts. One-hot inputs
//! read every weight of a record back through the kernels:
//! bit for bit through the decode down projection (experts_down) and the prefill grouped GEMM (experts_tiles_prefill +
//! experts_grouped_prefill_nax, gate_up and down), through the decode gate_up (experts_up) up to the swiglu's exp. The
//! 2-row verify kernels (experts_up_verify, experts_down_verify) and the grouped ones of up to 16 rows
//! (experts_up_grouped_verify, experts_down_input_verify + experts_down_grouped_verify) are bit-identical per row with
//! the decode kernels on random inputs. The records are loaded through store::load_layer_bank (one bank per part for
//! all formats, per-expert maps, sign check). Random records always (synthetic layers of the 3INST ids with and without
//! the C5 table, of the extended ids with the C5 / C8 table and with the C5 table); with `MICRINF_TEST_MODEL` (its
//! d4p-rows4/) also real records: the layer with the most trellis formats, two experts per format.
//!
//! The MTP expert store (fmt2 spec 6: `mtp/experts/`, a one-layer trellis store) on a synthetic store directory:
//! mtp::MtpStore reads and checks it (store.json, layer 0 with experts 0..255, trellis records only, one sign vector),
//! and mtp::TrellisMoe (the MTP head's MoE on the routed-expert kernels: experts_hadamard_sin per row, experts_up with
//! XDIV = KE, experts_down over rows x KE pairs) gives every (row, expert) pair bit for bit what the base layers'
//! decode MoE (the same kernels on one row) gives, on a mix of fmt2 formats.
//! The MTP head itself (mtp-int8.safetensors without the expert tensors) needs a real model: not covered here.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
use crate::common;
use crate::common::Rng;
use crate::{run, same, signs};
use micrinf_engine_metal::device::gpu::{Arg, Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::mtp::weights::expert_store_dir;
use micrinf_engine_metal::qwen4::mtp::{MtpStore, TrellisMoe};
use micrinf_engine_metal::qwen4::ops::experts::prefill::int8;
use micrinf_engine_metal::qwen4::run::chunk::{max_tiles, TILE_ROWS};
use micrinf_engine_metal::qwen4::specs::prefill::{
    build_for as pf_build_for, EXPERTS_DOWN_TILES_PREFILL, EXPERTS_GROUPED_INT8_PREFILL_NAX,
    EXPERTS_GROUPED_PREFILL_NAX, EXPERTS_ROWS_INT8_PREFILL, EXPERTS_TILES_PREFILL, EXPERTS_UP_TILES_PREFILL,
};
use micrinf_engine_metal::qwen4::specs::{self, i, spec};
use micrinf_engine_metal::qwen4::weights::codec::{Codec, Inst3Consts, Inst3Table};
use micrinf_engine_metal::qwen4::weights::loader::Plan;
use micrinf_engine_metal::qwen4::weights::store::{
    check_store_json, codec_index, codecs_of, load_layer_bank, read_index, Format, IndexEntry, LayerBank, TrellisMat,
    EMAP_STRIDE,
};
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

const H: usize = 2048;

/// grouped passes: no expert reaches this many rows: column tiles only (the engine's configuration)
const XSMIN: usize = 17;

const I: usize = 512;

const TOPK: usize = 8;

/// one-hot input value (fp16 1024: v * M exact in fp16 for every 3INST value)
const M: f32 = 1024.0;

/// One trellis matrix of a record: codebook values (fp16 bits, [rows][cols], column = segment * 128 + t) and row scales.
struct Mat {
    w: Vec<u16>,
    scale: Vec<f32>,
}

fn decode(rec: &[u8], m: &TrellisMat) -> Mat {
    let (w, scale) = m.decode(rec);
    Mat { w, scale }
}

struct Expert {
    e: usize,
    format: i32,
    /// part codecs (gate_up, down) in the store's table
    parts: (Codec, Codec),
    gu: Mat,
    dn: Mat,
}

impl Expert {
    fn new(e: usize, format: i32, t: &Inst3Table, rec: &[u8]) -> Expert {
        let (gu, dn) = Format::of_table(format, t).unwrap().layout().unwrap();
        Expert { e, format, parts: (gu.codec, dn.codec), gu: decode(rec, &gu), dn: decode(rec, &dn) }
    }
}

/// A random record of `format`: uniform random code words (every 16-bit window is a valid state), row scales
/// ~ U(0.5, 1.5) 1e-3 (gate_up) / 1e-2 (down), the given signs.
fn random_record(r: &mut Rng, format: i32, t: &Inst3Table, gsign: &[i8], dsign: &[i8]) -> Vec<u8> {
    let f = Format::of_table(format, t).unwrap();
    let (gu, dn) = f.layout().unwrap();
    let mut rec = vec![0u8; f.bytes()];
    for (m, sc, sg) in [(gu, 1e-3, gsign), (dn, 1e-2, dsign)] {
        for o in (m.vals..m.scale).step_by(4) {
            rec[o..o + 4].copy_from_slice(&(r.next() as u32).to_le_bytes());
        }
        for i in 0..m.rows {
            rec[m.scale + 4 * i..m.scale + 4 * i + 4].copy_from_slice(&((0.5 + r.f()) * sc).to_le_bytes());
        }
        for (i, &s) in sg.iter().enumerate() {
            rec[m.sign + i] = s as u8;
        }
    }
    rec
}

/// fmt2 formats of the 3INST family starting at `first` (192) covering the rate codes 0..=`max` in both parts:
/// first + 8 c + (max - c) (rates c / max - c). `max` 4 is what a store without `inst3` reads.
fn fmt2_ids(first: i32, max: i32) -> Vec<i32> {
    (0..=max).map(|c| first + 8 * c + (max - c)).collect()
}

/// Extended ids covering the rate codes 0..=`max` in both parts: 256 + 16 c + (max - c).
fn ext_ids(max: i32) -> Vec<i32> {
    (0..=max).map(|c| 256 + 16 * c + (max - c)).collect()
}

/// The 3INST table of a store whose rate codes 0..11 all use the C5 constants.
fn c5_table() -> Inst3Table {
    Inst3Table::uniform(Inst3Consts::C5)
}

/// The 3INST table of the final stores: `max` and C5 at the codes 0..7, C8 at 8 and 9.
fn c5c8_table(max: usize) -> Inst3Table {
    let mut t = Inst3Table { max_rate_code: Some(max), ..Inst3Table::DEFAULT };
    t.consts[..8].fill(Some(Inst3Consts::C5));
    t.consts[8..].fill(Some(Inst3Consts::C8));
    t
}

/// Every trellis format id of the format table in a store with the 3INST table `t` (a real store may hold any of them).
fn trellis_ids(t: &Inst3Table) -> Vec<i32> {
    Format::all(t).filter(|f| f.codecs().is_some()).map(|f| f.id).collect()
}

/// A layer bank of `recs` (expert, format, record) as the loader reads it from an experts.bin (records padded to 4,096).
fn bank_of(gpu: &Gpu, layer: i32, t: &Inst3Table, recs: &[(i32, i32, Vec<u8>)]) -> (LayerBank, Vec<Codec>) {
    let path = std::env::temp_dir().join(format!("micrinf-trellis-test-{}-{layer}.bin", std::process::id()));
    let mut f = File::create(&path).unwrap();
    let (mut index, mut off) = (Vec::new(), 0u64);
    for (expert, format, rec) in recs {
        let size = rec.len() as u64;
        f.write_all(rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push(IndexEntry { layer, expert: *expert, format: *format, offset: off, size });
        off += size + pad;
    }
    drop(f);
    let bank = load_layer_bank(gpu, &index, t, &File::open(&path).unwrap(), layer).unwrap();
    std::fs::remove_file(&path).unwrap();
    (bank, codecs_of(&index, t))
}

/// Synthetic layer 0: expert e has format ids[e % ids.len()] (`n` experts), one set of signs.
fn synthetic(gpu: &Gpu, ids: &[i32], t: &Inst3Table, n: usize) -> (LayerBank, Vec<Expert>, Vec<Codec>) {
    let mut r = Rng(5);
    let (gsign, dsign) = (signs(&mut r, 2048), signs(&mut r, 512));
    let recs: Vec<_> = (0..n)
        .map(|e| {
            let format = ids[e % ids.len()];
            (e as i32, format, random_record(&mut r, format, t, &gsign, &dsign))
        })
        .collect();
    let experts = recs.iter().map(|(e, format, rec)| Expert::new(*e as usize, *format, t, rec)).collect();
    let (bank, codecs) = bank_of(gpu, 0, t, &recs);
    (bank, experts, codecs)
}

/// The layer of a real store with the most trellis formats (first such layer), two experts per format.
fn real(gpu: &Gpu, dir: &Path) -> (LayerBank, Vec<Expert>, Vec<Codec>) {
    let index = read_index(&dir.join("index.npy")).unwrap();
    let t = check_store_json(&std::fs::read(dir.join("store.json")).unwrap(), &index).unwrap();
    let bin = File::open(dir.join("experts.bin")).unwrap();
    let nfmt =
        |l: i32| trellis_ids(&t).iter().filter(|&&f| index.iter().any(|e| e.layer == l && e.format == f)).count();
    let layer = (0..=index.iter().map(|e| e.layer).max().unwrap()).max_by_key(|&l| (nfmt(l), -l)).unwrap();
    let mut experts = Vec::new();
    for f in trellis_ids(&t) {
        let mut recs: Vec<&IndexEntry> = index.iter().filter(|e| e.layer == layer && e.format == f).collect();
        recs.sort_by_key(|e| e.expert);
        let pick: Vec<&IndexEntry> = match recs.as_slice() {
            [] => vec![],
            [a] => vec![a],
            [a, .., z] => vec![a, z],
        };
        for e in pick {
            let mut rec = vec![0u8; e.size as usize];
            bin.read_exact_at(&mut rec, e.offset).unwrap();
            experts.push(Expert::new(e.expert as usize, f, &t, &rec));
        }
    }
    let counts: Vec<String> = trellis_ids(&t)
        .iter()
        .filter(|&&f| index.iter().any(|e| e.layer == layer && e.format == f))
        .map(|&f| format!("format {f}: {}", index.iter().filter(|e| e.layer == layer && e.format == f).count()))
        .collect();
    eprintln!("real store: layer {layer} ({})", counts.join(", "));
    (load_layer_bank(gpu, &index, &t, &bin, layer).unwrap(), experts, codecs_of(&index, &t))
}

struct Kernels {
    exp_a1: Pipeline,
    exp_a8: Pipeline,
    exp_b: Pipeline,
    vexp_a: Pipeline,
    vexp_b: Pipeline,
    /// verify passes grouped by expert: (rows, experts_up_grouped_verify, experts_down_grouped_verify), and
    /// experts_down_input_verify
    vexp_g: Vec<(usize, Pipeline, Pipeline)>,
    /// grouped verify passes (expert tiles): (R, experts_tiles_verify) and experts_up_tiles_verify,
    /// experts_down_tiles_verify
    xg: Vec<(usize, Pipeline)>,
    xt: [Pipeline; 2],
    had: Pipeline,
    tiles: Pipeline,
    /// experts_grouped_prefill_nax gate_up and down, one instance per part codec
    nax: [Vec<Pipeline>; 2],
    /// prefill column tiles (MINR past any expert's rows: every tile), (gate_up, down) with FAST 0 / 1
    col: Vec<(Pipeline, Pipeline)>,
    rows: usize,
    nt: usize,
}

impl Kernels {
    /// The kernels for the part codecs `codecs` (a store's: its 3INST constants are compile-time).
    fn new(gpu: &Gpu, tokens: usize, codecs: &[Codec]) -> Kernels {
        let exp_a = |xdiv| spec("experts_up").instance(&[("RP", i(1)), ("XDIV", i(xdiv))], &[]);
        let insts = vec![
            exp_a(1),
            exp_a(8),
            spec("experts_down").instance(&[("RB", i(1))], &[]),
            spec("experts_up_verify").instance(&[("RP", i(1))], &[]),
            spec("experts_down_verify").instance(&[("RB", i(1))], &[]),
        ];
        let [exp_a1, exp_a8, exp_b, vexp_a, vexp_b] =
            specs::build_for(gpu, &insts, codecs).unwrap().try_into().ok().unwrap();
        let gr = [3usize, 5, 8, 16];
        let mut insts = vec![spec("experts_down_input_verify").instance(&[], &[])];
        for &r in &gr {
            let t = |n: &'static str| vec![(n, i(1)), ("R", i(r as i64))];
            insts.push(spec("experts_up_grouped_verify").instance(&t("RP"), &[]));
            insts.push(spec("experts_down_grouped_verify").instance(&t("RB"), &[]));
        }
        let mut ps = specs::build_for(gpu, &insts, codecs).unwrap().into_iter();
        let had = ps.next().unwrap();
        let vexp_g = gr.iter().map(|&r| (r, ps.next().unwrap(), ps.next().unwrap())).collect();
        let xr = [6usize, 16];
        let mut insts = vec![
            spec("experts_up_tiles_verify").instance(&[("RP", i(1))], &[]),
            spec("experts_down_tiles_verify").instance(&[("RB", i(1))], &[]),
        ];
        insts.extend(xr.iter().map(|&r| {
            spec("experts_tiles_verify").instance(&[("R", i(r as i64)), ("SMIN", i(XSMIN as i64)), ("CAP", i(16))], &[])
        }));
        let mut ps = specs::build_for(gpu, &insts, codecs).unwrap().into_iter();
        let xt: [Pipeline; 2] = std::array::from_fn(|_| ps.next().unwrap());
        let xg = xr.iter().map(|&r| (r, ps.next().unwrap())).collect();
        let nt = max_tiles(tokens);
        let ts = TILE_ROWS as i64;
        let insts = vec![
            EXPERTS_TILES_PREFILL.instance(&[TOPK as i64, nt as i64, ts]),
            EXPERTS_UP_TILES_PREFILL.instance(&[1 << 20, 0]),
            EXPERTS_DOWN_TILES_PREFILL.instance(&[1 << 20, 0]),
            EXPERTS_UP_TILES_PREFILL.instance(&[1 << 20, 1]),
            EXPERTS_DOWN_TILES_PREFILL.instance(&[1 << 20, 1]),
        ];
        let [tiles, ca0, cb0, ca1, cb1] = pf_build_for(gpu, &insts, codecs).unwrap().try_into().ok().unwrap();
        let col = vec![(ca0, cb0), (ca1, cb1)];
        Kernels {
            exp_a1,
            exp_a8,
            exp_b,
            vexp_a,
            vexp_b,
            vexp_g,
            xg,
            xt,
            had,
            tiles,
            nax: nax_pipes(gpu, codecs),
            col,
            rows: tokens * TOPK,
            nt,
        }
    }
}

/// experts_grouped_prefill_nax gate_up and down as the prefill builds them: one instance per part codec, each for its
/// codec's tiles.
fn nax_pipes(gpu: &Gpu, codecs: &[Codec]) -> [Vec<Pipeline>; 2] {
    [(H, 2 * I, 1), (I, H, 0)].map(|(c, r, xind)| {
        let t = |f| [c as i64, r as i64, TILE_ROWS as i64, 128, 64, 8, 1, xind, 0, f];
        let insts: Vec<_> =
            codecs.iter().map(|&c| EXPERTS_GROUPED_PREFILL_NAX.instance(&t(codec_index(c) as i64))).collect();
        pf_build_for(gpu, &insts, codecs).unwrap()
    })
}

/// The tiles of the codecs that the prefill runs in INT8 (int8.rs), on the one-hot rows `x` [n][K]: every weight within half a step of 1 / 126
/// of its codebook's largest value from the fp16 tile's `y`. `rows`: the tile rows' (codec, row scales).
#[allow(clippy::too_many_arguments)]
fn check_int8(
    gpu: &Gpu,
    codecs: &[Codec],
    bk: &LayerBank,
    gate: bool,
    x: &Buffer,
    tl: [&Buffer; 2],
    y: &[u16],
    rows: &[(Codec, &[f32])],
    nt: usize,
) {
    let (c, r) = if gate { (H, 2 * I) } else { (I, H) };
    let coarse: Vec<Codec> = codecs.iter().copied().filter(|&c| int8::fits(c)).collect();
    let mut insts: Vec<_> =
        coarse.iter().map(|&c| EXPERTS_GROUPED_INT8_PREFILL_NAX.instance(&int8::targs(gate, c))).collect();
    insts.push(EXPERTS_ROWS_INT8_PREFILL.instance(&[c as i64]));
    let pipes = pf_build_for(gpu, &insts, codecs).unwrap();
    let n = x.len() / (2 * c);
    let (q, ts, out) = (gpu.buffer(n * c).unwrap(), gpu.buffer(n * 4).unwrap(), gpu.buffer(y.len() * 2).unwrap());
    let grid = [c / 8, n, 1];
    gpu.run(|e| e.dispatch(pipes.last().unwrap(), &[x, &q, &ts].map(Arg::from), grid, [c / 8, 1, 1])).unwrap();
    let tail = [tl[0], tl[1], &ts, &out].map(Arg::from);
    let args = [&[Arg::from(&q)], &bank_args(bk, gate)[..], &tail].concat();
    pipes[..coarse.len()].iter().for_each(|p| run(gpu, p, &args, [(r / 128) * 256, nt, 1]));
    let out = out.to_vec::<u16>();
    // the peak of a codec goes over all 65,536 states: once per codec, not per row
    let mut peaks: Vec<(Codec, f32)> = Vec::new();
    for (t, (codec, scale)) in rows.iter().enumerate().filter(|(_, r)| int8::fits(r.0)) {
        let peak = match peaks.iter().find(|p| p.0 == *codec) {
            Some(p) => p.1,
            None => {
                peaks.push((*codec, int8::peak(*codec)));
                peaks[peaks.len() - 1].1
            }
        };
        let step = peak / 126.;
        for j in 0..r {
            let (a, b) = (f16_to_f32(out[t * r + j]), f16_to_f32(y[t * r + j]));
            assert!(
                (a - b).abs() <= 0.51 * step * M * scale[j].abs() + 2e-3 * b.abs() + 1e-6,
                "row {t} value {j}: {a} {b}"
            );
        }
    }
}

fn h16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

/// fp16(weight * M * row scale): the kernels' one-hot product (exact in fp16 / f32), then the row scale in f32
fn onehot_ref(w: u16, scale: f32) -> u16 {
    f32_to_f16(f16_to_f32(w) * M * scale)
}

/// Bank arguments of experts_up (`gate`) or experts_down (and experts_grouped_prefill_nax): the projection's per-expert
/// map, values and row scales.
fn bank_args(bk: &LayerBank, gate: bool) -> Vec<Arg<'_>> {
    let (m, v, sc) = if gate { (&bk.emap, &bk.gv, &bk.gs) } else { (&bk.dmap, &bk.dv, &bk.ds) };
    vec![Arg::from(m), Arg::from(v), Arg::from(sc)]
}

/// (expert, part codec index, slot) of every trellis expert of a per-expert map (gate_up: `emap`, down: `dmap`)
fn map_entries(map: &Buffer) -> Vec<(i32, i32, i32)> {
    let m = map.to_vec::<i32>();
    (0..256)
        .filter(|&e| m[e * EMAP_STRIDE] >= 0)
        .map(|e| (e as i32, m[e * EMAP_STRIDE], m[e * EMAP_STRIDE + 1]))
        .collect()
}

/// experts_up (and experts_up_verify) arguments: input xh, idx, the bank (gate/up), output h
fn exp_a_args<'a>(bk: &'a LayerBank, xh: &'a Buffer, idx: &'a Buffer, h: &'a Buffer) -> Vec<Arg<'a>> {
    [vec![Arg::from(xh), Arg::from(idx)], bank_args(bk, true), vec![Arg::from(h)]].concat()
}

/// expert tile kernel arguments: input rows, grouped picks, tiles, counts, the bank, output
fn tile_args<'a>(
    x: &'a Buffer,
    gp: &'a Buffer,
    tiles: &'a Buffer,
    cnt: &'a Buffer,
    bank: Vec<Arg<'a>>,
    out: &'a Buffer,
) -> Vec<Arg<'a>> {
    [vec![Arg::from(x), Arg::from(gp), Arg::from(tiles), Arg::from(cnt)], bank, vec![Arg::from(out)]].concat()
}

/// experts_down (and experts_down_verify) arguments: inputs h, sdn, idx, the bank (down), output y
fn exp_b_args<'a>(bk: &'a LayerBank, h: &'a Buffer, idx: &'a Buffer, y: &'a Buffer) -> Vec<Arg<'a>> {
    [vec![Arg::from(h), Arg::from(&bk.sdn), Arg::from(idx)], bank_args(bk, false), vec![Arg::from(y)]].concat()
}

/// Decode kernels: every weight through one-hot inputs (experts_up: 2048 pairs, pair c reads M e_c; experts_down: 512
/// pairs whose Hadamard-domain input is e_c), and experts_up_verify / experts_down_verify vs experts_up / experts_down
/// on 2 random rows.
fn check_decode(gpu: &Gpu, k: &Kernels, bk: &LayerBank, experts: &[Expert], name: &str) {
    let sdn: Vec<f32> = bk.sdn.to_vec::<u16>().iter().map(|&s| f16_to_f32(s)).collect();
    let xh = gpu.buffer(H * H * 2).unwrap();
    let mut x = vec![0u16; H * H];
    for c in 0..H {
        x[c * H + c] = f32_to_f16(M);
    }
    // SAFETY: fresh buffer, not in use by the GPU
    unsafe { xh.as_mut_slice::<u16>() }.copy_from_slice(&x);
    // down input of pair c: h_i = sdn_i H[i][c] M / 512, so that H(h * sdn) = M e_c exactly
    let hb: Vec<f32> = (0..I * I)
        .map(|j| {
            let (c, i) = (j / I, j % I);
            sdn[i] * if (i & c).count_ones() % 2 == 0 { M } else { -M } / 512.0
        })
        .collect();
    let hd = gpu.buffer_from(&h16(&hb)).unwrap();
    let h = gpu.buffer(H * I * 2).unwrap();
    let y = gpu.buffer(I * H * 2).unwrap();
    for ex in experts {
        let idx = gpu.buffer_from(&vec![ex.e as i32; H]).unwrap();
        run(gpu, &k.exp_a1, &exp_a_args(bk, &xh, &idx, &h), [(I / 8) * 256, H, 1]);
        let (gu, hv) = (&ex.gu, h.to_vec::<u16>());
        let mut bad = 0;
        for c in 0..H {
            for rp in 0..I {
                let g = f16_to_f32(onehot_ref(gu.w[rp * H + c], gu.scale[rp]));
                let u = f16_to_f32(onehot_ref(gu.w[(I + rp) * H + c], gu.scale[I + rp]));
                let want = g as f64 / (1.0 + (-g as f64).exp()) * u as f64;
                let got = f16_to_f32(hv[c * I + rp]) as f64;
                if (got - want).abs() > 4e-3 * want.abs() + 1e-6 {
                    if bad < 5 {
                        eprintln!("{name} E{} experts_up row {rp} col {c}: {got} != {want}", ex.e);
                    }
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "{name} E{} (format {}): experts_up one-hot mismatches", ex.e, ex.format);

        let idx = gpu.buffer_from(&vec![ex.e as i32; I]).unwrap();
        run(gpu, &k.exp_b, &exp_b_args(bk, &hd, &idx, &y), [(H * 4 / 256) * 256, I, 1]);
        let (dn, yv) = (&ex.dn, y.to_vec::<u16>());
        let bad = (0..I * H).filter(|&j| !same(yv[j], onehot_ref(dn.w[(j % H) * I + j / H], dn.scale[j % H]))).count();
        assert_eq!(bad, 0, "{name} E{} (format {}): experts_down one-hot mismatches", ex.e, ex.format);
    }

    // verify pass of 2 rows of 8 distinct experts each (the tested ones first, then other trellis experts of the
    // layer): row 1 shares 4 of row 0's experts
    let mut ids: Vec<i32> = experts.iter().map(|e| e.e as i32).collect();
    for (e, _, _) in map_entries(&bk.emap) {
        if !ids.contains(&e) {
            ids.push(e);
        }
    }
    assert!(ids.len() >= 12, "{name}: fewer than 12 trellis experts");
    let (row0, row1) = (ids[..8].to_vec(), ids[4..12].to_vec());
    let mut r = Rng(9);
    let xs: Vec<f32> = (0..2 * H).map(|_| r.f() * 2.0 - 1.0).collect();
    let xv = gpu.buffer_from(&h16(&xs)).unwrap();
    let idx = gpu.buffer_from(&[row0, row1].concat()).unwrap();
    let (ha, hb) = (gpu.buffer(16 * I * 2).unwrap(), gpu.buffer(16 * I * 2).unwrap());
    let (ya, yb) = (gpu.buffer(16 * H * 2).unwrap(), gpu.buffer(16 * H * 2).unwrap());
    for (p, hh, grid) in [(&k.exp_a8, &ha, [(I / 8) * 256, 16, 1]), (&k.vexp_a, &hb, [(I / 8) * 256, 16, 1])] {
        run(gpu, p, &exp_a_args(bk, &xv, &idx, hh), grid);
    }
    assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: experts_up_verify != experts_up");
    assert!(ha.to_vec::<u16>().iter().any(|&v| v & 0x7FFF != 0), "{name}: experts_up output all zero");
    for (p, yy) in [(&k.exp_b, &ya), (&k.vexp_b, &yb)] {
        run(gpu, p, &exp_b_args(bk, &ha, &idx, yy), [(H * 4 / 256) * 256, 16, 1]);
    }
    assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: experts_down_verify != experts_down");

    // verify passes grouped by expert (experts_up_grouped_verify, experts_down_input_verify +
    // experts_down_grouped_verify) of R = 3..16 rows vs the decode kernels over the 8 R pairs: row j takes 8
    // consecutive experts of a short list from 3 j on, so experts are shared by up to 16 rows (chunks of 8 rows per
    // weight decode)
    let n = ids.len().min(14);
    for (nr, pa, pb) in &k.vexp_g {
        let nr = *nr;
        let rows: Vec<i32> = (0..nr).flat_map(|j| (0..8).map(|c| ids[(3 * j + c) % n]).collect::<Vec<_>>()).collect();
        let xs: Vec<f32> = (0..nr * H).map(|_| r.f() * 2.0 - 1.0).collect();
        let xv = gpu.buffer_from(&h16(&xs)).unwrap();
        let idx = gpu.buffer_from(&rows).unwrap();
        let np = 8 * nr;
        let (ha, hb) = (gpu.buffer(np * I * 2).unwrap(), gpu.buffer(np * I * 2).unwrap());
        let (ya, yb, hs) =
            (gpu.buffer(np * H * 2).unwrap(), gpu.buffer(np * H * 2).unwrap(), gpu.buffer(np * I * 2).unwrap());
        for (p, hh) in [(&k.exp_a8, &ha), (pa, &hb)] {
            run(gpu, p, &exp_a_args(bk, &xv, &idx, hh), [(I / 8) * 256, np, 1]);
        }
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: experts_up_grouped_verify (R {nr}) != experts_up");
        run(gpu, &k.exp_b, &exp_b_args(bk, &ha, &idx, &ya), [(H * 4 / 256) * 256, np, 1]);
        run(gpu, &k.had, &[Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&hs)], [256, nr, 1]);
        let args = [
            Arg::from(&hs),
            Arg::from(&idx),
            Arg::from(&bk.dmap),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(&yb),
        ];
        run(gpu, pb, &args, [(H * 4 / 256) * 256, np, 1]);
        assert_eq!(
            ya.to_vec::<u16>(),
            yb.to_vec::<u16>(),
            "{name}: experts_down_grouped_verify (R {nr}) != experts_down"
        );
    }

    // grouped passes (expert tiles): the picks grouped by expert (experts_tiles_verify), every expert on column tiles
    // (XSMIN is above any expert's rows): every pick bit-identical with experts_up / experts_down.
    let p = &k.xt;
    for (nr, pg) in k.xg.iter() {
        let nr = *nr;
        let rows: Vec<i32> = (0..nr).flat_map(|j| (0..8).map(|c| ids[(3 * j + c) % n]).collect::<Vec<_>>()).collect();
        let xs: Vec<f32> = (0..nr * H).map(|_| r.f() * 2.0 - 1.0).collect();
        let xv = gpu.buffer_from(&h16(&xs)).unwrap();
        let idx = gpu.buffer_from(&rows).unwrap();
        let np = 8 * nr;
        let b = |n: usize| gpu.buffer(n).unwrap();
        let (gp, st, ct, cnt) = (b(np * 4), b(256 * 16), b(256 * 16), b(16));
        let (ha, hb, hs, ya, yb) = (b(np * I * 2), b(np * I * 2), b(np * I * 2), b(np * H * 2), b(np * H * 2));
        run(gpu, &k.exp_a8, &exp_a_args(bk, &xv, &idx, &ha), [(I / 8) * 256, np, 1]);
        run(gpu, pg, &[Arg::from(&idx), Arg::from(&gp), Arg::from(&st), Arg::from(&ct), Arg::from(&cnt)], [256, 1, 1]);
        run(gpu, &p[0], &tile_args(&xv, &gp, &ct, &cnt, bank_args(bk, true), &hb), [(I / 8) * 256, np, 1]);
        let cv = cnt.to_vec::<u32>();
        assert_eq!(cv[0], 0, "{name}: R {nr}: expert tiles with SMIN above the rows");
        assert_eq!(
            ha.to_vec::<u16>(),
            hb.to_vec::<u16>(),
            "{name}: R {nr}: experts_up_tiles_verify tiles != experts_up"
        );
        // down from the same inputs (experts_up's h)
        run(gpu, &k.exp_b, &exp_b_args(bk, &ha, &idx, &ya), [(H * 4 / 256) * 256, np, 1]);
        run(gpu, &k.had, &[Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&hs)], [256, nr, 1]);
        run(gpu, &p[1], &tile_args(&hs, &gp, &ct, &cnt, bank_args(bk, false), &yb), [(H * 4 / 256) * 256, np, 1]);
        assert_eq!(
            ya.to_vec::<u16>(),
            yb.to_vec::<u16>(),
            "{name}: R {nr}: experts_down_tiles_verify tiles != experts_down"
        );
        eprintln!("{name}: tiles R {nr}: {} column tiles: = experts_up / experts_down", cv[1]);
    }
}

/// Prefill: TOPK experts per token for 2048 tokens; experts_tiles_prefill tiles (one expert each),
/// experts_grouped_prefill_nax gate_up with token t's input M e_t (every gate_up column) and down with row r's input M
/// e_(t mod 512).
fn check_prefill(gpu: &Gpu, k: &Kernels, bk: &LayerBank, experts: &[Expert], name: &str) {
    let s = k.rows / TOPK;
    // token t's pairs: TOPK experts from position t on (cyclic: every tested expert gets rows; with fewer than TOPK
    // experts a token repeats some)
    let n = experts.len();
    let idx: Vec<i32> = (0..s * TOPK).map(|p| experts[(p % TOPK + p / TOPK) % n].e as i32).collect();
    let idxb = gpu.buffer_from(&idx).unwrap();
    let prm = gpu.buffer_from(&[s as i32]).unwrap();
    let tiles = gpu.buffer(k.nt * 16).unwrap();
    let (tok, pw, src) =
        (gpu.buffer(k.rows * 4).unwrap(), gpu.buffer(k.rows * 4).unwrap(), gpu.buffer(k.rows * 4).unwrap());
    let cnt = gpu.buffer(16).unwrap();
    let args = [&idxb, &bk.emap, &prm, &tiles, &tok, &pw, &src, &cnt].map(Arg::from);
    gpu.run(|enc| enc.dispatch(&k.tiles, &args, [1024, 1, 1], [1024, 1, 1])).unwrap();
    let (cnt, tl, tok_v, pw_v) = (cnt.to_vec::<i32>(), tiles.to_vec::<i32>(), tok.to_vec::<i32>(), pw.to_vec::<i32>());
    let rows = cnt[0] as usize;
    assert_eq!(rows, s * TOPK, "{name}: experts_tiles_prefill rows");
    let (gmap, dmap) = (map_entries(&bk.emap), map_entries(&bk.dmap));
    for t in 0..cnt[1] as usize {
        let (e, row0, nr) = (tl[t * 4], tl[t * 4 + 1] as usize, tl[t * 4 + 2] as usize);
        assert!((1..=TILE_ROWS).contains(&nr), "{name}: tile {t} rows {nr}");
        for r in row0..row0 + nr {
            assert_eq!(idx[pw_v[r] as usize], e, "{name}: row {r} of tile {t}");
        }
        let ex = experts.iter().find(|x| x.e as i32 == e).unwrap();
        let (gu, dn) = ex.parts;
        let f = |m: &[(i32, i32, i32)]| m.iter().find(|m| m.0 == e).unwrap().1 as usize;
        assert_eq!((codec_index(gu), codec_index(dn)), (f(&gmap), f(&dmap)), "{name}: part codecs of E{e}");
    }

    let mut x = vec![0u16; s * H];
    for t in 0..s {
        x[t * H + t % H] = f32_to_f16(M);
    }
    let xb = gpu.buffer_from(&x).unwrap();
    let gu = gpu.buffer(k.rows * 2 * I * 2).unwrap();
    let args =
        [&[Arg::from(&xb)], &bank_args(bk, true)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&gu)]].concat();
    k.nax[0].iter().for_each(|p| run(gpu, p, &args, [(2 * I / 128) * 256, k.nt, 1]));
    let guv = gu.to_vec::<u16>();
    // the same tiles as column tiles (experts_up_tiles_prefill): the same values
    let guc = gpu.buffer(k.rows * 2 * I * 2).unwrap();
    let argc =
        [&[Arg::from(&xb)], &bank_args(bk, true)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&guc)]].concat();
    for (f, (ca, _)) in k.col.iter().enumerate() {
        run(gpu, ca, &argc, [64 * 256, k.nt, 1]);
        let gucv = guc.to_vec::<u16>();
        let badc = (0..rows * 2 * I).filter(|&e| !same(gucv[e], guv[e])).count();
        assert_eq!(
            badc, 0,
            "{name}: experts_up_tiles_prefill (FAST {f}) vs experts_grouped_prefill_nax gate_up one-hot mismatches"
        );
    }
    let of = |r: usize| experts.iter().find(|e| e.e as i32 == idx[pw_v[r] as usize]).unwrap();
    let mut codecs: Vec<Codec> = Vec::new();
    for c in experts.iter().flat_map(|e| [e.parts.0, e.parts.1]) {
        if !codecs.contains(&c) {
            codecs.push(c);
        }
    }
    let parts: Vec<_> = (0..rows).map(|r| (of(r).parts.0, &of(r).gu.scale[..])).collect();
    check_int8(gpu, &codecs, bk, true, &xb, [&tiles, &tok], &guv, &parts, k.nt);
    let mut hh = vec![0u16; k.rows * I];
    let mut bad = 0;
    for r in 0..rows {
        let t = tok_v[r] as usize;
        let ex = experts.iter().find(|e| e.e as i32 == idx[pw_v[r] as usize]).unwrap();
        bad += (0..2 * I)
            .filter(|&n| !same(guv[r * 2 * I + n], onehot_ref(ex.gu.w[n * H + t % H], ex.gu.scale[n])))
            .count();
        hh[r * I + t % I] = f32_to_f16(M);
    }
    assert_eq!(bad, 0, "{name}: experts_grouped_prefill_nax gate_up one-hot mismatches");

    let hb = gpu.buffer_from(&hh).unwrap();
    let ye = gpu.buffer(k.rows * H * 2).unwrap();
    let args =
        [&[Arg::from(&hb)], &bank_args(bk, false)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&ye)]].concat();
    k.nax[1].iter().for_each(|p| run(gpu, p, &args, [(H / 128) * 256, k.nt, 1]));
    let yv = ye.to_vec::<u16>();
    let parts: Vec<_> = (0..rows).map(|r| (of(r).parts.1, &of(r).dn.scale[..])).collect();
    check_int8(gpu, &codecs, bk, false, &hb, [&tiles, &tok], &yv, &parts, k.nt);
    let yc = gpu.buffer(k.rows * H * 2).unwrap();
    let argc =
        [&[Arg::from(&hb)], &bank_args(bk, false)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&yc)]].concat();
    for (f, (_, cb)) in k.col.iter().enumerate() {
        run(gpu, cb, &argc, [32 * 256, k.nt, 1]);
        let ycv = yc.to_vec::<u16>();
        let badc = (0..rows * H).filter(|&e| !same(ycv[e], yv[e])).count();
        assert_eq!(
            badc, 0,
            "{name}: experts_down_tiles_prefill (FAST {f}) vs experts_grouped_prefill_nax down one-hot mismatches"
        );
    }
    let mut bad = 0;
    for r in 0..rows {
        let c = tok_v[r] as usize % I;
        let ex = experts.iter().find(|e| e.e as i32 == idx[pw_v[r] as usize]).unwrap();
        bad += (0..H).filter(|&n| !same(yv[r * H + n], onehot_ref(ex.dn.w[n * I + c], ex.dn.scale[n]))).count();
    }
    assert_eq!(bad, 0, "{name}: experts_grouped_prefill_nax down one-hot mismatches");
}

#[test]
fn trellis_formats_against_cpu_decode() {
    let Some(gpu) = common::gpu() else { return };
    let mut cases = vec![
        ("3inst", synthetic(&gpu, &fmt2_ids(192, 4), &Inst3Table::DEFAULT, 16)),
        ("3inst C5", synthetic(&gpu, &fmt2_ids(192, 7), &c5c8_table(7), 16)),
        ("ext C5/C8", synthetic(&gpu, &ext_ids(9), &c5c8_table(9), 24)),
        ("ext C5 1 / 1.25 bits", synthetic(&gpu, &ext_ids(11), &c5_table(), 24)),
    ];
    match common::model_dir() {
        Some(dir) => cases.push(("real", real(&gpu, &dir.join("d4p-rows4")))),
        None => eprintln!("skipped: the real records (MICRINF_TEST_MODEL not set); random records only"),
    }
    for (name, (bank, experts, codecs)) in &cases {
        let k = Kernels::new(&gpu, H, codecs);
        check_decode(&gpu, &k, bank, experts, name);
        check_prefill(&gpu, &k, bank, experts, name);
        let fmts: Vec<String> = experts.iter().map(|e| format!("E{} f{}", e.e, e.format)).collect();
        eprintln!("{name}: {} records bit-exact ({})", experts.len(), fmts.join(", "));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Output hashes on a mixed layer: the exact bits every routed-expert kernel produces on random inputs, pinned by
// constants (taken from the kernels, which are bit-exact with the CPU reference in trellis_formats_against_cpu_decode), so that a change of the bank layout,
// the per-expert map or the kernels' format dispatch that is not bit-identical fails here.

/// FNV-1a 64 of the fp16 / i32 words
fn fnv<T: Copy + Into<i64>>(v: &[T]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in v {
        for b in (x.into() as u64).to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Record bytes of the non-trellis format (FP16 0): the trellis kernels must skip this expert.
const SPECIAL_RECORDS: [(i32, usize); 1] = [(0, 6291456)];

/// Synthetic layer 3: twelve experts of the trellis formats `formats` (in turn) at scattered ids, plus one record of
/// the non-trellis format. Returns the bank, the trellis expert ids, the special ids and the layer's part codecs.
fn mixed(gpu: &Gpu, formats: &[i32], t: &Inst3Table) -> (LayerBank, Vec<i32>, Vec<i32>, Vec<Codec>) {
    let mut r = Rng(77);
    let (gsign, dsign) = (signs(&mut r, 2048), signs(&mut r, 512));
    let tr: Vec<i32> = (0..12).map(|j| (j * 37 + 5) % 256).collect();
    let sp = vec![0];
    let mut recs: Vec<_> = tr
        .iter()
        .enumerate()
        .map(|(j, &e)| {
            let format = formats[j % formats.len()];
            (e, format, random_record(&mut r, format, t, &gsign, &dsign))
        })
        .collect();
    recs.extend(sp.iter().zip(SPECIAL_RECORDS).map(|(&e, (format, size))| (e, format, vec![0x5Au8; size])));
    let (bank, codecs) = bank_of(gpu, 3, t, &recs);
    (bank, tr, sp, codecs)
}

/// experts_tiles_prefill arguments (the tile list's inputs)
fn tiles_args<'a>(bk: &'a LayerBank, idx: &'a Buffer, prm: &'a Buffer) -> Vec<Arg<'a>> {
    [idx, &bk.emap, prm].map(Arg::from).to_vec()
}

/// 3INST ids (2 / 2, 2.5 / 2.5, 3 / 3.5 bits; 4 / 1.5 bits) in one layer, read with a table of max rate code 7
const INST3_MIXED: [i32; 4] = [192 + 9, 192 + 18, 192 + 28, 192 + 40];

/// the same without a table (rate codes up to 4): the last id 3.5 / 1.5 bits
const DEFAULT_MIXED: [i32; 4] = [192 + 9, 192 + 18, 192 + 28, 192 + 32];

/// the same for a layer of the [`DEFAULT_MIXED`] formats (taken from the kernels, which are bit-exact with the CPU
/// reference: trellis_formats_against_cpu_decode)
const INST3_HASHES: &[(&str, u64)] = &[
    ("experts_up", 0x5e16c0dce8ad0ca8),
    ("experts_down", 0x55444409c129c709),
    ("kVExp 2", 0xdaa782b3ac747268),
    ("experts_grouped_prefill_nax gate/up", 0x3c5c62ef272631eb),
    ("experts_grouped_prefill_nax down", 0x6ca1d7404b00df7a),
];

/// the [`INST3_MIXED`] layer read with the C5 table, every 3INST id part 3INST-C5 (max rate code 7)
/// (the kernels bit-exact with the CPU reference in trellis_formats_against_cpu_decode)
const C5_HASHES: &[(&str, u64)] = &[
    ("experts_up", 0x43d12e9e75d9fced),
    ("experts_down", 0x3e995fccb6f39bec),
    ("kVExp 2", 0xd2ba3d79f28332c4),
    ("experts_grouped_prefill_nax gate/up", 0x3d051e7a0b897e6d),
    ("experts_grouped_prefill_nax down", 0x3329753b5b2a9ef1),
];

/// extended ids (8 / 8, 7 / 4, 2 / 2 bits, 8 / 1.5) with a 3INST id, the C5 / C8 table
const EXT_MIXED: [i32; 5] = [192 + 28, 256 + 16 * 9 + 9, 256 + 16 * 8 + 5, 256 + 16 + 1, 256 + 16 * 9];

const EXT_HASHES: &[(&str, u64)] = &[
    ("experts_up", 0xc73674303aa5aac6),
    ("experts_down", 0xa5fb6b3e1f293ec9),
    ("kVExp 2", 0x60b468701a5b19d9),
    ("experts_grouped_prefill_nax gate/up", 0x18732bc100af92d9),
    ("experts_grouped_prefill_nax down", 0xa0acb925cb184ad1),
];

#[test]
fn trellis_mixed_layer_hashes() {
    let Some(gpu) = common::gpu() else { return };
    let hex = |v: &[(&str, u64)]| v.iter().map(|(n, h)| format!("{n} {h:016x}")).collect::<Vec<_>>();
    let d = Inst3Table::DEFAULT;
    let cases = [
        (&DEFAULT_MIXED[..], d, INST3_HASHES),
        (&INST3_MIXED[..], c5c8_table(7), C5_HASHES),
        (&EXT_MIXED[..], c5c8_table(9), EXT_HASHES),
    ];
    // every case printed (pins to copy), then compared
    let got: Vec<_> = cases.iter().map(|(formats, t, _)| mixed_hashes(&gpu, formats, t)).collect();
    for ((formats, _, _), g) in cases.iter().zip(&got) {
        eprintln!("formats {formats:?}:");
        for (n, v) in g {
            eprintln!("    (\"{n}\", 0x{v:016x}),");
        }
    }
    for ((formats, _, want), g) in cases.iter().zip(&got) {
        assert_eq!(hex(g), hex(want), "output hashes of the mixed layer of formats {formats:?}");
    }
}

fn mixed_hashes(gpu: &Gpu, formats: &[i32], t: &Inst3Table) -> Vec<(&'static str, u64)> {
    // kernels compiled for the layer's codecs only, as an engine does for its store (store::codecs_of)
    let (bk, tr, sp, codecs) = mixed(gpu, formats, t);
    let all: Vec<i32> = [&tr[..], &sp[..]].concat();
    let mut got: Vec<(&'static str, u64)> = Vec::new();

    // decode / verify / merged passes: 4 rows of 8 experts each (every format and the specials, shared across rows)
    let insts = vec![
        spec("experts_up").instance(&[("RP", i(1)), ("XDIV", i(8))], &[]),
        spec("experts_down").instance(&[("RB", i(1))], &[]),
        spec("experts_up_verify").instance(&[("RP", i(1))], &[]),
        spec("experts_down_verify").instance(&[("RB", i(1))], &[]),
    ];
    let [ea, eb, va, vb] = specs::build_for(gpu, &insts, &codecs).unwrap().try_into().ok().unwrap();
    let a = |k: usize| all[k];
    let rows: Vec<i32> = [
        (0..8).map(a).collect::<Vec<_>>(),
        (4..12).map(a).collect(),
        [10, 11, 12, 9, 8, 0, 1, 2].map(a).to_vec(),
        [12, 7, 3, 12, 9, 1, 10, 5].map(a).to_vec(),
    ]
    .concat();
    let mut r = Rng(2026);
    let xh = gpu.buffer_from(&r.h(4 * H, 1.0)).unwrap();
    let idx = gpu.buffer_from(&rows).unwrap();
    let ga = |p: usize| [(I / 8) * 256, p, 1];
    let gb = |p: usize| [(H * 4 / 256) * 256, p, 1];
    let h = gpu.buffer(32 * I * 2).unwrap();
    let y = gpu.buffer(32 * H * 2).unwrap();
    run(gpu, &ea, &exp_a_args(&bk, &xh, &idx, &h), ga(32));
    run(gpu, &eb, &exp_b_args(&bk, &h, &idx, &y), gb(32));
    let (hv, yv) = (h.to_vec::<u16>(), y.to_vec::<u16>());
    for (pair, &e) in rows.iter().enumerate() {
        let zero = |v: &[u16]| v.iter().all(|&x| x == 0);
        let special = sp.contains(&e);
        assert_eq!(zero(&hv[pair * I..(pair + 1) * I]), special, "experts_up pair {pair} (E{e})");
        assert_eq!(zero(&yv[pair * H..(pair + 1) * H]), special, "experts_down pair {pair} (E{e})");
    }
    got.push(("experts_up", fnv(&hv)));
    got.push(("experts_down", fnv(&yv)));
    {
        let (n, pa, pb) = (2, &va, &vb);
        let (h2, y2) = (gpu.buffer(8 * n * I * 2).unwrap(), gpu.buffer(8 * n * H * 2).unwrap());
        run(gpu, pa, &exp_a_args(&bk, &xh, &idx, &h2), ga(8 * n));
        // the down pass reads experts_up's h (the same per row: checked by the hash of h2)
        run(gpu, pb, &exp_b_args(&bk, &h, &idx, &y2), gb(8 * n));
        let (h2, y2) = (h2.to_vec::<u16>(), y2.to_vec::<u16>());
        assert_eq!(h2[..], hv[..8 * n * I], "merged gate/up of {n} rows != experts_up");
        assert_eq!(y2[..], yv[..8 * n * H], "merged down of {n} rows != experts_down");
        got.push(("kVExp 2", fnv(&h2) ^ fnv(&y2).rotate_left(1)));
    }

    // prefill: S tokens x TOPK distinct experts of the layer (specials included: no rows), tile list + grouped GEMMs
    let s = 200;
    let nt = max_tiles(s);
    let insts = [EXPERTS_TILES_PREFILL.instance(&[TOPK as i64, nt as i64, TILE_ROWS as i64])];
    let [ptiles] = pf_build_for(gpu, &insts, &codecs).unwrap().try_into().ok().unwrap();
    let [pgu, pdn] = nax_pipes(gpu, &codecs);
    let mut pidx = Vec::with_capacity(s * TOPK);
    for _ in 0..s {
        let mut pool = all.clone();
        for _ in 0..TOPK {
            pidx.push(pool.swap_remove(r.next() as usize % pool.len()));
        }
    }
    let idxb = gpu.buffer_from(&pidx).unwrap();
    let prm = gpu.buffer_from(&[s as i32]).unwrap();
    let x = gpu.buffer_from(&r.h(s * H, 1.0)).unwrap();
    // down inputs: a fixed random row per (token, expert) pair, placed at that pair's row
    let hrows = r.h(s * TOPK * I, 1.0);
    let mut first: Option<(u64, u64)> = None;
    for _round in 0..2 {
        let tiles = gpu.buffer(nt * 16).unwrap();
        let [tok, pw, src] = [0; 3].map(|_| gpu.buffer(s * TOPK * 4).unwrap());
        let cnt = gpu.buffer(16).unwrap();
        let mut args = tiles_args(&bk, &idxb, &prm);
        args.extend([&tiles, &tok, &pw, &src, &cnt].map(Arg::from));
        gpu.run(|enc| enc.dispatch(&ptiles, &args, [1024, 1, 1], [1024, 1, 1])).unwrap();
        let nr = cnt.to_vec::<i32>()[0] as usize;
        let n_special = pidx.iter().filter(|e| sp.contains(e)).count();
        assert_eq!(nr, s * TOPK - n_special, "experts_tiles_prefill rows");
        let (pwv, srcv) = (pw.to_vec::<i32>(), src.to_vec::<i32>());
        let gu = gpu.buffer(s * TOPK * 2 * I * 2).unwrap();
        let args = [&[Arg::from(&x)], &bank_args(&bk, true)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&gu)]]
            .concat();
        pgu.iter().for_each(|p| run(gpu, p, &args, [(2 * I / 128) * 256, nt, 1]));
        let mut hh = vec![0u16; s * TOPK * I];
        for rr in 0..nr {
            let p = pwv[rr] as usize;
            hh[rr * I..(rr + 1) * I].copy_from_slice(&hrows[p * I..(p + 1) * I]);
        }
        let hb = gpu.buffer_from(&hh).unwrap();
        let ye = gpu.buffer(s * TOPK * H * 2).unwrap();
        let args =
            [&[Arg::from(&hb)], &bank_args(&bk, false)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&ye)]]
                .concat();
        pdn.iter().for_each(|p| run(gpu, p, &args, [(H / 128) * 256, nt, 1]));
        // outputs in pair order (rows of an expert come in any order: atomics)
        let (guv, yev) = (gu.to_vec::<u16>(), ye.to_vec::<u16>());
        let (mut og, mut oy) = (Vec::new(), Vec::new());
        for (p, &sr) in srcv.iter().enumerate() {
            assert_eq!(sr < 0, sp.contains(&pidx[p]), "experts_tiles_prefill src of pair {p}");
            if sr >= 0 {
                let sr = sr as usize;
                og.extend_from_slice(&guv[sr * 2 * I..(sr + 1) * 2 * I]);
                oy.extend_from_slice(&yev[sr * H..(sr + 1) * H]);
            }
        }
        let hs = (fnv(&og), fnv(&oy));
        assert!(first.is_none_or(|f| f == hs), "prefill outputs differ between two runs");
        first = Some(hs);
    }
    let (hg, hd) = first.unwrap();
    got.push(("experts_grouped_prefill_nax gate/up", hg));
    got.push(("experts_grouped_prefill_nax down", hd));
    got
}

const KE: usize = 8;

/// index.npy of (layer, expert, format, offset, size) records (the store's structured dtype)
fn write_index(path: &Path, recs: &[(i32, i32, i32, u64, u64)]) {
    let descr =
        "[('layer', '<i4'), ('expert', '<i4'), ('format', '<i4'), ('pad', '<i4'), ('offset', '<i8'), ('size', '<i8')]";
    let mut hdr = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': ({},), }}", recs.len());
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    b.extend_from_slice(hdr.as_bytes());
    for &(l, e, f, o, s) in recs {
        for v in [l, e, f, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&o.to_le_bytes());
        b.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

/// The 3INST table of the test store: max rate code 7 (as the published MTP stores), QTIP's constants.
fn mtp_table() -> Inst3Table {
    Inst3Table { max_rate_code: Some(7), ..Inst3Table::DEFAULT }
}

/// store.json with the rows4 layout, the fmt2 parameters and the parts of `ids` (`fmt2`: include trellis.fmt2)
fn store_json(ids: &[i32], fmt2: bool) -> String {
    let t = mtp_table();
    let parts: Vec<String> = ids
        .iter()
        .map(|&id| {
            let b = Format::of_table(id, &t).unwrap().part_bytes().unwrap();
            format!(
                r#""{id}": [["uint32", [], {}], ["uint8", [], {}], ["uint32", [], {}], ["uint8", [], {}]]"#,
                b[0], b[1], b[2], b[3]
            )
        })
        .collect();
    let f2 = r#""fmt2": {"rate_bits": [192, 256, 320, 384, 448, 512, 640, 768], "tail_biting": true, "segment": 128}"#;
    format!(
        r#"{{"trellis_layout": "rows4", "layers": 1, "experts": 256, "trellis": {{"codebook": "mul1"{}}}, "inst3": {{"max_rate_code": 7}}, "parts": {{{}}}}}"#,
        if fmt2 { format!(", {f2}") } else { String::new() },
        parts.join(", ")
    )
}

/// Format of expert e: mostly 1.5-bit (small records), some 4-bit (the MTP rate), 6 / 5-bit, 2-bit and an id of
/// 2 / 3.5 bits (all 3INST, the store's max rate code is 7).
fn format_of(e: usize) -> i32 {
    match e % 16 {
        1 => 237,
        2 => 254,
        3 => 201,
        4 => 192 + 8 + 4,
        _ => 192,
    }
}

/// A one-layer store of 256 experts in `dir` (random code words and scales for the experts in `live`, zeros else;
/// one set of signs).
fn write_store(dir: &Path, live: &[i32], layer: i32) {
    std::fs::create_dir_all(dir).unwrap();
    let mut r = Rng(31);
    let (gsign, dsign) = (signs(&mut r, 2048), signs(&mut r, 512));
    let (gsign, dsign) = {
        let u = |v: &[i8]| v.iter().map(|&s| s as u8).collect::<Vec<u8>>();
        (u(&gsign), u(&dsign))
    };
    let mut f = File::create(dir.join("experts.bin")).unwrap();
    let (mut index, mut off) = (Vec::new(), 0u64);
    for e in 0..256 {
        let format = format_of(e);
        let fm = Format::of_table(format, &mtp_table()).unwrap();
        let (gu, dn) = fm.layout().unwrap();
        let mut rec = vec![0u8; fm.bytes()];
        for (m, sc, sg) in [(gu, 1e-3, &gsign), (dn, 1e-2, &dsign)] {
            if live.contains(&(e as i32)) {
                for o in (m.vals..m.scale).step_by(4) {
                    rec[o..o + 4].copy_from_slice(&(r.next() as u32).to_le_bytes());
                }
                for k in 0..m.rows {
                    rec[m.scale + 4 * k..][..4].copy_from_slice(&((0.5 + r.f()) * sc).to_le_bytes());
                }
            }
            rec[m.sign..m.sign + sg.len()].copy_from_slice(sg);
        }
        let size = rec.len() as u64;
        f.write_all(&rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push((layer, e as i32, format, off, size));
        off += size + pad;
    }
    write_index(&dir.join("index.npy"), &index);
    std::fs::write(dir.join("store.json"), store_json(&[192, 237, 254, 201, 204], true)).unwrap();
}

fn load(gpu: &Gpu, dir: &Path) -> micrinf_engine_metal::device::gpu::Result<MtpStore> {
    let mut plan = Plan::new();
    let mut s = MtpStore::plan(gpu, dir, &mut plan)?;
    plan.run()?;
    s.finish()?;
    Ok(s)
}

#[test]
fn mtp_expert_store() {
    let Some(gpu) = common::gpu() else { return };
    let root = std::env::temp_dir().join(format!("micrinf-mtp-experts-{}", std::process::id()));
    let dir = root.join("mtp/experts");
    // the experts the rows pick (every format; rows share some)
    let rows: [[i32; KE]; 3] =
        [[0, 1, 2, 3, 17, 18, 19, 4], [1, 33, 2, 35, 50, 51, 0, 19], [3, 2, 1, 0, 255, 34, 35, 49]];
    let live: Vec<i32> = rows.concat();
    write_store(&dir, &live, 0);
    assert_eq!(expert_store_dir(&root.join("mtp/mtp-int8.safetensors")), Some(dir.clone()));
    assert_eq!(expert_store_dir(&root.join("nothing/mtp-int8.safetensors")), None);
    let store = load(&gpu, &dir).unwrap();
    eprintln!("MTP store: {:.0} MB, codecs {:?}", store.bytes as f64 / 1e6, store.codecs);
    assert_eq!(store.codecs.len(), 6, "rate codes 0, 5, 7, 6, 1, 4");

    // the MTP pass: 3 rows x KE pairs, kernels compiled for the store's codecs
    let moe = TrellisMoe::build(&gpu, &store.codecs).unwrap();
    let mut r = Rng(7);
    let x: Vec<u16> = (0..rows.len() * H).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect();
    let xb = gpu.buffer_from(&x).unwrap();
    let idx = gpu.buffer_from(&live).unwrap();
    let np = live.len();
    let [xh, h, y] = [H, I, H].map(|n| gpu.buffer(np * n * 2).unwrap());
    let bk = &store.bank;
    gpu.run(|enc| moe.encode(enc, bk, Arg::from(&xb), rows.len(), Arg::from(&idx), &xh, &h, &y)).unwrap();
    let (hv, yv) = (h.to_vec::<u16>(), y.to_vec::<u16>());
    assert!(yv.iter().any(|&v| v & 0x7FFF != 0), "all-zero output");

    // reference: the base decode MoE's kernels (built for every codec), one row at a time
    let insts = [
        spec("experts_hadamard_sin").instance(&[("RZ", specs::b(false))], &[]),
        spec("experts_up").instance(&[("RP", i(1)), ("XDIV", i(8))], &[]),
        spec("experts_down").instance(&[("RB", i(1))], &[]),
    ];
    let [had, ea, eb] = specs::build(&gpu, &insts).unwrap().try_into().ok().unwrap();
    for (ri, row) in rows.iter().enumerate() {
        let xr = gpu.buffer_from(&x[ri * H..(ri + 1) * H]).unwrap();
        let ix = gpu.buffer_from(row).unwrap();
        let [xh1, h1, y1] = [H, KE * I, KE * H].map(|n| gpu.buffer(n * 2).unwrap());
        gpu.run(|enc| {
            enc.dispatch(&had, &[Arg::from(&xr), Arg::from(&bk.sin), Arg::from(&xh1)], [128, 1, 1], [128, 1, 1])?;
            enc.barrier();
            let a = [&xh1, &ix, &bk.emap, &bk.gv, &bk.gs, &h1].map(Arg::from);
            enc.dispatch(&ea, &a, [(I / 8) * 256, KE, 1], [256, 1, 1])?;
            enc.barrier();
            let b = [&h1, &bk.sdn, &ix, &bk.dmap, &bk.dv, &bk.ds, &y1].map(Arg::from);
            enc.dispatch(&eb, &b, [(H * 4 / 256) * 256, KE, 1], [256, 1, 1])
        })
        .unwrap();
        assert_eq!(h1.to_vec::<u16>()[..], hv[ri * KE * I..(ri + 1) * KE * I], "row {ri}: gate_up + SwiGLU");
        assert_eq!(y1.to_vec::<u16>()[..], yv[ri * KE * H..(ri + 1) * KE * H], "row {ri}: down");
    }

    // refused stores: no fmt2 parameters, another layer, a non-trellis record
    std::fs::write(dir.join("store.json"), store_json(&[192, 237, 254, 201, 204], false)).unwrap();
    assert!(load(&gpu, &dir).err().unwrap().0.contains("trellis.fmt2"));
    write_store(&dir, &[], 1);
    assert!(load(&gpu, &dir).err().unwrap().0.contains("layer 0"));
    let recs: Vec<(i32, i32, i32, u64, u64)> =
        (0..256).map(|e| if e == 5 { (0, e, 0, 0, 6291456) } else { (0, e, 192, 0, 604672) }).collect();
    write_index(&dir.join("index.npy"), &recs);
    assert!(load(&gpu, &dir).err().unwrap().0.contains("E5: format 0 records are not supported"));
    let _ = std::fs::remove_dir_all(&root);
}
